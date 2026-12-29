//! Stage 4 causal depthwise conv1d forward and backward (`sm_80`..`sm_120a`): a program a row, a span of its
//! tokens and a block of one piece's channels, each thread `vec` adjacent channels walking its span's tokens in
//! order, its taps and its window's `K - 1` inputs in registers, each input read and each output written once
//! (their transfers a thread's `vec` channels at once), the backward walking its span from the last token and
//! the `K - 1` past it that the next span owns, carrying their pre-activation gradients.
//!
//! The output's pieces (`ConvPiece`: a delta rule's queries, keys and values) are each written apart in their
//! own dtype, a normalized piece's heads each l2-normalized over their channels (`x / sqrt(sum x^2 + eps)`).
//! Aligned subgroups of a warp sum by butterfly exchanges. Only their partials meet in shared memory.
//! `documents` keeps a token's window to its
//! own document's tokens (packed rows); `valid` zeroes an invalid token's output; `state_in` and `state_out`
//! carry the `K - 1` inputs before and after the call. The pre-activation sums its taps from the oldest, then
//! adds the bias, as Dew's conv does (`short_conv.preactivation`).
//!
//! Each program's span (`ConvLayout::tokens`) is planned here, from the target's multiprocessors and the
//! programs a register file holds: a decode token's conv is one span, a training batch's as many spans a row as
//! fill the GPU. The backward is two launches through one scratch: its walk writes the input's gradient once and
//! each program's tap and bias sums, then its sums add each channel's over the programs in order into `dw` and
//! `db`. A filter whose taps and window no thread's registers hold streams them from memory, the backward its
//! tokens' pre-activation gradients through the scratch (`emit_streamed_backward`).

use rime_cute::SmemStorage;
use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, FormalScratchSpec, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::recurrence::lanes::{
    LaneLaunch, TRANSFER, at, emit_inverse_norm, emit_lane_sum, emit_lanes_fetch, emit_lanes_load, emit_lanes_store,
    emit_lanes_widen, emit_mask_ptr, emit_scratch_lanes, emit_token_ptr, emit_widened, lane_names, lane_registers,
    plan_lane_kernel,
};
use crate::codegen::recurrence::{PlannedRecurrenceKernel, finalize_planned_recurrence_kernel};
use crate::codegen::recurrence::plan::{
    CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ, RecurrenceKernelKind, RecurrencePlanError, RecurrencePlanRequest,
    derive_recurrence_plan,
};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::GateActivation;
use crate::codegen::rows::primitives::{emit_gate_act_f32, io_to_buffer_dtype};
use crate::codegen::tma::BufferDType;

/// A piece of a conv's output channels in channel order: `width` channels written apart in `out_dtype`, each
/// `head` of them l2-normalized together where `head` is past zero (a delta rule's queries' and keys' heads).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvPiece {
    pub width: u32,
    pub head: u32,
    pub out_dtype: ReductionIoDType,
}

/// Complete specification of a causal depthwise conv1d launch, forward or backward (`req.kind`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DepthwiseConv1dSpec {
    pub target_sm: TargetSm,
    /// The input's dtype, and the backward's input gradient's.
    pub io_dtype: ReductionIoDType,
    pub req: RecurrencePlanRequest,
    /// The output's pieces in channel order, their widths summing to the channels.
    pub pieces: Vec<ConvPiece>,
    /// `valid: S32[B, T]`: an invalid token's output zero, and so its gradient none.
    pub has_valid: bool,
    /// `documents: S32[B, T]`: a token's window its own document's tokens alone (packed rows), the tokens before
    /// the call (`state_in`) its row's first token's document.
    pub has_documents: bool,
    /// The l2 norm's `eps`, its bits.
    pub norm_eps_bits: u32,
    /// The taps' dtype `w [C, K]` as they are held, and the backward's taps gradient's: widened in registers,
    /// the gradient rounded once from its fp32 sums.
    pub taps_dtype: ReductionIoDType,
    /// The bias's dtype `[C]` as it is held, and the backward's bias gradient's.
    pub bias_dtype: ReductionIoDType,
}

impl DepthwiseConv1dSpec {
    /// The conv of `req` writing one piece of every channel, unnormalized, in `io_dtype`, unmasked, its taps and
    /// bias fp32.
    pub fn whole(target_sm: TargetSm, io_dtype: ReductionIoDType, req: RecurrencePlanRequest) -> Self {
        Self {
            target_sm,
            io_dtype,
            req,
            pieces: vec![ConvPiece { width: req.value_dim, head: 0, out_dtype: io_dtype }],
            has_valid: false,
            has_documents: false,
            norm_eps_bits: 1e-6f32.to_bits(),
            taps_dtype: ReductionIoDType::F32,
            bias_dtype: ReductionIoDType::F32,
        }
    }

    /// Its kernels' name tags of taps and a bias held in other dtypes than fp32.
    fn params_tag(&self) -> String {
        let mut tag = String::new();
        if self.taps_dtype != ReductionIoDType::F32 {
            tag.push_str(&format!("_w{}", self.taps_dtype.tag()));
        }
        if self.req.has_bias && self.bias_dtype != ReductionIoDType::F32 {
            tag.push_str(&format!("_bb{}", self.bias_dtype.tag()));
        }
        tag
    }
}

/// How a normalized piece sums a head's squares across the threads that hold it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HeadSum {
    /// Threads holding the head.
    group: u32,
    /// Largest aligned power of two that divides both the head and the warp.
    lanes: u32,
}

/// Per-thread 4-stage `cp.async` SMEM ring geometry for 16-bit `conv1d` (`vec` in `{4, 8}`, `K in 2..=8`).
/// Each stage holds one token's `x` (and in backward, interleaved `dy` in the same stage) per thread,
/// while the `K - 1` history taps stay in packed `b32` registers (`(K - 1) * vec / 2` regs).
/// Zero `bar.sync` is needed for the ring, and issuing stage `t + 3` before `wait_group 3` keeps 3 tokens
/// in flight with exact 4-stage ring turnover (`i + 4 <= j + 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ConvCpRing {
    stages: u32,
    cp_bytes: u32,
    ring_off: u32,
    stage_stride: u32,
    dy_off_in_stage: Option<u32>,
    total_smem_bytes: u32,
}

/// A conv's program layout (`derive_conv1d_layout`): `threads` a program, `vec` adjacent channels a thread,
/// each piece's channels in programs of `threads * vec` from its first, every row's tokens in `spans` spans of
/// `tokens`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvLayout {
    pub threads: u32,
    pub vec: u32,
    pub tokens: u32,
    pub spans: u32,
    /// Every piece's channel blocks.
    pub blocks: u32,
    /// Whether a walk reads its taps and its window from memory a token at a time (a filter longer than a
    /// thread's registers hold; the backward's tokens' gradients through its scratch), else holds them in
    /// registers.
    pub streamed: bool,
    /// Each piece's first channel.
    starts: Vec<u32>,
    /// Each piece's first block, then `blocks`.
    first_blocks: Vec<u32>,
    sums: Vec<Option<HeadSum>>,
    /// Per-thread `cp.async` SMEM ring geometry when active (`sm_80+`, 16-bit `vec` 4 or 8).
    cp_ring: Option<ConvCpRing>,
    /// Total dynamic shared memory bytes (head-sum partials + optional `cp.async` SMEM ring).
    pub smem_bytes: u32,
}

fn derive_conv_cp_ring(
    spec: &DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
    backward: bool,
    streamed: bool,
    taps: u32,
    threads: u32,
    vec: u32,
    partials_bytes: u32,
) -> Option<ConvCpRing> {
    if streamed
        || facts.target_sm.compute_capability().is_none_or(|(maj, _)| maj < 8)
        || spec.io_dtype.element_bytes() != 2
        || !(vec == 4 || vec == 8)
        || !(2..=8).contains(&taps)
    {
        return None;
    }
    let stages = 4u32;
    let cp_bytes = vec * 2;
    let one_token_bytes = threads.checked_mul(cp_bytes)?;
    let all_dy_16 = backward && spec.pieces.iter().all(|p| p.out_dtype.element_bytes() == 2);
    let dy_off_in_stage = all_dy_16.then_some(one_token_bytes);
    let stage_stride = if all_dy_16 { one_token_bytes.checked_mul(2)? } else { one_token_bytes };
    let ring_off = (partials_bytes.checked_add(15)?) & !15;
    let total_smem_bytes = ring_off.checked_add(stages.checked_mul(stage_stride)?)?;
    // Require at least 2 resident CTAs/SM in SMEM so latency hiding never sacrifices occupancy.
    if total_smem_bytes.saturating_add(1024).saturating_mul(2) > facts.max_smem_bytes {
        return None;
    }
    Some(ConvCpRing { stages, cp_bytes, ring_off, stage_stride, dy_off_in_stage, total_smem_bytes })
}

/// A streamed walk's registers a channel (`ConvLayout::streamed`): the forward's pre-activation, an input, a
/// tap, its bias and its sigmoid's two; the backward's besides its activation, output, pre-activation and input
/// gradients, and the bias's sum and a tap's, each compensated (in-flight prefetch words counted apart by
/// `prefetch_registers`).
const fn streamed_channel_registers(backward: bool) -> u64 {
    if backward { 14 } else { 6 }
}

/// A streamed walk's scalars: its addresses, counters, documents and the head sums'.
const STREAMED_SCALARS: u64 = 32;

/// The registers a thread holds at its walk's peak at `vec` channels, a channel's values `per_channel`,
/// the walk's scalars `scalars`, and any in-flight backward prefetch words (`prefetch_registers`): counted wide,
/// so no count of taps a spec states wraps it.
fn thread_registers(
    spec: &DepthwiseConv1dSpec,
    per_channel: u64,
    vec: u32,
    scalars: u64,
    backward: bool,
    streamed: bool,
) -> u64 {
    per_channel * u64::from(vec) + prefetch_registers(spec, vec, backward, streamed) + scalars
}

/// Whether the held backward walk prefetches the next token's oldest input at the start of the
/// current token (`NEXT_WORDS`). Disabled at `vec >= 4` where holding `NEXT_WORDS` + document id
/// across the full token body pushes `ptxas` past the 128-register 2-CTA/SM cliff on `block = 256`.
const fn prefetches_next_input(vec: u32, streamed: bool) -> bool {
    !streamed && vec < 4
}

/// Words held in flight by backward software prefetch (`emit_dy_fetch`, `emit_window_fetch`) across `vec`
/// channels: two 16-bit channels pack into one 32-bit word (`ceil(vec / 2)`), while fp32 channels take one
/// register each. The streamed walk and `vec >= 4` held walks prefetch only `dy`; narrower held walks
/// prefetch both `dy` and the next input.
fn prefetch_registers(spec: &DepthwiseConv1dSpec, vec: u32, backward: bool, streamed: bool) -> u64 {
    if !backward {
        return 0;
    }
    let packed = |dtype: ReductionIoDType| {
        if dtype == ReductionIoDType::F32 { u64::from(vec) } else { u64::from(vec.div_ceil(2)) }
    };
    let dy_words = spec.pieces.iter().map(|piece| packed(piece.out_dtype)).max().unwrap_or(0);
    let next_words = if prefetches_next_input(vec, streamed) { packed(spec.io_dtype) } else { 0 };
    dy_words + next_words
}

/// A thread's base registers a channel at a walk's peak over `taps` taps (excluding in-flight backward prefetch
/// words counted by `prefetch_registers`): the forward's taps, window and working scalar; the backward's taps,
/// window, later tokens' gradients, tap and bias sums (twice compensated, `accurate`) and live working values.
fn channel_registers(taps: u32, backward: bool, accurate: bool) -> u64 {
    let taps = u64::from(taps);
    if !backward {
        2 * taps + 1
    } else if accurate {
        5 * taps + 7
    } else {
        4 * taps + 5
    }
}

/// A thread's share of the register file at the residency the conv loads need.
fn register_budget(facts: NvidiaTargetFacts) -> u32 {
    let active = (facts.resident_threads * 3 / 8).max(1);
    facts.thread_registers.min(facts.block_registers / active)
}

/// Independent fp32 totals per lane for the second pass over tap and
/// bias partials. Reserve a load beside each total, plus the index and
/// address registers of the sums launch. Fold a power of two in pairs.
/// The compensated form keeps its single serial recurrence.
fn sum_streams(facts: NvidiaTargetFacts, threads: u32, vec: u32, accurate: bool) -> u32 {
    if accurate {
        return 1;
    }
    // The sums launch has only one block per channel tile and tap. Its independent
    // loads fill the memory pipeline within that block, without the walk's spans.
    let budget = facts.thread_registers.min(facts.block_registers / threads);
    let scalar = 2 * 9 + 10;
    let streams = budget.saturating_sub(scalar) / (2 * vec);
    1 << streams.max(1).ilog2()
}

/// The program layout of `spec` on `facts` (`ConvLayout`), the backward's where `backward`: `vec` the
/// narrowest adjacent channels a thread whose warp's transfer fills an L1 line (two 16-bit channels, one fp32),
/// wider where a normalized head of more than a warp's lines takes it, each piece's width and head a whole
/// number of them: the first whose walk a thread's share of the register file holds and whose heads a warp's
/// butterfly sums, else the first it holds, else one channel; a walk whose taps and window (and the backward's
/// later gradients and tap sums) no thread's registers hold streamed; the spans as many a row as fill the target's multiprocessors
/// at that residency, each at least `8 K` tokens (a span's window and the backward's recomputed tokens past it
/// an eighth of its own) or the row's whole.
pub fn derive_conv1d_layout(
    spec: &DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
    backward: bool,
) -> Result<ConvLayout, RecurrencePlanError> {
    let req = spec.req;
    // The backward's sums launch a grid row a tap and the bias's (`conv1d_sum_slots`), at most the grid's y
    // extent.
    let slots = req.conv_width.checked_add(u32::from(req.has_bias));
    if backward && slots.is_none_or(|slots| slots > CUDA_MAX_GRID_YZ) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let plan = derive_recurrence_plan(req, facts)?;
    let channels = req.value_dim;
    let taps = plan.conv_width;
    let total = spec.pieces.iter().try_fold(0u32, |sum, piece| sum.checked_add(piece.width));
    if spec.pieces.is_empty()
        || total != Some(channels)
        || spec.pieces.iter().any(|piece| piece.width == 0 || (piece.head != 0 && !piece.width.is_multiple_of(piece.head)))
    {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let base_threads = plan.threads_per_block;
    let budget = register_budget(facts);
    // A walk whose taps and window one channel's registers cannot hold at all streams them from memory: its
    // registers then a channel's few values beside its scalars, whatever its taps.
    // A packed walk (`documents`) also holds each window input's document and, the backward, each later token's,
    // each with its predicate (past the hardware's few, held in registers too), and the next token's in flight:
    // ptxas's spills of the packed backward at 10 taps where they went uncounted (row 19648).
    // Counted wide: no count of taps a spec states wraps a count of registers into a small one.
    let wide = u64::from(taps);
    let documents = match (spec.has_documents, backward) {
        (false, _) => 0,
        (true, false) => 2 * wide - 1,
        (true, true) => 3 * wide - 1,
    };
    let scalars = documents + if backward { 2 * wide + 32 } else { wide + 24 };
    let streamed = thread_registers(spec, channel_registers(taps, backward, req.accurate), 1, scalars, backward, false)
        > u64::from(facts.thread_registers);
    let (per_channel, scalars) = if streamed {
        (streamed_channel_registers(backward), STREAMED_SCALARS)
    } else {
        (channel_registers(taps, backward, req.accurate), scalars)
    };
    let filling = (128 / (32 * spec.io_dtype.element_bytes())).max(1);
    let widest_head = spec.pieces.iter().map(|piece| piece.head.div_ceil(32)).max().unwrap_or(1);
    let can_vec8 = !backward
        && spec.io_dtype.element_bytes() == 2
        && spec.pieces.iter().all(|piece| piece.out_dtype.element_bytes() == 2);
    let max_vec = if can_vec8 { 8u32 } else { 4u32 };
    let preferred = filling.max(widest_head.next_power_of_two()).min(max_vec);
    let pool: &[u32] = if can_vec8 { &[8, 4, 2, 1] } else { &[4, 2, 1] };
    let mut candidates = if can_vec8 { vec![8] } else { vec![preferred] };
    for &vec in pool {
        if !candidates.contains(&vec) {
            candidates.push(vec);
        }
    }
    let holds = |vec: u32| {
        spec.pieces.iter().all(|piece| piece.width.is_multiple_of(vec) && piece.head.is_multiple_of(vec))
    };
    // If an entire normalized head fits a warp, every token avoids shared partials
    // and two CTA barriers in the pullback. Price that warp against actual register
    // capacity. For instance a 128-channel head at four channels per lane no longer
    // needs four warps synchronizing at each token. Other pieces favor residency.
    let warp_budget = facts.thread_registers.min(facts.block_registers / base_threads);
    let warp_local = |vec: u32| {
        widest_head > 0 && spec.pieces.iter().all(|piece| {
            let group = piece.head / vec;
            group == 0 || (group <= 32 && group.is_power_of_two())
        })
    };
    let fitting = |limit| candidates.iter().copied().filter(move |&vec| {
        holds(vec) && thread_registers(spec, per_channel, vec, scalars, backward, streamed) <= u64::from(limit)
    });
    let vec = fitting(warp_budget).find(|&vec| can_vec8 && vec == 8 && warp_local(vec))
        .or_else(|| fitting(budget).find(|&vec| warp_local(vec)))
        .or_else(|| fitting(warp_budget).find(|&vec| warp_local(vec)))
        .or_else(|| fitting(budget).next())
        .unwrap_or(1);
    let sums: Vec<Option<HeadSum>> = spec
        .pieces
        .iter()
        .map(|piece| {
            (piece.head != 0).then(|| {
                let group = piece.head / vec;
                let lanes = (1 << group.trailing_zeros()).min(32);
                HeadSum { group, lanes }
            })
        })
        .collect();
    // A program whole warps and, where a head sums through shared memory, whole groups of its threads: the
    // most of that multiple the planned threads hold, at least one.
    let mut multiple = 32u32;
    for sum in sums.iter().flatten() {
        multiple = lcm(multiple, sum.group).ok_or(RecurrencePlanError::InvalidDimensions)?;
    }
    if multiple > facts.max_threads_per_block {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let target_threads = if ((!backward && vec == 8) || backward) && base_threads >= 256 && multiple <= 128 {
        128
    } else {
        base_threads
    };
    let threads = multiple * (target_threads / multiple).max(1);
    let block_channels = threads * vec;
    let mut starts = Vec::with_capacity(spec.pieces.len());
    let mut first_blocks = Vec::with_capacity(spec.pieces.len() + 1);
    let (mut start, mut blocks) = (0u32, 0u32);
    for piece in &spec.pieces {
        starts.push(start);
        first_blocks.push(blocks);
        start += piece.width;
        blocks += piece.width.div_ceil(block_channels);
    }
    first_blocks.push(blocks);
    let partials = sums.iter().flatten().map(|sum| sum.shared_slots(threads)).max().unwrap_or(0);
    let mut scratch = SmemStorage::new(4)?;
    scratch.tile(2, partials, 4)?;
    let partials_bytes = scratch.bytes();
    let cp_ring = derive_conv_cp_ring(spec, facts, backward, streamed, taps, threads, vec, partials_bytes);
    let smem_bytes = cp_ring.map_or(partials_bytes, |r| r.total_smem_bytes);
    // When the `cp.async` SMEM ring is active, the `K`-tap window is stored as packed 16-bit pairs
    // (`K * vec / 2` regs instead of `K * vec` FP32 regs), cutting window registers in half.
    let eff_per_channel = if cp_ring.is_some() {
        per_channel.saturating_sub(u64::from(taps) / 2)
    } else {
        per_channel
    };
    let registers = thread_registers(spec, eff_per_channel, vec, scalars, backward, streamed).max(1);
    let most = (facts.resident_threads / threads).max(1);
    let smem_cap = if smem_bytes > 0 {
        facts.max_smem_bytes / (smem_bytes.saturating_add(1024))
    } else {
        most
    };
    let held = (u64::from(facts.block_registers) / (u64::from(threads) * registers))
        .min(u64::from(most))
        .min(u64::from(smem_cap.max(1)));
    let resident = u32::try_from(held).map_err(|_| RecurrencePlanError::InvalidDimensions)?.max(1);
    let wanted = facts.multiprocessors.max(1) * resident;
    let spans_wanted = wanted.div_ceil(blocks.saturating_mul(req.batch).max(1)).max(1);
    // The rows lie along the grid's first axis; a row's programs, the forward's spans' channel blocks along its
    // second, the backward's spans along its second and their channel blocks along its third.
    if blocks > CUDA_MAX_GRID_YZ || req.batch > CUDA_MAX_GRID_X {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let length = req.seq_len;
    let fewest = length.div_ceil(if backward { CUDA_MAX_GRID_YZ } else { CUDA_MAX_GRID_YZ / blocks });
    let mut target = length.div_ceil(spans_wanted);
    if backward && !req.accurate {
        // Balance the two serial depths: tokens in a span and partials per accumulator in the second pass.
        // Floor spans at 256 tokens on long sequences (`length >= 512`) so partial scratch writes stay
        // compact while still preserving multi-span coverage on short sequences.
        let streams = sum_streams(facts, threads, vec, false);
        let terms = (u64::from(req.batch) * u64::from(length)).div_ceil(u64::from(streams));
        target = target.min(terms.isqrt() as u32);
    }
    let long_bwd_floor = if backward && !req.accurate && length >= 512 {
        256u32.max(taps.saturating_mul(32)).min(length)
    } else {
        0
    };
    let tokens = target
        .max(long_bwd_floor)
        .max(length.min(taps.saturating_mul(8)))
        .max(fewest)
        .max(1);
    let spans = length.div_ceil(tokens);
    // A walk's positions are `u32` registers, one wrapped below zero naming the history before the call
    // (`emit_window_input`): the furthest, a backward's last span's past its tokens, and its history slot, held.
    let furthest = u64::from(spans) * u64::from(tokens) + 2 * u64::from(taps - 1);
    if furthest > u64::from(u32::MAX) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    Ok(ConvLayout { threads, vec, tokens, spans, blocks, streamed, starts, first_blocks, sums, cp_ring, smem_bytes })
}

fn lcm(a: u32, b: u32) -> Option<u32> {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    (a / x).checked_mul(b)
}





/// `%rd_ptr`: a `[B, K - 1, stride]` state's element at the program's row (`%rd_srow`, `b (K - 1)`), slot
/// `slot` (a u64 register or immediate) and `channel` (a u64 register), of `eb` bytes.
fn emit_slot_ptr(body: &mut Vec<String>, base: &str, slot: &str, stride: u32, channel: &str, eb: u32) {
    body.push(format!("add.u64 %rd_el, %rd_srow, {slot};"));
    body.push(format!("mad.lo.u64 %rd_el, %rd_el, {stride}, {channel};"));
    body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, {eb}, {base};"));
}


impl HeadSum {
    /// One partial per subgroup for a head spread across several of them.
    fn shared_slots(self, threads: u32) -> u32 {
        if self.group == self.lanes { 0 } else { threads / self.lanes }
    }
}

/// A head's sum on all its threads. Each aligned subgroup leaves one partial. Alternate
/// shared buffers so the next sum can start before the other warps finish reading this one.
fn emit_head_sum(body: &mut Vec<String>, sum: HeadSum, src: &str, dst: &str, threads: u32) {
    let HeadSum { group, lanes } = sum;
    body.push(format!("mov.f32 {dst}, {src};"));
    emit_lane_sum(body, dst, "%f_shfl", lanes);
    let slots = sum.shared_slots(threads);
    if slots == 0 {
        return;
    }
    let partials = group / lanes;
    body.extend([
        format!("and.b32 %r_gi, %r_tid, {};", lanes - 1),
        "setp.eq.u32 %p_lead, %r_gi, 0;".into(),
        format!("shr.u32 %r_gi, %r_tid, {};", lanes.ilog2()),
        format!("mad.lo.u32 %r_soff, %r_phase, {slots}, %r_gi;"),
        "shl.b32 %r_soff, %r_soff, 2;".into(),
        "add.u32 %r_saddr, %r_smem, %r_soff;".into(),
        format!("@%p_lead st.shared.f32 [%r_saddr], {dst};"),
        "bar.sync 0;".into(),
        format!("div.u32 %r_gi, %r_tid, {group};"),
        format!("mul.lo.u32 %r_gi, %r_gi, {partials};"),
        format!("mad.lo.u32 %r_soff, %r_phase, {slots}, %r_gi;"),
        "shl.b32 %r_soff, %r_soff, 2;".into(),
        "add.u32 %r_saddr, %r_smem, %r_soff;".into(),
        format!("ld.shared.f32 {dst}, [%r_saddr];"),
    ]);
    for member in 1..partials {
        body.push(format!("ld.shared.f32 %f_shfl, [%r_saddr+{}];", member * 4));
        body.push(format!("add.f32 {dst}, {dst}, %f_shfl;"));
    }
    body.push("xor.b32 %r_phase, %r_phase, 1;".into());
}



/// The `dtype` element `at` elements past `%rd_ptr`, widened to fp32 into `dst` where `%p_live` holds, zero
/// where it does not.
fn emit_element_load(body: &mut Vec<String>, dst: &str, at: u32, dtype: ReductionIoDType) {
    body.push(format!("mov.f32 {dst}, 0f00000000;"));
    if dtype == ReductionIoDType::F32 {
        body.push(format!("@%p_live ld.global.f32 {dst}, [%rd_ptr+{}];", at * 4));
        return;
    }
    body.push("mov.b32 %b_v0, 0;".into());
    body.push(format!("@%p_live ld.global.b16 %h0, [%rd_ptr+{}];", at * 2));
    body.push("@%p_live mov.b32 %b_v0, {%h0, %h0};".into());
    emit_widened(body, "%b_v0", dst, None, dtype);
}

/// fp32 `src` rounded once to `dtype`, stored `at` elements past `%rd_ptr` where `%p_live` holds.
fn emit_element_store(body: &mut Vec<String>, src: &str, at: u32, dtype: ReductionIoDType) {
    match dtype {
        ReductionIoDType::F32 => body.push(format!("@%p_live st.global.f32 [%rd_ptr+{}], {src};", at * 4)),
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
            body.push(format!("cvt.rn.{}.f32 %h0, {src};", if dtype == ReductionIoDType::Bf16 { "bf16" } else { "f16" }));
            body.push(format!("@%p_live st.global.b16 [%rd_ptr+{}], %h0;", at * 2));
        }
    }
}

/// The thread's taps `[vec][K]` and bias from `w [C, K]` and `bias [C]` as they are held (`spec.taps_dtype`,
/// `spec.bias_dtype`), widened, zero past the piece.
fn emit_taps(body: &mut Vec<String>, spec: &DepthwiseConv1dSpec, taps: &[Vec<String>], bias: Option<&[String]>) {
    let count = spec.req.conv_width;
    body.push(format!("mul.wide.u32 %rd_el, %r_c, {};", count * spec.taps_dtype.element_bytes()));
    body.push("add.u64 %rd_ptr, %rd_w, %rd_el;".into());
    for (v, lane) in taps.iter().enumerate() {
        for (j, tap) in lane.iter().enumerate() {
            emit_element_load(body, tap, v as u32 * count + j as u32, spec.taps_dtype);
        }
    }
    if let Some(bias) = bias {
        body.push(format!("mul.wide.u32 %rd_el, %r_c, {};", spec.bias_dtype.element_bytes()));
        body.push("add.u64 %rd_ptr, %rd_bias, %rd_el;".into());
        emit_lanes_load(body, bias, spec.bias_dtype, "%p_live");
    }
}

/// `%rd_wrow`: the thread's first channel's taps in `w [C, K]` as they are held.
fn emit_taps_row(body: &mut Vec<String>, spec: &DepthwiseConv1dSpec) {
    body.push(format!("mul.wide.u32 %rd_wrow, %r_c, {};", spec.req.conv_width * spec.taps_dtype.element_bytes()));
    body.push("add.u64 %rd_wrow, %rd_w, %rd_wrow;".into());
}

/// Each of the thread's channels' tap `index` (a u32 register; `%f_tw`, widened) times its `factors` added to
/// `sums`: a streamed walk's tap at a time from `%rd_wrow`.
fn emit_tap_fma(body: &mut Vec<String>, spec: &DepthwiseConv1dSpec, index: &str, factors: &[String], sums: &[String]) {
    body.push(format!("mul.wide.u32 %rd_el, {index}, {};", spec.taps_dtype.element_bytes()));
    body.push("add.u64 %rd_ptr, %rd_wrow, %rd_el;".into());
    for (v, (factor, sum)) in factors.iter().zip(sums).enumerate() {
        emit_element_load(body, "%f_tw", v as u32 * spec.req.conv_width, spec.taps_dtype);
        body.push(format!("fma.rn.f32 {sum}, {factor}, %f_tw, {sum};"));
    }
}

/// Input `slot` of the window from the conv's position `%r_pos` (u32, below zero wrapped): the input's where it
/// lies in the call (below `T`), `state_in`'s slot `K - 1 + pos` where it lies before the call and the conv has
/// one, else zero (a backward's last span's past the row); and its document (`%r_dfirst` outside the call).
/// The positions a layout's walks take wrap nowhere else (`derive_conv1d_layout`).
fn emit_window_input(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    window: &[Vec<String>],
    docs: &[String],
    slot: usize,
) {
    let inputs = at(window, slot);
    emit_window_fetch(body, spec, &TRANSFER, &inputs, &docs[slot], None);
    emit_lanes_widen(body, &TRANSFER, &inputs, spec.io_dtype);
}

/// Issues `emit_window_input`'s transfers without waiting on them (`emit_lanes_fetch`): the input's elements into
/// `dsts` or `words`, its document into `doc`, none where `gate` (a predicate) is given and does not hold.
fn emit_window_fetch(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    words: &[&str],
    dsts: &[String],
    doc: &str,
    gate: Option<&str>,
) {
    let req = spec.req;
    let (channels, eb, hist) = (req.value_dim, spec.io_dtype.element_bytes(), req.conv_width - 1);
    body.push("setp.lt.u32 %p_in, %r_pos, %r_T;".into());
    if let Some(gate) = gate {
        body.push(format!("and.pred %p_in, %p_in, {gate};"));
    }
    // One source a position, one load: the call's input, else `state_in`'s slot where the conv has one.
    if req.has_state_in {
        body.push(format!("add.u32 %r_slot, %r_pos, {hist};"));
        body.push(format!("setp.lt.u32 %p_held, %r_slot, {hist};"));
        if let Some(gate) = gate {
            body.push(format!("and.pred %p_held, %p_held, {gate};"));
        }
        body.push("cvt.u64.u32 %rd_slot, %r_slot;".into());
        emit_slot_ptr(body, "%rd_sin", "%rd_slot", channels, "%rd_c", eb);
        body.push("mov.u64 %rd_held, %rd_ptr;".into());
        emit_token_ptr(body, "%rd_x", "%r_pos", channels, "%rd_c", eb);
        body.push("@!%p_in mov.u64 %rd_ptr, %rd_held;".into());
        body.push("or.pred %p_ld, %p_in, %p_held;".into());
        body.push("and.pred %p_ld, %p_ld, %p_live;".into());
    } else {
        body.push("and.pred %p_ld, %p_in, %p_live;".into());
        emit_token_ptr(body, "%rd_x", "%r_pos", channels, "%rd_c", eb);
    }
    emit_lanes_fetch(body, words, dsts, spec.io_dtype, "%p_ld");
    if spec.has_documents {
        body.push(format!("mov.u32 {doc}, %r_dfirst;"));
        emit_mask_ptr(body, "%rd_docs", "%r_pos");
        body.push(format!("@%p_in ld.global.u32 {doc}, [%rd_ptr];"));
    }
}

/// Issues one unpredicated `cp.async` copy of `%r_pos` (from `p_x`, or `p_state_in` when before
/// token 0) into `ring`'s `slot_reg` slot, zero-filling via `src_size = 0` when OOB or gated off.
/// Clamps `%r_pos` and `%rd_csafe` so the global address always stays in-bounds even when `src_size == 0`.
fn emit_cp_window(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    ring: ConvCpRing,
    slot_reg: &str,
    gate: Option<&str>,
) {
    let req = spec.req;
    let (channels, eb, hist) = (req.value_dim, spec.io_dtype.element_bytes(), req.conv_width - 1);
    body.push("setp.lt.u32 %p_in, %r_pos, %r_T;".into());
    if let Some(gate) = gate {
        body.push(format!("and.pred %p_in, %p_in, {gate};"));
    }
    body.push("selp.u32 %r_cpos, %r_pos, 0, %p_in;".into());
    if req.has_state_in {
        body.push(format!("add.u32 %r_slot, %r_pos, {hist};"));
        body.push(format!("setp.lt.u32 %p_held, %r_slot, {hist};"));
        if let Some(gate) = gate {
            body.push(format!("and.pred %p_held, %p_held, {gate};"));
        }
        body.push("selp.u32 %r_cslot, %r_slot, 0, %p_held;".into());
        body.push("cvt.u64.u32 %rd_slot, %r_cslot;".into());
        emit_slot_ptr(body, "%rd_sin", "%rd_slot", channels, "%rd_csafe", eb);
        body.push("mov.u64 %rd_held, %rd_ptr;".into());
        emit_token_ptr(body, "%rd_x", "%r_cpos", channels, "%rd_csafe", eb);
        body.push("@!%p_in mov.u64 %rd_ptr, %rd_held;".into());
        body.push("or.pred %p_ld, %p_in, %p_held;".into());
        body.push("and.pred %p_ld, %p_ld, %p_live;".into());
    } else {
        body.push("and.pred %p_ld, %p_in, %p_live;".into());
        emit_token_ptr(body, "%rd_x", "%r_cpos", channels, "%rd_csafe", eb);
    }
    body.push(format!("selp.u32 %r_cpsz, {}, 0, %p_ld;", ring.cp_bytes));
    body.push(format!("mad.lo.u32 %r_xsa, {slot_reg}, {}, %r_xbase;", ring.stage_stride));
    let cp_op = if ring.cp_bytes == 16 { "cp.async.cg.shared.global" } else { "cp.async.ca.shared.global" };
    body.push(format!("{cp_op} [%r_xsa], [%rd_ptr], {}, %r_cpsz;", ring.cp_bytes));
}

/// Issues one unpredicated `cp.async` copy of `dy[%r_pos]` for the CTA's piece into `ring`'s `dy` sub-slot.
fn emit_cp_dy(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    ring: ConvCpRing,
    dys: &[String],
    slot_reg: &str,
    gate: Option<&str>,
    tag: &str,
) {
    body.push("setp.lt.u32 %p_in, %r_pos, %r_T;".into());
    if let Some(gate) = gate {
        body.push(format!("and.pred %p_in, %p_in, {gate};"));
    }
    body.push("and.pred %p_ld, %p_in, %p_live;".into());
    body.push("selp.u32 %r_cpos, %r_pos, 0, %p_in;".into());
    body.push(format!("selp.u32 %r_cpsz, {}, 0, %p_ld;", ring.cp_bytes));
    body.push(format!("mad.lo.u32 %r_xsa, {slot_reg}, {}, %r_dybase;", ring.stage_stride));
    let cp_op = if ring.cp_bytes == 16 { "cp.async.cg.shared.global" } else { "cp.async.ca.shared.global" };
    let branched = spec.pieces.len() > 1;
    for (index, (dy_reg, piece)) in dys.iter().zip(&spec.pieces).enumerate() {
        if branched {
            body.push(format!("@!%p_g{index} bra L_{tag}_CPDY{index};"));
        }
        emit_token_ptr(body, dy_reg, "%r_cpos", piece.width, "%rd_clsafe", piece.out_dtype.element_bytes());
        body.push(format!("{cp_op} [%r_xsa], [%rd_ptr], {}, %r_cpsz;", ring.cp_bytes));
        if branched {
            body.push(format!("L_{tag}_CPDY{index}:"));
        }
    }
}

/// Loads `ring.cp_bytes` (8 or 16 B) of packed 16-bit elements from `base_reg` at `slot_reg` into `words`.
fn emit_ring_load_words(body: &mut Vec<String>, ring: ConvCpRing, base_reg: &str, slot_reg: &str, words: &[&str]) {
    body.push(format!("mad.lo.u32 %r_xsa, {slot_reg}, {}, {base_reg};", ring.stage_stride));
    if ring.cp_bytes == 16 {
        body.push(format!("ld.shared.v4.b32 {{{}, {}, {}, {}}}, [%r_xsa];", words[0], words[1], words[2], words[3]));
    } else {
        body.push(format!("ld.shared.v2.b32 {{{}, {}}}, [%r_xsa];", words[0], words[1]));
    }
}

/// Computes `pre[0..vec]` from packed 16-bit window registers `packed_window[0..=hist][0..vec/2]`.
fn emit_packed_preactivation(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    packed_window: &[Vec<String>],
    taps: &[Vec<String>],
    bias: &[String],
    pre: &[String],
) {
    let hist = (spec.req.conv_width - 1) as usize;
    let pairs = pre.len() / 2;
    for j in 0..=hist {
        for p in 0..pairs {
            let v0 = 2 * p;
            let v1 = v0 + 1;
            emit_widened(body, &packed_window[j][p], "%f_wx0", Some(&"%f_wx1".to_string()), spec.io_dtype);
            if spec.has_documents && j < hist {
                body.push(format!("selp.f32 %f_wx0, %f_wx0, 0f00000000, %p_m{j};"));
                body.push(format!("selp.f32 %f_wx1, %f_wx1, 0f00000000, %p_m{j};"));
            }
            if j == 0 {
                body.push(format!("mul.f32 {}, %f_wx0, {};", pre[v0], taps[v0][0]));
                body.push(format!("mul.f32 {}, %f_wx1, {};", pre[v1], taps[v1][0]));
            } else {
                body.push(format!("fma.rn.f32 {}, %f_wx0, {}, {};", pre[v0], taps[v0][j], pre[v0]));
                body.push(format!("fma.rn.f32 {}, %f_wx1, {}, {};", pre[v1], taps[v1][j], pre[v1]));
            }
        }
    }
    if spec.req.has_bias {
        for (out, b) in pre.iter().zip(bias) {
            body.push(format!("add.f32 {out}, {out}, {b};"));
        }
    }
}

/// Each channel's pre-activation into `pre` from the window (its `K` inputs, oldest first, the current last)
/// and the taps: the products summed tap by tap from the oldest, an input of another document zero
/// (`%p_m{j}`), then the bias.
fn emit_preactivation(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    window: &[Vec<String>],
    taps: &[Vec<String>],
    bias: &[String],
    pre: &[String],
) {
    let hist = (spec.req.conv_width - 1) as usize;
    for (v, out) in pre.iter().enumerate() {
        for j in 0..=hist {
            let mut input = window[v][j].clone();
            if spec.has_documents && j < hist {
                body.push(format!("selp.f32 %f_xm, {input}, 0f00000000, %p_m{j};"));
                input = "%f_xm".into();
            }
            if j == 0 {
                body.push(format!("mul.f32 {out}, {input}, {};", taps[v][j]));
            } else {
                body.push(format!("fma.rn.f32 {out}, {input}, {}, {out};", taps[v][j]));
            }
        }
        if spec.req.has_bias {
            body.push(format!("add.f32 {out}, {out}, {};", bias[v]));
        }
    }
}

/// Each channel's pre-activation into `pre` of a streamed walk (`ConvLayout::streamed`) at token `%r_t` (the
/// row's where `%p_tok`): its `K` inputs and taps read from memory a tap at a time from the oldest (`%rd_wrow`
/// the channel's taps), an input of another document zero, each product added as the held walk's
/// (`emit_preactivation`), then the bias.
fn emit_streamed_preactivation(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    inputs: &[Vec<String>],
    bias: &[String],
    pre: &[String],
    tag: &str,
) {
    let req = spec.req;
    let (count, hist) = (req.conv_width, req.conv_width - 1);
    for a in pre {
        body.push(format!("mov.f32 {a}, 0f00000000;"));
    }
    if spec.has_documents {
        body.push("mov.u32 %r_dcur, %r_dfirst;".into());
        emit_mask_ptr(body, "%rd_docs", "%r_t");
        body.push("@%p_tok ld.global.u32 %r_dcur, [%rd_ptr];".into());
    }
    body.push("mov.u32 %r_j, 0;".into());
    body.push(format!("L_{tag}_J:"));
    body.push(format!("sub.u32 %r_pos, %r_t, {hist};"));
    body.push("add.u32 %r_pos, %r_pos, %r_j;".into());
    emit_window_input(body, spec, inputs, &["%r_dpos".to_string()], 0);
    if spec.has_documents {
        body.push("setp.eq.u32 %p_m0, %r_dpos, %r_dcur;".into());
        for lane in inputs {
            body.push(format!("selp.f32 {}, {}, 0f00000000, %p_m0;", lane[0], lane[0]));
        }
    }
    let factors: Vec<String> = inputs.iter().map(|lane| lane[0].clone()).collect();
    emit_tap_fma(body, spec, "%r_j", &factors, pre);
    body.push("add.u32 %r_j, %r_j, 1;".into());
    body.push(format!("setp.lt.u32 %p_more, %r_j, {count};"));
    body.push(format!("@%p_more bra L_{tag}_J;"));
    if req.has_bias {
        for (a, b) in pre.iter().zip(bias) {
            body.push(format!("add.f32 {a}, {a}, {b};"));
        }
    }
}

/// The current token's document `%r_d{hist}` and, of each earlier input of the window, whether it is the
/// token's (`%p_m{j}`).
fn emit_document_masks(body: &mut Vec<String>, docs: &[String]) {
    let hist = docs.len() - 1;
    emit_mask_ptr(body, "%rd_docs", "%r_t");
    body.push(format!("ld.global.u32 {}, [%rd_ptr];", docs[hist]));
    for (j, doc) in docs.iter().enumerate().take(hist) {
        body.push(format!("setp.eq.u32 %p_m{j}, {doc}, {};", docs[hist]));
    }
}

/// Emits a causal depthwise conv1d forward kernel (`ConvLayout`): `x [B, T, C]`, fp32 `w [C, K]`, and each of
/// the spec's pieces' output `[B, T, width]`, with its optional bias, silu, `state_in`/`state_out [B, K - 1, C]`,
/// `valid` and `documents` `[B, T]` and normalized heads.
pub fn emit_depthwise_conv1d_fwd_ptx(
    spec: DepthwiseConv1dSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_depthwise_conv1d_fwd_ptx_with_facts(spec, facts)
}

/// Plans the conv forward of `spec` against explicit hardware `facts` without emitting PTX: its layout
/// (`derive_conv1d_layout`), name, parameters and formal ABI, legalized.
pub fn plan_depthwise_conv1d_fwd_with_facts(
    spec: DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    conv1d_fwd_planned(&spec, facts).map(|(planned, _)| planned)
}

fn conv1d_symbol(
    dir: &str,
    spec: &DepthwiseConv1dSpec,
    layout: &ConvLayout,
    mut spec_key: String,
    state_tags: (&str, &str),
) -> String {
    let req = spec.req;
    for &(flag, tag) in &[
        (layout.streamed, "_s"),
        (req.has_bias, "_b"),
        (req.has_silu, "_silu"),
        (req.has_state_in, state_tags.0),
        (req.has_state_out, state_tags.1),
        (spec.has_valid, "_val"),
        (spec.has_documents, "_doc"),
        (req.accurate, "_acc"),
        (req.uses_pdl, "_pdl"),
    ] {
        if flag {
            spec_key.push_str(tag);
        }
    }
    for piece in &spec.pieces {
        spec_key.push_str(&format!("_p{}", piece.width));
        if piece.head != 0 {
            spec_key.push_str(&format!("h{}", piece.head));
        }
        if piece.out_dtype != spec.io_dtype {
            spec_key.push_str(&format!("o{}", piece.out_dtype.tag()));
        }
    }
    if spec.pieces.iter().any(|piece| piece.head != 0) && spec.norm_eps_bits != 1e-6f32.to_bits() {
        spec_key.push_str(&format!("_e{:08x}", spec.norm_eps_bits));
    }
    spec_key.push_str(&spec.params_tag());
    spec_key.push('_');
    spec_key.push_str(&spec.target_sm.to_string());
    crate::codegen::ir::kernel_symbol(
        &format!("rime_rec_conv1d_{dir}_{}", spec.io_dtype.tag()),
        &spec_key,
    )
}

fn conv1d_fwd_planned(
    spec: &DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ConvLayout), RecurrencePlanError> {
    if !matches!(spec.req.kind, RecurrenceKernelKind::DepthwiseConv1dFwd) || facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if spec.io_dtype.to_mma_dtype() != spec.req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    let layout = derive_conv1d_layout(spec, facts, false)?;
    let req = spec.req;
    let (count, channels) = (req.conv_width, req.value_dim);
    let hist = count - 1;
    let (threads, vec) = (layout.threads, layout.vec);
    if hist == 0 && (req.has_state_in || req.has_state_out) {
        return Err(RecurrencePlanError::InvalidConvWidth);
    }

    let base_key = format!(
        "rime_rec_conv1d_fwd_{}_w{count}_t{threads}_v{vec}_n{}",
        spec.io_dtype.tag(),
        layout.tokens,
    );
    let kernel_name = conv1d_symbol("fwd", spec, &layout, base_key, ("_sin", "_sout"));

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_t = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let fixed_c = DimConstraint::Fixed(channels.into());
    let held = DimConstraint::Fixed(hist.into());
    let mut params = Vec::new();
    let mut param_roles = Vec::new();
    let mut scalar_rules = Vec::new();
    let mut arg_specs = Vec::new();
    let mut ret_specs = Vec::new();
    let mut arg = |name: &str, spec_: FormalBufferSpec| {
        params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(spec_);
    };
    arg("p_x", FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [d_any, d_any, fixed_c, d_any, d_any], same_dtype_as_arg: None });
    arg("p_w", FormalBufferSpec { dtype_mask: dtype_bit(io_to_buffer_dtype(spec.taps_dtype)), rank: Some(2), dims: [fixed_c, DimConstraint::Fixed(count.into()), d_any, d_any, d_any], same_dtype_as_arg: None });
    if req.has_bias {
        arg("p_bias", FormalBufferSpec { dtype_mask: dtype_bit(io_to_buffer_dtype(spec.bias_dtype)), rank: Some(1), dims: [fixed_c, d_any, d_any, d_any, d_any], same_dtype_as_arg: None });
    }
    if req.has_state_in {
        arg("p_state_in", FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, held, fixed_c, d_any, d_any], same_dtype_as_arg: Some(0) });
    }
    for (flag, name) in [(spec.has_valid, "p_valid"), (spec.has_documents, "p_documents")] {
        if flag {
            arg(name, FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, eq_t, d_any, d_any, d_any], same_dtype_as_arg: None });
        }
    }
    let mut ret = |name: String, spec_: FormalBufferSpec| {
        params.push(PtxParam { name, kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(spec_);
    };
    for (index, piece) in spec.pieces.iter().enumerate() {
        ret(format!("p_out{index}"), FormalBufferSpec {
            dtype_mask: dtype_bit(io_to_buffer_dtype(piece.out_dtype)),
            rank: Some(3),
            dims: [eq_b, eq_t, DimConstraint::Fixed(piece.width.into()), d_any, d_any],
            same_dtype_as_arg: None,
        });
    }
    if req.has_state_out {
        ret("p_state_out".into(), FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, held, fixed_c, d_any, d_any], same_dtype_as_arg: Some(0) });
    }
    for name in ["p_batch", "p_seq", "p_channels"] {
        params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
    }
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 2 },
    ]);
    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: layout.tokens, mul: layout.blocks },
            GridDimRule::Fixed(1),
        ],
        smem_bytes: layout.smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let planned = plan_conv_kernel(spec.target_sm, facts, req, &layout, kernel_name, params, formal_abi)?;
    Ok((planned, layout))
}

/// `emit_depthwise_conv1d_fwd_ptx` against explicit hardware `facts` (`facts.target_sm == spec.target_sm`).
pub fn emit_depthwise_conv1d_fwd_ptx_with_facts(
    spec: DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let (planned, layout) = conv1d_fwd_planned(&spec, facts)?;
    let req = spec.req;
    let (count, channels, eb) = (req.conv_width, req.value_dim, spec.io_dtype.element_bytes());
    let hist = count - 1;
    let (threads, vec) = (layout.threads, layout.vec);

    // A streamed walk holds no taps and no window; a `cp.async` ring walk holds taps in registers and
    // keeps the `K`-tap input window in per-thread SMEM slots (`0` window registers).
    let held = if layout.streamed { 0 } else { count };
    let held_window = if layout.streamed || layout.cp_ring.is_some() { 0 } else { count };
    let taps = lane_names("%f_w", vec, held);
    let window = lane_names("%f_x", vec, held_window);
    let packed_window: Vec<Vec<String>> = if layout.cp_ring.is_some() {
        (0..count as usize)
            .map(|j| (0..(vec / 2) as usize).map(|p| format!("%b_pw{j}_{p}")).collect())
            .collect()
    } else {
        Vec::new()
    };
    let streamed = lane_names("%f_xs", vec, 1);
    let bias: Vec<String> = (0..vec).map(|v| format!("%f_b{v}")).collect();
    let pre: Vec<String> = (0..vec).map(|v| format!("%f_a{v}")).collect();
    let docs: Vec<String> = (0..held).map(|j| format!("%r_d{j}")).collect();

    let mut body = Vec::with_capacity(512);
    body.push("// Stage 4 causal depthwise conv1d forward: a span of a row's tokens a program".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    let mut pointers = vec!["p_x", "p_w"];
    let mut registers = vec!["%rd_x", "%rd_w"];
    for (flag, param, reg) in [
        (req.has_bias, "p_bias", "%rd_bias"),
        (req.has_state_in, "p_state_in", "%rd_sin"),
        (req.has_state_out, "p_state_out", "%rd_sout"),
        (spec.has_valid, "p_valid", "%rd_valid"),
        (spec.has_documents, "p_documents", "%rd_docs"),
    ] {
        if flag {
            pointers.push(param);
            registers.push(reg);
        }
    }
    for (param, reg) in pointers.iter().zip(&registers) {
        body.push(format!("ld.param.u64 {reg}, [{param}];"));
        body.push(format!("cvta.to.global.u64 {reg}, {reg};"));
    }
    let outs: Vec<String> = (0..spec.pieces.len()).map(|index| format!("%rd_out{index}")).collect();
    for (index, out) in outs.iter().enumerate() {
        body.push(format!("ld.param.u64 {out}, [p_out{index}];"));
        body.push(format!("cvta.to.global.u64 {out}, {out};"));
    }
    emit_program_tokens(&mut body, &layout, hist);
    if spec.has_documents {
        body.push("mad.lo.u64 %rd_ptr, %rd_row, 4, %rd_docs;".into());
        body.push("ld.global.u32 %r_dfirst, [%rd_ptr];".into());
    }
    if layout.smem_bytes != 0 {
        body.push("mov.u64 %rd_el, smem_conv;".into());
        body.push("cvt.u32.u64 %r_smem, %rd_el;".into());
        body.push("mov.u32 %r_phase, 0;".into());
    }
    emit_block_channels(&mut body, &spec, &layout);
    if let Some(ring) = layout.cp_ring {
        body.push("selp.u32 %r_csafe, %r_c, 0, %p_live;".into());
        body.push("cvt.u64.u32 %rd_csafe, %r_csafe;".into());
        body.push(format!("mad.lo.u32 %r_xbase, %r_tid, {}, %r_smem;", ring.cp_bytes));
        if ring.ring_off != 0 {
            body.push(format!("add.u32 %r_xbase, %r_xbase, {};", ring.ring_off));
        }
    }
    emit_piece_dispatch(&mut body, &layout, spec.pieces.len());

    for (index, piece) in spec.pieces.iter().enumerate() {
        let tag = format!("P{index}");
        body.push(format!("L_{tag}:"));
        if layout.streamed {
            emit_taps(&mut body, &spec, &vec![Vec::new(); vec as usize], req.has_bias.then_some(&bias[..]));
            emit_taps_row(&mut body, &spec);
        } else if let Some(ring) = layout.cp_ring {
            emit_taps(&mut body, &spec, &taps, req.has_bias.then_some(&bias[..]));
            let prefill = ring.stages - 1;
            // Load initial `hist` history taps directly into packed `b32` registers (never enters the 4-stage `cp.async` ring).
            for j in 0..hist as usize {
                body.push(format!("sub.u32 %r_pos, %r_t0, {};", hist as usize - j));
                let pw_refs: Vec<&str> = packed_window[j].iter().map(String::as_str).collect();
                emit_window_fetch(&mut body, &spec, &pw_refs, &pre, &docs[j], None);
            }
            // Prefill `stages - 1 = 3` tokens (`t0, t0+1, t0+2`) into ring slots `0, 1, 2`.
            for p in 0..prefill {
                body.push(format!("add.u32 %r_pos, %r_t0, {p};"));
                body.push("setp.lt.u32 %p_pf, %r_pos, %r_t1;".into());
                body.push(format!("mov.u32 %r_xs, {p};"));
                emit_cp_window(&mut body, &spec, ring, "%r_xs", Some("%p_pf"));
                body.push("cp.async.commit_group;".into());
            }
            body.push("mov.u32 %r_rslot, 0;".into());
        } else {
            emit_taps(&mut body, &spec, &taps, req.has_bias.then_some(&bias[..]));
            for j in 0..hist as usize {
                body.push(format!("sub.u32 %r_pos, %r_t0, {};", hist as usize - j));
                emit_window_input(&mut body, &spec, &window, &docs, j);
            }
        }
        body.push("mov.u32 %r_t, %r_t0;".into());
        body.push(format!("L_{tag}_T:"));
        body.push("setp.lt.u32 %p_tok, %r_t, %r_t1;".into());
        body.push(format!("@!%p_tok bra L_{tag}_TE;"));
        if layout.streamed {
            emit_streamed_preactivation(&mut body, &spec, &streamed, &bias, &pre, &tag);
        } else if let Some(ring) = layout.cp_ring {
            let mask = ring.stages - 1;
            let prefill = ring.stages - 1;
            // Issue `t + 3` into `(rslot + 3) & 3` BEFORE waiting on `t`, keeping 3 groups in flight
            // and satisfying exact 4-stage turnover (`i + 4 <= j + 1`).
            body.push(format!("add.u32 %r_pos, %r_t, {prefill};"));
            body.push("setp.lt.u32 %p_pf, %r_pos, %r_t1;".into());
            body.push(format!("add.u32 %r_xs, %r_rslot, {prefill};"));
            body.push(format!("and.b32 %r_xs, %r_xs, {mask};"));
            emit_cp_window(&mut body, &spec, ring, "%r_xs", Some("%p_pf"));
            body.push("cp.async.commit_group;".into());
            body.push(format!("cp.async.wait_group {prefill};"));
            let cur_refs: Vec<&str> = packed_window[hist as usize].iter().map(String::as_str).collect();
            emit_ring_load_words(&mut body, ring, "%r_xbase", "%r_rslot", &cur_refs);
            if spec.has_documents {
                emit_document_masks(&mut body, &docs);
            }
            emit_packed_preactivation(&mut body, &spec, &packed_window, &taps, &bias, &pre);
        } else {
            emit_token_ptr(&mut body, "%rd_x", "%r_t", channels, "%rd_c", eb);
            emit_lanes_load(&mut body, &at(&window, hist as usize), spec.io_dtype, "%p_live");
            if spec.has_documents {
                emit_document_masks(&mut body, &docs);
            }
            emit_preactivation(&mut body, &spec, &window, &taps, &bias, &pre);
        }
        if req.has_silu {
            for a in &pre {
                emit_gate_act_f32(&mut body, a, a, None, GateActivation::Silu, req.accurate);
            }
        }
        if let Some(sum) = layout.sums[index] {
            body.push(format!("mul.f32 %f_ss, {}, {};", pre[0], pre[0]));
            for a in &pre[1..] {
                body.push(format!("fma.rn.f32 %f_ss, {a}, {a}, %f_ss;"));
            }
            emit_head_sum(&mut body, sum, "%f_ss", "%f_tot", threads);
            emit_inverse_norm(&mut body, "%f_tot", spec.norm_eps_bits, req.accurate);
            for a in &pre {
                body.push(format!("mul.f32 {a}, {a}, %f_inv;"));
            }
        }
        // An invalid token's output zero, its heads normalized or not (a whole token's are, at any eps).
        if spec.has_valid {
            emit_mask_ptr(&mut body, "%rd_valid", "%r_t");
            body.push("ld.global.u32 %r_val, [%rd_ptr];".into());
            body.push("setp.ne.u32 %p_val, %r_val, 0;".into());
            for a in &pre {
                body.push(format!("selp.f32 {a}, {a}, 0f00000000, %p_val;"));
            }
        }
        emit_token_ptr(&mut body, &outs[index], "%r_t", piece.width, "%rd_cl", piece.out_dtype.element_bytes());
        emit_lanes_store(&mut body, &pre, piece.out_dtype, "%p_live");
        if let Some(ring) = layout.cp_ring {
            let mask = ring.stages - 1;
            for j in 0..hist as usize {
                for p in 0..(vec / 2) as usize {
                    body.push(format!("mov.b32 {}, {};", packed_window[j][p], packed_window[j + 1][p]));
                }
                if spec.has_documents {
                    body.push(format!("mov.u32 {}, {};", docs[j], docs[j + 1]));
                }
            }
            body.push("add.u32 %r_rslot, %r_rslot, 1;".into());
            body.push(format!("and.b32 %r_rslot, %r_rslot, {mask};"));
        } else {
            for j in 0..if layout.streamed { 0 } else { hist as usize } {
                for lane in &window {
                    body.push(format!("mov.f32 {}, {};", lane[j], lane[j + 1]));
                }
                if spec.has_documents {
                    body.push(format!("mov.u32 {}, {};", docs[j], docs[j + 1]));
                }
            }
        }
        body.push("add.u32 %r_t, %r_t, 1;".into());
        body.push(format!("bra L_{tag}_T;"));
        body.push(format!("L_{tag}_TE:"));
        if layout.cp_ring.is_some() {
            body.push("cp.async.wait_group 0;".into());
        }
        if req.has_state_out {
            // The window after the row's last token, the last span's alone: held, or read again where streamed.
            body.push("setp.eq.u32 %p_last, %r_t1, %r_T;".into());
            if layout.streamed {
                body.push("not.pred %p_ld, %p_last;".into());
                body.push(format!("@%p_ld bra L_{tag}_SE;"));
                body.push("mov.u32 %r_j, 0;".into());
                body.push(format!("L_{tag}_S:"));
                body.push(format!("sub.u32 %r_pos, %r_T, {hist};"));
                body.push("add.u32 %r_pos, %r_pos, %r_j;".into());
                emit_window_input(&mut body, &spec, &streamed, &["%r_dpos".to_string()], 0);
                body.push("cvt.u64.u32 %rd_j, %r_j;".into());
                emit_slot_ptr(&mut body, "%rd_sout", "%rd_j", channels, "%rd_c", eb);
                emit_lanes_store(&mut body, &at(&streamed, 0), spec.io_dtype, "%p_live");
                body.push("add.u32 %r_j, %r_j, 1;".into());
                body.push(format!("setp.lt.u32 %p_more, %r_j, {hist};"));
                body.push(format!("@%p_more bra L_{tag}_S;"));
                body.push(format!("L_{tag}_SE:"));
            } else if let Some(ring) = layout.cp_ring {
                body.push("and.pred %p_ld, %p_last, %p_live;".into());
                for j in 0..hist as usize {
                    emit_slot_ptr(&mut body, "%rd_sout", &j.to_string(), channels, "%rd_c", eb);
                    let pw = &packed_window[j];
                    if ring.cp_bytes == 16 {
                        body.push(format!("@%p_ld st.global.v4.b32 [%rd_ptr], {{{}, {}, {}, {}}};", pw[0], pw[1], pw[2], pw[3]));
                    } else {
                        body.push(format!("@%p_ld st.global.v2.b32 [%rd_ptr], {{{}, {}}};", pw[0], pw[1]));
                    }
                }
            } else {
                body.push("and.pred %p_ld, %p_last, %p_live;".into());
                for j in 0..hist as usize {
                    emit_slot_ptr(&mut body, "%rd_sout", &j.to_string(), channels, "%rd_c", eb);
                    emit_lanes_store(&mut body, &at(&window, j), spec.io_dtype, "%p_ld");
                }
            }
        }
        body.push("bra L_EXIT;".into());
    }
    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut f32_names: Vec<String> = [taps.concat(), window.concat(), streamed.concat(), pre.clone()].concat();
    if req.has_bias {
        f32_names.extend(bias.iter().cloned());
    }
    f32_names.extend(
        ["%f_xm", "%f_tw", "%f_ss", "%f_tot", "%f_inv", "%f_shfl", "%f_sig_tmp", "%f_one_m_sig", "%f_wx0", "%f_wx1"].map(String::from),
    );
    let mut u32_names: Vec<String> = [
        "%r_B", "%r_T", "%r_C", "%r_tid", "%r_x", "%r_blk", "%r_span", "%r_b", "%r_t0", "%r_t1", "%r_t",
        "%r_pos", "%r_slot", "%r_fb", "%r_st", "%r_w", "%r_lb", "%r_cl", "%r_c", "%r_cvt", "%r_dfirst", "%r_val",
        "%r_smem", "%r_phase", "%r_soff", "%r_saddr", "%r_gi", "%r_j", "%r_dcur", "%r_dpos",
        "%r_csafe", "%r_cpos", "%r_cslot", "%r_cpsz", "%r_xbase", "%r_xsa", "%r_xs", "%r_rslot",
    ]
    .map(String::from)
    .to_vec();
    u32_names.extend(docs.iter().cloned());
    let mut pred_names: Vec<String> = ["%p_lead", "%p_oob", "%p_tok", "%p_sig_zero", "%p_live", "%p_in", "%p_held", "%p_ld",
        "%p_sel", "%p_val", "%p_last", "%p_more", "%p_pf"].map(String::from).to_vec();
    pred_names.extend((0..hist.max(1)).map(|j| format!("%p_m{j}")));
    let mut u64_names: Vec<String> = [
        "%rd_x", "%rd_w", "%rd_bias", "%rd_sin", "%rd_sout", "%rd_valid", "%rd_docs", "%rd_row", "%rd_srow",
        "%rd_c", "%rd_cl", "%rd_csafe", "%rd_el", "%rd_ptr", "%rd_slot", "%rd_held", "%rd_wrow", "%rd_j",
    ]
    .map(String::from)
    .to_vec();
    u64_names.extend(outs.iter().cloned());
    let mut reg_decls = lane_registers(pred_names, u32_names, u64_names, f32_names);
    if !packed_window.is_empty() {
        let pw_names: Vec<String> = packed_window.concat();
        reg_decls.push(PtxRegDecl::Named { ty: PtxType::B32, names: pw_names });
    }
    let min_cta = if layout.cp_ring.is_some() {
        let smem_cap = facts.max_smem_bytes / (layout.smem_bytes.saturating_add(1024));
        let thr_cap = facts.resident_threads / threads;
        let est_regs = if !req.has_bias && !spec.has_documents && vec <= 8 && count <= 4 { 80 } else { 96 };
        let reg_cap = facts.block_registers / (threads * est_regs);
        smem_cap.min(thr_cap).min(reg_cap).min(3).max(1)
    } else {
        1
    };
    finalize_planned_recurrence_kernel(Emitter::Conv1d, facts, planned, min_cta,
                                       (layout.smem_bytes != 0).then(|| "smem_conv".into()), reg_decls, body)
}

/// A forward program's row, span and channel block, from `%ctaid.x` (the row) and `%ctaid.y` (a span's blocks,
/// then the spans): `%r_t0..%r_t1` its tokens, `%rd_row` `b T` and `%rd_srow` `b (K - 1)`.
fn emit_program_tokens(body: &mut Vec<String>, layout: &ConvLayout, hist: u32) {
    body.push("ld.param.u32 %r_B, [p_batch];".into());
    body.push("ld.param.u32 %r_T, [p_seq];".into());
    body.push("ld.param.u32 %r_C, [p_channels];".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_b, %ctaid.x;".into());
    body.push("mov.u32 %r_x, %ctaid.y;".into());
    body.push(format!("div.u32 %r_span, %r_x, {};", layout.blocks));
    body.push(format!("rem.u32 %r_blk, %r_x, {};", layout.blocks));
    body.push(format!("mul.lo.u32 %r_t0, %r_span, {};", layout.tokens));
    body.push("setp.ge.u32 %p_oob, %r_t0, %r_T;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    // Its span's end, clipped to the row's before it is added.
    body.push("sub.u32 %r_t1, %r_T, %r_t0;".into());
    body.push(format!("min.u32 %r_t1, %r_t1, {};", layout.tokens));
    body.push("add.u32 %r_t1, %r_t1, %r_t0;".into());
    body.push("mul.wide.u32 %rd_row, %r_b, %r_T;".into());
    body.push(format!("mul.wide.u32 %rd_srow, %r_b, {hist};"));
}

/// Jumps to the walk of the piece whose blocks hold the program's (`%r_blk`), `L_P{index}`.
fn emit_piece_dispatch(body: &mut Vec<String>, layout: &ConvLayout, pieces: usize) {
    for index in 0..pieces - 1 {
        body.push(format!("setp.lt.u32 %p_sel, %r_blk, {};", layout.first_blocks[index + 1]));
        body.push(format!("@%p_sel bra L_P{index};"));
    }
    body.push(format!("bra L_P{};", pieces - 1));
}


/// Legalizes a conv kernel of `layout`: its plan, no PTX emitted (`finalize_planned_recurrence_kernel`
/// certifies its body).
fn plan_conv_kernel(
    target_sm: TargetSm,
    facts: NvidiaTargetFacts,
    req: RecurrencePlanRequest,
    layout: &ConvLayout,
    kernel_name: String,
    params: Vec<PtxParam>,
    formal_abi: FormalKernelAbi,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    let launch = LaneLaunch { dtype: req.dtype, threads: layout.threads, smem_bytes: layout.smem_bytes, uses_pdl: req.uses_pdl };
    plan_lane_kernel(target_sm, facts, launch, kernel_name, params, formal_abi)
}
/// The tap and bias sums a backward program writes to its scratch (`ConvScratch`): its taps' `K`, then its
/// bias's where the conv has one.
pub fn conv1d_sum_slots(req: RecurrencePlanRequest) -> u32 {
    req.conv_width + u32::from(req.has_bias)
}

/// A conv backward's scratch buffers (`conv1d_scratch`), each a row a program's slot of its channel block's
/// `threads vec` channels, fp32, past a piece's last channel zero, the programs `(b spans + span) blocks + blk`
/// in order: each program's tap and bias sums, `[B spans blocks, slots, threads vec]` (`conv1d_sum_slots`), which
/// its walk writes whole and its second launch adds; and a streamed walk's slab of each program's tokens'
/// pre-activation gradients, `[B spans blocks, tokens + K - 1, threads vec]` (`emit_streamed_backward`), which
/// the walk writes whole (a row's last span's rows past its tokens zeros) and reads back, none (zero bytes)
/// where the walk holds them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvScratch {
    pub sums_bytes: u64,
    pub slab_bytes: u64,
}

/// The scratch a backward of `layout` takes for `req` (`ConvScratch`), every size checked.
pub fn conv1d_scratch(req: RecurrencePlanRequest, layout: &ConvLayout) -> Result<ConvScratch, RecurrencePlanError> {
    // `[B spans blocks, rows, threads vec]` fp32.
    let bytes = |rows: u64| {
        u64::from(req.batch)
            .checked_mul(u64::from(layout.spans))?
            .checked_mul(u64::from(layout.blocks))?
            .checked_mul(rows)?
            .checked_mul(block_row_bytes(layout))
    };
    let sums_bytes = bytes(conv1d_sum_slots(req).into()).ok_or(RecurrencePlanError::InvalidDimensions)?;
    let slab_rows = u64::from(layout.tokens) + u64::from(req.conv_width) - 1;
    let slab_bytes = if layout.streamed {
        bytes(slab_rows).ok_or(RecurrencePlanError::InvalidDimensions)?
    } else {
        0
    };
    Ok(ConvScratch { sums_bytes, slab_bytes })
}

/// `sum += term`, compensated where `comp` names its compensation (Kahan: `sum - comp` the total).
fn emit_accumulate(body: &mut Vec<String>, sum: &str, comp: Option<&str>, term: &str) {
    match comp {
        None => body.push(format!("add.f32 {sum}, {sum}, {term};")),
        Some(comp) => {
            body.push(format!("sub.f32 %f_ky, {term}, {comp};"));
            body.push(format!("add.f32 %f_kt, {sum}, %f_ky;"));
            body.push(format!("sub.f32 {comp}, %f_kt, {sum};"));
            body.push(format!("sub.f32 {comp}, {comp}, %f_ky;"));
            body.push(format!("mov.f32 {sum}, %f_kt;"));
        }
    }
}

/// A backward walk's token's lanes: the activation, its slope, the output gradient and the pre-activation gradient.
#[derive(Clone, Copy)]
struct TokenLanes<'a> {
    act: &'a [String],
    slope: &'a [String],
    dy: &'a [String],
    dpre: &'a [String],
}

/// The words a backward token's 16-bit output gradient lands in (`emit_dy_fetch`) until its gradient reads it.
const DY_WORDS: [&str; 4] = ["%b_dy0", "%b_dy1", "%b_dy2", "%b_dy3"];

/// The words the held backward walk's next input lands in (`emit_window_fetch`) until the walk moves to it.
const NEXT_WORDS: [&str; 4] = ["%b_nx0", "%b_nx1", "%b_nx2", "%b_nx3"];

/// Issues token `%r_t`'s output gradient of the program's piece (its output gradient at `dys`, `%p_dy`: the
/// thread's channels live and the token the row's, zero past it) into `dy` or `DY_WORDS`, each piece's behind the
/// branch the programs of the other pieces take (`%p_g{index}`), and its `valid` flag into `%r_val`, without
/// waiting on either (`emit_lanes_fetch`): the token's pre-activation hides their latency before
/// `emit_token_gradient` reads them.
fn emit_dy_fetch(body: &mut Vec<String>, spec: &DepthwiseConv1dSpec, dys: &[String], dy: &[String], tag: &str) {
    let branched = spec.pieces.len() > 1;
    for (index, (dys, piece)) in dys.iter().zip(&spec.pieces).enumerate() {
        if branched {
            body.push(format!("@!%p_g{index} bra L_{tag}_F{index};"));
        }
        emit_token_ptr(body, dys, "%r_t", piece.width, "%rd_cl", piece.out_dtype.element_bytes());
        emit_lanes_fetch(body, &DY_WORDS, dy, piece.out_dtype, "%p_dy");
        if branched {
            body.push(format!("L_{tag}_F{index}:"));
        }
    }
    if spec.has_valid {
        emit_mask_ptr(body, "%rd_valid", "%r_t");
        body.push("mov.u32 %r_val, 0;".into());
        body.push("@%p_tok ld.global.u32 %r_val, [%rd_ptr];".into());
    }
}

/// `lanes.dpre`, token `%r_t`'s pre-activation gradient of piece `index` from its activation and slope
/// (`lanes.act`, `lanes.slope`): its output gradient (`emit_dy_fetch`'s), zero where `valid` is not, through the
/// piece's normalized head where it has one (the activation normalized in place), then the activation's slope.
fn emit_token_gradient(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    layout: &ConvLayout,
    index: usize,
    lanes: TokenLanes<'_>,
) {
    let piece = &spec.pieces[index];
    let (act, dy) = (lanes.act, lanes.dy);
    emit_lanes_widen(body, &DY_WORDS, dy, piece.out_dtype);
    if spec.has_valid {
        body.push("setp.ne.u32 %p_val, %r_val, 0;".into());
        for g in dy {
            body.push(format!("selp.f32 {g}, {g}, 0f00000000, %p_val;"));
        }
    }
    // Through a normalized head: `da = r (dy - u (u . dy))`, `u = y r`, `r = 1 / sqrt(y . y + eps)`.
    if let Some(sum) = layout.sums[index] {
        body.push(format!("mul.f32 %f_ss, {}, {};", act[0], act[0]));
        for a in &act[1..] {
            body.push(format!("fma.rn.f32 %f_ss, {a}, {a}, %f_ss;"));
        }
        emit_head_sum(body, sum, "%f_ss", "%f_tot", layout.threads);
        emit_inverse_norm(body, "%f_tot", spec.norm_eps_bits, spec.req.accurate);
        for a in act {
            body.push(format!("mul.f32 {a}, {a}, %f_inv;"));
        }
        body.push(format!("mul.f32 %f_ss, {}, {};", act[0], dy[0]));
        for (a, g) in act.iter().zip(dy).skip(1) {
            body.push(format!("fma.rn.f32 %f_ss, {a}, {g}, %f_ss;"));
        }
        emit_head_sum(body, sum, "%f_ss", "%f_tot", layout.threads);
        for (a, g) in act.iter().zip(dy) {
            body.push(format!("neg.f32 %f_tmp, {a};"));
            body.push(format!("fma.rn.f32 {g}, %f_tmp, %f_tot, {g};"));
            body.push(format!("mul.f32 {g}, {g}, %f_inv;"));
        }
    }
    for ((d, g), s) in lanes.dpre.iter().zip(dy).zip(lanes.slope) {
        if spec.req.has_silu {
            body.push(format!("mul.f32 {d}, {g}, {s};"));
        } else {
            body.push(format!("mov.f32 {d}, {g};"));
        }
        // A token past the row (a padded span's) or invalid has no gradient, selected after the head's sums:
        // its activation's norm may be zero, whose 0 x inf the selection keeps out of the carry.
        body.push(format!("selp.f32 {d}, {d}, 0f00000000, %p_tok;"));
        if spec.has_valid {
            body.push(format!("selp.f32 {d}, {d}, 0f00000000, %p_val;"));
        }
    }
}

/// Token `%r_t`'s pre-activation gradient (`emit_token_gradient`) of the program's piece: each piece's own work
/// (its output gradient's dtype, its head) behind a branch the programs of the other pieces take (`%p_g{index}`),
/// rejoining before the next, so the walk has one path to its scratch stores (`machine::affine`); a conv of one
/// piece branches nowhere.
fn emit_piece_gradients(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    layout: &ConvLayout,
    lanes: TokenLanes<'_>,
    tag: &str,
) {
    let branched = spec.pieces.len() > 1;
    for index in 0..spec.pieces.len() {
        if branched {
            body.push(format!("@!%p_g{index} bra L_{tag}_G{index};"));
        }
        emit_token_gradient(body, spec, layout, index, lanes);
        if branched {
            body.push(format!("L_{tag}_G{index}:"));
        }
    }
}

/// The thread's channels of the program's channel block `%r_blk` (`ConvLayout`), its piece chosen without a
/// branch: `%r_cl` (`%rd_cl`) its first channel in the piece, `%r_c` (`%rd_c`) in the conv, and `%p_live`
/// whether they lie in the piece.
fn emit_block_channels(body: &mut Vec<String>, spec: &DepthwiseConv1dSpec, layout: &ConvLayout) {
    body.push("mov.u32 %r_fb, 0;".into());
    body.push("mov.u32 %r_st, 0;".into());
    body.push(format!("mov.u32 %r_w, {};", spec.pieces[0].width));
    for (index, piece) in spec.pieces.iter().enumerate().skip(1) {
        body.push(format!("setp.ge.u32 %p_sel, %r_blk, {};", layout.first_blocks[index]));
        body.push(format!("selp.u32 %r_fb, {}, %r_fb, %p_sel;", layout.first_blocks[index]));
        body.push(format!("selp.u32 %r_st, {}, %r_st, %p_sel;", layout.starts[index]));
        body.push(format!("selp.u32 %r_w, {}, %r_w, %p_sel;", piece.width));
    }
    body.push("sub.u32 %r_lb, %r_blk, %r_fb;".into());
    body.push(format!("mad.lo.u32 %r_cl, %r_lb, {}, %r_tid;", layout.threads));
    body.push(format!("mul.lo.u32 %r_cl, %r_cl, {};", layout.vec));
    body.push("setp.lt.u32 %p_live, %r_cl, %r_w;".into());
    body.push("add.u32 %r_c, %r_cl, %r_st;".into());
    body.push("cvt.u64.u32 %rd_cl, %r_cl;".into());
    body.push("cvt.u64.u32 %rd_c, %r_c;".into());
}

/// The bytes of a program's row of the scratch (`ConvScratch`): its block's channels, fp32.
fn block_row_bytes(layout: &ConvLayout) -> u64 {
    u64::from(layout.threads) * u64::from(layout.vec) * 4
}

/// A backward program's row, span and channel block (`%ctaid.x`, `.y` and `.z`, its grid `[B, spans, blocks]`
/// whole, `conv1d_bwd_planned`): `%r_t0` its span's first token, `%rd_row` `b T`, `%rd_srow` `b (K - 1)`; its
/// channels (`emit_block_channels`) and `%p_g{index}` whether they are piece `index`'s; `%rd_prog` its place
/// among the programs, `(b spans + span) blocks + blk`, `%rd_lane` its thread's lanes' bytes into a row of the
/// scratch, and `%rd_sums` the thread's lanes of its first sum (`ConvScratch`). Each is the program's alone,
/// with no exit and no loop, so a scratch address is affine in the program (`machine::affine`).
fn emit_backward_program(body: &mut Vec<String>, spec: &DepthwiseConv1dSpec, layout: &ConvLayout) {
    let hist = spec.req.conv_width - 1;
    body.push("ld.param.u32 %r_B, [p_batch];".into());
    body.push("ld.param.u32 %r_T, [p_seq];".into());
    body.push("ld.param.u32 %r_C, [p_channels];".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_b, %ctaid.x;".into());
    body.push("mov.u32 %r_span, %ctaid.y;".into());
    body.push("mov.u32 %r_blk, %ctaid.z;".into());
    body.push(format!("mul.lo.u32 %r_t0, %r_span, {};", layout.tokens));
    body.push("mul.wide.u32 %rd_row, %r_b, %r_T;".into());
    body.push(format!("mul.wide.u32 %rd_srow, %r_b, {hist};"));
    emit_block_channels(body, spec, layout);
    if spec.pieces.len() > 1 {
        for index in 0..spec.pieces.len() {
            body.push(format!("setp.ge.u32 %p_sel, %r_blk, {};", layout.first_blocks[index]));
            body.push(format!("setp.lt.u32 %p_g{index}, %r_blk, {};", layout.first_blocks[index + 1]));
            body.push(format!("and.pred %p_g{index}, %p_g{index}, %p_sel;"));
        }
    }
    body.push(format!("mul.wide.u32 %rd_prog, %r_b, {};", layout.spans));
    body.push("cvt.u64.u32 %rd_el, %r_span;".into());
    body.push("add.u64 %rd_prog, %rd_prog, %rd_el;".into());
    body.push(format!("mul.lo.u64 %rd_prog, %rd_prog, {};", layout.blocks));
    body.push("cvt.u64.u32 %rd_el, %r_blk;".into());
    body.push("add.u64 %rd_prog, %rd_prog, %rd_el;".into());
    body.push(format!("mul.wide.u32 %rd_lane, %r_tid, {};", layout.vec * 4));
    body.push(format!(
        "mul.lo.u64 %rd_el, %rd_prog, {};",
        u64::from(conv1d_sum_slots(spec.req)) * block_row_bytes(layout)
    ));
    body.push("add.u64 %rd_el, %rd_el, %rd_lane;".into());
    body.push("add.u64 %rd_sums, %rd_scratch, %rd_el;".into());
}


/// `%rd_sl`: the thread's lanes of row `row` (a u32 register) of its program's slab (`%rd_slab`).
fn emit_slab_row(body: &mut Vec<String>, row: &str, layout: &ConvLayout) {
    body.push(format!("mul.wide.u32 %rd_el, {row}, {};", block_row_bytes(layout)));
    body.push("add.u64 %rd_sl, %rd_slab, %rd_el;".into());
}

/// A streamed backward walk's lanes beside its token's (`TokenLanes`): an input, the bias, the pre-activation,
/// the input gradient, the bias's sum and a tap's, each sum's compensation.
struct StreamedLanes<'a> {
    inputs: &'a [String],
    bias: &'a [String],
    pre: &'a [String],
    dx: &'a [String],
    bias_sums: &'a [String],
    bias_comps: &'a [String],
    sums: &'a [String],
    sum_comps: &'a [String],
}

/// A streamed backward walk (`ConvLayout::streamed`), its registers a channel's few whatever its taps: its taps
/// and inputs read from memory a tap at a time and its tokens' pre-activation gradients held in the program's
/// slab (`ConvScratch`, a row a token of the span and the `K - 1` past it, `%r_r` the token's place `t - t0`).
/// First each token's gradient from the walk's last, the span's own to the bias's sum; then each own token's
/// input gradient from those of the tokens whose windows read it; then each tap's sum over the span; then
/// `state_in`'s gradient, the row's first span's stored: each sum's terms in the held walk's order, so the two
/// walks agree to the bit. Every loop's count is the layout's, a token past the row's (the last span's) its
/// gradient zero, so every program writes its slab and sums whole on one path (`machine::affine`).
fn emit_streamed_backward(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    layout: &ConvLayout,
    dys: &[String],
    token: TokenLanes<'_>,
    lanes: &StreamedLanes<'_>,
) {
    let req = spec.req;
    let (count, hist, channels) = (req.conv_width, req.conv_width - 1, req.value_dim);
    let (eb, tokens, walked) = (spec.io_dtype.element_bytes(), layout.tokens, layout.tokens + req.conv_width - 1);
    let row_bytes = block_row_bytes(layout);
    let inputs: Vec<Vec<String>> = lanes.inputs.iter().map(|input| vec![input.clone()]).collect();
    emit_taps(body, spec, &vec![Vec::new(); lanes.bias.len()], req.has_bias.then_some(lanes.bias));
    emit_taps_row(body, spec);
    body.push(format!("mul.lo.u64 %rd_el, %rd_prog, {};", u64::from(walked) * row_bytes));
    body.push("add.u64 %rd_el, %rd_el, %rd_lane;".into());
    body.push("add.u64 %rd_slab, %rd_slabs, %rd_el;".into());
    for name in lanes.bias_sums.iter().chain(lanes.bias_comps) {
        body.push(format!("mov.f32 {name}, 0f00000000;"));
    }
    let token_of = |body: &mut Vec<String>| {
        body.push("add.u32 %r_t, %r_t0, %r_r;".into());
        body.push("setp.lt.u32 %p_tok, %r_t, %r_T;".into());
        body.push("and.pred %p_dy, %p_tok, %p_live;".into());
    };

    // Each token's pre-activation gradient to its slab row, from the walk's last; the span's own to the bias's sum.
    body.push(format!("mov.u32 %r_r, {};", walked - 1));
    body.push("L_A:".into());
    token_of(body);
    emit_dy_fetch(body, spec, dys, token.dy, "A");
    emit_streamed_preactivation(body, spec, &inputs, lanes.bias, lanes.pre, "A");
    for ((pre, act), slope) in lanes.pre.iter().zip(token.act).zip(token.slope) {
        if req.has_silu {
            emit_gate_act_f32(body, pre, act, Some(slope), GateActivation::Silu, req.accurate);
        } else {
            body.push(format!("mov.f32 {act}, {pre};"));
        }
    }
    emit_piece_gradients(body, spec, layout, token, "A");
    emit_slab_row(body, "%r_r", layout);
    emit_scratch_lanes(body, true, "%rd_sl", token.dpre);
    if req.has_bias {
        body.push(format!("setp.lt.u32 %p_own, %r_r, {tokens};"));
        body.push("@!%p_own bra L_AN;".into());
        for (v, d) in token.dpre.iter().enumerate() {
            emit_accumulate(body, &lanes.bias_sums[v], req.accurate.then_some(lanes.bias_comps[v].as_str()), d);
        }
        body.push("L_AN:".into());
    }
    body.push("setp.eq.u32 %p_done, %r_r, 0;".into());
    body.push("@%p_done bra L_AE;".into());
    body.push("sub.u32 %r_r, %r_r, 1;".into());
    body.push("bra L_A;".into());
    body.push("L_AE:".into());

    // Each own token's input gradient: the gradients of it and the `K - 1` tokens after it (slab rows `r..r + K -
    // 1`), each of its document, by the tap that reads it, then the `state_out` cotangent of the slot it lies in.
    body.push("mov.u32 %r_r, 0;".into());
    body.push("L_D:".into());
    token_of(body);
    if spec.has_documents {
        body.push("mov.u32 %r_dcur, %r_dfirst;".into());
        emit_mask_ptr(body, "%rd_docs", "%r_t");
        body.push("@%p_tok ld.global.u32 %r_dcur, [%rd_ptr];".into());
    }
    for d in lanes.dx {
        body.push(format!("mov.f32 {d}, 0f00000000;"));
    }
    body.push("mov.u32 %r_j, 0;".into());
    body.push("L_DI:".into());
    body.push("add.u32 %r_k, %r_r, %r_j;".into());
    emit_slab_row(body, "%r_k", layout);
    emit_scratch_lanes(body, false, "%rd_sl", token.dpre);
    if spec.has_documents {
        body.push("add.u32 %r_pos, %r_t, %r_j;".into());
        body.push("setp.lt.u32 %p_in, %r_pos, %r_T;".into());
        body.push("mov.u32 %r_dpos, %r_dcur;".into());
        emit_mask_ptr(body, "%rd_docs", "%r_pos");
        body.push("@%p_in ld.global.u32 %r_dpos, [%rd_ptr];".into());
        body.push("setp.eq.u32 %p_e, %r_dpos, %r_dcur;".into());
        for d in token.dpre {
            body.push(format!("selp.f32 {d}, {d}, 0f00000000, %p_e;"));
        }
    }
    body.push(format!("sub.u32 %r_k, {hist}, %r_j;"));
    emit_tap_fma(body, spec, "%r_k", token.dpre, lanes.dx);
    body.push("add.u32 %r_j, %r_j, 1;".into());
    body.push(format!("setp.le.u32 %p_more, %r_j, {hist};"));
    body.push("@%p_more bra L_DI;".into());
    if req.has_state_out {
        body.push(format!("add.u32 %r_slot, %r_t, {hist};"));
        body.push("setp.ge.u32 %p_in, %r_slot, %r_T;".into());
        body.push("and.pred %p_ld, %p_in, %p_dy;".into());
        body.push("sub.u32 %r_slot, %r_slot, %r_T;".into());
        body.push("cvt.u64.u32 %rd_slot, %r_slot;".into());
        emit_slot_ptr(body, "%rd_dsout", "%rd_slot", channels, "%rd_c", eb);
        emit_lanes_load(body, token.dy, spec.io_dtype, "%p_ld");
        for (d, c) in lanes.dx.iter().zip(token.dy) {
            body.push(format!("add.f32 {d}, {d}, {c};"));
        }
    }
    emit_token_ptr(body, "%rd_dx", "%r_t", channels, "%rd_c", eb);
    emit_lanes_store(body, lanes.dx, spec.io_dtype, "%p_dy");
    body.push("add.u32 %r_r, %r_r, 1;".into());
    body.push(format!("setp.lt.u32 %p_more, %r_r, {tokens};"));
    body.push("@%p_more bra L_D;".into());

    // Each tap's sum over the span's own tokens, from the last: its input of each times the token's gradient, an
    // input of another document zero; then the bias's.
    body.push("mov.u32 %r_j, 0;".into());
    body.push("L_W:".into());
    for name in lanes.sums.iter().chain(lanes.sum_comps) {
        body.push(format!("mov.f32 {name}, 0f00000000;"));
    }
    body.push(format!("mov.u32 %r_r, {};", tokens - 1));
    body.push("L_WT:".into());
    token_of(body);
    body.push(format!("sub.u32 %r_pos, %r_t, {hist};"));
    body.push("add.u32 %r_pos, %r_pos, %r_j;".into());
    emit_window_input(body, spec, &inputs, &["%r_dpos".to_string()], 0);
    if spec.has_documents {
        body.push("mov.u32 %r_dcur, %r_dfirst;".into());
        emit_mask_ptr(body, "%rd_docs", "%r_t");
        body.push("@%p_tok ld.global.u32 %r_dcur, [%rd_ptr];".into());
        body.push("setp.eq.u32 %p_m0, %r_dpos, %r_dcur;".into());
        for input in lanes.inputs {
            body.push(format!("selp.f32 {input}, {input}, 0f00000000, %p_m0;"));
        }
    }
    emit_slab_row(body, "%r_r", layout);
    emit_scratch_lanes(body, false, "%rd_sl", token.dpre);
    for (v, (d, input)) in token.dpre.iter().zip(lanes.inputs).enumerate() {
        body.push(format!("mul.f32 %f_term, {d}, {input};"));
        emit_accumulate(body, &lanes.sums[v], req.accurate.then_some(lanes.sum_comps[v].as_str()), "%f_term");
    }
    body.push("setp.eq.u32 %p_done, %r_r, 0;".into());
    body.push("@%p_done bra L_WTE;".into());
    body.push("sub.u32 %r_r, %r_r, 1;".into());
    body.push("bra L_WT;".into());
    body.push("L_WTE:".into());
    if req.accurate {
        for (sum, c) in lanes.sums.iter().zip(lanes.sum_comps) {
            body.push(format!("sub.f32 {sum}, {sum}, {c};"));
        }
    }
    body.push(format!("mul.wide.u32 %rd_el, %r_j, {row_bytes};"));
    body.push("add.u64 %rd_sptr, %rd_sums, %rd_el;".into());
    emit_scratch_lanes(body, true, "%rd_sptr", lanes.sums);
    body.push("add.u32 %r_j, %r_j, 1;".into());
    body.push(format!("setp.lt.u32 %p_more, %r_j, {count};"));
    body.push("@%p_more bra L_W;".into());
    if req.has_bias {
        if req.accurate {
            for (sum, c) in lanes.bias_sums.iter().zip(lanes.bias_comps) {
                body.push(format!("sub.f32 {sum}, {sum}, {c};"));
            }
        }
        body.push(format!("add.u64 %rd_sptr, %rd_sums, {};", u64::from(count) * row_bytes));
        emit_scratch_lanes(body, true, "%rd_sptr", lanes.bias_sums);
    }

    if req.has_state_in {
        // `state_in` slot `i` (position `i - (K - 1)`) read by the tokens `t <= i` of the row's first document,
        // by tap `i - t`; past a row shorter than the window, the `state_out` cotangent of the slot it keeps.
        // Every program sums it from its slab, the row's first span's alone storing it.
        body.push("setp.eq.u32 %p_first, %r_span, 0;".into());
        body.push("and.pred %p_st, %p_first, %p_live;".into());
        body.push("mov.u32 %r_i, 0;".into());
        body.push("L_S:".into());
        for d in lanes.dx {
            body.push(format!("mov.f32 {d}, 0f00000000;"));
        }
        body.push("mov.u32 %r_t, 0;".into());
        body.push("L_ST:".into());
        emit_slab_row(body, "%r_t", layout);
        emit_scratch_lanes(body, false, "%rd_sl", token.dpre);
        if spec.has_documents {
            body.push("setp.lt.u32 %p_in, %r_t, %r_T;".into());
            body.push("mov.u32 %r_dpos, %r_dfirst;".into());
            emit_mask_ptr(body, "%rd_docs", "%r_t");
            body.push("@%p_in ld.global.u32 %r_dpos, [%rd_ptr];".into());
            body.push("setp.eq.u32 %p_e, %r_dpos, %r_dfirst;".into());
            for d in token.dpre {
                body.push(format!("selp.f32 {d}, {d}, 0f00000000, %p_e;"));
            }
        }
        body.push("sub.u32 %r_k, %r_i, %r_t;".into());
        emit_tap_fma(body, spec, "%r_k", token.dpre, lanes.dx);
        body.push("add.u32 %r_t, %r_t, 1;".into());
        body.push("setp.le.u32 %p_more, %r_t, %r_i;".into());
        body.push("@%p_more bra L_ST;".into());
        if req.has_state_out {
            body.push("setp.le.u32 %p_in, %r_T, %r_i;".into());
            body.push("and.pred %p_ld, %p_in, %p_st;".into());
            body.push("sub.u32 %r_slot, %r_i, %r_T;".into());
            body.push("cvt.u64.u32 %rd_slot, %r_slot;".into());
            emit_slot_ptr(body, "%rd_dsout", "%rd_slot", channels, "%rd_c", eb);
            emit_lanes_load(body, token.dy, spec.io_dtype, "%p_ld");
            for (d, c) in lanes.dx.iter().zip(token.dy) {
                body.push(format!("add.f32 {d}, {d}, {c};"));
            }
        }
        body.push("cvt.u64.u32 %rd_k, %r_i;".into());
        emit_slot_ptr(body, "%rd_dsin", "%rd_k", channels, "%rd_c", eb);
        emit_lanes_store(body, lanes.dx, spec.io_dtype, "%p_st");
        body.push("add.u32 %r_i, %r_i, 1;".into());
        body.push(format!("setp.lt.u32 %p_more, %r_i, {hist};"));
        body.push("@%p_more bra L_S;".into());
    }
}

/// Emits a causal depthwise conv1d backward's walk (`ConvLayout`), the first of its two launches: from `x [B, T,
/// C]`, fp32 `w [C, K]` and each piece's output gradient `dy [B, T, width]` (its output's dtype), the input's
/// gradient `dx [B, T, C]` and, with `state_in`, its gradient `[B, K - 1, C]`, each in the input's dtype, the
/// `state_out` cotangent `[B, K - 1, C]` read where the conv has one; and each program's tap and bias sums to
/// its scratch (`ConvScratch`), which `emit_depthwise_conv1d_bwd_sums_ptx` adds.
pub fn emit_depthwise_conv1d_bwd_ptx(
    spec: DepthwiseConv1dSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_depthwise_conv1d_bwd_ptx_with_facts(spec, facts)
}

/// Plans the conv backward's walk of `spec` against explicit hardware `facts` without emitting PTX: its layout
/// (`derive_conv1d_layout`), name, parameters, scratch and formal ABI, legalized.
pub fn plan_depthwise_conv1d_bwd_with_facts(
    spec: DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    conv1d_bwd_planned(&spec, facts).map(|(planned, _)| planned)
}

fn conv1d_bwd_planned(
    spec: &DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ConvLayout), RecurrencePlanError> {
    if !matches!(spec.req.kind, RecurrenceKernelKind::DepthwiseConv1dBwd) || facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if spec.io_dtype.to_mma_dtype() != spec.req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    let layout = derive_conv1d_layout(spec, facts, true)?;
    let req = spec.req;
    let (count, channels) = (req.conv_width, req.value_dim);
    let hist = count - 1;
    let (threads, vec) = (layout.threads, layout.vec);
    if hist == 0 && (req.has_state_in || req.has_state_out) {
        return Err(RecurrencePlanError::InvalidConvWidth);
    }

    // Its rows and tokens are its name's: its grid and scratch are theirs.
    let base_key = format!(
        "rime_rec_conv1d_bwd_{}_w{count}_t{threads}_v{vec}_n{}_r{}_l{}",
        spec.io_dtype.tag(),
        layout.tokens,
        req.batch,
        req.seq_len
    );
    let kernel_name = conv1d_symbol("bwd", spec, &layout, base_key, ("_dsin", "_dsout"));

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_t = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let fixed_c = DimConstraint::Fixed(channels.into());
    let held = DimConstraint::Fixed(hist.into());
    let mut params = Vec::new();
    let mut param_roles = Vec::new();
    let mut scalar_rules = Vec::new();
    let mut arg_specs = Vec::new();
    let mut ret_specs = Vec::new();
    let mut arg = |name: String, spec_: FormalBufferSpec| {
        params.push(PtxParam { name, kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(spec_);
    };
    let (rows, tokens) = (DimConstraint::Fixed(req.batch.into()), DimConstraint::Fixed(req.seq_len.into()));
    arg("p_x".into(), FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [rows, tokens, fixed_c, d_any, d_any], same_dtype_as_arg: None });
    arg("p_w".into(), FormalBufferSpec { dtype_mask: dtype_bit(io_to_buffer_dtype(spec.taps_dtype)), rank: Some(2), dims: [fixed_c, DimConstraint::Fixed(count.into()), d_any, d_any, d_any], same_dtype_as_arg: None });
    for (index, piece) in spec.pieces.iter().enumerate() {
        arg(format!("p_dy{index}"), FormalBufferSpec {
            dtype_mask: dtype_bit(io_to_buffer_dtype(piece.out_dtype)),
            rank: Some(3),
            dims: [eq_b, eq_t, DimConstraint::Fixed(piece.width.into()), d_any, d_any],
            same_dtype_as_arg: None,
        });
    }
    if req.has_bias {
        arg("p_bias".into(), FormalBufferSpec { dtype_mask: dtype_bit(io_to_buffer_dtype(spec.bias_dtype)), rank: Some(1), dims: [fixed_c, d_any, d_any, d_any, d_any], same_dtype_as_arg: None });
    }
    if req.has_state_in {
        arg("p_state_in".into(), FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, held, fixed_c, d_any, d_any], same_dtype_as_arg: Some(0) });
    }
    if req.has_state_out {
        arg("p_dstate_out".into(), FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, held, fixed_c, d_any, d_any], same_dtype_as_arg: Some(0) });
    }
    for (flag, name) in [(spec.has_valid, "p_valid"), (spec.has_documents, "p_documents")] {
        if flag {
            arg(name.into(), FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, eq_t, d_any, d_any, d_any], same_dtype_as_arg: None });
        }
    }
    let mut ret = |name: &str, spec_: FormalBufferSpec| {
        params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(spec_);
    };
    // The input's and `state_in`'s gradients in their own dtype, rounded once from the walk's fp32 sums.
    ret("p_dx", FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, eq_t, fixed_c, d_any, d_any], same_dtype_as_arg: Some(0) });
    if req.has_state_in {
        ret("p_dstate_in", FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, held, fixed_c, d_any, d_any], same_dtype_as_arg: Some(0) });
    }
    // Its programs' sums, written whole; a streamed walk's slab, written whole and read back.
    let scratch = conv1d_scratch(req, &layout)?;
    let mut scratch_specs = vec![FormalScratchSpec::fixed(16, scratch.sums_bytes, false, true)];
    if layout.streamed {
        scratch_specs.push(FormalScratchSpec::fixed(16, scratch.slab_bytes, false, true));
    }
    for (index, name) in ["p_scratch", "p_slab"].into_iter().enumerate().take(scratch_specs.len()) {
        params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::Scratch(index as u8));
        scalar_rules.push(ScalarParamRule::Any);
    }
    for (name, value) in [("p_batch", req.batch), ("p_seq", req.seq_len), ("p_channels", channels)] {
        params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
        scalar_rules.push(ScalarParamRule::Fixed(value));
    }
    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs,
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::Fixed(req.batch),
            GridDimRule::Fixed(layout.spans),
            GridDimRule::Fixed(layout.blocks),
        ],
        smem_bytes: layout.smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let planned = plan_conv_kernel(spec.target_sm, facts, req, &layout, kernel_name, params, formal_abi)?;
    Ok((planned, layout))
}

/// `emit_depthwise_conv1d_bwd_ptx` against explicit hardware `facts` (`facts.target_sm == spec.target_sm`).
///
/// A program walks its span's `tokens` and the `K - 1` past them that the next span owns from the last
/// (`%r_r` a token's place `t - t0`), every program the same count, a token past the row's (the last span's)
/// gradient zero and its loads and stores none; its piece's work alone branches, rejoining
/// (`emit_piece_gradients`); and it stores its sums unguarded, so on one path every program writes its scratch
/// whole, each address affine in the program (`machine::affine`).
pub fn emit_depthwise_conv1d_bwd_ptx_with_facts(
    spec: DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let (planned, layout) = conv1d_bwd_planned(&spec, facts)?;
    let req = spec.req;
    let (count, channels, eb) = (req.conv_width, req.value_dim, spec.io_dtype.element_bytes());
    let hist = count - 1;
    let (vec, tokens, walked) = (layout.vec, layout.tokens, layout.tokens + hist);
    let slots = conv1d_sum_slots(req);
    let row_bytes = block_row_bytes(&layout);

    // A streamed walk holds no taps, window, later tokens' gradients or tap sums; a `cp.async` ring walk
    // holds taps/carry/tap_sums in registers and keeps the `K`-tap input window (and 16-bit `dy`) in SMEM.
    let (held, carried) = if layout.streamed { (0, 0) } else { (count, hist) };
    let held_window = if layout.streamed || layout.cp_ring.is_some() { 0 } else { count };
    let taps = lane_names("%f_w", vec, held);
    let window = lane_names("%f_x", vec, held_window);
    let packed_window: Vec<Vec<String>> = if layout.cp_ring.is_some() {
        (0..count as usize)
            .map(|j| (0..(vec / 2) as usize).map(|p| format!("%b_pw{j}_{p}")).collect())
            .collect()
    } else {
        Vec::new()
    };
    let carry = lane_names("%f_g", vec, carried);
    let tap_sums = lane_names("%f_dw", vec, held);
    let tap_comps = lane_names("%f_dc", vec, held);
    let lane = |prefix: &str| -> Vec<String> { (0..vec).map(|v| format!("{prefix}{v}")).collect() };
    let (bias, pre, act, slope, dy, dpre, dx) =
        (lane("%f_b"), lane("%f_a"), lane("%f_y"), lane("%f_s"), lane("%f_dy"), lane("%f_dp"), lane("%f_dx"));
    let (bias_sums, bias_comps) = (lane("%f_db"), lane("%f_dbc"));
    let (inputs, sums, sum_comps) = (lane("%f_xs"), lane("%f_q"), lane("%f_qc"));
    // The held walk's next input in flight, an fp32 input's own lanes (a 16-bit input's in `NEXT_WORDS`).
    let next = lane("%f_nx");
    let docs: Vec<String> = (0..held).map(|j| format!("%r_d{j}")).collect();
    let carry_docs: Vec<String> = (0..carried).map(|i| format!("%r_e{i}")).collect();
    let comp = |names: &[Vec<String>], v: usize, j: usize| req.accurate.then(|| names[v][j].clone());

    let mut body = Vec::with_capacity(1024);
    body.push("// Stage 4 causal depthwise conv1d backward walk: a span of a row's tokens a program, from its last".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    let mut pointers: Vec<(String, String)> = vec![("p_x".into(), "%rd_x".into()), ("p_w".into(), "%rd_w".into())];
    for (flag, param, reg) in [
        (req.has_bias, "p_bias", "%rd_bias"),
        (req.has_state_in, "p_state_in", "%rd_sin"),
        (req.has_state_in, "p_dstate_in", "%rd_dsin"),
        (req.has_state_out, "p_dstate_out", "%rd_dsout"),
        (spec.has_valid, "p_valid", "%rd_valid"),
        (spec.has_documents, "p_documents", "%rd_docs"),
        (true, "p_dx", "%rd_dx"),
        (true, "p_scratch", "%rd_scratch"),
        (layout.streamed, "p_slab", "%rd_slabs"),
    ] {
        if flag {
            pointers.push((param.into(), reg.into()));
        }
    }
    let dys: Vec<String> = (0..spec.pieces.len()).map(|index| format!("%rd_dy{index}")).collect();
    for (index, reg) in dys.iter().enumerate() {
        pointers.push((format!("p_dy{index}"), reg.clone()));
    }
    for (param, reg) in &pointers {
        body.push(format!("ld.param.u64 {reg}, [{param}];"));
        body.push(format!("cvta.to.global.u64 {reg}, {reg};"));
    }
    emit_backward_program(&mut body, &spec, &layout);
    if spec.has_documents {
        body.push("mad.lo.u64 %rd_ptr, %rd_row, 4, %rd_docs;".into());
        body.push("ld.global.u32 %r_dfirst, [%rd_ptr];".into());
    }
    if layout.smem_bytes != 0 {
        body.push("mov.u64 %rd_el, smem_conv;".into());
        body.push("cvt.u32.u64 %r_smem, %rd_el;".into());
        body.push("mov.u32 %r_phase, 0;".into());
    }
    if let Some(ring) = layout.cp_ring {
        body.push("selp.u32 %r_csafe, %r_c, 0, %p_live;".into());
        body.push("cvt.u64.u32 %rd_csafe, %r_csafe;".into());
        body.push("selp.u32 %r_clsafe, %r_cl, 0, %p_live;".into());
        body.push("cvt.u64.u32 %rd_clsafe, %r_clsafe;".into());
        body.push(format!("mad.lo.u32 %r_xbase, %r_tid, {}, %r_smem;", ring.cp_bytes));
        if ring.ring_off != 0 {
            body.push(format!("add.u32 %r_xbase, %r_xbase, {};", ring.ring_off));
        }
        if let Some(dy_off) = ring.dy_off_in_stage {
            body.push(format!("add.u32 %r_dybase, %r_xbase, {dy_off};"));
        }
    }
    let token = TokenLanes { act: &act, slope: &slope, dy: &dy, dpre: &dpre };
    if layout.streamed {
        let walk = StreamedLanes {
            inputs: &inputs, bias: &bias, pre: &pre, dx: &dx, bias_sums: &bias_sums, bias_comps: &bias_comps,
            sums: &sums, sum_comps: &sum_comps,
        };
        emit_streamed_backward(&mut body, &spec, &layout, &dys, token, &walk);
    } else if let Some(ring) = layout.cp_ring {
        let mask = ring.stages - 1;
        let prefill = ring.stages - 1;
        emit_taps(&mut body, &spec, &taps, req.has_bias.then_some(&bias[..]));
        // Load the `hist` newest initial positions (`t_start .. t_start - hist + 1`) into packed `b32` registers
        // `packed_window[1..=hist]`; the 4-stage `cp.async` ring streams `x[t - hist]` + `dy[t]` with 3 tokens in flight.
        for j in 1..=hist as usize {
            body.push(format!("add.u32 %r_pos, %r_t0, {};", tokens - 1 + j as u32));
            let pw_refs: Vec<&str> = packed_window[j].iter().map(String::as_str).collect();
            emit_window_fetch(&mut body, &spec, &pw_refs, &pre, &docs[j], None);
        }
        if spec.has_documents {
            body.push(format!("add.u32 %r_pos, %r_t0, {};", tokens - 1));
            body.push("setp.lt.u32 %p_in, %r_pos, %r_T;".into());
            body.push(format!("mov.u32 {}, %r_dfirst;", docs[0]));
            emit_mask_ptr(&mut body, "%rd_docs", "%r_pos");
            body.push(format!("@%p_in ld.global.u32 {}, [%rd_ptr];", docs[0]));
        }
        // Prefill `stages - 1 = 3` stages (`p = 0, 1, 2`) into slots `0, 1, 2`.
        for p in 0..prefill {
            body.push(format!("mov.u32 %r_xs, {p};"));
            if p < walked {
                body.push(format!("add.u32 %r_pos, %r_t0, {};", walked - 1 - p));
                body.push(format!("sub.u32 %r_pos, %r_pos, {hist};"));
                emit_cp_window(&mut body, &spec, ring, "%r_xs", None);
                if ring.dy_off_in_stage.is_some() {
                    body.push(format!("add.u32 %r_pos, %r_t0, {};", walked - 1 - p));
                    emit_cp_dy(&mut body, &spec, ring, &dys, "%r_xs", None, &format!("PF{p}"));
                }
            } else {
                body.push("setp.lt.u32 %p_pf, %r_tid, 0;".into());
                body.push("mov.u32 %r_pos, 0;".into());
                emit_cp_window(&mut body, &spec, ring, "%r_xs", Some("%p_pf"));
                if ring.dy_off_in_stage.is_some() {
                    emit_cp_dy(&mut body, &spec, ring, &dys, "%r_xs", Some("%p_pf"), &format!("PF{p}"));
                }
            }
            body.push("cp.async.commit_group;".into());
        }
        for v in 0..vec as usize {
            for name in carry[v].iter().chain(&tap_sums[v]).chain(req.accurate.then_some(&tap_comps[v]).into_iter().flatten()) {
                body.push(format!("mov.f32 {name}, 0f00000000;"));
            }
            for name in [&bias_sums[v], &bias_comps[v]] {
                body.push(format!("mov.f32 {name}, 0f00000000;"));
            }
        }
        for doc in &carry_docs {
            body.push(format!("mov.u32 {doc}, 0;"));
        }
        body.push("mov.u32 %r_rslot, 0;".into());
        body.push(format!("mov.u32 %r_r, {};", walked - 1));
        body.push("L_T:".into());
        body.push("add.u32 %r_t, %r_t0, %r_r;".into());
        body.push("setp.lt.u32 %p_tok, %r_t, %r_T;".into());
        body.push("and.pred %p_dy, %p_tok, %p_live;".into());
        // Issue `r - 3` into `(rslot + 3) & 3` BEFORE waiting on `r`, preserving exact 4-stage turnover.
        body.push(format!("setp.ge.u32 %p_pf, %r_r, {prefill};"));
        body.push(format!("add.u32 %r_xs, %r_rslot, {prefill};"));
        body.push(format!("and.b32 %r_xs, %r_xs, {mask};"));
        body.push(format!("sub.u32 %r_pos, %r_t, {};", hist + prefill));
        emit_cp_window(&mut body, &spec, ring, "%r_xs", Some("%p_pf"));
        if ring.dy_off_in_stage.is_some() {
            body.push(format!("sub.u32 %r_pos, %r_t, {prefill};"));
            emit_cp_dy(&mut body, &spec, ring, &dys, "%r_xs", Some("%p_pf"), "T");
            if spec.has_valid {
                emit_mask_ptr(&mut body, "%rd_valid", "%r_t");
                body.push("mov.u32 %r_val, 0;".into());
                body.push("@%p_tok ld.global.u32 %r_val, [%rd_ptr];".into());
            }
        } else {
            emit_dy_fetch(&mut body, &spec, &dys, &dy, "T");
        }
        body.push("cp.async.commit_group;".into());
        body.push(format!("cp.async.wait_group {prefill};"));
        let oldest_refs: Vec<&str> = packed_window[0].iter().map(String::as_str).collect();
        emit_ring_load_words(&mut body, ring, "%r_xbase", "%r_rslot", &oldest_refs);
        if spec.has_documents {
            for (j, doc) in docs.iter().enumerate().take(hist as usize) {
                body.push(format!("setp.eq.u32 %p_m{j}, {doc}, {};", docs[hist as usize]));
            }
        }
        emit_packed_preactivation(&mut body, &spec, &packed_window, &taps, &bias, &pre);
        for v in 0..vec as usize {
            if req.has_silu {
                emit_gate_act_f32(&mut body, &pre[v], &act[v], Some(&slope[v]), GateActivation::Silu, req.accurate);
            } else {
                body.push(format!("mov.f32 {}, {};", act[v], pre[v]));
            }
        }
        if ring.dy_off_in_stage.is_some() {
            emit_ring_load_words(&mut body, ring, "%r_dybase", "%r_rslot", &DY_WORDS);
        }
        emit_piece_gradients(&mut body, &spec, &layout, token, "T");
        body.push(format!("setp.lt.u32 %p_own, %r_r, {tokens};"));
        body.push("@!%p_own bra L_PAST;".into());
        for v in 0..vec as usize {
            emit_accumulate(&mut body, &bias_sums[v], req.accurate.then_some(bias_comps[v].as_str()), &dpre[v]);
        }
        let pairs = (vec / 2) as usize;
        for j in 0..=hist as usize {
            for p in 0..pairs {
                let v0 = 2 * p;
                let v1 = v0 + 1;
                emit_widened(&mut body, &packed_window[j][p], "%f_wx0", Some(&"%f_wx1".to_string()), spec.io_dtype);
                if spec.has_documents && j < hist as usize {
                    body.push(format!("selp.f32 %f_wx0, %f_wx0, 0f00000000, %p_m{j};"));
                    body.push(format!("selp.f32 %f_wx1, %f_wx1, 0f00000000, %p_m{j};"));
                }
                body.push(format!("mul.f32 %f_term, {}, %f_wx0;", dpre[v0]));
                emit_accumulate(&mut body, &tap_sums[v0][j], comp(&tap_comps, v0, j).as_deref(), "%f_term");
                body.push(format!("mul.f32 %f_term, {}, %f_wx1;", dpre[v1]));
                emit_accumulate(&mut body, &tap_sums[v1][j], comp(&tap_comps, v1, j).as_deref(), "%f_term");
            }
        }
        for v in 0..vec as usize {
            body.push(format!("mul.f32 {}, {}, {};", dx[v], dpre[v], taps[v][hist as usize]));
            for i in 0..hist as usize {
                let mut later = carry[v][i].clone();
                if spec.has_documents {
                    body.push(format!("setp.eq.u32 %p_e, {}, {};", carry_docs[i], docs[hist as usize]));
                    body.push(format!("selp.f32 %f_xm, {later}, 0f00000000, %p_e;"));
                    later = "%f_xm".into();
                }
                body.push(format!("fma.rn.f32 {}, {later}, {}, {};", dx[v], taps[v][hist as usize - 1 - i], dx[v]));
            }
        }
        if req.has_state_out {
            body.push(format!("add.u32 %r_slot, %r_t, {hist};"));
            body.push("setp.ge.u32 %p_in, %r_slot, %r_T;".into());
            body.push("and.pred %p_ld, %p_in, %p_dy;".into());
            body.push("sub.u32 %r_slot, %r_slot, %r_T;".into());
            body.push("cvt.u64.u32 %rd_slot, %r_slot;".into());
            emit_slot_ptr(&mut body, "%rd_dsout", "%rd_slot", channels, "%rd_c", eb);
            emit_lanes_load(&mut body, &dy, spec.io_dtype, "%p_ld");
            for (d, c) in dx.iter().zip(&dy) {
                body.push(format!("add.f32 {d}, {d}, {c};"));
            }
        }
        emit_token_ptr(&mut body, "%rd_dx", "%r_t", channels, "%rd_c", eb);
        emit_lanes_store(&mut body, &dx, spec.io_dtype, "%p_dy");
        body.push("L_PAST:".into());
        for v in 0..vec as usize {
            for i in (1..hist as usize).rev() {
                body.push(format!("mov.f32 {}, {};", carry[v][i], carry[v][i - 1]));
            }
            if hist > 0 {
                body.push(format!("mov.f32 {}, {};", carry[v][0], dpre[v]));
            }
        }
        for j in (1..=hist as usize).rev() {
            for p in 0..pairs {
                body.push(format!("mov.b32 {}, {};", packed_window[j][p], packed_window[j - 1][p]));
            }
        }
        if spec.has_documents {
            for i in (1..hist as usize).rev() {
                body.push(format!("mov.u32 {}, {};", carry_docs[i], carry_docs[i - 1]));
            }
            if hist > 0 {
                body.push(format!("mov.u32 {}, {};", carry_docs[0], docs[hist as usize]));
            }
            for j in (1..=hist as usize).rev() {
                body.push(format!("mov.u32 {}, {};", docs[j], docs[j - 1]));
            }
        }
        body.push("setp.eq.u32 %p_done, %r_r, 0;".into());
        body.push("@%p_done bra L_TE;".into());
        body.push("sub.u32 %r_r, %r_r, 1;".into());
        body.push("add.u32 %r_rslot, %r_rslot, 1;".into());
        body.push(format!("and.b32 %r_rslot, %r_rslot, {mask};"));
        if spec.has_documents {
            body.push(format!("sub.u32 %r_pos, %r_t, {};", hist + 1));
            body.push("setp.lt.u32 %p_in, %r_pos, %r_T;".into());
            body.push(format!("mov.u32 {}, %r_dfirst;", docs[0]));
            emit_mask_ptr(&mut body, "%rd_docs", "%r_pos");
            body.push(format!("@%p_in ld.global.u32 {}, [%rd_ptr];", docs[0]));
        }
        body.push("bra L_T;".into());
        body.push("L_TE:".into());
        body.push("cp.async.wait_group 0;".into());
        if req.has_state_in {
            body.push("setp.eq.u32 %p_first, %r_span, 0;".into());
            body.push("and.pred %p_st, %p_first, %p_live;".into());
            for i in 0..hist as usize {
                for v in 0..vec as usize {
                    body.push(format!("mov.f32 {}, 0f00000000;", dx[v]));
                    for t in 0..=i {
                        let mut later = carry[v][t].clone();
                        if spec.has_documents {
                            body.push(format!("setp.eq.u32 %p_e, {}, %r_dfirst;", carry_docs[t]));
                            body.push(format!("selp.f32 %f_xm, {later}, 0f00000000, %p_e;"));
                            later = "%f_xm".into();
                        }
                        body.push(format!("fma.rn.f32 {}, {later}, {}, {};", dx[v], taps[v][i - t], dx[v]));
                    }
                }
                if req.has_state_out {
                    body.push(format!("setp.le.u32 %p_in, %r_T, {i};"));
                    body.push("and.pred %p_ld, %p_in, %p_st;".into());
                    body.push(format!("mov.u32 %r_slot, {i};"));
                    body.push("sub.u32 %r_slot, %r_slot, %r_T;".into());
                    body.push("cvt.u64.u32 %rd_slot, %r_slot;".into());
                    emit_slot_ptr(&mut body, "%rd_dsout", "%rd_slot", channels, "%rd_c", eb);
                    emit_lanes_load(&mut body, &dy, spec.io_dtype, "%p_ld");
                    for (d, c) in dx.iter().zip(&dy) {
                        body.push(format!("add.f32 {d}, {d}, {c};"));
                    }
                }
                emit_slot_ptr(&mut body, "%rd_dsin", &i.to_string(), channels, "%rd_c", eb);
                emit_lanes_store(&mut body, &dx, spec.io_dtype, "%p_st");
            }
        }
        for slot in 0..slots {
            let totals: Vec<String> = (0..vec as usize)
                .map(|v| {
                    let (sum, comp) = if slot < count {
                        (&tap_sums[v][slot as usize], &tap_comps[v][slot as usize])
                    } else {
                        (&bias_sums[v], &bias_comps[v])
                    };
                    if req.accurate {
                        body.push(format!("sub.f32 {sum}, {sum}, {comp};"));
                    }
                    sum.clone()
                })
                .collect();
            body.push(format!("add.u64 %rd_sptr, %rd_sums, {};", u64::from(slot) * row_bytes));
            emit_scratch_lanes(&mut body, true, "%rd_sptr", &totals);
        }
    } else {
        emit_taps(&mut body, &spec, &taps, req.has_bias.then_some(&bias[..]));
        // The window at the walk's first token, `t0 + tokens + K - 2`: positions `t0 + tokens - 1 + j`.
        for j in 0..=hist {
            body.push(format!("add.u32 %r_pos, %r_t0, {};", tokens - 1 + j));
            emit_window_input(&mut body, &spec, &window, &docs, j as usize);
        }
        for v in 0..vec as usize {
            for name in carry[v].iter().chain(&tap_sums[v]).chain(req.accurate.then_some(&tap_comps[v]).into_iter().flatten()) {
                body.push(format!("mov.f32 {name}, 0f00000000;"));
            }
            for name in [&bias_sums[v], &bias_comps[v]] {
                body.push(format!("mov.f32 {name}, 0f00000000;"));
            }
        }
        for doc in &carry_docs {
            body.push(format!("mov.u32 {doc}, 0;"));
        }
        body.push(format!("mov.u32 %r_r, {};", walked - 1));
        body.push("L_T:".into());
        body.push("add.u32 %r_t, %r_t0, %r_r;".into());
        body.push("setp.lt.u32 %p_tok, %r_t, %r_T;".into());
        body.push("and.pred %p_dy, %p_tok, %p_live;".into());
        // The token's output gradient and the next token's oldest input, whatever the filter's taps, issued before
        // the token's work so it hides their transfers: no next input past the walk's last token, the span's first
        // (before a row's first token, `state_in`'s slots end there).
        let prefetch_next = prefetches_next_input(vec, false);
        emit_dy_fetch(&mut body, &spec, &dys, &dy, "T");
        if prefetch_next {
            body.push("setp.ne.u32 %p_more, %r_r, 0;".into());
            body.push(format!("sub.u32 %r_pos, %r_t, {};", hist + 1));
            emit_window_fetch(&mut body, &spec, &NEXT_WORDS, &next, "%r_dnext", Some("%p_more"));
        }
        if spec.has_documents {
            for (j, doc) in docs.iter().enumerate().take(hist as usize) {
                body.push(format!("setp.eq.u32 %p_m{j}, {doc}, {};", docs[hist as usize]));
            }
        }
        emit_preactivation(&mut body, &spec, &window, &taps, &bias, &pre);
        for v in 0..vec as usize {
            if req.has_silu {
                emit_gate_act_f32(&mut body, &pre[v], &act[v], Some(&slope[v]), GateActivation::Silu, req.accurate);
            } else {
                body.push(format!("mov.f32 {}, {};", act[v], pre[v]));
            }
        }
        emit_piece_gradients(&mut body, &spec, &layout, token, "T");
        // A token of the span's own: its tap and bias sums, and its input's gradient from the later tokens
        // whose windows read it (the next span's recomputed), each of its document.
        body.push(format!("setp.lt.u32 %p_own, %r_r, {tokens};"));
        body.push("@!%p_own bra L_PAST;".into());
        for v in 0..vec as usize {
            emit_accumulate(&mut body, &bias_sums[v], req.accurate.then_some(bias_comps[v].as_str()), &dpre[v]);
            for j in 0..=hist as usize {
                let mut input = window[v][j].clone();
                if spec.has_documents && j < hist as usize {
                    body.push(format!("selp.f32 %f_xm, {input}, 0f00000000, %p_m{j};"));
                    input = "%f_xm".into();
                }
                body.push(format!("mul.f32 %f_term, {}, {input};", dpre[v]));
                emit_accumulate(&mut body, &tap_sums[v][j], comp(&tap_comps, v, j).as_deref(), "%f_term");
            }
            body.push(format!("mul.f32 {}, {}, {};", dx[v], dpre[v], taps[v][hist as usize]));
            for i in 0..hist as usize {
                let mut later = carry[v][i].clone();
                if spec.has_documents {
                    body.push(format!("setp.eq.u32 %p_e, {}, {};", carry_docs[i], docs[hist as usize]));
                    body.push(format!("selp.f32 %f_xm, {later}, 0f00000000, %p_e;"));
                    later = "%f_xm".into();
                }
                body.push(format!("fma.rn.f32 {}, {later}, {}, {};", dx[v], taps[v][hist as usize - 1 - i], dx[v]));
            }
        }
        if req.has_state_out {
            // `state_out` slot `t + K - 1 - T` reads the token where it lies past `T - (K - 1)`.
            body.push(format!("add.u32 %r_slot, %r_t, {hist};"));
            body.push("setp.ge.u32 %p_in, %r_slot, %r_T;".into());
            body.push("and.pred %p_ld, %p_in, %p_dy;".into());
            body.push("sub.u32 %r_slot, %r_slot, %r_T;".into());
            body.push("cvt.u64.u32 %rd_slot, %r_slot;".into());
            emit_slot_ptr(&mut body, "%rd_dsout", "%rd_slot", channels, "%rd_c", eb);
            emit_lanes_load(&mut body, &dy, spec.io_dtype, "%p_ld");
            for (d, c) in dx.iter().zip(&dy) {
                body.push(format!("add.f32 {d}, {d}, {c};"));
            }
        }
        emit_token_ptr(&mut body, "%rd_dx", "%r_t", channels, "%rd_c", eb);
        emit_lanes_store(&mut body, &dx, spec.io_dtype, "%p_dy");
        body.push("L_PAST:".into());
        // The later tokens' gradients one along, this token's first; the window one back.
        for v in 0..vec as usize {
            for i in (1..hist as usize).rev() {
                body.push(format!("mov.f32 {}, {};", carry[v][i], carry[v][i - 1]));
            }
            if hist > 0 {
                body.push(format!("mov.f32 {}, {};", carry[v][0], dpre[v]));
            }
            for j in (1..=hist as usize).rev() {
                body.push(format!("mov.f32 {}, {};", window[v][j], window[v][j - 1]));
            }
        }
        if spec.has_documents {
            for i in (1..hist as usize).rev() {
                body.push(format!("mov.u32 {}, {};", carry_docs[i], carry_docs[i - 1]));
            }
            if hist > 0 {
                body.push(format!("mov.u32 {}, {};", carry_docs[0], docs[hist as usize]));
            }
            for j in (1..=hist as usize).rev() {
                body.push(format!("mov.u32 {}, {};", docs[j], docs[j - 1]));
            }
        }
        // The next token's oldest input, fetched at token start when `prefetch_next`, else loaded now.
        body.push("setp.eq.u32 %p_done, %r_r, 0;".into());
        body.push("@%p_done bra L_TE;".into());
        body.push("sub.u32 %r_r, %r_r, 1;".into());
        if prefetch_next {
            let oldest = at(&window, 0);
            if spec.io_dtype == ReductionIoDType::F32 {
                for (input, fetched) in oldest.iter().zip(&next) {
                    body.push(format!("mov.f32 {input}, {fetched};"));
                }
            } else {
                emit_lanes_widen(&mut body, &NEXT_WORDS, &oldest, spec.io_dtype);
            }
            if spec.has_documents {
                body.push(format!("mov.u32 {}, %r_dnext;", docs[0]));
            }
        } else {
            body.push(format!("sub.u32 %r_pos, %r_t, {};", hist + 1));
            emit_window_input(&mut body, &spec, &window, &docs, 0);
        }
        body.push("bra L_T;".into());
        body.push("L_TE:".into());
        if req.has_state_in {
            // `state_in` slot `i` (position `i - (K - 1)`) read by the tokens `t' <= i` of the row's first
            // document, the carry holding their gradients; past a row shorter than the window, the `state_out`
            // cotangent of the slot it keeps. Every program sums it, the row's first span's alone storing it.
            body.push("setp.eq.u32 %p_first, %r_span, 0;".into());
            body.push("and.pred %p_st, %p_first, %p_live;".into());
            for i in 0..hist as usize {
                for v in 0..vec as usize {
                    body.push(format!("mov.f32 {}, 0f00000000;", dx[v]));
                    for t in 0..=i {
                        let mut later = carry[v][t].clone();
                        if spec.has_documents {
                            body.push(format!("setp.eq.u32 %p_e, {}, %r_dfirst;", carry_docs[t]));
                            body.push(format!("selp.f32 %f_xm, {later}, 0f00000000, %p_e;"));
                            later = "%f_xm".into();
                        }
                        body.push(format!("fma.rn.f32 {}, {later}, {}, {};", dx[v], taps[v][i - t], dx[v]));
                    }
                }
                if req.has_state_out {
                    body.push(format!("setp.le.u32 %p_in, %r_T, {i};"));
                    body.push("and.pred %p_ld, %p_in, %p_st;".into());
                    body.push(format!("mov.u32 %r_slot, {i};"));
                    body.push("sub.u32 %r_slot, %r_slot, %r_T;".into());
                    body.push("cvt.u64.u32 %rd_slot, %r_slot;".into());
                    emit_slot_ptr(&mut body, "%rd_dsout", "%rd_slot", channels, "%rd_c", eb);
                    emit_lanes_load(&mut body, &dy, spec.io_dtype, "%p_ld");
                    for (d, c) in dx.iter().zip(&dy) {
                        body.push(format!("add.f32 {d}, {d}, {c};"));
                    }
                }
                emit_slot_ptr(&mut body, "%rd_dsin", &i.to_string(), channels, "%rd_c", eb);
                emit_lanes_store(&mut body, &dx, spec.io_dtype, "%p_st");
            }
        }
        // The program's sums, each its compensated total, a row of its block's channels a slot (`ConvScratch`).
        for slot in 0..slots {
            let totals: Vec<String> = (0..vec as usize)
                .map(|v| {
                    let (sum, comp) = if slot < count {
                        (&tap_sums[v][slot as usize], &tap_comps[v][slot as usize])
                    } else {
                        (&bias_sums[v], &bias_comps[v])
                    };
                    if req.accurate {
                        body.push(format!("sub.f32 {sum}, {sum}, {comp};"));
                    }
                    sum.clone()
                })
                .collect();
            body.push(format!("add.u64 %rd_sptr, %rd_sums, {};", u64::from(slot) * row_bytes));
            emit_scratch_lanes(&mut body, true, "%rd_sptr", &totals);
        }
    }
    if req.uses_pdl {
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut f32_names: Vec<String> = [taps.concat(), window.concat(), carry.concat(), tap_sums.concat()].concat();
    if req.accurate {
        f32_names.extend(tap_comps.concat());
    }
    for names in [&bias, &pre, &act, &slope, &dy, &dpre, &dx, &bias_sums, &bias_comps, &inputs, &sums, &sum_comps] {
        f32_names.extend(names.iter().cloned());
    }
    if !layout.streamed && spec.io_dtype == ReductionIoDType::F32 {
        f32_names.extend(next.iter().cloned());
    }
    f32_names.extend(
        ["%f_xm", "%f_term", "%f_ky", "%f_kt", "%f_tmp", "%f_ss", "%f_tot", "%f_inv", "%f_shfl", "%f_sig_tmp",
            "%f_one_m_sig", "%f_tw", "%f_wx0", "%f_wx1"]
            .map(String::from),
    );
    let mut u32_names: Vec<String> = [
        "%r_B", "%r_T", "%r_C", "%r_tid", "%r_blk", "%r_span", "%r_b", "%r_t0", "%r_t", "%r_r", "%r_pos",
        "%r_slot", "%r_fb", "%r_st", "%r_w", "%r_lb", "%r_cl", "%r_c", "%r_dfirst", "%r_val", "%r_smem",
        "%r_phase", "%r_soff", "%r_saddr", "%r_gi", "%r_j", "%r_k", "%r_i", "%r_dcur", "%r_dpos", "%r_dnext",
        "%r_csafe", "%r_clsafe", "%r_cpos", "%r_cslot", "%r_cpsz", "%r_xbase", "%r_dybase", "%r_xsa", "%r_xs",
        "%r_rslot",
    ]
    .map(String::from)
    .to_vec();
    u32_names.extend(docs.iter().cloned());
    u32_names.extend(carry_docs.iter().cloned());
    let mut pred_names: Vec<String> = ["%p_lead", "%p_done", "%p_sig_zero", "%p_live", "%p_tok", "%p_dy", "%p_in", "%p_held",
        "%p_ld", "%p_sel", "%p_val", "%p_own", "%p_e", "%p_more", "%p_first", "%p_st", "%p_pf"].map(String::from).to_vec();
    pred_names.extend((0..hist.max(1)).map(|j| format!("%p_m{j}")));
    if spec.pieces.len() > 1 {
        pred_names.extend((0..spec.pieces.len()).map(|index| format!("%p_g{index}")));
    }
    let mut u64_names: Vec<String> = [
        "%rd_x", "%rd_w", "%rd_bias", "%rd_sin", "%rd_dsin", "%rd_dsout", "%rd_valid", "%rd_docs", "%rd_dx",
        "%rd_scratch", "%rd_slabs", "%rd_row", "%rd_srow", "%rd_c", "%rd_cl", "%rd_csafe", "%rd_clsafe",
        "%rd_el", "%rd_ptr", "%rd_slot", "%rd_held", "%rd_wrow", "%rd_k", "%rd_prog", "%rd_lane", "%rd_sums",
        "%rd_sptr", "%rd_slab", "%rd_sl",
    ]
    .map(String::from)
    .to_vec();
    u64_names.extend(dys.iter().cloned());
    let mut reg_decls = lane_registers(pred_names, u32_names, u64_names, f32_names);
    reg_decls.push(PtxRegDecl::named(PtxType::B32, &[DY_WORDS, NEXT_WORDS].concat()));
    if !packed_window.is_empty() {
        let pw_names: Vec<String> = packed_window.concat();
        reg_decls.push(PtxRegDecl::Named { ty: PtxType::B32, names: pw_names });
    }
    let min_cta = if layout.cp_ring.is_some() && !req.accurate && vec <= 4 && count <= 4 {
        let smem_cap = facts.max_smem_bytes / (layout.smem_bytes.saturating_add(1024));
        let thr_cap = facts.resident_threads / layout.threads;
        let reg_cap = facts.block_registers / (layout.threads * 96);
        smem_cap.min(thr_cap).min(reg_cap).min(2).max(1)
    } else {
        1
    };
    finalize_planned_recurrence_kernel(Emitter::Conv1dBackward, facts, planned, min_cta,
                                       (layout.smem_bytes != 0).then(|| "smem_conv".into()), reg_decls, body)
}

/// Plans a conv backward's second launch of `spec` against explicit hardware `facts` without emitting PTX
/// (`emit_depthwise_conv1d_bwd_sums_ptx_with_facts`): its name, parameters, scratch and formal ABI, legalized.
pub fn plan_depthwise_conv1d_bwd_sums_with_facts(
    spec: DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    conv1d_bwd_sums_planned(&spec, facts).map(|(planned, _)| planned)
}

/// A conv backward's second launch planned (a program a channel block's tap or bias, the walk's
/// `ConvLayout`), and that layout.
fn conv1d_bwd_sums_planned(
    spec: &DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, ConvLayout), RecurrencePlanError> {
    if !matches!(spec.req.kind, RecurrenceKernelKind::DepthwiseConv1dBwd) || facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let layout = derive_conv1d_layout(spec, facts, true)?;
    let req = spec.req;
    let (count, channels) = (req.conv_width, req.value_dim);
    let slots = conv1d_sum_slots(req);
    let programs = req.batch.checked_mul(layout.spans).ok_or(RecurrencePlanError::InvalidDimensions)?;
    let mut spec_key = format!(
        "rime_rec_conv1d_bwd_sums_w{count}_t{}_v{}_n{programs}{}{}{}",
        layout.threads,
        layout.vec,
        if req.has_bias { "_b" } else { "" },
        if req.accurate { "_acc" } else { "" },
        spec.params_tag(),
    );
    for piece in &spec.pieces {
        spec_key.push_str(&format!("_p{}", piece.width));
    }
    spec_key.push('_');
    spec_key.push_str(&spec.target_sm.to_string());
    let kernel_name = crate::codegen::ir::kernel_symbol("rime_rec_conv1d_bwd_sums", &spec_key);
    let taps_mask = dtype_bit(io_to_buffer_dtype(spec.taps_dtype));
    let bias_mask = dtype_bit(io_to_buffer_dtype(spec.bias_dtype));
    let d_any = DimConstraint::AnyPos;
    let fixed_c = DimConstraint::Fixed(channels.into());
    let mut params = vec![PtxParam { name: "p_scratch".into(), kind: PtxParamKind::Scalar(PtxType::U64) }];
    let mut param_roles = vec![FormalParamRole::Scratch(0)];
    let mut ret_specs = vec![FormalBufferSpec {
        dtype_mask: taps_mask,
        rank: Some(2),
        dims: [fixed_c, DimConstraint::Fixed(count.into()), d_any, d_any, d_any],
        same_dtype_as_arg: None,
    }];
    params.push(PtxParam { name: "p_dw".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceRet(0));
    if req.has_bias {
        ret_specs.push(FormalBufferSpec { dtype_mask: bias_mask, rank: Some(1), dims: [fixed_c, d_any, d_any, d_any, d_any], same_dtype_as_arg: None });
        params.push(PtxParam { name: "p_db".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(1));
    }
    let formal_abi = FormalKernelAbi {
        scalar_rules: vec![ScalarParamRule::Any; param_roles.len()],
        param_roles,
        arg_specs: Vec::new(),
        ret_specs,
        // The walk's sums, read.
        scratch_specs: vec![FormalScratchSpec::fixed(16, conv1d_scratch(req, &layout)?.sums_bytes, true, false)],
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [layout.threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [GridDimRule::Fixed(layout.blocks), GridDimRule::Fixed(slots), GridDimRule::Fixed(1)],
        smem_bytes: 0,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let sum_layout = ConvLayout { smem_bytes: 0, ..layout.clone() };
    let planned = plan_conv_kernel(spec.target_sm, facts, req, &sum_layout, kernel_name, params, formal_abi)?;
    Ok((planned, layout))
}

/// Emits a causal depthwise conv1d backward's second launch: each channel's tap and bias gradients `dw [C, K]`
/// and `db [C]` in their parameters' dtypes (`taps_dtype`, `bias_dtype`), rounded once, the sums its walk's programs wrote to its scratch (`emit_depthwise_conv1d_bwd_ptx`) added
/// program by program in order (compensated under `accurate`). A program is a channel block's (`grid.x`) tap
/// or bias (`grid.y`), each thread its walk's lanes: it reads the scratch's padded rows whole and unguarded, and
/// only its stores keep to the piece's channels.
pub fn emit_depthwise_conv1d_bwd_sums_ptx_with_facts(
    spec: DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let (planned, layout) = conv1d_bwd_sums_planned(&spec, facts)?;
    let req = spec.req;
    let (count, slots, vec) = (req.conv_width, conv1d_sum_slots(req), layout.vec);
    let programs = req.batch * layout.spans;
    let row_bytes = block_row_bytes(&layout);
    let lane = |prefix: &str| -> Vec<String> { (0..vec).map(|v| format!("{prefix}{v}")).collect() };
    let streams = sum_streams(facts, layout.threads, vec, req.accurate).min(1 << programs.ilog2());
    let totals: Vec<_> = (0..streams).map(|i| lane(&format!("%f_sum{i}_"))).collect();
    let (terms, comps) = (lane("%f_term"), lane("%f_comp"));
    let mut body = Vec::with_capacity(64);
    body.push("// Stage 4 causal depthwise conv1d backward: a block's tap or bias sums, program by program".into());
    for (param, reg) in [("p_scratch", "%rd_scratch"), ("p_dw", "%rd_dw")]
        .into_iter()
        .chain(req.has_bias.then_some(("p_db", "%rd_db")))
    {
        body.push(format!("ld.param.u64 {reg}, [{param}];"));
        body.push(format!("cvta.to.global.u64 {reg}, {reg};"));
    }
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_blk, %ctaid.x;".into());
    body.push("mov.u32 %r_slot, %ctaid.y;".into());
    // The thread's lanes of the block's slot in the first program's sums (`ConvScratch`), each program's
    // `blocks slots` rows past the one before.
    body.push(format!("mul.wide.u32 %rd_el, %r_blk, {slots};"));
    body.push("cvt.u64.u32 %rd_k, %r_slot;".into());
    body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
    body.push(format!("mul.lo.u64 %rd_el, %rd_el, {row_bytes};"));
    body.push(format!("mul.wide.u32 %rd_k, %r_tid, {};", vec * 4));
    body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
    body.push("add.u64 %rd_sp, %rd_scratch, %rd_el;".into());
    for name in totals.iter().flatten().chain(&comps) {
        body.push(format!("mov.f32 {name}, 0f00000000;"));
    }
    let stride = u64::from(layout.blocks) * u64::from(slots) * row_bytes;
    let add = |body: &mut Vec<String>, lane: &[String]| {
        emit_scratch_lanes(body, false, "%rd_sp", &terms);
        for (v, term) in terms.iter().enumerate() {
            emit_accumulate(body, &lane[v], req.accurate.then_some(comps[v].as_str()), term);
        }
        body.push(format!("add.u64 %rd_sp, %rd_sp, {stride};"));
    };
    let trips = programs / streams;
    if trips > 1 {
        body.push("mov.u32 %r_p, 0;".into());
        body.push("L_P:".into());
    }
    for lane in &totals {
        add(&mut body, lane);
    }
    if trips > 1 {
        body.push("add.u32 %r_p, %r_p, 1;".into());
        body.push(format!("setp.lt.u32 %p_more, %r_p, {trips};"));
        body.push("@%p_more bra L_P;".into());
    }
    for lane in &totals[..(programs % streams) as usize] {
        add(&mut body, lane);
    }
    let mut half = totals.len() / 2;
    while half > 0 {
        for i in 0..half {
            for (left, right) in totals[i].iter().zip(&totals[i + half]) {
                body.push(format!("add.f32 {left}, {left}, {right};"));
            }
        }
        half /= 2;
    }
    let sums = &totals[0];
    if req.accurate {
        for (sum, comp) in sums.iter().zip(&comps) {
            body.push(format!("sub.f32 {sum}, {sum}, {comp};"));
        }
    }
    emit_block_channels(&mut body, &spec, &layout);
    if req.has_bias {
        body.push(format!("setp.eq.u32 %p_bias, %r_slot, {count};"));
        body.push("@%p_bias bra L_BIAS;".into());
    }
    // `dw[c + v, slot]`.
    body.push(format!("mul.wide.u32 %rd_el, %r_c, {count};"));
    body.push("cvt.u64.u32 %rd_k, %r_slot;".into());
    body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
    body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, {}, %rd_dw;", spec.taps_dtype.element_bytes()));
    if count == 1 {
        emit_lanes_store(&mut body, sums, spec.taps_dtype, "%p_live");
    } else {
        for (v, total) in sums.iter().enumerate() {
            emit_element_store(&mut body, total, v as u32 * count, spec.taps_dtype);
        }
    }
    if req.has_bias {
        body.push("bra.uni L_EXIT;".into());
        body.push("L_BIAS:".into());
        body.push(format!("mul.wide.u32 %rd_el, %r_c, {};", spec.bias_dtype.element_bytes()));
        body.push("add.u64 %rd_ptr, %rd_db, %rd_el;".into());
        emit_lanes_store(&mut body, sums, spec.bias_dtype, "%p_live");
    }
    body.push("L_EXIT:".into());
    body.push("ret;".into());
    let mut f32_names: Vec<String> = ["%f_ky", "%f_kt"].map(String::from).to_vec();
    f32_names.extend(terms);
    f32_names.extend(totals.into_iter().flatten());
    f32_names.extend(comps);
    let reg_decls = lane_registers(
        ["%p_more", "%p_bias", "%p_sel", "%p_live"].map(String::from).to_vec(),
        ["%r_tid", "%r_blk", "%r_slot", "%r_p", "%r_fb", "%r_st", "%r_w", "%r_lb", "%r_cl", "%r_c"]
            .map(String::from)
            .to_vec(),
        ["%rd_scratch", "%rd_dw", "%rd_db", "%rd_el", "%rd_ptr", "%rd_sp", "%rd_c", "%rd_cl", "%rd_k"]
            .map(String::from)
            .to_vec(),
        f32_names,
    );
    finalize_planned_recurrence_kernel(Emitter::Conv1dBackward, facts, planned, 1, None, reg_decls, body)
}

#[cfg(test)]
pub(crate) fn run_conv_backward(
    spec: &DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
    operands: Vec<(&str, Vec<u8>)>,
) -> ([Vec<f32>; 4], ConvLayout) {
    use crate::codegen::machine::launch::{ParamVal, f16_to_f32, read_bf16s, read_f32s, run_ptx_grid_3d};
    let req = spec.req;
    let eb = spec.io_dtype.element_bytes() as usize;
    // Each gradient as its launch writes it: the input's and `state_in`'s in the input's dtype, the taps' and
    // bias's in theirs.
    let read_as = |dtype: ReductionIoDType, bytes: &[u8]| match dtype {
        ReductionIoDType::F32 => read_f32s(bytes),
        ReductionIoDType::Bf16 => read_bf16s(bytes),
        ReductionIoDType::F16 => bytes.as_chunks::<2>().0.iter().map(|b| f16_to_f32(u16::from_le_bytes(*b))).collect(),
    };
    let (rows, length, channels, taps) =
        (req.batch as usize, req.seq_len as usize, req.value_dim as usize, req.conv_width as usize);
    let layout = derive_conv1d_layout(spec, facts, true).unwrap();
    let walk = emit_depthwise_conv1d_bwd_ptx_with_facts(spec.clone(), facts).unwrap();
    let sums = emit_depthwise_conv1d_bwd_sums_ptx_with_facts(spec.clone(), facts).unwrap();
    let held = if req.has_state_in { rows * (taps - 1) * channels } else { 0 };
    let scratch = conv1d_scratch(req, &layout).unwrap();
    let mut named: Vec<(&str, Vec<u8>)> = operands;
    named.extend([
        ("p_dx", vec![0xAA; rows * length * channels * eb]),
        ("p_dstate_in", vec![0xAA; held * eb]),
        ("p_scratch", vec![0xAA; scratch.sums_bytes as usize]),
    ]);
    if layout.streamed {
        named.push(("p_slab", vec![0xAA; scratch.slab_bytes as usize]));
    }
    let mut params: Vec<(&str, ParamVal)> =
        named.iter().enumerate().map(|(index, (name, _))| (*name, ParamVal::Buf(index))).collect();
    params.extend([
        ("p_batch", ParamVal::U32(rows as u32)),
        ("p_seq", ParamVal::U32(length as u32)),
        ("p_channels", ParamVal::U32(channels as u32)),
    ]);
    let at = |name: &str| named.iter().position(|(each, _)| *each == name).unwrap();
    let (dx, dsin, sums_at) = (at("p_dx"), at("p_dstate_in"), at("p_scratch"));
    // Each launch's grid is its ABI's, fixed.
    let grid = |rules: [GridDimRule; 3]| {
        rules.map(|rule| match rule {
            GridDimRule::Fixed(extent) => extent,
            other => panic!("a conv backward lies on a fixed grid: {other:?}"),
        })
    };
    let walked = run_ptx_grid_3d(
        &walk.ptx_text,
        grid(walk.formal_abi.grid_rules),
        walk.threads_per_block,
        walk.smem_bytes,
        &params,
        named.iter().map(|(_, bytes)| bytes.clone()).collect(),
    );
    let summed = run_ptx_grid_3d(
        &sums.ptx_text,
        grid(sums.formal_abi.grid_rules),
        sums.threads_per_block,
        sums.smem_bytes,
        &[("p_scratch", ParamVal::Buf(0)), ("p_dw", ParamVal::Buf(1)), ("p_db", ParamVal::Buf(2))],
        vec![
            walked.buffers[sums_at].clone(),
            vec![0xAA; channels * taps * spec.taps_dtype.element_bytes() as usize],
            vec![0xAA; if req.has_bias { channels * spec.bias_dtype.element_bytes() as usize } else { 0 }],
        ],
    );
    let grads = [
        read_as(spec.io_dtype, &walked.buffers[dx]),
        read_as(spec.io_dtype, &walked.buffers[dsin]),
        read_as(spec.taps_dtype, &summed.buffers[1]),
        read_as(spec.bias_dtype, &summed.buffers[2]),
    ];
    (grads, layout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::abi::GridDimRule;
    use crate::codegen::ir::MmaDType;
    use crate::codegen::recurrence::DecayKind;
    use crate::codegen::machine::launch::{
        ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, read_f32s, run_ptx_grid, s32_bytes,
    };

    fn bf16(x: f32) -> f32 {
        bf16_to_f32(f32_to_bf16(x))
    }

    fn conv_req(batch: u32, seq_len: u32, channels: u32, taps: u32) -> RecurrencePlanRequest {
        RecurrencePlanRequest {
            kind: RecurrenceKernelKind::DepthwiseConv1dFwd,
            dtype: MmaDType::Bf16,
            decay: DecayKind::None,
            delta_rule: false,
            batch,
            seq_len,
            num_heads: 1,
            key_dim: 1,
            value_dim: channels,
            conv_width: taps,
            has_skip: false,
            has_state_in: true,
            has_state_out: true,
            has_silu: true,
            has_bias: true,
            accurate: true,
            uses_pdl: false,
            requested_chunk_size: 0,
            requested_value_block: 0,
        }
    }

    /// Each piece's output and the state out of `spec`'s conv on the CPU, `XLA`'s arithmetic
    /// (`short_conv.xla_conv1d`): the window's inputs of another document zero, the tokens before the call
    /// `state_in`'s of the row's first document, an invalid token's output zero, a normalized piece's heads
    /// each over its length.
    #[allow(clippy::too_many_arguments)]
    fn reference(
        spec: &DepthwiseConv1dSpec,
        x: &[f32],
        w: &[f32],
        bias: &[f32],
        state: &[f32],
        valid: &[i32],
        docs: &[i32],
    ) -> (Vec<Vec<f32>>, Vec<f32>) {
        let req = spec.req;
        let (rows, length, channels, taps) =
            (req.batch as usize, req.seq_len as usize, req.value_dim as usize, req.conv_width as usize);
        let hist = taps - 1;
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let input = |b: usize, pos: isize, c: usize| -> (f32, i32) {
            if pos >= 0 {
                (x[(b * length + pos as usize) * channels + c], docs[b * length + pos as usize])
            } else {
                (state[(b * hist + (pos + hist as isize) as usize) * channels + c], docs[b * length])
            }
        };
        let mut convolved = vec![0.0f32; rows * length * channels];
        for b in 0..rows {
            for t in 0..length {
                for c in 0..channels {
                    let own = docs[b * length + t];
                    let mut pre = 0.0f32;
                    for j in 0..taps {
                        let (value, doc) = input(b, t as isize - (hist - j) as isize, c);
                        let value = if spec.has_documents && doc != own { 0.0 } else { value };
                        pre = if j == 0 { value * w[c * taps] } else { value.mul_add(w[c * taps + j], pre) };
                    }
                    convolved[(b * length + t) * channels + c] = silu(pre + bias[c]);
                }
            }
        }
        let eps = f32::from_bits(spec.norm_eps_bits);
        let mut outs = Vec::new();
        let mut first = 0;
        for piece in &spec.pieces {
            let width = piece.width as usize;
            let mut out = vec![0.0f32; rows * length * width];
            for row in 0..rows * length {
                let values = &convolved[row * channels + first..row * channels + first + width];
                let head = if piece.head == 0 { width } else { piece.head as usize };
                for (h, group) in values.chunks(head).enumerate() {
                    let inverse = if piece.head == 0 {
                        1.0
                    } else {
                        1.0 / (group.iter().map(|v| v * v).sum::<f32>() + eps).sqrt()
                    };
                    let valid_row = !spec.has_valid || valid[row] != 0;
                    for (i, v) in group.iter().enumerate() {
                        let y = if valid_row { v * inverse } else { 0.0 };
                        out[row * width + h * head + i] = if piece.out_dtype == ReductionIoDType::Bf16 { bf16(y) } else { y };
                    }
                }
            }
            outs.push(out);
            first += width;
        }
        let mut state_out = vec![0.0f32; rows * hist * channels];
        for b in 0..rows {
            for j in 0..hist {
                for c in 0..channels {
                    state_out[(b * hist + j) * channels + c] = input(b, length as isize - (hist - j) as isize, c).0;
                }
            }
        }
        (outs, state_out)
    }

    /// `spec`'s kernel run on the PTX machine: each piece's output and the state out.
    #[allow(clippy::too_many_arguments)]
    fn run(
        spec: &DepthwiseConv1dSpec,
        x: &[f32],
        w: &[f32],
        bias: &[f32],
        state: &[f32],
        valid: &[i32],
        docs: &[i32],
    ) -> (Vec<Vec<f32>>, Vec<f32>) {
        let req = spec.req;
        let (rows, length, channels, hist) =
            (req.batch as usize, req.seq_len as usize, req.value_dim as usize, req.conv_width as usize - 1);
        let kernel = emit_depthwise_conv1d_fwd_ptx(spec.clone()).unwrap();
        let GridDimRule::CeilDivArgDim { div, mul, .. } = kernel.formal_abi.grid_rules[1] else {
            panic!("a conv's programs are its spans' channel blocks");
        };
        let mut params: Vec<(String, ParamVal)> = Vec::new();
        let held = |dtype: ReductionIoDType, values: &[f32]| {
            if dtype == ReductionIoDType::F32 { f32_bytes(values) } else { bf16_bytes(values) }
        };
        let mut buffers = vec![bf16_bytes(x), held(spec.taps_dtype, w), held(spec.bias_dtype, bias), bf16_bytes(state)];
        for (index, name) in ["p_x", "p_w", "p_bias", "p_state_in"].into_iter().enumerate() {
            params.push((name.into(), ParamVal::Buf(index)));
        }
        if spec.has_valid {
            params.push(("p_valid".into(), ParamVal::Buf(buffers.len())));
            buffers.push(s32_bytes(valid));
        }
        if spec.has_documents {
            params.push(("p_documents".into(), ParamVal::Buf(buffers.len())));
            buffers.push(s32_bytes(docs));
        }
        let outs_at = buffers.len();
        for (index, piece) in spec.pieces.iter().enumerate() {
            params.push((format!("p_out{index}"), ParamVal::Buf(buffers.len())));
            buffers.push(vec![0xAA; rows * length * piece.width as usize * piece.out_dtype.element_bytes() as usize]);
        }
        params.push(("p_state_out".into(), ParamVal::Buf(buffers.len())));
        buffers.push(vec![0xAA; rows * hist * channels * 2]);
        params.extend([
            ("p_batch".into(), ParamVal::U32(rows as u32)),
            ("p_seq".into(), ParamVal::U32(length as u32)),
            ("p_channels".into(), ParamVal::U32(channels as u32)),
        ]);
        let named: Vec<(&str, ParamVal)> = params.iter().map(|(name, value)| (name.as_str(), value.clone())).collect();
        let res = run_ptx_grid(
            &kernel.ptx_text,
            [rows as u32, (length as u32).div_ceil(div) * mul],
            kernel.threads_per_block,
            kernel.smem_bytes,
            &named,
            buffers,
        );
        let outs = spec
            .pieces
            .iter()
            .enumerate()
            .map(|(index, piece)| match piece.out_dtype {
                ReductionIoDType::F32 => read_f32s(&res.buffers[outs_at + index]),
                _ => read_bf16s(&res.buffers[outs_at + index]),
            })
            .collect();
        (outs, read_bf16s(&res.buffers[outs_at + spec.pieces.len()]))
    }

    #[test]
    fn a_normalized_head_of_any_width_lies_whole_in_a_program_of_whole_warps() {
        // Heads of 80 and 112 channels at four a thread take multiple subgroups of four lanes.
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        for (head, width) in [(80u32, 640u32), (112, 896), (128, 1024)] {
            let mut spec = DepthwiseConv1dSpec::whole(
                TargetSm::Sm103a,
                ReductionIoDType::Bf16,
                conv_req(2, 64, width + 512, 4),
            );
            spec.pieces = vec![
                ConvPiece { width, head, out_dtype: ReductionIoDType::Bf16 },
                ConvPiece { width: 512, head: 0, out_dtype: ReductionIoDType::Bf16 },
            ];
            let layout = derive_conv1d_layout(&spec, facts, false).unwrap();
            let group = head / layout.vec;
            assert!(layout.threads.is_multiple_of(32) && layout.threads.is_multiple_of(group), "head {head}: {layout:?}");
            assert!(layout.threads <= facts.max_threads_per_block, "head {head}: {layout:?}");
        }
    }

    #[test]
    fn a_conv_of_pieces_spans_documents_and_a_valid_mask_is_xlas() {
        // A gated delta rule's conv in spans of a row's tokens: its queries and keys each normalized over
        // their heads (a butterfly's two threads, and a shared sum's three), its values in fp32, packed
        // documents, invalid tokens, and the state carried in and out.
        // A filter of 80 taps, past a thread's registers, streams its taps and inputs (`ConvLayout::streamed`).
        // Two hold their taps and bias in bf16, held and streamed, each read widened.
        use ReductionIoDType::{Bf16, F32};
        for (head, rows, length, taps, params) in
            [(4u32, 2usize, 80usize, 4usize, F32), (6, 1, 40, 4, Bf16), (80, 1, 40, 4, F32),
             (4, 1, 24, 80, Bf16), (4, 1, 24, 80, F32)]
        {
            let widths = [2 * head, 2 * head, 8];
            let channels: usize = widths.iter().sum::<u32>() as usize;
            let mut spec = DepthwiseConv1dSpec::whole(
                TargetSm::Sm103a,
                ReductionIoDType::Bf16,
                conv_req(rows as u32, length as u32, channels as u32, taps as u32),
            );
            spec.pieces = vec![
                ConvPiece { width: widths[0], head, out_dtype: ReductionIoDType::Bf16 },
                ConvPiece { width: widths[1], head, out_dtype: ReductionIoDType::Bf16 },
                ConvPiece { width: widths[2], head: 0, out_dtype: ReductionIoDType::F32 },
            ];
            spec.has_valid = true;
            spec.has_documents = true;
            (spec.taps_dtype, spec.bias_dtype) = (params, params);
            let layout = derive_conv1d_layout(&spec, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), false).unwrap();
            assert_eq!(layout.streamed, taps == 80, "{layout:?}");
            assert!(layout.spans > 1 || layout.streamed, "the walk crosses spans: {layout:?}");
            let held = |value: f32| if params == Bf16 { bf16(value) } else { value };
            let x: Vec<f32> = (0..rows * length * channels).map(|i| bf16((((i * 7 + 3) % 23) as f32 - 11.0) * 0.09)).collect();
            let w: Vec<f32> = (0..channels * taps).map(|i| held((((i * 5 + 1) % 11) as f32 - 5.0) * 0.12)).collect();
            let bias: Vec<f32> = (0..channels).map(|i| held(((i % 5) as f32 - 2.0) * 0.05)).collect();
            let state: Vec<f32> = (0..rows * (taps - 1) * channels).map(|i| bf16((((i * 3 + 2) % 13) as f32 - 6.0) * 0.1)).collect();
            let valid: Vec<i32> = (0..rows * length).map(|i| i32::from(i % 9 != 4)).collect();
            let docs: Vec<i32> = (0..rows * length).map(|i| ((i % length) / 13 + i / length * 100) as i32).collect();
            let (want, want_state) = reference(&spec, &x, &w, &bias, &state, &valid, &docs);
            let (got, got_state) = run(&spec, &x, &w, &bias, &state, &valid, &docs);
            for (index, (got, want)) in got.iter().zip(&want).enumerate() {
                let bound = if spec.pieces[index].out_dtype == ReductionIoDType::F32 { 1e-5 } else { 1e-2 };
                for (i, (g, r)) in got.iter().zip(want).enumerate() {
                    assert!((g - r).abs() <= bound * r.abs().max(1.0), "head {head}: piece {index} [{i}] {g} != {r}");
                }
            }
            assert_eq!(got_state, want_state, "head {head}: the state out is the window after the last token");
        }
    }

    #[test]
    fn a_zero_epsilon_conv_preserves_a_valid_heads_direction_under_rescaling() {
        let mut req = conv_req(1, 2, 2, 2);
        req.accurate = false;
        req.has_silu = false;
        let mut spec = DepthwiseConv1dSpec::whole(TargetSm::Sm103a, ReductionIoDType::Bf16, req);
        spec.pieces[0].head = 2;
        spec.norm_eps_bits = 0;
        // The second vector is normal bf16. Its squared length needs subnormal fp32.
        let small = 2.0f32.powi(-65);
        let (out, _) = run(&spec, &[1.0, 0.0, small, 0.0], &[0.0, 1.0, 0.0, 1.0], &[0.0; 2], &[0.0; 2], &[], &[]);
        assert_eq!(out[0], [1.0, 0.0, 1.0, 0.0]);
    }

    /// The gradients of `spec`'s conv (`reference`) in float64: of its input, `state_in`, taps and bias, from each
    /// piece's output gradient `dys` and the `state_out` cotangent `dsout`.
    #[allow(clippy::too_many_arguments)]
    fn reference_grads(
        spec: &DepthwiseConv1dSpec,
        x: &[f32],
        w: &[f32],
        bias: &[f32],
        state: &[f32],
        valid: &[i32],
        docs: &[i32],
        dys: &[Vec<f32>],
        dsout: &[f32],
    ) -> [Vec<f64>; 4] {
        let req = spec.req;
        let (rows, length, channels, taps) =
            (req.batch as usize, req.seq_len as usize, req.value_dim as usize, req.conv_width as usize);
        let hist = taps - 1;
        let input = |b: usize, pos: isize, c: usize| -> (f64, i32) {
            if pos >= 0 {
                (f64::from(x[(b * length + pos as usize) * channels + c]), docs[b * length + pos as usize])
            } else {
                (f64::from(state[(b * hist + (pos + hist as isize) as usize) * channels + c]), docs[b * length])
            }
        };
        let read = |b: usize, t: usize, j: usize, c: usize| -> f64 {
            let (value, doc) = input(b, t as isize - (hist - j) as isize, c);
            if spec.has_documents && doc != docs[b * length + t] { 0.0 } else { value }
        };
        let (mut pre, mut act) = (vec![0.0f64; rows * length * channels], vec![0.0f64; rows * length * channels]);
        for b in 0..rows {
            for t in 0..length {
                for c in 0..channels {
                    let at = (b * length + t) * channels + c;
                    pre[at] = (0..taps).map(|j| read(b, t, j, c) * f64::from(w[c * taps + j])).sum::<f64>() + f64::from(bias[c]);
                    act[at] = pre[at] / (1.0 + (-pre[at]).exp());
                }
            }
        }
        // Each token's pre-activation gradient: its pieces' output gradients through their heads' norms.
        let mut dpre = vec![0.0f64; rows * length * channels];
        let mut first = 0;
        for (piece, dy) in spec.pieces.iter().zip(dys) {
            let width = piece.width as usize;
            let head = if piece.head == 0 { width } else { piece.head as usize };
            for row in 0..rows * length {
                let live = if !spec.has_valid || valid[row] != 0 { 1.0 } else { 0.0 };
                for h in 0..width / head {
                    let at = |i: usize| row * channels + first + h * head + i;
                    let g: Vec<f64> = (0..head).map(|i| live * f64::from(dy[row * width + h * head + i])).collect();
                    let da: Vec<f64> = if piece.head == 0 {
                        g
                    } else {
                        let sum: f64 = (0..head).map(|i| act[at(i)] * act[at(i)]).sum();
                        let r = 1.0 / (sum + f64::from(f32::from_bits(spec.norm_eps_bits))).sqrt();
                        let dot: f64 = (0..head).map(|i| act[at(i)] * r * g[i]).sum();
                        (0..head).map(|i| r * (g[i] - act[at(i)] * r * dot)).collect()
                    };
                    for (i, d) in da.iter().enumerate() {
                        let v = pre[at(i)];
                        let s = 1.0 / (1.0 + (-v).exp());
                        dpre[at(i)] = d * s * (1.0 + v * (1.0 - s));
                    }
                }
            }
            first += width;
        }
        let (mut dx, mut dsin) = (vec![0.0f64; rows * length * channels], vec![0.0f64; rows * hist * channels]);
        let (mut dw, mut db) = (vec![0.0f64; channels * taps], vec![0.0f64; channels]);
        for b in 0..rows {
            for t in 0..length {
                for c in 0..channels {
                    let d = dpre[(b * length + t) * channels + c];
                    db[c] += d;
                    for j in 0..taps {
                        dw[c * taps + j] += read(b, t, j, c) * d;
                        let pos = t as isize - (hist - j) as isize;
                        let (_, doc) = input(b, pos, c);
                        if spec.has_documents && doc != docs[b * length + t] {
                            continue;
                        }
                        let term = f64::from(w[c * taps + j]) * d;
                        if pos >= 0 {
                            dx[(b * length + pos as usize) * channels + c] += term;
                        } else {
                            dsin[(b * hist + (pos + hist as isize) as usize) * channels + c] += term;
                        }
                    }
                }
            }
            // `state_out` slot `k` holds position `T - (K - 1) + k`: its cotangent that position's.
            for k in 0..hist {
                for c in 0..channels {
                    let pos = length as isize - hist as isize + k as isize;
                    let g = f64::from(dsout[(b * hist + k) * channels + c]);
                    if pos >= 0 {
                        dx[(b * length + pos as usize) * channels + c] += g;
                    } else {
                        dsin[(b * hist + (pos + hist as isize) as usize) * channels + c] += g;
                    }
                }
            }
        }
        [dx, dsin, dw, db]
    }

    /// `spec`'s backward run on the PTX machine on `facts` (`run_conv_backward`) of its bf16 input, fp32 taps and
    /// bias, each piece's output gradient, `state_in` and its cotangent, the masks.
    #[allow(clippy::too_many_arguments)]
    fn run_backward(
        spec: &DepthwiseConv1dSpec,
        facts: NvidiaTargetFacts,
        x: &[f32],
        w: &[f32],
        bias: &[f32],
        state: &[f32],
        valid: &[i32],
        docs: &[i32],
        dys: &[Vec<f32>],
        dsout: &[f32],
    ) -> ([Vec<f32>; 4], ConvLayout) {
        let names: Vec<String> = (0..dys.len()).map(|index| format!("p_dy{index}")).collect();
        let held = |dtype: ReductionIoDType, values: &[f32]| {
            if dtype == ReductionIoDType::F32 { f32_bytes(values) } else { bf16_bytes(values) }
        };
        let mut operands: Vec<(&str, Vec<u8>)> =
            vec![("p_x", held(spec.io_dtype, x)), ("p_w", held(spec.taps_dtype, w))];
        for ((name, piece), dy) in names.iter().zip(&spec.pieces).zip(dys) {
            operands.push((name.as_str(), held(piece.out_dtype, dy)));
        }
        operands.extend([
            ("p_bias", held(spec.bias_dtype, bias)),
            ("p_state_in", held(spec.io_dtype, state)),
            ("p_dstate_out", held(spec.io_dtype, dsout)),
            ("p_valid", s32_bytes(valid)),
            ("p_documents", s32_bytes(docs)),
        ]);
        run_conv_backward(spec, facts, operands)
    }

    #[test]
    fn a_conv_backward_of_pieces_documents_and_a_valid_mask_is_the_float64_gradient() {
        // A gated delta rule's conv as the forward's test: normalized heads summed by a butterfly and through
        // shared memory, fp32 values, packed documents, invalid tokens, state in and out, its walk in spans of
        // a row's tokens, and a row shorter than the window; a filter of 48 taps streams
        // (`emit_streamed_backward`). Every gradient is float64's
        // within fp32's sums of bf16 inputs; a walk streamed for want of registers, its channels a thread the
        // held walk's, agrees with its input and `state_in` gradients to the bit (the taps' and bias's sums
        // apart by its spans alone).
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let mut compared = 0;
        // The last, a row of one token in a span of two under a zero eps and no bias: its padded token's
        // activation zero, its head's norm zero. Two hold their taps and bias in bf16, streamed and held: read
        // widened, their gradients rounded once to bf16. One takes its input and its gradient in fp32, the held
        // walk's next input in flight in fp32 lanes of its own.
        use ReductionIoDType::{Bf16, F32};
        for (head, rows, length, taps, accurate, eps, params, io) in
            [(4u32, 2usize, 80usize, 4usize, false, 1e-6f32, F32, Bf16), (6, 1, 40, 4, true, 1e-6, F32, F32),
             (4, 1, 24, 48, false, 1e-6, Bf16, Bf16), (4, 2, 30, 3, true, 1e-6, Bf16, Bf16),
             (4, 1, 2, 4, false, 1e-6, F32, Bf16), (128, 17, 40, 4, false, 1e-6, F32, Bf16),
             (2, 1, 1, 2, false, 0.0, F32, Bf16)]
        {
            let widths = [2 * head, 2 * head, 8];
            let channels: usize = widths.iter().sum::<u32>() as usize;
            let mut req = conv_req(rows as u32, length as u32, channels as u32, taps as u32);
            req.kind = RecurrenceKernelKind::DepthwiseConv1dBwd;
            req.dtype = io.to_mma_dtype();
            req.accurate = accurate;
            let mut spec = DepthwiseConv1dSpec::whole(TargetSm::Sm103a, io, req);
            spec.pieces = vec![
                ConvPiece { width: widths[0], head, out_dtype: ReductionIoDType::Bf16 },
                ConvPiece { width: widths[1], head, out_dtype: ReductionIoDType::Bf16 },
                ConvPiece { width: widths[2], head: 0, out_dtype: ReductionIoDType::F32 },
            ];
            spec.has_valid = true;
            spec.has_documents = true;
            spec.norm_eps_bits = eps.to_bits();
            (spec.taps_dtype, spec.bias_dtype) = (params, params);
            let hist = taps - 1;
            let held = |dtype: ReductionIoDType, value: f32| if dtype == Bf16 { bf16(value) } else { value };
            let x: Vec<f32> = (0..rows * length * channels)
                .map(|i| held(io, (((i * 7 + 3) % 23) as f32 - 11.0) * 0.09))
                .collect();
            let w: Vec<f32> = (0..channels * taps)
                .map(|i| held(params, (((i * 5 + 1) % 11) as f32 - 5.0) * 0.12))
                .collect();
            let bias: Vec<f32> = (0..channels)
                .map(|i| if eps == 0.0 { 0.0 } else { held(params, ((i % 5) as f32 - 2.0) * 0.05) })
                .collect();
            let state: Vec<f32> = (0..rows * hist * channels)
                .map(|i| held(io, (((i * 3 + 2) % 13) as f32 - 6.0) * 0.1))
                .collect();
            let valid: Vec<i32> = (0..rows * length).map(|i| i32::from(i % 9 != 4)).collect();
            let docs: Vec<i32> = (0..rows * length).map(|i| ((i % length) / 13 + i / length * 100) as i32).collect();
            let dys: Vec<Vec<f32>> = spec
                .pieces
                .iter()
                .enumerate()
                .map(|(index, piece)| {
                    (0..rows * length * piece.width as usize)
                        .map(|i| held(piece.out_dtype, (((i * 11 + 5 * index + 1) % 17) as f32 - 8.0) * 0.07))
                        .collect()
                })
                .collect();
            let dsout: Vec<f32> = (0..rows * hist * channels)
                .map(|i| held(io, (((i * 13 + 4) % 19) as f32 - 9.0) * 0.05))
                .collect();
            let want = reference_grads(&spec, &x, &w, &bias, &state, &valid, &docs, &dys, &dsout);
            let (got, layout) = run_backward(&spec, b300, &x, &w, &bias, &state, &valid, &docs, &dys, &dsout);
            assert_eq!(layout.streamed, taps == 48, "{layout:?}");
            assert!(layout.spans > 1 || layout.streamed || length < taps, "the walk crosses spans: {layout:?}");
            if head == 128 {
                assert!(
                    layout.sums.iter().flatten().all(|sum| sum.shared_slots(layout.threads) == 0),
                    "warps can normalize these heads independently"
                );
                let programs = req.batch * layout.spans;
                let streams = sum_streams(b300, layout.threads, layout.vec, accurate);
                assert!(programs / streams > 1 && !programs.is_multiple_of(streams));
            }
            // The input's and `state_in`'s gradients each rounded once to a bf16 input's dtype, and bf16 parameters'
            // theirs: half a unit of its value.
            for (index, (name, (got, want))) in ["dx", "dstate_in", "dw", "db"].iter().zip(got.iter().zip(&want)).enumerate() {
                let scale = want.iter().fold(1.0f64, |most, v| most.max(v.abs()));
                let rounded = if [io, io, params, params][index] == Bf16 { 2f64.powi(-8) } else { 0.0 };
                for (i, (g, r)) in got.iter().zip(want).enumerate() {
                    let bound = 1e-4 * scale + rounded * r.abs();
                    assert!((f64::from(*g) - r).abs() <= bound, "taps {taps}: {name}[{i}] {g} != {r}");
                }
            }
            // The same conv streamed for want of registers, a register file's share holding one streamed channel
            // a thread as the held walk holds: its input and `state_in` gradients the held walk's.
            if !layout.streamed {
                let mut narrow = b300;
                // Two streamed channels still fit below the cost of holding one
                // four-tap channel. Shorter filters need a smaller register file.
                narrow.thread_registers = if taps >= 4 {
                    thread_registers(&spec, streamed_channel_registers(true), 2, STREAMED_SCALARS, true, true) as u32
                } else {
                    32
                };
                narrow.block_registers = 40 * 1024;
                let (streamed, narrow_layout) =
                    run_backward(&spec, narrow, &x, &w, &bias, &state, &valid, &docs, &dys, &dsout);
                assert!(narrow_layout.streamed, "{narrow_layout:?}");
                if narrow_layout.vec != layout.vec {
                    continue;
                }
                compared += 1;
                assert_eq!(streamed[0], got[0], "taps {taps}: dx streamed");
                assert_eq!(streamed[1], got[1], "taps {taps}: dstate_in streamed");
                // bf16 parameters' gradients a unit of bf16 apart where their sums straddle a rounding.
                let unit = if params == Bf16 { 2f32.powi(-7) } else { 0.0 };
                for (name, (s, g)) in ["dw", "db"].iter().zip(streamed[2..].iter().zip(&got[2..])) {
                    for (i, (a, b)) in s.iter().zip(g).enumerate() {
                        let bound = 1e-5 * b.abs().max(1.0) + unit * b.abs();
                        assert!((a - b).abs() <= bound, "taps {taps}: {name}[{i}] {a} != {b}");
                    }
                }
            }
        }
        assert!(compared >= 2, "the streamed walk met the held one's channels a thread on {compared} convs");
    }

    #[test]
    fn a_conv_at_a_training_shape_certifies_on_its_whole_grid() {
        // A gated delta rule's conv over a 4096-token row, held and streamed: past the programs the audit runs
        // one by one, so each backward launch's scratch is proven on its grid whole by its addresses' affine form
        // (`machine::affine`): every program's sums and slab written, the slab read back by its writer, the
        // sums read by the second launch. Each piece's head sums, which only its channel blocks run, are audited
        // in the forward and the backward alike, the key piece's blocks lying past the first programs of an axis.
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let mut narrow = b300;
        narrow.thread_registers = 32;
        type Emit = fn(DepthwiseConv1dSpec, NvidiaTargetFacts) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>>;
        let grid_whole = |spec: DepthwiseConv1dSpec, facts: NvidiaTargetFacts, emit: Emit| {
            let kernel = emit(spec, facts).unwrap();
            let programs: u32 = kernel
                .formal_abi
                .grid_rules
                .iter()
                .map(|rule| match rule {
                    GridDimRule::Fixed(extent) => *extent,
                    other => panic!("{other:?}"),
                })
                .product();
            assert!(programs > 64, "{}: {programs} programs", kernel.symbol);
        };
        // Each kernel's audit is a thread's.
        std::thread::scope(|scope| {
            for (facts, streamed) in [(b300, false), (narrow, true)] {
                let mut req = conv_req(1, 4096, 16384, 4);
                req.kind = RecurrenceKernelKind::DepthwiseConv1dBwd;
                let mut spec = DepthwiseConv1dSpec::whole(TargetSm::Sm103a, ReductionIoDType::Bf16, req);
                spec.pieces = vec![
                    ConvPiece { width: 4096, head: 128, out_dtype: ReductionIoDType::Bf16 },
                    ConvPiece { width: 4096, head: 128, out_dtype: ReductionIoDType::Bf16 },
                    ConvPiece { width: 8192, head: 0, out_dtype: ReductionIoDType::F32 },
                ];
                spec.has_valid = true;
                spec.has_documents = true;
                let layout = derive_conv1d_layout(&spec, facts, true).unwrap();
                assert_eq!(layout.streamed, streamed, "{layout:?}");
                let mut forward = spec.clone();
                forward.req.kind = RecurrenceKernelKind::DepthwiseConv1dFwd;
                scope.spawn(move || emit_depthwise_conv1d_fwd_ptx_with_facts(forward, facts).unwrap());
                let sums = spec.clone();
                scope.spawn(move || grid_whole(spec, facts, emit_depthwise_conv1d_bwd_ptx_with_facts));
                scope.spawn(move || grid_whole(sums, facts, emit_depthwise_conv1d_bwd_sums_ptx_with_facts));
            }
            // Plain bf16 K=4 backward preserves paired 2-channel b32 prefetch (`vec == 2`) within residency budget.
            let mut plain_req = conv_req(2, 256, 2560, 4);
            plain_req.kind = RecurrenceKernelKind::DepthwiseConv1dBwd;
            plain_req.accurate = false;
            let plain_spec = DepthwiseConv1dSpec::whole(TargetSm::Sm103a, ReductionIoDType::Bf16, plain_req);
            let plain_layout = derive_conv1d_layout(&plain_spec, b300, true).unwrap();
            assert!(!plain_layout.streamed && plain_layout.vec == 2, "{plain_layout:?}");

            // A streamed filter of 48 taps over enough spans that a program's walk passes the verifier's unrolled
            // steps: its constant-trip token and tap loops each proven once by their affine form.
            let mut req = conv_req(1, 24960, 512, 48);
            req.kind = RecurrenceKernelKind::DepthwiseConv1dBwd;
            let spec = DepthwiseConv1dSpec::whole(TargetSm::Sm103a, ReductionIoDType::Bf16, req);
            let layout = derive_conv1d_layout(&spec, b300, true).unwrap();
            assert!(layout.streamed && layout.spans * layout.blocks > 64, "{layout:?}");
            scope.spawn(move || emit_depthwise_conv1d_bwd_ptx_with_facts(spec, b300).unwrap());
        });
    }

    #[test]
    fn a_count_of_taps_past_any_register_file_streams_and_wraps_no_count() {
        // 5 * K + 27 wraps to 1 in u32 at this K: counted narrow, the walk was laid out held, a register name a
        // tap. Counted wide, a forward over packed documents streams its taps from memory.
        let taps = 858_993_454u32;
        let mut spec = DepthwiseConv1dSpec::whole(TargetSm::Sm103a, ReductionIoDType::Bf16, conv_req(1, 1, 1, taps));
        spec.has_documents = true;
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let layout = derive_conv1d_layout(&spec, facts, false).unwrap();
        assert!(layout.streamed, "{layout:?}");
    }
}
