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
    AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, FormalScratchSpec, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::recurrence::lanes::{
    LaneLaunch, TRANSFER, at, emit_inverse_norm, emit_lane_sum, emit_lanes_fetch, emit_lanes_load, emit_lanes_store,
    emit_lanes_widen, emit_mask_ptr, emit_packed_lanes_fetch, emit_scratch_lanes, emit_token_ptr, emit_widened,
    lane_names, lane_registers, plan_lane_kernel,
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
    /// Two buffers of one partial per subgroup where more than one subgroup holds a head.
    pub smem_bytes: u32,
    /// Conservative `.minnctapersm` occupancy hint derived from register/thread residency.
    pub min_cta: u32,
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

/// Whether a held walk packs its 16-bit input window as `vec / 2` `.b32` register pairs (`vec >= 2`),
/// halving window register pressure and shift moves while widening pairs on the fly.
const fn uses_packed_window(spec: &DepthwiseConv1dSpec, vec: u32, streamed: bool) -> bool {
    !streamed && !matches!(spec.io_dtype, ReductionIoDType::F32) && vec >= 2
}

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
    let base = per_channel * u64::from(vec) + prefetch_registers(spec, vec, backward, streamed) + scalars;
    if uses_packed_window(spec, vec, streamed) {
        base.saturating_sub(u64::from(spec.req.conv_width) * u64::from(vec / 2))
    } else {
        base
    }
}

/// Words held in flight by software prefetch (`emit_dy_fetch`, `emit_window_fetch`, and held forward
/// `emit_lanes_fetch`) across `vec` channels: two 16-bit channels pack into one 32-bit word (`ceil(vec / 2)`),
/// while fp32 channels take one register each. Held forward prefetches the next token's input; streamed backward
/// prefetches only `dy`; held backward prefetches both `dy` and the next input.
fn prefetch_registers(spec: &DepthwiseConv1dSpec, vec: u32, backward: bool, streamed: bool) -> u64 {
    let packed = |dtype: ReductionIoDType| {
        if dtype == ReductionIoDType::F32 { u64::from(vec) } else { u64::from(vec.div_ceil(2)) }
    };
    let next_words = if streamed { 0 } else { packed(spec.io_dtype) };
    if !backward {
        return next_words;
    }
    let dy_words = spec.pieces.iter().map(|piece| packed(piece.out_dtype)).max().unwrap_or(0);
    dy_words + next_words
}

/// A thread's base registers a channel at a walk's peak over `taps` taps (excluding in-flight backward prefetch
/// words counted by `prefetch_registers`): the forward's taps, window and bias, its pre-activation, sigmoid and
/// quotient; the backward's taps, window, later tokens' gradients, tap and bias sums (twice compensated,
/// `accurate`) and its token's live working values.
fn channel_registers(taps: u32, backward: bool, accurate: bool) -> u64 {
    let taps = u64::from(taps);
    if !backward {
        2 * taps + 4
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
    let best_threads_for_vec = |vec: u32| -> Option<(u32, u32, u64)> {
        let regs = thread_registers(spec, per_channel, vec, scalars, backward, streamed).max(1);
        let mut mult = 32u32;
        for piece in &spec.pieces {
            if piece.head != 0 {
                mult = lcm(mult, piece.head / vec)?;
            }
        }
        if mult > facts.max_threads_per_block {
            return None;
        }
        let max_t = mult * (base_threads / mult).max(1);
        let occ_t = |t: u32| -> u64 {
            let most = (facts.resident_threads / t).max(1);
            let held = (u64::from(facts.block_registers) / (u64::from(t) * regs))
                .min(u64::from(most))
                .max(1);
            held * u64::from(t)
        };
        let mut best_t = max_t;
        let mut best_active = occ_t(max_t);
        if !streamed && max_t > mult {
            let mut cand = max_t / 2;
            while cand >= mult.max(128) {
                if cand.is_multiple_of(mult) {
                    let active = occ_t(cand);
                    if active > best_active || (!backward && active == best_active && cand < best_t) {
                        best_t = cand;
                        best_active = active;
                    }
                }
                cand /= 2;
            }
        }
        Some((mult, best_t, best_active))
    };
    let target_active = u64::from((facts.resident_threads / 2).max(1));
    let vec = if can_vec8 {
        let best_wl = fitting(warp_budget)
            .filter(|&v| v >= 4 && warp_local(v))
            .max_by_key(|&v| (best_threads_for_vec(v).map_or(0, |(_, _, a)| a).min(target_active), v));
        best_wl
            .or_else(|| fitting(warp_budget).find(|&vec| warp_local(vec)))
            .or_else(|| fitting(budget).next())
            .unwrap_or(1)
    } else {
        fitting(warp_budget)
            .find(|&vec| warp_local(vec))
            .or_else(|| fitting(budget).next())
            .unwrap_or(1)
    };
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
    let registers = thread_registers(spec, per_channel, vec, scalars, backward, streamed).max(1);
    let threads = best_threads_for_vec(vec)
        .ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?
        .1;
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
    let most = (facts.resident_threads / threads).max(1);
    let held = (u64::from(facts.block_registers) / (u64::from(threads) * registers)).min(u64::from(most));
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
        // Balance the two serial depths: tokens in a span vs partials per accumulator in the second
        // pass, weighting each span's scratch write + `K - 1` boundary recompute (`4 * taps`) against
        // one Pass-2 scalar partial load so long sequences do not inflate scratch traffic.
        let streams = sum_streams(facts, threads, vec, false);
        let terms = (u64::from(req.batch) * u64::from(length)).div_ceil(u64::from(streams));
        let weighted = terms.saturating_mul(u64::from(taps).saturating_mul(4).max(1));
        target = target.min(weighted.isqrt() as u32);
    }
    let tokens = target.max(length.min(taps.saturating_mul(8))).max(fewest).max(1);
    let spans = length.div_ceil(tokens);
    // A walk's positions are `u32` registers, one wrapped below zero naming the history before the call
    // (`emit_window_input`): the furthest, a backward's last span's past its tokens, and its history slot, held.
    let furthest = u64::from(spans) * u64::from(tokens) + 2 * u64::from(taps - 1);
    if furthest > u64::from(u32::MAX) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let partials = sums.iter().flatten().map(|sum| sum.shared_slots(threads)).max().unwrap_or(0);
    let mut scratch = SmemStorage::new(4)?;
    scratch.tile(2, partials, 4)?;
    let smem_bytes = scratch.bytes();
    let min_cta = if streamed {
        1
    } else {
        let safe_regs = registers.saturating_add(24);
        let by_regs = u64::from(facts.block_registers) / (u64::from(threads) * safe_regs);
        let by_smem = u64::from(facts.smem_per_sm)
            / u64::from(smem_bytes.saturating_add(facts.reserved_smem_per_cta).max(1));
        u32::try_from(by_regs.min(by_smem).min(u64::from(resident)))
            .unwrap_or(1)
            .clamp(1, 4)
    };
    Ok(ConvLayout { threads, vec, tokens, spans, blocks, streamed, starts, first_blocks, sums, smem_bytes, min_cta })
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

/// How a held walk stores its `K`-slot input window: `vec` FP32 registers per slot, or `vec / 2`
/// packed `.b32` pairs for 16-bit `io_dtype` with `vec >= 2`.
#[derive(Clone, Copy)]
enum WindowStorage<'a> {
    Float(&'a [Vec<String>]),
    Packed { words: &'a [Vec<String>], dtype: ReductionIoDType },
}

/// Moves `src_words` (e.g. `TRANSFER` or `NEXT_WORDS`) into packed window slot `slot`.
fn emit_store_packed_slot(body: &mut Vec<String>, words: &[Vec<String>], slot: usize, src_words: &[&str]) {
    for (p, lane) in words.iter().enumerate() {
        body.push(format!("mov.b32 {}, {};", lane[slot], src_words[p]));
    }
}

/// Stores packed 16-bit window slot `slot` directly to `[%rd_ptr]` where `pred` holds, skipping any
/// FP32->16-bit reconversion.
fn emit_packed_slot_store(body: &mut Vec<String>, words: &[Vec<String>], slot: usize, pred: &str) {
    let slot_words: Vec<&str> = words.iter().map(|lane| lane[slot].as_str()).collect();
    match slot_words.as_slice() {
        [w] => body.push(format!("@{pred} st.global.b32 [%rd_ptr], {w};")),
        _ => body.push(format!("@{pred} st.global.v{}.b32 [%rd_ptr], {{{}}};", slot_words.len(), slot_words.join(", "))),
    }
}

/// Typed transfer target for [`emit_window_fetch`]: either FP32/widening lane destinations
/// (`emit_lanes_fetch`) or direct packed 16-bit `.b32` words (`emit_packed_lanes_fetch`).
#[derive(Clone, Copy)]
enum FetchTarget<'a> {
    Lanes { words: &'a [&'a str], dsts: &'a [String] },
    PackedWords { words: &'a [&'a str], lanes: usize },
}

/// Input `slot` of the window from the conv's position `%r_pos` into `WindowStorage`: widens only
/// when `Float`, otherwise copies the fetched `.b32` pair words straight into the packed slot.
fn emit_window_slot_input(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    storage: WindowStorage<'_>,
    docs: &[String],
    slot: usize,
) {
    match storage {
        WindowStorage::Float(window) => emit_window_input(body, spec, window, docs, slot),
        WindowStorage::Packed { words, .. } => {
            emit_window_fetch(
                body,
                spec,
                FetchTarget::PackedWords { words: &TRANSFER, lanes: words.len() * 2 },
                &docs[slot],
                None,
            );
            emit_store_packed_slot(body, words, slot, &TRANSFER);
        }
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
    emit_window_fetch(body, spec, FetchTarget::Lanes { words: &TRANSFER, dsts: &inputs }, &docs[slot], None);
    emit_lanes_widen(body, &TRANSFER, &inputs, spec.io_dtype);
}

/// Issues `emit_window_input`'s transfers without waiting on them (`emit_lanes_fetch` /
/// `emit_packed_lanes_fetch`): the input's elements into `target`, its document into `doc`, none
/// where `gate` (a predicate) is given and does not hold.
fn emit_window_fetch(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    target: FetchTarget<'_>,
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
    match target {
        FetchTarget::Lanes { words, dsts } => emit_lanes_fetch(body, words, dsts, spec.io_dtype, "%p_ld"),
        FetchTarget::PackedWords { words, lanes } => emit_packed_lanes_fetch(body, words, lanes, "%p_ld"),
    }
    if spec.has_documents {
        body.push(format!("mov.u32 {doc}, %r_dfirst;"));
        emit_mask_ptr(body, "%rd_docs", "%r_pos");
        body.push(format!("@%p_in ld.global.u32 {doc}, [%rd_ptr];"));
    }
}

/// Visits every `(lane_v, tap_j, f32_input_reg)` across `0..=hist` of a held window, unpacking
/// packed 16-bit pairs into `(%f_u0, %f_u1)` on the fly and applying `%p_m{j}` document masking
/// whenever `spec.has_documents && j < hist`.
fn emit_for_window_slots(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    window: WindowStorage<'_>,
    mut on_slot: impl FnMut(&mut Vec<String>, usize, usize, &str),
) {
    let hist = (spec.req.conv_width - 1) as usize;
    match window {
        WindowStorage::Float(window) => {
            for (v, lane) in window.iter().enumerate() {
                for (j, reg) in lane.iter().enumerate().take(hist + 1) {
                    let input = if spec.has_documents && j < hist {
                        body.push(format!("selp.f32 %f_xm, {reg}, 0f00000000, %p_m{j};"));
                        "%f_xm"
                    } else {
                        reg.as_str()
                    };
                    on_slot(body, v, j, input);
                }
            }
        }
        WindowStorage::Packed { words, dtype } => {
            let hi_reg = "%f_u1".to_string();
            for (p, lane_words) in words.iter().enumerate() {
                let (v0, v1) = (2 * p, 2 * p + 1);
                for (j, word) in lane_words.iter().enumerate().take(hist + 1) {
                    emit_widened(body, word, "%f_u0", Some(&hi_reg), dtype);
                    for (v, u) in [(v0, "%f_u0"), (v1, "%f_u1")] {
                        let input = if spec.has_documents && j < hist {
                            body.push(format!("selp.f32 %f_xm, {u}, 0f00000000, %p_m{j};"));
                            "%f_xm"
                        } else {
                            u
                        };
                        on_slot(body, v, j, input);
                    }
                }
            }
        }
    }
}

/// Each channel's pre-activation into `pre` from the window (its `K` inputs, oldest first, the current last)
/// and the taps: the products summed tap by tap from the oldest, an input of another document zero
/// (`%p_m{j}`), then the bias.
fn emit_preactivation(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    window: WindowStorage<'_>,
    taps: &[Vec<String>],
    bias: &[String],
    pre: &[String],
) {
    emit_for_window_slots(body, spec, window, |body, v, j, input| {
        if j == 0 {
            body.push(format!("mul.f32 {}, {input}, {};", pre[v], taps[v][j]));
        } else {
            body.push(format!("fma.rn.f32 {}, {input}, {}, {};", pre[v], taps[v][j], pre[v]));
        }
    });
    if spec.req.has_bias {
        for (out, b) in pre.iter().zip(bias) {
            body.push(format!("add.f32 {out}, {out}, {b};"));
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

/// For each earlier input `j < hist` of the window, sets `%p_m{j}` iff `docs[j]` matches the
/// current token's document `docs[hist]`.
fn emit_document_masks(body: &mut Vec<String>, docs: &[String]) {
    let hist = docs.len() - 1;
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

/// Owned register backing for a conv1d sliding window (`WindowStorage`).
struct WindowRegs {
    floats: Vec<Vec<String>>,
    words: Vec<Vec<String>>,
    dtype: ReductionIoDType,
    packed: bool,
}

impl WindowRegs {
    fn new(spec: &DepthwiseConv1dSpec, vec: u32, held: u32, streamed: bool) -> Self {
        let packed = uses_packed_window(spec, vec, streamed);
        let floats = if packed { Vec::new() } else { lane_names("%f_x", vec, held) };
        let words = if packed { lane_names("%b_win", vec / 2, held) } else { Vec::new() };
        Self { floats, words, dtype: spec.io_dtype, packed }
    }

    fn storage(&self) -> WindowStorage<'_> {
        if self.packed {
            WindowStorage::Packed { words: &self.words, dtype: self.dtype }
        } else {
            WindowStorage::Float(&self.floats)
        }
    }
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

    // A streamed walk holds no taps and no window, an input a channel at a time (`streamed`) in their place.
    let held = if layout.streamed { 0 } else { count };
    let taps = lane_names("%f_w", vec, held);
    let win_regs = WindowRegs::new(&spec, vec, held, layout.streamed);
    let (window, window_words) = (&win_regs.floats, &win_regs.words);
    let win_storage = win_regs.storage();
    let streamed = lane_names("%f_xs", vec, 1);
    let bias: Vec<String> = (0..vec).map(|v| format!("%f_b{v}")).collect();
    let pre: Vec<String> = (0..vec).map(|v| format!("%f_a{v}")).collect();
    let next: Vec<String> = (0..vec).map(|v| format!("%f_nx{v}")).collect();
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
    emit_piece_dispatch(&mut body, &layout, spec.pieces.len());

    for (index, piece) in spec.pieces.iter().enumerate() {
        let tag = format!("P{index}");
        let out_eb = piece.out_dtype.element_bytes();
        let x_step_bytes = u64::from(channels) * u64::from(eb);
        let out_step_bytes = u64::from(piece.width) * u64::from(out_eb);
        body.push(format!("L_{tag}:"));
        if layout.streamed {
            emit_taps(&mut body, &spec, &vec![Vec::new(); vec as usize], req.has_bias.then_some(&bias[..]));
            emit_taps_row(&mut body, &spec);
        } else {
            emit_taps(&mut body, &spec, &taps, req.has_bias.then_some(&bias[..]));
            for j in 0..hist as usize {
                body.push(format!("sub.u32 %r_pos, %r_t0, {};", hist as usize - j));
                emit_window_slot_input(&mut body, &spec, win_storage, &docs, j);
            }
        }
        emit_token_ptr(&mut body, &outs[index], "%r_t0", piece.width, "%rd_cl", out_eb);
        body.push("mov.u64 %rd_ocur, %rd_ptr;".into());
        if spec.has_valid {
            emit_mask_ptr(&mut body, "%rd_valid", "%r_t0");
            body.push("mov.u64 %rd_vcur, %rd_ptr;".into());
        }
        body.push("mov.u32 %r_t, %r_t0;".into());
        if !layout.streamed {
            emit_token_ptr(&mut body, "%rd_x", "%r_t0", channels, "%rd_c", eb);
            body.push("mov.u64 %rd_xcur, %rd_ptr;".into());
            if spec.has_documents {
                emit_mask_ptr(&mut body, "%rd_docs", "%r_t0");
                body.push("mov.u64 %rd_dcur, %rd_ptr;".into());
            }
            // Prologue 1-ahead fetch of token `t0` so every loop iteration overlaps token `t + 1`'s
            // global loads behind token `t`'s FMAs, activation, L2 norm, and output store.
            body.push("setp.lt.u32 %p_tok, %r_t, %r_t1; and.pred %p_ld, %p_tok, %p_live;".into());
            body.push("mov.u64 %rd_ptr, %rd_xcur;".into());
            emit_lanes_fetch(&mut body, &NEXT_WORDS, &next, spec.io_dtype, "%p_ld");
            if spec.has_documents {
                body.push("mov.u32 %r_dnext, 0; @%p_tok ld.global.u32 %r_dnext, [%rd_dcur];".into());
            }
            if spec.has_valid {
                body.push("mov.u32 %r_vnext, 0; @%p_tok ld.global.u32 %r_vnext, [%rd_vcur];".into());
            }
        }
        body.push(format!("L_{tag}_T:"));
        body.push("setp.lt.u32 %p_tok, %r_t, %r_t1;".into());
        body.push(format!("@!%p_tok bra L_{tag}_TE;"));
        if layout.streamed {
            emit_streamed_preactivation(&mut body, &spec, &streamed, &bias, &pre, &tag);
            if spec.has_valid {
                body.push("ld.global.u32 %r_val, [%rd_vcur]; add.u64 %rd_vcur, %rd_vcur, 4;".into());
            }
        } else {
            match win_storage {
                WindowStorage::Packed { words, .. } => {
                    emit_store_packed_slot(&mut body, words, hist as usize, &NEXT_WORDS);
                }
                WindowStorage::Float(window) => {
                    let cur_win = at(window, hist as usize);
                    if spec.io_dtype == ReductionIoDType::F32 {
                        for (dst, src) in cur_win.iter().zip(&next) {
                            body.push(format!("mov.f32 {dst}, {src};"));
                        }
                    } else {
                        emit_lanes_widen(&mut body, &NEXT_WORDS, &cur_win, spec.io_dtype);
                    }
                }
            }
            if spec.has_documents {
                body.push(format!("mov.u32 {}, %r_dnext;", docs[hist as usize]));
                emit_document_masks(&mut body, &docs);
            }
            if spec.has_valid {
                body.push("mov.u32 %r_val, %r_vnext;".into());
            }
            // Issue token `t + 1` loads before token `t` compute/norm/store.
            body.push("add.u32 %r_t, %r_t, 1; setp.lt.u32 %p_more, %r_t, %r_t1;".into());
            body.push("and.pred %p_ld, %p_more, %p_live;".into());
            body.push(format!("add.u64 %rd_xcur, %rd_xcur, {x_step_bytes}; mov.u64 %rd_ptr, %rd_xcur;"));
            emit_lanes_fetch(&mut body, &NEXT_WORDS, &next, spec.io_dtype, "%p_ld");
            if spec.has_documents {
                body.push("add.u64 %rd_dcur, %rd_dcur, 4; @%p_more ld.global.u32 %r_dnext, [%rd_dcur];".into());
            }
            if spec.has_valid {
                body.push("add.u64 %rd_vcur, %rd_vcur, 4; @%p_more ld.global.u32 %r_vnext, [%rd_vcur];".into());
            }
            emit_preactivation(&mut body, &spec, win_storage, &taps, &bias, &pre);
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
            emit_inverse_norm(&mut body, "%f_inv", "%f_tot", spec.norm_eps_bits, req.accurate);
            for a in &pre {
                body.push(format!("mul.f32 {a}, {a}, %f_inv;"));
            }
        }
        // An invalid token's output zero, its heads normalized or not (a whole token's are, at any eps).
        if spec.has_valid {
            body.push("setp.ne.u32 %p_val, %r_val, 0;".into());
            for a in &pre {
                body.push(format!("selp.f32 {a}, {a}, 0f00000000, %p_val;"));
            }
        }
        body.push("mov.u64 %rd_ptr, %rd_ocur;".into());
        emit_lanes_store(&mut body, &pre, piece.out_dtype, "%p_live");
        body.push(format!("add.u64 %rd_ocur, %rd_ocur, {out_step_bytes};"));
        if layout.streamed {
            body.push("add.u32 %r_t, %r_t, 1;".into());
        } else {
            for j in 0..hist as usize {
                match win_storage {
                    WindowStorage::Packed { words, .. } => {
                        for lane in words {
                            body.push(format!("mov.b32 {}, {};", lane[j], lane[j + 1]));
                        }
                    }
                    WindowStorage::Float(window) => {
                        for lane in window {
                            body.push(format!("mov.f32 {}, {};", lane[j], lane[j + 1]));
                        }
                    }
                }
                if spec.has_documents {
                    body.push(format!("mov.u32 {}, {};", docs[j], docs[j + 1]));
                }
            }
        }
        body.push(format!("bra L_{tag}_T;"));
        body.push(format!("L_{tag}_TE:"));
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
            } else {
                body.push("and.pred %p_ld, %p_last, %p_live;".into());
                for j in 0..hist as usize {
                    emit_slot_ptr(&mut body, "%rd_sout", &j.to_string(), channels, "%rd_c", eb);
                    match win_storage {
                        WindowStorage::Packed { words, .. } => emit_packed_slot_store(&mut body, words, j, "%p_ld"),
                        WindowStorage::Float(window) => emit_lanes_store(&mut body, &at(window, j), spec.io_dtype, "%p_ld"),
                    }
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
    if !layout.streamed && spec.io_dtype == ReductionIoDType::F32 {
        f32_names.extend(next);
    }
    if req.has_bias {
        f32_names.extend(bias.iter().cloned());
    }
    f32_names.extend(
        ["%f_xm", "%f_u0", "%f_u1", "%f_tw", "%f_ss", "%f_tot", "%f_inv", "%f_shfl", "%f_sig_tmp", "%f_one_m_sig"]
            .map(String::from),
    );
    let mut u32_names: Vec<String> = [
        "%r_B", "%r_T", "%r_C", "%r_tid", "%r_x", "%r_blk", "%r_span", "%r_b", "%r_t0", "%r_t1", "%r_t",
        "%r_pos", "%r_slot", "%r_fb", "%r_st", "%r_w", "%r_lb", "%r_cl", "%r_c", "%r_cvt", "%r_dfirst", "%r_val",
        "%r_smem", "%r_phase", "%r_soff", "%r_saddr", "%r_gi", "%r_j", "%r_dcur", "%r_dpos", "%r_dnext", "%r_vnext",
    ]
    .map(String::from)
    .to_vec();
    u32_names.extend(docs.iter().cloned());
    let mut pred_names: Vec<String> = ["%p_lead", "%p_oob", "%p_tok", "%p_sig_zero", "%p_live", "%p_in", "%p_held", "%p_ld",
        "%p_sel", "%p_val", "%p_last", "%p_more"].map(String::from).to_vec();
    pred_names.extend((0..hist.max(1)).map(|j| format!("%p_m{j}")));
    let mut u64_names: Vec<String> = [
        "%rd_x", "%rd_w", "%rd_bias", "%rd_sin", "%rd_sout", "%rd_valid", "%rd_docs", "%rd_row", "%rd_srow",
        "%rd_c", "%rd_cl", "%rd_el", "%rd_ptr", "%rd_slot", "%rd_held", "%rd_wrow", "%rd_j",
        "%rd_xcur", "%rd_ocur", "%rd_dcur", "%rd_vcur",
    ]
    .map(String::from)
    .to_vec();
    u64_names.extend(outs.iter().cloned());
    let mut reg_decls = lane_registers(pred_names, u32_names, u64_names, f32_names);
    if !layout.streamed && spec.io_dtype != ReductionIoDType::F32 {
        let mut b32_extra: Vec<String> = NEXT_WORDS.iter().map(|s| (*s).to_string()).collect();
        b32_extra.extend(window_words.concat());
        reg_decls.push(PtxRegDecl::Named { ty: PtxType::B32, names: b32_extra });
    }
    finalize_planned_recurrence_kernel(Emitter::Conv1d, facts, planned, layout.min_cta,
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

/// `sum += a * b`: fused `fma.rn.f32` in fast mode, or compensated `mul` + Kahan sum under `accurate`.
fn emit_accumulate_prod(body: &mut Vec<String>, sum: &str, comp: Option<&str>, a: &str, b: &str) {
    match comp {
        None => body.push(format!("fma.rn.f32 {sum}, {a}, {b}, {sum};")),
        Some(_) => {
            body.push(format!("mul.f32 %f_term, {a}, {b};"));
            emit_accumulate(body, sum, comp, "%f_term");
        }
    }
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
        emit_inverse_norm(body, "%f_inv", "%f_tot", spec.norm_eps_bits, spec.req.accurate);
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

/// Groups piece indices in appearance order by `key_fn(index, piece)`, returning
/// `(representative_index, key, member_indices)` per distinct group.
fn group_pieces_by<K: Eq>(
    spec: &DepthwiseConv1dSpec,
    mut key_fn: impl FnMut(usize, &ConvPiece) -> K,
) -> Vec<(usize, K, Vec<usize>)> {
    let mut groups: Vec<(usize, K, Vec<usize>)> = Vec::new();
    for (index, piece) in spec.pieces.iter().enumerate() {
        let key = key_fn(index, piece);
        if let Some((_, _, members)) = groups.iter_mut().find(|(_, k, _)| *k == key) {
            members.push(index);
        } else {
            groups.push((index, key, vec![index]));
        }
    }
    groups
}

/// Distinct `(out_dtype, HeadSum)` piece gradient groups so identical pieces (e.g. normalized Q and K
/// in BF16) share one branch arm inside the backward token loop.
fn piece_gradient_groups(spec: &DepthwiseConv1dSpec, layout: &ConvLayout) -> Vec<(usize, Vec<usize>)> {
    group_pieces_by(spec, |index, piece| (piece.out_dtype, layout.sums[index]))
        .into_iter()
        .map(|(rep, _, members)| (rep, members))
        .collect()
}

/// Distinct `out_dtype` groups across `spec.pieces` for running-pointer `%rd_dycur` fetches.
fn piece_dtype_groups(spec: &DepthwiseConv1dSpec) -> Vec<(ReductionIoDType, Vec<usize>)> {
    group_pieces_by(spec, |_, piece| piece.out_dtype)
        .into_iter()
        .map(|(_, dtype, members)| (dtype, members))
        .collect()
}

/// Sets `%p_grp` to the OR of `%p_g{i}` across `members` (single piece uses `%p_g{i}` directly).
fn emit_group_pred(body: &mut Vec<String>, members: &[usize]) -> String {
    if members.len() == 1 {
        return format!("%p_g{}", members[0]);
    }
    body.push(format!("or.pred %p_grp, %p_g{}, %p_g{};", members[0], members[1]));
    for &m in &members[2..] {
        body.push(format!("or.pred %p_grp, %p_grp, %p_g{m};"));
    }
    "%p_grp".into()
}

/// Issues token `%r_t`'s output gradient from the CTA's prologue-hoisted `%rd_dycur` pointer
/// (zero per-token 64-bit multiplies, zero branches when all pieces share `out_dtype`) and
/// optional `valid` flag from running `%rd_vcur`.
fn emit_dy_fetch_cur(body: &mut Vec<String>, spec: &DepthwiseConv1dSpec, dy: &[String], tag: &str) {
    let groups = piece_dtype_groups(spec);
    body.push("mov.u64 %rd_ptr, %rd_dycur;".into());
    if groups.len() == 1 {
        emit_lanes_fetch(body, &DY_WORDS, dy, groups[0].0, "%p_dy");
    } else {
        for (gi, (dtype, members)) in groups.iter().enumerate() {
            let pred = emit_group_pred(body, members);
            body.push(format!("@!{pred} bra L_{tag}_DF{gi};"));
            emit_lanes_fetch(body, &DY_WORDS, dy, *dtype, "%p_dy");
            body.push(format!("L_{tag}_DF{gi}:"));
        }
    }
    if spec.has_valid {
        body.push("mov.u32 %r_val, 0;".into());
        body.push("@%p_tok ld.global.u32 %r_val, [%rd_vcur];".into());
    }
}

/// Token `%r_t`'s pre-activation gradient (`emit_token_gradient`) of the program's piece: collapses
/// pieces with identical `(out_dtype, HeadSum)` into one arm, rejoining before the next step so
/// the walk keeps one path to its scratch stores (`machine::affine`).
fn emit_piece_gradients(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    layout: &ConvLayout,
    lanes: TokenLanes<'_>,
    tag: &str,
) {
    let groups = piece_gradient_groups(spec, layout);
    let branched = groups.len() > 1;
    for (gi, (rep, members)) in groups.iter().enumerate() {
        if branched {
            let pred = emit_group_pred(body, members);
            body.push(format!("@!{pred} bra L_{tag}_G{gi};"));
        }
        emit_token_gradient(body, spec, layout, *rep, lanes);
        if branched {
            body.push(format!("L_{tag}_G{gi}:"));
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
        emit_accumulate_prod(body, &lanes.sums[v], req.accurate.then_some(lanes.sum_comps[v].as_str()), d, input);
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

    // A streamed walk holds no taps, window, later tokens' gradients or tap sums, a channel's input and tap sum
    // at a time in their place (`emit_streamed_backward`).
    let (held, carried) = if layout.streamed { (0, 0) } else { (count, hist) };
    let taps = lane_names("%f_w", vec, held);
    let win_regs = WindowRegs::new(&spec, vec, held, layout.streamed);
    let (window, window_words) = (&win_regs.floats, &win_regs.words);
    let win_storage = win_regs.storage();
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
    let token = TokenLanes { act: &act, slope: &slope, dy: &dy, dpre: &dpre };
    if layout.streamed {
        let walk = StreamedLanes {
            inputs: &inputs, bias: &bias, pre: &pre, dx: &dx, bias_sums: &bias_sums, bias_comps: &bias_comps,
            sums: &sums, sum_comps: &sum_comps,
        };
        emit_streamed_backward(&mut body, &spec, &layout, &dys, token, &walk);
    } else {
        emit_taps(&mut body, &spec, &taps, req.has_bias.then_some(&bias[..]));
        // Prologue-hoist this CTA's single piece `%rd_dycur` (at token `t0 + walked - 1`) and byte
        // stride `%rd_dy_step`, plus `%rd_dxcur` (at `t0 + tokens - 1`) and optional `%rd_vcur`, so
        // `p_dy0..N` die before `L_T` and the hot loop needs zero per-token `dy`/`dx`/`valid` muls.
        body.push(format!("add.u32 %r_t, %r_t0, {};", walked - 1));
        for (index, (dy_base, piece)) in dys.iter().zip(&spec.pieces).enumerate() {
            let dy_eb = piece.out_dtype.element_bytes();
            let step_bytes = u64::from(piece.width) * u64::from(dy_eb);
            emit_token_ptr(&mut body, dy_base, "%r_t", piece.width, "%rd_cl", dy_eb);
            if index == 0 {
                body.push("mov.u64 %rd_dycur, %rd_ptr;".into());
                body.push(format!("mov.u64 %rd_dy_step, {step_bytes};"));
            } else {
                body.push(format!("selp.b64 %rd_dycur, %rd_ptr, %rd_dycur, %p_g{index};"));
                body.push(format!("selp.b64 %rd_dy_step, {step_bytes}, %rd_dy_step, %p_g{index};"));
            }
        }
        body.push(format!("add.u32 %r_pos, %r_t0, {};", tokens - 1));
        emit_token_ptr(&mut body, "%rd_dx", "%r_pos", channels, "%rd_c", eb);
        body.push("mov.u64 %rd_dxcur, %rd_ptr;".into());
        let dx_step_bytes = u64::from(channels) * u64::from(eb);
        if spec.has_valid {
            emit_mask_ptr(&mut body, "%rd_valid", "%r_t");
            body.push("mov.u64 %rd_vcur, %rd_ptr;".into());
        }
        // The window at the walk's first token, `t0 + tokens + K - 2`: positions `t0 + tokens - 1 + j`.
        for j in 0..=hist {
            body.push(format!("add.u32 %r_pos, %r_t0, {};", tokens - 1 + j));
            emit_window_slot_input(&mut body, &spec, win_storage, &docs, j as usize);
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
        emit_dy_fetch_cur(&mut body, &spec, &dy, "T");
        body.push("setp.ne.u32 %p_more, %r_r, 0;".into());
        body.push(format!("sub.u32 %r_pos, %r_t, {};", hist + 1));
        let next_target = match win_storage {
            WindowStorage::Packed { words, .. } => {
                FetchTarget::PackedWords { words: &NEXT_WORDS, lanes: words.len() * 2 }
            }
            WindowStorage::Float(_) => FetchTarget::Lanes { words: &NEXT_WORDS, dsts: &next },
        };
        emit_window_fetch(&mut body, &spec, next_target, "%r_dnext", Some("%p_more"));
        if spec.has_documents {
            emit_document_masks(&mut body, &docs);
        }
        emit_preactivation(&mut body, &spec, win_storage, &taps, &bias, &pre);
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
        }
        emit_for_window_slots(&mut body, &spec, win_storage, |body, v, j, input| {
            emit_accumulate_prod(body, &tap_sums[v][j], comp(&tap_comps, v, j).as_deref(), &dpre[v], input);
        });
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
        body.push("mov.u64 %rd_ptr, %rd_dxcur;".into());
        emit_lanes_store(&mut body, &dx, spec.io_dtype, "%p_dy");
        body.push(format!("@%p_more sub.u64 %rd_dxcur, %rd_dxcur, {dx_step_bytes};"));
        body.push("L_PAST:".into());
        // The later tokens' gradients one along, this token's first; the window one back.
        for v in 0..vec as usize {
            for i in (1..hist as usize).rev() {
                body.push(format!("mov.f32 {}, {};", carry[v][i], carry[v][i - 1]));
            }
            if hist > 0 {
                body.push(format!("mov.f32 {}, {};", carry[v][0], dpre[v]));
            }
        }
        match win_storage {
            WindowStorage::Packed { words, .. } => {
                for lane in words {
                    for j in (1..=hist as usize).rev() {
                        body.push(format!("mov.b32 {}, {};", lane[j], lane[j - 1]));
                    }
                }
            }
            WindowStorage::Float(window) => {
                for lane in window {
                    for j in (1..=hist as usize).rev() {
                        body.push(format!("mov.f32 {}, {};", lane[j], lane[j - 1]));
                    }
                }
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
        // The next token's oldest input, fetched as this token began.
        body.push("setp.eq.u32 %p_done, %r_r, 0;".into());
        body.push("@%p_done bra L_TE;".into());
        body.push("sub.u32 %r_r, %r_r, 1;".into());
        body.push("sub.u64 %rd_dycur, %rd_dycur, %rd_dy_step;".into());
        if spec.has_valid {
            body.push("sub.u64 %rd_vcur, %rd_vcur, 4;".into());
        }
        match win_storage {
            WindowStorage::Packed { words, .. } => {
                emit_store_packed_slot(&mut body, words, 0, &NEXT_WORDS);
            }
            WindowStorage::Float(window) => {
                let oldest = at(window, 0);
                if spec.io_dtype == ReductionIoDType::F32 {
                    for (input, fetched) in oldest.iter().zip(&next) {
                        body.push(format!("mov.f32 {input}, {fetched};"));
                    }
                } else {
                    emit_lanes_widen(&mut body, &NEXT_WORDS, &oldest, spec.io_dtype);
                }
            }
        }
        if spec.has_documents {
            body.push(format!("mov.u32 {}, %r_dnext;", docs[0]));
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
        ["%f_xm", "%f_u0", "%f_u1", "%f_term", "%f_ky", "%f_kt", "%f_tmp", "%f_ss", "%f_tot", "%f_inv", "%f_shfl",
            "%f_sig_tmp", "%f_one_m_sig", "%f_tw"]
            .map(String::from),
    );
    let mut u32_names: Vec<String> = [
        "%r_B", "%r_T", "%r_C", "%r_tid", "%r_blk", "%r_span", "%r_b", "%r_t0", "%r_t", "%r_r", "%r_pos",
        "%r_slot", "%r_fb", "%r_st", "%r_w", "%r_lb", "%r_cl", "%r_c", "%r_dfirst", "%r_val", "%r_smem",
        "%r_phase", "%r_soff", "%r_saddr", "%r_gi", "%r_j", "%r_k", "%r_i", "%r_dcur", "%r_dpos", "%r_dnext",
    ]
    .map(String::from)
    .to_vec();
    u32_names.extend(docs.iter().cloned());
    u32_names.extend(carry_docs.iter().cloned());
    let mut pred_names: Vec<String> = ["%p_lead", "%p_done", "%p_sig_zero", "%p_live", "%p_tok", "%p_dy", "%p_in", "%p_held",
        "%p_ld", "%p_sel", "%p_val", "%p_own", "%p_e", "%p_more", "%p_first", "%p_st", "%p_grp"]
        .map(String::from)
        .to_vec();
    pred_names.extend((0..hist.max(1)).map(|j| format!("%p_m{j}")));
    if spec.pieces.len() > 1 {
        pred_names.extend((0..spec.pieces.len()).map(|index| format!("%p_g{index}")));
    }
    let mut u64_names: Vec<String> = [
        "%rd_x", "%rd_w", "%rd_bias", "%rd_sin", "%rd_dsin", "%rd_dsout", "%rd_valid", "%rd_docs", "%rd_dx",
        "%rd_scratch", "%rd_slabs", "%rd_row", "%rd_srow", "%rd_c", "%rd_cl", "%rd_el", "%rd_ptr", "%rd_slot",
        "%rd_held", "%rd_wrow", "%rd_k", "%rd_prog", "%rd_lane", "%rd_sums", "%rd_sptr", "%rd_slab", "%rd_sl",
        "%rd_dycur", "%rd_dy_step", "%rd_dxcur", "%rd_vcur",
    ]
    .map(String::from)
    .to_vec();
    u64_names.extend(dys.iter().cloned());
    let mut reg_decls = lane_registers(pred_names, u32_names, u64_names, f32_names);
    let mut b32_extra: Vec<String> = [DY_WORDS, NEXT_WORDS].concat().into_iter().map(String::from).collect();
    b32_extra.extend(window_words.concat());
    reg_decls.push(PtxRegDecl::Named { ty: PtxType::B32, names: b32_extra });
    finalize_planned_recurrence_kernel(Emitter::Conv1dBackward, facts, planned, layout.min_cta,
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

/// Complete specification of a fused decode short-convolution ring step (`rime.short_conv_ring_step`):
/// reads `K - 1` history slots directly from a banked `[L, B, slots, D]` ring, convolves `S` decode
/// tokens in registers (`(conv(x) + x) / scale`, static or per-head dynamic taps), and optionally
/// writes `x` into the ring in-place via `AliasRule` (zero XLA scatter, gather, or concat launches).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShortConvRingStepSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub taps_dtype: ReductionIoDType,
    pub own_dtype: ReductionIoDType,
    pub kernel_size: u32,
    pub slots: u32,
    pub channels: u32,
    /// `0` for static taps; else head count dividing `channels` (reads `own[B, S, H * K]`).
    pub dynamic_heads: u32,
    /// When `true`, updates `ring[layer, b, places[b, s] % slots, :] = x[b, s, :]` in place (`places >= 0`).
    pub has_places: bool,
    pub has_valid: bool,
    /// Finite positive divisor `scale` (`out = (convolved + x) / scale`).
    pub scale_bits: u32,
    pub uses_pdl: bool,
}

fn short_conv_ring_step_layout(
    spec: ShortConvRingStepSpec,
    facts: NvidiaTargetFacts,
) -> Result<(u32, u32, u32), RecurrencePlanError> {
    if facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if spec.kernel_size < 2 || spec.kernel_size > 8 || spec.slots < spec.kernel_size {
        return Err(RecurrencePlanError::InvalidConvWidth);
    }
    if spec.channels == 0 {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    if spec.dynamic_heads > 0 && !spec.channels.is_multiple_of(spec.dynamic_heads) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let scale = f32::from_bits(spec.scale_bits);
    if !scale.is_finite() || scale <= 0.0 {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    if spec.uses_pdl && !facts.supports_pdl {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let align_dim = if spec.dynamic_heads > 0 {
        spec.channels / spec.dynamic_heads
    } else {
        spec.channels
    };
    let vec = [4u32, 2, 1]
        .into_iter()
        .find(|&v| align_dim.is_multiple_of(v))
        .unwrap_or(1);
    let threads = 128u32.min(facts.max_threads_per_block);
    let blocks = spec.channels.div_ceil(threads * vec);
    if blocks == 0 || blocks > CUDA_MAX_GRID_YZ {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    Ok((threads, vec, blocks))
}

fn short_conv_ring_step_planned(
    spec: ShortConvRingStepSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, u32, u32), RecurrencePlanError> {
    let (threads, vec, blocks) = short_conv_ring_step_layout(spec, facts)?;
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let taps_mask = dtype_bit(io_to_buffer_dtype(spec.taps_dtype));
    let own_mask = dtype_bit(io_to_buffer_dtype(spec.own_dtype));
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_s = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let eq_l = DimConstraint::EqArgDim { arg: 1, dim: 0 };
    let fixed_d = DimConstraint::Fixed(spec.channels.into());
    let fixed_k = DimConstraint::Fixed(spec.kernel_size.into());
    let fixed_slots = DimConstraint::Fixed(spec.slots.into());

    let mut params = Vec::new();
    let mut param_roles = Vec::new();
    let mut scalar_rules = Vec::new();
    let mut arg_specs = Vec::new();
    let mut ret_specs = Vec::new();
    let mut arg = |name: &str, buf: FormalBufferSpec| {
        params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        arg_specs.push(buf);
    };
    arg("p_x", FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [d_any, d_any, fixed_d, d_any, d_any], same_dtype_as_arg: None });
    arg("p_ring", FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [d_any, eq_b, fixed_slots, fixed_d, d_any], same_dtype_as_arg: Some(0) });
    arg("p_taps", FormalBufferSpec { dtype_mask: taps_mask, rank: Some(2), dims: [fixed_d, fixed_k, d_any, d_any, d_any], same_dtype_as_arg: None });
    arg("p_before", FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [eq_b, d_any, d_any, d_any, d_any], same_dtype_as_arg: None });
    arg("p_layer", FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [DimConstraint::Fixed(1), d_any, d_any, d_any, d_any], same_dtype_as_arg: None });
    if spec.has_places {
        arg("p_places", FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, eq_s, d_any, d_any, d_any], same_dtype_as_arg: None });
    }
    if spec.has_valid {
        arg("p_valid", FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, eq_s, d_any, d_any, d_any], same_dtype_as_arg: None });
    }
    if spec.dynamic_heads > 0 {
        let hk = spec.dynamic_heads.checked_mul(spec.kernel_size).ok_or(RecurrencePlanError::InvalidDimensions)?;
        arg("p_own", FormalBufferSpec { dtype_mask: own_mask, rank: Some(3), dims: [eq_b, eq_s, DimConstraint::Fixed(hk.into()), d_any, d_any], same_dtype_as_arg: None });
    }
    let mut ret = |name: &str, buf: FormalBufferSpec| {
        params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(buf);
    };
    ret("p_out", FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, eq_s, fixed_d, d_any, d_any], same_dtype_as_arg: Some(0) });
    let mut allowed_aliases = Vec::new();
    if spec.has_places {
        ret("p_ring_out", FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [eq_l, eq_b, fixed_slots, fixed_d, d_any], same_dtype_as_arg: Some(0) });
        allowed_aliases.push(AliasRule { arg_index: 1, ret_index: 1, required: true });
    }
    for name in ["p_batch", "p_seq", "p_layers"] {
        params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
    }
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        ScalarParamRule::EqArgDim { arg: 1, dim: 0 },
    ]);

    let spec_key = format!(
        "rime_rec_sconv_ring_{}_t{}_o{}_k{}_sl{}_d{}_h{}_pl{}_val{}_sc{:08x}_v{}_pdl{}_{}",
        spec.io_dtype.tag(),
        spec.taps_dtype.tag(),
        spec.own_dtype.tag(),
        spec.kernel_size,
        spec.slots,
        spec.channels,
        spec.dynamic_heads,
        u8::from(spec.has_places),
        u8::from(spec.has_valid),
        spec.scale_bits,
        vec,
        u8::from(spec.uses_pdl),
        spec.target_sm,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rec_sconv_ring_{}", spec.io_dtype.tag()),
        &spec_key,
    );
    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases,
        zeroed_ret_indices: Vec::new(),
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(blocks),
            GridDimRule::Fixed(1),
        ],
        smem_bytes: 0,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let launch = LaneLaunch {
        dtype: spec.io_dtype.to_mma_dtype(),
        threads,
        smem_bytes: 0,
        uses_pdl: spec.uses_pdl,
    };
    let planned = plan_lane_kernel(spec.target_sm, facts, launch, kernel_name, params, formal_abi)?;
    Ok((planned, threads, vec))
}

pub fn plan_short_conv_ring_step_with_facts(
    spec: ShortConvRingStepSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    short_conv_ring_step_planned(spec, facts).map(|(planned, _, _)| planned)
}

pub fn emit_short_conv_ring_step_ptx_with_facts(
    spec: ShortConvRingStepSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let (planned, threads, vec) = short_conv_ring_step_planned(spec, facts)?;
    let (count, slots, channels) = (spec.kernel_size, spec.slots, spec.channels);
    let hist = count - 1;
    let eb = spec.io_dtype.element_bytes();
    let taps_eb = spec.taps_dtype.element_bytes();
    let own_eb = spec.own_dtype.element_bytes();
    let taps = lane_names("%f_w", vec, count);
    let win = lane_names("%f_x", vec, hist);
    let cur: Vec<String> = (0..vec).map(|v| format!("%f_cur{v}")).collect();
    let acc: Vec<String> = (0..vec).map(|v| format!("%f_acc{v}")).collect();
    let dyn_taps: Vec<String> = (0..count).map(|t| format!("%f_dyn{t}")).collect();

    let mut body = Vec::with_capacity(256);
    body.push("// Stage 4 fused decode short-conv ring step (in-place aliased ring + static/dynamic taps)".into());
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    let mut ptrs = vec![
        ("p_x", "%rd_x"),
        ("p_ring", "%rd_ring"),
        ("p_taps", "%rd_taps"),
        ("p_before", "%rd_before"),
        ("p_layer", "%rd_layer"),
    ];
    if spec.has_places {
        ptrs.push(("p_places", "%rd_places"));
    }
    if spec.has_valid {
        ptrs.push(("p_valid", "%rd_valid"));
    }
    if spec.dynamic_heads > 0 {
        ptrs.push(("p_own", "%rd_own"));
    }
    ptrs.push(("p_out", "%rd_out"));
    if spec.has_places {
        ptrs.push(("p_ring_out", "%rd_ring_out"));
    }
    for (p, r) in ptrs {
        body.push(format!("ld.param.u64 {r}, [{p}];"));
        body.push(format!("cvta.to.global.u64 {r}, {r};"));
    }
    body.extend([
        "ld.param.u32 %r_B, [p_batch];".into(),
        "ld.param.u32 %r_S, [p_seq];".into(),
        "ld.param.u32 %r_L, [p_layers];".into(),
        "mov.u32 %r_b, %ctaid.x;".into(),
        "setp.ge.u32 %p_oob, %r_b, %r_B;".into(),
        "@%p_oob bra L_EXIT;".into(),
        "mov.u32 %r_blk, %ctaid.y;".into(),
        "mov.u32 %r_tid, %tid.x;".into(),
        format!("mad.lo.u32 %r_ch, %r_blk, {threads}, %r_tid;"),
    ]);
    if vec > 1 {
        body.push(format!("mul.lo.u32 %r_ch, %r_ch, {vec};"));
    }
    body.extend([
        format!("setp.lt.u32 %p_in, %r_ch, {channels};"),
        "@!%p_in bra L_EXIT;".into(),
        "cvt.u64.u32 %rd_ch, %r_ch;".into(),
        "mul.wide.u32 %rd_row, %r_b, %r_S;".into(),
        // Load layer index `[1]` and row cursor `before[b]`.
        "ld.global.u32 %r_layer, [%rd_layer];".into(),
        "setp.lt.u32 %p_lok, %r_layer, %r_L;".into(),
        "selp.u32 %r_layer, %r_layer, 0, %p_lok;".into(),
        "cvt.u64.u32 %rd_el, %r_b;".into(),
        "mad.lo.u64 %rd_ptr, %rd_el, 4, %rd_before;".into(),
        "ld.global.u32 %r_before, [%rd_ptr];".into(),
        "setp.lt.u32 %p_bnonneg, %r_before, 0x80000000;".into(),
        // Precompute `(layer * B + b) * slots` for ring reads and in-place writes.
        "mul.wide.u32 %rd_el, %r_layer, %r_B;".into(),
        "cvt.u64.u32 %rd_tmp, %r_b;".into(),
        "add.u64 %rd_el, %rd_el, %rd_tmp;".into(),
        format!("mul.lo.u64 %rd_ring_b, %rd_el, {slots};"),
    ]);

    // 1. Load static taps `[D, K]` once into thread registers.
    let vec_k_load = matches!(count, 2 | 4 | 8);
    for v in 0..vec as usize {
        if v == 0 {
            body.push(format!("mul.lo.u64 %rd_el, %rd_ch, {count};"));
        } else {
            body.push(format!("add.u64 %rd_tmp, %rd_ch, {v};"));
            body.push(format!("mul.lo.u64 %rd_el, %rd_tmp, {count};"));
        }
        if vec_k_load {
            body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, {taps_eb}, %rd_taps;"));
            emit_lanes_load(&mut body, &taps[v], spec.taps_dtype, "%p_in");
        } else {
            for t in 0..count as usize {
                body.push(format!("add.u64 %rd_tmp, %rd_el, {t};"));
                body.push(format!("mad.lo.u64 %rd_ptr, %rd_tmp, {taps_eb}, %rd_taps;"));
                emit_lanes_load(&mut body, &taps[v][t..=t], spec.taps_dtype, "%p_in");
            }
        }
    }

    // 2. Load `K - 1` history slots from `ring[layer, b, (before - lag) % slots, ch..ch+vec]`
    //    strictly BEFORE any in-place ring write occurs.
    let emit_slot_mod = |body: &mut Vec<String>, src: &str, dst: &str| {
        if slots.is_power_of_two() {
            body.push(format!("and.b32 {dst}, {src}, {};", slots - 1));
        } else {
            body.push(format!("rem.u32 {dst}, {src}, {slots};"));
        }
    };
    for h in 0..hist as usize {
        let lag = hist - h as u32;
        body.extend([
            format!("setp.ge.u32 %p_hvalid, %r_before, {lag};"),
            "and.pred %p_hvalid, %p_hvalid, %p_bnonneg;".into(),
            "and.pred %p_hload, %p_hvalid, %p_lok;".into(),
            format!("sub.u32 %r_idx, %r_before, {lag};"),
            "selp.u32 %r_idx, %r_idx, 0, %p_hvalid;".into(),
        ]);
        emit_slot_mod(&mut body, "%r_idx", "%r_slot");
        body.extend([
            "cvt.u64.u32 %rd_el, %r_slot;".into(),
            "add.u64 %rd_el, %rd_ring_b, %rd_el;".into(),
            format!("mad.lo.u64 %rd_el, %rd_el, {channels}, %rd_ch;"),
            format!("mad.lo.u64 %rd_ptr, %rd_el, {eb}, %rd_ring;"),
        ]);
        emit_lanes_load(&mut body, &at(&win, h), spec.io_dtype, "%p_hload");
    }

    if spec.dynamic_heads > 0 {
        let head_ch = channels / spec.dynamic_heads;
        if head_ch.is_power_of_two() {
            body.push(format!("shr.u32 %r_head, %r_ch, {};", head_ch.trailing_zeros()));
        } else {
            body.push(format!("div.u32 %r_head, %r_ch, {head_ch};"));
        }
        body.push(format!("mul.lo.u32 %r_hbase, %r_head, {count};"));
        body.push("cvt.u64.u32 %rd_hbase, %r_hbase;".into());
    }

    // 3. Walk `s in 0..S` in registers: load `x[b, s]`, convolve, write `out[b, s]` and optional in-place ring.
    body.extend([
        "mov.u32 %r_s, 0;".into(),
        "L_S:".into(),
        "setp.ge.u32 %p_sdone, %r_s, %r_S;".into(),
        "@%p_sdone bra L_EXIT;".into(),
    ]);
    emit_token_ptr(&mut body, "%rd_x", "%r_s", channels, "%rd_ch", eb);
    emit_lanes_load(&mut body, &cur, spec.io_dtype, "%p_in");
    if spec.dynamic_heads > 0 {
        let hk = spec.dynamic_heads * count;
        if vec_k_load {
            emit_token_ptr(&mut body, "%rd_own", "%r_s", hk, "%rd_hbase", own_eb);
            emit_lanes_load(&mut body, &dyn_taps, spec.own_dtype, "%p_in");
        } else {
            for t in 0..count as usize {
                body.push(format!("add.u64 %rd_tmp, %rd_hbase, {t};"));
                emit_token_ptr(&mut body, "%rd_own", "%r_s", hk, "%rd_tmp", own_eb);
                emit_lanes_load(&mut body, &dyn_taps[t..=t], spec.own_dtype, "%p_in");
            }
        }
    }
    for v in 0..vec as usize {
        for t in 0..count as usize {
            let val = if t < hist as usize { &win[v][t] } else { &cur[v] };
            let wt = if spec.dynamic_heads > 0 {
                body.push(format!("add.f32 %f_wt, {}, {};", taps[v][t], dyn_taps[t]));
                "%f_wt"
            } else {
                &taps[v][t]
            };
            if t == 0 {
                body.push(format!("mul.f32 {}, {wt}, {val};", acc[v]));
            } else {
                body.push(format!("fma.rn.f32 {}, {wt}, {val}, {};", acc[v], acc[v]));
            }
        }
    }
    if spec.has_valid {
        emit_mask_ptr(&mut body, "%rd_valid", "%r_s");
        body.extend([
            "ld.global.u32 %r_v, [%rd_ptr];".into(),
            "setp.ne.u32 %p_val, %r_v, 0;".into(),
        ]);
        for a in &acc {
            body.push(format!("selp.f32 {a}, {a}, 0f00000000, %p_val;"));
        }
    }
    let scale_f64 = f64::from(f32::from_bits(spec.scale_bits));
    let inv_scale = (1.0 / scale_f64) as f32;
    let use_mul_inv = inv_scale.is_normal() && (scale_f64 * f64::from(inv_scale) - 1.0).abs() < 1e-6;
    for v in 0..vec as usize {
        body.push(format!("add.f32 {}, {}, {};", acc[v], acc[v], cur[v]));
        if use_mul_inv {
            body.push(format!("mul.rn.f32 {}, {}, 0f{:08X};", acc[v], acc[v], inv_scale.to_bits()));
        } else {
            body.push(format!("div.rn.f32 {}, {}, 0f{:08X};", acc[v], acc[v], spec.scale_bits));
        }
    }
    emit_token_ptr(&mut body, "%rd_out", "%r_s", channels, "%rd_ch", eb);
    emit_lanes_store(&mut body, &acc, spec.io_dtype, "%p_in");

    if spec.has_places {
        emit_mask_ptr(&mut body, "%rd_places", "%r_s");
        body.extend([
            "ld.global.u32 %r_pl, [%rd_ptr];".into(),
            "setp.lt.u32 %p_wring, %r_pl, 0x80000000;".into(),
            "and.pred %p_wring, %p_wring, %p_lok;".into(),
            "selp.u32 %r_pl, %r_pl, 0, %p_wring;".into(),
        ]);
        emit_slot_mod(&mut body, "%r_pl", "%r_slot");
        body.extend([
            "cvt.u64.u32 %rd_el, %r_slot;".into(),
            "add.u64 %rd_el, %rd_ring_b, %rd_el;".into(),
            format!("mad.lo.u64 %rd_el, %rd_el, {channels}, %rd_ch;"),
            format!("mad.lo.u64 %rd_ptr, %rd_el, {eb}, %rd_ring_out;"),
        ]);
        emit_lanes_store(&mut body, &cur, spec.io_dtype, "%p_wring");
    }

    // Shift register window `[w_0 .. w_{hist-1}] <- [w_1 .. cur]` for multi-token decode blocks (`S > 1`).
    for v in 0..vec as usize {
        for h in 0..(hist as usize).saturating_sub(1) {
            body.push(format!("mov.f32 {}, {};", win[v][h], win[v][h + 1]));
        }
        body.push(format!("mov.f32 {}, {};", win[v][hist as usize - 1], cur[v]));
    }
    body.extend([
        "add.u32 %r_s, %r_s, 1;".into(),
        "bra L_S;".into(),
        "L_EXIT:".into(),
    ]);
    if spec.uses_pdl {
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut preds: Vec<String> = ["%p_oob", "%p_in", "%p_lok", "%p_bnonneg", "%p_hvalid", "%p_hload", "%p_sdone"]
        .into_iter().map(String::from).collect();
    if spec.has_valid {
        preds.push("%p_val".into());
    }
    if spec.has_places {
        preds.push("%p_wring".into());
    }
    let mut u32s: Vec<String> = [
        "%r_B", "%r_S", "%r_L", "%r_b", "%r_blk", "%r_tid", "%r_ch",
        "%r_layer", "%r_before", "%r_idx", "%r_slot", "%r_s",
    ].into_iter().map(String::from).collect();
    if spec.has_valid {
        u32s.push("%r_v".into());
    }
    if spec.has_places {
        u32s.push("%r_pl".into());
    }
    if spec.dynamic_heads > 0 {
        u32s.extend(["%r_head".into(), "%r_hbase".into()]);
    }
    let mut u64s: Vec<String> = [
        "%rd_x", "%rd_ring", "%rd_taps", "%rd_before", "%rd_layer", "%rd_out",
        "%rd_ch", "%rd_row", "%rd_el", "%rd_tmp", "%rd_ptr", "%rd_ring_b",
    ].into_iter().map(String::from).collect();
    if spec.has_places {
        u64s.extend(["%rd_places".into(), "%rd_ring_out".into()]);
    }
    if spec.has_valid {
        u64s.push("%rd_valid".into());
    }
    if spec.dynamic_heads > 0 {
        u64s.extend(["%rd_own".into(), "%rd_hbase".into()]);
    }
    let mut f32s: Vec<String> = Vec::new();
    for lane in &taps {
        f32s.extend(lane.iter().cloned());
    }
    for lane in &win {
        f32s.extend(lane.iter().cloned());
    }
    f32s.extend(cur);
    f32s.extend(acc);
    if spec.dynamic_heads > 0 {
        f32s.push("%f_wt".into());
        f32s.extend(dyn_taps);
    }
    let reg_decls = lane_registers(preds, u32s, u64s, f32s);
    finalize_planned_recurrence_kernel(Emitter::Conv1d, facts, planned, 2, None, reg_decls, body)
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
                assert_eq!(layout.smem_bytes, 0, "warps can normalize these heads independently");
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
            // Plain bf16 K=4 keeps wide paired prefetch (`vec >= 4` fwd, `vec == 2` bwd) within residency budget.
            let mut plain_req = conv_req(2, 256, 2560, 4);
            plain_req.accurate = false;
            let plain_fwd = DepthwiseConv1dSpec::whole(TargetSm::Sm103a, ReductionIoDType::Bf16, plain_req);
            let plain_fwd_layout = derive_conv1d_layout(&plain_fwd, b300, false).unwrap();
            assert!(!plain_fwd_layout.streamed && plain_fwd_layout.vec >= 4, "{plain_fwd_layout:?}");
            plain_req.kind = RecurrenceKernelKind::DepthwiseConv1dBwd;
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
    fn packed_window_and_grouped_bf16_pieces_match_f64_and_balance_long_spans() {
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        // Long training sequence: 3 homogeneous BF16 pieces (normalized Q/K heads + unnormalized V).
        let mut long_req = conv_req(2, 32768, 8192, 4);
        long_req.accurate = false;
        long_req.kind = RecurrenceKernelKind::DepthwiseConv1dBwd;
        let mut long_spec = DepthwiseConv1dSpec::whole(TargetSm::Sm103a, ReductionIoDType::Bf16, long_req);
        long_spec.pieces = vec![
            ConvPiece { width: 2048, head: 128, out_dtype: ReductionIoDType::Bf16 },
            ConvPiece { width: 2048, head: 128, out_dtype: ReductionIoDType::Bf16 },
            ConvPiece { width: 4096, head: 0, out_dtype: ReductionIoDType::Bf16 },
        ];
        let long_layout = derive_conv1d_layout(&long_spec, b300, true).unwrap();
        assert!(uses_packed_window(&long_spec, long_layout.vec, long_layout.streamed));
        assert_eq!(long_layout.smem_bytes, 0);
        assert!(long_layout.tokens >= 128 && long_layout.spans <= 256, "{long_layout:?}");
        assert_eq!(piece_dtype_groups(&long_spec).len(), 1);
        assert_eq!(piece_gradient_groups(&long_spec, &long_layout).len(), 2);

        // Execute homogeneous 3-piece BF16 fwd + bwd through the PTX machine against f64 truth.
        let (rows, length, taps) = (2usize, 48usize, 4usize);
        let widths = [16u32, 16, 32];
        let channels = widths.iter().sum::<u32>() as usize;
        let mut req = conv_req(rows as u32, length as u32, channels as u32, taps as u32);
        req.accurate = false;
        let mut fwd_spec = DepthwiseConv1dSpec::whole(TargetSm::Sm103a, ReductionIoDType::Bf16, req);
        fwd_spec.pieces = vec![
            ConvPiece { width: widths[0], head: 8, out_dtype: ReductionIoDType::Bf16 },
            ConvPiece { width: widths[1], head: 8, out_dtype: ReductionIoDType::Bf16 },
            ConvPiece { width: widths[2], head: 0, out_dtype: ReductionIoDType::Bf16 },
        ];
        fwd_spec.has_valid = true;
        fwd_spec.has_documents = true;
        let fwd_layout = derive_conv1d_layout(&fwd_spec, b300, false).unwrap();
        assert!(uses_packed_window(&fwd_spec, fwd_layout.vec, fwd_layout.streamed));
        let hist = taps - 1;
        let x: Vec<f32> = (0..rows * length * channels).map(|i| bf16((((i * 7 + 3) % 23) as f32 - 11.0) * 0.08)).collect();
        let w: Vec<f32> = (0..channels * taps).map(|i| (((i * 5 + 1) % 11) as f32 - 5.0) * 0.11).collect();
        let bias: Vec<f32> = (0..channels).map(|i| ((i % 5) as f32 - 2.0) * 0.04).collect();
        let state: Vec<f32> = (0..rows * hist * channels).map(|i| bf16((((i * 3 + 2) % 13) as f32 - 6.0) * 0.09)).collect();
        let valid: Vec<i32> = (0..rows * length).map(|i| i32::from(i % 7 != 3)).collect();
        let docs: Vec<i32> = (0..rows * length).map(|i| ((i % length) / 11 + i / length * 100) as i32).collect();
        let (want_y, want_sout) = reference(&fwd_spec, &x, &w, &bias, &state, &valid, &docs);
        let (got_y, got_sout) = run(&fwd_spec, &x, &w, &bias, &state, &valid, &docs);
        assert_eq!(got_sout, want_sout);
        for (p, (g, r)) in got_y.iter().zip(&want_y).enumerate() {
            for (i, (gv, rv)) in g.iter().zip(r).enumerate() {
                assert!((gv - rv).abs() <= 1e-2 * rv.abs().max(1.0), "fwd piece {p}[{i}] {gv} != {rv}");
            }
        }
        let mut bwd_spec = fwd_spec.clone();
        bwd_spec.req.kind = RecurrenceKernelKind::DepthwiseConv1dBwd;
        let dys: Vec<Vec<f32>> = bwd_spec
            .pieces
            .iter()
            .enumerate()
            .map(|(p, piece)| {
                (0..rows * length * piece.width as usize)
                    .map(|i| bf16((((i * 11 + 5 * p + 1) % 17) as f32 - 8.0) * 0.07))
                    .collect()
            })
            .collect();
        let dsout: Vec<f32> = (0..rows * hist * channels).map(|i| bf16((((i * 13 + 4) % 19) as f32 - 9.0) * 0.05)).collect();
        let want_g = reference_grads(&bwd_spec, &x, &w, &bias, &state, &valid, &docs, &dys, &dsout);
        let (got_g, bwd_layout) = run_backward(&bwd_spec, b300, &x, &w, &bias, &state, &valid, &docs, &dys, &dsout);
        assert!(uses_packed_window(&bwd_spec, bwd_layout.vec, bwd_layout.streamed));
        for (idx, (name, (got, want))) in ["dx", "dstate_in", "dw", "db"].iter().zip(got_g.iter().zip(&want_g)).enumerate() {
            let scale = want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
            let rounded = if idx < 2 { 2f64.powi(-8) } else { 0.0 };
            for (i, (gv, rv)) in got.iter().zip(want).enumerate() {
                assert!((f64::from(*gv) - rv).abs() <= 1e-4 * scale + rounded * rv.abs(), "{name}[{i}] {gv} != {rv}");
            }
        }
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

    #[test]
    fn short_conv_ring_step_static_inplace_and_dynamic_staged_match_float64() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, f32_bytes, read_bf16s, run_ptx_grid_3d, s32_bytes,
        };
        let sm = TargetSm::Sm103a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let to_bf16 = |x: f32| read_bf16s(&bf16_bytes(&[x]))[0];

        // 1. Static in-place ring step (`S=1`, `L=2`, `B=3`, `slots=4`, `D=24`, `K=4`):
        //    row 0 has `before=0` (all history zero-padded), row 1 has `before=5` (wrapped ring),
        //    row 2 has `places=-1` (dropped write) and `valid=0` (zeroed conv, residual-only output).
        let (l, b, s, slots, d, k) = (2usize, 3, 1, 4, 24, 4);
        let scale = (k as f32 + 1.0).sqrt();
        let spec_st = ShortConvRingStepSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            taps_dtype: ReductionIoDType::Bf16,
            own_dtype: ReductionIoDType::Bf16,
            kernel_size: k as u32,
            slots: slots as u32,
            channels: d as u32,
            dynamic_heads: 0,
            has_places: true,
            has_valid: true,
            scale_bits: scale.to_bits(),
            uses_pdl: false,
        };
        let k_st = emit_short_conv_ring_step_ptx_with_facts(spec_st, facts).unwrap();
        assert_eq!(k_st.formal_abi.allowed_aliases, vec![AliasRule { arg_index: 1, ret_index: 1, required: true }]);

        let x: Vec<f32> = (0..b * s * d).map(|i| to_bf16((((i * 17 + 3) % 19) as f32 - 9.0) * 0.1)).collect();
        let ring0: Vec<f32> = (0..l * b * slots * d).map(|i| to_bf16((((i * 23 + 5) % 17) as f32 - 8.0) * 0.08)).collect();
        let taps: Vec<f32> = (0..d * k).map(|i| to_bf16((((i * 13 + 7) % 11) as f32 - 5.0) * 0.12)).collect();
        let before = vec![0i32, 5, 2];
        let layer = 1i32;
        let places = vec![0i32, 5, -1];
        let valid = vec![1i32, 1, 0];

        // Aliased buffer index 1 for both `p_ring` and `p_ring_out`.
        let res = run_ptx_grid_3d(
            &k_st.ptx_text,
            [b as u32, 1, 1],
            k_st.threads_per_block,
            k_st.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_ring", ParamVal::Buf(1)),
                ("p_taps", ParamVal::Buf(2)),
                ("p_before", ParamVal::Buf(3)),
                ("p_layer", ParamVal::Buf(4)),
                ("p_places", ParamVal::Buf(5)),
                ("p_valid", ParamVal::Buf(6)),
                ("p_out", ParamVal::Buf(7)),
                ("p_ring_out", ParamVal::Buf(1)),
                ("p_batch", ParamVal::U32(b as u32)),
                ("p_seq", ParamVal::U32(s as u32)),
                ("p_layers", ParamVal::U32(l as u32)),
            ],
            vec![
                bf16_bytes(&x),
                bf16_bytes(&ring0),
                bf16_bytes(&taps),
                s32_bytes(&before),
                s32_bytes(&[layer]),
                s32_bytes(&places),
                s32_bytes(&valid),
                vec![0u8; b * s * d * 2],
            ],
        );
        let got_out = read_bf16s(&res.buffers[7]);
        let got_ring = read_bf16s(&res.buffers[1]);
        let mut want_ring = ring0.clone();
        for bi in 0..b {
            for ci in 0..d {
                let mut conv_sum = 0.0f64;
                for ti in 0..k {
                    let xv = if ti < k - 1 {
                        let idx = before[bi] - (k - 1 - ti) as i32;
                        if idx < 0 {
                            0.0
                        } else {
                            let sl = (idx as usize) % slots;
                            f64::from(ring0[(((layer as usize) * b + bi) * slots + sl) * d + ci])
                        }
                    } else {
                        f64::from(x[bi * d + ci])
                    };
                    conv_sum += f64::from(taps[ci * k + ti]) * xv;
                }
                if valid[bi] == 0 {
                    conv_sum = 0.0;
                }
                let want = (conv_sum + f64::from(x[bi * d + ci])) / f64::from(scale);
                let g = f64::from(got_out[bi * d + ci]);
                assert!(
                    (g - want).abs() <= 2e-2 * want.abs().max(1e-2),
                    "static sconv b={bi} c={ci}: got={g} want={want}"
                );
                if places[bi] >= 0 {
                    let sl = (places[bi] as usize) % slots;
                    want_ring[(((layer as usize) * b + bi) * slots + sl) * d + ci] = x[bi * d + ci];
                }
            }
        }
        assert_eq!(got_ring, want_ring, "in-place ring write must update only valid layer/slot entries");

        // 2. Dynamic staged multi-token step (`S=8`, `D=32`, `H=4`, `K=4`, `has_places=false`).
        let (bd, sd, dd, hd) = (2usize, 8, 32, 4);
        let scale_d = (2.0 * k as f32 + 1.0).sqrt();
        let spec_dyn = ShortConvRingStepSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            taps_dtype: ReductionIoDType::F32,
            own_dtype: ReductionIoDType::Bf16,
            kernel_size: k as u32,
            slots: slots as u32,
            channels: dd as u32,
            dynamic_heads: hd as u32,
            has_places: false,
            has_valid: true,
            scale_bits: scale_d.to_bits(),
            uses_pdl: false,
        };
        let k_dyn = emit_short_conv_ring_step_ptx_with_facts(spec_dyn, facts).unwrap();
        let xd: Vec<f32> = (0..bd * sd * dd).map(|i| to_bf16((((i * 19 + 1) % 15) as f32 - 7.0) * 0.09)).collect();
        let ringd: Vec<f32> = (0..bd * slots * dd).map(|i| to_bf16((((i * 29 + 3) % 13) as f32 - 6.0) * 0.08)).collect();
        let tapsd: Vec<f32> = (0..dd * k).map(|i| (((i * 11 + 5) % 9) as f32 - 4.0) * 0.1).collect();
        let ownd: Vec<f32> = (0..bd * sd * hd * k).map(|i| to_bf16((((i * 31 + 2) % 11) as f32 - 5.0) * 0.07)).collect();
        let befored = vec![1i32, 6];
        let validd: Vec<i32> = (0..bd * sd).map(|i| i32::from(i % 5 != 3)).collect();
        let resd = run_ptx_grid_3d(
            &k_dyn.ptx_text,
            [bd as u32, 1, 1],
            k_dyn.threads_per_block,
            k_dyn.smem_bytes,
            &[
                ("p_x", ParamVal::Buf(0)),
                ("p_ring", ParamVal::Buf(1)),
                ("p_taps", ParamVal::Buf(2)),
                ("p_before", ParamVal::Buf(3)),
                ("p_layer", ParamVal::Buf(4)),
                ("p_valid", ParamVal::Buf(5)),
                ("p_own", ParamVal::Buf(6)),
                ("p_out", ParamVal::Buf(7)),
                ("p_batch", ParamVal::U32(bd as u32)),
                ("p_seq", ParamVal::U32(sd as u32)),
                ("p_layers", ParamVal::U32(1)),
            ],
            vec![
                bf16_bytes(&xd),
                bf16_bytes(&ringd),
                f32_bytes(&tapsd),
                s32_bytes(&befored),
                s32_bytes(&[0]),
                s32_bytes(&validd),
                bf16_bytes(&ownd),
                vec![0u8; bd * sd * dd * 2],
            ],
        );
        let got_d = read_bf16s(&resd.buffers[7]);
        let hch = dd / hd;
        for bi in 0..bd {
            for si in 0..sd {
                for ci in 0..dd {
                    let hi = ci / hch;
                    let mut conv_sum = 0.0f64;
                    for ti in 0..k {
                        let rel = si as i32 - (k - 1 - ti) as i32;
                        let xv = if rel < 0 {
                            let idx = befored[bi] + rel;
                            if idx < 0 {
                                0.0
                            } else {
                                f64::from(ringd[(bi * slots + (idx as usize) % slots) * dd + ci])
                            }
                        } else {
                            f64::from(xd[(bi * sd + rel as usize) * dd + ci])
                        };
                        let wt = f64::from(tapsd[ci * k + ti]) + f64::from(ownd[((bi * sd + si) * hd + hi) * k + ti]);
                        conv_sum += wt * xv;
                    }
                    if validd[bi * sd + si] == 0 {
                        conv_sum = 0.0;
                    }
                    let want = (conv_sum + f64::from(xd[(bi * sd + si) * dd + ci])) / f64::from(scale_d);
                    let g = f64::from(got_d[(bi * sd + si) * dd + ci]);
                    assert!(
                        (g - want).abs() <= 2e-2 * want.abs().max(1e-2),
                        "dynamic sconv b={bi} s={si} c={ci}: got={g} want={want}"
                    );
                }
            }
        }
    }
}
