//! Stage 4 causal depthwise conv1d forward and backward (`sm_80`..`sm_120a`): a program a row, a span of its
//! tokens and a block of one piece's channels, each thread `vec` adjacent channels walking its span's tokens in
//! order, its taps and its window's `K - 1` inputs in registers, each input read and each output written once
//! (their transfers a thread's `vec` channels at once), the backward walking its span from the last token and
//! the `K - 1` past it that the next span owns, carrying their pre-activation gradients.
//!
//! The output's pieces (`ConvPiece`: a delta rule's queries, keys and values) are each written apart in their
//! own dtype, a normalized piece's heads each l2-normalized over their channels (`x / sqrt(sum x^2 + eps)`, its
//! root and quotient each rounded once), its sums across a head's threads by butterfly where a power-of-two
//! group of at most a warp holds the head, else through shared memory. `documents` keeps a token's window to its
//! own document's tokens (packed rows); `valid` zeroes an invalid token's output; `state_in` and `state_out`
//! carry the `K - 1` inputs before and after the call. The pre-activation sums its taps from the oldest, then
//! adds the bias, as Dew's conv does (`short_conv.preactivation`).
//!
//! Each program's span (`ConvLayout::tokens`) is planned here, from the target's multiprocessors and the
//! programs a register file holds: a decode token's conv is one span, a training batch's as many spans a row as
//! fill the GPU. The backward writes the input's gradient once and each program's tap and bias sums to its
//! scratch, the last of a channel block's programs to arrive summing them in a fixed order into `dw` and `db`.

use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ir::{GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::{IsaRequest, NvidiaTargetFacts};
use crate::codegen::ratchet::Emitter;
use crate::codegen::recurrence::{
    PlannedRecurrenceKernel, finalize_planned_recurrence_kernel, legalize_recurrence_request,
};
use crate::codegen::recurrence::plan::{
    CUDA_MAX_GRID_X, CUDA_MAX_GRID_YZ, RecurrenceKernelKind, RecurrencePlanError, RecurrencePlanRequest,
    derive_recurrence_plan,
};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::GateActivation;
use crate::codegen::rows::primitives::{
    emit_gate_act_f32, emit_scalar_load_to_f32, io_to_buffer_dtype,
};
use crate::codegen::tma::BufferDType;

/// Maximum kernel width the backward lowers to unrolled scalar shift registers; wider filters use its
/// constant-register streaming loop.
const CONV1D_REG_SHIFT_MAX_WIDTH: u32 = 16;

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
}

impl DepthwiseConv1dSpec {
    /// The conv of `req` writing one piece of every channel, unnormalized, in `io_dtype`, unmasked.
    pub fn whole(target_sm: TargetSm, io_dtype: ReductionIoDType, req: RecurrencePlanRequest) -> Self {
        Self {
            target_sm,
            io_dtype,
            req,
            pieces: vec![ConvPiece { width: req.value_dim, head: 0, out_dtype: io_dtype }],
            has_valid: false,
            has_documents: false,
            norm_eps_bits: 1e-6f32.to_bits(),
        }
    }
}

/// How a normalized piece sums a head's squares across the threads that hold it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeadSum {
    /// A power-of-two group of at most a warp's threads, by butterfly.
    Shuffled(u32),
    /// Any other group of threads, each thread's partial through shared memory.
    Shared(u32),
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
    /// Whether a forward walk reads its taps and its window from memory a token at a time (a filter longer
    /// than a thread's registers hold), else holds them in registers.
    pub streamed: bool,
    /// Each piece's first channel.
    starts: Vec<u32>,
    /// Each piece's first block, then `blocks`.
    first_blocks: Vec<u32>,
    sums: Vec<Option<HeadSum>>,
    /// Shared memory a program's head sums take: two slots a thread, alternate sums each other's.
    pub smem_bytes: u32,
}

/// A streamed walk's registers a channel (`ConvLayout::streamed`): its pre-activation, an input, a tap, its
/// bias and its sigmoid's two.
const STREAMED_CHANNEL_REGISTERS: u32 = 6;

/// A streamed walk's scalars: its addresses, counters, documents and the head sums'.
const STREAMED_SCALARS: u32 = 32;

/// The registers a thread holds at its walk's peak at `vec` channels, a channel's values `per_channel` and the
/// walk's scalars `scalars`.
const fn thread_registers(per_channel: u32, vec: u32, scalars: u32) -> u32 {
    per_channel * vec + scalars
}

/// A thread's registers a channel at a walk's peak over `taps` taps: the forward's taps, window and bias, its
/// pre-activation, sigmoid and quotient; the backward's taps, window, later tokens' gradients, tap and bias sums
/// (twice compensated, `accurate`) and its token's six values in flight.
const fn channel_registers(taps: u32, backward: bool, accurate: bool) -> u32 {
    if !backward {
        2 * taps + 4
    } else if accurate {
        5 * taps + 8
    } else {
        4 * taps + 6
    }
}

/// The program layout of `spec` on `facts` (`ConvLayout`), the backward's where `backward`: `vec` the
/// narrowest adjacent channels a thread whose warp's transfer fills an L1 line (two 16-bit channels, one fp32),
/// wider where a normalized head of more than a warp's lines takes it, each piece's width and head a whole
/// number of them: the first whose walk a thread's share of the register file holds and whose heads a warp's
/// butterfly sums, else the first it holds, else one channel; a forward whose taps and window no thread's
/// registers hold streamed; the spans as many a row as fill the target's multiprocessors
/// at that residency, each at least `8 K` tokens (a span's window and the backward's recomputed tokens past it
/// an eighth of its own) or the row's whole.
pub fn derive_conv1d_layout(
    spec: &DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
    backward: bool,
) -> Result<ConvLayout, RecurrencePlanError> {
    let req = spec.req;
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
    // A thread's share of the register file at three eighths of the multiprocessor's resident threads (six
    // programs of 128 threads on a 2048-thread multiprocessor: the residency the conv's loads want in flight).
    let budget = facts.block_registers / (facts.resident_threads * 3 / 8).max(1);
    // A walk whose taps and window one channel's registers cannot hold at all streams them from memory: its
    // registers then a channel's few values beside its scalars, whatever its taps.
    let scalars = if backward { 2 * taps + 32 } else { taps + 24 };
    let streamed = !backward && thread_registers(channel_registers(taps, backward, req.accurate), 1, scalars)
        > facts.thread_registers;
    let (per_channel, scalars) = if streamed {
        (STREAMED_CHANNEL_REGISTERS, STREAMED_SCALARS)
    } else {
        (channel_registers(taps, backward, req.accurate), scalars)
    };
    let filling = (128 / (32 * spec.io_dtype.element_bytes())).max(1);
    let widest_head = spec.pieces.iter().map(|piece| piece.head.div_ceil(32)).max().unwrap_or(1);
    let preferred = filling.max(widest_head.next_power_of_two()).min(4);
    let mut candidates = vec![preferred];
    candidates.extend([4u32, 2, 1].into_iter().filter(|&vec| vec > preferred));
    candidates.extend([4u32, 2, 1].into_iter().filter(|&vec| vec < preferred));
    let holds = |vec: u32| {
        spec.pieces.iter().all(|piece| piece.width.is_multiple_of(vec) && piece.head.is_multiple_of(vec))
    };
    let fits = |vec: u32| thread_registers(per_channel, vec, scalars) <= budget;
    // A head a warp's butterfly sums within the budget, else the budget alone, a budget before the line a
    // warp fills; one channel a thread where no wider one fits.
    let needed = widest_head.next_power_of_two();
    let accepts: [&dyn Fn(u32) -> bool; 2] =
        [&|vec| holds(vec) && vec >= needed && fits(vec), &|vec| holds(vec) && fits(vec)];
    let vec = accepts
        .iter()
        .find_map(|accept| candidates.iter().copied().find(|&vec| accept(vec)))
        .unwrap_or(1);
    let sums: Vec<Option<HeadSum>> = spec
        .pieces
        .iter()
        .map(|piece| {
            (piece.head != 0).then(|| {
                let group = piece.head / vec;
                if group <= 32 && group.is_power_of_two() { HeadSum::Shuffled(group) } else { HeadSum::Shared(group) }
            })
        })
        .collect();
    // A program whole warps and, where a head sums through shared memory, whole groups of its threads: the
    // most of that multiple the planned threads hold, at least one.
    let mut multiple = 32u32;
    for sum in &sums {
        if let Some(HeadSum::Shared(group)) = sum {
            multiple = lcm(multiple, *group).ok_or(RecurrencePlanError::InvalidDimensions)?;
        }
    }
    if multiple > facts.max_threads_per_block {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let threads = multiple * (base_threads / multiple).max(1);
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
    let registers = thread_registers(per_channel, vec, scalars).max(1);
    let resident = (facts.block_registers / (threads * registers))
        .clamp(1, (facts.resident_threads / threads).max(1));
    let wanted = facts.multiprocessors.max(1) * resident;
    let spans_wanted = wanted.div_ceil(blocks.saturating_mul(req.batch).max(1)).max(1);
    // A row's programs, its spans' channel blocks, lie along the grid's second axis, the rows along its first.
    if blocks > CUDA_MAX_GRID_YZ || req.batch > CUDA_MAX_GRID_X {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let length = req.seq_len;
    let fewest = length.div_ceil(CUDA_MAX_GRID_YZ / blocks);
    let tokens = length.div_ceil(spans_wanted).max(length.min(8 * taps)).max(fewest).max(1);
    let spans = length.div_ceil(tokens);
    let shared = sums.iter().any(|sum| matches!(sum, Some(HeadSum::Shared(_))));
    let smem_bytes = if shared { 2 * threads * 4 } else { 0 };
    Ok(ConvLayout { threads, vec, tokens, spans, blocks, streamed, starts, first_blocks, sums, smem_bytes })
}

fn lcm(a: u32, b: u32) -> Option<u32> {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    (a / x).checked_mul(b)
}

/// Emits 64-bit element byte address `base + ((bt_base + t) * C + c) * elem_bytes` into `%rd_ptr`.
fn emit_btc_addr(body: &mut Vec<String>, base_reg: &str, t_reg: &str, elem_bytes: u32) {
    body.push(format!("cvt.u64.u32 %rd_tmp, {t_reg};"));
    body.push("add.u64 %rd_el, %rd_bt_base, %rd_tmp;".into());
    body.push("mul.lo.u64 %rd_el, %rd_el, %rd_C;".into());
    body.push("add.u64 %rd_el, %rd_el, %rd_c;".into());
    if elem_bytes == 4 {
        body.push("shl.b64 %rd_off, %rd_el, 2;".into());
    } else if elem_bytes == 2 {
        body.push("shl.b64 %rd_off, %rd_el, 1;".into());
    } else {
        body.push("mov.u64 %rd_off, %rd_el;".into());
    }
    body.push(format!("add.u64 %rd_ptr, {base_reg}, %rd_off;"));
}

/// Emits 64-bit state element byte address `base + (b * state_len + s) * C * elem_bytes + c * elem_bytes`.
fn emit_state_addr_imm(body: &mut Vec<String>, base_reg: &str, s_imm: u32, elem_bytes: u32) {
    if s_imm == 0 {
        body.push("mov.u64 %rd_el, %rd_bs_base;".into());
    } else {
        body.push(format!("add.u64 %rd_el, %rd_bs_base, {s_imm};"));
    }
    body.push("mul.lo.u64 %rd_el, %rd_el, %rd_C;".into());
    body.push("add.u64 %rd_el, %rd_el, %rd_c;".into());
    if elem_bytes == 4 {
        body.push("shl.b64 %rd_off, %rd_el, 2;".into());
    } else if elem_bytes == 2 {
        body.push("shl.b64 %rd_off, %rd_el, 1;".into());
    } else {
        body.push("mov.u64 %rd_off, %rd_el;".into());
    }
    body.push(format!("add.u64 %rd_ptr, {base_reg}, %rd_off;"));
}

/// Emits 64-bit state element byte address `base + (b * state_len + s_reg) * C * elem_bytes + c * elem_bytes`.
fn emit_state_addr_reg(body: &mut Vec<String>, base_reg: &str, s_reg: &str, elem_bytes: u32) {
    body.push(format!("cvt.u64.u32 %rd_tmp, {s_reg};"));
    body.push("add.u64 %rd_el, %rd_bs_base, %rd_tmp;".into());
    body.push("mul.lo.u64 %rd_el, %rd_el, %rd_C;".into());
    body.push("add.u64 %rd_el, %rd_el, %rd_c;".into());
    if elem_bytes == 4 {
        body.push("shl.b64 %rd_off, %rd_el, 2;".into());
    } else if elem_bytes == 2 {
        body.push("shl.b64 %rd_off, %rd_el, 1;".into());
    } else {
        body.push("mov.u64 %rd_off, %rd_el;".into());
    }
    body.push(format!("add.u64 %rd_ptr, {base_reg}, %rd_off;"));
}


/// Loads `dsts.len()` (1, 2 or 4) adjacent `dtype` elements at `%rd_ptr` into fp32 `dsts` where `pred` holds,
/// zero where it does not, in one transfer (the caller's elements aligned to their bytes).
fn emit_lanes_load(body: &mut Vec<String>, dsts: &[String], dtype: ReductionIoDType, pred: &str) {
    for dst in dsts {
        body.push(format!("mov.f32 {dst}, 0f00000000;"));
    }
    match (dtype, dsts.len()) {
        (ReductionIoDType::F32, 1) => body.push(format!("@{pred} ld.global.f32 {}, [%rd_ptr];", dsts[0])),
        (ReductionIoDType::F32, 2) => {
            body.push(format!("@{pred} ld.global.v2.f32 {{{}, {}}}, [%rd_ptr];", dsts[0], dsts[1]));
        }
        (ReductionIoDType::F32, _) => body.push(format!(
            "@{pred} ld.global.v4.f32 {{{}, {}, {}, {}}}, [%rd_ptr];",
            dsts[0], dsts[1], dsts[2], dsts[3]
        )),
        (_, 1) => {
            body.push("mov.b32 %b_v0, 0;".into());
            body.push(format!("@{pred} ld.global.b16 %h0, [%rd_ptr];"));
            body.push(format!("@{pred} mov.b32 %b_v0, {{%h0, %h0}};"));
            emit_widened(body, "%b_v0", &dsts[0], None, dtype);
        }
        (_, 2) => {
            body.push("mov.b32 %b_v0, 0;".into());
            body.push(format!("@{pred} ld.global.b32 %b_v0, [%rd_ptr];"));
            emit_widened(body, "%b_v0", &dsts[0], Some(&dsts[1]), dtype);
        }
        _ => {
            body.push("mov.b32 %b_v0, 0;".into());
            body.push("mov.b32 %b_v1, 0;".into());
            body.push(format!("@{pred} ld.global.v2.b32 {{%b_v0, %b_v1}}, [%rd_ptr];"));
            emit_widened(body, "%b_v0", &dsts[0], Some(&dsts[1]), dtype);
            emit_widened(body, "%b_v1", &dsts[2], Some(&dsts[3]), dtype);
        }
    }
}

/// The fp32 values of a word of two 16-bit `dtype` elements, the low into `low` and the high into `high`
/// where given.
fn emit_widened(body: &mut Vec<String>, word: &str, low: &str, high: Option<&String>, dtype: ReductionIoDType) {
    if dtype == ReductionIoDType::Bf16 {
        body.push(format!("shl.b32 %b_t, {word}, 16;"));
        body.push(format!("mov.b32 {low}, %b_t;"));
        if let Some(high) = high {
            body.push(format!("and.b32 %b_t, {word}, 0xffff0000;"));
            body.push(format!("mov.b32 {high}, %b_t;"));
        }
    } else {
        body.push(format!("mov.b32 {{%h0, %h1}}, {word};"));
        body.push(format!("cvt.f32.f16 {low}, %h0;"));
        if let Some(high) = high {
            body.push(format!("cvt.f32.f16 {high}, %h1;"));
        }
    }
}

/// Stores fp32 `srcs` (1, 2 or 4) as adjacent `dtype` elements at `%rd_ptr` where `pred` holds, in one
/// transfer, each rounded once to nearest.
fn emit_lanes_store(body: &mut Vec<String>, srcs: &[String], dtype: ReductionIoDType, pred: &str) {
    let (narrow, pair) = match dtype {
        ReductionIoDType::F32 => {
            match srcs.len() {
                1 => body.push(format!("@{pred} st.global.f32 [%rd_ptr], {};", srcs[0])),
                2 => body.push(format!("@{pred} st.global.v2.f32 [%rd_ptr], {{{}, {}}};", srcs[0], srcs[1])),
                _ => body.push(format!(
                    "@{pred} st.global.v4.f32 [%rd_ptr], {{{}, {}, {}, {}}};",
                    srcs[0], srcs[1], srcs[2], srcs[3]
                )),
            }
            return;
        }
        ReductionIoDType::Bf16 => ("bf16", "bf16x2"),
        ReductionIoDType::F16 => ("f16", "f16x2"),
    };
    match srcs.len() {
        1 => {
            body.push(format!("cvt.rn.{narrow}.f32 %h0, {};", srcs[0]));
            body.push(format!("@{pred} st.global.b16 [%rd_ptr], %h0;"));
        }
        2 => {
            body.push(format!("cvt.rn.{pair}.f32 %b_v0, {}, {};", srcs[1], srcs[0]));
            body.push(format!("@{pred} st.global.b32 [%rd_ptr], %b_v0;"));
        }
        _ => {
            body.push(format!("cvt.rn.{pair}.f32 %b_v0, {}, {};", srcs[1], srcs[0]));
            body.push(format!("cvt.rn.{pair}.f32 %b_v1, {}, {};", srcs[3], srcs[2]));
            body.push(format!("@{pred} st.global.v2.b32 [%rd_ptr], {{%b_v0, %b_v1}};"));
        }
    }
}

/// `%rd_ptr`: a `[B, T, stride]` tensor's element at the program's row (`%rd_row`, `b T`), token `t` (a u32
/// register) and `channel` (a u64 register), of `eb` bytes.
fn emit_token_ptr(body: &mut Vec<String>, base: &str, t: &str, stride: u32, channel: &str, eb: u32) {
    body.push(format!("cvt.u64.u32 %rd_el, {t};"));
    body.push("add.u64 %rd_el, %rd_el, %rd_row;".into());
    body.push(format!("mad.lo.u64 %rd_el, %rd_el, {stride}, {channel};"));
    body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, {eb}, {base};"));
}

/// `%rd_ptr`: a `[B, K - 1, stride]` state's element at the program's row (`%rd_srow`, `b (K - 1)`), slot
/// `slot` (a u64 register or immediate) and `channel` (a u64 register), of `eb` bytes.
fn emit_slot_ptr(body: &mut Vec<String>, base: &str, slot: &str, stride: u32, channel: &str, eb: u32) {
    body.push(format!("add.u64 %rd_el, %rd_srow, {slot};"));
    body.push(format!("mad.lo.u64 %rd_el, %rd_el, {stride}, {channel};"));
    body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, {eb}, {base};"));
}

/// `%rd_ptr`: a `[B, T]` S32 mask's element at the program's row and token `t` (a u32 register).
fn emit_mask_ptr(body: &mut Vec<String>, base: &str, t: &str) {
    body.push(format!("cvt.u64.u32 %rd_el, {t};"));
    body.push("add.u64 %rd_el, %rd_el, %rd_row;".into());
    body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, 4, {base};"));
}

/// `dst`, the sum of `src` over the threads of a normalized head (`sum`), every thread's: its butterfly, or its
/// partial through shared memory (`%r_smem`), the slot `%r_phase` alternating, so a barrier a sum suffices.
fn emit_head_sum(body: &mut Vec<String>, sum: HeadSum, src: &str, dst: &str, threads: u32, tag: &str) {
    match sum {
        HeadSum::Shuffled(group) => {
            body.push(format!("mov.f32 {dst}, {src};"));
            let mut delta = group / 2;
            while delta >= 1 {
                body.push(format!("mov.b32 %b_shfl_in, {dst};"));
                body.push(format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"));
                body.push("mov.b32 %f_shfl, %b_shfl_out;".into());
                body.push(format!("add.f32 {dst}, {dst}, %f_shfl;"));
                delta /= 2;
            }
        }
        HeadSum::Shared(group) => {
            body.push(format!("mad.lo.u32 %r_soff, %r_phase, {threads}, %r_tid;"));
            body.push("shl.b32 %r_soff, %r_soff, 2;".into());
            body.push("add.u32 %r_saddr, %r_smem, %r_soff;".into());
            body.push(format!("st.shared.f32 [%r_saddr], {src};"));
            body.push("bar.sync 0;".into());
            body.push(format!("div.u32 %r_gi, %r_tid, {group};"));
            body.push(format!("mul.lo.u32 %r_gi, %r_gi, {group};"));
            body.push(format!("mad.lo.u32 %r_soff, %r_phase, {threads}, %r_gi;"));
            body.push("shl.b32 %r_soff, %r_soff, 2;".into());
            body.push("add.u32 %r_saddr, %r_smem, %r_soff;".into());
            body.push(format!("mov.f32 {dst}, 0f00000000;"));
            body.push("mov.u32 %r_gn, 0;".into());
            body.push(format!("L_{tag}:"));
            body.push("ld.shared.f32 %f_shfl, [%r_saddr];".into());
            body.push(format!("add.f32 {dst}, {dst}, %f_shfl;"));
            body.push("add.u32 %r_saddr, %r_saddr, 4;".into());
            body.push("add.u32 %r_gn, %r_gn, 1;".into());
            body.push(format!("setp.lt.u32 %p_gn, %r_gn, {group};"));
            body.push(format!("@%p_gn bra L_{tag};"));
            body.push("xor.b32 %r_phase, %r_phase, 1;".into());
        }
    }
}

/// `1 / sqrt(total + eps)` into `dst`, its root and quotient each rounded once.
fn emit_inverse_norm(body: &mut Vec<String>, total: &str, dst: &str, eps_bits: u32) {
    body.push(format!("add.f32 {dst}, {total}, 0f{eps_bits:08x};"));
    body.push(format!("sqrt.rn.f32 {dst}, {dst};"));
    body.push(format!("div.rn.f32 {dst}, 0f3f800000, {dst};"));
}

/// A walk's per-channel register names, `{prefix}{v}_{index}` each of `vec` channels and `count` indices.
fn lane_names(prefix: &str, vec: u32, count: u32) -> Vec<Vec<String>> {
    (0..vec).map(|v| (0..count).map(|i| format!("{prefix}{v}_{i}")).collect()).collect()
}

/// The `index`th name of each channel's (`lane_names`), a transfer's registers.
fn at(names: &[Vec<String>], index: usize) -> Vec<String> {
    names.iter().map(|lane| lane[index].clone()).collect()
}

/// The program's channels of piece `index` (`ConvLayout`): its first channel in the piece `%r_cl` (`%rd_cl`) and
/// in the conv `%r_c` (`%rd_c`), and `%p_live` whether the thread's channels lie in the piece.
fn emit_piece_channels(body: &mut Vec<String>, layout: &ConvLayout, index: usize, width: u32) {
    body.push(format!("sub.u32 %r_lb, %r_blk, {};", layout.first_blocks[index]));
    body.push(format!("mad.lo.u32 %r_cl, %r_lb, {}, %r_tid;", layout.threads));
    body.push(format!("mul.lo.u32 %r_cl, %r_cl, {};", layout.vec));
    body.push(format!("setp.lt.u32 %p_live, %r_cl, {width};"));
    body.push(format!("add.u32 %r_c, %r_cl, {};", layout.starts[index]));
    body.push("cvt.u64.u32 %rd_cl, %r_cl;".into());
    body.push("cvt.u64.u32 %rd_c, %r_c;".into());
}

/// The thread's taps `[vec][K]` and bias from fp32 `w [C, K]` and `bias [C]`, zero past the piece.
fn emit_taps(body: &mut Vec<String>, taps: &[Vec<String>], bias: Option<&[String]>, count: u32) {
    body.push(format!("mul.wide.u32 %rd_el, %r_c, {};", count * 4));
    body.push("add.u64 %rd_ptr, %rd_w, %rd_el;".into());
    for (v, lane) in taps.iter().enumerate() {
        for (j, tap) in lane.iter().enumerate() {
            body.push(format!("mov.f32 {tap}, 0f00000000;"));
            body.push(format!("@%p_live ld.global.f32 {tap}, [%rd_ptr+{}];", (v * count as usize + j) * 4));
        }
    }
    if let Some(bias) = bias {
        body.push("mul.wide.u32 %rd_el, %r_c, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_bias, %rd_el;".into());
        for (v, b) in bias.iter().enumerate() {
            body.push(format!("mov.f32 {b}, 0f00000000;"));
            body.push(format!("@%p_live ld.global.f32 {b}, [%rd_ptr+{}];", v * 4));
        }
    }
}

/// Input `slot` of the window from the conv's position `%r_pos` (s32): the input's where it lies in the call,
/// else `state_in`'s slot `K - 1 + pos` where the conv has one (zero where not), and its document (`%r_dfirst`
/// before the call).
fn emit_window_input(
    body: &mut Vec<String>,
    spec: &DepthwiseConv1dSpec,
    window: &[Vec<String>],
    docs: &[String],
    slot: usize,
) {
    let req = spec.req;
    let (channels, eb, hist) = (req.value_dim, spec.io_dtype.element_bytes(), req.conv_width - 1);
    body.push("setp.ge.s32 %p_in, %r_pos, 0;".into());
    // One source a position, one load: the call's input, else `state_in`'s slot where the conv has one.
    if req.has_state_in {
        body.push(format!("add.u32 %r_slot, %r_pos, {hist};"));
        body.push("cvt.u64.u32 %rd_slot, %r_slot;".into());
        emit_slot_ptr(body, "%rd_sin", "%rd_slot", channels, "%rd_c", eb);
        body.push("mov.u64 %rd_held, %rd_ptr;".into());
        emit_token_ptr(body, "%rd_x", "%r_pos", channels, "%rd_c", eb);
        body.push("@!%p_in mov.u64 %rd_ptr, %rd_held;".into());
        emit_lanes_load(body, &at(window, slot), spec.io_dtype, "%p_live");
    } else {
        body.push("and.pred %p_ld, %p_in, %p_live;".into());
        emit_token_ptr(body, "%rd_x", "%r_pos", channels, "%rd_c", eb);
        emit_lanes_load(body, &at(window, slot), spec.io_dtype, "%p_ld");
    }
    if spec.has_documents {
        body.push(format!("mov.u32 {}, %r_dfirst;", docs[slot]));
        emit_mask_ptr(body, "%rd_docs", "%r_pos");
        body.push(format!("@%p_in ld.global.u32 {}, [%rd_ptr];", docs[slot]));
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

/// Each channel's pre-activation into `pre` of a streamed walk (`ConvLayout::streamed`): its `K` inputs and
/// taps read from memory a tap at a time from the oldest (`%rd_wrow` the channel's taps), an input of another
/// document zero, each product added as the held walk's (`emit_preactivation`), then the bias.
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
        emit_mask_ptr(body, "%rd_docs", "%r_t");
        body.push("ld.global.u32 %r_dcur, [%rd_ptr];".into());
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
    body.push("mul.wide.u32 %rd_el, %r_j, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_wrow, %rd_el;".into());
    for (v, (lane, a)) in inputs.iter().zip(pre).enumerate() {
        body.push("mov.f32 %f_tw, 0f00000000;".into());
        body.push(format!("@%p_live ld.global.f32 %f_tw, [%rd_ptr+{}];", v as u32 * count * 4));
        body.push(format!("fma.rn.f32 {a}, {}, %f_tw, {a};", lane[0]));
    }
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
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let (count, channels) = (req.conv_width, req.value_dim);
    let hist = count - 1;
    let (threads, vec) = (layout.threads, layout.vec);
    if hist == 0 && (req.has_state_in || req.has_state_out) {
        return Err(RecurrencePlanError::InvalidConvWidth);
    }

    let mut kernel_name = format!(
        "rime_rec_conv1d_fwd_{}_w{count}_t{threads}_v{vec}_n{}{}",
        spec.io_dtype.tag(),
        layout.tokens,
        if layout.streamed { "_s" } else { "" }
    );
    for (flag, tag) in [
        (req.has_bias, "_b"),
        (req.has_silu, "_silu"),
        (req.has_state_in, "_sin"),
        (req.has_state_out, "_sout"),
        (spec.has_valid, "_val"),
        (spec.has_documents, "_doc"),
        (req.accurate, "_acc"),
        (req.uses_pdl, "_pdl"),
    ] {
        if flag {
            kernel_name.push_str(tag);
        }
    }
    for piece in &spec.pieces {
        kernel_name.push_str(&format!("_p{}", piece.width));
        if piece.head != 0 {
            kernel_name.push_str(&format!("h{}", piece.head));
        }
        if piece.out_dtype != spec.io_dtype {
            kernel_name.push_str(&format!("o{}", piece.out_dtype.tag()));
        }
    }
    if spec.pieces.iter().any(|piece| piece.head != 0) && spec.norm_eps_bits != 1e-6f32.to_bits() {
        kernel_name.push_str(&format!("_e{:08x}", spec.norm_eps_bits));
    }
    kernel_name.push('_');
    kernel_name.push_str(arch);

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_t = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let fixed_c = DimConstraint::Fixed(channels);
    let held = DimConstraint::Fixed(hist);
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
    arg("p_w", FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [fixed_c, DimConstraint::Fixed(count), d_any, d_any, d_any], same_dtype_as_arg: None });
    if req.has_bias {
        arg("p_bias", FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [fixed_c, d_any, d_any, d_any, d_any], same_dtype_as_arg: None });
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
            dims: [eq_b, eq_t, DimConstraint::Fixed(piece.width), d_any, d_any],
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

    // A streamed walk holds no taps and no window, an input a channel at a time (`streamed`) in their place.
    let held = if layout.streamed { 0 } else { count };
    let taps = lane_names("%f_w", vec, held);
    let window = lane_names("%f_x", vec, held);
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
    emit_piece_dispatch(&mut body, &layout, spec.pieces.len());

    for (index, piece) in spec.pieces.iter().enumerate() {
        let tag = format!("P{index}");
        body.push(format!("L_{tag}:"));
        emit_piece_channels(&mut body, &layout, index, piece.width);
        if layout.streamed {
            emit_taps(&mut body, &vec![Vec::new(); vec as usize], req.has_bias.then_some(&bias[..]), count);
            body.push(format!("mul.wide.u32 %rd_wrow, %r_c, {};", count * 4));
            body.push("add.u64 %rd_wrow, %rd_w, %rd_wrow;".into());
        } else {
            emit_taps(&mut body, &taps, req.has_bias.then_some(&bias[..]), count);
            for j in 0..hist as usize {
                body.push(format!("sub.u32 %r_pos, %r_t0, {};", hist as usize - j));
                emit_window_input(&mut body, &spec, &window, &docs, j);
            }
        }
        body.push("mov.u32 %r_t, %r_t0;".into());
        body.push(format!("L_{tag}_T:"));
        body.push("setp.ge.u32 %p_done, %r_t, %r_t1;".into());
        body.push(format!("@%p_done bra L_{tag}_TE;"));
        if layout.streamed {
            emit_streamed_preactivation(&mut body, &spec, &streamed, &bias, &pre, &tag);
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
            emit_head_sum(&mut body, sum, "%f_ss", "%f_tot", threads, &format!("{tag}_SS"));
            emit_inverse_norm(&mut body, "%f_tot", "%f_inv", spec.norm_eps_bits);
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
        for j in 0..if layout.streamed { 0 } else { hist as usize } {
            for lane in &window {
                body.push(format!("mov.f32 {}, {};", lane[j], lane[j + 1]));
            }
            if spec.has_documents {
                body.push(format!("mov.u32 {}, {};", docs[j], docs[j + 1]));
            }
        }
        body.push("add.u32 %r_t, %r_t, 1;".into());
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
        ["%f_xm", "%f_tw", "%f_ss", "%f_tot", "%f_inv", "%f_shfl", "%f_sig_tmp", "%f_one_m_sig"].map(String::from),
    );
    let mut u32_names: Vec<String> = [
        "%r_B", "%r_T", "%r_C", "%r_tid", "%r_x", "%r_blk", "%r_span", "%r_b", "%r_t0", "%r_t1", "%r_t",
        "%r_pos", "%r_slot", "%r_lb", "%r_cl", "%r_c", "%r_cvt", "%r_dfirst", "%r_val", "%r_smem", "%r_phase",
        "%r_soff", "%r_saddr", "%r_gi", "%r_gn", "%r_j", "%r_dcur", "%r_dpos",
    ]
    .map(String::from)
    .to_vec();
    u32_names.extend(docs.iter().cloned());
    let mut pred_names: Vec<String> = ["%p_oob", "%p_done", "%p_sig_zero", "%p_live", "%p_in", "%p_ld", "%p_sel",
        "%p_val", "%p_last", "%p_gn", "%p_more"].map(String::from).to_vec();
    pred_names.extend((0..hist.max(1)).map(|j| format!("%p_m{j}")));
    let mut u64_names: Vec<String> = [
        "%rd_x", "%rd_w", "%rd_bias", "%rd_sin", "%rd_sout", "%rd_valid", "%rd_docs", "%rd_row", "%rd_srow",
        "%rd_c", "%rd_cl", "%rd_el", "%rd_ptr", "%rd_slot", "%rd_held", "%rd_wrow", "%rd_j",
    ]
    .map(String::from)
    .to_vec();
    u64_names.extend(outs.iter().cloned());
    let reg_decls = conv_registers(pred_names, u32_names, u64_names, f32_names);
    finalize_planned_recurrence_kernel(Emitter::Conv1d, facts, planned, 1,
                                       (layout.smem_bytes != 0).then(|| "smem_conv".into()), reg_decls, body)
}

/// The program's row, span and channel block, from `%ctaid.x` (the row) and `%ctaid.y` (a span's blocks,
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
    body.push(format!("add.u32 %r_t1, %r_t0, {};", layout.tokens));
    body.push("min.u32 %r_t1, %r_t1, %r_T;".into());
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

/// A conv kernel's register declarations.
fn conv_registers(pred: Vec<String>, u32_: Vec<String>, u64_: Vec<String>, f32_: Vec<String>) -> Vec<PtxRegDecl> {
    vec![
        PtxRegDecl::Named { ty: PtxType::Pred, names: pred },
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_v0", "%b_v1", "%b_t", "%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::Named { ty: PtxType::U32, names: u32_ },
        PtxRegDecl::Named { ty: PtxType::U64, names: u64_ },
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_ },
    ]
}

/// Legalizes a conv kernel of `layout`: its plan, no PTX emitted (`finalize_planned_recurrence_kernel`
/// certifies its body).
#[allow(clippy::too_many_arguments)]
fn plan_conv_kernel(
    target_sm: TargetSm,
    facts: NvidiaTargetFacts,
    req: RecurrencePlanRequest,
    layout: &ConvLayout,
    kernel_name: String,
    params: Vec<PtxParam>,
    formal_abi: FormalKernelAbi,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    let legalize_req = IsaRequest {
        target_sm,
        mma_dtype: req.dtype,
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes: layout.smem_bytes,
        tmem_columns: 0,
        threads_per_block: layout.threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: req.uses_pdl,
    };
    let isa_plan = legalize_recurrence_request(legalize_req, facts)?;
    Ok(PlannedRecurrenceKernel {
        target_sm,
        isa_plan,
        launch_plan: None,
        tmem_columns: 0,
        threads_per_block: layout.threads,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Emits zero-atomic, deterministic causal depthwise conv1d backward kernel (`dx[B, T, C]`,
/// `dw[C, W]`, optional `dbias[C]`, optional `d_state_in[B, W-1, C]`) with exact fused SiLU
/// derivative and optional `d_final_state[B, W-1, C]` (`has_state_out=true`) cotangent folding
/// across arbitrary `W >= 1`.
pub fn emit_depthwise_conv1d_bwd_ptx(
    spec: DepthwiseConv1dSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts =
        NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_depthwise_conv1d_bwd_ptx_with_facts(spec, facts)
}

/// Plans causal depthwise conv1d backward kernel against explicit hardware `facts` without
/// emitting PTX or running `audit_protocol`.
pub fn plan_depthwise_conv1d_bwd_with_facts(
    spec: DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    if !matches!(spec.req.kind, RecurrenceKernelKind::DepthwiseConv1dBwd) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if spec.io_dtype.to_mma_dtype() != spec.req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    // This walk is one plain piece's: a backward of pieces, a valid mask or documents is not its.
    if spec != DepthwiseConv1dSpec::whole(spec.target_sm, spec.io_dtype, spec.req) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let plan = derive_recurrence_plan(spec.req, facts)?;
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let threads = plan.threads_per_block;
    let w_len = plan.conv_width;
    let state_len = w_len - 1;
    let has_sin = req.has_state_in;
    let has_sout = req.has_state_out;

    let kernel_name = format!(
        "rime_rec_conv1d_bwd_{}_w{}_t{}{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        w_len,
        threads,
        if req.has_bias { "_b" } else { "" },
        if req.has_silu { "_silu" } else { "" },
        if has_sin { "_sin" } else { "" },
        if has_sout { "_dsout" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_t = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let eq_c = DimConstraint::EqArgDim { arg: 0, dim: 2 };

    let mut params = vec![
        PtxParam { name: "p_x".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_w".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_dy".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [d_any, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_c, DimConstraint::Fixed(w_len), d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, eq_t, eq_c, d_any, d_any], same_dtype_as_arg: Some(0) },
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 3];

    if req.has_bias {
        params.push(PtxParam { name: "p_bias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_c, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if has_sin {
        params.push(PtxParam { name: "p_state_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, DimConstraint::Fixed(state_len), eq_c, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if has_sout {
        params.push(PtxParam { name: "p_dstate_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, DimConstraint::Fixed(state_len), eq_c, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        scalar_rules.push(ScalarParamRule::Any);
    }

    let mut ret_specs = vec![
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_b, eq_t, eq_c, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_c, DimConstraint::Fixed(w_len), d_any, d_any, d_any], same_dtype_as_arg: None },
    ];
    params.push(PtxParam { name: "p_dx".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    params.push(PtxParam { name: "p_dw".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.extend([FormalParamRole::DeviceRet(0), FormalParamRole::DeviceRet(1)]);
    scalar_rules.extend([ScalarParamRule::Any; 2]);

    if req.has_bias {
        params.push(PtxParam { name: "p_dbias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_c, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if has_sin {
        params.push(PtxParam { name: "p_dstate_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_b, DimConstraint::Fixed(state_len), eq_c, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    params.extend([
        PtxParam { name: "p_batch".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_seq".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_channels".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ]);
    param_roles.extend([
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 2 },
    ]);

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::CeilDivArgDim { arg: 0, dim: 2, div: threads, mul: 1 },
        GridDimRule::Fixed(1),
        GridDimRule::Fixed(1),
    ],
    smem_bytes: 0,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: spec.io_dtype.to_mma_dtype(),
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes: 0,
        tmem_columns: 0,
        threads_per_block: threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: req.uses_pdl,
    };
    let isa_plan = legalize_recurrence_request(legalize_req, facts)?;
    Ok(PlannedRecurrenceKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        tmem_columns: 0,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Emits causal depthwise conv1d backward kernel against explicit hardware `facts`
/// (validating `facts.target_sm == spec.target_sm`).
pub fn emit_depthwise_conv1d_bwd_ptx_with_facts(
    spec: DepthwiseConv1dSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let planned = plan_depthwise_conv1d_bwd_with_facts(spec.clone(), facts)?;
    let plan = planned
        .launch_plan
        .ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?;
    let req = spec.req;
    let elem_bytes = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let w_len = plan.conv_width;
    let state_len = w_len - 1;
    let has_sin = req.has_state_in;
    let has_sout = req.has_state_out;
    let use_reg_shift = w_len <= CONV1D_REG_SHIFT_MAX_WIDTH;

    let mut body = Vec::with_capacity(288);
    body.push("// Stage 4 causal depthwise conv1d backward (zero-atomic + exact d_state_in + d_final_state)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_x, [p_x]; cvta.to.global.u64 %rd_x, %rd_x;".into());
    body.push("ld.param.u64 %rd_w, [p_w]; cvta.to.global.u64 %rd_w, %rd_w;".into());
    body.push("ld.param.u64 %rd_dy, [p_dy]; cvta.to.global.u64 %rd_dy, %rd_dy;".into());
    if req.has_bias {
        body.push("ld.param.u64 %rd_bias, [p_bias]; cvta.to.global.u64 %rd_bias, %rd_bias;".into());
        body.push("ld.param.u64 %rd_dbias, [p_dbias]; cvta.to.global.u64 %rd_dbias, %rd_dbias;".into());
    }
    if has_sin {
        body.push("ld.param.u64 %rd_sin, [p_state_in]; cvta.to.global.u64 %rd_sin, %rd_sin;".into());
        body.push("ld.param.u64 %rd_dsin, [p_dstate_in]; cvta.to.global.u64 %rd_dsin, %rd_dsin;".into());
    }
    if has_sout {
        body.push("ld.param.u64 %rd_dsout, [p_dstate_out]; cvta.to.global.u64 %rd_dsout, %rd_dsout;".into());
    }
    body.push("ld.param.u64 %rd_dx, [p_dx]; cvta.to.global.u64 %rd_dx, %rd_dx;".into());
    body.push("ld.param.u64 %rd_dw, [p_dw]; cvta.to.global.u64 %rd_dw, %rd_dw;".into());
    body.push("ld.param.u32 %r_B, [p_batch];".into());
    body.push("ld.param.u32 %r_T, [p_seq];".into());
    body.push("ld.param.u32 %r_C, [p_channels];".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push(format!("mad.lo.u32 %r_c, %r_cx, {threads}, %r_tid;"));
    body.push("setp.ge.u32 %p_oob, %r_c, %r_C;".into());
    body.push("@%p_oob bra L_EXIT;".into());

    body.push("cvt.u64.u32 %rd_C, %r_C;".into());
    body.push("cvt.u64.u32 %rd_c, %r_c;".into());
    body.push(format!("mul.wide.u32 %rd_wrow, %r_c, {};", w_len * 4));
    body.push("add.u64 %rd_dwrow, %rd_dw, %rd_wrow;".into());
    body.push("add.u64 %rd_wrow, %rd_w, %rd_wrow;".into());

    if req.has_bias {
        body.push("shl.b64 %rd_off, %rd_c, 2;".into());
        body.push("add.u64 %rd_ptr, %rd_bias, %rd_off;".into());
        body.push("ld.global.f32 %f_bias, [%rd_ptr];".into());
        body.push("mov.f32 %f_dbias, 0f00000000;".into());
    }

    if use_reg_shift {
        for k in 0..w_len {
            body.push(format!("ld.global.f32 %f_w{k}, [%rd_wrow + {}];", k * 4));
            body.push(format!("mov.f32 %f_dw{k}, 0f00000000;"));
        }

        body.push("mov.u32 %r_b, 0;".into());
        body.push("L_B:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_bdone, %r_b, %r_B;".into());
        body.push("@%p_bdone bra L_B_END;".into());
        body.push("mul.wide.u32 %rd_bt_base, %r_b, %r_T;".into());
        if state_len > 0 {
            body.push(format!("mul.wide.u32 %rd_bs_base, %r_b, {state_len};"));
        }

        for s in 0..state_len {
            if has_sin {
                emit_state_addr_imm(&mut body, "%rd_sin", s, elem_bytes);
                emit_scalar_load_to_f32(&mut body, &format!("%f_s{s}"), "%rd_ptr", spec.io_dtype);
            } else {
                body.push(format!("mov.f32 %f_s{s}, 0f00000000;"));
            }
            body.push(format!("mov.f32 %f_dx{s}, 0f00000000;"));
        }

        body.push("mov.u32 %r_t, 0;".into());
        body.push("L_T:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_done, %r_t, %r_T;".into());
        body.push("@%p_done bra L_T_END;".into());

        emit_btc_addr(&mut body, "%rd_x", "%r_t", elem_bytes);
        emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
        emit_btc_addr(&mut body, "%rd_dy", "%r_t", elem_bytes);
        emit_scalar_load_to_f32(&mut body, "%f_dy", "%rd_ptr", spec.io_dtype);

        if req.has_silu {
            // The forward's pre-activation: the taps from the oldest, the bias last.
            body.push("mov.f32 %f_pre, 0f00000000;".into());
            for k in 0..state_len {
                body.push(format!("fma.rn.f32 %f_pre, %f_s{k}, %f_w{k}, %f_pre;"));
            }
            body.push(format!("fma.rn.f32 %f_pre, %f_cur, %f_w{state_len}, %f_pre;"));
            if req.has_bias {
                body.push("add.f32 %f_pre, %f_pre, %f_bias;".into());
            }
            emit_gate_act_f32(
                &mut body,
                "%f_pre",
                "%f_act",
                Some("%f_slope"),
                GateActivation::Silu,
                req.accurate,
            );
            body.push("mul.f32 %f_dy, %f_dy, %f_slope;".into());
        }

        if req.has_bias {
            body.push("add.f32 %f_dbias, %f_dbias, %f_dy;".into());
        }

        for k in 0..state_len {
            body.push(format!("fma.rn.f32 %f_dw{k}, %f_dy, %f_s{k}, %f_dw{k};"));
        }
        body.push(format!("fma.rn.f32 %f_dw{state_len}, %f_dy, %f_cur, %f_dw{state_len};"));

        if state_len == 0 {
            body.push("mul.f32 %f_dx_new, %f_dy, %f_w0;".into());
            emit_btc_addr(&mut body, "%rd_dx", "%r_t", 4);
            body.push("st.global.f32 [%rd_ptr], %f_dx_new;".into());
        } else {
            for k in 0..state_len {
                body.push(format!("fma.rn.f32 %f_dx{k}, %f_dy, %f_w{k}, %f_dx{k};"));
            }
            body.push(format!("mul.f32 %f_dx_new, %f_dy, %f_w{state_len};"));
            body.push(format!("setp.lt.u32 %p_is_sin, %r_t, {state_len};"));
            body.push("@%p_is_sin bra L_ST_SIN;".into());
            body.push(format!("sub.u32 %r_tpos, %r_t, {state_len};"));
            emit_btc_addr(&mut body, "%rd_dx", "%r_tpos", 4);
            body.push("st.global.f32 [%rd_ptr], %f_dx0;".into());
            body.push("bra L_ST_DONE;".into());
            body.push("L_ST_SIN:".into());
            if has_sin {
                emit_state_addr_reg(&mut body, "%rd_dsin", "%r_t", 4);
                body.push("st.global.f32 [%rd_ptr], %f_dx0;".into());
            }
            body.push("L_ST_DONE:".into());
            for s in 0..(state_len - 1) {
                body.push(format!("mov.f32 %f_dx{s}, %f_dx{};", s + 1));
                body.push(format!("mov.f32 %f_s{s}, %f_s{};", s + 1));
            }
            body.push(format!("mov.f32 %f_dx{}, %f_dx_new;", state_len - 1));
            body.push(format!("mov.f32 %f_s{}, %f_cur;", state_len - 1));
        }

        body.push("add.u32 %r_t, %r_t, 1;".into());
        body.push("bra L_T;".into());
        body.push("L_T_END:".into());

        // Flush the remaining `state_len` accumulated gradients, folding optional `d_final_state`
        // (`final_state[s]` equals padded input `P[T + s]`, the exact slot flushed by `%f_dx{s}`).
        for s in 0..state_len {
            if has_sout {
                emit_state_addr_imm(&mut body, "%rd_dsout", s, elem_bytes);
                emit_scalar_load_to_f32(&mut body, "%f_tmp", "%rd_ptr", spec.io_dtype);
                body.push(format!("add.f32 %f_dx{s}, %f_dx{s}, %f_tmp;"));
            }
            body.push(format!("add.u32 %r_ts, %r_T, {s};"));
            body.push(format!("setp.lt.u32 %p_is_sin, %r_ts, {state_len};"));
            body.push(format!("@%p_is_sin bra L_FL_SIN_{s};"));
            body.push(format!("sub.u32 %r_tpos, %r_ts, {state_len};"));
            emit_btc_addr(&mut body, "%rd_dx", "%r_tpos", 4);
            body.push(format!("st.global.f32 [%rd_ptr], %f_dx{s};"));
            body.push(format!("bra L_FL_END_{s};"));
            body.push(format!("L_FL_SIN_{s}:"));
            if has_sin {
                emit_state_addr_reg(&mut body, "%rd_dsin", "%r_ts", 4);
                body.push(format!("st.global.f32 [%rd_ptr], %f_dx{s};"));
            }
            body.push(format!("L_FL_END_{s}:"));
        }

        body.push("add.u32 %r_b, %r_b, 1;".into());
        body.push("bra L_B;".into());
        body.push("L_B_END:".into());

        // Guard 16-byte `st.global.v4.f32` against unaligned foreign subviews (`base % 16 != 0`).
        if w_len.is_multiple_of(4) {
            body.push("cvt.u32.u64 %r_t, %rd_dwrow;".into());
            body.push("and.b32 %r_t, %r_t, 15;".into());
            body.push("setp.ne.u32 %p_dw_v4, %r_t, 0;".into());
            body.push("@%p_dw_v4 bra L_DW_SHORT_SCAL;".into());
            for k in (0..w_len).step_by(4) {
                let taps: Vec<String> = (k..k + 4).map(|k| format!("%f_dw{k}")).collect();
                body.push(format!("st.global.v4.f32 [%rd_dwrow + {}], {{{}}};", k * 4, taps.join(", ")));
            }
            body.push("bra L_DW_SHORT_DONE;".into());
            body.push("L_DW_SHORT_SCAL:".into());
            for k in 0..w_len {
                body.push(format!("st.global.f32 [%rd_dwrow + {}], %f_dw{k};", k * 4));
            }
            body.push("L_DW_SHORT_DONE:".into());
        } else {
            for k in 0..w_len {
                body.push(format!("st.global.f32 [%rd_dwrow + {}], %f_dw{k};", k * 4));
            }
        }
    } else {
        // Arbitrary long-tap backward (`W > 16`): thread `c` owns channel `c` exclusively across
        // all `b, t, k, s`. Eliminates per-tap global RMW on `dx`, `d_state_in`, and `dw`:
        // - If `has_silu`, Pass A computes `dy_post[t]` once and stages it in `dx[b, t]` (1 write).
        // - Pass B accumulates each `dw[k]` in a register over `t` (1 store/RMW per batch, not per tap).
        // - Pass C computes each `d_state_in[s]` in a register (1 write, folding `d_state_out`).
        // - Pass D sweeps `t_pos = 0..T-1` forward, reading `dy_post[t_pos + d]` (`>= t_pos`, strictly
        //   untouched in `dx` when `has_silu`) and writing final `dx[t_pos]` once (folding `d_state_out`).
        body.push("mov.u32 %r_b, 0;".into());
        body.push("L_B:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_bdone, %r_b, %r_B;".into());
        body.push("@%p_bdone bra L_B_END;".into());
        body.push("mul.wide.u32 %rd_bt_base, %r_b, %r_T;".into());
        body.push(format!("mul.wide.u32 %rd_bs_base, %r_b, {state_len};"));

        let load_dy_post = |body: &mut Vec<String>, t_reg: &str, dst: &str| {
            if req.has_silu {
                emit_btc_addr(body, "%rd_dx", t_reg, 4);
                body.push(format!("ld.global.f32 {dst}, [%rd_ptr];"));
            } else {
                emit_btc_addr(body, "%rd_dy", t_reg, elem_bytes);
                emit_scalar_load_to_f32(body, dst, "%rd_ptr", spec.io_dtype);
            }
        };

        if req.has_silu {
            // Pass A: compute `dy_post[b, t] = dy[b, t] * silu'(pre[b, t])` once and stage in `dx[b, t]`.
            body.push("mov.u32 %r_t, 0;".into());
            body.push("L_T:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push("setp.ge.u32 %p_done, %r_t, %r_T;".into());
            body.push("@%p_done bra L_T_END;".into());
            emit_btc_addr(&mut body, "%rd_dy", "%r_t", elem_bytes);
            emit_scalar_load_to_f32(&mut body, "%f_dy", "%rd_ptr", spec.io_dtype);
            // The forward's pre-activation: the taps from the oldest, the bias last.
            body.push("mov.f32 %f_pre, 0f00000000;".into());
            body.push("mov.u32 %r_k, 0;".into());
            body.push("L_PRE_K:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push(format!("setp.ge.u32 %p_kdone, %r_k, {w_len};"));
            body.push("@%p_kdone bra L_PRE_K_END;".into());
            body.push("mul.wide.u32 %rd_off, %r_k, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_wrow, %rd_off;".into());
            body.push("ld.global.f32 %f_wk, [%rd_ptr];".into());
            body.push("add.u32 %r_ts, %r_t, %r_k;".into());
            body.push(format!("setp.lt.u32 %p_is_sin, %r_ts, {state_len};"));
            body.push("@%p_is_sin bra L_PK_SIN;".into());
            body.push(format!("sub.u32 %r_tpos, %r_ts, {state_len};"));
            emit_btc_addr(&mut body, "%rd_x", "%r_tpos", elem_bytes);
            emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
            body.push("bra L_PK_MAC;".into());
            body.push("L_PK_SIN:".into());
            if has_sin {
                emit_state_addr_reg(&mut body, "%rd_sin", "%r_ts", elem_bytes);
                emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
            } else {
                body.push("mov.f32 %f_cur, 0f00000000;".into());
            }
            body.push("L_PK_MAC:".into());
            body.push("fma.rn.f32 %f_pre, %f_cur, %f_wk, %f_pre;".into());
            body.push("add.u32 %r_k, %r_k, 1;".into());
            body.push("bra L_PRE_K;".into());
            body.push("L_PRE_K_END:".into());
            if req.has_bias {
                body.push("add.f32 %f_pre, %f_pre, %f_bias;".into());
            }
            emit_gate_act_f32(
                &mut body,
                "%f_pre",
                "%f_act",
                Some("%f_slope"),
                GateActivation::Silu,
                req.accurate,
            );
            body.push("mul.f32 %f_dy, %f_dy, %f_slope;".into());
            if req.has_bias {
                body.push("add.f32 %f_dbias, %f_dbias, %f_dy;".into());
            }
            emit_btc_addr(&mut body, "%rd_dx", "%r_t", 4);
            body.push("st.global.f32 [%rd_ptr], %f_dy;".into());
            body.push("add.u32 %r_t, %r_t, 1;".into());
            body.push("bra L_T;".into());
            body.push("L_T_END:".into());
        } else if req.has_bias {
            body.push("mov.u32 %r_t, 0;".into());
            body.push("L_DB_T:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push("setp.ge.u32 %p_done, %r_t, %r_T;".into());
            body.push("@%p_done bra L_DB_END;".into());
            emit_btc_addr(&mut body, "%rd_dy", "%r_t", elem_bytes);
            emit_scalar_load_to_f32(&mut body, "%f_dy", "%rd_ptr", spec.io_dtype);
            body.push("add.f32 %f_dbias, %f_dbias, %f_dy;".into());
            body.push("add.u32 %r_t, %r_t, 1;".into());
            body.push("bra L_DB_T;".into());
            body.push("L_DB_END:".into());
        }

        // Pass B: accumulate `dw[k..k+4]` in 4 registers over all `t` so aligned 4-tap runs use
        // 16-byte `st.global.v4.f32` (and `ld.global.v4.f32` when `b > 0`), with a scalar tail
        // only for the remaining `< 4` taps (or unaligned rows when `w_len % 4 != 0`).
        body.push("setp.eq.u32 %p_b0, %r_b, 0;".into());
        let w_vec = (w_len / 4) * 4;
        if w_vec > 0 {
            body.push("cvt.u32.u64 %r_k, %rd_dwrow;".into());
            body.push("and.b32 %r_k, %r_k, 15;".into());
            body.push("setp.eq.u32 %p_dw_v4, %r_k, 0;".into());
            body.push("mov.u32 %r_k, 0;".into());
            body.push("L_DW4_K:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push(format!("setp.ge.u32 %p_kdone, %r_k, {w_vec};"));
            body.push("@%p_kdone bra L_DW4_K_END;".into());
            body.push("mov.f32 %f_dw0, 0f00000000;".into());
            body.push("mov.f32 %f_dw1, 0f00000000;".into());
            body.push("mov.f32 %f_dw2, 0f00000000;".into());
            body.push("mov.f32 %f_dw3, 0f00000000;".into());
            body.push("@%p_b0 bra L_DW4_ACC;".into());
            body.push("mul.wide.u32 %rd_off, %r_k, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_dwrow, %rd_off;".into());
            body.push("@!%p_dw_v4 bra L_DW4_LD_SC;".into());
            body.push("ld.global.v4.f32 {%f_dw0, %f_dw1, %f_dw2, %f_dw3}, [%rd_ptr];".into());
            body.push("bra L_DW4_ACC;".into());
            body.push("L_DW4_LD_SC:".into());
            for j in 0..4u32 {
                let off = if j == 0 {
                    "[%rd_ptr]".to_string()
                } else {
                    format!("[%rd_ptr + {}]", j * 4)
                };
                body.push(format!("ld.global.f32 %f_dw{j}, {off};"));
            }
            body.push("L_DW4_ACC:".into());
            body.push("mov.u32 %r_t, 0;".into());
            body.push("L_DW4_T:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push("setp.ge.u32 %p_done, %r_t, %r_T;".into());
            body.push("@%p_done bra L_DW4_T_END;".into());
            load_dy_post(&mut body, "%r_t", "%f_dy");
            for j in 0..4u32 {
                body.push("add.u32 %r_ts, %r_t, %r_k;".into());
                if j > 0 {
                    body.push(format!("add.u32 %r_ts, %r_ts, {j};"));
                }
                body.push(format!("setp.lt.u32 %p_is_sin, %r_ts, {state_len};"));
                body.push(format!("@%p_is_sin bra L_DW4_SIN_{j};"));
                body.push(format!("sub.u32 %r_tpos, %r_ts, {state_len};"));
                emit_btc_addr(&mut body, "%rd_x", "%r_tpos", elem_bytes);
                emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
                body.push(format!("bra L_DW4_MAC_{j};"));
                body.push(format!("L_DW4_SIN_{j}:"));
                if has_sin {
                    emit_state_addr_reg(&mut body, "%rd_sin", "%r_ts", elem_bytes);
                    emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
                } else {
                    body.push("mov.f32 %f_cur, 0f00000000;".into());
                }
                body.push(format!("L_DW4_MAC_{j}:"));
                body.push(format!("fma.rn.f32 %f_dw{j}, %f_dy, %f_cur, %f_dw{j};"));
            }
            body.push("add.u32 %r_t, %r_t, 1;".into());
            body.push("bra L_DW4_T;".into());
            body.push("L_DW4_T_END:".into());
            body.push("mul.wide.u32 %rd_off, %r_k, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_dwrow, %rd_off;".into());
            body.push("@!%p_dw_v4 bra L_DW4_ST_SC;".into());
            body.push("st.global.v4.f32 [%rd_ptr], {%f_dw0, %f_dw1, %f_dw2, %f_dw3};".into());
            body.push("bra L_DW4_NEXT;".into());
            body.push("L_DW4_ST_SC:".into());
            for j in 0..4u32 {
                let off = if j == 0 {
                    "[%rd_ptr]".to_string()
                } else {
                    format!("[%rd_ptr + {}]", j * 4)
                };
                body.push(format!("st.global.f32 {off}, %f_dw{j};"));
            }
            body.push("L_DW4_NEXT:".into());
            body.push("add.u32 %r_k, %r_k, 4;".into());
            body.push("bra L_DW4_K;".into());
            body.push("L_DW4_K_END:".into());
        }
        if w_vec < w_len {
            body.push(format!("mov.u32 %r_k, {w_vec};"));
            body.push("L_DW_K:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push(format!("setp.ge.u32 %p_kdone, %r_k, {w_len};"));
            body.push("@%p_kdone bra L_DW_K_END;".into());
            body.push("mov.f32 %f_tmp, 0f00000000;".into());
            body.push("@%p_b0 bra L_DW_ACC;".into());
            body.push("mul.wide.u32 %rd_off, %r_k, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_dwrow, %rd_off;".into());
            body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
            body.push("L_DW_ACC:".into());
            body.push("mov.u32 %r_t, 0;".into());
            body.push("L_DW_T:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push("setp.ge.u32 %p_done, %r_t, %r_T;".into());
            body.push("@%p_done bra L_DW_T_END;".into());
            load_dy_post(&mut body, "%r_t", "%f_dy");
            body.push("add.u32 %r_ts, %r_t, %r_k;".into());
            body.push(format!("setp.lt.u32 %p_is_sin, %r_ts, {state_len};"));
            body.push("@%p_is_sin bra L_DW_SIN;".into());
            body.push(format!("sub.u32 %r_tpos, %r_ts, {state_len};"));
            emit_btc_addr(&mut body, "%rd_x", "%r_tpos", elem_bytes);
            emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
            body.push("bra L_DW_MAC;".into());
            body.push("L_DW_SIN:".into());
            if has_sin {
                emit_state_addr_reg(&mut body, "%rd_sin", "%r_ts", elem_bytes);
                emit_scalar_load_to_f32(&mut body, "%f_cur", "%rd_ptr", spec.io_dtype);
            } else {
                body.push("mov.f32 %f_cur, 0f00000000;".into());
            }
            body.push("L_DW_MAC:".into());
            body.push("fma.rn.f32 %f_tmp, %f_dy, %f_cur, %f_tmp;".into());
            body.push("add.u32 %r_t, %r_t, 1;".into());
            body.push("bra L_DW_T;".into());
            body.push("L_DW_T_END:".into());
            body.push("mul.wide.u32 %rd_off, %r_k, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_dwrow, %rd_off;".into());
            body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
            body.push("add.u32 %r_k, %r_k, 1;".into());
            body.push("bra L_DW_K;".into());
            body.push("L_DW_K_END:".into());
        }

        // Pass C: compute each `d_state_in[s]` in `%f_tmp` and store once (folding `d_state_out`).
        if has_sin {
            body.push("mov.u32 %r_s, 0;".into());
            body.push("L_DSIN_S:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push(format!("setp.ge.u32 %p_kdone, %r_s, {state_len};"));
            body.push("@%p_kdone bra L_DSIN_END;".into());
            body.push("mov.f32 %f_tmp, 0f00000000;".into());
            if has_sout {
                body.push("setp.lt.u32 %p_is_sin, %r_s, %r_T;".into());
                body.push("@%p_is_sin bra L_DSIN_NO_SOUT;".into());
                body.push("sub.u32 %r_ts, %r_s, %r_T;".into());
                emit_state_addr_reg(&mut body, "%rd_dsout", "%r_ts", elem_bytes);
                emit_scalar_load_to_f32(&mut body, "%f_tmp", "%rd_ptr", spec.io_dtype);
                body.push("L_DSIN_NO_SOUT:".into());
            }
            body.push("add.u32 %r_lim, %r_s, 1;".into());
            body.push("min.u32 %r_lim, %r_lim, %r_T;".into());
            body.push("mov.u32 %r_t, 0;".into());
            body.push("L_DSIN_T:".into());
            body.push(".pragma \"nounroll\";".into());
            body.push("setp.ge.u32 %p_done, %r_t, %r_lim;".into());
            body.push("@%p_done bra L_DSIN_T_END;".into());
            load_dy_post(&mut body, "%r_t", "%f_dy");
            body.push("sub.u32 %r_k, %r_s, %r_t;".into());
            body.push("mul.wide.u32 %rd_off, %r_k, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_wrow, %rd_off;".into());
            body.push("ld.global.f32 %f_wk, [%rd_ptr];".into());
            body.push("fma.rn.f32 %f_tmp, %f_dy, %f_wk, %f_tmp;".into());
            body.push("add.u32 %r_t, %r_t, 1;".into());
            body.push("bra L_DSIN_T;".into());
            body.push("L_DSIN_T_END:".into());
            emit_state_addr_reg(&mut body, "%rd_dsin", "%r_s", 4);
            body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
            body.push("add.u32 %r_s, %r_s, 1;".into());
            body.push("bra L_DSIN_S;".into());
            body.push("L_DSIN_END:".into());
        }

        // Pass D: sweep `t_pos = 0..T-1` forward, gathering `dy_post[t_pos + d]` (`d >= 0` stays
        // strictly >= `t_pos` so staged `dx` is never clobbered before read) and writing `dx[t_pos]` once.
        body.push("mov.u32 %r_tpos, 0;".into());
        body.push("L_DX_T:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_done, %r_tpos, %r_T;".into());
        body.push("@%p_done bra L_DX_END;".into());
        body.push("mov.f32 %f_tmp, 0f00000000;".into());
        if has_sout {
            body.push(format!("add.u32 %r_ts, %r_tpos, {state_len};"));
            body.push("setp.lt.u32 %p_is_sin, %r_ts, %r_T;".into());
            body.push("@%p_is_sin bra L_DX_NO_SOUT;".into());
            body.push("sub.u32 %r_s, %r_ts, %r_T;".into());
            emit_state_addr_reg(&mut body, "%rd_dsout", "%r_s", elem_bytes);
            emit_scalar_load_to_f32(&mut body, "%f_tmp", "%rd_ptr", spec.io_dtype);
            body.push("L_DX_NO_SOUT:".into());
        }
        body.push("sub.u32 %r_lim, %r_T, %r_tpos;".into());
        body.push(format!("min.u32 %r_lim, %r_lim, {w_len};"));
        body.push("mov.u32 %r_k, 0;".into());
        body.push("L_DX_D:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push("setp.ge.u32 %p_kdone, %r_k, %r_lim;".into());
        body.push("@%p_kdone bra L_DX_D_END;".into());
        body.push("add.u32 %r_t, %r_tpos, %r_k;".into());
        load_dy_post(&mut body, "%r_t", "%f_dy");
        body.push(format!("mov.u32 %r_ts, {state_len};"));
        body.push("sub.u32 %r_ts, %r_ts, %r_k;".into());
        body.push("mul.wide.u32 %rd_off, %r_ts, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_wrow, %rd_off;".into());
        body.push("ld.global.f32 %f_wk, [%rd_ptr];".into());
        body.push("fma.rn.f32 %f_tmp, %f_dy, %f_wk, %f_tmp;".into());
        body.push("add.u32 %r_k, %r_k, 1;".into());
        body.push("bra L_DX_D;".into());
        body.push("L_DX_D_END:".into());
        emit_btc_addr(&mut body, "%rd_dx", "%r_tpos", 4);
        body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
        body.push("add.u32 %r_tpos, %r_tpos, 1;".into());
        body.push("bra L_DX_T;".into());
        body.push("L_DX_END:".into());

        body.push("add.u32 %r_b, %r_b, 1;".into());
        body.push("bra L_B;".into());
        body.push("L_B_END:".into());
    }

    if req.has_bias {
        body.push("shl.b64 %rd_off, %rd_c, 2;".into());
        body.push("add.u64 %rd_ptr, %rd_dbias, %rd_off;".into());
        body.push("st.global.f32 [%rd_ptr], %f_dbias;".into());
    }

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut f32_names: Vec<String> = vec![
        "%f_cur".into(),
        "%f_dy".into(),
        "%f_pre".into(),
        "%f_act".into(),
        "%f_slope".into(),
        "%f_bias".into(),
        "%f_dbias".into(),
        "%f_tmp".into(),
        "%f_sig_tmp".into(),
        "%f_one_m_sig".into(),
    ];
    let mut u32_names: Vec<&str> = vec![
        "%r_B", "%r_T", "%r_C", "%r_tid", "%r_cx", "%r_c", "%r_b", "%r_t", "%r_ts", "%r_tpos",
        "%r_cvt",
    ];
    let mut pred_names: Vec<&str> = vec!["%p_oob", "%p_bdone", "%p_done", "%p_is_sin", "%p_sig_zero"];
    if use_reg_shift {
        f32_names.push("%f_dx_new".into());
        for k in 0..w_len {
            f32_names.push(format!("%f_w{k}"));
            f32_names.push(format!("%f_dw{k}"));
        }
        for s in 0..state_len {
            f32_names.push(format!("%f_s{s}"));
            f32_names.push(format!("%f_dx{s}"));
        }
    } else {
        f32_names.extend([
            "%f_wk".into(),
            "%f_dw0".into(),
            "%f_dw1".into(),
            "%f_dw2".into(),
            "%f_dw3".into(),
        ]);
        u32_names.extend(["%r_k", "%r_s", "%r_lim"]);
        pred_names.extend(["%p_kdone", "%p_b0"]);
    }
    pred_names.push("%p_dw_v4");

    let reg_decls = vec![
        PtxRegDecl::named(PtxType::Pred, &pred_names),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::U32, &u32_names),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_x", "%rd_w", "%rd_dy", "%rd_bias", "%rd_dbias", "%rd_sin", "%rd_dsin",
                "%rd_dsout", "%rd_dx", "%rd_dw", "%rd_wrow", "%rd_dwrow", "%rd_C", "%rd_c",
                "%rd_bt_base", "%rd_bs_base", "%rd_el", "%rd_off", "%rd_tmp", "%rd_ptr",
            ],
        ),
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_names },
    ];

    finalize_planned_recurrence_kernel(
        Emitter::Conv1dBackward,
        facts,
        planned,
        2,
        None,
        reg_decls,
        body,
    )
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
        let mut buffers = vec![bf16_bytes(x), f32_bytes(w), f32_bytes(bias), bf16_bytes(state)];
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
        // Heads whose threads no butterfly sums (80 and 112 channels at four a thread: 20 and 28 threads) lie
        // whole in a program of whole warps, as do a warp's.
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
        for (head, rows, length, taps) in [(4u32, 2usize, 80usize, 4usize), (6, 1, 40, 4), (4, 1, 24, 80)] {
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
            let layout = derive_conv1d_layout(&spec, NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap(), false).unwrap();
            assert_eq!(layout.streamed, taps == 80, "{layout:?}");
            assert!(layout.spans > 1 || layout.streamed, "the walk crosses spans: {layout:?}");
            let x: Vec<f32> = (0..rows * length * channels).map(|i| bf16((((i * 7 + 3) % 23) as f32 - 11.0) * 0.09)).collect();
            let w: Vec<f32> = (0..channels * taps).map(|i| (((i * 5 + 1) % 11) as f32 - 5.0) * 0.12).collect();
            let bias: Vec<f32> = (0..channels).map(|i| ((i % 5) as f32 - 2.0) * 0.05).collect();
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
}
