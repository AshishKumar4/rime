//! The diagonal recurrence's backward where a log decay serves a group of channels (`ChannelWalkSpec::gate_group`
//! past one): each decay's gradient the sum of its group's channels' shares, `dg [B, T, C / G]`, summed in the walk
//! back. Its layout (`grouping`) lays a thread's channels in one group (`vec` divides `G`) and a block's
//! threads on whole groups, `WalkLayout::groups` of them, those past them idle; or, a group wider than the target's
//! widest block, on a part of one, `WalkLayout::parts` blocks a group.
//!
//! Each token's share of a thread's group, its channels' shares summed, is staged in shared memory a turn at a time,
//! `[turn, threads]`. Each of the turn's tokens' shares of each of the block's segments (a group, or a part's share
//! of one: `segment`) is then summed by a crew, a sub-warp of the segment's threads at most a warp's: each lane its
//! values of the segment in turn, then the crew's lanes by butterfly exchanges, its first lane leaving the sum among
//! the turn's sums, `[turn, groups]`. The block writes them, a group's to `dg`; a part's to its partial rows, which a
//! launch of their own sums over the group's parts in order (`WalkStage::Reduce`): no atomics, the same bits every
//! run.

use rime_cute::SmemStorage;

use super::*;
use crate::codegen::recurrence::lanes::emit_lane_sum;

/// A grouped backward's programs (`grouping`), which lay its walk (`laid`).
#[derive(Debug, Clone, Copy)]
pub(super) struct Grouping {
    vec: u32,
    groups: u32,
    pub(super) parts: u32,
    threads: u32,
    blocks: u32,
    pub(super) turn: u32,
}

impl Grouping {
    /// The backward's layout of the forward's (`layout`), whose spans and tokens it walks.
    pub(super) fn laid(self, layout: WalkLayout) -> WalkLayout {
        let Grouping { vec, groups, parts, threads, blocks, turn } = self;
        WalkLayout { threads, vec, blocks, turn, turns: layout.tokens / turn, groups, parts, ..layout }
    }
}

/// The registers a grouped backward's sums take beside the walk's scalars: its set and place among them, its
/// shares' and crew's places, a pair's token, group and addresses, their predicates, and its sums.
const GROUP_SCALARS: u32 = 20;

/// The programs of a grouped backward of `spec` on `facts` from its forward's `vec` and turn: `vec` the forward's
/// halved until it divides the group; a block whole groups, as many as the forward's widest program's threads hold,
/// its threads whole warps (those past the groups idle), or, a group wider, a part of one, in as few parts as the
/// widest block takes whose threads' registers keep the resident share (`resident_share`); its turn the backward's
/// at its threads beside its sums' registers (`GROUP_SCALARS`), at most the forward's, so it divides the spans'
/// tokens.
pub(super) fn grouping(
    spec: &ChannelWalkSpec,
    facts: NvidiaTargetFacts,
    vec: u32,
    forward_turn: u32,
) -> Result<Grouping, RecurrencePlanError> {
    let group = spec.gate_group;
    let mut vec = vec;
    while !group.is_multiple_of(vec) {
        vec /= 2;
    }
    let (width, decays) = (group / vec, spec.channels / group);
    let widest = WALK_WARPS * 32;
    let (groups, parts, threads) = if width <= widest {
        let groups = (widest / width).min(decays);
        (groups, 1, (groups * width).next_multiple_of(32))
    } else {
        let block = (facts.block_registers / resident_share(facts)).min(facts.max_threads_per_block) / 32 * 32;
        let parts = width.div_ceil(block);
        (1, parts, width.div_ceil(parts).next_multiple_of(32))
    };
    let blocks = decays
        .div_ceil(groups)
        .checked_mul(parts)
        .filter(|blocks| *blocks <= CUDA_MAX_GRID_YZ)
        .ok_or(RecurrencePlanError::InvalidDimensions)?;
    let turn = walk_turn(facts, threads, vec, 3, WALK_SCALARS + GROUP_SCALARS).min(forward_turn);
    Ok(Grouping { vec, groups, parts, threads, blocks, turn })
}

/// The partial rows a part's program writes a turn: its tokens' sums, `turn` values, a lane's each.
pub(super) fn partial_rows(layout: &WalkLayout) -> u32 {
    layout.turn.div_ceil(layout.threads * layout.vec)
}

/// The shared memory a grouped backward's walk takes (`WalkSmem`): a turn's staged shares, `[turn, threads]`, and its
/// sums from `reduced_off`, `[turn, groups]`, fp32.
pub(super) fn smem(layout: &WalkLayout, stage: WalkStage) -> Result<WalkSmem, RecurrencePlanError> {
    let turn = if stage == WalkStage::Walk && layout.groups > 0 { layout.turn } else { 0 };
    let mut storage = SmemStorage::new(4)?;
    storage.tile(turn, layout.threads, 4)?;
    let reduced_off = storage.tile(turn, layout.groups, 4)?;
    Ok(WalkSmem { reduced_off, bytes: storage.bytes(), ..WalkSmem::default() })
}

/// A segment's threads, a block's share of one of its groups: the group's, or a part's, the block's.
fn segment(spec: &ChannelWalkSpec, layout: &WalkLayout) -> u32 {
    if layout.parts > 1 { layout.threads } else { spec.gate_group / layout.vec }
}

/// The lanes of a crew summing a segment of `segment` threads: the fewest, a power of two, that hold it, at most a
/// warp's.
fn crew(segment: u32) -> u32 {
    segment.next_power_of_two().min(32)
}

impl WalkBody<'_> {
    /// A grouped backward's program's channels (`grouped_layout`): its blocks' set of groups `%r_set` (a part's, its
    /// group), its thread's place among the set's threads `%r_u`, its first channel `%r_c` and whether it lies in the
    /// call (`%p_live`): a part's threads past its group's, and a block's past its groups, idle.
    pub(super) fn emit_grouped_program(&self, body: &mut Vec<String>) {
        let (layout, parts) = (self.layout, self.layout.parts);
        let set = layout.groups * self.spec.gate_group / layout.vec;
        if parts > 1 {
            body.push(format!("div.u32 %r_set, %r_blk, {parts};"));
            body.push(format!("rem.u32 %r_u, %r_blk, {parts};"));
            body.push(format!("mad.lo.u32 %r_u, %r_u, {}, %r_tid;", layout.threads));
        } else {
            body.push("mov.u32 %r_set, %r_blk;".into());
            body.push("mov.u32 %r_u, %r_tid;".into());
        }
        body.push(format!("mad.lo.u32 %r_c, %r_set, {set}, %r_u;"));
        body.push(format!("mul.lo.u32 %r_c, %r_c, {};", layout.vec));
        body.push("setp.lt.u32 %p_live, %r_c, %r_C;".into());
        body.push(format!("setp.lt.u32 %p_x, %r_u, {set};"));
        body.push("and.pred %p_live, %p_live, %p_x;".into());
    }

    /// `%r_smem`, and `%r_share` the thread's place in a turn's staged shares; its crew `%r_sw` among the block's
    /// (`crew`) and its lane in it `%r_sl`, `%p_lead` the crew's first.
    pub(super) fn emit_group_places(&self, body: &mut Vec<String>) {
        self.emit_smem(body);
        body.push("shl.b32 %r_share, %r_tid, 2;".into());
        body.push("add.u32 %r_share, %r_share, %r_smem;".into());
        let lanes = crew(segment(self.spec, self.layout));
        body.push(format!("shr.u32 %r_sw, %r_tid, {};", lanes.ilog2()));
        body.push(format!("and.b32 %r_sl, %r_tid, {};", lanes - 1));
        body.push("setp.eq.u32 %p_lead, %r_sl, 0;".into());
    }

    /// Token `i`'s share of its thread's group's decay's gradient, `grads` its channels' summed, staged at the
    /// thread's place in the turn's `[turn, threads]`.
    pub(super) fn emit_share(&self, body: &mut Vec<String>, grads: &[String], i: u32) {
        body.push(format!("mov.f32 %f_gs, {};", grads[0]));
        for grad in &grads[1..] {
            body.push(format!("add.f32 %f_gs, %f_gs, {grad};"));
        }
        body.push(format!("st.shared.f32 [%r_share+{}], %f_gs;", i * self.layout.threads * 4));
    }

    /// The turn's staged shares summed over each of the block's segments, each pair of a token and a segment a
    /// crew's in turn (`crew`), into the turn's sums, `[turn, groups]`; then the sums written, a group's to `dg` or
    /// a part's to its partial rows.
    pub(super) fn emit_group_sums(&self, body: &mut Vec<String>) {
        let (turn, threads, groups) = (self.layout.turn, self.layout.threads, self.layout.groups);
        let segment = segment(self.spec, self.layout);
        let lanes = crew(segment);
        let (each, crews, pairs) = (segment.div_ceil(lanes), threads / lanes, turn * groups);
        let sums = self.smem.reduced_off;
        body.push("bar.sync 0;".into());
        for round in 0..pairs.div_ceil(crews) {
            // The crew's pair: token `pair / groups`'s shares of the block's segment `pair % groups`.
            body.push(format!("add.u32 %r_pair, %r_sw, {};", round * crews));
            body.push(format!("setp.lt.u32 %p_pair, %r_pair, {pairs};"));
            body.push(format!("div.u32 %r_i, %r_pair, {groups};"));
            body.push(format!("rem.u32 %r_q, %r_pair, {groups};"));
            body.push(format!("mad.lo.u32 %r_x, %r_i, {threads}, %r_sl;"));
            body.push(format!("mad.lo.u32 %r_x, %r_q, {segment}, %r_x;"));
            body.push("shl.b32 %r_x, %r_x, 2;".into());
            body.push("add.u32 %r_x, %r_x, %r_smem;".into());
            body.push(format!("mov.f32 %f_gs, {ZERO};"));
            for m in 0..each {
                // The lane's `m`th value, `sl + m lanes`, where it lies in the segment.
                let pred = if (m + 1) * lanes > segment {
                    body.push(format!("add.u32 %r_y, %r_sl, {};", m * lanes));
                    body.push(format!("setp.lt.u32 %p_x, %r_y, {segment};"));
                    body.push("and.pred %p_x, %p_x, %p_pair;".into());
                    "%p_x"
                } else {
                    "%p_pair"
                };
                body.push(format!("mov.f32 %f_v, {ZERO};"));
                body.push(format!("@{pred} ld.shared.f32 %f_v, [%r_x+{}];", m * lanes * 4));
                body.push("add.f32 %f_gs, %f_gs, %f_v;".into());
            }
            emit_lane_sum(body, "%f_gs", "%f_v", lanes);
            body.push("and.pred %p_x, %p_lead, %p_pair;".into());
            body.push("shl.b32 %r_y, %r_pair, 2;".into());
            body.push("add.u32 %r_y, %r_y, %r_smem;".into());
            body.push(format!("@%p_x st.shared.f32 [%r_y+{sums}], %f_gs;"));
        }
        body.push("bar.sync 0;".into());
        if self.layout.parts > 1 {
            self.emit_group_partials(body);
        } else {
            self.emit_group_writes(body);
        }
    }

    /// The turn's sums to `dg` in `g`'s dtype, value `o` of `[turn, groups]` a thread's in turn: token `tk + o /
    /// groups`'s gradient of decay `set groups + o % groups`, where both lie in the call.
    fn emit_group_writes(&self, body: &mut Vec<String>) {
        let (turn, threads, groups) = (self.layout.turn, self.layout.threads, self.layout.groups);
        let (values, decays) = (turn * groups, self.spec.channels / self.spec.gate_group);
        let sums = self.smem.reduced_off;
        for r in 0..values.div_ceil(threads) {
            body.push(format!("add.u32 %r_o, %r_tid, {};", r * threads));
            body.push(format!("setp.lt.u32 %p_o, %r_o, {values};"));
            body.push(format!("div.u32 %r_i, %r_o, {groups};"));
            body.push(format!("rem.u32 %r_q, %r_o, {groups};"));
            body.push("add.u32 %r_t, %r_tk, %r_i;".into());
            body.push("setp.lt.u32 %p_x, %r_t, %r_T;".into());
            body.push("and.pred %p_o, %p_o, %p_x;".into());
            body.push(format!("mad.lo.u32 %r_q, %r_set, {groups}, %r_q;"));
            body.push(format!("setp.lt.u32 %p_x, %r_q, {decays};"));
            body.push("and.pred %p_o, %p_o, %p_x;".into());
            body.push("shl.b32 %r_x, %r_o, 2;".into());
            body.push("add.u32 %r_x, %r_x, %r_smem;".into());
            body.push(format!("mov.f32 %f_gs, {ZERO};"));
            body.push(format!("@%p_o ld.shared.f32 %f_gs, [%r_x+{sums}];"));
            body.push("cvt.u64.u32 %rd_gc, %r_q;".into());
            let bytes = self.spec.gate_dtype.element_bytes();
            emit_token_ptr(body, Part::GatesBar.register(), "%r_t", decays, "%rd_gc", bytes);
            emit_lanes_store(body, &["%f_gs".to_string()], self.spec.gate_dtype, "%p_o");
        }
    }

    /// A part's turn's sums to its partial rows of turn `%r_k` (`[B spans blocks, turns rows, threads vec]`): value
    /// `o` of the turn's `turn`, a thread's `vec` adjacent, zero past them, so every row is written whole.
    fn emit_group_partials(&self, body: &mut Vec<String>) {
        let (turn, threads, vec) = (self.layout.turn, self.layout.threads, self.layout.vec);
        let rows = partial_rows(self.layout);
        let sums = self.smem.reduced_off;
        let values = self.lane("%f_gp");
        for r in 0..rows {
            for (v, value) in (0u32..).zip(&values) {
                body.push(format!("mad.lo.u32 %r_o, %r_tid, {vec}, {};", r * threads * vec + v));
                body.push(format!("setp.lt.u32 %p_o, %r_o, {turn};"));
                body.push("shl.b32 %r_x, %r_o, 2;".into());
                body.push("add.u32 %r_x, %r_x, %r_smem;".into());
                body.push(format!("mov.f32 {value}, {ZERO};"));
                body.push(format!("@%p_o ld.shared.f32 {value}, [%r_x+{sums}];"));
            }
            body.push(format!("mul.wide.u32 %rd_k, %r_k, {};", u64::from(rows) * self.layout.row_bytes()));
            self.emit_scratch_ptr(body, Scratch::Partials, u64::from(self.layout.turns) * u64::from(rows), r, None);
            body.push("add.u64 %rd_sp, %rd_sp, %rd_k;".into());
            emit_scratch_lanes(body, true, "%rd_sp", &values);
        }
    }

    /// Each decay's gradient of turn `%r_blk` of the program's span, in `g`'s dtype: its
    /// group's parts' sums of each of the turn's tokens summed in order, value `o` of `[turn, decays]` a thread's in
    /// turn. A thread past the values reads the turn's last token's, and writes nothing: every read lies in the
    /// partials.
    pub(super) fn emit_group_reduce(&self, body: &mut Vec<String>) {
        let (layout, spec) = (self.layout, self.spec);
        let (turn, threads, parts) = (layout.turn, layout.threads, layout.parts);
        let decays = spec.channels / spec.gate_group;
        let (values, lanes, rows) = (turn * decays, threads * layout.vec, partial_rows(layout));
        let row_bytes = layout.row_bytes();
        let program_bytes = u64::from(layout.turns) * u64::from(rows) * row_bytes;
        for r in 0..values.div_ceil(threads) {
            body.push(format!("add.u32 %r_o, %r_tid, {};", r * threads));
            body.push(format!("div.u32 %r_i, %r_o, {decays};"));
            body.push(format!("rem.u32 %r_q, %r_o, {decays};"));
            // The token's value among a part's turn's: its row `%r_y` of the program's and its lane `%r_x`.
            body.push(format!("min.u32 %r_x, %r_i, {};", turn - 1));
            body.push(format!("div.u32 %r_y, %r_x, {lanes};"));
            body.push(format!("rem.u32 %r_x, %r_x, {lanes};"));
            body.push(format!("mad.lo.u32 %r_y, %r_blk, {rows}, %r_y;"));
            body.push(format!("mov.f32 %f_gs, {ZERO};"));
            body.push("mov.u32 %r_s, 0;".into());
            body.push(format!("L_G{r}:"));
            // Part `%r_s`'s program `(b spans + span) blocks + q parts + s`.
            body.push(format!("mul.wide.u32 %rd_el, %r_b, {};", layout.spans));
            body.push("cvt.u64.u32 %rd_k, %r_span;".into());
            body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
            body.push(format!("mul.lo.u64 %rd_el, %rd_el, {};", layout.blocks));
            body.push(format!("mad.lo.u32 %r_z, %r_q, {parts}, %r_s;"));
            body.push("cvt.u64.u32 %rd_k, %r_z;".into());
            body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
            body.push(format!("mul.lo.u64 %rd_el, %rd_el, {program_bytes};"));
            body.push(format!("mul.wide.u32 %rd_k, %r_y, {row_bytes};"));
            body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
            body.push("mul.wide.u32 %rd_k, %r_x, 4;".into());
            body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
            body.push(format!("add.u64 %rd_sp, {}, %rd_el;", Scratch::Partials.register()));
            body.push("ld.global.f32 %f_v, [%rd_sp];".into());
            body.push("add.f32 %f_gs, %f_gs, %f_v;".into());
            body.push("add.u32 %r_s, %r_s, 1;".into());
            body.push(format!("setp.lt.u32 %p_more, %r_s, {parts};"));
            body.push(format!("@%p_more bra L_G{r};"));
            // Its token `t0 + k turn + i`, where it and the value lie in the call.
            body.push(format!("mad.lo.u32 %r_t, %r_blk, {turn}, %r_t0;"));
            body.push("add.u32 %r_t, %r_t, %r_i;".into());
            body.push(format!("setp.lt.u32 %p_o, %r_o, {values};"));
            body.push("setp.lt.u32 %p_x, %r_t, %r_T;".into());
            body.push("and.pred %p_o, %p_o, %p_x;".into());
            body.push("cvt.u64.u32 %rd_gc, %r_q;".into());
            emit_token_ptr(body, Part::GatesBar.register(), "%r_t", decays, "%rd_gc", spec.gate_dtype.element_bytes());
            emit_lanes_store(body, &["%f_gs".to_string()], spec.gate_dtype, "%p_o");
        }
    }

    /// A grouped backward's registers beside the walk's own (`registers`).
    pub(super) fn group_registers(&self, pred: &mut Vec<String>, u32_: &mut Vec<String>, f32_: &mut Vec<String>) {
        pred.extend(["%p_x", "%p_pair", "%p_lead", "%p_o"].map(String::from));
        u32_.extend(
            [
                "%r_set", "%r_u", "%r_smem", "%r_share", "%r_sw", "%r_sl", "%r_pair", "%r_i", "%r_q", "%r_o", "%r_x",
                "%r_y", "%r_z",
            ]
            .map(String::from),
        );
        f32_.extend(["%f_gs", "%f_v"].map(String::from));
        f32_.extend(self.lane("%f_gp"));
    }
}
