//! Normalized channel walks. Each channel keeps its numerator and denominator
//! in the frame of the largest decayed key. The short turns of the reverse
//! walk replay from those three fp32 values, without a state per token in HBM.

use super::*;
use crate::codegen::recurrence::lanes::emit_mask_ptr;

const ONE: &str = "0f3f800000";
const STATE: [&str; 3] = ["%f_num", "%f_den", "%f_top"];

/// What a turn's checkpoint holds of its entering state: its numerator and denominator, its frame's key
/// (`%f_origin`) and the tokens the frame has aged since it, a count's bits (`%f_aged_bits`), so a
/// replay ages each frame as its forward did, its top `fma(age, decay, origin)`.
pub(super) const ENTERING: [&str; 4] = ["%f_num", "%f_den", "%f_origin", "%f_aged_bits"];
const ADJOINT: [&str; 3] = ["%f_dn", "%f_dden", "%f_de"];

/// A mixed pair of keys and values has fp32 outputs and output cotangents.
pub(super) fn output_dtype(spec: &ChannelWalkSpec) -> ReductionIoDType {
    if spec.io_dtype == spec.gate_dtype { spec.io_dtype } else { ReductionIoDType::F32 }
}

/// Turns are shared by the forward and the reverse. The reverse holds a key,
/// value, output cotangent, three entering components, the aged frame and
/// two parameter shares per token, plus a reset bit on a packed row.
pub(super) fn layout(spec: &ChannelWalkSpec, facts: NvidiaTargetFacts) -> Result<WalkLayout, RecurrencePlanError> {
    let live = 3 + STATE.len() as u32 + 1 + 2 + u32::from(spec.has_starts);
    let turn = spec.seq_len.min(walk_turn(facts, 32, 1, live, WALK_SCALARS)).next_power_of_two();
    if spec.span_tokens != 0 && spec.span_tokens != turn {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let warps = spec.channels.div_ceil(32);
    let blocks = facts.multiprocessors.div_ceil(spec.batch).max(1);
    let threads = 32 * warps.div_ceil(blocks).min(WALK_WARPS);
    let blocks = spec.channels.div_ceil(threads);
    if blocks > CUDA_MAX_GRID_YZ {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    Ok(WalkLayout {
        threads, vec: 1, blocks, tokens: spec.seq_len, spans: 1,
        turn, turns: spec.seq_len.div_ceil(turn), groups: 0, parts: 1,
    })
}

/// Relative weights in the larger argument's frame. One is exactly one,
/// the other exp(-abs(left-right)). The key (right) takes a tie.
fn weights(body: &mut Vec<String>, left: &str, right: &str) {
    body.push(format!("setp.ge.f32 %p_key, {right}, {left};"));
    body.push(format!("sub.f32 %f_diff, {right}, {left};"));
    body.push("abs.f32 %f_diff, %f_diff;".into());
    body.push(format!("mul.f32 %f_diff, %f_diff, 0f{:08x};", LOG2_E_BITS | (1 << 31)));
    body.push("ex2.approx.ftz.f32 %f_diff, %f_diff;".into());
    body.push(format!("selp.f32 %f_past, %f_diff, {ONE}, %p_key;"));
    body.push(format!("selp.f32 %f_now, {ONE}, %f_diff, %p_key;"));
}

/// Age the frame from `%f_top`, its key: each later frame one rounding of it
/// (`fma` of the age and the decay), however many tokens and turns it ages
/// over, its age a count (`%r_age`) no sequence outgrows. Adding the decay a
/// token or a turn at a time rounds the frame at each, and a frame the keys
/// leave standing (a slow decay's) drifts by their sum, the carried state a
/// frame off.
fn emit_frame_origin(body: &mut Vec<String>) {
    body.push("mov.f32 %f_origin, %f_top;".into());
    body.push("mov.u32 %r_age, 0;".into());
}

/// The frame `aged` at the count `%r_age` from `%f_origin` (`emit_frame_origin`).
fn emit_aged(body: &mut Vec<String>, aged: &str) {
    body.push("cvt.rn.f32.u32 %f_age, %r_age;".into());
    body.push(format!("fma.rn.f32 {aged}, %f_age, %f_decay, %f_origin;"));
}

/// Read the entering state and the current token with the bonus. Keep the
/// reciprocal for the readout's derivative.
fn read(body: &mut Vec<String>, i: u32) {
    body.push(format!("add.f32 %f_own, %f_bonus, %f_key{i};"));
    weights(body, "%f_top", "%f_own");
    body.push("fma.rn.f32 %f_inv, %f_past, %f_den, %f_now;".into());
    body.push("rcp.approx.f32 %f_inv, %f_inv;".into());
    body.push(format!("mul.f32 %f_out, %f_now, %f_val{i};"));
    body.push("fma.rn.f32 %f_out, %f_past, %f_num, %f_out;".into());
    body.push("mul.f32 %f_out, %f_out, %f_inv;".into());
}

/// Pull back one token. The cotangent of the new frame belongs to the
/// winner, less the share attributable to the other exponential. A reset
/// cancels the entire incoming carry, including the gradient of its frame.
fn adjoint(body: &mut Vec<String>, i: u32, packed: bool) {
    read(body, i);
    body.push(format!("mul.f32 %f_dy{i}, %f_dy{i}, %f_inv;"));
    body.push(format!("mul.f32 %f_dv, %f_now, %f_dy{i};"));
    body.push(format!("mul.f32 %f_old, %f_past, %f_dy{i};"));
    body.push(format!("sub.f32 %f_du, %f_val{i}, %f_out;"));
    body.push("mul.f32 %f_du, %f_du, %f_dv;".into());
    body.push("mul.f32 %f_diff, %f_now, %f_inv;".into());
    body.push("mul.f32 %f_diff, %f_old, %f_diff;".into());
    body.push(format!("neg.f32 %f_dtop, %f_val{i};"));
    body.push("fma.rn.f32 %f_dtop, %f_dtop, %f_den, %f_num;".into());
    body.push("mul.f32 %f_dtop, %f_dtop, %f_diff;".into());
    weights(body, &format!("%f_aged{i}"), &format!("%f_key{i}"));
    body.push("mul.f32 %f_dw, %f_dden, %f_den;".into());
    body.push("fma.rn.f32 %f_dw, %f_dn, %f_num, %f_dw;".into());
    body.push("mul.f32 %f_dw, %f_dw, %f_past;".into());
    body.push(format!("fma.rn.f32 %f_dk, %f_dn, %f_val{i}, %f_dden;"));
    body.push("mul.f32 %f_dk, %f_dk, %f_now;".into());
    body.push("@%p_key sub.f32 %f_dk, %f_de, %f_dw;".into());
    body.push("@!%p_key sub.f32 %f_dw, %f_de, %f_dk;".into());
    body.push("add.f32 %f_dk, %f_dk, %f_du;".into());
    body.push("fma.rn.f32 %f_dv, %f_now, %f_dn, %f_dv;".into());
    body.push(format!("@%p_ld add.f32 %f_dbonus{i}, %f_dbonus{i}, %f_du;"));
    body.push(format!("@%p_ld add.f32 %f_ddecay{i}, %f_ddecay{i}, %f_dw;"));
    body.push("@%p_ld fma.rn.f32 %f_dn, %f_past, %f_dn, %f_old;".into());
    body.push("neg.f32 %f_old, %f_old;".into());
    body.push("mul.f32 %f_old, %f_old, %f_out;".into());
    body.push("@%p_ld fma.rn.f32 %f_dden, %f_past, %f_dden, %f_old;".into());
    body.push("@%p_ld add.f32 %f_de, %f_dw, %f_dtop;".into());
    if packed {
        for bar in ADJOINT {
            body.push(format!("@%p_reset{i} mov.f32 {bar}, {ZERO};"));
        }
    }
}

impl WalkBody<'_> {
    /// Keys, values and (on the walk back) readout gradients in flight together.
    fn wkv_inputs(&self, body: &mut Vec<String>) {
        let spec = self.spec;
        for i in 0..self.layout.turn {
            self.emit_token(body, i);
            let mut load = |part: Part, prefix: &str, dtype: ReductionIoDType| {
                emit_token_ptr(body, part.register(), "%r_t", spec.channels, "%rd_c", dtype.element_bytes());
                emit_lanes_load(body, &[format!("{prefix}{i}")], dtype, "%p_ld");
            };
            load(Part::Writes, "%f_key", spec.io_dtype);
            load(Part::Gates, "%f_val", spec.gate_dtype);
            if self.backward {
                load(Part::OutputsBar, "%f_dy", output_dtype(spec));
            }
            if spec.has_starts {
                emit_mask_ptr(body, Part::Starts.register(), "%r_t");
                body.push("mov.u32 %r_first, 0;".into());
                body.push("@%p_tok ld.global.u32 %r_first, [%rd_ptr];".into());
                body.push(format!("setp.ne.u32 %p_reset{i}, %r_first, 0;"));
            }
        }
    }

    /// Row-major components, channels contiguous. A checkpoint adds the turn
    /// axis after the row. Parameter gradients have just one component per row.
    fn components(&self, body: &mut Vec<String>, part: Part, values: &[&str], store: bool) {
        let channels = u64::from(self.spec.channels);
        let stride = values.len() as u64 * channels;
        if part == Part::Entering {
            body.push(format!("mul.wide.u32 %rd_el, %r_b, {};", self.layout.turns));
            body.push("cvt.u64.u32 %rd_k, %r_k;".into());
            body.push("add.u64 %rd_el, %rd_el, %rd_k;".into());
        } else {
            body.push("cvt.u64.u32 %rd_el, %r_b;".into());
        }
        body.push(format!("mad.lo.u64 %rd_el, %rd_el, {stride}, %rd_c;"));
        body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, 4, {};", part.register()));
        if channels == 1 {
            // A lone channel's components lie side by side, in the widest transfers their run takes.
            emit_f32_run(body, store, &values.iter().map(|value| value.to_string()).collect::<Vec<_>>(), "%p_live");
            return;
        }
        for (n, value) in values.iter().enumerate() {
            let address = format!("[%rd_ptr+{}]", n as u64 * channels * 4);
            if store {
                body.push(format!("@%p_live st.global.f32 {address}, {value};"));
            } else {
                body.push(format!("mov.f32 {value}, {ZERO};"));
                body.push(format!("@%p_live ld.global.f32 {value}, {address};"));
            }
        }
    }

    fn wkv_turn(&self, body: &mut Vec<String>) {
        let spec = self.spec;
        // The forward ages its frame on across turns; the reverse replays a
        // turn from the frame its checkpoint holds (`ENTERING`), each frame and
        // each key's win as the forward took them.
        if !self.backward {
            body.push("mov.b32 %f_aged_bits, %r_age;".into());
        }
        self.components(body, Part::Entering, &ENTERING, !self.backward);
        if self.backward {
            body.push("mov.b32 %r_age, %f_aged_bits;".into());
            emit_aged(body, "%f_top");
            emit_frame_origin(body);
        }
        self.wkv_inputs(body);
        for i in 0..self.layout.turn {
            self.emit_token(body, i);
            if spec.has_starts {
                for (dst, empty) in STATE.into_iter().zip([ZERO, ZERO, "0fff800000"]) {
                    body.push(format!("@%p_reset{i} mov.f32 {dst}, {empty};"));
                }
                body.push(format!("@%p_reset{i} mov.f32 %f_origin, %f_top;"));
            }
            body.push("add.u32 %r_age, %r_age, 1;".into());
            emit_aged(body, &format!("%f_aged{i}"));
            if self.backward {
                for reg in STATE {
                    body.push(format!("mov.f32 {reg}{i}, {reg};"));
                }
                if i + 1 == self.layout.turn {
                    break;
                }
            } else {
                read(body, i);
                let dtype = output_dtype(spec);
                emit_token_ptr(body, Part::Tokens.register(), "%r_t", spec.channels, "%rd_c", dtype.element_bytes());
                emit_lanes_store(body, &["%f_out".into()], dtype, "%p_ld");
            }
            weights(body, &format!("%f_aged{i}"), &format!("%f_key{i}"));
            body.push(format!("@%p_key mov.f32 %f_origin, %f_key{i};"));
            body.push("@%p_key mov.u32 %r_age, 0;".into());
            body.push(format!("mul.f32 %f_own, %f_now, %f_val{i};"));
            body.push("@%p_ld fma.rn.f32 %f_num, %f_past, %f_num, %f_own;".into());
            body.push("@%p_ld fma.rn.f32 %f_den, %f_past, %f_den, %f_now;".into());
            body.push(format!("@%p_ld selp.f32 %f_top, %f_key{i}, %f_aged{i}, %p_key;"));
        }
        if self.backward {
            for i in (0..self.layout.turn).rev() {
                self.emit_token(body, i);
                for reg in STATE {
                    body.push(format!("mov.f32 {reg}, {reg}{i};"));
                }
                adjoint(body, i, spec.has_starts);
                for (part, value, dtype) in [
                    (Part::KeysBar, "%f_dk", spec.io_dtype),
                    (Part::GatesBar, "%f_dv", spec.gate_dtype),
                ] {
                    emit_token_ptr(body, part.register(), "%r_t", spec.channels, "%rd_c", dtype.element_bytes());
                    emit_lanes_store(body, &[value.into()], dtype, "%p_ld");
                }
            }
        }
    }

    pub(super) fn emit_wkv4(&self, body: &mut Vec<String>) {
        for (part, dst) in [(Part::Skip, "%f_decay"), (Part::Bias, "%f_bonus")] {
            body.push(format!("mad.lo.u64 %rd_ptr, %rd_c, 4, {};", part.register()));
            emit_lanes_load(body, &[dst.into()], ReductionIoDType::F32, "%p_live");
        }
        if self.backward {
            for i in 0..self.layout.turn {
                body.push(format!("mov.f32 %f_ddecay{i}, {ZERO};"));
                body.push(format!("mov.f32 %f_dbonus{i}, {ZERO};"));
            }
            self.components(body, Part::FinalBar, &ADJOINT, false);
            self.emit_turns_back(body, "WEIGHTS", None, |body| self.wkv_turn(body));
            self.components(body, Part::Row, &ADJOINT, true);
            // Each token position within the turn accumulated independently.
            // Join those chains pairwise, keeping the longest dependency short.
            for (part, reg) in [(Part::SkipBar, "%f_ddecay"), (Part::BiasBar, "%f_dbonus")] {
                let mut width = self.layout.turn;
                while width > 1 {
                    width /= 2;
                    for i in 0..width {
                        body.push(format!("add.f32 {reg}{i}, {reg}{i}, {reg}{};", i + width));
                    }
                }
                self.components(body, part, &[&format!("{reg}0")], true);
            }
        } else {
            self.components(body, Part::State, &STATE, false);
            emit_frame_origin(body);
            self.emit_turns(body, "WEIGHTS", self.layout.turns, |body| self.wkv_turn(body));
            self.components(body, Part::Row, &STATE, true);
        }
    }

    pub(super) fn wkv_registers(&self, pred: &mut Vec<String>, u32s: &mut Vec<String>, floats: &mut Vec<String>) {
        pred.push("%p_key".into());
        u32s.push("%r_age".into());
        floats.extend(STATE.map(String::from));
        floats.extend([
            "%f_origin", "%f_age", "%f_aged_bits", "%f_decay", "%f_bonus", "%f_diff", "%f_out", "%f_inv", "%f_own",
            "%f_past", "%f_now",
        ].map(String::from));
        if self.backward {
            floats.extend(ADJOINT.map(String::from));
            floats.extend([
                "%f_dk", "%f_dv", "%f_du", "%f_dw", "%f_dtop", "%f_old",
            ].map(String::from));
        }
        for i in 0..self.layout.turn {
            if self.spec.has_starts {
                pred.push(format!("%p_reset{i}"));
            }
            floats.extend([format!("%f_key{i}"), format!("%f_val{i}"), format!("%f_aged{i}")]);
            if self.backward {
                floats.extend([format!("%f_dy{i}"), format!("%f_ddecay{i}"), format!("%f_dbonus{i}")]);
                floats.extend(STATE.map(|reg| format!("{reg}{i}")));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::machine::launch::{bf16_bytes, f32_bytes, read_bf16s, read_f32s, s32_bytes};

    #[test]
    fn a_key_tied_with_the_decayed_frame_takes_the_frame_gradient() {
        let spec = ChannelWalkSpec {
            target_sm: TargetSm::Sm103a,
            kind: WalkKind::Wkv4,
            io_dtype: ReductionIoDType::F32,
            gate_dtype: ReductionIoDType::F32,
            gate_group: 1,
            batch: 1,
            seq_len: 1,
            channels: 1,
            has_starts: false,
            uses_pdl: false,
            span_tokens: 0,
        };
        let facts = NvidiaTargetFacts::for_sm(spec.target_sm).unwrap();
        let mut operands: Vec<_> = [1.0, -0.5, -1.0, 0.25].map(|v| f32_bytes(&[v])).into();
        // The entering checkpoint: the state, its frame its key 2.0 at no age (`ENTERING`).
        operands.extend([f32_bytes(&[0.75, 1.5, 2.0, 0.0]), f32_bytes(&[0.0]), f32_bytes(&[0.0, 0.0, 1.0])]);
        let (bars, _) = run_channel_walk(&spec, facts, true, operands, vec![4, 4, 4, 4, 12]);
        let found: Vec<_> = bars.iter().flat_map(|values| read_f32s(values)).collect();
        assert_eq!(found, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn a_frame_no_later_key_wins_is_one_rounding_of_its_key_however_many_turns_it_ages() {
        // Each channel's first key wins, no later one does, and its frame ages over every later token at its
        // own slow decay: the walk's last frame is its key plus its age times its decay, rounded once.
        let (len, channels) = (4096usize, 32usize);
        let spec = ChannelWalkSpec {
            target_sm: TargetSm::Sm80,
            kind: WalkKind::Wkv4,
            io_dtype: ReductionIoDType::F32,
            gate_dtype: ReductionIoDType::F32,
            gate_group: 1,
            batch: 1,
            seq_len: len as u32,
            channels: channels as u32,
            has_starts: false,
            uses_pdl: false,
            span_tokens: 0,
        };
        let facts = NvidiaTargetFacts::for_sm(spec.target_sm).unwrap();
        let turns = layout(&spec, facts).unwrap().turns as usize;
        assert!(turns > 1, "the walk ages its frames over several turns");
        let first: Vec<f32> = (0..channels).map(|c| 2.0 + 0.0625 * c as f32).collect();
        let decay: Vec<f32> = (0..channels).map(|c| -(0.0123 + 0.00071 * c as f32)).collect();
        let (mut key, mut value) = (vec![-1.0e4; len * channels], vec![0.0; len * channels]);
        key[..channels].copy_from_slice(&first);
        value[..channels].fill(1.0);
        let mut state = vec![0.0; 3 * channels];
        state[2 * channels..].fill(f32::NEG_INFINITY);
        let operands = vec![
            f32_bytes(&key), f32_bytes(&value), f32_bytes(&decay), f32_bytes(&vec![0.0; channels]), f32_bytes(&state),
        ];
        let (out, _) =
            run_channel_walk(&spec, facts, false, operands, vec![4 * len * channels, 12 * channels, 4 * ENTERING.len() * channels * turns]);
        let ended = read_f32s(&out[1]);
        for c in 0..channels {
            let frame = (f64::from(first[c]) + (len - 1) as f64 * f64::from(decay[c])) as f32;
            assert_eq!(ended[2 * channels + c], frame, "channel {c} at decay {}", decay[c]);
        }
    }

    #[test]
    fn a_replayed_turn_takes_each_frame_and_key_as_its_forward_did() {
        // A key that wins at a turn's second last token ages over the turn's boundary to within one rounding of
        // the next turn's first key: its forward's frame `fma(2, decay, 1.5)` keeps it, where a frame aged again
        // from the boundary's rounded one would tie that key and hand it the frame. The last frame's cotangent
        // alone reaches the key that won it and the decay twice, the last key none: each channel of a warp alike.
        let channels = 32usize;
        let wide = ChannelWalkSpec {
            target_sm: TargetSm::Sm80,
            kind: WalkKind::Wkv4,
            io_dtype: ReductionIoDType::F32,
            gate_dtype: ReductionIoDType::F32,
            gate_group: 1,
            batch: 1,
            seq_len: u32::MAX,
            channels: channels as u32,
            has_starts: false,
            uses_pdl: false,
            span_tokens: 0,
        };
        let facts = NvidiaTargetFacts::for_sm(wide.target_sm).unwrap();
        let turn = layout(&wide, facts).unwrap().turn as usize;
        let (len, spec) = (turn + 1, ChannelWalkSpec { seq_len: turn as u32 + 1, ..wide });
        let turns = layout(&spec, facts).unwrap().turns as usize;
        let at = |t: usize| if t == turn - 2 { 1.5 } else if t == turn { f32::from_bits(0x3f8c_cccc) } else { 0.0 };
        let key: Vec<f32> = (0..len * channels).map(|i| at(i / channels)).collect();
        let decay = vec![-0.2f32; channels];
        let mut state = vec![0.0; 3 * channels];
        state[2 * channels..].fill(f32::NEG_INFINITY);
        let zeros = vec![0.0; len * channels];
        let args = vec![f32_bytes(&key), f32_bytes(&zeros), f32_bytes(&decay), f32_bytes(&vec![0.0; channels])];
        let (out, _) = run_channel_walk(
            &spec, facts, false, [args.clone(), vec![f32_bytes(&state)]].concat(),
            vec![4 * len * channels, 12 * channels, 4 * ENTERING.len() * channels * turns],
        );
        let ended = read_f32s(&out[1]);
        assert_eq!(ended[2 * channels..], vec![decay[0].mul_add(2.0, 1.5); channels], "the last frames their keys'");
        let mut dfinal = vec![0.0; 3 * channels];
        dfinal[2 * channels..].fill(1.0);
        let backward = [args, vec![out[2].clone(), f32_bytes(&zeros), f32_bytes(&dfinal)]].concat();
        let (bars, _) = run_channel_walk(
            &spec, facts, true, backward, vec![4 * len * channels, 4 * len * channels, 4 * channels, 4 * channels, 12 * channels],
        );
        let expected: Vec<f32> = (0..len * channels).map(|i| if i / channels == turn - 2 { 1.0 } else { 0.0 }).collect();
        assert_eq!(read_f32s(&bars[0]), expected);
        assert_eq!(read_f32s(&bars[2]), vec![2.0; channels]);
    }

    #[test]
    fn normalized_replay_and_all_gradients_match_unscaled_weights_across_document_resets() {
        // A partial warp, several turns and a tail. Differentiate an independent
        // unscaled f64 scan including all three components of the outgoing state.
        let (rows, len, channels) = (2usize, 11usize, 3usize);
        let (n, rc) = (rows * len * channels, rows * channels);
        let spec = ChannelWalkSpec {
            target_sm: TargetSm::Sm90a,
            kind: WalkKind::Wkv4,
            io_dtype: ReductionIoDType::Bf16,
            gate_dtype: ReductionIoDType::F32,
            gate_group: 1,
            batch: rows as u32,
            seq_len: len as u32,
            channels: channels as u32,
            has_starts: true,
            uses_pdl: false,
            span_tokens: 0,
        };
        let facts = NvidiaTargetFacts::for_sm(spec.target_sm).unwrap();
        let layout = layout(&spec, facts).unwrap();
        let data = |size: usize, seed| -> Vec<f32> {
            (0..size).map(|i| (((i * 13 + seed) % 37) as f32 - 18.0) / 16.0).collect()
        };
        let (key, value, decay, bonus) = (data(n, 7), data(n, 5), vec![-0.173, -0.227, -0.291], data(channels, 19));
        let mut state = data(3 * rc, 15);
        for row in state.chunks_exact_mut(3 * channels) {
            row[channels..2 * channels].fill(1.75);
        }
        let (dy, dfinal) = (data(n, 11), data(3 * rc, 17));
        let mut first = vec![0; rows * len];
        first[0] = 1;
        first[layout.turn as usize + 1] = 1;
        first[len + layout.turn as usize] = 1;
        let mut args = vec![bf16_bytes(&key), f32_bytes(&value), f32_bytes(&decay), f32_bytes(&bonus)];
        let (out, _) = run_channel_walk(
            &spec, facts, false,
            [args.clone(), vec![f32_bytes(&state), s32_bytes(&first)]].concat(),
            vec![4 * n, 12 * rc, 4 * ENTERING.len() * rc * layout.turns as usize],
        );
        args.extend([out[2].clone(), s32_bytes(&first), f32_bytes(&dy), f32_bytes(&dfinal)]);
        let (bars, _) = run_channel_walk(&spec, facts, true, args, vec![2 * n, 4 * n, 4 * rc, 4 * rc, 12 * rc]);
        let mut xs = [key, value, decay.repeat(rows), bonus.repeat(rows), state]
            .map(|values| values.iter().copied().map(f64::from).collect::<Vec<_>>());
        let reference = |[k, v, w, u, initial]: &[Vec<f64>; 5]| {
            let mut y = vec![0.0; n];
            let mut end = initial.clone();
            for b in 0..rows {
                for c in 0..channels {
                    let cell = b * channels + c;
                    let entry = b * 3 * channels + c;
                    let mut top = initial[entry + 2 * channels];
                    let mut a = initial[entry] * top.exp();
                    let mut d = initial[entry + channels] * top.exp();
                    for (t, flag) in first.iter().enumerate().skip(b * len).take(len) {
                        if *flag != 0 {
                            (a, d, top) = (0.0, 0.0, f64::NEG_INFINITY);
                        }
                        let i = t * channels + c;
                        let own = (u[cell] + k[i]).exp();
                        y[i] = (a + own * v[i]) / (d + own);
                        a = w[cell].exp() * a + k[i].exp() * v[i];
                        d = w[cell].exp() * d + k[i].exp();
                        top = (top + w[cell]).max(k[i]);
                    }
                    end[entry] = a / top.exp();
                    end[entry + channels] = d / top.exp();
                    end[entry + 2 * channels] = top;
                }
            }
            let loss: f64 = y.iter().chain(&end).zip(dy.iter().chain(&dfinal)).map(|(x, g)| x * f64::from(*g)).sum();
            (y, end, loss)
        };
        let (y, end, _) = reference(&xs);
        for (got, expected) in read_f32s(&out[0]).into_iter().chain(read_f32s(&out[1])).zip(y.into_iter().chain(end)) {
            assert!((f64::from(got) - expected).abs() < 2e-5, "{got} versus {expected}");
        }
        for (arg, bytes) in bars.iter().enumerate() {
            let gradients = if arg == 0 { read_bf16s(bytes) } else { read_f32s(bytes) };
            assert_eq!(gradients.len(), xs[arg].len());
            for (i, got) in gradients.into_iter().enumerate() {
                let x = xs[arg][i];
                xs[arg][i] = x + 1e-5;
                let plus = reference(&xs).2;
                xs[arg][i] = x - 1e-5;
                let minus = reference(&xs).2;
                xs[arg][i] = x;
                let expected = (plus - minus) / 2e-5;
                let tol = if arg == 0 { 4e-3 * expected.abs() + 2e-5 } else { 2e-5 };
                assert!((f64::from(got) - expected).abs() < tol, "bar {arg}[{i}] {got} versus {expected}");
            }
        }
    }
}
