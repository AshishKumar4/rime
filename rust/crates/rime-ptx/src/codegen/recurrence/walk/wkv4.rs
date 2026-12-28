//! Normalized channel walks. Each channel keeps its numerator and denominator
//! in the frame of the largest decayed key. The short turns of the reverse
//! walk replay from those three fp32 values, without a state per token in HBM.

use super::*;
use crate::codegen::recurrence::lanes::emit_mask_ptr;

const ONE: &str = "0f3f800000";
const STATE: [&str; 3] = ["%f_num", "%f_den", "%f_top"];

/// What fp32's `log2(e)` drops of it: a weight's exponent `d log2(e)` to twice fp32's precision (`weights`).
const LOG2_E_REST: f32 = (std::f64::consts::LOG2_E - std::f32::consts::LOG2_E as f64) as f32;

/// A frame difference whose weight `2^(-d log2 e)` lies below every fp32 value, zero.
const WEIGHED_NOTHING: f32 = f32::MAX_EXP as f32;

/// `value` as a PTX fp32 immediate.
fn immediate(value: f32) -> String {
    format!("0f{:08x}", value.to_bits())
}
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
///
/// A key's win weighs the whole carried state by the other, so it is as exact
/// as `ex2` itself whatever the frames' distance `d`: `2^(h + l)`, `h` the
/// exponent `-d log2(e)` rounded, `l` what the rounding and fp32's `log2(e)`
/// dropped (the product's exact residual, `fma`), taken to first order as
/// `2^h (1 + l ln 2)`. `ex2` of `h` alone is off by `|h|` half-ulps of the
/// exponent, as many relative ulps of the weight. A distance past fp32's
/// exponents weighs nothing: held there, an empty frame's (`-inf`, a reset's)
/// residual is no NaN, and a NaN stays one.
fn weights(body: &mut Vec<String>, left: &str, right: &str) {
    body.push(format!("setp.ge.f32 %p_key, {right}, {left};"));
    body.push(format!("sub.f32 %f_diff, {right}, {left};"));
    body.push("abs.f32 %f_diff, %f_diff;".into());
    body.push(format!("min.NaN.f32 %f_diff, %f_diff, {};", immediate(WEIGHED_NOTHING)));
    body.push(format!("mul.rn.f32 %f_exp, %f_diff, {};", immediate(-std::f32::consts::LOG2_E)));
    body.push(format!("fma.rn.f32 %f_rest, %f_diff, {}, %f_exp;", immediate(std::f32::consts::LOG2_E)));
    body.push(format!("fma.rn.f32 %f_rest, %f_diff, {}, %f_rest;", immediate(LOG2_E_REST)));
    body.push(format!("mul.f32 %f_rest, %f_rest, {};", immediate(-std::f32::consts::LN_2)));
    body.push("ex2.approx.ftz.f32 %f_exp, %f_exp;".into());
    body.push("fma.rn.f32 %f_diff, %f_exp, %f_rest, %f_exp;".into());
    body.push(format!("selp.f32 %f_past, %f_diff, {ONE}, %p_key;"));
    body.push(format!("selp.f32 %f_now, {ONE}, %f_diff, %p_key;"));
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
        self.components(body, Part::Entering, &STATE, !self.backward);
        self.wkv_inputs(body);
        // Age the winning key once from its position. Repeatedly adding the
        // same small decay to a large frame biases all later relative weights.
        body.push("mov.f32 %f_origin, %f_top;".into());
        body.push(format!("mov.f32 %f_age, {ZERO};"));
        for i in 0..self.layout.turn {
            self.emit_token(body, i);
            if spec.has_starts {
                for (dst, empty) in STATE.into_iter().zip([ZERO, ZERO, "0fff800000"]) {
                    body.push(format!("@%p_reset{i} mov.f32 {dst}, {empty};"));
                }
                body.push(format!("@%p_reset{i} mov.f32 %f_origin, %f_top;"));
            }
            body.push(format!("add.f32 %f_age, %f_age, {ONE};"));
            body.push(format!("fma.rn.f32 %f_aged{i}, %f_age, %f_decay, %f_origin;"));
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
            body.push(format!("@%p_key mov.f32 %f_age, {ZERO};"));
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
            self.emit_turns(body, "WEIGHTS", self.layout.turns, |body| self.wkv_turn(body));
            self.components(body, Part::Row, &STATE, true);
        }
    }

    pub(super) fn wkv_registers(&self, pred: &mut Vec<String>, floats: &mut Vec<String>) {
        pred.push("%p_key".into());
        floats.extend(STATE.map(String::from));
        floats.extend([
            "%f_origin", "%f_age", "%f_decay", "%f_bonus", "%f_diff", "%f_exp", "%f_rest", "%f_out", "%f_inv", "%f_own",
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
        let state = f32_bytes(&[0.75, 1.5, 2.0]);
        let mut operands: Vec<_> = [1.0, -0.5, -1.0, 0.25].map(|v| f32_bytes(&[v])).into();
        operands.extend([state, f32_bytes(&[0.0]), f32_bytes(&[0.0, 0.0, 1.0])]);
        let (bars, _) = run_channel_walk(&spec, facts, true, operands, vec![4, 4, 4, 4, 12]);
        let found: Vec<_> = bars.iter().flat_map(|values| read_f32s(values)).collect();
        assert_eq!(found, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn a_winning_key_weighs_the_carried_state_as_exactly_as_its_exponential_whatever_its_distance() {
        // Each channel's key wins by its own distance d from the aged frame, 4 to 12 units, over a carried
        // denominator 2^10 e^d that its weight brings to 2^10: the denominator past the token holds that
        // weight's error. Its exponent's rounding alone is off by up to |d log2 e| half-ulps of it.
        let channels = 32usize;
        let spec = ChannelWalkSpec {
            target_sm: TargetSm::Sm80,
            kind: WalkKind::Wkv4,
            io_dtype: ReductionIoDType::F32,
            gate_dtype: ReductionIoDType::F32,
            gate_group: 1,
            batch: 1,
            seq_len: 1,
            channels: channels as u32,
            has_starts: false,
            uses_pdl: false,
            span_tokens: 0,
        };
        let facts = NvidiaTargetFacts::for_sm(spec.target_sm).unwrap();
        let turns = layout(&spec, facts).unwrap().turns as usize;
        let decay = -1.0f32;
        let distance: Vec<f32> = (0..channels).map(|c| 4.0 + 0.25 * c as f32 + (c % 5) as f32 / 512.0).collect();
        let key: Vec<f32> = distance.iter().map(|d| d + decay).collect();
        let carried: Vec<f32> = distance.iter().map(|d| (1024.0 * f64::from(*d).exp()) as f32).collect();
        let mut state = vec![0.0; 3 * channels];
        state[channels..2 * channels].copy_from_slice(&carried);
        let zeros = vec![0.0; channels];
        let operands =
            vec![f32_bytes(&key), f32_bytes(&zeros), f32_bytes(&vec![decay; channels]), f32_bytes(&zeros), f32_bytes(&state)];
        let (out, _) = run_channel_walk(&spec, facts, false, operands, vec![4 * channels, 12 * channels, 12 * channels * turns]);
        let ended = read_f32s(&out[1]);
        for c in 0..channels {
            let weight = (f64::from(decay) - f64::from(key[c])).exp();
            let truth = f64::from(carried[c]).mul_add(weight, 1.0);
            let error = (f64::from(ended[channels + c]) - truth).abs() / truth;
            assert!(error <= 2.0 * f64::from(f32::EPSILON), "distance {}: {error:e} of {truth}", distance[c]);
        }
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
            vec![4 * n, 12 * rc, 12 * rc * layout.turns as usize],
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
