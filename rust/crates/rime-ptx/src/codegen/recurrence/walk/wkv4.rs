//! Normalized channel walks. Each channel keeps its numerator and denominator
//! in the frame of the largest decayed key, represented by that frame's origin
//! key and exact `u32` token age so `top = fma(f32(age), decay, origin)`. Both
//! the continuation state (`[B, 4, C]`) and every turn checkpoint
//! (`[B, turns, 4, C]`) carry `[num, den, origin, age_bits]` in fp32 storage
//! (`age_bits` is the exact `u32` token count bitcast to `f32`, so `0u32` is
//! `0.0f32` and counts stay exact across the full `u32` domain), preserving
//! frame provenance and near-tie winners across turns and split calls.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use super::*;

const STATE: [&str; 3] = ["%f_num", "%f_den", "%f_top"];

/// What both the continuation state (`state`, `final`) and each turn checkpoint
/// (`entering`) hold of a channel: numerator, denominator, the frame's origin key
/// (`%f_origin`), and the tokens the frame has aged since it as exact `u32` bits
/// (`%f_aged_bits`), so `top = fma(f32(age), decay, origin)` across turns and
/// across split calls without precision loss past `2^24`.
pub(super) const CARRY: [&str; 4] = ["%f_num", "%f_den", "%f_origin", "%f_aged_bits"];
const ADJOINT: [&str; 4] = ["%f_dn", "%f_dden", "%f_de", "%f_dorigin"];
const ADJOINT_IO: [&str; 4] = ["%f_dn", "%f_dden", "%f_dorigin", "%f_aged_bits"];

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
fn weights(body: &mut Vec<Line>, left: &str, right: &str) {
    body.emit(Line::scalar(Alu::SetpGeF32, "%p_key", [vreg_op(right), vreg_op(left)]));
    body.emit(Line::scalar(Alu::SubF32, "%f_diff", [vreg_op(right), vreg_op(left)]));
    body.emit(Line::scalar(Alu::AbsF32, "%f_diff", [vreg_op("%f_diff")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_diff", [vreg_op("%f_diff"), ins::Operand::Imm(ins::Imm::F32(LOG2_E_BITS | (1 << 31)))]));
    body.emit(Line::scalar(Alu::Ex2FtzF32, "%f_diff", [vreg_op("%f_diff")]));
    body.emit(Line::scalar(Alu::SelpF32, "%f_past", [vreg_op("%f_diff"), ins::Operand::Imm(ins::Imm::F32(1.0f32.to_bits())), vreg_op("%p_key")]));
    body.emit(Line::scalar(Alu::SelpF32, "%f_now", [ins::Operand::Imm(ins::Imm::F32(1.0f32.to_bits())), vreg_op("%f_diff"), vreg_op("%p_key")]));
}

/// The frame `aged` at the count `age_reg` from `%f_origin`: one rounding
/// (`fma(age, decay, origin)`) however many tokens and turns it ages over.
fn emit_aged(body: &mut Vec<Line>, age_reg: &str, aged: &str) {
    body.emit(Line::scalar(Alu::CvtF32U32, "%f_age", [vreg_op(age_reg)]));
    body.emit(Line::scalar(Alu::FmaF32, aged, [vreg_op("%f_age"), vreg_op("%f_decay"), vreg_op("%f_origin")]));
}

/// Read the entering state and the current token with the bonus. Keep the
/// reciprocal for the readout's derivative.
fn read(body: &mut Vec<Line>, i: u32) {
    body.emit(Line::scalar(Alu::AddF32, "%f_own", [vreg_op("%f_bonus"), vreg_op(&format!("%f_key{i}"))]));
    weights(body, "%f_top", "%f_own");
    body.emit(Line::scalar(Alu::FmaF32, "%f_inv", [vreg_op("%f_past"), vreg_op("%f_den"), vreg_op("%f_now")]));
    body.emit(Line::scalar(Alu::RcpF32, "%f_inv", [vreg_op("%f_inv")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_out", [vreg_op("%f_now"), vreg_op(&format!("%f_val{i}"))]));
    body.emit(Line::scalar(Alu::FmaF32, "%f_out", [vreg_op("%f_past"), vreg_op("%f_num"), vreg_op("%f_out")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_out", [vreg_op("%f_out"), vreg_op("%f_inv")]));
}

/// Pull back one token. The cotangent of the new frame belongs to the
/// winner, less the share attributable to the other exponential. The final
/// carry's origin cotangent (`%f_dorigin`) routes directly to the first valid
/// winning key seen in reverse (or to the entering origin if none wins) without
/// passing through `%f_de` or `%f_ddecay`. A reset cancels the entire incoming
/// carry, including both frame and origin cotangents.
fn adjoint(body: &mut Vec<Line>, i: u32, packed: bool) {
    read(body, i);
    body.emit(Line::scalar(Alu::MulF32, &format!("%f_dy{i}"), [vreg_op(&format!("%f_dy{i}")), vreg_op("%f_inv")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_dv", [vreg_op("%f_now"), vreg_op(&format!("%f_dy{i}"))]));
    body.emit(Line::scalar(Alu::MulF32, "%f_old", [vreg_op("%f_past"), vreg_op(&format!("%f_dy{i}"))]));
    body.emit(Line::scalar(Alu::SubF32, "%f_du", [vreg_op(&format!("%f_val{i}")), vreg_op("%f_out")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_du", [vreg_op("%f_du"), vreg_op("%f_dv")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_diff", [vreg_op("%f_now"), vreg_op("%f_inv")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_diff", [vreg_op("%f_old"), vreg_op("%f_diff")]));
    body.emit(Line::scalar(Alu::NegF32, "%f_dtop", [vreg_op(&format!("%f_val{i}"))]));
    body.emit(Line::scalar(Alu::FmaF32, "%f_dtop", [vreg_op("%f_dtop"), vreg_op("%f_den"), vreg_op("%f_num")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_dtop", [vreg_op("%f_dtop"), vreg_op("%f_diff")]));
    weights(body, &format!("%f_aged{i}"), &format!("%f_key{i}"));
    body.emit(Line::scalar(Alu::MulF32, "%f_dw", [vreg_op("%f_dden"), vreg_op("%f_den")]));
    body.emit(Line::scalar(Alu::FmaF32, "%f_dw", [vreg_op("%f_dn"), vreg_op("%f_num"), vreg_op("%f_dw")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_dw", [vreg_op("%f_dw"), vreg_op("%f_past")]));
    body.emit(Line::scalar(Alu::FmaF32, "%f_dk", [vreg_op("%f_dn"), vreg_op(&format!("%f_val{i}")), vreg_op("%f_dden")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_dk", [vreg_op("%f_dk"), vreg_op("%f_now")]));
    body.emit(Line::guarded("%p_key", false, Typed::Scalar { op: Alu::SubF32, dst: "%f_dk".into(), srcs: vec![vreg_op("%f_de"), vreg_op("%f_dw")] }));
    body.emit(Line::guarded("%p_key", true, Typed::Scalar { op: Alu::SubF32, dst: "%f_dw".into(), srcs: vec![vreg_op("%f_de"), vreg_op("%f_dk")] }));
    body.emit(Line::guarded("%p_key", false, Typed::Scalar { op: Alu::AddF32, dst: "%f_dk".into(), srcs: vec![vreg_op("%f_dk"), vreg_op("%f_dorigin")] }));
    body.emit(Line::scalar(Alu::AndPred, "%p_win_ld", [vreg_op("%p_key"), vreg_op("%p_ld")]));
    body.emit(Line::guarded("%p_win_ld", false, Typed::Scalar { op: Alu::MovF32, dst: ins::Reg::from("%f_dorigin"), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0))] }));
    body.emit(Line::scalar(Alu::AddF32, "%f_dk", [vreg_op("%f_dk"), vreg_op("%f_du")]));
    body.emit(Line::scalar(Alu::FmaF32, "%f_dv", [vreg_op("%f_now"), vreg_op("%f_dn"), vreg_op("%f_dv")]));
    body.emit(Line::guarded("%p_ld", false, Typed::Scalar { op: Alu::AddF32, dst: format!("%f_dbonus{i}").into(), srcs: vec![vreg_op(&format!("%f_dbonus{i}")), vreg_op("%f_du")] }));
    body.emit(Line::guarded("%p_ld", false, Typed::Scalar { op: Alu::AddF32, dst: format!("%f_ddecay{i}").into(), srcs: vec![vreg_op(&format!("%f_ddecay{i}")), vreg_op("%f_dw")] }));
    body.emit(Line::guarded("%p_ld", false, Typed::Scalar { op: Alu::FmaF32, dst: "%f_dn".into(), srcs: vec![vreg_op("%f_past"), vreg_op("%f_dn"), vreg_op("%f_old")] }));
    body.emit(Line::scalar(Alu::NegF32, "%f_old", [vreg_op("%f_old")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_old", [vreg_op("%f_old"), vreg_op("%f_out")]));
    body.emit(Line::guarded("%p_ld", false, Typed::Scalar { op: Alu::FmaF32, dst: "%f_dden".into(), srcs: vec![vreg_op("%f_past"), vreg_op("%f_dden"), vreg_op("%f_old")] }));
    body.emit(Line::guarded("%p_ld", false, Typed::Scalar { op: Alu::AddF32, dst: "%f_de".into(), srcs: vec![vreg_op("%f_dw"), vreg_op("%f_dtop")] }));
    if packed {
        for bar in ADJOINT {
            body.emit(Line::guarded(&format!("%p_reset{i}"), false, Typed::Scalar { op: Alu::MovF32, dst: ins::Reg::from(&bar[..]), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0))] }));
        }
    }
}

impl WalkBody<'_> {
    /// Keys, values and (on the walk back) readout gradients in flight together: issues F32
    /// streams first, then batches 16-bit transfers across `TRANSFER` with hoisted `%rd_el`.
    fn wkv_inputs(&self, body: &mut Vec<Line>) {
        let spec = self.spec;
        let turn = self.layout.turn;
        let mut streams: Vec<(Part, &str, ReductionIoDType)> = vec![
            (Part::Writes, "%f_key", spec.io_dtype),
            (Part::Gates, "%f_val", spec.gate_dtype),
        ];
        if self.backward {
            streams.push((Part::OutputsBar, "%f_dy", output_dtype(spec)));
        }
        for want_f32 in [true, false] {
            for &(part, prefix, dtype) in &streams {
                if (dtype == ReductionIoDType::F32) != want_f32 {
                    continue;
                }
                let regs = vec![(0..turn).map(|i| format!("{prefix}{i}")).collect()];
                self.emit_turn_stream_loads(body, part.register(), &regs, spec.channels, "%rd_c", dtype);
            }
        }
        if spec.has_starts {
            self.emit_turn_starts(body, |body, i| {
                body.emit(Line::scalar(Alu::SetpNeU32, &format!("%p_reset{i}"), [vreg_op("%r_first"), imm(0)]));
            });
        }
    }

    /// Row-major components, channels contiguous. A checkpoint adds the turn
    /// axis after the row. Parameter gradients have just one component per row.
    fn components(&self, body: &mut Vec<Line>, part: Part, values: &[&str], store: bool) {
        let channels = u64::from(self.spec.channels);
        let stride = values.len() as u64 * channels;
        if part == Part::Entering {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_el", [vreg_op("%r_b"), imm(self.layout.turns as u64)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_k", [vreg_op("%r_k")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_k")]));
        } else {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_el", [vreg_op("%r_b")]));
        }
        body.emit(Line::scalar(Alu::MadLoU64, "%rd_el", [vreg_op("%rd_el"), imm(stride), vreg_op("%rd_c")]));
        body.emit(Line::scalar(Alu::MadLoU64, "%rd_ptr", [vreg_op("%rd_el"), imm(4), vreg_op(&part.register())]));
        if channels == 1 {
            // A lone channel's components lie side by side, in the widest transfers their run takes.
            emit_f32_run(body, store, &values.iter().map(|value| value.to_string()).collect::<Vec<_>>(), "%p_live");
            return;
        }
        for (n, value) in values.iter().enumerate() {
            let address = ins::Addr { base: vreg_op("%rd_ptr"), offset: (n as u64 * channels * 4) as i64 };
            if store {
                body.emit(Line::guarded("%p_live", false, Typed::write(ins::Space::Global, PtxTy::F32, address, &[*value])));
            } else {
                body.emit(Line::scalar(Alu::MovF32, &value, [ins::Operand::Imm(ins::Imm::F32(0))]));
                body.emit(Line::guarded("%p_live", false, Typed::read(ins::Space::Global, PtxTy::F32, address, &[*value])));
            }
        }
    }

    fn wkv_turn(&self, body: &mut Vec<Line>) {
        let spec = self.spec;
        // The forward checkpoints `[num, den, origin, age_bits]` (`CARRY`) at every
        // turn; the reverse replays each turn from that checkpoint so every frame
        // and key tie matches forward bit-for-bit across the full `u32` age domain.
        if !self.backward {
            body.emit(Line::scalar(Alu::MovB32, "%f_aged_bits", [vreg_op("%r_age")]));
        }
        self.components(body, Part::Entering, &CARRY, !self.backward);
        if self.backward {
            // Turn 0 executes last in `emit_turns_back`, so `%r_age0` retains the
            // walk's entering `u32` age when the loop finishes.
            body.emit(Line::scalar(Alu::MovB32, "%r_age", [vreg_op("%f_aged_bits")]));
            body.emit(Line::scalar(Alu::MovU32, "%r_age0", [vreg_op("%r_age")]));
            emit_aged(body, "%r_age", "%f_top");
        }
        self.wkv_inputs(body);
        if !self.backward {
            emit_turn_base_el(body, "%r_tk", spec.channels, "%rd_c");
        }
        for i in 0..self.layout.turn {
            self.emit_token(body, i);
            if spec.has_starts {
                body.emit(Line::scalar(Alu::AndPred, "%p_rst", [vreg_op(&format!("%p_reset{i}")), vreg_op("%p_ld")]));
                for (dst, empty) in STATE.into_iter().zip([0, 0, f32::NEG_INFINITY.to_bits()]) {
                    body.emit(Line::guarded("%p_rst", false, Typed::Scalar { op: Alu::MovF32, dst: dst.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(empty))] }));
                }
                body.emit(Line::guarded("%p_rst", false, Typed::Scalar { op: Alu::MovF32, dst: "%f_origin".into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0xff800000))] }));
                body.emit(Line::guarded("%p_rst", false, Typed::Scalar { op: Alu::MovU32, dst: "%r_age".into(), srcs: vec![imm(0)] }));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_age_next", [vreg_op("%r_age"), imm(1)]));
            emit_aged(body, "%r_age_next", &format!("%f_aged{i}"));
            if self.backward {
                for reg in STATE {
                    body.emit(Line::scalar(Alu::MovF32, &format!("{reg}{i}"), [vreg_op(&reg)]));
                }
                if i + 1 == self.layout.turn {
                    break;
                }
            } else {
                read(body, i);
                let dtype = output_dtype(spec);
                emit_el_ptr(body, Part::Tokens.register(), dtype.element_bytes());
                emit_lanes_store(body, &["%f_out".into()], dtype, "%p_ld");
                if i + 1 < self.layout.turn {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), imm(spec.channels as u64)]));
                }
            }
            weights(body, &format!("%f_aged{i}"), &format!("%f_key{i}"));
            body.emit(Line::guarded("%p_ld", false, Typed::Scalar { op: Alu::SelpU32, dst: "%r_age".into(), srcs: vec![imm(0), vreg_op("%r_age_next"), vreg_op("%p_key")] }));
            body.emit(Line::guarded("%p_ld", false, Typed::Scalar { op: Alu::SelpF32, dst: "%f_origin".into(), srcs: vec![vreg_op(&format!("%f_key{i}")), vreg_op("%f_origin"), vreg_op("%p_key")] }));
            body.emit(Line::scalar(Alu::MulF32, "%f_own", [vreg_op("%f_now"), vreg_op(&format!("%f_val{i}"))]));
            body.emit(Line::guarded("%p_ld", false, Typed::Scalar { op: Alu::FmaF32, dst: "%f_num".into(), srcs: vec![vreg_op("%f_past"), vreg_op("%f_num"), vreg_op("%f_own")] }));
            body.emit(Line::guarded("%p_ld", false, Typed::Scalar { op: Alu::FmaF32, dst: "%f_den".into(), srcs: vec![vreg_op("%f_past"), vreg_op("%f_den"), vreg_op("%f_now")] }));
            body.emit(Line::guarded("%p_ld", false, Typed::Scalar { op: Alu::SelpF32, dst: "%f_top".into(), srcs: vec![vreg_op(&format!("%f_key{i}")), vreg_op(&format!("%f_aged{i}")), vreg_op("%p_key")] }));
        }
        if self.backward {
            emit_turn_base_el(body, "%r_tk", spec.channels, "%rd_c");
            if self.layout.turn > 1 {
                body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), imm(u64::from(self.layout.turn - 1) * u64::from(spec.channels))]));
            }
            for i in (0..self.layout.turn).rev() {
                self.emit_token(body, i);
                for reg in STATE {
                    body.emit(Line::scalar(Alu::MovF32, &reg, [vreg_op(&format!("{reg}{i}"))]));
                }
                adjoint(body, i, spec.has_starts);
                for (part, value, dtype) in [
                    (Part::KeysBar, "%f_dk", spec.io_dtype),
                    (Part::GatesBar, "%f_dv", spec.gate_dtype),
                ] {
                    emit_el_ptr(body, part.register(), dtype.element_bytes());
                    emit_lanes_store(body, &[value.into()], dtype, "%p_ld");
                }
                if i > 0 {
                    body.emit(Line::scalar(Alu::SubU64, "%rd_el", [vreg_op("%rd_el"), imm(spec.channels as u64)]));
                }
            }
        }
    }

    pub(super) fn emit_wkv4(&self, body: &mut Vec<Line>) {
        for (part, dst) in [(Part::Skip, "%f_decay"), (Part::Bias, "%f_bonus")] {
            body.emit(Line::scalar(Alu::MadLoU64, "%rd_ptr", [vreg_op("%rd_c"), imm(4), vreg_op(&part.register())]));
            emit_lanes_load(body, &[dst.into()], ReductionIoDType::F32, "%p_live");
        }
        if self.backward {
            for i in 0..self.layout.turn {
                body.emit(Line::scalar(Alu::MovF32, &format!("%f_ddecay{i}"), [ins::Operand::Imm(ins::Imm::F32(0))]));
                body.emit(Line::scalar(Alu::MovF32, &format!("%f_dbonus{i}"), [ins::Operand::Imm(ins::Imm::F32(0))]));
            }
            self.components(body, Part::FinalBar, &ADJOINT_IO, false);
            body.emit(Line::scalar(Alu::MovF32, "%f_de", [ins::Operand::Imm(ins::Imm::F32(0))]));
            self.emit_turns_back(body, "WEIGHTS", None, |body| self.wkv_turn(body));
            // The entering state forms `top_0 = origin_0 + age_0 * decay`, so `ddecay`
            // receives `+age_0 * dL/d(top_0)`, `dstate[2]` sums the routed `%f_dorigin`
            // and `%f_de`, and `dstate[3]` (discrete age) is zero.
            body.emit(Line::scalar(Alu::CvtF32U32, "%f_age", [vreg_op("%r_age0")]));
            body.emit(Line::scalar(Alu::FmaF32, "%f_ddecay0", [vreg_op("%f_age"), vreg_op("%f_de"), vreg_op("%f_ddecay0")]));
            body.emit(Line::scalar(Alu::AddF32, "%f_dorigin", [vreg_op("%f_dorigin"), vreg_op("%f_de")]));
            body.emit(Line::scalar(Alu::MovF32, "%f_aged_bits", [ins::Operand::Imm(ins::Imm::F32(0))]));
            self.components(body, Part::Row, &ADJOINT_IO, true);
            // Each token position within the turn accumulated independently.
            // Join those chains pairwise, keeping the longest dependency short.
            for (part, reg) in [(Part::SkipBar, "%f_ddecay"), (Part::BiasBar, "%f_dbonus")] {
                let mut width = self.layout.turn;
                while width > 1 {
                    width /= 2;
                    for i in 0..width {
                        body.emit(Line::scalar(Alu::AddF32, &format!("{reg}{i}"), [vreg_op(&format!("{reg}{i}")), vreg_op(&format!("{reg}{}", i + width))]));
                    }
                }
                self.components(body, part, &[&format!("{reg}0")], true);
            }
        } else {
            self.components(body, Part::State, &CARRY, false);
            body.emit(Line::scalar(Alu::MovB32, "%r_age", [vreg_op("%f_aged_bits")]));
            emit_aged(body, "%r_age", "%f_top");
            self.emit_turns(body, "WEIGHTS", self.layout.turns, |body| self.wkv_turn(body));
            body.emit(Line::scalar(Alu::MovB32, "%f_aged_bits", [vreg_op("%r_age")]));
            self.components(body, Part::Row, &CARRY, true);
        }
    }

    pub(super) fn wkv_registers(&self, pred: &mut Vec<String>, u32s: &mut Vec<String>, floats: &mut Vec<String>) {
        pred.push("%p_key".into());
        if self.spec.has_starts {
            pred.push("%p_rst".into());
        }
        if self.backward {
            pred.push("%p_win_ld".into());
        }
        u32s.extend(["%r_age", "%r_age_next"].map(String::from));
        if self.backward {
            u32s.push("%r_age0".into());
        }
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

    fn wkv_spec(
        target_sm: TargetSm,
        io_dtype: ReductionIoDType,
        batch: u32,
        seq_len: u32,
        channels: u32,
        has_starts: bool,
    ) -> ChannelWalkSpec {
        ChannelWalkSpec {
            target_sm,
            kind: WalkKind::Wkv4,
            io_dtype,
            gate_dtype: ReductionIoDType::F32,
            gate_group: 1,
            batch,
            seq_len,
            channels,
            has_starts,
            uses_pdl: false,
            span_tokens: 0,
        }
    }

    #[test]
    fn a_key_tied_with_the_decayed_frame_takes_the_frame_gradient() {
        let spec = wkv_spec(TargetSm::Sm103a, ReductionIoDType::F32, 1, 1, 1, false);
        let facts = NvidiaTargetFacts::for_sm(spec.target_sm).unwrap();
        let mut operands: Vec<_> = [1.0, -0.5, -1.0, 0.25].map(|v| f32_bytes(&[v])).into();
        // The entering checkpoint: the state, its frame its key 2.0 at no age (`CARRY`).
        operands.extend([f32_bytes(&[0.75, 1.5, 2.0, 0.0]), f32_bytes(&[0.0]), f32_bytes(&[0.0, 0.0, 1.0, 0.0])]);
        let (bars, _) = run_channel_walk(&spec, facts, true, operands, vec![4, 4, 4, 4, 16]);
        let found: Vec<_> = bars.iter().flat_map(|values| read_f32s(values)).collect();
        assert_eq!(found, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn a_frame_no_later_key_wins_is_one_rounding_of_its_key_however_many_turns_it_ages() {
        // Each channel's first key wins, no later one does, and its frame ages over every later token at its
        // own slow decay: the walk's last carry holds the origin key and exact integer age, whose aged frame
        // `fma(age, decay, origin)` matches float64 rounded once.
        let (len, channels) = (4096usize, 32usize);
        let spec = wkv_spec(TargetSm::Sm80, ReductionIoDType::F32, 1, len as u32, channels as u32, false);
        let facts = NvidiaTargetFacts::for_sm(spec.target_sm).unwrap();
        let turns = layout(&spec, facts).unwrap().turns as usize;
        assert!(turns > 1, "the walk ages its frames over several turns");
        let first: Vec<f32> = (0..channels).map(|c| 2.0 + 0.0625 * c as f32).collect();
        let decay: Vec<f32> = (0..channels).map(|c| -(0.0123 + 0.00071 * c as f32)).collect();
        let (mut key, mut value) = (vec![-1.0e4; len * channels], vec![0.0; len * channels]);
        key[..channels].copy_from_slice(&first);
        value[..channels].fill(1.0);
        let mut state = vec![0.0; CARRY.len() * channels];
        state[2 * channels..3 * channels].fill(f32::NEG_INFINITY);
        let operands = vec![
            f32_bytes(&key), f32_bytes(&value), f32_bytes(&decay), f32_bytes(&vec![0.0; channels]), f32_bytes(&state),
        ];
        let (out, _) =
            run_channel_walk(&spec, facts, false, operands, vec![4 * len * channels, 4 * CARRY.len() * channels, 4 * CARRY.len() * channels * turns]);
        let ended = read_f32s(&out[1]);
        for c in 0..channels {
            let origin = ended[2 * channels + c];
            let age = ended[3 * channels + c].to_bits();
            assert_eq!(origin, first[c], "channel {c} origin");
            assert_eq!(age, (len - 1) as u32, "channel {c} age");
            let frame = (age as f32).mul_add(decay[c], origin);
            let expected = (f64::from(first[c]) + (len - 1) as f64 * f64::from(decay[c])) as f32;
            assert_eq!(frame, expected, "channel {c} at decay {}", decay[c]);
        }
    }

    #[test]
    fn origin_cotangent_bypasses_ddecay_and_u32_age_stays_exact_past_f32_mantissa() {
        let spec = wkv_spec(TargetSm::Sm80, ReductionIoDType::F32, 1, 1, 1, false);
        let facts = NvidiaTargetFacts::for_sm(spec.target_sm).unwrap();
        // 1) Large entering age with unchanged origin: pure `dfinal[2] = 0.1f32` must route
        //    directly to `dstate[2]` with exact `0.0` decay gradient (zero FP32 cancellation).
        let decay = -(2.0f32.powi(-20));
        let state_large_age = [0.0f32, 1.0, 1.0, f32::from_bits(1_000_000)];
        let base_args = vec![f32_bytes(&[-2.0]), f32_bytes(&[0.5]), f32_bytes(&[decay]), f32_bytes(&[0.0])];
        let (fwd, _) = run_channel_walk(
            &spec, facts, false, [base_args.clone(), vec![f32_bytes(&state_large_age)]].concat(),
            vec![4, 16, 16],
        );
        let ended = read_f32s(&fwd[1]);
        assert_eq!(ended[2], 1.0);
        assert_eq!(ended[3].to_bits(), 1_000_001);
        let (bwd, _) = run_channel_walk(
            &spec, facts, true,
            [base_args, vec![fwd[2].clone(), f32_bytes(&[0.0]), f32_bytes(&[0.0, 0.0, 0.1, 0.0])]].concat(),
            vec![4, 4, 4, 4, 16],
        );
        assert_eq!(read_f32s(&bwd[0]), [0.0], "losing key takes no origin cotangent");
        assert_eq!(read_f32s(&bwd[2]), [0.0], "origin cotangent must produce exact zero ddecay");
        assert_eq!(read_f32s(&bwd[4]), [0.0, 0.0, 0.1, 0.0], "origin cotangent routes verbatim to dstate[2]");

        // 2) Two-token split past `2^24`: `age=2^24, origin=1, decay=-2^-24, keys=[-1, -2^-24]`.
        //    At token 2 the exact age is `2^24 + 2` (`aged = -2^-23 < -2^-24`), so key 2 wins;
        //    rounding `2^24 + 1` to f32 at the split would freeze age at `2^24` (`aged = 0`) and
        //    keep `origin = 1`. Lossless `u32` bits make the split match the 2-token walk identically.
        let spec2 = ChannelWalkSpec { seq_len: 2, ..spec };
        let decay24 = -(2.0f32.powi(-24));
        let k2 = -(2.0f32.powi(-24));
        let state24 = [0.0f32, 1.0, 1.0, f32::from_bits(1u32 << 24)];
        let (whole2, _) = run_channel_walk(
            &spec2, facts, false,
            vec![f32_bytes(&[-1.0, k2]), f32_bytes(&[0.0, 0.0]), f32_bytes(&[decay24]), f32_bytes(&[0.0]), f32_bytes(&state24)],
            vec![8, 16, 16 * layout(&spec2, facts).unwrap().turns as usize],
        );
        let (step1, _) = run_channel_walk(
            &spec, facts, false,
            vec![f32_bytes(&[-1.0]), f32_bytes(&[0.0]), f32_bytes(&[decay24]), f32_bytes(&[0.0]), f32_bytes(&state24)],
            vec![4, 16, 16],
        );
        assert_eq!(read_f32s(&step1[1])[3].to_bits(), (1u32 << 24) + 1);
        let (step2, _) = run_channel_walk(
            &spec, facts, false,
            vec![f32_bytes(&[k2]), f32_bytes(&[0.0]), f32_bytes(&[decay24]), f32_bytes(&[0.0]), step1[1].clone()],
            vec![4, 16, 16],
        );
        assert_eq!(read_f32s(&whole2[1])[2], k2, "whole walk picks key 2");
        assert_eq!(read_f32s(&whole2[1])[3].to_bits(), 0, "winning key resets age to 0");
        assert_eq!(read_f32s(&step2[1]), read_f32s(&whole2[1]), "split walk matches whole past 2^24");
    }

    #[test]
    fn a_replayed_turn_and_split_continuation_take_each_frame_and_key_as_uninterrupted_forward() {
        // A key that wins at a turn's second last token ages over the turn's boundary to within one rounding of
        // the next turn's first key: its forward's frame `fma(2, decay, 1.5)` keeps it, where a frame aged again
        // from the boundary's rounded one would tie that key and hand it the frame. Splitting the walk at that
        // turn boundary passes `[num, den, origin, age_bits]` forward and pulls back consistently with the
        // uninterrupted walk: outputs, final carry, `dv`, and `dstate` match bit-for-bit, pure final-origin
        // cotangent reaches only the earlier winning key, and combined `dk`/`dw`/`du` match within FP32 rounding.
        let channels = 32usize;
        let wide = wkv_spec(TargetSm::Sm80, ReductionIoDType::F32, 1, u32::MAX, channels as u32, false);
        let facts = NvidiaTargetFacts::for_sm(wide.target_sm).unwrap();
        let turn = layout(&wide, facts).unwrap().turn as usize;
        let (len, spec) = (turn + 1, ChannelWalkSpec { seq_len: turn as u32 + 1, ..wide });
        let turns = layout(&spec, facts).unwrap().turns as usize;
        let at = |t: usize| if t == turn - 2 { 1.5 } else if t == turn { f32::from_bits(0x3f8c_cccc) } else { 0.0 };
        let key: Vec<f32> = (0..len * channels).map(|i| at(i / channels)).collect();
        let val: Vec<f32> = (0..len * channels).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
        let decay = vec![-0.2f32; channels];
        let bonus = vec![0.125f32; channels];
        let mut state = vec![0.0; CARRY.len() * channels];
        state[2 * channels..3 * channels].fill(f32::NEG_INFINITY);
        let args = vec![f32_bytes(&key), f32_bytes(&val), f32_bytes(&decay), f32_bytes(&bonus)];
        let (out, _) = run_channel_walk(
            &spec, facts, false, [args.clone(), vec![f32_bytes(&state)]].concat(),
            vec![4 * len * channels, 4 * CARRY.len() * channels, 4 * CARRY.len() * channels * turns],
        );
        let ended = read_f32s(&out[1]);
        assert_eq!(ended[2 * channels..3 * channels], vec![1.5; channels], "origin stays the earlier winner");
        assert_eq!(ended[3 * channels..4 * channels], vec![f32::from_bits(2); channels], "age counts two tokens past the winner");

        // Pure final-origin cotangent: reaches only `key[turn - 2]` with zero decay gradient.
        let zeros = vec![0.0; len * channels];
        let mut dfinal_origin = vec![0.0; CARRY.len() * channels];
        dfinal_origin[2 * channels..3 * channels].fill(1.0);
        let (bars_origin, _) = run_channel_walk(
            &spec, facts, true,
            [args.clone(), vec![out[2].clone(), f32_bytes(&zeros), f32_bytes(&dfinal_origin)]].concat(),
            vec![4 * len * channels, 4 * len * channels, 4 * channels, 4 * channels, 4 * CARRY.len() * channels],
        );
        let expected_origin_dk: Vec<f32> = (0..len * channels).map(|i| if i / channels == turn - 2 { 1.0 } else { 0.0 }).collect();
        assert_eq!(read_f32s(&bars_origin[0]), expected_origin_dk);
        assert_eq!(read_f32s(&bars_origin[2]), vec![0.0; channels]);

        // Full cotangent (outputs + all carry components) comparing uninterrupted walk against
        // a two-call split at the exact `turn` boundary.
        let dy: Vec<f32> = (0..len * channels).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let mut dfinal = vec![0.0; CARRY.len() * channels];
        dfinal[..channels].fill(0.5);
        dfinal[channels..2 * channels].fill(-0.25);
        dfinal[2 * channels..3 * channels].fill(1.0);
        let (whole_bars, _) = run_channel_walk(
            &spec, facts, true,
            [args, vec![out[2].clone(), f32_bytes(&dy), f32_bytes(&dfinal)]].concat(),
            vec![4 * len * channels, 4 * len * channels, 4 * channels, 4 * channels, 4 * CARRY.len() * channels],
        );

        let spec1 = ChannelWalkSpec { seq_len: turn as u32, ..wide };
        let spec2 = ChannelWalkSpec { seq_len: 1, ..wide };
        let turns1 = layout(&spec1, facts).unwrap().turns as usize;
        let turns2 = layout(&spec2, facts).unwrap().turns as usize;
        let args1 = vec![
            f32_bytes(&key[..turn * channels]), f32_bytes(&val[..turn * channels]),
            f32_bytes(&decay), f32_bytes(&bonus),
        ];
        let args2 = vec![
            f32_bytes(&key[turn * channels..]), f32_bytes(&val[turn * channels..]),
            f32_bytes(&decay), f32_bytes(&bonus),
        ];
        let (out1, _) = run_channel_walk(
            &spec1, facts, false, [args1.clone(), vec![f32_bytes(&state)]].concat(),
            vec![4 * turn * channels, 4 * CARRY.len() * channels, 4 * CARRY.len() * channels * turns1],
        );
        let mid = read_f32s(&out1[1]);
        assert_eq!(mid[2 * channels..3 * channels], vec![1.5; channels]);
        assert_eq!(mid[3 * channels..4 * channels], vec![f32::from_bits(1); channels]);
        let (out2, _) = run_channel_walk(
            &spec2, facts, false, [args2.clone(), vec![out1[1].clone()]].concat(),
            vec![4 * channels, 4 * CARRY.len() * channels, 4 * CARRY.len() * channels * turns2],
        );
        assert_eq!([read_f32s(&out1[0]), read_f32s(&out2[0])].concat(), read_f32s(&out[0]));
        assert_eq!(read_f32s(&out2[1]), ended);

        let (bars2, _) = run_channel_walk(
            &spec2, facts, true,
            [args2, vec![out2[2].clone(), f32_bytes(&dy[turn * channels..]), f32_bytes(&dfinal)]].concat(),
            vec![4 * channels, 4 * channels, 4 * channels, 4 * channels, 4 * CARRY.len() * channels],
        );
        let (bars1, _) = run_channel_walk(
            &spec1, facts, true,
            [args1, vec![out1[2].clone(), f32_bytes(&dy[..turn * channels]), bars2[4].clone()]].concat(),
            vec![4 * turn * channels, 4 * turn * channels, 4 * channels, 4 * channels, 4 * CARRY.len() * channels],
        );
        let split_dk = [read_f32s(&bars1[0]), read_f32s(&bars2[0])].concat();
        let whole_dk = read_f32s(&whole_bars[0]);
        for (i, (got, want)) in split_dk.iter().zip(&whole_dk).enumerate() {
            assert!((got - want).abs() <= 1e-6, "split dk[{i}]: {got} vs {want}");
        }
        assert_eq!([read_f32s(&bars1[1]), read_f32s(&bars2[1])].concat(), read_f32s(&whole_bars[1]), "split dv");
        let split_dw: Vec<f32> = read_f32s(&bars1[2]).iter().zip(read_f32s(&bars2[2])).map(|(a, b)| a + b).collect();
        let split_du: Vec<f32> = read_f32s(&bars1[3]).iter().zip(read_f32s(&bars2[3])).map(|(a, b)| a + b).collect();
        for c in 0..channels {
            assert!((split_dw[c] - read_f32s(&whole_bars[2])[c]).abs() < 1e-5, "split dw[{c}]");
            assert!((split_du[c] - read_f32s(&whole_bars[3])[c]).abs() < 1e-5, "split du[{c}]");
        }
        assert_eq!(read_f32s(&bars1[4]), read_f32s(&whole_bars[4]), "split dstate");
    }

    #[test]
    fn normalized_replay_and_all_gradients_match_unscaled_weights_across_document_resets() {
        // A partial warp, several turns, a non-zero initial age on row 1, and a tail.
        // Differentiate an independent unscaled f64 scan including all four carry cells.
        let (rows, len, channels) = (2usize, 11usize, 3usize);
        let (n, rc) = (rows * len * channels, rows * channels);
        let spec = wkv_spec(TargetSm::Sm90a, ReductionIoDType::Bf16, rows as u32, len as u32, channels as u32, true);
        let facts = NvidiaTargetFacts::for_sm(spec.target_sm).unwrap();
        let layout = layout(&spec, facts).unwrap();
        let data = |size: usize, seed| -> Vec<f32> {
            (0..size).map(|i| (((i * 13 + seed) % 37) as f32 - 18.0) / 16.0).collect()
        };
        let (key, value, decay, bonus) = (data(n, 7), data(n, 5), vec![-0.173, -0.227, -0.291], data(channels, 19));
        let mut state = data(CARRY.len() * rc, 15);
        for (b, row) in state.chunks_exact_mut(CARRY.len() * channels).enumerate() {
            row[channels..2 * channels].fill(1.75);
            // Row 0 starts at age 0; row 1 starts at a non-zero continuation age so the
            // `+age_0 * dL/d(top_0)` decay boundary term is directly exercised.
            row[3 * channels..4 * channels].fill(f32::from_bits(if b == 0 { 0 } else { 3 }));
        }
        let (dy, dfinal) = (data(n, 11), data(CARRY.len() * rc, 17));
        let mut first = vec![0; rows * len];
        first[0] = 1;
        first[layout.turn as usize + 1] = 1;
        first[len + layout.turn as usize] = 1;
        let mut args = vec![bf16_bytes(&key), f32_bytes(&value), f32_bytes(&decay), f32_bytes(&bonus)];
        let (out, _) = run_channel_walk(
            &spec, facts, false,
            [args.clone(), vec![f32_bytes(&state), s32_bytes(&first)]].concat(),
            vec![4 * n, 4 * CARRY.len() * rc, 4 * CARRY.len() * rc * layout.turns as usize],
        );
        args.extend([out[2].clone(), s32_bytes(&first), f32_bytes(&dy), f32_bytes(&dfinal)]);
        let (bars, _) = run_channel_walk(
            &spec, facts, true, args,
            vec![2 * n, 4 * n, 4 * rc, 4 * rc, 4 * CARRY.len() * rc],
        );
        let mut xs = [key, value, decay.repeat(rows), bonus.repeat(rows), state]
            .map(|values| values.iter().copied().map(f64::from).collect::<Vec<_>>());
        let init_ages: Vec<u32> = (0..rows).map(|b| if b == 0 { 0 } else { 3 }).collect();
        let reference = |[k, v, w, u, initial]: &[Vec<f64>; 5]| {
            let mut y = vec![0.0; n];
            let mut end = initial.clone();
            let mut end_ages = vec![0u32; rc];
            for (b, &init_age) in init_ages.iter().enumerate() {
                for c in 0..channels {
                    let cell = b * channels + c;
                    let entry = b * CARRY.len() * channels + c;
                    let mut origin = initial[entry + 2 * channels];
                    let mut age = init_age;
                    let mut top = origin + f64::from(age) * w[cell];
                    let mut a = initial[entry] * top.exp();
                    let mut d = initial[entry + channels] * top.exp();
                    for (t, flag) in first.iter().enumerate().skip(b * len).take(len) {
                        if *flag != 0 {
                            (a, d, origin, age) = (0.0, 0.0, f64::NEG_INFINITY, 0);
                        }
                        let i = t * channels + c;
                        let own = (u[cell] + k[i]).exp();
                        y[i] = (a + own * v[i]) / (d + own);
                        a = w[cell].exp() * a + k[i].exp() * v[i];
                        d = w[cell].exp() * d + k[i].exp();
                        let next_age = age + 1;
                        let aged = origin + f64::from(next_age) * w[cell];
                        if k[i] >= aged {
                            origin = k[i];
                            age = 0;
                            top = k[i];
                        } else {
                            age = next_age;
                            top = aged;
                        }
                    }
                    end[entry] = a / top.exp();
                    end[entry + channels] = d / top.exp();
                    end[entry + 2 * channels] = origin;
                    end_ages[cell] = age;
                }
            }
            // Cell 3 (`age_bits`) is a discrete count; the differentiable loss reads `y` and `end[:, :3]`.
            let carry_loss: f64 = (0..rows)
                .flat_map(|b| (0..3 * channels).map(move |j| b * CARRY.len() * channels + j))
                .map(|idx| end[idx] * f64::from(dfinal[idx]))
                .sum();
            let loss: f64 = y.iter().zip(&dy).map(|(x, g)| x * f64::from(*g)).sum::<f64>() + carry_loss;
            (y, end, end_ages, loss)
        };
        let (y, end, end_ages, _) = reference(&xs);
        for (got, expected) in read_f32s(&out[0]).into_iter().zip(y) {
            assert!((f64::from(got) - expected).abs() < 2e-5, "{got} versus {expected}");
        }
        let final_got = read_f32s(&out[1]);
        for b in 0..rows {
            for c in 0..channels {
                let entry = b * CARRY.len() * channels + c;
                for j in 0..3 {
                    let got = final_got[entry + j * channels];
                    let expected = end[entry + j * channels];
                    assert!((f64::from(got) - expected).abs() < 2e-5, "{got} versus {expected}");
                }
                assert_eq!(final_got[entry + 3 * channels].to_bits(), end_ages[b * channels + c]);
            }
        }
        for (arg, bytes) in bars.iter().enumerate() {
            let gradients = if arg == 0 { read_bf16s(bytes) } else { read_f32s(bytes) };
            assert_eq!(gradients.len(), xs[arg].len());
            for (i, got) in gradients.into_iter().enumerate() {
                if arg == 4 && (i % (CARRY.len() * channels)) >= 3 * channels {
                    assert_eq!(got, 0.0, "dstate age cell must be zero at {i}");
                    continue;
                }
                let x = xs[arg][i];
                xs[arg][i] = x + 1e-5;
                let plus = reference(&xs).3;
                xs[arg][i] = x - 1e-5;
                let minus = reference(&xs).3;
                xs[arg][i] = x;
                let expected = (plus - minus) / 2e-5;
                let tol = if arg == 0 { 4e-3 * expected.abs() + 2e-5 } else { 2e-5 };
                assert!((f64::from(got) - expected).abs() < tol, "bar {arg}[{i}] {got} versus {expected}");
            }
        }
    }
}
