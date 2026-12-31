//! Stage 4 fused decode short-convolution ring step (`rime.short_conv_ring_step`, `sm_80`..`sm_120a`):
//! reads `K - 1` history slots directly from a banked `[L, B, slots, D]` ring, convolves `S` decode
//! tokens in registers (`(conv(x) + x) / scale`, static or per-head dynamic taps), and optionally
//! writes `x` into the ring in-place via `AliasRule` (zero XLA scatter, gather, or concat launches).

use rime_facts::TargetSm;

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ir::GeneratedKernel;
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::ratchet::Emitter;
use crate::codegen::recurrence::lanes::{
    LaneAbiBuilder, LaneLaunch, at, emit_lanes_load, emit_lanes_store, emit_mask_ptr,
    emit_token_ptr, lane_names, lane_registers, plan_lane_kernel,
};
use crate::codegen::recurrence::plan::{CUDA_MAX_GRID_YZ, RecurrencePlanError};
use crate::codegen::recurrence::{PlannedRecurrenceKernel, finalize_planned_recurrence_kernel};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::primitives::io_to_buffer_dtype;
use crate::codegen::tma::BufferDType;

/// Complete specification of a fused decode short-convolution ring step (`rime.short_conv_ring_step`).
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
    let align_dim = spec.channels.checked_div(spec.dynamic_heads).unwrap_or(spec.channels);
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
    let (io_mask, taps_mask, own_mask, s32_mask) = (
        dtype_bit(io_to_buffer_dtype(spec.io_dtype)),
        dtype_bit(io_to_buffer_dtype(spec.taps_dtype)),
        dtype_bit(io_to_buffer_dtype(spec.own_dtype)),
        dtype_bit(BufferDType::S32),
    );
    let (d_any, eq_b, eq_s, eq_l) = (
        DimConstraint::AnyPos,
        DimConstraint::EqArgDim { arg: 0, dim: 0 },
        DimConstraint::EqArgDim { arg: 0, dim: 1 },
        DimConstraint::EqArgDim { arg: 1, dim: 0 },
    );
    let (fixed_d, fixed_k, fixed_slots) = (
        DimConstraint::Fixed(spec.channels.into()),
        DimConstraint::Fixed(spec.kernel_size.into()),
        DimConstraint::Fixed(spec.slots.into()),
    );

    let mut abi = LaneAbiBuilder::default();
    abi.arg("p_x", FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [d_any, d_any, fixed_d, d_any, d_any], same_dtype_as_arg: None });
    abi.arg("p_ring", FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [d_any, eq_b, fixed_slots, fixed_d, d_any], same_dtype_as_arg: Some(0) });
    abi.arg("p_taps", FormalBufferSpec { dtype_mask: taps_mask, rank: Some(2), dims: [fixed_d, fixed_k, d_any, d_any, d_any], same_dtype_as_arg: None });
    abi.arg("p_before", FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [eq_b, d_any, d_any, d_any, d_any], same_dtype_as_arg: None });
    abi.arg("p_layer", FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [DimConstraint::Fixed(1), d_any, d_any, d_any, d_any], same_dtype_as_arg: None });
    if spec.has_places {
        abi.arg("p_places", FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, eq_s, d_any, d_any, d_any], same_dtype_as_arg: None });
    }
    if spec.has_valid {
        abi.arg("p_valid", FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, eq_s, d_any, d_any, d_any], same_dtype_as_arg: None });
    }
    if spec.dynamic_heads > 0 {
        let hk = spec.dynamic_heads.checked_mul(spec.kernel_size).ok_or(RecurrencePlanError::InvalidDimensions)?;
        abi.arg("p_own", FormalBufferSpec { dtype_mask: own_mask, rank: Some(3), dims: [eq_b, eq_s, DimConstraint::Fixed(hk.into()), d_any, d_any], same_dtype_as_arg: None });
    }
    abi.ret("p_out", FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, eq_s, fixed_d, d_any, d_any], same_dtype_as_arg: Some(0) });
    if spec.has_places {
        abi.ret("p_ring_out", FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [eq_l, eq_b, fixed_slots, fixed_d, d_any], same_dtype_as_arg: Some(0) });
        abi.allowed_aliases.push(AliasRule { arg_index: 1, ret_index: 1, required: true });
    }
    abi.scalar_u32("p_batch", ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    abi.scalar_u32("p_seq", ScalarParamRule::EqArgDim { arg: 0, dim: 1 });
    abi.scalar_u32("p_layers", ScalarParamRule::EqArgDim { arg: 1, dim: 0 });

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
    let (params, formal_abi) = abi.finish(
        threads,
        [
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(blocks),
            GridDimRule::Fixed(1),
        ],
        0,
    );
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
        "ld.global.u32 %r_layer, [%rd_layer];".into(),
        "setp.lt.u32 %p_lok, %r_layer, %r_L;".into(),
        "selp.u32 %r_layer, %r_layer, 0, %p_lok;".into(),
        "cvt.u64.u32 %rd_el, %r_b;".into(),
        "mad.lo.u64 %rd_ptr, %rd_el, 4, %rd_before;".into(),
        "ld.global.u32 %r_before, [%rd_ptr];".into(),
        "setp.lt.u32 %p_bnonneg, %r_before, 0x80000000;".into(),
        "mul.wide.u32 %rd_el, %r_layer, %r_B;".into(),
        "cvt.u64.u32 %rd_tmp, %r_b;".into(),
        "add.u64 %rd_el, %rd_el, %rd_tmp;".into(),
        format!("mul.lo.u64 %rd_ring_b, %rd_el, {slots};"),
    ]);

    // 1. Load static taps `[D, K]` once into thread registers.
    let vec_k_load = matches!(count, 2 | 4 | 8);
    for (v, tap_row) in taps.iter().enumerate() {
        if v == 0 {
            body.push(format!("mul.lo.u64 %rd_el, %rd_ch, {count};"));
        } else {
            body.push(format!("add.u64 %rd_tmp, %rd_ch, {v};"));
            body.push(format!("mul.lo.u64 %rd_el, %rd_tmp, {count};"));
        }
        if vec_k_load {
            body.push(format!("mad.lo.u64 %rd_ptr, %rd_el, {taps_eb}, %rd_taps;"));
            emit_lanes_load(&mut body, tap_row, spec.taps_dtype, "%p_in");
        } else {
            for t in 0..count as usize {
                body.push(format!("add.u64 %rd_tmp, %rd_el, {t};"));
                body.push(format!("mad.lo.u64 %rd_ptr, %rd_tmp, {taps_eb}, %rd_taps;"));
                emit_lanes_load(&mut body, &tap_row[t..=t], spec.taps_dtype, "%p_in");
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

    if let Some(head_ch) = channels.checked_div(spec.dynamic_heads) {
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
mod tests {
    use super::*;
    use crate::codegen::machine::launch::{
        ParamVal, bf16_bytes, f32_bytes, read_bf16s, run_ptx_grid_3d, s32_bytes,
    };

    #[test]
    fn short_conv_ring_step_static_inplace_and_dynamic_staged_match_float64() {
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
