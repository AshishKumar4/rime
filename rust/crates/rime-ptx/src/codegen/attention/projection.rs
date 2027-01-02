//! External tensor coordinates and gradient boundary expressions.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm};
use crate::codegen::ir::PtxType as PtxTy;
use rime_schedule::ir::{BufferId, MemorySpace, ScheduleOp};
use crate::codegen::inst::{EmitPtx, Imm, Operand, PtxStmt, ScalarOp, register};
use rime_schedule::tile_graph::{FragmentMap, ReduceKind, TileMask, TileOpAttachment, TileProjection};
use crate::codegen::cute::schedule::{
    PtxLaunchInterface, ScheduleLowerError, builder as tb,
    builder::{Effects, Site, FragmentSource, LaneLayout, lane_layout}, order::IndexSlots,
};
use crate::codegen::cute::copy::emit_tmem_row_at;
use crate::codegen::ir::{PtxRegDecl, PtxType};
use crate::codegen::tma::tma_atom_loop_registers;
use crate::codegen::attention::{self as attn, AttentionCodegenSpec, AttentionMask, PlannedAttentionKernel, attention_params, surface::{self, Side}};
use super::programs::PlannedTiledSchedule;
use super::bwd::{
    BwdSkipSmem, bwd_blackwell_f32_regs, bwd_tma_u64_regs, bwd_uses_fast_vis,
    causal_tile_view, emit_causal_view, emit_blackwell_tmem_grad_out, emit_build_tile_vis_mask,
    emit_bwd_col_vis, emit_bwd_dq_q_origin, emit_bwd_kv_grid_and_heads, emit_bwd_tma_params,
    emit_d_row_load, emit_d_rows_base, emit_dq_base, emit_gradient_bases, emit_gradient_row,
    emit_key_rope_pullback_rows, emit_kf_stats_stage_store, emit_normalize_lse,
    emit_pair_64q_comp_setup, emit_pair_heads, emit_pair_tmem_grad_out, emit_softcap_constants,
    emit_staged_grads_bar, emit_tile_count, emit_two_row_matrix_write_regs,
    kf_compute_f32_regs, can_causal_bwd_grid_remap, staged_grad_registers, writes_dq,
};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Outputs {
    pub value: Option<BufferId>,
    pub query: Option<BufferId>,
}

pub(super) fn tile(spec: &AttentionCodegenSpec) -> TileProjection {
    TileProjection {
        mask: match spec.walk_mask() {
            AttentionMask::Full => TileMask::Full,
            AttentionMask::Causal => TileMask::LowerTriangle,
            AttentionMask::SlidingWindow { window_size } => TileMask::LowerBand { width: window_size },
        },
        tile_rows: spec.block_q,
        packed: spec.packed_heads, group: spec.bwd_gqa_group(),
        walk_columns: spec.walks_keys(), max_tiles: spec.most_tiles(),
        uses_pdl: spec.uses_pdl, accurate: spec.surface.accurate, output_only: spec.surface.output_only,
        softcap: spec.softcap, exact_softcap: attn::exact_softcap(spec), residual: spec.keeps_tail(),
        fast_mask: bwd_uses_fast_vis(spec), sparse_mask: spec.surface.spans.is_some_and(|s| s.bits),
    }
}

pub(super) struct Surface<'a> {
    spec: &'a AttentionCodegenSpec,
    plan: &'a PlannedTiledSchedule,
}

impl<'a> Surface<'a> {
    pub(super) fn new(spec: &'a AttentionCodegenSpec, plan: &'a PlannedTiledSchedule) -> Self {
        Self { spec, plan }
    }

    pub(super) fn launch(&self, planned: &PlannedAttentionKernel) -> Result<PtxLaunchInterface, ScheduleLowerError> {
        let spec = self.spec;
        let pt = self.plan;
        let schedule = &pt.program.schedule;
        let placement = &pt.placement;
        let mut effects = Effects::default();
        let mut code = Vec::new();
        let mut bind = |site, body: &mut Vec<Line>, release| effects.bind(site, std::mem::take(body), release);
        let mut layouts = std::collections::BTreeSet::new();
        let mut lanes = std::collections::BTreeSet::new();
        let views = schedule.views.iter().map(|v| (v.id, v)).collect::<std::collections::BTreeMap<_, _>>();
        let dom = pt.program.op_attachments.values().find_map(|a| match a.unwrap_wrappers() {
            Some(TileOpAttachment::LoopDomain(d)) if d.runtime_bounded => Some(*d),
            _ => None,
        }).ok_or_else(|| ScheduleLowerError::Emit("no iteration projection".into()))?;
        let sparse = dom.sparse.is_some_and(|s| s.completion.is_none());
        let peer = pt.program.op_attachments.values().find_map(|a| match a.unwrap_wrappers() {
            Some(TileOpAttachment::Reduce(k)) => k.probability_store()?.peer,
            _ => None,
        }).and_then(|id| placement.smem.get(&id).copied());
        let scratch = pt.aux_smem_view.and_then(|id| placement.smem.get(&id).copied()).unwrap_or(0);
        emit_attention_prologue(&mut code, spec, (schedule.block[0], scratch, schedule.cta_group, placement.issuer));
        bind(Site::Grid, &mut code, None)?;
        if !dom.projection.walk_columns {
            super::bwd::emit_query_group(&mut code, spec, register("%r_bid_bh"), ("%r_bid_bh", "%r_q_head"));
            bind(Site::Group, &mut code, None)?;
        }
        if sparse {
            super::bwd::emit_query_group(&mut code, spec, imm(0), ("%r_bid_bh", "%r_q_head"));
            bind(Site::BatchOrigin, &mut code, None)?;
            surface::emit_span_bit_pointers(&mut code, spec);
            bind(Site::MaskAddress, &mut code, None)?;
        }
        let mut inside = false;
        for (i, op) in schedule.ops.iter().enumerate() {
            match op {
                ScheduleOp::LoopStart { .. } => inside = true,
                ScheduleOp::LoopEnd { .. } => inside = false,
                _ => {}
            }
            let role = op.role();
            let idx = schedule.roles.iter().position(|r| r.id == role)
                .ok_or_else(|| ScheduleLowerError::Emit(format!("unknown role {role}")))?;
            if let Some(layout) = lane_layout(&pt.program, i, &views, inside)
                && lanes.insert((role, layout))
            {
                let first = schedule.roles[..idx].iter().map(|r| r.threads).sum();
                self.lanes(&mut code, layout, first, peer, sparse);
                layouts.insert(layout);
                bind(Site::Lanes { role, layout }, &mut code, None)?;
            }
            match (op, pt.program.op_attachment(i)) {
                (ScheduleOp::Reduce { src, axis: 1, .. }, Some(TileOpAttachment::Reduce(ReduceKind::SoftmaxPullback { .. }))) => {
                    surface::emit_span_bits(&mut code, spec, "0", "%r_kv_base", None);
                    emit_build_tile_vis_mask(&mut code, spec, BwdSkipSmem::of(spec, IndexSlots::at(scratch).slots_off, 128), &format!("TDQ_{i}"));
                    bind(Site::RowMask(i), &mut code, None)?;
                    for column in 0..views[src].shape[1] as u32 {
                        let reg = format!("%f_s{}", column % 32);
                        let pred = emit_bwd_col_vis(&mut code, spec, column, &reg);
                        code.emit(PtxStmt::scalar(ScalarOp::SelpF32, &reg, [
                            register(&reg), Operand::Imm(Imm::F32(0)), register(pred),
                        ]));
                        bind(Site::Column { op: i, column }, &mut code, None)?;
                    }
                }
                (ScheduleOp::AsyncCopy { .. }, Some(TileOpAttachment::FragmentCopy {
                    map: FragmentMap::InterleaveRows { offset }, ..
                })) => {
                    let row = if *offset == 0 { "%r_q" } else { "%r_q_half" };
                    emit_kf_stats_stage_store(&mut code, spec, (row, "%r_bid_bh"), &format!("P64ST_{i}"));
                    bind(Site::Interleave(i), &mut code, None)?;
                }
                (ScheduleOp::AsyncCopy { src, dst, .. }, Some(TileOpAttachment::FragmentCopy { .. }))
                    if views[dst].space == MemorySpace::Gmem =>
                {
                    let source = match views[src].space {
                        MemorySpace::Smem => FragmentSource::Shared { barrier: idx + 1, threads: schedule.roles[idx].threads },
                        MemorySpace::Reg => FragmentSource::Registers(*src),
                        MemorySpace::Tmem => FragmentSource::Tensor {
                            column: *placement.tmem.get(&i).ok_or_else(|| ScheduleLowerError::Emit(format!("unplaced drain {i}")))?,
                            group: schedule.cta_group, depth: Some(0),
                        },
                        _ => continue,
                    };
                    let release = self.store(&mut code, *dst, source, i);
                    bind(Site::Store { op: i, view: *dst, source }, &mut code, release)?;
                }
                _ => {}
            }
        }
        self.registers(&mut effects.registers, &layouts.into_iter().collect::<Vec<_>>(), sparse);
        if spec.packed_heads > 1 && spec.bwd_gqa_splits() > 1 {
            effects.registers.push(PtxRegDecl::named(PtxType::U32, &["%r_part"]));
        }
        Ok(PtxLaunchInterface {
            params: attention_params(spec, planned.uses_tma, pt.tma_boxes[4].is_some()),
            formal_abi: planned.formal_abi.clone(),
            samples: planned.samples.clone(),
            view_bindings: pt.view_bindings.clone(),
            smem_symbol: Some("smem_buf"),
            minnctapersm: pt.minnctapersm,
            aux_smem_view: pt.aux_smem_view,
            effects,
        })
    }

    fn lanes(&self, body: &mut Vec<Line>, layout: LaneLayout, first: u32, peer: Option<u32>, sparse: bool) {
        let spec = self.spec;
        match layout {
            LaneLayout::Row => emit_dq_compute_role_setup(body, spec, first),
            LaneLayout::PairedColumns => emit_pair_comp_role_setup(body, spec, peer, sparse),
            LaneLayout::PairedRows => emit_pair_dq_role_setup(body, spec),
            LaneLayout::Columns => emit_128_comp_role_setup(body, spec),
            LaneLayout::RegisterPairs { split } => emit_hopper_fa3_role_setup(body, spec, first, split),
            LaneLayout::Interleaved => {
                tb::emit_load_global_ptr(body, "%rd_lse_base", "ptr_lse");
                if spec.keeps_tail() {
                    tb::emit_load_global_ptr(body, "%rd_lse_tail", "ptr_lse_tail");
                }
                emit_d_rows_base(body, spec);
            }
        }
    }

    fn registers(&self, regs: &mut Vec<PtxRegDecl>, layouts: &[LaneLayout], sparse: bool) {
        let paired = layouts.contains(&LaneLayout::PairedColumns);
        let regs_pair = layouts.iter().any(|l| matches!(l, LaneLayout::RegisterPairs { .. }));
        append_attention_registers(regs, self.spec, layouts.contains(&LaneLayout::Row),
            layouts.contains(&LaneLayout::Columns) || regs_pair || paired, regs_pair, paired, sparse);
    }

    fn store(&self, body: &mut Vec<Line>, dst: BufferId, src: FragmentSource, op_idx: usize) -> Option<usize> {
        let spec = self.spec;
        let is_v = self.plan.bindings.value == Some(dst);
        match src {
            FragmentSource::Shared { barrier, threads } => {
                emit_dq_base(body, spec);
                body.emit(Line::instruction(Typed::BarSync { id: barrier as u32, threads: Some(threads), aligned: false }));
                emit_staged_grads_bar(body, spec, Side::Query, ("%rd_dq_base", "%r_q", "%r_bid_bh", "%r_q_head"), spec.block_q, threads, true);
            }
            FragmentSource::Tensor { column: src_col, .. } if self.plan.bindings.query == Some(dst) => {
                emit_tmem_row_at(body, "%r_tmem_dq_row", src_col, false);
                body.emit_all([
                    Line::scalar(Alu::MadLoU32, "%r_q_tok", [vreg_op("%r_rank"), imm(64), vreg_op("%r_q")]),
                    Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q_tok"), vreg_op("%r_local_row")]),
                    Line::scalar(Alu::SetpLtU32, "%p_in_q", [vreg_op("%r_q_tok"), vreg_op("%r_seq_q")]),
                ]);
                let drained = emit_pair_tmem_grad_out(
                    body, spec, Side::Query, ("%r_tmem_dq_row", "%rd_ptr", "%rd_dq_base"),
                    (("%r_q_tok", "%r_seq_q"), ("%r_bid_bh", "%r_q_head")), (spec.head_dim, 16),
                    (&format!("DQ_WS_{op_idx}"), (None, "%p_in_q"), true),
                );
                return Some(drained);
            }
            FragmentSource::Tensor { column: src_col, group: cta_group, depth: loop_depth_for_acc } => {
                let atomic_dkv = spec.bwd_gqa_splits() > 1;
                let skip_wg1 = format!("L_DKV_WG1_SKIP_{op_idx}");
                if cta_group == 2 {
                    body.emit(match loop_depth_for_acc {
                        Some(d) => Line::scalar(Alu::SetpNeU64, "%p_acc_kv", [vreg_op(&format!("%rd_lp{d}")), imm(0)]),
                        None => Line::scalar(Alu::SetpGtU32, "%p_acc_kv", [vreg_op("%r_tiles"), imm(0)]),
                    });
                } else {
                    body.emit_all([
                        Line::guarded("%p_is_wg1", false, Typed::Bra { target: skip_wg1.to_string() }),
                        Line::scalar(Alu::SetpGtU32, "%p_acc_kv", [vreg_op("%r_tiles"), imm(0)]),
                    ]);
                }
                emit_gradient_bases(body, spec);
                if atomic_dkv {
                    body.emit(Line::scalar(Alu::AndPred, "%p_in_kv", [vreg_op("%p_in_kv"), vreg_op("%p_acc_kv")]));
                }
                let tag_pfx = if cta_group == 2 { "P2" } else { "B128" };
                let (row_reg, ptr_reg, base_reg, dim, tag) = if is_v {
                    ("%r_tmem_dv_row", "%rd_dv_ptr", "%rd_dv_base", spec.value_dim, format!("{tag_pfx}_DV_{op_idx}"))
                } else {
                    ("%r_tmem_dk_row", "%rd_dk_ptr", "%rd_dk_base", spec.head_dim, format!("{tag_pfx}_DK_{op_idx}"))
                };
                emit_tmem_row_at(body, row_reg, src_col, false);
                if cta_group == 2 {
                    let drained = emit_pair_tmem_grad_out(
                        body, spec, Side::Key, (row_reg, ptr_reg, base_reg),
                        (("%r_kv_tok", "%r_seq_kv"), ("%r_bid_kv", "%r_kv_head")), (dim, 32),
                        (&tag, (Some("%p_acc_kv"), "%p_in_kv"), atomic_dkv),
                    );
                    if !is_v {
                        if spec.surface.rope_pullback.is_some_and(|back| back.key) && !atomic_dkv {
                            body.emit_all([
                                Line::scalar(Alu::AndB32, "%r_step_a", [vreg_op("%r_tid"), imm(63)]),
                                Line::scalar(Alu::SubU32, "%r_kv_local_base", [vreg_op("%r_kv_tok"), vreg_op("%r_step_a")]),
                            ]);
                        }
                        emit_key_rope_pullback_rows(body, spec, !atomic_dkv, 64, "%r_kv_local_base", &tag);
                    }
                    return Some(drained);
                } else {
                    let drained = emit_blackwell_tmem_grad_out(
                        body, spec, Side::Key, (row_reg, ptr_reg, base_reg), ("%r_kv_tok", "%r_seq_kv"),
                        ("%r_bid_kv", "%r_kv_head"), dim, &tag, 32, [("%f_s", 0), ("%f_s", 32)],
                        Some("%p_acc_kv"), "%p_in_kv", atomic_dkv, false, None,
                    );
                    // Non-owners must join the release as soon as the final load retires.
                    body.insert(drained, Line::Label(skip_wg1.clone()));
                    body.insert(drained + 1, Line::guarded("%p_is_wg1", false, Typed::Bra { target: format!("{skip_wg1}_DONE") }));
                    body.emit(Line::Label(format!("{skip_wg1}_DONE")));
                    return Some(drained + 1);
                }
            }
            FragmentSource::Registers(id) => {
                let src_bank = format!("%f_rv{id}_");
                let atomic_dkv = spec.bwd_gqa_splits() > 1;
                let skip_zero = format!("L_HDKV_Z_{op_idx}");
                if atomic_dkv {
                    body.emit_all([
                        Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_tiles"), imm(0)]),
                        Line::guarded("%p_done", false, Typed::Bra { target: skip_zero.to_string() }),
                    ]);
                }
                emit_gradient_bases(body, spec);
                let (base_reg, dim, tag) = if is_v {
                    ("%rd_dv_base", spec.value_dim, format!("HFA3_DV_{op_idx}"))
                } else {
                    ("%rd_dk_base", spec.head_dim, format!("HFA3_DK_{op_idx}"))
                };
                let columns = if spec.block_kv == 64 { dim / 2 } else { dim };
                if columns < dim {
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_wg_idx"), imm((columns * 4) as u64)]));
                    body.emit(Line::scalar(Alu::AddU64, base_reg, [vreg_op(base_reg), vreg_op("%rd_off")]));
                }
                emit_two_row_matrix_write_regs(
                    body, spec, Side::Key, (dim, 0, columns / 8), base_reg, ("%r_bid_kv", "%r_kv_head"),
                    ("%r_seq_kv", "%r_kv_tok0"), |i| format!("{src_bank}{i}"), atomic_dkv, &tag,
                );
                if atomic_dkv {
                    body.emit(Line::Label(skip_zero.to_string()));
                }
            }

        }
        None
    }
}

pub(super) fn scratch_bytes(spec: &AttentionCodegenSpec, threads: u32) -> u32 {
        let skip = BwdSkipSmem::of(spec, 16, threads);
        let slots_end = 16u32.saturating_add(8 * (threads / 32));
        let needs_key_ids = spec.surface.spans.is_some_and(|s| s.ids) && bwd_uses_fast_vis(spec);
        let end = if needs_key_ids {
            skip.key_ids_off.saturating_add(4u32.saturating_mul(spec.block_kv))
        } else {
            slots_end
        };
        crate::codegen::ir::align_up(end.max(32), 16)
    }

fn emit_output_only_setup<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec) {
    if spec.surface.output_only {
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_kv_le1", [vreg_op("%r_seq_kv"), imm(1)]));
        if let AttentionMask::SlidingWindow { window_size } = spec.walk_mask()
            && window_size >= 2
        {
            body.emit(Line::scalar(Alu::AddU32, "%r_sg_cut", [vreg_op("%r_seq_kv"), imm((window_size - 1) as u64)]));
        }
    }
}

/// Emits the CTA-uniform attention prologue right after `BarrierInit` + `TmemAlloc` and BEFORE
/// `setmaxnreg` warpgroup dispatch.
fn emit_attention_prologue<B: crate::codegen::inst::EmitPtx>(
    body: &mut B,
    spec: &AttentionCodegenSpec,
    (threads, aux_off, cta_group, mma_tid): (u32, u32, u8, u32),
) {
    let aux = IndexSlots::at(aux_off);
    body.emit_all([
        Line::scalar(Alu::MovU32, "%r_smem32", [vreg_op("%r_smem")]),
        Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]),
        Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]),
        Line::scalar(Alu::SetpEqU32, "%p_l0", [vreg_op("%r_lane"), imm(0)]),
    ]);
    match spec.direction {
        attn::AttentionDirection::BackwardDq => {
            let dq_causal_remap = causal_tile_view(spec);
            if dq_causal_remap {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_seq_kv".into()], addr: ins::Addr { base: ins::Operand::Symbol("seq_kv".into()), offset: 0 } }));
                emit_causal_view(body, spec, 1, true);
                body.emit(Line::scalar(Alu::MulLoU32, "%r_q", [vreg_op("%r_q"), imm(spec.tile_tokens().into())]));
            } else {
                emit_bwd_dq_q_origin(body, spec);
            }
            emit_bwd_tma_params(body);
            if dq_causal_remap {
                surface::emit_query_heads_on(body, spec, vreg_op("%r_cg_y"), vreg_op("%r_cg_z"));
            } else {
                surface::emit_query_heads(body, spec);
            }
            surface::emit_surface_setup(body, spec);
            emit_tile_count(body, spec, threads, aux.slots_off);
        }
        attn::AttentionDirection::BackwardDkvDq => {
            let causal_remap = can_causal_bwd_grid_remap(spec);
            if cta_group == 2 {
                emit_pair_heads(body, spec, causal_remap, mma_tid, writes_dq(spec), !writes_dq(spec));
                // The CTA narrows its query range before splitting into roles.
                // Its bound pointers must already identify this batch here.
                surface::emit_span_bound_pointers(body, spec);
            } else {
                tb::emit_load_u32_params(body, &[("%r_seq_q", "seq_q"), ("%r_seq_kv", "seq_kv")]);
                emit_bwd_kv_grid_and_heads(body, spec, causal_remap, spec.block_kv);
            }
            emit_tile_count(body, spec, threads, aux.slots_off);
        }
        attn::AttentionDirection::Forward => {}
    }
}

fn emit_pair_comp_role_setup<B: crate::codegen::inst::EmitPtx>(
    body: &mut B,
    spec: &AttentionCodegenSpec,
    ds_dq_off: Option<u32>,
    pk_sparse_bits: bool,
) {
    emit_pair_64q_comp_setup(body, spec);
    body.emit(Line::scalar(Alu::ShrU32, "%r_wg_idx", [vreg_op("%r_warp"), imm(2)]));
    if let Some(off) = ds_dq_off {
        body.emit_all([
            Line::scalar(Alu::MadLoU32, "%r_ds_dq_local", [vreg_op("%r_rank"), imm(8192), vreg_op("%r_smem")]),
            Line::scalar(Alu::AddU32, "%r_ds_dq_local", [vreg_op("%r_ds_dq_local"), imm(off as u64)]),
            Line::scalar(Alu::CvtU64U32, "%rd_ds_dq_peer", [vreg_op("%r_ds_dq_local")]),
            Line::instruction(Typed::MapaCluster { dst: "%rd_ds_dq_peer".into(), addr: vreg_op("%rd_ds_dq_peer"), cta: vreg_op("%r_peer"), bits64: true }),
        ]);
    }
    body.emit_all([
        Line::scalar(Alu::MadLoU32, "%r_kv_local_base", [vreg_op("%r_rank"), imm(64), vreg_op("%r_kv_base")]),
        Line::scalar(Alu::AddU32, "%r_kv_tok", [vreg_op("%r_kv_local_base"), vreg_op("%r_local_row")]),
        Line::scalar(Alu::SetpLtU32, "%p_in_kv", [vreg_op("%r_kv_tok"), vreg_op("%r_seq_kv")]),
        Line::scalar(Alu::ShlB32, "%r_tmem_row", [vreg_op("%r_wq"), imm(21)]),
    ]);
    if pk_sparse_bits {
        body.emit_all([
            Line::scalar(Alu::ShrU32, "%r_kv_woff", [vreg_op("%r_local_row"), imm(5)]),
            Line::scalar(Alu::ShlB32, "%r_kv_woff", [vreg_op("%r_kv_woff"), imm(2)]),
            Line::scalar(Alu::AndB32, "%r_vm_t", [vreg_op("%r_local_row"), imm(31)]),
            Line::scalar(Alu::ShlB32, "%r_kv_bit", [imm(1), vreg_op("%r_vm_t")]),
        ]);
    }
}

fn emit_pair_dq_role_setup<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec) {
    body.emit(Line::scalar(Alu::ShlB32, "%r_tmem_row", [vreg_op("%r_wq"), imm(21)]));
    emit_dq_base(body, spec);
}

fn emit_log_scales(body: &mut impl EmitPtx) {
    body.emit_all([
        Line::instruction(Typed::Load {
            space: ins::Space::Param, ty: PtxTy::F32, dst: vec!["%f_scale".into()],
            addr: ins::Addr { base: Operand::Symbol("scale_log2e".into()), offset: 0 },
        }),
        Line::scalar(Alu::MulF32, "%f_scale_ln", [register("%f_scale"), Operand::Imm(Imm::F32(std::f32::consts::LN_2.to_bits()))]),
    ]);
}

fn emit_dq_compute_role_setup<B: crate::codegen::inst::EmitPtx>(
    body: &mut B,
    spec: &AttentionCodegenSpec,
    span_start: u32,
) {
    body.emit(if span_start == 0 {
        Line::scalar(Alu::MovU32, "%r_local_q", [vreg_op("%r_tid")])
    } else {
        Line::scalar(Alu::SubU32, "%r_local_q", [vreg_op("%r_tid"), imm(span_start.into())])
    });
    body.emit_all([
        Line::scalar(Alu::AndB32, "%r_wq", [vreg_op("%r_warp"), imm(3)]),
        Line::scalar(Alu::ShlB32, "%r_tmem_row", [vreg_op("%r_wq"), imm(21)]),
        Line::scalar(Alu::SetpEqU32, "%p_active_q", [vreg_op("%r_tid"), vreg_op("%r_tid")]),
    ]);
    emit_d_rows_base(body, spec);
    emit_dq_query_row_stats_load(body, spec, "L_TDQ_ROW_LD");
    emit_normalize_lse(body, "%f_lse", "%p_m2");
    emit_gradient_row(body, spec, "0", "%r_q_tok", "TDQ");
    emit_log_scales(body);
    if spec.surface.output_only {
        match spec.walk_mask() {
            AttentionMask::Full => body.emit(Line::scalar(Alu::SetpLeU32, "%p_m2", [vreg_op("%r_seq_kv"), imm(1)])),
            AttentionMask::Causal => body.emit_all([
                Line::scalar(Alu::SetpLeU32, "%p_m2", [vreg_op("%r_seq_kv"), imm(1)]),
                Line::scalar(Alu::SetpEqU32, "%p_mask", [vreg_op("%r_q_tok"), imm(0)]),
                Line::scalar(Alu::OrPred, "%p_m2", [vreg_op("%p_m2"), vreg_op("%p_mask")]),
            ]),
            AttentionMask::SlidingWindow { window_size: 1 } => {
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_m2", [vreg_op("%r_tid"), vreg_op("%r_tid")]));
            }
            AttentionMask::SlidingWindow { window_size } => body.emit_all([
                Line::scalar(Alu::SetpLeU32, "%p_m2", [vreg_op("%r_seq_kv"), imm(1)]),
                Line::scalar(Alu::SetpEqU32, "%p_mask", [vreg_op("%r_q_tok"), imm(0)]),
                Line::scalar(Alu::OrPred, "%p_m2", [vreg_op("%p_m2"), vreg_op("%p_mask")]),
                Line::scalar(Alu::AddU32, "%r_step_a", [vreg_op("%r_seq_kv"), imm((window_size - 1) as u64)]),
                Line::scalar(Alu::SetpGeU32, "%p_mask", [vreg_op("%r_q_tok"), vreg_op("%r_step_a")]),
                Line::scalar(Alu::OrPred, "%p_m2", [vreg_op("%p_m2"), vreg_op("%p_mask")]),
            ]),
        }
        body.emit(Line::scalar(Alu::SelpF32, "%f_scale_ln", [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%f_scale_ln"), vreg_op("%p_m2")]));
    }
    body.emit_all([
        Line::scalar(Alu::NegF32, "%f_neg_lse", [vreg_op("%f_lse")]),
        Line::instruction(Typed::Pack { wide: true, dst: "%rd_dq_sc2".into(), srcs: vec!["%f_scale".into(), "%f_scale".into()] }),
        Line::instruction(Typed::Pack { wide: true, dst: "%rd_dq_nlse2".into(), srcs: vec!["%f_neg_lse".into(), "%f_neg_lse".into()] }),
        Line::scalar(Alu::NegF32, "%f_go_x", [vreg_op("%f_drow")]),
        Line::instruction(Typed::Pack { wide: true, dst: "%rd_dq_nd2".into(), srcs: vec!["%f_go_x".into(), "%f_go_x".into()] }),
        Line::instruction(Typed::Pack { wide: true, dst: "%rd_dq_scln2".into(), srcs: vec!["%f_scale_ln".into(), "%f_scale_ln".into()] }),
    ]);
    if spec.keeps_tail() {
        body.emit_all([
            Line::scalar(Alu::NegF32, "%f_go_x", [vreg_op("%f_lse_tail0")]),
            Line::instruction(Typed::Pack { wide: true, dst: "%rd_dq_nlt2".into(), srcs: vec!["%f_go_x".into(), "%f_go_x".into()] }),
        ]);
    }
}

fn emit_128_comp_role_setup<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec) {
    body.emit_all([
        Line::scalar(Alu::AndB32, "%r_sm_tid", [vreg_op("%r_tid"), imm(127)]),
        Line::scalar(Alu::AndB32, "%r_wq", [vreg_op("%r_warp"), imm(3)]),
        Line::scalar(Alu::SetpGeU32, "%p_is_wg1", [vreg_op("%r_warp"), imm(4)]),
        Line::scalar(Alu::SelpU32, "%r_wg_q_off", [imm(64), imm(0), vreg_op("%p_is_wg1")]),
        Line::scalar(Alu::ShlB32, "%r_tmem_row", [vreg_op("%r_wq"), imm(21)]),
        Line::scalar(Alu::AddU32, "%r_kv_tok", [vreg_op("%r_kv_base"), vreg_op("%r_sm_tid")]),
        Line::scalar(Alu::SetpLtU32, "%p_in_kv", [vreg_op("%r_kv_tok"), vreg_op("%r_seq_kv")]),
    ]);
    emit_log_scales(body);
    body.emit_all([
        Line::instruction(Typed::Pack { wide: true, dst: "%rd_scale2".into(), srcs: vec!["%f_scale".into(), "%f_scale".into()] }),
        Line::instruction(Typed::Pack { wide: true, dst: "%rd_scale_ln2".into(), srcs: vec!["%f_scale_ln".into(), "%f_scale_ln".into()] }),
    ]);
    emit_softcap_constants(body, spec);
    emit_output_only_setup(body, spec);
}

fn emit_hopper_fa3_role_setup<B: crate::codegen::inst::EmitPtx>(
    body: &mut B,
    spec: &AttentionCodegenSpec,
    span_start: u32,
    split_columns: bool,
) {
    if span_start == 0 {
        body.emit(Line::scalar(Alu::ShrU32, "%r_wg_idx", [vreg_op("%r_tid"), imm(7)]));
    } else {
        body.emit_all([
            Line::scalar(Alu::SubU32, "%r_step_a", [vreg_op("%r_tid"), imm(span_start as u64)]),
            Line::scalar(Alu::ShrU32, "%r_wg_idx", [vreg_op("%r_step_a"), imm(7)]),
        ]);
    }
    body.emit_all([
        Line::scalar(Alu::AndB32, "%r_h_wrow", [register("%r_warp"), imm(3)]),
        Line::scalar(Alu::ShrU32, "%r_group", [register("%r_lane"), imm(2)]),
        Line::scalar(Alu::AndB32, "%r_col_lane", [register("%r_lane"), imm(3)]),
        Line::scalar(Alu::MadLoU32, "%r_local_k", [register("%r_h_wrow"), imm(16), register("%r_group")]),
    ]);
    let partition = |extent, dst, src| if !split_columns && extent == 128 {
        Line::scalar(Alu::MadLoU32, dst, [register("%r_wg_idx"), imm(64), register(src)])
    } else {
        Line::scalar(Alu::MovU32, dst, [register(src)])
    };
    body.emit_all([
        partition(spec.block_kv, "%r_kv_wg_base", "%r_kv_base"),
        Line::scalar(Alu::AddU32, "%r_kv_tok0", [register("%r_kv_wg_base"), register("%r_local_k")]),
        Line::scalar(Alu::AddU32, "%r_kv_tok1", [register("%r_kv_tok0"), imm(8)]),
        partition(spec.block_q, "%r_local_q", "%r_local_k"),
    ]);
    emit_log_scales(body);
    body.emit(Line::scalar(Alu::ShlB32, "%r_q_col_off", [register("%r_col_lane"), imm(3)]));
    if split_columns {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_q_col_off", [vreg_op("%r_wg_idx"), imm((spec.block_q * 2) as u64), vreg_op("%r_q_col_off")]));
    }
    emit_output_only_setup(body, spec);
}

pub(super) fn emit_dq_query_row_stats_load<B: crate::codegen::inst::EmitPtx>(body: &mut B, spec: &AttentionCodegenSpec, done_lbl: &str) {
    let qrow_dq = if spec.packed_heads > 1 {
        body.emit(Line::scalar(Alu::MovU32, "%r_q_row_base", [vreg_op("%r_q")]));
        surface::emit_query_row(body, spec, "0", "%r_local_q")
    } else {
        body.emit(Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q"), vreg_op("%r_local_q")]));
        surface::query_row(spec, "0")
    };
    body.emit_all([
        Line::scalar(Alu::SetpLtU32, "%p_in_q", [vreg_op("%r_q_tok"), vreg_op("%r_seq_q")]),
        Line::scalar(Alu::AndPred, "%p_load_q", [vreg_op("%p_active_q"), vreg_op("%p_in_q")]),
        Line::scalar(Alu::MovF32, "%f_lse", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
        Line::scalar(Alu::MovF32, "%f_drow", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
    ]);
    surface::emit_lse_tail_zero(body, spec, "0");
    body.emit(Line::guarded("%p_load_q", true, Typed::Bra { target: done_lbl.to_string() }));
    surface::emit_stats_row_offset(body, (&qrow_dq.bh, &qrow_dq.tok), "%rd_tmp");
    body.emit_all([
        Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_lse_base"), vreg_op("%rd_off")]),
        Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_lse".into()], addr: ins::Addr::from("%rd_ptr") }),
    ]);
    emit_d_row_load(body, spec, "%f_drow");
    surface::emit_lse_tail_load(body, spec, "0");
    body.emit(Line::Label(done_lbl.to_string()));
}

fn append_attention_registers(
    reg_decls: &mut Vec<PtxRegDecl>,
    spec: &AttentionCodegenSpec,
    uses_dq_bwd: bool,
    uses_128_bwd: bool,
    uses_hopper_bwd: bool,
    uses_pair_bwd: bool,
    uses_pk_sparse: bool,
) {
    let causal_remap = if uses_128_bwd || uses_hopper_bwd || uses_pair_bwd {
        can_causal_bwd_grid_remap(spec)
    } else {
        spec.direction == attn::AttentionDirection::BackwardDq
            && causal_tile_view(spec)
    };
    let row_tags: &[&str] = if uses_pair_bwd { &["0", "1"] } else if uses_128_bwd || uses_hopper_bwd { &[] } else { &["0"] };
    reg_decls.extend(surface::surface_registers(spec, row_tags));
    reg_decls.extend(tma_atom_loop_registers());
    reg_decls.extend(surface::causal_grid_remap_registers(causal_remap));

    let any_kf = uses_pair_bwd || uses_hopper_bwd || uses_128_bwd;
    let mut preds = vec!["%p_l0", "%p_in_q", "%p_mask", "%p_m2"];
    let mut u32s = vec![
        "%r_warp", "%r_lane", "%r_smem32", "%r_seq_q", "%r_seq_kv", "%r_bid_kv", "%r_bid_bh",
        "%r_kv_base", "%r_q", "%r_q0", "%r_q_end", "%r_q_lim", "%r_q_tiles", "%r_q_tok",
        "%r_tiles", "%r_kidx", "%r_step_a", "%r_step_b", "%r_p_off",
    ];
    if any_kf {
        preds.push("%p_cyc");
        u32s.extend(["%r_bid_kv_blk", "%r_cyc_off", "%r_cyc_tmp", "%r_st_addr"]);
        if spec.surface.output_only {
            preds.push("%p_kv_le1");
            if matches!(spec.walk_mask(), AttentionMask::SlidingWindow { window_size } if window_size >= 2) {
                u32s.push("%r_sg_cut");
            }
        }
    }
    if uses_pair_bwd || (uses_128_bwd && !uses_hopper_bwd) || uses_dq_bwd {
        preds.push("%p_vm");
        u32s.extend([
            "%r_wq", "%r_swz", "%r_tmem_row", "%r_tmem_s_row", "%r_tmem_dp_row", "%r_tmem_col",
            "%r_vm_lo", "%r_vm_hi", "%r_vm_t", "%r_vm0", "%r_vm1",
        ]);
    }
    if uses_pair_bwd || (uses_128_bwd && !uses_hopper_bwd) {
        preds.extend(["%p_acc_kv", "%p_in_kv", "%p_zero_more"]);
        if spec.surface.output_only {
            preds.push("%p_any_sg");
        }
        u32s.extend(["%r_kv_tok", "%r_row_swz", "%r_tmem_dk_row", "%r_tmem_dv_row", "%r_zero_left"]);
    }
    if uses_pair_bwd {
        preds.extend(["%p_leader", "%p_mma", "%p_same_cta", "%p_peer_cta"]);
        if uses_pk_sparse {
            preds.extend(["%p_has_next", "%p_bt_ok"]);
        }
        u32s.extend([
            "%r_wg_idx", "%r_local_row", "%r_half", "%r_ctarank", "%r_rank", "%r_peer", "%r_turn",
            "%r_p_st_base", "%r_ds_st_base", "%r_ds_dq_local", "%r_k_col_base", "%r_tma_col",
            "%r_tma_row", "%r_load_q", "%r_q_turn", "%r_tmem_dq_row", "%r_kv_local_base",
            "%r_kv_hi_base", "%r_q_half",
        ]);
        if spec.packed_heads > 1 {
            u32s.push("%r_q_hi");
        }
        if uses_pk_sparse {
            u32s.extend([
                "%r_bt_w0", "%r_bt_any", "%r_bt_s0_0", "%r_bt_s0_1", "%r_bt_s1_0", "%r_bt_s1_1",
                "%r_bt_lo", "%r_bt_hi", "%r_bt_bw", "%r_bt_rm", "%r_kv_bit", "%r_kv_woff", "%r_qb_addr",
            ]);
        }
        let mut extra_u64s = vec!["%rd_tma_tmp", "%rd_dk_ptr", "%rd_dv_ptr", "%rd_ds_dq_peer", "%rd_p_peer", "%rd_vm", "%rd_zero_dst"];
        if uses_pk_sparse {
            extra_u64s.push("%rd_bt_ptr");
        }
        reg_decls.extend([
            PtxRegDecl::named(PtxType::B16, &["%rh_mcast"]),
            PtxRegDecl::bank(PtxType::B32, "%r_p", 4),
            PtxRegDecl::bank(PtxType::B32, "%r_ds", 4),
            bwd_tma_u64_regs(&extra_u64s),
        ]);
        reg_decls.extend(kf_compute_f32_regs(spec.softcap, spec.keeps_tail()));
    }
    if uses_hopper_bwd {
        preds.extend(["%p_in_row", "%p_whole"]);
        u32s.extend([
            "%r_wg_idx", "%r_h_wrow", "%r_group", "%r_col_lane", "%r_kv_wg_base", "%r_local_k",
            "%r_local_q", "%r_kv_tok0", "%r_kv_tok1", "%r_ds_addr", "%r_dq_addr", "%r_lse_addr",
            "%r_lt_addr", "%r_d_addr", "%r_dq_col_off", "%r_tma_col", "%r_q_col_off", "%r_dq_line0", "%r_dq_l0", "%r_dq_y",
            "%r_dq_at", "%r_col_base", "%r_row_cur", "%r_col_cur",
        ]);
        reg_decls.extend([
            bwd_tma_u64_regs(&["%rd_tma_tmp", "%rd_out"]),
            PtxRegDecl::bank(PtxType::F32, "%f_st_v", spec.block_q / 32),
            PtxRegDecl::named(PtxType::F32, &[
                "%f_scale", "%f_scale_ln", "%f_l0", "%f_l1", "%f_lt0", "%f_lt1",
                "%f_dq_add0", "%f_dq_add1", "%f_ds_scale",
            ]),
        ]);
    }
    if uses_128_bwd && !uses_hopper_bwd && !uses_pair_bwd {
        preds.push("%p_is_wg1");
        u32s.extend(["%r_sm_tid", "%r_ds_addr", "%r_dq_addr", "%r_lse_addr", "%r_lt_addr", "%r_d_addr", "%r_wg_q_off"]);
        reg_decls.extend([
            PtxRegDecl::bank(PtxType::B32, "%r_p", 32),
            PtxRegDecl::named(PtxType::B64, &["%rd_scale2", "%rd_scale_ln2"]),
            PtxRegDecl::bank(PtxType::B64, "%rd_l", 4),
            PtxRegDecl::bank(PtxType::B64, "%rd_v", 4),
            bwd_tma_u64_regs(&["%rd_tma_tmp", "%rd_dk_ptr", "%rd_dv_ptr", "%rd_vm", "%rd_zero_dst"]),
            PtxRegDecl::bank(PtxType::F32, "%f_s", 64),
            PtxRegDecl::bank(PtxType::F32, "%f_p", if spec.softcap { 8 } else { 64 }),
            PtxRegDecl::bank(PtxType::F32, "%f_st_v", 4),
            PtxRegDecl::named(PtxType::F32, &["%f_scale", "%f_scale_ln", "%f_cap", "%f_sc_z", "%f_sc_e", "%f_sc_den", "%f_t", "%f_tmp"]),
        ]);
        if spec.keeps_tail() {
            reg_decls.push(PtxRegDecl::bank(PtxType::B64, "%rd_lt", 4));
        }
        if spec.softcap {
            reg_decls.extend([
                PtxRegDecl::bank(PtxType::F32, "%f_dp", 16),
                PtxRegDecl::bank(PtxType::F32, "%f_dcap", 8),
                PtxRegDecl::bank(PtxType::F32, "%f_l", 8),
                PtxRegDecl::bank(PtxType::F32, "%f_d", 8),
            ]);
            if spec.keeps_tail() {
                reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_lt", 8));
            }
        }
    }
    if uses_dq_bwd {
        reg_decls.extend(staged_grad_registers());
        preds.extend(["%p_active_q", "%p_acc_dq", "%p_load_q", "%p_wrap", "%p_bt", "%p_bt_qok", "%p_bt_ld", "%p_kv_uni_doc"]);
        u32s.extend([
            "%r_local_q", "%r_kv_tok", "%r_do_addr", "%r_tmem_dq_row", "%r_tmem_do_row",
            "%r_bt_any", "%r_bt_w0", "%r_bt_q", "%r_bt_t", "%r_bt_v", "%r_bt_bal", "%r_kv",
            "%r_kv_end", "%r_q_last", "%r_q_row_base", "%r_win_hi", "%r_kv_uni_doc",
        ]);
        reg_decls.extend([
            PtxRegDecl::bank(PtxType::B32, "%r_p", 32),
            PtxRegDecl::named(PtxType::B64, &["%rd_dq_sc2", "%rd_dq_nlse2", "%rd_dq_nlt2", "%rd_dq_nd2", "%rd_dq_scln2", "%rd_dq_t"]),
            PtxRegDecl::bank(PtxType::B64, "%rd_v", 4),
            PtxRegDecl::named(PtxType::U64, &["%rd_tma_tmp", "%rd_lse_base", "%rd_drow_base", "%rd_dq_base", "%rd_ptr", "%rd_bt_ptr", "%rd_bt_tmp", "%rd_bt_wstride", "%rd_vm"]),
            PtxRegDecl::bank(PtxType::F32, "%f_s", 32),
            PtxRegDecl::bank(PtxType::F32, "%f_dp", 32),
            bwd_blackwell_f32_regs(),
        ]);
    }
    reg_decls.extend([PtxRegDecl::named(PtxType::Pred, &preds), PtxRegDecl::named(PtxType::U32, &u32s)]);
}
