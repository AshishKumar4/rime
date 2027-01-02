//! Attention tile plans and physical tensor windows.

use std::collections::BTreeMap;

use rime_schedule::ir::{
    BarrierId, BufferId, KernelFamily, LaunchVariant, RingId, RoleId, RoleKind, ScalarDType, Scope,
    SwizzleMode,
};
use rime_schedule::physical_layout::{SmemRegion, SmemSlabMember, TmemColumnLayout, TmemSlicePlacement};
use rime_schedule::tile_graph::{
    FragmentMap, FragmentTurn, LogNormalizer, LoopDomain, LoopWalkOrder, ProbabilityInput,
    ProbabilityStore, PullbackOutput, ReduceKind, SparseTraversal,
};

use crate::codegen::attention::bwd::{
    self, GAPPED_HALF_K_128, KF_STATS_STAGE_BYTES, Pair64qTileSizes,
    blackwell_bwd_keys_first_for, blackwell_bwd_paired_keys64_for, blackwell_pair_64q_sizes,
    blackwell_ws_dq_for, hopper_fa3_bwd_for, hopper_fa3_d256_smem_for, tile_walk_order,
};
use crate::codegen::attention::{AttentionCodegenSpec, AttentionDirection};
use crate::codegen::cute::schedule::builder::{Slot::{Cycling, Fixed}, TiledScheduleBuilder};
use crate::codegen::tma::TileRows;

pub(super) type PlannedTiledSchedule = crate::codegen::cute::schedule::builder::PlannedTiledSchedule<5, super::projection::Outputs>;
use crate::codegen::cute::schedule::order::SparseIndexRing;
use crate::codegen::cute::schedule::{BoundGmemView, ScheduleLowerError, TensorWindow};
use crate::codegen::ir::align_up;
use crate::codegen::legalize::{ProductPath, NvidiaTargetFacts};

const fn contig(base: u32, cols: u32) -> TmemSlicePlacement {
    TmemSlicePlacement { alloc_id: 0, physical_base: base, logical_columns: cols, layout: TmemColumnLayout::Contiguous }
}

const fn gapped_128(base: u32) -> TmemSlicePlacement {
    TmemSlicePlacement { alloc_id: 0, physical_base: base, logical_columns: 64, layout: GAPPED_HALF_K_128 }
}

fn bwd_bf16_gmem_4(b: &mut TiledScheduleBuilder, shapes: [([u64; 2], [&str; 2]); 4]) -> [BufferId; 4] {
    shapes.map(|(s, a)| b.gmem(ScalarDType::Bf16, s.to_vec(), &a, false))
}

fn bwd_b128_smem_4(b: &mut TiledScheduleBuilder, shapes: [([u64; 2], [&str; 2]); 4]) -> [BufferId; 4] {
    shapes.map(|(s, a)| b.smem_swizzled(ScalarDType::Bf16, s.to_vec(), &a, SwizzleMode::B128))
}

fn bwd_stats_views(
    b: &mut TiledScheduleBuilder,
    len: u64,
    keeps_tail: bool,
) -> (BufferId, BufferId, Option<BufferId>, BufferId, BufferId, Option<BufferId>) {
    (
        b.gmem(ScalarDType::F32, vec![len], &["q"], false),
        b.gmem(ScalarDType::F32, vec![len], &["q"], false),
        keeps_tail.then(|| b.gmem(ScalarDType::F32, vec![len], &["q"], false)),
        b.smem(ScalarDType::F32, vec![len], &["q"]),
        b.smem(ScalarDType::F32, vec![len], &["q"]),
        keeps_tail.then(|| b.smem(ScalarDType::F32, vec![len], &["q"])),
    )
}

fn bind_views<const N: usize>(
    entries: [(BufferId, &'static str, Option<TensorWindow>); N],
    tail: Option<BufferId>,
) -> BTreeMap<BufferId, BoundGmemView> {
    entries.into_iter().chain(tail.map(|id| (id, "ptr_lse_tail", None)))
        .map(|(id, param_name, window)| (id, BoundGmemView { param_name, window }))
        .collect()
}

fn window(spec: &AttentionCodegenSpec, query: bool) -> TensorWindow {
    let (row, bh, head) = if query {
        ("%r_q", "%r_bid_bh", "%r_q_head")
    } else {
        ("%r_kv_base", "%r_bid_kv", "%r_kv_head")
    };
    let packed = if query { spec.packed_heads } else { 1 };
    let rows = if packed > 1 {
        TileRows::Tokens { row, head, batch: "%r_batch" }
    } else {
        super::surface::tile_rows(spec, row, bh, head)
    };
    TensorWindow { rows, packed, offset: [0, 0], partition: None, box_rows: None }
}

fn slab_members(entries: &[(SmemRegion, u64, u64)]) -> Vec<SmemSlabMember> {
    entries.iter().map(|&(region, byte_offset, extent)| SmemSlabMember { region, byte_offset, extent }).collect()
}

fn wait_cycled_all(b: &mut TiledScheduleBuilder, entries: &[(BarrierId, RoleId, Scope)]) {
    for &(bar, role, scope) in entries {
        b.bar_wait_cycled(bar, role, scope, 0);
    }
}

/// A projection covers one accepted tile. The host supplies the score
/// transform, dynamic tile bounds and physical address bindings. The
/// reduction dataflow supplies both contractions and the running output.
#[derive(Debug, Clone, Copy)]
pub(super) struct OnlineTile {
    pub products: [rime_schedule::tile_graph::ProductTile; 2],
    pub raw_q_bytes: u32,
    pub q_tx_bytes: u32,
    pub q_bytes: u32,
    pub kv_tile_bytes: u32,
    pub v_tile_bytes: u32,
    pub kv_stage_stride: u32,
    pub shares: bool,
}

impl OnlineTile {
    fn project(
        program: &rime_schedule::tile_graph::TiledProgram, valid_rows: u32, peers: u32, shares: bool,
    ) -> Result<Self, ScheduleLowerError> {
        let products = program.online_products().next().ok_or_else(||
            ScheduleLowerError::Emit("online reduction is disconnected from its accumulator".into()))?;
        let [scores, values] = products;
        let bytes = |id| program.schedule.views.iter().find(|v| v.id == id)
            .and_then(|v| v.checked_bytes()).and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| ScheduleLowerError::Emit(format!("invalid staged matrix {id}")));
        // The query and key streams partition rows. The weighted
        // product partitions columns of its right operand instead.
        let q = bytes(scores.lhs)?;
        let raw_q_bytes = q / peers;
        let q_tx_bytes = (q / scores.m).checked_mul(valid_rows)
            .ok_or_else(|| ScheduleLowerError::Emit("query transfer exceeds u32".into()))?;
        let kv_tile_bytes = bytes(scores.rhs)? / peers;
        let v_tile_bytes = if shares { 0 } else { bytes(values.rhs)? / peers };
        let aligned = |n: u64| {
            let bytes = n.next_multiple_of(1024);
            u32::try_from(bytes).map_err(|_| ScheduleLowerError::SmemOverflow { needed: bytes, limit: u32::MAX.into() })
        };
        Ok(Self {
            products, raw_q_bytes, q_tx_bytes, q_bytes: aligned(raw_q_bytes.into())?, kv_tile_bytes, v_tile_bytes,
            kv_stage_stride: aligned(u64::from(kv_tile_bytes) + u64::from(v_tile_bytes))?, shares,
        })
    }
}

#[derive(Debug, Clone)]
pub(super) enum Execution {
    Online(OnlineTile),
    Placed(Box<PlannedTiledSchedule>),
    Backward,
    Query,
    Delta,
}

impl Execution {
    pub(super) fn placed(&self) -> Option<&PlannedTiledSchedule> {
        match self {
            Self::Placed(plan) => Some(plan),
            _ => None,
        }
    }
}

pub(super) fn plan_tiled_exec_program(
    spec: &AttentionCodegenSpec,
    family: ProductPath,
    facts: NvidiaTargetFacts,
    threads: u32,
    cta_group: u32,
) -> Result<Execution, ScheduleLowerError> {
    let placed = match (spec.direction, family) {
        (AttentionDirection::Forward, _) => {
            use rime_schedule::tile_graph::{GridRemap, build_tiled_online_product};
            // Each accepted tile carries its own logical score rectangle.
            // Projection fuses the runtime scale and pointwise transform
            // at the reduction and materializes no global score matrix.
            let mut program = build_tiled_online_product(
                &spec.symbol,
                [spec.block_q.into(), spec.block_kv.into(), spec.head_cols().into(), spec.pv_cols(cta_group).into()],
                [spec.block_q, spec.block_kv], spec.dtype.scalar_type(), rime_schedule::ir::MemorySpace::Smem,
                threads, GridRemap::Identity, 1.0,
                [spec.mask != super::AttentionMask::Full || spec.surface.spans.is_some(), spec.surface.bias.is_some()],
            )?;
            if spec.surface.accurate { program.schedule.precision = rime_schedule::ir::PrecisionMode::Accurate; }
            rime_schedule::ir::validate_schedule_op_contracts_with_attachments(&program.schedule, &program.op_attachments)
                .map_err(ScheduleLowerError::OpContract)?;
            let rows = if spec.packed_heads > 1 { spec.valid_q_rows() } else { spec.block_q / cta_group };
            return OnlineTile::project(&program, rows, cta_group, spec.values_share_keys_for(family, cta_group))
                .map(Execution::Online);
        }
        (AttentionDirection::BackwardDq, ProductPath::Tcgen05) => {
            blackwell_ws_dq_for(spec, facts.max_smem_bytes).map(|size| build_blackwell_ws_dq_tiled(spec, size, facts))
        }
        (AttentionDirection::BackwardDkvDq, ProductPath::Tcgen05) => {
            if blackwell_bwd_paired_keys64_for(spec, facts.max_smem_bytes).is_some() {
                Some(build_blackwell_pk64_bwd_tiled(spec, facts))
            } else if let Some(sizes) = blackwell_pair_64q_sizes(spec, facts.max_smem_bytes) {
                Some(build_blackwell_pair_64q_bwd_tiled(spec, sizes, facts))
            } else if blackwell_bwd_keys_first_for(spec, facts.max_smem_bytes).is_some() {
                Some(build_blackwell_128x128_bwd_tiled(spec, facts))
            } else {
                None
            }
        }
        (AttentionDirection::BackwardDkvDq, ProductPath::Wgmma) => {
            if let Some(eff_stages) = hopper_fa3_bwd_for(spec, facts.max_smem_bytes) {
                Some(build_hopper_fa3_bwd_tiled(spec, eff_stages, facts))
            } else if hopper_fa3_d256_smem_for(spec, facts.max_smem_bytes).is_some() {
                Some(build_hopper_fa3_d256_bwd_tiled(spec, facts))
            } else {
                None
            }
        }
        _ => None,
    }.transpose()?;
    Ok(match placed {
        Some(plan) => Execution::Placed(Box::new(plan)),
        None if spec.direction == AttentionDirection::BackwardDq => Execution::Query,
        None => Execution::Backward,
    })
}

/// Blackwell 1-CTA 4-WG `128Q × 128K` backward (`D ∈ {64, 128}`).
pub(crate) fn build_blackwell_128x128_bwd_tiled(spec: &AttentionCodegenSpec, facts: NvidiaTargetFacts) -> Result<PlannedTiledSchedule, ScheduleLowerError> {
    let head_cols = spec.head_cols();
    let d = u64::from(head_cols);
    let (tile_bytes, ds_bytes, dq_half_bytes) = (128 * d * 2, 128 * 128 * 2, 64 * d * 4);
    let (dq_p0_rel, dq_p1_rel) = if head_cols == 128 { (0u64, dq_half_bytes) } else { (ds_bytes, ds_bytes + dq_half_bytes) };
    let aux_bytes = u64::from(super::projection::scratch_bytes(spec, 512));
    let lse_stage_bytes = if spec.keeps_tail() { 1024u64 } else { 512u64 };

    let mut b = TiledScheduleBuilder::new(spec.symbol.clone(), KernelFamily::Attention, LaunchVariant::Backward, 512, 1, 1);
    let kvq_shapes = [([128, d], ["k", "d"]), ([128, d], ["k", "d"]), ([128, d], ["q", "d"]), ([128, d], ["q", "d"])];
    let [k_g, v_g, q_g, do_g] = bwd_bf16_gmem_4(&mut b, kvq_shapes);
    let [dq_p0_g, dq_p1_g, dk_g, dv_g] = [([64, d], ["q", "d"]), ([64, d], ["q", "d"]), ([128, d], ["k", "d"]), ([128, d], ["k", "d"])]
        .map(|(s, a)| b.gmem(ScalarDType::F32, s.to_vec(), &a, true));
    let (lse_g, d_row_g, lse_tail_g, lse_s, d_s, lse_tail_s) = bwd_stats_views(&mut b, 128, spec.keeps_tail());
    let [k_s, v_s, q_s, do_s] = bwd_b128_smem_4(&mut b, kvq_shapes);
    let ds_s = b.smem_swizzled(ScalarDType::Bf16, vec![128, 128], &["k", "q"], SwizzleMode::B128);
    let (dq_p0_s, dq_p1_s) = (
        b.smem_swizzled(ScalarDType::F32, vec![64, d], &["q", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::F32, vec![64, d], &["q", "d"], SwizzleMode::B128),
    );
    let aux_s = b.smem(ScalarDType::U32, vec![aux_bytes / 4], &["aux"]);
    let (t_p, t_ds) = (b.tmem(ScalarDType::Bf16, vec![128, 128], &["k", "q"]), b.tmem(ScalarDType::Bf16, vec![128, 128], &["k", "q"]));
    let [t_dv, t_dk, t_dq] = [([128, d], ["k", "d"]), ([128, d], ["k", "d"]), ([128, d], ["q", "d"])].map(|(s, a)| b.tmem(ScalarDType::F32, s.to_vec(), &a));
    let (t_s, t_dp) = (b.tmem(ScalarDType::F32, vec![128, 128], &["k", "q"]), b.tmem(ScalarDType::F32, vec![128, 128], &["k", "q"]));

    let [r_comp, r_wg2, r_ld, r_mma, r_tdq, r_st] = b.roles([
        (RoleKind::Consumer, 256, None), (RoleKind::Consumer, 128, None),
        (RoleKind::Producer, 32, None), (RoleKind::Consumer, 32, None),
        (RoleKind::Producer, 32, None), (RoleKind::Producer, 32, None),
    ]);
    let [
        b_kv_full, b_kv_empty, b_q_full, b_q_empty, b_do_full, b_do_empty,
        b_lse_full, b_lse_empty, b_d_full, b_d_empty, b_s_full, b_p_full, b_dp_full, b_ds_tmem,
        b_ds_tmem_wg2, b_dk_done, b_dq_done, b_ds_smem, b_dq_full, b_dq_tmem_empty, b_dq_smem,
        b_ds_smem_empty, b_dq_smem_empty,
    ] = b.bars([
        (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, true), (Scope::Cta, 1, false), (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false),
    ]);
    let r_kv_held = b.ring(1, 2 * tile_bytes, b_kv_full, b_kv_empty, r_ld, r_mma);
    let r_q = b.ring(2, tile_bytes, b_q_full, b_q_empty, r_ld, r_mma);
    let r_do = b.ring(1, tile_bytes, b_do_full, b_do_empty, r_ld, r_mma);
    let r_lse = b.ring(2, lse_stage_bytes, b_lse_full, b_lse_empty, r_st, r_comp);
    let r_d = b.ring(1, 512, b_d_full, b_d_empty, r_st, r_comp);

    b.init_all_bars(r_comp);
    b.tmem_alloc(r_comp, 512);
    b.fill(r_kv_held, Fixed(0), &[(k_g, k_s, None), (v_g, v_s, None)]);
    b.consume(r_kv_held, Fixed(0));

    b.loop_start_domain(r_comp, 2, LoopDomain { projection: super::projection::tile(spec), walk_order: tile_walk_order(spec), tile_step: 128, runtime_bounded: true, sparse: None, ping_pong_wgs: false });
    b.fill(r_q, Cycling(0), &[(q_g, q_s, None)]);
    b.fill(r_do, Cycling(0), &[(do_g, do_s, None)]);
    let mut lse_copies = vec![(lse_g, lse_s, Some(FragmentMap::Negate { normalize_infinity: true }))];
    if let (Some(lt_g), Some(lt_s)) = (lse_tail_g, lse_tail_s) {
        lse_copies.push((lt_g, lt_s, Some(FragmentMap::Negate { normalize_infinity: false })));
    }
    b.fill(r_lse, Cycling(0), &lse_copies);
    b.fill(r_d, Cycling(0), &[(d_row_g, d_s, Some(FragmentMap::Negate { normalize_infinity: false }))]);

    b.consume(r_q, Cycling(0));
    b.tmem_product((k_s, q_s, t_s), (128, 128, head_cols), r_mma, (None, contig(0, 128)), (false, true, false, true));
    b.tcgen_commit(b_s_full, r_mma, Scope::Cta, 0);
    b.consume(r_do, Cycling(0));
    b.tmem_product((v_s, do_s, t_dp), (128, 128, head_cols), r_mma, (None, contig(128, 128)), (false, true, false, true));
    b.tcgen_commit(b_dp_full, r_mma, Scope::Cta, 0);

    b.bar_wait(b_s_full, r_comp, Scope::Cta);
    b.consume(r_lse, Cycling(0));
    let emit_dv_mma = |b: &mut TiledScheduleBuilder| {
        b.bar_wait(b_p_full, r_mma, Scope::Cta);
        b.tmem_product((t_p, do_s, t_dv), (128, head_cols, 128), r_mma, (Some(gapped_128(0)), contig(256, head_cols)), (false, false, true, true));
        b.release(r_do, Cycling(0));
        b.tcgen_commit(b_do_empty, r_mma, Scope::Cta, 0);
    };
    if !spec.softcap {
        b.reduce(t_s, t_p, 0, r_comp, ReduceKind::Normalize {
            stats: LogNormalizer { value: lse_s, residual: lse_tail_s }, dst_tmem_slice: Some(gapped_128(0)),
        });
        b.release(r_lse, Cycling(0));
        b.bar_arrive_cycled(b_lse_empty, r_comp, Scope::Cta, 0, 0);
        b.bar_arrive(b_p_full, r_comp, Scope::Cta, 0);
        emit_dv_mma(&mut b);
        b.bar_wait(b_dp_full, r_comp, Scope::Cta);
        b.consume(r_d, Cycling(0));
        b.reduce(t_dp, t_ds, 0, r_comp, ReduceKind::SoftmaxPullback {
            probability: ProbabilityInput::Saved(t_p),
            output: PullbackOutput::gradient(d_s), dst_tmem_slice: Some(gapped_128(128)),
        });
        b.release(r_d, Cycling(0));
        b.bar_arrive_cycled(b_d_empty, r_comp, Scope::Cta, 0, 0);
        b.bar_arrive(b_ds_tmem, r_comp, Scope::Cta, 0);
        b.bar_arrive(b_ds_tmem_wg2, r_comp, Scope::Cta, 0);
    } else {
        b.bar_wait(b_dp_full, r_comp, Scope::Cta);
        b.consume(r_d, Cycling(0));
        b.reduce(t_s, t_ds, 0, r_comp, ReduceKind::SoftmaxPullback {
            probability: ProbabilityInput::Recompute {
                scores: None, gradient: t_dp, stats: LogNormalizer { value: lse_s, residual: lse_tail_s },
                save: Some(ProbabilityStore { view: t_p, tmem: Some(gapped_128(0)), peer: None, turn: FragmentTurn::Fixed(0) }),
            },
            output: PullbackOutput::gradient(d_s), dst_tmem_slice: Some(gapped_128(128)),
        });
        b.release(r_lse, Cycling(0));
        b.bar_arrive_cycled(b_lse_empty, r_comp, Scope::Cta, 0, 0);
        b.release(r_d, Cycling(0));
        b.bar_arrive_cycled(b_d_empty, r_comp, Scope::Cta, 0, 0);
        for bar in [b_p_full, b_ds_tmem, b_ds_tmem_wg2] {
            b.bar_arrive(bar, r_comp, Scope::Cta, 0);
        }
        emit_dv_mma(&mut b);
    }

    b.bar_wait(b_ds_tmem, r_mma, Scope::Cta);
    b.tmem_product((t_ds, q_s, t_dk), (128, head_cols, 128), r_mma, (Some(gapped_128(128)), contig(256 + head_cols, head_cols)), (false, false, true, true));
    b.release(r_q, Cycling(0));
    b.tcgen_commit(b_q_empty, r_mma, Scope::Cta, 0);

    b.bar_wait(b_ds_tmem_wg2, r_wg2, Scope::Cta);
    b.fragment_copy((t_ds, ds_s), r_wg2, FragmentMap::Identity, Some(gapped_128(128)));
    b.proxy_fence(r_wg2);
    b.bar_arrive(b_ds_smem, r_wg2, Scope::Cta, 0);

    b.bar_wait(b_ds_smem, r_mma, Scope::Cta);
    b.tmem_product((ds_s, k_s, t_dq), (128, head_cols, 128), r_mma, (None, contig(128, head_cols)), (true, false, false, true));
    b.tcgen_commit(b_dq_full, r_mma, Scope::Cta, 0);

    b.bar_wait(b_dq_full, r_wg2, Scope::Cta);
    b.fragment_copy((t_dq, dq_p0_s), r_wg2, FragmentMap::SplitRows { second: dq_p1_s }, Some(contig(128, head_cols)));
    b.bar_arrive(b_dq_tmem_empty, r_wg2, Scope::Cta, 0);
    b.proxy_fence(r_wg2);
    b.bar_arrive(b_dq_smem, r_wg2, Scope::Cta, 0);

    b.bar_wait(b_dq_smem, r_tdq, Scope::Cta);
    b.tma_reduce_deferred(dq_p0_s, dq_p0_g, dq_half_bytes, r_tdq);
    b.tma_reduce_deferred(dq_p1_s, dq_p1_g, dq_half_bytes, r_tdq);
    b.tma_bulk_wait(r_tdq, 1);
    b.bar_arrive(b_ds_smem_empty, r_tdq, Scope::Cta, 0);
    b.tma_bulk_wait(r_tdq, 0);
    b.bar_arrive(b_dq_smem_empty, r_tdq, Scope::Cta, 0);

    b.bar_wait_reuse(b_dq_tmem_empty, r_mma, Scope::Cta, 0, t_dp);
    b.bar_wait_reuse(b_ds_smem_empty, r_wg2, Scope::Cta, 0, ds_s);
    b.bar_wait_reuse(b_dq_smem_empty, r_wg2, Scope::Cta, 0, dq_p0_s);
    wait_cycled_all(&mut b, &[(b_do_empty, r_ld, Scope::Cta), (b_q_empty, r_ld, Scope::Cta), (b_lse_empty, r_st, Scope::Cta), (b_d_empty, r_st, Scope::Cta)]);
    b.loop_end(r_comp);

    b.release(r_kv_held, Fixed(0));
    b.tcgen_commit(b_dk_done, r_mma, Scope::Cta, 0);
    b.bar_arrive(b_dq_done, r_tdq, Scope::Cta, 0);
    b.bar_wait(b_dk_done, r_comp, Scope::Cta);
    b.bar_wait(b_dq_done, r_comp, Scope::Cta);
    b.fragment_copy((t_dk, dk_g), r_comp, FragmentMap::Identity, Some(contig(256 + head_cols, head_cols)));
    b.fragment_copy((t_dv, dv_g), r_comp, FragmentMap::Identity, Some(contig(256, head_cols)));
    b.tmem_dealloc(r_comp, 512);

    let view_bindings = bind_views(
        [
            (k_g, "tmap_k", Some(window(spec, false))),
            (v_g, "tmap_v", Some(window(spec, false))),
            (q_g, "tmap_q", Some(window(spec, true))),
            (do_g, "tmap_do", Some(window(spec, true))),
            (dq_p0_g, "tmap_dq", Some(window(spec, true).offset(0, 0))),
            (dq_p1_g, "tmap_dq", Some(window(spec, true).offset(64, 0))),
            (dk_g, "ptr_dk", None),
            (dv_g, "ptr_dv", None),
            (lse_g, "ptr_lse", None),
            (d_row_g, "ptr_d_row", None),
        ],
        lse_tail_g,
    );
    let overlay_off = 5 * tile_bytes;
    b.balance_warpgroups(facts, 1)?;
    b.finish_tiled_schedule(
        ("bwd_128x128_layout", facts, Some(1)),
        Some(aux_s),
        view_bindings,
        super::projection::Outputs { value: Some(dv_g), query: None },
        [Some(q_s), Some(k_s), Some(v_s), Some(do_s), Some(dq_p0_s)],
        slab_members(&[
            (SmemRegion::Ring(r_kv_held), 0, 2 * tile_bytes),
            (SmemRegion::Ring(r_q), 2 * tile_bytes, 2 * tile_bytes),
            (SmemRegion::Ring(r_do), 4 * tile_bytes, tile_bytes),
            (SmemRegion::View(ds_s), overlay_off, ds_bytes),
            (SmemRegion::View(dq_p0_s), overlay_off + dq_p0_rel, dq_half_bytes),
            (SmemRegion::View(dq_p1_s), overlay_off + dq_p1_rel, dq_half_bytes),
        ]),
    )
}

/// Blackwell 1-CTA 2-WG (`256t`, `dO`-in-TMEM `3K+2V`) warp-specialized `BackwardDq` (`D ∈ {64, 128, 256}`).
pub(crate) fn build_blackwell_ws_dq_tiled(spec: &AttentionCodegenSpec, (total_smem, tmem_columns): (u32, u32), facts: NvidiaTargetFacts) -> Result<PlannedTiledSchedule, ScheduleLowerError> {
    let head_cols = spec.head_cols();
    let two_cta_ws = facts.shared_residency(256, total_smem) >= 2 && tmem_columns <= facts.max_tmem_columns / 2;
    let residency = if two_cta_ws { 2 } else { 1 };
    let d = u64::from(head_cols);
    let (q_bytes, k_bytes, dq_ep_bytes) = (128 * d * 2, 64 * d * 2, 128 * d * 4);
    let skip_bits = spec.surface.spans.is_some_and(|s| s.bits);
    let aux_bytes = u64::from(super::projection::scratch_bytes(spec, 256));

    let mut b = TiledScheduleBuilder::new(spec.symbol.clone(), KernelFamily::Attention, LaunchVariant::Backward, 256, 1, 1);
    let shapes = [([128, d], ["q", "d"]), ([128, d], ["q", "d"]), ([64, d], ["k", "d"]), ([64, d], ["k", "d"])];
    let [q_g, do_g, k_g, v_g] = bwd_bf16_gmem_4(&mut b, shapes);
    let dq_g = b.gmem(ScalarDType::F32, vec![128, d], &["q", "d"], true);
    let lse_g = b.gmem(ScalarDType::F32, vec![128], &["q"], false);
    let d_row_g = b.gmem(ScalarDType::F32, vec![128], &["q"], false);
    let lse_tail_g = spec.keeps_tail().then(|| b.gmem(ScalarDType::F32, vec![128], &["q"], false));
    let [q_s, do_s, k_s, v_s] = bwd_b128_smem_4(&mut b, shapes);
    let dq_ep_s = b.smem(ScalarDType::F32, vec![128, d], &["q", "d"]);
    let aux_s = b.smem(ScalarDType::U32, vec![aux_bytes / 4], &["aux"]);
    let t_dq = b.tmem(ScalarDType::F32, vec![128, d], &["q", "d"]);
    let t_do = b.tmem(ScalarDType::Bf16, vec![128, d], &["q", "d"]);
    let (t_s, t_dp, t_ds) = (
        b.tmem(ScalarDType::F32, vec![128, 64], &["q", "k"]),
        b.tmem(ScalarDType::F32, vec![128, 64], &["q", "k"]),
        b.tmem(ScalarDType::Bf16, vec![128, 64], &["q", "k"]),
    );

    let [r_wg0, r_ld, r_mma, _r_idle] = b.roles([
        (RoleKind::Consumer, 128, None), (RoleKind::Producer, 32, None),
        (RoleKind::Consumer, 32, None), (RoleKind::Producer, 64, None),
    ]);
    let [
        b_q_held_full, b_q_held_empty, b_do_held_full, b_do_held_empty, b_do_tmem_ready,
        b_k_full, b_k_empty, b_v_full, b_v_empty, b_s_full, b_dp_full, b_ds_full, b_dq_done,
    ] = b.bars([
        (Scope::Cta, 1, true), (Scope::Cta, 1, false), (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, true), (Scope::Cta, 1, false), (Scope::Cta, 1, true),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false),
    ]);
    let r_q_held = b.ring(1, q_bytes, b_q_held_full, b_q_held_empty, r_ld, r_mma);
    let r_do_held = b.ring(1, q_bytes, b_do_held_full, b_do_held_empty, r_ld, r_wg0);
    let r_k = b.ring(3, k_bytes, b_k_full, b_k_empty, r_ld, r_mma);
    let r_v = b.ring(2, k_bytes, b_v_full, b_v_empty, r_ld, r_mma);
    let s_base = head_cols + head_cols / 2;

    b.init_all_bars(r_wg0);
    b.tmem_alloc(r_wg0, tmem_columns);
    b.fill(r_q_held, Fixed(0), &[(q_g, q_s, None)]);
    b.fill(r_do_held, Fixed(0), &[(do_g, do_s, None)]);

    b.consume(r_do_held, Fixed(0));
    b.fragment_copy((do_s, t_do), r_wg0, FragmentMap::Identity, Some(contig(head_cols, head_cols / 2)));
    b.release(r_do_held, Fixed(0));
    b.bar_arrive(b_do_held_empty, r_wg0, Scope::Cta, 0);
    b.bar_arrive(b_do_tmem_ready, r_wg0, Scope::Cta, 0);
    b.bar_wait(b_do_held_empty, r_ld, Scope::Cta);

    b.consume(r_q_held, Fixed(0));
    b.bar_wait(b_do_tmem_ready, r_mma, Scope::Cta);

    b.loop_start_domain(r_wg0, 2, LoopDomain { projection: super::projection::tile(spec), walk_order: LoopWalkOrder::Forward, tile_step: 64, runtime_bounded: true, sparse: skip_bits.then_some(SparseTraversal { ring: r_k, completion: Some([b_s_full, b_dp_full]) }), ping_pong_wgs: false });
    b.fill(r_k, Cycling(0), &[(k_g, k_s, None)]);
    b.fill(r_v, Cycling(0), &[(v_g, v_s, None)]);

    b.consume(r_k, Cycling(0));
    b.tmem_product((q_s, k_s, t_s), (128, 64, head_cols), r_mma, (None, contig(s_base, 64)), (false, true, false, true));
    b.tcgen_commit(b_s_full, r_mma, Scope::Cta, 0);
    b.consume(r_v, Cycling(0));
    b.tmem_product((t_do, v_s, t_dp), (128, 64, head_cols), r_mma, (Some(contig(head_cols, head_cols / 2)), contig(s_base + 64, 64)), (false, true, false, true));
    b.release(r_v, Cycling(0));
    b.tcgen_commit(b_v_empty, r_mma, Scope::Cta, 0);
    b.tcgen_commit(b_dp_full, r_mma, Scope::Cta, 0);

    b.bar_wait(b_s_full, r_wg0, Scope::Cta);
    b.bar_wait(b_dp_full, r_wg0, Scope::Cta);
    b.reduce(t_s, t_ds, 1, r_wg0, ReduceKind::SoftmaxPullback {
        probability: ProbabilityInput::Recompute {
            scores: None, gradient: t_dp, stats: LogNormalizer { value: lse_g, residual: lse_tail_g },
            save: None,
        },
        output: PullbackOutput::gradient(d_row_g), dst_tmem_slice: Some(contig(s_base, 32)),
    });
    b.bar_arrive(b_ds_full, r_wg0, Scope::Cta, 0);

    b.bar_wait(b_ds_full, r_mma, Scope::Cta);
    b.tmem_product((t_ds, k_s, t_dq), (128, head_cols, 64), r_mma, (Some(contig(s_base, 32)), contig(0, head_cols)), (false, false, true, true));
    b.release(r_k, Cycling(0));
    b.tcgen_commit(b_k_empty, r_mma, Scope::Cta, 0);

    wait_cycled_all(&mut b, &[(b_k_empty, r_ld, Scope::Cta), (b_v_empty, r_ld, Scope::Cta)]);
    b.loop_end(r_wg0);

    b.release(r_q_held, Fixed(0));
    b.tcgen_commit(b_dq_done, r_mma, Scope::Cta, 0);
    b.bar_wait(b_dq_done, r_wg0, Scope::Cta);
    b.fragment_copy((t_dq, dq_ep_s), r_wg0, FragmentMap::RowXor, Some(contig(0, head_cols)));
    b.tmem_dealloc(r_wg0, tmem_columns);
    b.fragment_copy((dq_ep_s, dq_g), r_wg0, FragmentMap::RowXor, None);

    let view_bindings = bind_views(
        [
            (q_g, "tmap_q", Some(window(spec, true))),
            (do_g, "tmap_do", Some(window(spec, true))),
            (k_g, "tmap_k", Some(window(spec, false))),
            (v_g, "tmap_v", Some(window(spec, false))),
            (dq_g, "ptr_dq", None),
            (lse_g, "ptr_lse", None),
            (d_row_g, "ptr_d_row", None),
        ],
        lse_tail_g,
    );
    b.balance_warpgroups(facts, residency)?;
    b.finish_tiled_schedule(
        ("bwd_ws_dq_overlay", facts, Some(residency)),
        Some(aux_s),
        view_bindings,
        super::projection::Outputs { value: None, query: Some(dq_g) },
        [Some(q_s), Some(k_s), Some(v_s), Some(do_s), None],
        slab_members(&[
            (SmemRegion::Ring(r_q_held), 0, q_bytes),
            (SmemRegion::Ring(r_do_held), q_bytes, q_bytes),
            (SmemRegion::Ring(r_k), q_bytes, 3 * k_bytes),
            (SmemRegion::Ring(r_v), q_bytes + 3 * k_bytes, 2 * k_bytes),
            (SmemRegion::View(dq_ep_s), q_bytes, dq_ep_bytes),
        ]),
    )
}

/// Blackwell 2-CTA (`cta_group::2`, Layout B `M=64`/CTA) 5-MMA single-pass `128K × 64Q`-turn backward.
pub(crate) fn build_blackwell_pair_64q_bwd_tiled(spec: &AttentionCodegenSpec, sz: Pair64qTileSizes, facts: NvidiaTargetFacts) -> Result<PlannedTiledSchedule, ScheduleLowerError> {
    let (head_cols, value_cols) = (spec.head_cols(), spec.value_cols());
    let (d, dv, hd, hdv) = (u64::from(head_cols), u64::from(value_cols), u64::from(sz.half_d), u64::from(sz.half_dv));
    let stats_bytes = u64::from(KF_STATS_STAGE_BYTES);
    let aux_bytes = u64::from(super::projection::scratch_bytes(spec, 384));

    let mut b = TiledScheduleBuilder::new(spec.symbol.clone(), KernelFamily::Attention, LaunchVariant::Backward, 384, 2, 2);
    let [k_g, k_dq_g, v_g] = [([64, d], ["k", "d"]), ([128, hd], ["k", "hd"]), ([64, dv], ["k", "dv"])].map(|(s, a)| b.gmem(ScalarDType::Bf16, s.to_vec(), &a, false));
    let [dk_g, dv_g, dq_g] = [([64, d], ["k", "d"]), ([64, dv], ["k", "dv"]), ([64, d], ["q", "d"])].map(|(s, a)| b.gmem(ScalarDType::F32, s.to_vec(), &a, true));
    let qrow_shapes = [([32, d], ["q", "d"]), ([32, dv], ["q", "dv"]), ([32, d], ["q", "d"]), ([32, dv], ["q", "dv"])];
    let qcol_shapes = [([64, hd], ["q", "hd"]), ([64, hdv], ["q", "hdv"]), ([64, hd], ["q", "hd"]), ([64, hdv], ["q", "hdv"])];
    let [q_row0_g, do_row0_g, q_row1_g, do_row1_g] = bwd_bf16_gmem_4(&mut b, qrow_shapes);
    let [q_col0_g, do_col0_g, q_col1_g, do_col1_g] = bwd_bf16_gmem_4(&mut b, qcol_shapes);
    let stats_g = b.gmem(ScalarDType::F32, vec![stats_bytes / 4], &["st"], false);

    let [k_s, k_dq_s, v_s] = [([64, d], ["k", "d"]), ([128, hd], ["k", "hd"]), ([64, dv], ["k", "dv"])]
        .map(|(s, a)| b.smem_swizzled(ScalarDType::Bf16, s.to_vec(), &a, SwizzleMode::B128));
    let [q_row0_s, do_row0_s, q_row1_s, do_row1_s] = bwd_b128_smem_4(&mut b, qrow_shapes);
    let (q_col0_s, do_col0_s) = (
        b.smem_swizzled(ScalarDType::Bf16, vec![64, hd], &["q", "hd"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, hdv], &["q", "hdv"], SwizzleMode::B128),
    );
    let col1_views = (sz.col_stages == 2).then(|| {
        (
            b.smem_swizzled(ScalarDType::Bf16, vec![64, hd], &["q", "hd"], SwizzleMode::B128),
            b.smem_swizzled(ScalarDType::Bf16, vec![64, hdv], &["q", "hdv"], SwizzleMode::B128),
        )
    });
    let [p_t0_s, ds_t0_s, p_t1_s, ds_t1_s] = bwd_b128_smem_4(&mut b, [([64, 64], ["k", "q"]); 4]);
    let ds_dq_s = b.smem_swizzled(ScalarDType::Bf16, vec![128, 64], &["k", "q"], SwizzleMode::B128);
    let (st0_s, st1_s) = (b.smem(ScalarDType::F32, vec![stats_bytes / 4], &["st"]), b.smem(ScalarDType::F32, vec![stats_bytes / 4], &["st"]));
    let aux_s = b.smem(ScalarDType::U32, vec![aux_bytes / 4], &["aux"]);
    let [t_dk, t_dv, t_s0, t_dp0, t_s1, t_dp1, t_dq] = [
        ([64, d], ["k", "d"]), ([64, dv], ["k", "dv"]), ([64, 64], ["k", "q"]), ([64, 64], ["k", "q"]),
        ([64, 64], ["k", "q"]), ([64, 64], ["k", "q"]), ([64, d], ["q", "d"]),
    ]
    .map(|(s, a)| b.tmem(ScalarDType::F32, s.to_vec(), &a));

    let [r_comp, r_dq, r_ld_row, r_mma, r_ld_col, r_st] = b.roles([
        (RoleKind::Consumer, 128, None), (RoleKind::Consumer, 128, None),
        (RoleKind::Producer, 32, None), (RoleKind::Consumer, 32, None),
        (RoleKind::Producer, 32, None), (RoleKind::Producer, 32, None),
    ]);
    let [
        b_kv_full, b_kv_empty, b_qr0_full, b_qr0_empty, b_qr1_full, b_qr1_empty,
        b_doc0_full, b_dv0_done, b_qc0_full, b_dk0_done, b_st0_full, b_st0_empty,
        b_st1_full, b_st1_empty, b_s0_full, b_s1_full, b_p0_full, b_p0_empty,
        b_p1_full, b_p1_empty, b_dq_full, b_dq_empty, b_ds_dq_empty, b_dk_done,
    ] = b.bars([
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false), (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false), (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false), (Scope::Cluster, 1, false), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, false), (Scope::Cluster, 1, false), (Scope::Cluster, 1, false), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, false), (Scope::Cluster, 1, false), (Scope::Cluster, 1, false), (Scope::Cluster, 1, false),
    ]);
    let col1_bars = (sz.col_stages == 2).then(|| {
        b.bars([(Scope::Cluster, 1, true), (Scope::Cluster, 1, false), (Scope::Cluster, 1, true), (Scope::Cluster, 1, false)])
    });

    let kv_total_bytes = u64::from(sz.k_s_bytes) + u64::from(sz.k_dq_bytes) + u64::from(sz.v_bytes);
    let r_kv_held = b.ring(1, kv_total_bytes, b_kv_full, b_kv_empty, r_ld_row, r_mma);
    let r_qr0 = b.ring(1, u64::from(sz.row_stage_bytes), b_qr0_full, b_qr0_empty, r_ld_row, r_mma);
    let r_qr1 = b.ring(1, u64::from(sz.row_stage_bytes), b_qr1_full, b_qr1_empty, r_ld_row, r_mma);
    let r_doc0 = b.ring(1, u64::from(sz.do_col_bytes), b_doc0_full, b_dv0_done, r_ld_col, r_mma);
    let r_qc0 = b.ring(1, u64::from(sz.q_col_bytes), b_qc0_full, b_dk0_done, r_ld_col, r_mma);
    let col1_rings = col1_bars.map(|[b_doc1_f, b_dv1_d, b_qc1_f, b_dk1_d]| {
        (
            b.ring(1, u64::from(sz.do_col_bytes), b_doc1_f, b_dv1_d, r_ld_col, r_mma),
            b.ring(1, u64::from(sz.q_col_bytes), b_qc1_f, b_dk1_d, r_ld_col, r_mma),
            b_dv1_d, b_dk1_d,
        )
    });
    let r_st0 = b.ring(1, stats_bytes, b_st0_full, b_st0_empty, r_st, r_comp);
    let r_st1 = b.ring(1, stats_bytes, b_st1_full, b_st1_empty, r_st, r_comp);
    let (dv_off, s0_off) = (sz.half_d, sz.half_d + sz.half_dv);
    let (s1_off, dq_off) = (s0_off + 64, s0_off + 128);

    b.init_all_bars(r_comp);
    b.tmem_alloc(r_comp, 512);
    b.fill(r_kv_held, Fixed(0), &[(k_g, k_s, None), (k_dq_g, k_dq_s, None), (v_g, v_s, None)]);
    b.consume(r_kv_held, Fixed(0));

    b.loop_start_domain(r_comp, 2, LoopDomain { projection: super::projection::tile(spec), walk_order: tile_walk_order(spec), tile_step: 128, runtime_bounded: true, sparse: None, ping_pong_wgs: false });
    for (r_qr, q_rg, q_rs, do_rg, do_rs) in [
        (r_qr0, q_row0_g, q_row0_s, do_row0_g, do_row0_s),
        (r_qr1, q_row1_g, q_row1_s, do_row1_g, do_row1_s),
    ] {
        b.fill(r_qr, Cycling(0), &[(q_rg, q_rs, None), (do_rg, do_rs, None)]);
    }
    b.fill(r_st0, Cycling(0), &[(stats_g, st0_s, Some(FragmentMap::InterleaveRows { offset: 0 }))]);
    b.fill(r_st1, Cycling(0), &[(stats_g, st1_s, Some(FragmentMap::InterleaveRows { offset: 64 }))]);

    for (r_qr, b_qr_e, b_sf, q_rs, do_rs, t_s, t_dp, s_off) in [
        (r_qr0, b_qr0_empty, b_s0_full, q_row0_s, do_row0_s, t_s0, t_dp0, s0_off),
        (r_qr1, b_qr1_empty, b_s1_full, q_row1_s, do_row1_s, t_s1, t_dp1, s1_off),
    ] {
        b.consume(r_qr, Cycling(0));
        b.tmem_product((k_s, q_rs, t_s), (64, 64, head_cols), r_mma, (None, contig(s_off, 32)), (false, true, false, true));
        b.tmem_product((v_s, do_rs, t_dp), (64, 64, value_cols), r_mma, (None, contig(s_off + 32, 32)), (false, true, false, true));
        b.release(r_qr, Cycling(0));
        b.tcgen_commit(b_qr_e, r_mma, Scope::Cluster, 0);
        b.tcgen_commit(b_sf, r_mma, Scope::Cluster, 0);
    }

    let normalize_turn = |b: &mut TiledScheduleBuilder, turn: usize| {
        let (stats, st, ready, score, grad, prob, ds, full, empty) = [
            (r_st0, st0_s, b_s0_full, t_s0, t_dp0, p_t0_s, ds_t0_s, b_p0_full, b_st0_empty),
            (r_st1, st1_s, b_s1_full, t_s1, t_dp1, p_t1_s, ds_t1_s, b_p1_full, b_st1_empty),
        ][turn];
        b.consume(stats, Cycling(0));
        b.bar_wait(ready, r_comp, Scope::Cluster);
        if turn != 0 && sz.col_stages == 1 {
            // The score commit has retired this turn's row operands.
            b.proxy_fence(r_comp);
        }
        b.reduce(score, ds, 0, r_comp, ReduceKind::SoftmaxPullback {
            probability: ProbabilityInput::Recompute {
                scores: None, gradient: grad, stats: LogNormalizer { value: st, residual: None },
                save: Some(ProbabilityStore {
                    view: prob, tmem: None, peer: Some(ds_dq_s), turn: FragmentTurn::Fixed(turn as u8),
                }),
            },
            output: PullbackOutput::gradient(st), dst_tmem_slice: None,
        });
        if turn != 0 {
            b.proxy_fence_scope(r_comp, Scope::Cluster);
        }
        b.bar_arrive(full, r_comp, Scope::Cluster, 0);
        b.release(stats, Cycling(0));
        b.bar_arrive_cycled(empty, r_comp, Scope::Cta, 0, 0);
    };
    normalize_turn(&mut b, 0);

    let emit_pair_dkv_turn = |b: &mut TiledScheduleBuilder,
                              (b_pf, b_pe): (BarrierId, BarrierId),
                              (p_ts, ds_ts): (BufferId, BufferId),
                              (r_doc, b_dv_d, do_cs): (RingId, BarrierId, BufferId),
                              (r_qc, b_dk_d, q_cs): (RingId, BarrierId, BufferId),
                              phase: Option<u8>| {
        b.bar_wait(b_pf, r_mma, Scope::Cluster);
        if b_pf == b_p1_full {
            // Both gradient halves are now visible. Run dQ from held K
            // before waiting for the last two column transfers, so its
            // global reduction overlaps the remaining key products.
            b.tmem_product((ds_dq_s, k_dq_s, t_dq), (64, head_cols, 128), r_mma, (None, contig(dq_off, sz.half_d)), (true, false, false, true));
            b.tcgen_commit(b_dq_full, r_mma, Scope::Cluster, 0);
            b.tcgen_commit(b_ds_dq_empty, r_mma, Scope::Cluster, 0);
            b.bar_wait(b_dq_full, r_dq, Scope::Cluster);
            b.fragment_copy((t_dq, dq_g), r_dq, FragmentMap::Identity, Some(contig(dq_off, sz.half_d)));
            b.bar_arrive(b_dq_empty, r_dq, Scope::Cluster, 0);
        }
        for (ring, bd, lhs, rhs, dst, cols, tmem_dst) in [
            (r_doc, b_dv_d, p_ts, do_cs, t_dv, value_cols, contig(dv_off, sz.half_dv)),
            (r_qc, b_dk_d, ds_ts, q_cs, t_dk, head_cols, contig(0, sz.half_d)),
        ] {
            let slot = phase.map_or(Cycling(0), Fixed);
            b.consume(ring, slot);
            b.tmem_product((lhs, rhs, dst), (64, cols, 64), r_mma, (None, tmem_dst), (false, false, true, true));
            b.release(ring, slot);
            b.tcgen_commit(bd, r_mma, Scope::Cluster, 0);
        }
        b.tcgen_commit(b_pe, r_mma, Scope::Cluster, 0);
    };
    if let (Some((q_col1_s, do_col1_s)), Some((r_doc1, r_qc1, b_dv1_d, b_dk1_d))) = (col1_views, col1_rings) {
        for (r_doc, d_g, d_s, r_qc, q_g, q_s) in [
            (r_doc0, do_col0_g, do_col0_s, r_qc0, q_col0_g, q_col0_s),
            (r_doc1, do_col1_g, do_col1_s, r_qc1, q_col1_g, q_col1_s),
        ] {
            b.fill(r_doc, Cycling(0), &[(d_g, d_s, None)]);
            b.fill(r_qc, Cycling(0), &[(q_g, q_s, None)]);
        }
        emit_pair_dkv_turn(&mut b, (b_p0_full, b_p0_empty), (p_t0_s, ds_t0_s), (r_doc0, b_dv0_done, do_col0_s), (r_qc0, b_dk0_done, q_col0_s), None);
        normalize_turn(&mut b, 1);
        emit_pair_dkv_turn(&mut b, (b_p1_full, b_p1_empty), (p_t1_s, ds_t1_s), (r_doc1, b_dv1_d, do_col1_s), (r_qc1, b_dk1_d, q_col1_s), None);
        b.bar_wait_reuse(b_p0_empty, r_comp, Scope::Cluster, 0, p_t0_s);
        b.bar_wait_reuse(b_p1_empty, r_comp, Scope::Cluster, 0, p_t1_s);
        wait_cycled_all(&mut b, &[(b_dv0_done, r_ld_col, Scope::Cluster), (b_dk0_done, r_ld_col, Scope::Cluster), (b_dv1_d, r_ld_col, Scope::Cluster), (b_dk1_d, r_ld_col, Scope::Cluster)]);
    } else {
        b.fill(r_doc0, Fixed(0), &[(do_col0_g, do_col0_s, None)]);
        b.fill(r_qc0, Fixed(0), &[(q_col0_g, q_col0_s, None)]);
        emit_pair_dkv_turn(&mut b, (b_p0_full, b_p0_empty), (p_t0_s, ds_t0_s), (r_doc0, b_dv0_done, do_col0_s), (r_qc0, b_dk0_done, q_col0_s), Some(0));
        b.bar_wait_phase(b_dv0_done, r_ld_col, Scope::Cluster, 0);
        b.fill(r_doc0, Fixed(1), &[(do_col1_g, do_col0_s, None)]);
        b.bar_wait_phase(b_dk0_done, r_ld_col, Scope::Cluster, 0);
        b.fill(r_qc0, Fixed(1), &[(q_col1_g, q_col0_s, None)]);
        normalize_turn(&mut b, 1);
        emit_pair_dkv_turn(&mut b, (b_p1_full, b_p1_empty), (p_t1_s, ds_t1_s), (r_doc0, b_dv0_done, do_col0_s), (r_qc0, b_dk0_done, q_col0_s), Some(1));
        // Turn one reclaims its retired Q/dO rows. The next row loader
        // waits for those gradients, while the first turn's storage can
        // be reused as soon as its own products finish.
        b.bar_wait_reuse(b_p0_empty, r_comp, Scope::Cluster, 0, p_t0_s);
        b.bar_wait_reuse(b_p1_empty, r_ld_row, Scope::Cluster, 0, q_row1_s);
        // Retire each column as its own next writer reaches it. The
        // two subpanels reuse one pair of barriers in phase order.
        b.bar_wait_reuse(b_dv0_done, r_ld_col, Scope::Cluster, 0, do_col0_s);
        b.bar_wait_reuse(b_dk0_done, r_ld_col, Scope::Cluster, 0, q_col0_s);
    }

    b.bar_wait_reuse(b_dq_empty, r_mma, Scope::Cluster, 0, t_dq);
    b.bar_wait_reuse(b_ds_dq_empty, r_comp, Scope::Cluster, 0, ds_dq_s);
    wait_cycled_all(&mut b, &[(b_qr0_empty, r_ld_row, Scope::Cluster), (b_qr1_empty, r_ld_row, Scope::Cluster), (b_st0_empty, r_st, Scope::Cta), (b_st1_empty, r_st, Scope::Cta)]);
    b.loop_end(r_comp);

    b.release(r_kv_held, Fixed(0));
    b.tcgen_commit(b_dk_done, r_mma, Scope::Cluster, 0);
    b.bar_wait(b_dk_done, r_comp, Scope::Cluster);
    b.fragment_copy((t_dk, dk_g), r_comp, FragmentMap::Identity, Some(contig(0, sz.half_d)));
    b.fragment_copy((t_dv, dv_g), r_comp, FragmentMap::Identity, Some(contig(dv_off, sz.half_dv)));
    b.cluster_peer_release(r_comp);
    b.tmem_dealloc(r_comp, 512);

    let view_bindings = bind_views(
        [
            (k_g, "tmap_k", Some(window(spec, false).partition(rime_cute::Partition::Rows, 0, 64))),
            (k_dq_g, "tmap_k", Some(window(spec, false).partition(rime_cute::Partition::Columns, 0, 64))),
            (v_g, "tmap_v", Some(window(spec, false).partition(rime_cute::Partition::Rows, 0, 64))),
            (q_row0_g, "tmap_q", Some(window(spec, true).partition(rime_cute::Partition::Rows, 0, 32))),
            (do_row0_g, "tmap_do", Some(window(spec, true).partition(rime_cute::Partition::Rows, 0, 32))),
            (q_row1_g, "tmap_q", Some(window(spec, true).partition(rime_cute::Partition::Rows, 64, 32))),
            (do_row1_g, "tmap_do", Some(window(spec, true).partition(rime_cute::Partition::Rows, 64, 32))),
            (q_col0_g, "tmap_q", Some(window(spec, true).partition(rime_cute::Partition::Columns, 0, 32))),
            (do_col0_g, "tmap_do", Some(window(spec, true).partition(rime_cute::Partition::Columns, 0, 32))),
            (q_col1_g, "tmap_q", Some(window(spec, true).partition(rime_cute::Partition::Columns, 64, 32))),
            (do_col1_g, "tmap_do", Some(window(spec, true).partition(rime_cute::Partition::Columns, 64, 32))),
            (dk_g, "ptr_dk", None),
            (dv_g, "ptr_dv", None),
            (dq_g, "ptr_dq", None),
            (stats_g, "ptr_lse", None),
        ],
        None,
    );
    let qr0_off = kv_total_bytes;
    let qr1_off = qr0_off + u64::from(sz.row_stage_bytes);
    let col_off = qr1_off + u64::from(sz.row_stage_bytes);
    let mut members = slab_members(&[
        (SmemRegion::Ring(r_kv_held), 0, kv_total_bytes),
        (SmemRegion::Ring(r_qr0), qr0_off, u64::from(sz.row_stage_bytes)),
        (SmemRegion::Ring(r_qr1), qr1_off, u64::from(sz.row_stage_bytes)),
        (SmemRegion::Ring(r_qc0), col_off, u64::from(sz.q_col_bytes)),
        (SmemRegion::Ring(r_doc0), col_off + u64::from(sz.q_col_bytes), u64::from(sz.do_col_bytes)),
    ]);
    let p_t_off = if let Some((r_doc1, r_qc1, ..)) = col1_rings {
        let c1 = col_off + u64::from(sz.col_stage_bytes);
        members.extend(slab_members(&[
            (SmemRegion::Ring(r_qc1), c1, u64::from(sz.q_col_bytes)),
            (SmemRegion::Ring(r_doc1), c1 + u64::from(sz.q_col_bytes), u64::from(sz.do_col_bytes)),
        ]));
        c1 + u64::from(sz.col_stage_bytes)
    } else {
        col_off + u64::from(sz.col_stage_bytes)
    };
    let t1_off = if sz.col_stages == 2 { p_t_off + 16_384 } else { qr1_off };
    let dq_off = p_t_off + u64::from(sz.col_stages) * 16_384;
    members.extend(slab_members(&[
        (SmemRegion::View(p_t0_s), p_t_off, 8_192),
        (SmemRegion::View(ds_t0_s), p_t_off + 8_192, 8_192),
        (SmemRegion::View(p_t1_s), t1_off, 8_192),
        (SmemRegion::View(ds_t1_s), t1_off + 8_192, 8_192),
        (SmemRegion::View(ds_dq_s), dq_off, 16_384),
    ]));
    b.balance_warpgroups(facts, 1)?;
    b.finish_tiled_schedule(
        ("bwd_pair_64q_layout", facts, Some(1)),
        Some(aux_s),
        view_bindings,
        super::projection::Outputs { value: Some(dv_g), query: Some(dq_g) },
        [Some(q_row0_s), Some(k_s), Some(v_s), Some(do_row0_s), None],
        members,
    )
}

/// Blackwell 2-CTA (`cta_group::2`, Layout B `M=64`/CTA) two-pass `dK+dV` `Tcgen05PairedKeys64`.
pub(crate) fn build_blackwell_pk64_bwd_tiled(spec: &AttentionCodegenSpec, facts: NvidiaTargetFacts) -> Result<PlannedTiledSchedule, ScheduleLowerError> {
    let (pk_sparse_bits, tile_tokens) = (spec.pk64_sparse_bits(), spec.tile_tokens());
    let (head_cols, value_cols, pk_stages) = (spec.head_cols(), spec.value_cols(), spec.stages);
    let (half_d, half_dv) = (head_cols / 2, value_cols / 2);
    let (d, dv, hd, hdv) = (u64::from(head_cols), u64::from(value_cols), u64::from(half_d), u64::from(half_dv));
    let (k_bytes, v_bytes) = (u64::from(align_up(64 * head_cols * 2, 1024)), u64::from(align_up(64 * value_cols * 2, 1024)));
    let (q_row_bytes, do_row_bytes) = (u64::from(align_up(32 * head_cols * 2, 1024)), u64::from(align_up(32 * value_cols * 2, 1024)));
    let half_stage_bytes = q_row_bytes + do_row_bytes;
    let stats_bytes = u64::from(KF_STATS_STAGE_BYTES);
    let aux_bytes = u64::from(if pk_sparse_bits {
        SparseIndexRing::required_bytes(384, pk_stages, tile_tokens)
    } else {
        super::projection::scratch_bytes(spec, 384)
    });
    let (dv_off, s0_off) = (half_d, half_d + half_dv);
    let tmem_cols = (s0_off + 128).next_power_of_two().max(256);

    let mut b = TiledScheduleBuilder::new(spec.symbol.clone(), KernelFamily::Attention, LaunchVariant::Backward, 384, 2, 2);
    let (k_g, v_g) = (b.gmem(ScalarDType::Bf16, vec![64, d], &["k", "d"], false), b.gmem(ScalarDType::Bf16, vec![64, dv], &["k", "dv"], false));
    let (dk_g, dv_g) = (b.gmem(ScalarDType::F32, vec![64, d], &["k", "d"], true), b.gmem(ScalarDType::F32, vec![64, dv], &["k", "dv"], true));
    let q_shapes = [([32, d], ["q", "d"]), ([32, dv], ["q", "dv"]), ([64, hd], ["q", "hd"]), ([64, hdv], ["q", "hdv"])];
    let [q_row_g, do_row_g, q_col_g, do_col_g] = bwd_bf16_gmem_4(&mut b, q_shapes);
    let stats_g = b.gmem(ScalarDType::F32, vec![stats_bytes / 4], &["st"], false);
    let (k_s, v_s) = (
        b.smem_swizzled(ScalarDType::Bf16, vec![64, d], &["k", "d"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, dv], &["k", "dv"], SwizzleMode::B128),
    );
    let [q_row_s, do_row_s, q_col_s, do_col_s] = bwd_b128_smem_4(&mut b, q_shapes);
    let (p_t_s, ds_t_s) = (
        b.smem_swizzled(ScalarDType::Bf16, vec![64, 64], &["k", "q"], SwizzleMode::B128),
        b.smem_swizzled(ScalarDType::Bf16, vec![64, 64], &["k", "q"], SwizzleMode::B128),
    );
    let st_s = b.smem(ScalarDType::F32, vec![stats_bytes / 4], &["st"]);
    let aux_s = b.smem(ScalarDType::U32, vec![aux_bytes / 4], &["aux"]);
    let [t_dk, t_dv, t_s0, t_dp0] = [([64, d], ["k", "d"]), ([64, dv], ["k", "dv"]), ([64, 64], ["k", "q"]), ([64, 64], ["k", "q"])]
        .map(|(s, a)| b.tmem(ScalarDType::F32, s.to_vec(), &a));

    let [r_comp, r_ld_row, r_mma, r_ld_col, r_st] = b.roles([
        (RoleKind::Consumer, 256, None), (RoleKind::Producer, 32, None),
        (RoleKind::Consumer, 32, None), (RoleKind::Producer, 32, None), (RoleKind::Producer, 32, None),
    ]);
    let [
        b_kv_full, b_kv_empty, b_qr_full, b_qr_empty, b_qc_full, b_qc_empty,
        b_st_full, b_st_empty, b_s_full, b_p_full, b_p_empty, b_dk_done,
    ] = b.bars([
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false), (Scope::Cluster, 1, true), (Scope::Cluster, 1, false),
        (Scope::Cluster, 1, true), (Scope::Cluster, 1, false), (Scope::Cta, 1, false), (Scope::Cta, 1, false),
        (Scope::Cluster, 1, false), (Scope::Cluster, 1, false), (Scope::Cluster, 1, false), (Scope::Cluster, 1, false),
    ]);
    let r_kv_held = b.ring(1, k_bytes + v_bytes, b_kv_full, b_kv_empty, r_ld_row, r_mma);
    let r_qr = b.ring(pk_stages, half_stage_bytes, b_qr_full, b_qr_empty, r_ld_row, r_mma);
    let r_qc = b.ring(pk_stages, half_stage_bytes, b_qc_full, b_qc_empty, r_ld_col, r_mma);
    let r_stats = b.ring(pk_stages, stats_bytes, b_st_full, b_st_empty, r_st, r_comp);

    b.init_all_bars(r_comp);
    b.tmem_alloc(r_comp, tmem_cols);
    b.fill(r_kv_held, Fixed(0), &[(k_g, k_s, None), (v_g, v_s, None)]);
    b.consume(r_kv_held, Fixed(0));

    b.loop_start_domain(r_comp, 2, LoopDomain { projection: super::projection::tile(spec), walk_order: tile_walk_order(spec), tile_step: tile_tokens, runtime_bounded: true, sparse: pk_sparse_bits.then_some(SparseTraversal { ring: r_qr, completion: None }), ping_pong_wgs: true });
    b.fill(r_qr, Cycling(0), &[(q_row_g, q_row_s, None), (do_row_g, do_row_s, None)]);
    b.fill(r_qc, Cycling(0), &[(q_col_g, q_col_s, None), (do_col_g, do_col_s, None)]);
    b.fill(r_stats, Cycling(0), &[(stats_g, st_s, Some(FragmentMap::InterleaveRows { offset: 0 }))]);

    b.consume(r_qr, Cycling(0));
    b.tmem_product((k_s, q_row_s, t_s0), (64, 64, head_cols), r_mma, (None, contig(s0_off, 32)), (false, true, false, true));
    b.tmem_product((v_s, do_row_s, t_dp0), (64, 64, value_cols), r_mma, (None, contig(s0_off + 32, 32)), (false, true, false, true));
    b.release(r_qr, Cycling(0));
    b.tcgen_commit(b_qr_empty, r_mma, Scope::Cluster, 0);
    b.tcgen_commit(b_s_full, r_mma, Scope::Cluster, 0);

    b.consume(r_stats, Cycling(0));
    b.bar_wait(b_s_full, r_comp, Scope::Cluster);
    b.reduce(t_s0, ds_t_s, 0, r_comp, ReduceKind::SoftmaxPullback {
        probability: ProbabilityInput::Recompute {
            scores: None, gradient: t_dp0, stats: LogNormalizer { value: st_s, residual: None },
            save: Some(ProbabilityStore { view: p_t_s, tmem: None, peer: None, turn: FragmentTurn::Alternating }),
        },
        output: PullbackOutput::gradient(st_s), dst_tmem_slice: None,
    });
    b.bar_arrive(b_p_full, r_comp, Scope::Cluster, 0);
    b.release(r_stats, Cycling(0));
    b.bar_arrive_cycled(b_st_empty, r_comp, Scope::Cta, 0, 0);

    b.bar_wait(b_p_full, r_mma, Scope::Cluster);
    b.consume(r_qc, Cycling(0));
    b.tmem_product((p_t_s, do_col_s, t_dv), (64, value_cols, 64), r_mma, (None, contig(dv_off, half_dv)), (false, false, true, true));
    b.tmem_product((ds_t_s, q_col_s, t_dk), (64, head_cols, 64), r_mma, (None, contig(0, half_d)), (false, false, true, true));
    b.release(r_qc, Cycling(0));
    b.tcgen_commit(b_qc_empty, r_mma, Scope::Cluster, 0);
    b.tcgen_commit(b_p_empty, r_mma, Scope::Cluster, 0);

    b.bar_wait_reuse(b_p_empty, r_comp, Scope::Cluster, 0, p_t_s);
    wait_cycled_all(&mut b, &[(b_qr_empty, r_ld_row, Scope::Cluster), (b_qc_empty, r_ld_col, Scope::Cluster), (b_st_empty, r_st, Scope::Cta)]);
    b.loop_end(r_comp);

    b.release(r_kv_held, Fixed(0));
    b.tcgen_commit(b_dk_done, r_mma, Scope::Cluster, 0);
    b.bar_wait(b_dk_done, r_comp, Scope::Cluster);
    b.sub_wg_last(0)?;
    b.fragment_copy((t_dk, dk_g), r_comp, FragmentMap::Identity, Some(contig(0, half_d)));
    b.sub_wg_last(0)?;
    b.fragment_copy((t_dv, dv_g), r_comp, FragmentMap::Identity, Some(contig(dv_off, half_dv)));
    b.sub_wg_last(0)?;
    b.cluster_peer_release(r_comp);
    b.tmem_dealloc(r_comp, tmem_cols);

    let view_bindings = bind_views(
        [
            (k_g, "tmap_k", Some(window(spec, false).partition(rime_cute::Partition::Rows, 0, 64))),
            (v_g, "tmap_v", Some(window(spec, false).partition(rime_cute::Partition::Rows, 0, 64))),
            (q_row_g, "tmap_q", Some(window(spec, true).partition(rime_cute::Partition::Rows, 0, 32))),
            (do_row_g, "tmap_do", Some(window(spec, true).partition(rime_cute::Partition::Rows, 0, 32))),
            (q_col_g, "tmap_q", Some(window(spec, true).partition(rime_cute::Partition::Columns, 0, 32))),
            (do_col_g, "tmap_do", Some(window(spec, true).partition(rime_cute::Partition::Columns, 0, 32))),
            (dk_g, "ptr_dk", None),
            (dv_g, "ptr_dv", None),
            (stats_g, "ptr_lse", None),
        ],
        None,
    );
    let kv_bytes = k_bytes + v_bytes;
    let qr_off = kv_bytes + 32_768;
    let ring_bytes = u64::from(pk_stages) * half_stage_bytes;
    b.balance_warpgroups(facts, 1)?;
    b.finish_tiled_schedule(
        ("bwd_pk64_layout", facts, Some(1)),
        Some(aux_s),
        view_bindings,
        super::projection::Outputs { value: Some(dv_g), query: None },
        [(spec.packed_heads <= 1).then_some(q_row_s), Some(k_s), Some(v_s), (spec.packed_heads <= 1).then_some(do_row_s), None],
        slab_members(&[
            (SmemRegion::Ring(r_kv_held), 0, kv_bytes),
            (SmemRegion::View(p_t_s), kv_bytes, 8_192),
            (SmemRegion::View(ds_t_s), kv_bytes + 8_192, 24_576),
            (SmemRegion::Ring(r_qr), qr_off, ring_bytes),
            (SmemRegion::Ring(r_qc), qr_off + ring_bytes, ring_bytes),
        ]),
    )
}

/// Shared Hopper FA3 `K/V` + `Q/dO` + `LSE/D` prologue & ring setup across `D ∈ {64, 128}` and `D = 256`.
struct HopperFa3Common {
    k_g: BufferId, v_g: BufferId, q_g: BufferId, do_g: BufferId, dk_g: BufferId, dv_g: BufferId,
    lse_g: BufferId, d_row_g: BufferId, lse_tail_g: Option<BufferId>,
    k_s: BufferId, v_s: BufferId, q_s: BufferId, do_s: BufferId, lse_s: BufferId, d_s: BufferId,
    lse_tail_s: Option<BufferId>, aux_s: BufferId,
    r_ld: RoleId, r_tdq: RoleId, r_st: RoleId, r_comp: RoleId,
    b_q_empty: BarrierId, b_st_empty: BarrierId,
    r_kv_held: RingId, r_q: RingId, r_stats: RingId,
}

fn init_hopper_fa3_common(
    b: &mut TiledScheduleBuilder,
    spec: &AttentionCodegenSpec,
    (kv_rows, bq, d, eff_stages): (u64, u64, u64, u32),
) -> HopperFa3Common {
    let (kv_bytes, q_bytes) = (kv_rows * d * 2, bq * d * 2);
    let stats_stage_bytes = (if spec.keeps_tail() { 3 } else { 2 }) * bq * 4;
    let aux_bytes = u64::from(super::projection::scratch_bytes(spec, 384));
    let shapes = [([kv_rows, d], ["k", "d"]), ([kv_rows, d], ["k", "d"]), ([bq, d], ["q", "d"]), ([bq, d], ["q", "d"])];
    let [k_g, v_g, q_g, do_g] = bwd_bf16_gmem_4(b, shapes);
    let (dk_g, dv_g) = (b.gmem(ScalarDType::F32, vec![kv_rows, d], &["k", "d"], true), b.gmem(ScalarDType::F32, vec![kv_rows, d], &["k", "d"], true));
    let (lse_g, d_row_g, lse_tail_g, lse_s, d_s, lse_tail_s) = bwd_stats_views(b, bq, spec.keeps_tail());
    let [k_s, v_s, q_s, do_s] = bwd_b128_smem_4(b, shapes);
    let aux_s = b.smem(ScalarDType::U32, vec![aux_bytes / 4], &["aux"]);
    let [r_ld, r_tdq, r_st, _r_idle, r_comp] = b.roles([
        (RoleKind::Producer, 32, None), (RoleKind::Producer, 32, None),
        (RoleKind::Producer, 32, None), (RoleKind::Producer, 32, None),
        (RoleKind::Consumer, 256, None),
    ]);
    let [b_kv_full, b_kv_empty, b_q_full, b_q_empty, b_st_full, b_st_empty] = b.bars([
        (Scope::Cta, 1, true), (Scope::Cta, 1, false), (Scope::Cta, 1, true), (Scope::Cta, 1, false),
        (Scope::Cta, 1, false), (Scope::Cta, 1, false),
    ]);
    let r_kv_held = b.ring(1, 2 * kv_bytes, b_kv_full, b_kv_empty, r_ld, r_comp);
    let r_q = b.ring(eff_stages, 2 * q_bytes, b_q_full, b_q_empty, r_ld, r_comp);
    let r_stats = b.ring(2, stats_stage_bytes, b_st_full, b_st_empty, r_st, r_comp);
    HopperFa3Common {
        k_g, v_g, q_g, do_g, dk_g, dv_g, lse_g, d_row_g, lse_tail_g,
        k_s, v_s, q_s, do_s, lse_s, d_s, lse_tail_s, aux_s,
        r_ld, r_tdq, r_st, r_comp, b_q_empty, b_st_empty,
        r_kv_held, r_q, r_stats,
    }
}

fn emit_hopper_fa3_loop_prologue(
    b: &mut TiledScheduleBuilder,
    spec: &AttentionCodegenSpec,
    c: &HopperFa3Common,
    block_q: u32,
) {
    b.init_all_bars(c.r_comp);
    b.fill(c.r_kv_held, Fixed(0), &[(c.k_g, c.k_s, None), (c.v_g, c.v_s, None)]);
    b.consume(c.r_kv_held, Fixed(0));
    b.loop_start_domain(c.r_comp, 2, LoopDomain { projection: super::projection::tile(spec), walk_order: tile_walk_order(spec), tile_step: block_q, runtime_bounded: true, sparse: None, ping_pong_wgs: false });
    b.fill(c.r_q, Cycling(0), &[(c.q_g, c.q_s, None), (c.do_g, c.do_s, None)]);
    let mut st_copies = vec![
        (c.lse_g, c.lse_s, Some(FragmentMap::Negate { normalize_infinity: true })),
        (c.d_row_g, c.d_s, Some(FragmentMap::Negate { normalize_infinity: false })),
    ];
    if let (Some(lt_g), Some(lt_s)) = (c.lse_tail_g, c.lse_tail_s) {
        st_copies.push((lt_g, lt_s, Some(FragmentMap::Negate { normalize_infinity: false })));
    }
    b.fill(c.r_stats, Cycling(0), &st_copies);
}

fn hopper_fa3_base_bindings(spec: &AttentionCodegenSpec, c: &HopperFa3Common) -> BTreeMap<BufferId, BoundGmemView> {
    bind_views(
        [
            (c.k_g, "tmap_k", Some(window(spec, false))),
            (c.v_g, "tmap_v", Some(window(spec, false))),
            (c.q_g, "tmap_q", Some(window(spec, true))),
            (c.do_g, "tmap_do", Some(window(spec, true))),
            (c.dk_g, "ptr_dk", None),
            (c.dv_g, "ptr_dv", None),
            (c.lse_g, "ptr_lse", None),
            (c.d_row_g, "ptr_d_row", None),
        ],
        c.lse_tail_g,
    )
}

/// Hopper FA3 (`sm_90a`, `D ∈ {64, 128}`, `128K × block_q`, `384t`) backward.
pub(crate) fn build_hopper_fa3_bwd_tiled(spec: &AttentionCodegenSpec, eff_stages: u32, facts: NvidiaTargetFacts) -> Result<PlannedTiledSchedule, ScheduleLowerError> {
    let (head_cols, block_q) = (spec.head_cols(), spec.block_q);
    let (d, bq) = (u64::from(head_cols), u64::from(block_q));
    let (kv_tile_bytes, q_tile_bytes, ds_bytes, dq_bytes) = (128 * d * 2, bq * d * 2, bq * 128 * 2, bq * d * 4);

    let mut b = TiledScheduleBuilder::new(spec.symbol.clone(), KernelFamily::Attention, LaunchVariant::Backward, 384, 1, 1);
    let c = init_hopper_fa3_common(&mut b, spec, (128, bq, d, eff_stages));
    let dq_g = b.gmem(ScalarDType::F32, vec![bq, d], &["q", "d"], true);
    let ds_s = b.smem_swizzled(ScalarDType::Bf16, vec![bq, 128], &["q", "k"], SwizzleMode::B128);
    let dq_s = b.smem_swizzled(ScalarDType::F32, vec![bq, d], &["q", "d"], SwizzleMode::B128);
    let (reg_s, reg_dp, reg_p) = (
        b.reg(ScalarDType::F32, vec![128, bq], &["k", "q"]),
        b.reg(ScalarDType::F32, vec![128, bq], &["k", "q"]),
        b.reg(ScalarDType::Bf16, vec![128, bq], &["k", "q"]),
    );
    let reg_ds = b.reg(ScalarDType::Bf16, vec![128, bq], &["k", "q"]);
    let [reg_dv, reg_dk, reg_dq] = [([128, d], ["k", "d"]), ([128, d], ["k", "d"]), ([bq, d], ["q", "d"])]
        .map(|(s, a)| b.reg(ScalarDType::F32, s.to_vec(), &a));
    let [b_ds_full, b_ds_empty, b_dq_full, b_dq_empty, b_dq_done] = b.bars([(Scope::Cta, 1, false); 5]);
    let r_ds = b.ring(2, ds_bytes, b_ds_full, b_ds_empty, c.r_comp, c.r_comp);

    emit_hopper_fa3_loop_prologue(&mut b, spec, &c, block_q);

    b.consume(c.r_q, Cycling(0));
    b.product_accum((c.k_s, c.q_s, reg_s), (128, block_q, head_cols), c.r_comp, (false, true, false, true));
    b.consume(c.r_stats, Cycling(0));
    b.reduce(reg_s, reg_p, 0, c.r_comp, ReduceKind::Normalize {
        stats: LogNormalizer { value: c.lse_s, residual: c.lse_tail_s }, dst_tmem_slice: None,
    });
    // Retire scores into packed probabilities before assigning the
    // next FP32 product its bank beside the two persistent gradients.
    b.product_accum((c.v_s, c.do_s, reg_dp), (128, block_q, head_cols), c.r_comp, (false, true, false, true));
    b.product_accum((reg_p, c.do_s, reg_dv), (128, head_cols, block_q), c.r_comp, (false, false, true, true));
    b.reduce(reg_dp, reg_ds, 0, c.r_comp, ReduceKind::SoftmaxPullback {
        probability: ProbabilityInput::Saved(reg_p),
        output: PullbackOutput::gradient(c.d_s), dst_tmem_slice: None,
    });
    b.stage(r_ds, Cycling(0), &[(reg_ds, ds_s, Some(FragmentMap::Transpose))]);
    b.proxy_fence(c.r_comp);
    b.product_accum((reg_ds, c.q_s, reg_dk), (128, head_cols, block_q), c.r_comp, (false, false, true, true));
    b.publish(r_ds, Cycling(0));
    b.consume(r_ds, Cycling(0));
    b.product_accum((ds_s, c.k_s, reg_dq), (block_q, head_cols, 128), c.r_comp, (false, false, false, true));
    b.release(c.r_q, Cycling(0));
    b.bar_arrive_cycled(c.b_q_empty, c.r_comp, Scope::Cta, 0, 0);
    b.release(c.r_stats, Cycling(0));
    b.bar_arrive_cycled(c.b_st_empty, c.r_comp, Scope::Cta, 0, 0);
    b.release(r_ds, Cycling(0));
    b.fragment_copy((reg_dq, dq_s), c.r_comp, FragmentMap::Identity, None);
    b.proxy_fence(c.r_comp);
    b.bar_arrive(b_dq_full, c.r_comp, Scope::Cta, 0);

    b.bar_wait(b_dq_full, c.r_tdq, Scope::Cta);
    b.tma_reduce_deferred(dq_s, dq_g, dq_bytes, c.r_tdq);
    b.tma_bulk_wait(c.r_tdq, 0);
    b.bar_arrive(b_dq_empty, c.r_tdq, Scope::Cta, 0);

    b.bar_wait_reuse(b_dq_empty, c.r_comp, Scope::Cta, 0, dq_s);
    wait_cycled_all(&mut b, &[(c.b_q_empty, c.r_ld, Scope::Cta), (c.b_st_empty, c.r_st, Scope::Cta)]);
    b.loop_end(c.r_comp);

    b.release(c.r_kv_held, Fixed(0));
    b.bar_arrive(b_dq_done, c.r_tdq, Scope::Cta, 0);
    b.bar_wait(b_dq_done, c.r_comp, Scope::Cta);
    b.fragment_copy((reg_dk, c.dk_g), c.r_comp, FragmentMap::Identity, None);
    b.fragment_copy((reg_dv, c.dv_g), c.r_comp, FragmentMap::Identity, None);

    let mut view_bindings = hopper_fa3_base_bindings(spec, &c);
    view_bindings.insert(dq_g, BoundGmemView { param_name: "tmap_dq", window: Some(window(spec, true)) });
    let q_off = 2 * kv_tile_bytes;
    let ds_off = q_off + u64::from(eff_stages) * 2 * q_tile_bytes;
    b.balance_warpgroups(facts, 1)?;
    b.finish_tiled_schedule(
        ("hopper_fa3_bwd_layout", facts, Some(1)),
        Some(c.aux_s),
        view_bindings,
        super::projection::Outputs { value: Some(c.dv_g), query: None },
        [Some(c.q_s), Some(c.k_s), Some(c.v_s), Some(c.do_s), Some(dq_s)],
        slab_members(&[
            (SmemRegion::Ring(c.r_kv_held), 0, q_off),
            (SmemRegion::Ring(c.r_q), q_off, u64::from(eff_stages) * 2 * q_tile_bytes),
            (SmemRegion::Ring(r_ds), ds_off, 2 * ds_bytes),
            (SmemRegion::View(dq_s), ds_off + 2 * ds_bytes, dq_bytes),
        ]),
    )
}

/// Hopper (`sm_90a`, `D = 256`, `64Q × 64K`, `stages = 2`, `384t`) WG1-`dV` / WG2-`dK` backward.
pub(crate) fn build_hopper_fa3_d256_bwd_tiled(spec: &AttentionCodegenSpec, facts: NvidiaTargetFacts) -> Result<PlannedTiledSchedule, ScheduleLowerError> {
    let adds_dq = bwd::walk_adds_dq(spec);
    let mut b = TiledScheduleBuilder::new(spec.symbol.clone(), KernelFamily::Attention, LaunchVariant::Backward, 384, 1, 1);
    let c = init_hopper_fa3_common(&mut b, spec, (64, 64, 256, 2));
    let [p_s, ds_s] = [(); 2].map(|_| b.smem_swizzled(ScalarDType::Bf16, vec![64, 64], &["q", "k"], SwizzleMode::B128));
    let (reg_s, reg_dp, reg_p, reg_dk, reg_dv) = (
        b.reg(ScalarDType::F32, vec![64, 64], &["k", "q"]),
        b.reg(ScalarDType::F32, vec![64, 64], &["k", "q"]),
        b.reg(ScalarDType::F32, vec![64, 64], &["k", "q"]),
        b.reg(ScalarDType::F32, vec![64, 256], &["k", "d"]),
        b.reg(ScalarDType::F32, vec![64, 256], &["k", "d"]),
    );
    let reg_ds = b.reg(ScalarDType::Bf16, vec![64, 64], &["k", "q"]);
    let dq_views = adds_dq.then(|| {
        (
            b.gmem(ScalarDType::F32, vec![64, 128], &["q", "d"], true),
            b.gmem(ScalarDType::F32, vec![64, 128], &["q", "d"], true),
            b.smem_swizzled(ScalarDType::F32, vec![64, 128], &["q", "d"], SwizzleMode::B128),
            b.reg(ScalarDType::F32, vec![64, 256], &["q", "d"]),
        )
    });
    let dq_bars = adds_dq.then(|| b.bars([(Scope::Cta, 1, false); 5]));

    emit_hopper_fa3_loop_prologue(&mut b, spec, &c, 64);

    b.consume(c.r_q, Cycling(0));
    // Each group owns half the query columns for S and dP. Transpose
    // both packed operands into shared memory so dV and dK consume
    // every query, splitting their output columns between the same groups.
    b.product_accum((c.k_s, c.q_s, reg_s), (64, 64, 256), c.r_comp, (false, true, false, true));
    b.product_accum((c.v_s, c.do_s, reg_dp), (64, 64, 256), c.r_comp, (false, true, false, true));
    b.consume(c.r_stats, Cycling(0));
    b.reduce(reg_s, reg_p, 0, c.r_comp, ReduceKind::Normalize {
        stats: LogNormalizer { value: c.lse_s, residual: c.lse_tail_s }, dst_tmem_slice: None,
    });
    b.fragment_copy((reg_p, p_s), c.r_comp, FragmentMap::Transpose, None);
    b.reduce(reg_dp, reg_ds, 0, c.r_comp, ReduceKind::SoftmaxPullback {
        probability: ProbabilityInput::Saved(reg_p), output: PullbackOutput::gradient(c.d_s), dst_tmem_slice: None,
    });
    b.fragment_copy((reg_ds, ds_s), c.r_comp, FragmentMap::Transpose, None);
    b.proxy_fence(c.r_comp);
    b.product_accum((p_s, c.do_s, reg_dv), (64, 256, 64), c.r_comp, (true, false, true, true));
    b.product_accum((ds_s, c.q_s, reg_dk), (64, 256, 64), c.r_comp, (true, false, true, true));
    if let Some((_, _, _, reg_dq)) = dq_views {
        b.product_accum((ds_s, c.k_s, reg_dq), (64, 256, 64), c.r_comp, (false, false, false, true));
    }
    b.release(c.r_q, Cycling(0));
    b.bar_arrive_cycled(c.b_q_empty, c.r_comp, Scope::Cta, 0, 0);
    b.release(c.r_stats, Cycling(0));
    b.bar_arrive_cycled(c.b_st_empty, c.r_comp, Scope::Cta, 0, 0);

    if let (Some((dq_h0_g, dq_h1_g, dq_s, reg_dq)), Some([b_dq0_full, b_dq0_empty, b_dq1_full, b_dq1_empty, _])) = (dq_views, dq_bars) {
        for (wg, dq_hg, wait_prev, b_full, b_empty) in [
            (0u8, dq_h0_g, None, b_dq0_full, b_dq0_empty),
            (1u8, dq_h1_g, Some(b_dq0_empty), b_dq1_full, b_dq1_empty),
        ] {
            if let Some(prev) = wait_prev {
                b.bar_wait(prev, c.r_comp, Scope::Cta);
                b.sub_wg_last(wg)?;
            }
            b.fragment_copy((reg_dq, dq_s), c.r_comp, FragmentMap::Identity, None);
            b.sub_wg_last(wg)?;
            b.proxy_fence(c.r_comp);
            b.sub_wg_last(wg)?;
            b.bar_arrive(b_full, c.r_comp, Scope::Cta, 0);
            b.sub_wg_last(wg)?;
            b.bar_wait(b_full, c.r_tdq, Scope::Cta);
            b.tma_reduce_deferred(dq_s, dq_hg, 32_768, c.r_tdq);
            b.tma_bulk_wait(c.r_tdq, 0);
            b.bar_arrive(b_empty, c.r_tdq, Scope::Cta, 0);
        }
        b.bar_wait_reuse(b_dq1_empty, c.r_comp, Scope::Cta, 0, p_s);
    }
    wait_cycled_all(&mut b, &[(c.b_q_empty, c.r_ld, Scope::Cta), (c.b_st_empty, c.r_st, Scope::Cta)]);
    b.loop_end(c.r_comp);

    b.release(c.r_kv_held, Fixed(0));
    if let Some([_, _, _, _, b_dq_done]) = dq_bars {
        b.bar_arrive(b_dq_done, c.r_tdq, Scope::Cta, 0);
        b.bar_wait(b_dq_done, c.r_comp, Scope::Cta);
    }
    b.fragment_copy((reg_dv, c.dv_g), c.r_comp, FragmentMap::Identity, None);
    b.fragment_copy((reg_dk, c.dk_g), c.r_comp, FragmentMap::Identity, None);

    let mut view_bindings = hopper_fa3_base_bindings(spec, &c);
    if let Some((dq_h0_g, dq_h1_g, ..)) = dq_views {
        view_bindings.extend(bind_views(
            [
                (dq_h0_g, "tmap_dq", Some(window(spec, true).offset(0, 0))),
                (dq_h1_g, "tmap_dq", Some(window(spec, true).offset(0, 128))),
            ],
            None,
        ));
    }
    let overlay_off = 65_536 + 2 * 65_536;
    let mut members = slab_members(&[
        (SmemRegion::Ring(c.r_kv_held), 0, 65_536),
        (SmemRegion::Ring(c.r_q), 65_536, 2 * 65_536),
        (SmemRegion::View(p_s), overlay_off, 8_192),
        (SmemRegion::View(ds_s), overlay_off + 8_192, 8_192),
    ]);
    if let Some((_, _, dq_s, _)) = dq_views {
        members.extend(slab_members(&[(SmemRegion::View(dq_s), overlay_off, 32_768)]));
    }
    b.balance_warpgroups(facts, 1)?;
    b.finish_tiled_schedule(
        ("hopper_fa3_d256_overlay", facts, Some(1)),
        Some(c.aux_s),
        view_bindings,
        super::projection::Outputs { value: Some(c.dv_g), query: None },
        [Some(c.q_s), Some(c.k_s), Some(c.v_s), Some(c.do_s), dq_views.map(|(_, _, dq_s, _)| dq_s)],
        members,
    )
}
