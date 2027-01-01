//! Device-agnostic [`TiledProgram`] builders for specialized and peak GEMM schedules
//! (`#![forbid(unsafe_code)]`):
//! - **SYRK (`build_tiled_syrk_program`)**: 2D / 3D symmetric `C = A @ A^T` or `A^T @ A` with
//!   single-operand sharing and [`DrainMode::SymmetricMirror`].
//! - **Chained / Multi-Output GEMM (`build_tiled_chained_gemm_program`)**: single shared `X` tile
//!   contracted against `P >= 2` independent weights `W_0..W_{P-1}` into separate `Y_0..Y_{P-1}`
//!   (signaling Blackwell `tcgen05` A-collector reuse across `P` products inside one K-loop).
//! - **3D Batched GEMM (`build_tiled_batched_gemm_program`)**: arbitrary `a_km`/`b_kn` layouts,
//!   zero-copy `B` batch broadcast (`TileIndexSource::GridDiv`), L2 swizzle, and optional `split_k`
//!   [`DrainMode::ReduceAdd`] — lowering cleanly to BOTH NVIDIA (`Smem`) and TPU (`Vmem`).
//! - **Blackwell Dense Peak (`build_tiled_blackwell_dense_gemm_program`)**: 2-CTA `cta_group::2`
//!   split-B wide-N (`256×{128,192,256,384,512}`) and `4×1` cluster swapped-AB skinny-M
//!   (`32/64×256`), multi-stage `RingSpec` + explicit TMEM accumulator + `ProductAccum` +
//!   `DrainMode::ReleaseBeforeStore`.
//! - **Hopper Clustered Ping-Pong (`build_tiled_hopper_pingpong_gemm_program`)**: 3-role 384-thread
//!   warp-specialized Producer + alternating WG0/WG1 (`128`-row logical tile, 1-CTA or 2-CTA
//!   cluster B-multicast), backed by [`crate::protocol::model_check_ping_pong`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::ir::{
    BarrierSpec, KernelFamily, KernelSchedule, LaunchVariant, MemorySpace, PrecisionMode,
    RingSpec, RoleKind, RoleSpec, ScalarDType, ScheduleOp, Scope, SwizzleMode, TensorView,
};
use crate::protocol::{PingPongConfig, model_check_ping_pong};
use crate::tile_graph::{
    DrainMode, GridAxis, GridRemap, TileDimMap, TileIndexSource, TileOpAttachment, TiledProgram,
    TiledProgramError, ViewTileMap, tiled_program,
};

fn ceil_u32(num: u64, div: u64, view: u32, label: &str) -> Result<u32, TiledProgramError> {
    if num == 0 || div == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view,
            detail: format!("{label} requires positive extent and divisor"),
        });
    }
    u32::try_from(num.div_ceil(div)).map_err(|_| TiledProgramError::InvalidGlobalShape {
        view,
        detail: format!("{label} grid dimension overflows u32"),
    })
}

// =================================================================================================
// 1. SYRK: Symmetric `C[B?, M, M] = A[B?, M, K] @ A[B?, M, K]^T` or `A^T @ A`
// =================================================================================================

#[derive(Debug, Clone)]
pub struct SyrkTiledConfig {
    pub name: String,
    pub batch: Option<u32>,
    pub m: u64,
    pub k: u64,
    pub tile: u32,
    pub tile_k: u32,
    pub dtype: ScalarDType,
    pub out_dtype: ScalarDType,
    pub a_km: bool,
    pub accumulate: bool,
    pub stage_space: MemorySpace,
    pub block_threads: u32,
}

/// Builds a verified [`TiledProgram`] for 2D or 3D symmetric rank-K update (`rime.syrk`) carrying
/// [`DrainMode::SymmetricMirror`] (upper-triangle skip + lower-triangle mirror + single-operand
/// sharing).
pub fn build_tiled_syrk_program(cfg: SyrkTiledConfig) -> Result<TiledProgram, TiledProgramError> {
    if cfg.batch == Some(0) || cfg.block_threads == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "SYRK requires positive batch (when batched) and block_threads".into(),
        });
    }
    let (t64, tk64) = (u64::from(cfg.tile), u64::from(cfg.tile_k));
    let g_side = ceil_u32(cfg.m, t64, 0, "SYRK M")?;
    let k_tiles = cfg.k.div_ceil(tk64.max(1));
    if tk64 == 0 || k_tiles == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "SYRK requires positive K and tile_k".into(),
        });
    }
    let batched = cfg.batch.is_some();
    let gz = cfg.batch.unwrap_or(1);
    let b64 = u64::from(gz);

    let mk_a_spec = |grid_axis: GridAxis| {
        if batched {
            if cfg.a_km {
                (
                    vec![1, tk64, t64],
                    vec![tk64, t64],
                    ["b", "k", "m"],
                    ["k", "m"],
                    vec![b64, cfg.k, cfg.m],
                    vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 },
                        TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tk64 },
                        TileDimMap { axis: 2, source: TileIndexSource::Grid(grid_axis), step: t64 },
                    ],
                )
            } else {
                (
                    vec![1, t64, tk64],
                    vec![t64, tk64],
                    ["b", "m", "k"],
                    ["m", "k"],
                    vec![b64, cfg.m, cfg.k],
                    vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 },
                        TileDimMap { axis: 1, source: TileIndexSource::Grid(grid_axis), step: t64 },
                        TileDimMap { axis: 2, source: TileIndexSource::Loop(0), step: tk64 },
                    ],
                )
            }
        } else if cfg.a_km {
            (
                vec![tk64, t64],
                vec![tk64, t64],
                ["k", "m", ""],
                ["k", "m"],
                vec![cfg.k, cfg.m],
                vec![
                    TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: tk64 },
                    TileDimMap { axis: 1, source: TileIndexSource::Grid(grid_axis), step: t64 },
                ],
            )
        } else {
            (
                vec![t64, tk64],
                vec![t64, tk64],
                ["m", "k", ""],
                ["m", "k"],
                vec![cfg.m, cfg.k],
                vec![
                    TileDimMap { axis: 0, source: TileIndexSource::Grid(grid_axis), step: t64 },
                    TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tk64 },
                ],
            )
        }
    };

    // Map `m` (row tile `mt`) to `Grid(Y)` and `n` (col tile `nt`) to `Grid(X)` matching standard
    // GEMM convention: upper triangle is `bx >= by`, so lower-triangle CTAs (`bx < by`) exit early.
    let (al_g, al_s, al_gn, al_sn, al_gs, al_maps) = mk_a_spec(GridAxis::Y);
    let (ar_g, ar_s, ar_gn, ar_sn, ar_gs, ar_maps) = mk_a_spec(GridAxis::X);
    let (c_g, c_gn, c_gs, c_maps) = if batched {
        (
            vec![1, t64, t64],
            &["b", "m", "n"][..],
            vec![b64, cfg.m, cfg.m],
            vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: t64 },
                TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::X), step: t64 },
            ],
        )
    } else {
        (
            vec![t64, t64],
            &["m", "n"][..],
            vec![cfg.m, cfg.m],
            vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Y), step: t64 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: t64 },
            ],
        )
    };
    let gn_len = if batched { 3 } else { 2 };

    // Views:
    // 0: GMEM A (LHS rows = Grid(X))
    // 1: GMEM A (RHS rows = Grid(Y), shares operand 0 via SymmetricMirror { self_operand: true })
    // 2: GMEM C output [B?, M, M]
    // 3: SMEM LHS tile
    // 4: SMEM RHS tile
    // 5: SMEM running F32 state [tile, tile]
    // 6: SMEM partial F32 product [tile, tile]
    // 7: SMEM scan out [tile, tile]
    // (8: optional GMEM acc_in when accumulate == true)
    let mut views = vec![
        TensorView::row_major(0, cfg.dtype, al_g, &al_gn[..gn_len], MemorySpace::Gmem, false),
        TensorView::row_major(1, cfg.dtype, ar_g, &ar_gn[..gn_len], MemorySpace::Gmem, false),
        TensorView::row_major(2, cfg.out_dtype, c_g.clone(), c_gn, MemorySpace::Gmem, true),
        TensorView::row_major(3, cfg.dtype, al_s, &al_sn, cfg.stage_space, false),
        TensorView::row_major(4, cfg.dtype, ar_s, &ar_sn, cfg.stage_space, false),
        TensorView::row_major(5, ScalarDType::F32, vec![t64, t64], &["m", "n"], cfg.stage_space, false),
        TensorView::row_major(6, ScalarDType::F32, vec![t64, t64], &["m", "n"], cfg.stage_space, false),
        TensorView::row_major(7, ScalarDType::F32, vec![t64, t64], &["m", "n"], cfg.stage_space, false),
    ];
    let mut tile_maps = vec![
        ViewTileMap { view_id: 0, global_shape: al_gs, mappings: al_maps },
        ViewTileMap { view_id: 1, global_shape: ar_gs, mappings: ar_maps },
        ViewTileMap { view_id: 2, global_shape: c_gs.clone(), mappings: c_maps.clone() },
    ];
    if cfg.accumulate {
        views[2].aliased_input = Some(8);
        views.push(TensorView::row_major(8, cfg.out_dtype, c_g, c_gn, MemorySpace::Gmem, false));
        tile_maps.push(ViewTileMap { view_id: 8, global_shape: c_gs, mappings: c_maps });
    }

    let a_bytes = cfg.dtype.byte_size_of(t64 * tk64);
    let c_bytes = ScalarDType::F32.byte_size_of(t64 * t64);
    let mut ops = vec![ScheduleOp::GenericStore { dst: 5, space: cfg.stage_space, role: 0 }];
    if cfg.stage_space == MemorySpace::Smem {
        ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
    }
    ops.push(ScheduleOp::LoopStart { trip_count_hint: k_tiles, role: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 });
    let prod_idx = ops.len();
    ops.push(ScheduleOp::Product { lhs: 3, rhs: 4, acc: 6, m: cfg.tile, n: cfg.tile, k: cfg.tile_k, cta_group: 1, role: 0 });
    ops.push(ScheduleOp::ScanStep { state: 5, input: 6, output: 7, role: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 0 });
    let drain_idx = ops.len();
    if cfg.out_dtype == ScalarDType::F32 && !cfg.accumulate {
        ops.push(ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: c_bytes, role: 0, multicast_mask: 0 });
    } else {
        let mut ew_inputs = vec![5];
        if cfg.accumulate {
            ew_inputs.push(8);
        }
        ops.push(ScheduleOp::elementwise(ew_inputs, 2, 0));
    }

    let mut op_attachments = BTreeMap::new();
    // `a_km == false`: A[M, K] @ A[M, K]^T => transpose_lhs=false, transpose_rhs=true.
    // `a_km == true`: A[K, M]^T @ A[K, M] => transpose_lhs=true, transpose_rhs=false.
    op_attachments.insert(
        prod_idx,
        TileOpAttachment::Product {
            transpose_lhs: cfg.a_km,
            transpose_rhs: !cfg.a_km,
        },
    );
    op_attachments.insert(
        drain_idx,
        TileOpAttachment::Drain(DrainMode::SymmetricMirror {
            acc_in: cfg.accumulate.then_some(8),
            self_operand: true,
        }),
    );

    let mut prog = tiled_program(
        cfg.name,
        (KernelFamily::Gemm, LaunchVariant::Main),
        [g_side, g_side, gz],
        cfg.block_threads,
        views,
        ops,
        GridRemap::Identity,
        tile_maps,
        op_attachments,
    )?;
    prog.shared_backing.insert(1, 0);
    crate::tile_graph::validate_tiled_program(&prog)?;
    Ok(prog)
}

/// Configuration for a warp-specialized multi-stage TMA `RingCycle` SYRK [`TiledProgram`]
/// targeting Blackwell (`use_tmem = true`, `tcgen05` explicit TMEM + peeled `ReleaseBeforeStore`
/// mirror drain) or Hopper (`use_tmem = false`, `WGMMA` in-place register accumulation).
#[derive(Debug, Clone)]
pub struct SyrkPipelinedConfig {
    pub name: String,
    pub batch: Option<u32>,
    pub m: u64,
    pub k: u64,
    pub tile: u32,
    pub tile_k: u32,
    pub stages: u32,
    pub dtype: ScalarDType,
    pub out_dtype: ScalarDType,
    pub a_km: bool,
    pub accumulate: bool,
    pub use_tmem: bool,
    pub consumer_threads: u32,
    pub consumer_regs: u32,
}

/// Builds a verified warp-specialized multi-stage TMA `RingCycle` [`TiledProgram`] for 2D or 3D
/// symmetric rank-K update (`rime.syrk`) with single-TMA self-operand aliasing, upper-triangle
/// early exit (`bx < by`), and direct TMEM/WGMMA -> GMEM [`DrainMode::SymmetricMirror`] drain.
pub fn build_tiled_syrk_pipelined_program(
    cfg: SyrkPipelinedConfig,
) -> Result<TiledProgram, TiledProgramError> {
    if cfg.batch == Some(0) || cfg.stages == 0 || cfg.tile == 0 || cfg.tile_k == 0 || cfg.k == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "SyrkPipelined requires positive batch/tile/tile_k/k/stages".into(),
        });
    }
    let (t64, tk64) = (u64::from(cfg.tile), u64::from(cfg.tile_k));
    let g_side = ceil_u32(cfg.m, t64, 0, "SyrkPipelined M")?;
    let k_tiles = cfg.k.div_ceil(tk64);
    let batched = cfg.batch.is_some();
    let gz = cfg.batch.unwrap_or(1);
    let b64 = u64::from(gz);
    let a_bytes = cfg.dtype.byte_size_of(t64 * tk64);
    let stage_bytes = 2 * a_bytes.next_multiple_of(128);
    let out_bytes = cfg.out_dtype.byte_size_of(t64 * t64);
    let tmem_cols = cfg.tile.next_power_of_two().clamp(32, 512);

    let mk_a_spec = |grid_axis: GridAxis| {
        if batched {
            if cfg.a_km {
                (
                    vec![1, tk64, t64],
                    vec![tk64, t64],
                    ["b", "k", "m"],
                    ["k", "m"],
                    vec![b64, cfg.k, cfg.m],
                    vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 },
                        TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tk64 },
                        TileDimMap { axis: 2, source: TileIndexSource::Grid(grid_axis), step: t64 },
                    ],
                )
            } else {
                (
                    vec![1, t64, tk64],
                    vec![t64, tk64],
                    ["b", "m", "k"],
                    ["m", "k"],
                    vec![b64, cfg.m, cfg.k],
                    vec![
                        TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 },
                        TileDimMap { axis: 1, source: TileIndexSource::Grid(grid_axis), step: t64 },
                        TileDimMap { axis: 2, source: TileIndexSource::Loop(0), step: tk64 },
                    ],
                )
            }
        } else if cfg.a_km {
            (
                vec![tk64, t64],
                vec![tk64, t64],
                ["k", "m", ""],
                ["k", "m"],
                vec![cfg.k, cfg.m],
                vec![
                    TileDimMap { axis: 0, source: TileIndexSource::Loop(0), step: tk64 },
                    TileDimMap { axis: 1, source: TileIndexSource::Grid(grid_axis), step: t64 },
                ],
            )
        } else {
            (
                vec![t64, tk64],
                vec![t64, tk64],
                ["m", "k", ""],
                ["m", "k"],
                vec![cfg.m, cfg.k],
                vec![
                    TileDimMap { axis: 0, source: TileIndexSource::Grid(grid_axis), step: t64 },
                    TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tk64 },
                ],
            )
        }
    };
    let (al_g, al_s, al_gn, al_sn, al_gs, al_maps) = mk_a_spec(GridAxis::Y);
    let (ar_g, ar_s, ar_gn, ar_sn, ar_gs, ar_maps) = mk_a_spec(GridAxis::X);
    let (c_g, c_gn, c_gs, c_maps) = if batched {
        (
            vec![1, t64, t64],
            &["b", "m", "n"][..],
            vec![b64, cfg.m, cfg.m],
            vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Z), step: 1 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: t64 },
                TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::X), step: t64 },
            ],
        )
    } else {
        (
            vec![t64, t64],
            &["m", "n"][..],
            vec![cfg.m, cfg.m],
            vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Y), step: t64 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: t64 },
            ],
        )
    };
    let gn_len = if batched { 3 } else { 2 };

    let mut al_smem = TensorView::row_major(3, cfg.dtype, al_s, &al_sn, MemorySpace::Smem, false);
    al_smem.swizzle = SwizzleMode::B128;
    let mut ar_smem = TensorView::row_major(4, cfg.dtype, ar_s, &ar_sn, MemorySpace::Smem, false);
    ar_smem.swizzle = SwizzleMode::B128;
    let acc_space = if cfg.use_tmem { MemorySpace::Tmem } else { MemorySpace::Smem };

    let mut views = vec![
        TensorView::row_major(0, cfg.dtype, al_g, &al_gn[..gn_len], MemorySpace::Gmem, false),
        TensorView::row_major(1, cfg.dtype, ar_g, &ar_gn[..gn_len], MemorySpace::Gmem, false),
        TensorView::row_major(2, cfg.out_dtype, c_g.clone(), c_gn, MemorySpace::Gmem, true),
        al_smem,
        ar_smem,
        TensorView::row_major(5, ScalarDType::F32, vec![t64, t64], &["m", "n"], acc_space, false),
    ];
    let mut tile_maps = vec![
        ViewTileMap { view_id: 0, global_shape: al_gs, mappings: al_maps },
        ViewTileMap { view_id: 1, global_shape: ar_gs, mappings: ar_maps },
        ViewTileMap { view_id: 2, global_shape: c_gs.clone(), mappings: c_maps.clone() },
    ];
    let acc_in = if cfg.accumulate {
        views[2].aliased_input = Some(6);
        views.push(TensorView::row_major(6, cfg.out_dtype, c_g, c_gn, MemorySpace::Gmem, false));
        tile_maps.push(ViewTileMap { view_id: 6, global_shape: c_gs, mappings: c_maps });
        Some(6u32)
    } else {
        None
    };

    let barriers = vec![
        BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
        BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
    ];
    let rings = vec![RingSpec {
        id: 0,
        space: MemorySpace::Smem,
        stages: cfg.stages,
        bytes_per_stage: stage_bytes,
        full_barrier: 0,
        empty_barrier: 1,
        producer_role: 0,
        consumer_role: 1,
    }];
    let roles = vec![
        RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: Some(40) },
        RoleSpec { id: 1, kind: RoleKind::Consumer, threads: cfg.consumer_threads, reg_target: Some(cfg.consumer_regs) },
    ];

    let mut ops = vec![
        ScheduleOp::BarrierInit { barrier: 0, role: 0 },
        ScheduleOp::BarrierInit { barrier: 1, role: 0 },
    ];
    if cfg.use_tmem {
        ops.push(ScheduleOp::TmemAlloc { alloc_id: 0, columns: tmem_cols, cta_group: 1, role: 1 });
    }
    let mut op_attachments = BTreeMap::new();
    let push_cycled = |ops: &mut Vec<ScheduleOp>, atts: &mut BTreeMap<usize, TileOpAttachment>, op: ScheduleOp| {
        atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: 0 });
        ops.push(op);
    };
    ops.push(ScheduleOp::LoopStart { trip_count_hint: k_tiles, role: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: 2 * a_bytes, masked_drain: false });
    op_attachments.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(0), drain: DrainMode::Store, defer_wait: false });
    ops.push(ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: Some(0), slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 });
    op_attachments.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(0), drain: DrainMode::Store, defer_wait: false });
    ops.push(ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: Some(0), slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 });

    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 1 });
    op_attachments.insert(
        ops.len(),
        TileOpAttachment::ProductAccum {
            transpose_lhs: cfg.a_km,
            transpose_rhs: !cfg.a_km,
            accumulate_after_first: true,
            defer_wait: true,
        },
    );
    ops.push(ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: cfg.tile, n: cfg.tile, k: cfg.tile_k, cta_group: 1, role: 1 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 0 });

    let drain_idx = ops.len();
    ops.push(ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: out_bytes, role: 1, multicast_mask: 0 });
    op_attachments.insert(
        drain_idx,
        TileOpAttachment::Drain(DrainMode::SymmetricMirror { acc_in, self_operand: true }),
    );
    if cfg.use_tmem {
        ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns: tmem_cols, cta_group: 1, role: 1 });
    }

    let schedule = KernelSchedule {
        name: cfg.name,
        family: KernelFamily::Gemm,
        variant: LaunchVariant::Main,
        precision: PrecisionMode::FastDefault,
        grid: [g_side, g_side, gz],
        block: [128 + cfg.consumer_threads, 1, 1],
        cluster: [1, 1, 1],
        cta_group: 1,
        roles,
        views,
        barriers,
        rings,
        ops,
        requires_gradient_barrier: false,
    };
    let prog = TiledProgram {
        schedule,
        grid_remap: GridRemap::Identity,
        tile_maps,
        op_attachments,
        shared_backing: BTreeMap::from([(1, 0)]),
        physical_layout: None,
    };
    crate::tile_graph::validate_tiled_program(&prog)?;
    Ok(prog)
}

// =================================================================================================
// 2. Chained / Shared-`X` Multi-Output GEMM: `Y_p[M, N_p] = X[M, K] @ W_p[N_p, K]^T (+ bias_p)`
// =================================================================================================

#[derive(Debug, Clone)]
pub struct ChainedGemmTiledConfig {
    pub name: String,
    pub m: u64,
    pub k: u64,
    pub n_dims: Vec<u64>,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub dtype: ScalarDType,
    pub out_dtype: ScalarDType,
    pub has_bias: bool,
    pub stage_space: MemorySpace,
    pub block_threads: u32,
}

/// Builds a verified [`TiledProgram`] for shared-`X` multi-output GEMM (`rime.chained_gemm`):
/// loads `X` into ONE shared on-chip tile and contracts `P >= 2` weights `W_0..W_{P-1}` with
/// independent widths `N_0..N_{P-1}` inside ONE K-loop.
pub fn build_tiled_chained_gemm_program(
    cfg: ChainedGemmTiledConfig,
) -> Result<TiledProgram, TiledProgramError> {
    let p_cnt = cfg.n_dims.len();
    if p_cnt < 2 || cfg.n_dims.contains(&0) || cfg.block_threads == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "ChainedGemm requires >= 2 positive output widths and positive block_threads".into(),
        });
    }
    let max_n = cfg.n_dims.iter().copied().max().unwrap_or(0);
    let (tm64, tn64, tk64) = (u64::from(cfg.tile_m), u64::from(cfg.tile_n), u64::from(cfg.tile_k));
    let gx = ceil_u32(cfg.m, tm64, 0, "ChainedGemm M")?;
    let gy = ceil_u32(max_n, tn64, 1, "ChainedGemm N")?;
    if tk64 == 0 || cfg.k == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "ChainedGemm requires positive K and tile_k".into(),
        });
    }
    let k_tiles = cfg.k.div_ceil(tk64);

    let mut views: Vec<TensorView> = Vec::new();
    let mut tile_maps: Vec<ViewTileMap> = Vec::new();
    let mut next_id = 0u32;
    let mut add_view = |dt, shape, names: &[&str], space, is_out| -> u32 {
        let id = next_id;
        next_id += 1;
        views.push(TensorView::row_major(id, dt, shape, names, space, is_out));
        id
    };

    let x_gmem = add_view(cfg.dtype, vec![tm64, tk64], &["m", "k"], MemorySpace::Gmem, false);
    tile_maps.push(ViewTileMap {
        view_id: x_gmem,
        global_shape: vec![cfg.m, cfg.k],
        mappings: vec![
            TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
            TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tk64 },
        ],
    });
    // Match `COMPOSITE_CHAINED_GEMM` operand order: `[X, W_0..W_{P-1}, bias_0..bias_{P-1}]`
    // followed by outputs `[Y_0..Y_{P-1}]`.
    let mut w_gmems = Vec::with_capacity(p_cnt);
    let mut b_gmems = Vec::with_capacity(p_cnt);
    let mut y_gmems = Vec::with_capacity(p_cnt);
    for &np in &cfg.n_dims {
        let w = add_view(cfg.dtype, vec![tn64, tk64], &["n", "k"], MemorySpace::Gmem, false);
        tile_maps.push(ViewTileMap {
            view_id: w,
            global_shape: vec![np, cfg.k],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
                TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tk64 },
            ],
        });
        w_gmems.push(w);
    }
    if cfg.has_bias {
        for &np in &cfg.n_dims {
            let b = add_view(ScalarDType::F32, vec![np], &["n"], MemorySpace::Gmem, false);
            b_gmems.push(b);
        }
    }
    for &np in &cfg.n_dims {
        let y = add_view(cfg.out_dtype, vec![tm64, tn64], &["m", "n"], MemorySpace::Gmem, true);
        tile_maps.push(ViewTileMap {
            view_id: y,
            global_shape: vec![cfg.m, np],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        });
        y_gmems.push(y);
    }

    let x_smem = add_view(cfg.dtype, vec![tm64, tk64], &["m", "k"], cfg.stage_space, false);
    let part_smem = add_view(ScalarDType::F32, vec![tm64, tn64], &["m", "n"], cfg.stage_space, false);
    let scan_smem = add_view(ScalarDType::F32, vec![tm64, tn64], &["m", "n"], cfg.stage_space, false);
    let mut w_smems = Vec::with_capacity(p_cnt);
    let mut st_smems = Vec::with_capacity(p_cnt);
    for _ in 0..p_cnt {
        w_smems.push(add_view(cfg.dtype, vec![tn64, tk64], &["n", "k"], cfg.stage_space, false));
        st_smems.push(add_view(ScalarDType::F32, vec![tm64, tn64], &["m", "n"], cfg.stage_space, false));
    }

    let hook_out_dt = match cfg.out_dtype {
        ScalarDType::Bf16 => crate::hook_ir::Dtype::Bf16,
        ScalarDType::F16 => crate::hook_ir::Dtype::F16,
        ScalarDType::F32 => crate::hook_ir::Dtype::F32,
        other => {
            return Err(TiledProgramError::InvalidGlobalShape {
                view: 0,
                detail: format!("ChainedGemm unsupported output dtype {other:?}"),
            });
        }
    };
    let bias_hook_canonical = if cfg.has_bias {
        let mut b = crate::hook_ir::Builder::new(1);
        let lane = b.lane(0).map_err(|e| TiledProgramError::InvalidGlobalShape { view: 0, detail: format!("{e}") })?;
        let side = b
            .side(crate::hook_ir::Dtype::F32, crate::hook_ir::Index::COL)
            .map_err(|e| TiledProgramError::InvalidGlobalShape { view: 0, detail: format!("{e}") })?;
        let sum = b
            .binary(crate::hook_ir::Binary::Add, lane, side)
            .map_err(|e| TiledProgramError::InvalidGlobalShape { view: 0, detail: format!("{e}") })?;
        b.output(sum, hook_out_dt)
            .map_err(|e| TiledProgramError::InvalidGlobalShape { view: 0, detail: format!("{e}") })?;
        Some(
            b.finish()
                .map_err(|e| TiledProgramError::InvalidGlobalShape { view: 0, detail: format!("{e}") })?
                .canonical(),
        )
    } else {
        None
    };

    let a_bytes = cfg.dtype.byte_size_of(tm64 * tk64);
    let b_bytes = cfg.dtype.byte_size_of(tn64 * tk64);
    let c_bytes = cfg.out_dtype.byte_size_of(tm64 * tn64);
    let mut ops = Vec::new();
    for &st in &st_smems {
        ops.push(ScheduleOp::GenericStore { dst: st, space: cfg.stage_space, role: 0 });
    }
    if cfg.stage_space == MemorySpace::Smem {
        ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
    }
    ops.push(ScheduleOp::LoopStart { trip_count_hint: k_tiles, role: 0 });
    ops.push(ScheduleOp::AsyncCopy { src: x_gmem, dst: x_smem, ring: None, slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 });
    let mut op_attachments = BTreeMap::new();
    // Issue all weight copies alongside `X` before any `Product` so all `P + 1` async loads
    // overlap in flight with zero cross-weight `NeededWaits` serialization.
    for p in 0..p_cnt {
        let narrower = cfg.n_dims[p] < max_n;
        let w_copy_idx = ops.len();
        ops.push(ScheduleOp::AsyncCopy { src: w_gmems[p], dst: w_smems[p], ring: None, slot: 0, bytes: b_bytes, role: 0, multicast_mask: 0 });
        if narrower {
            op_attachments.insert(w_copy_idx, TileOpAttachment::PredicatedOob);
        }
    }
    for p in 0..p_cnt {
        let prod_idx = ops.len();
        ops.push(ScheduleOp::Product {
            lhs: x_smem,
            rhs: w_smems[p],
            acc: part_smem,
            m: cfg.tile_m,
            n: cfg.tile_n,
            k: cfg.tile_k,
            cta_group: 1,
            role: 0,
        });
        op_attachments.insert(
            prod_idx,
            TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true },
        );
        ops.push(ScheduleOp::ScanStep {
            state: st_smems[p],
            input: part_smem,
            output: scan_smem,
            role: 0,
        });
    }
    ops.push(ScheduleOp::LoopEnd { role: 0 });
    for p in 0..p_cnt {
        let narrower = cfg.n_dims[p] < max_n;
        if let Some(ref canon) = bias_hook_canonical {
            let ew_idx = ops.len();
            ops.push(ScheduleOp::elementwise(vec![st_smems[p], b_gmems[p]], y_gmems[p], 0));
            op_attachments.insert(
                ew_idx,
                TileOpAttachment::Hook { program_canonical: canon.clone() },
            );
        } else if cfg.out_dtype == ScalarDType::F32 {
            let store_idx = ops.len();
            ops.push(ScheduleOp::AsyncCopy {
                src: st_smems[p],
                dst: y_gmems[p],
                ring: None,
                slot: 0,
                bytes: c_bytes,
                role: 0,
                multicast_mask: 0,
            });
            if narrower {
                op_attachments.insert(store_idx, TileOpAttachment::PredicatedOob);
            }
        } else {
            let store_idx = ops.len();
            ops.push(ScheduleOp::elementwise(vec![st_smems[p]], y_gmems[p], 0));
            if narrower {
                op_attachments.insert(store_idx, TileOpAttachment::PredicatedOob);
            }
        }
    }

    tiled_program(
        cfg.name,
        (KernelFamily::Gemm, LaunchVariant::Main),
        [gx, gy, 1],
        cfg.block_threads,
        views,
        ops,
        GridRemap::Identity,
        tile_maps,
        op_attachments,
    )
}

/// Configuration for warp-specialized, multi-stage rolling TMA + `RingCycle` shared-`X`
/// multi-output GEMM (`rime.chained_gemm`) on Hopper/Blackwell.
#[derive(Debug, Clone)]
pub struct ChainedGemmPipelinedConfig {
    pub name: String,
    pub m: u64,
    pub k: u64,
    pub n_dims: Vec<u64>,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u32,
    pub dtype: ScalarDType,
    pub out_dtype: ScalarDType,
    pub has_bias: bool,
    pub use_tmem: bool,
    pub consumer_threads: u32,
    pub consumer_regs: u32,
}

/// Builds a verified warp-specialized TMA + `RingCycle` [`TiledProgram`] for shared-`X`
/// multi-output GEMM (`rime.chained_gemm`): loads `X` once per K-stage alongside `P` weights
/// into Ring 0, accumulates all `P` products in disjoint TMEM slices (Blackwell) or SMEM states
/// (Hopper), and applies optional per-output bias directly via `TileOpAttachment::Hook`.
pub fn build_tiled_chained_gemm_pipelined_program(
    cfg: ChainedGemmPipelinedConfig,
) -> Result<TiledProgram, TiledProgramError> {
    let p_cnt = cfg.n_dims.len();
    if p_cnt < 2
        || cfg.n_dims.contains(&0)
        || cfg.stages == 0
        || cfg.tile_m == 0
        || cfg.tile_n == 0
        || cfg.tile_k == 0
        || cfg.k == 0
    {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "ChainedGemmPipelined requires >= 2 outputs and positive stages/dims".into(),
        });
    }
    let max_n = cfg.n_dims.iter().copied().max().unwrap_or(0);
    let (tm64, tn64, tk64) = (u64::from(cfg.tile_m), u64::from(cfg.tile_n), u64::from(cfg.tile_k));
    let gx = ceil_u32(cfg.m, tm64, 0, "ChainedGemmPipelined M")?;
    let gy = ceil_u32(max_n, tn64, 1, "ChainedGemmPipelined N")?;
    let k_tiles = cfg.k.div_ceil(tk64);
    let a_bytes = cfg.dtype.byte_size_of(tm64 * tk64);
    let b_bytes = cfg.dtype.byte_size_of(tn64 * tk64);
    let c_bytes = cfg.out_dtype.byte_size_of(tm64 * tn64);
    let stage_bytes =
        a_bytes.next_multiple_of(128) + (p_cnt as u64) * b_bytes.next_multiple_of(128);
    let total_tmem_cols = ((p_cnt as u32) * cfg.tile_n).next_power_of_two().clamp(32, 512);

    let mut views: Vec<TensorView> = Vec::new();
    let mut tile_maps: Vec<ViewTileMap> = Vec::new();
    let mut next_id = 0u32;
    let mut add_view = |dt, shape, names: &[&str], space, is_out, swizzle| -> u32 {
        let id = next_id;
        next_id += 1;
        let mut tv = TensorView::row_major(id, dt, shape, names, space, is_out);
        tv.swizzle = swizzle;
        views.push(tv);
        id
    };

    let x_gmem = add_view(cfg.dtype, vec![tm64, tk64], &["m", "k"], MemorySpace::Gmem, false, SwizzleMode::None);
    tile_maps.push(ViewTileMap {
        view_id: x_gmem,
        global_shape: vec![cfg.m, cfg.k],
        mappings: vec![
            TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
            TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tk64 },
        ],
    });
    let mut w_gmems = Vec::with_capacity(p_cnt);
    let mut b_gmems = Vec::with_capacity(p_cnt);
    let mut y_gmems = Vec::with_capacity(p_cnt);
    for &np in &cfg.n_dims {
        let w = add_view(cfg.dtype, vec![tn64, tk64], &["n", "k"], MemorySpace::Gmem, false, SwizzleMode::None);
        tile_maps.push(ViewTileMap {
            view_id: w,
            global_shape: vec![np, cfg.k],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
                TileDimMap { axis: 1, source: TileIndexSource::Loop(0), step: tk64 },
            ],
        });
        w_gmems.push(w);
    }
    if cfg.has_bias {
        for &np in &cfg.n_dims {
            b_gmems.push(add_view(ScalarDType::F32, vec![np], &["n"], MemorySpace::Gmem, false, SwizzleMode::None));
        }
    }
    for &np in &cfg.n_dims {
        let y = add_view(cfg.out_dtype, vec![tm64, tn64], &["m", "n"], MemorySpace::Gmem, true, SwizzleMode::None);
        tile_maps.push(ViewTileMap {
            view_id: y,
            global_shape: vec![cfg.m, np],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        });
        y_gmems.push(y);
    }

    let x_smem = add_view(cfg.dtype, vec![tm64, tk64], &["m", "k"], MemorySpace::Smem, false, SwizzleMode::B128);
    let (part_smem_opt, scan_smem_opt) = if cfg.use_tmem {
        (None, None)
    } else {
        (
            Some(add_view(ScalarDType::F32, vec![tm64, tn64], &["m", "n"], MemorySpace::Smem, false, SwizzleMode::None)),
            Some(add_view(ScalarDType::F32, vec![tm64, tn64], &["m", "n"], MemorySpace::Smem, false, SwizzleMode::None)),
        )
    };
    let mut w_smems = Vec::with_capacity(p_cnt);
    let mut acc_views = Vec::with_capacity(p_cnt);
    for _ in 0..p_cnt {
        w_smems.push(add_view(cfg.dtype, vec![tn64, tk64], &["n", "k"], MemorySpace::Smem, false, SwizzleMode::B128));
        if cfg.use_tmem {
            acc_views.push(add_view(ScalarDType::F32, vec![tm64, tn64], &["m", "n"], MemorySpace::Tmem, false, SwizzleMode::None));
        } else {
            acc_views.push(add_view(ScalarDType::F32, vec![tm64, tn64], &["m", "n"], MemorySpace::Smem, false, SwizzleMode::None));
        }
    }

    let hook_out_dt = match cfg.out_dtype {
        ScalarDType::Bf16 => crate::hook_ir::Dtype::Bf16,
        ScalarDType::F16 => crate::hook_ir::Dtype::F16,
        ScalarDType::F32 => crate::hook_ir::Dtype::F32,
        other => {
            return Err(TiledProgramError::InvalidGlobalShape {
                view: 0,
                detail: format!("ChainedGemmPipelined unsupported output dtype {other:?}"),
            });
        }
    };
    let bias_hook_canonical = if cfg.has_bias {
        let mut b = crate::hook_ir::Builder::new(1);
        let lane = b.lane(0).map_err(|e| TiledProgramError::InvalidGlobalShape { view: 0, detail: format!("{e}") })?;
        let side = b
            .side(crate::hook_ir::Dtype::F32, crate::hook_ir::Index::COL)
            .map_err(|e| TiledProgramError::InvalidGlobalShape { view: 0, detail: format!("{e}") })?;
        let sum = b
            .binary(crate::hook_ir::Binary::Add, lane, side)
            .map_err(|e| TiledProgramError::InvalidGlobalShape { view: 0, detail: format!("{e}") })?;
        b.output(sum, hook_out_dt)
            .map_err(|e| TiledProgramError::InvalidGlobalShape { view: 0, detail: format!("{e}") })?;
        Some(
            b.finish()
                .map_err(|e| TiledProgramError::InvalidGlobalShape { view: 0, detail: format!("{e}") })?
                .canonical(),
        )
    } else {
        None
    };

    let barriers = vec![
        BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
        BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
    ];
    let rings = vec![RingSpec {
        id: 0,
        space: MemorySpace::Smem,
        stages: cfg.stages,
        bytes_per_stage: stage_bytes,
        full_barrier: 0,
        empty_barrier: 1,
        producer_role: 0,
        consumer_role: 1,
    }];
    let roles = vec![
        RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: Some(40) },
        RoleSpec { id: 1, kind: RoleKind::Consumer, threads: cfg.consumer_threads, reg_target: Some(cfg.consumer_regs) },
    ];

    let mut ops = vec![
        ScheduleOp::BarrierInit { barrier: 0, role: 0 },
        ScheduleOp::BarrierInit { barrier: 1, role: 0 },
    ];
    if cfg.use_tmem {
        ops.push(ScheduleOp::TmemAlloc { alloc_id: 0, columns: total_tmem_cols, cta_group: 1, role: 1 });
    } else {
        for &st in &acc_views {
            ops.push(ScheduleOp::GenericStore { dst: st, space: MemorySpace::Smem, role: 1 });
        }
        ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 1 });
    }
    let mut op_attachments = BTreeMap::new();
    let push_cycled = |ops: &mut Vec<ScheduleOp>, atts: &mut BTreeMap<usize, TileOpAttachment>, op: ScheduleOp| {
        atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: 0 });
        ops.push(op);
    };
    let tx_total = a_bytes + (p_cnt as u64) * b_bytes;
    ops.push(ScheduleOp::LoopStart { trip_count_hint: k_tiles, role: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: tx_total, masked_drain: false });
    op_attachments.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(0), drain: DrainMode::Store, defer_wait: false });
    ops.push(ScheduleOp::AsyncCopy { src: x_gmem, dst: x_smem, ring: Some(0), slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 });
    for p in 0..p_cnt {
        op_attachments.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(0), drain: DrainMode::Store, defer_wait: false });
        ops.push(ScheduleOp::AsyncCopy { src: w_gmems[p], dst: w_smems[p], ring: Some(0), slot: 0, bytes: b_bytes, role: 0, multicast_mask: 0 });
    }
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 });

    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 1 });
    for p in 0..p_cnt {
        if cfg.use_tmem {
            op_attachments.insert(
                ops.len(),
                TileOpAttachment::ProductAccum {
                    transpose_lhs: false,
                    transpose_rhs: true,
                    accumulate_after_first: true,
                    defer_wait: true,
                },
            );
            ops.push(ScheduleOp::Product {
                lhs: x_smem,
                rhs: w_smems[p],
                acc: acc_views[p],
                m: cfg.tile_m,
                n: cfg.tile_n,
                k: cfg.tile_k,
                cta_group: 1,
                role: 1,
            });
        } else {
            let part_smem = part_smem_opt.expect("Hopper shared partial SMEM");
            let scan_smem = scan_smem_opt.expect("Hopper shared scan SMEM");
            op_attachments.insert(
                ops.len(),
                TileOpAttachment::Product { transpose_lhs: false, transpose_rhs: true },
            );
            ops.push(ScheduleOp::Product {
                lhs: x_smem,
                rhs: w_smems[p],
                acc: part_smem,
                m: cfg.tile_m,
                n: cfg.tile_n,
                k: cfg.tile_k,
                cta_group: 1,
                role: 1,
            });
            ops.push(ScheduleOp::ScanStep {
                state: acc_views[p],
                input: part_smem,
                output: scan_smem,
                role: 1,
            });
        }
    }
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 0 });

    for p in 0..p_cnt {
        let narrower = cfg.n_dims[p] < max_n;
        if let Some(ref canon) = bias_hook_canonical {
            let ew_idx = ops.len();
            ops.push(ScheduleOp::elementwise(vec![acc_views[p], b_gmems[p]], y_gmems[p], 1));
            op_attachments.insert(ew_idx, TileOpAttachment::Hook { program_canonical: canon.clone() });
        } else if cfg.use_tmem || cfg.out_dtype == ScalarDType::F32 {
            let store_idx = ops.len();
            ops.push(ScheduleOp::AsyncCopy {
                src: acc_views[p],
                dst: y_gmems[p],
                ring: None,
                slot: 0,
                bytes: c_bytes,
                role: 1,
                multicast_mask: 0,
            });
            if narrower {
                op_attachments.insert(store_idx, TileOpAttachment::PredicatedOob);
            }
        } else {
            let store_idx = ops.len();
            ops.push(ScheduleOp::elementwise(vec![acc_views[p]], y_gmems[p], 1));
            if narrower {
                op_attachments.insert(store_idx, TileOpAttachment::PredicatedOob);
            }
        }
    }
    if cfg.use_tmem {
        ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns: total_tmem_cols, cta_group: 1, role: 1 });
    }

    let schedule = KernelSchedule {
        name: cfg.name,
        family: KernelFamily::Gemm,
        variant: LaunchVariant::Main,
        precision: PrecisionMode::FastDefault,
        grid: [gx, gy, 1],
        block: [128 + cfg.consumer_threads, 1, 1],
        cluster: [1, 1, 1],
        cta_group: 1,
        roles,
        views,
        barriers,
        rings,
        ops,
        requires_gradient_barrier: false,
    };
    let prog = TiledProgram {
        schedule,
        grid_remap: GridRemap::Identity,
        tile_maps,
        op_attachments,
        shared_backing: BTreeMap::new(),
        physical_layout: None,
    };
    crate::tile_graph::validate_tiled_program(&prog)?;
    Ok(prog)
}

// =================================================================================================
// 3. 3D Batched GEMM with zero-copy `B` broadcast (`GridDiv`) and optional Split-K
// =================================================================================================

#[derive(Debug, Clone)]
pub struct BatchedGemmTiledConfig {
    pub name: String,
    pub batch: u32,
    pub b_batch: u32,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub splits: u32,
    pub ordered_partials: bool,
    pub dtype: ScalarDType,
    pub out_dtype: ScalarDType,
    pub a_km: bool,
    pub b_kn: bool,
    pub epilogue_hook: Option<String>,
    pub hook_sides: Vec<(ScalarDType, Vec<u64>, bool)>,
    pub stage_space: MemorySpace,
    pub block_threads: u32,
    pub grid_remap: GridRemap,
}

/// Builds a verified [`TiledProgram`] for 3D Batched GEMM (`rime.batched_gemm`) supporting
/// arbitrary `a_km`/`b_kn` layouts, zero-copy `B[b / (batch / b_batch), ...]` broadcast via
/// [`TileIndexSource::GridDiv`], atomic/ordered Split-K, and arbitrary fused `rime-hooks` epilogues.
pub fn build_tiled_batched_gemm_program(
    cfg: BatchedGemmTiledConfig,
) -> Result<TiledProgram, TiledProgramError> {
    let bb = if cfg.b_batch == 0 { cfg.batch } else { cfg.b_batch };
    let splits = cfg.splits.max(1);
    if cfg.batch == 0 || bb == 0 || bb > cfg.batch || !cfg.batch.is_multiple_of(bb) || cfg.block_threads == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 1,
            detail: format!("BatchedGemm invalid batch={} b_batch={bb}", cfg.batch),
        });
    }
    let b_div = cfg.batch / bb;
    let (tm64, tn64, tk64) = (u64::from(cfg.tile_m), u64::from(cfg.tile_n), u64::from(cfg.tile_k));
    let gx = ceil_u32(cfg.m, tm64, 0, "BatchedGemm M")?;
    let gy = ceil_u32(cfg.n, tn64, 1, "BatchedGemm N")?;
    if tk64 == 0 || cfg.k == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "BatchedGemm requires positive K and tile_k".into(),
        });
    }
    let total_k_tiles = cfg.k.div_ceil(tk64);
    let k_tiles = total_k_tiles.div_ceil(u64::from(splits));
    let k_split_step = k_tiles * tk64;
    let b64 = u64::from(cfg.batch);
    let bb64 = u64::from(bb);
    let gz = cfg.batch.checked_mul(splits).ok_or_else(|| TiledProgramError::InvalidGlobalShape {
        view: 0,
        detail: "BatchedGemm grid.z overflow".into(),
    })?;
    let a_z_src = if splits > 1 {
        TileIndexSource::GridDiv { axis: GridAxis::Z, div: splits }
    } else {
        TileIndexSource::Grid(GridAxis::Z)
    };
    let b_z_div = splits * b_div;
    let b_z_src = if b_z_div > 1 {
        TileIndexSource::GridDiv { axis: GridAxis::Z, div: b_z_div }
    } else {
        TileIndexSource::Grid(GridAxis::Z)
    };
    let k_maps = |axis: usize| {
        let mut ms = vec![TileDimMap { axis, source: TileIndexSource::Loop(0), step: tk64 }];
        if splits > 1 {
            ms.push(TileDimMap {
                axis,
                source: TileIndexSource::GridMod { axis: GridAxis::Z, modulus: splits },
                step: k_split_step,
            });
        }
        ms
    };

    let (a_g, a_s, a_gn, a_sn, a_gs, mut a_maps) = if cfg.a_km {
        (
            vec![1, tk64, tm64],
            vec![tk64, tm64],
            ["b", "k", "m"],
            ["k", "m"],
            vec![b64, cfg.k, cfg.m],
            vec![
                TileDimMap { axis: 0, source: a_z_src, step: 1 },
                TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
            ],
        )
    } else {
        (
            vec![1, tm64, tk64],
            vec![tm64, tk64],
            ["b", "m", "k"],
            ["m", "k"],
            vec![b64, cfg.m, cfg.k],
            vec![
                TileDimMap { axis: 0, source: a_z_src, step: 1 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
            ],
        )
    };
    a_maps.extend(k_maps(if cfg.a_km { 1 } else { 2 }));
    let (b_g, b_s, b_gn, b_sn, b_gs, mut b_maps) = if cfg.b_kn {
        (
            vec![1, tk64, tn64],
            vec![tk64, tn64],
            ["b", "k", "n"],
            ["k", "n"],
            vec![bb64, cfg.k, cfg.n],
            vec![
                TileDimMap { axis: 0, source: b_z_src, step: 1 },
                TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        )
    } else {
        (
            vec![1, tn64, tk64],
            vec![tn64, tk64],
            ["b", "n", "k"],
            ["n", "k"],
            vec![bb64, cfg.n, cfg.k],
            vec![
                TileDimMap { axis: 0, source: b_z_src, step: 1 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        )
    };
    b_maps.extend(k_maps(if cfg.b_kn { 1 } else { 2 }));

    let atomic_split = splits > 1 && !cfg.ordered_partials;
    let c_batch = if cfg.ordered_partials && splits > 1 { u64::from(gz) } else { b64 };
    let c_z_src = if cfg.ordered_partials && splits > 1 {
        TileIndexSource::Grid(GridAxis::Z)
    } else {
        a_z_src
    };
    let mut c_view = TensorView::row_major(2, cfg.out_dtype, vec![1, tm64, tn64], &["b", "m", "n"], MemorySpace::Gmem, true);
    let k_major_only = matches!(cfg.dtype, ScalarDType::F8E4M3 | ScalarDType::F8E5M2 | ScalarDType::F32)
        && cfg.stage_space == MemorySpace::Smem;
    let mut a_smem = TensorView::row_major(3, cfg.dtype, a_s, &a_sn, cfg.stage_space, false);
    if k_major_only && cfg.a_km {
        a_smem.major_to_minor = vec![1, 0];
    }
    let mut b_smem = TensorView::row_major(4, cfg.dtype, b_s, &b_sn, cfg.stage_space, false);
    if k_major_only && cfg.b_kn {
        b_smem.major_to_minor = vec![1, 0];
    }
    let mut views = vec![
        TensorView::row_major(0, cfg.dtype, a_g, &a_gn, MemorySpace::Gmem, false),
        TensorView::row_major(1, cfg.dtype, b_g, &b_gn, MemorySpace::Gmem, false),
        c_view.clone(),
        a_smem,
        b_smem,
        TensorView::row_major(5, ScalarDType::F32, vec![tm64, tn64], &["m", "n"], cfg.stage_space, false),
        TensorView::row_major(6, ScalarDType::F32, vec![tm64, tn64], &["m", "n"], cfg.stage_space, false),
        TensorView::row_major(7, ScalarDType::F32, vec![tm64, tn64], &["m", "n"], cfg.stage_space, false),
    ];
    let c_mappings = vec![
        TileDimMap { axis: 0, source: c_z_src, step: 1 },
        TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
        TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
    ];
    let mut tile_maps = vec![
        ViewTileMap { view_id: 0, global_shape: a_gs, mappings: a_maps },
        ViewTileMap { view_id: 1, global_shape: b_gs, mappings: b_maps },
        ViewTileMap {
            view_id: 2,
            global_shape: vec![c_batch, cfg.m, cfg.n],
            mappings: c_mappings.clone(),
        },
    ];
    let mut next_id = 8u32;
    let mut side_ids = Vec::with_capacity(cfg.hook_sides.len());
    for (sdt, sshape, aliased) in &cfg.hook_sides {
        let id = next_id;
        next_id += 1;
        let names: &[&str] = match sshape.len() {
            1 => &["n"],
            2 => &["b", "n"],
            _ => &["b", "m", "n"],
        };
        if *aliased {
            views.push(TensorView::row_major(id, *sdt, vec![1, tm64, tn64], names, MemorySpace::Gmem, false));
            tile_maps.push(ViewTileMap {
                view_id: id,
                global_shape: sshape.clone(),
                mappings: c_mappings.clone(),
            });
            c_view.aliased_input = Some(id);
            views[2] = c_view.clone();
        } else {
            views.push(TensorView::row_major(id, *sdt, sshape.clone(), names, MemorySpace::Gmem, false));
        }
        side_ids.push(id);
    }

    let a_bytes = cfg.dtype.byte_size_of(tm64 * tk64);
    let b_bytes = cfg.dtype.byte_size_of(tn64 * tk64);
    let c_bytes = ScalarDType::F32.byte_size_of(tm64 * tn64);
    let mut ops = vec![ScheduleOp::GenericStore { dst: 5, space: cfg.stage_space, role: 0 }];
    if cfg.stage_space == MemorySpace::Smem {
        ops.push(ScheduleOp::ProxyFence { space: MemorySpace::Smem, scope: Scope::Cta, role: 0 });
    }
    ops.push(ScheduleOp::LoopStart { trip_count_hint: k_tiles, role: 0 });
    let a_cp_idx = ops.len();
    ops.push(ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: None, slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 });
    let b_cp_idx = ops.len();
    ops.push(ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: None, slot: 0, bytes: b_bytes, role: 0, multicast_mask: 0 });
    let prod_idx = ops.len();
    ops.push(ScheduleOp::Product { lhs: 3, rhs: 4, acc: 6, m: cfg.tile_m, n: cfg.tile_n, k: cfg.tile_k, cta_group: 1, role: 0 });
    ops.push(ScheduleOp::ScanStep { state: 5, input: 6, output: 7, role: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 0 });
    let mut op_attachments = BTreeMap::new();
    if splits > 1 {
        op_attachments.insert(a_cp_idx, TileOpAttachment::PredicatedOob);
        op_attachments.insert(b_cp_idx, TileOpAttachment::PredicatedOob);
    }
    if cfg.a_km || !cfg.b_kn {
        op_attachments.insert(
            prod_idx,
            TileOpAttachment::Product {
                transpose_lhs: cfg.a_km,
                transpose_rhs: !cfg.b_kn,
            },
        );
    }
    if let Some(canon) = cfg.epilogue_hook {
        let mut ew_in = vec![5];
        ew_in.extend(side_ids);
        let ew_idx = ops.len();
        ops.push(ScheduleOp::elementwise(ew_in, 2, 0));
        op_attachments.insert(ew_idx, TileOpAttachment::Hook { program_canonical: canon });
    } else if cfg.out_dtype == ScalarDType::F32 {
        let drain_idx = ops.len();
        ops.push(ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: c_bytes, role: 0, multicast_mask: 0 });
        if atomic_split {
            op_attachments.insert(drain_idx, TileOpAttachment::Drain(DrainMode::ReduceAdd));
        }
    } else {
        ops.push(ScheduleOp::elementwise(vec![5], 2, 0));
    }

    tiled_program(
        cfg.name,
        (KernelFamily::Gemm, LaunchVariant::Main),
        [gx, gy, gz],
        cfg.block_threads,
        views,
        ops,
        cfg.grid_remap,
        tile_maps,
        op_attachments,
    )
}

/// Configuration for warp-specialized, multi-stage rolling 3D TMA + `RingCycle` Batched GEMM
/// (`rime.batched_gemm`) supporting GQA `b_batch` broadcast, `a_km`/`b_kn` layouts, atomic or
/// ordered Split-K, chunked `B128` 3D TMA Store, and arbitrary fused `rime-hooks` epilogues.
#[derive(Debug, Clone)]
pub struct BatchedGemmPipelinedConfig {
    pub name: String,
    pub batch: u32,
    pub b_batch: u32,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u32,
    pub splits: u32,
    /// When `true` with `splits > 1`, stores disjoint `[batch * splits, M, N]` F32 partials for
    /// deterministic 2-launch reduction instead of atomic `DrainMode::ReduceAdd`.
    pub ordered_partials: bool,
    pub dtype: ScalarDType,
    pub out_dtype: ScalarDType,
    pub a_km: bool,
    pub b_kn: bool,
    pub use_tmem: bool,
    pub use_tma_store: bool,
    pub consumer_threads: u32,
    pub consumer_regs: u32,
    /// Optional canonical `rime-hooks` epilogue program applied directly to the F32 accumulator.
    pub epilogue_hook: Option<String>,
    /// Side operand specs `(dtype, global_shape, aliased_with_output)` matching `epilogue_hook`.
    pub hook_sides: Vec<(ScalarDType, Vec<u64>, bool)>,
    pub grid_remap: GridRemap,
}

/// Builds a verified warp-specialized 3D TMA + `RingCycle` [`TiledProgram`] for 3D Batched GEMM.
pub fn build_tiled_batched_gemm_pipelined_program(
    cfg: BatchedGemmPipelinedConfig,
) -> Result<TiledProgram, TiledProgramError> {
    let bb = if cfg.b_batch == 0 { cfg.batch } else { cfg.b_batch };
    let splits = cfg.splits.max(1);
    if cfg.batch == 0
        || bb == 0
        || bb > cfg.batch
        || !cfg.batch.is_multiple_of(bb)
        || cfg.stages == 0
        || cfg.tile_m == 0
        || cfg.tile_n == 0
        || cfg.tile_k == 0
        || cfg.k == 0
    {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: format!("BatchedGemmPipelined invalid batch={}/b_batch={bb}/stages={}", cfg.batch, cfg.stages),
        });
    }
    let b_div = cfg.batch / bb;
    let (tm64, tn64, tk64) = (u64::from(cfg.tile_m), u64::from(cfg.tile_n), u64::from(cfg.tile_k));
    let gx = ceil_u32(cfg.m, tm64, 0, "BatchedGemmPipelined M")?;
    let gy = ceil_u32(cfg.n, tn64, 1, "BatchedGemmPipelined N")?;
    let total_k_tiles = cfg.k.div_ceil(tk64);
    let k_tiles_per_split = total_k_tiles.div_ceil(u64::from(splits));
    let k_split_step = k_tiles_per_split * tk64;
    let b64 = u64::from(cfg.batch);
    let bb64 = u64::from(bb);
    let gz = cfg.batch.checked_mul(splits).ok_or_else(|| TiledProgramError::InvalidGlobalShape {
        view: 0,
        detail: "BatchedGemmPipelined grid.z overflow".into(),
    })?;
    let a_z_src = if splits > 1 {
        TileIndexSource::GridDiv { axis: GridAxis::Z, div: splits }
    } else {
        TileIndexSource::Grid(GridAxis::Z)
    };
    let b_z_div = splits * b_div;
    let b_z_src = if b_z_div > 1 {
        TileIndexSource::GridDiv { axis: GridAxis::Z, div: b_z_div }
    } else {
        TileIndexSource::Grid(GridAxis::Z)
    };
    let k_maps = |axis: usize| {
        let mut ms = vec![TileDimMap { axis, source: TileIndexSource::Loop(0), step: tk64 }];
        if splits > 1 {
            ms.push(TileDimMap {
                axis,
                source: TileIndexSource::GridMod { axis: GridAxis::Z, modulus: splits },
                step: k_split_step,
            });
        }
        ms
    };
    let (a_g, a_s, a_gn, a_sn, a_gs, mut a_maps) = if cfg.a_km {
        (
            vec![1, tk64, tm64],
            vec![tk64, tm64],
            ["b", "k", "m"],
            ["k", "m"],
            vec![b64, cfg.k, cfg.m],
            vec![
                TileDimMap { axis: 0, source: a_z_src, step: 1 },
                TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
            ],
        )
    } else {
        (
            vec![1, tm64, tk64],
            vec![tm64, tk64],
            ["b", "m", "k"],
            ["m", "k"],
            vec![b64, cfg.m, cfg.k],
            vec![
                TileDimMap { axis: 0, source: a_z_src, step: 1 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
            ],
        )
    };
    a_maps.extend(k_maps(if cfg.a_km { 1 } else { 2 }));
    let (b_g, b_s, b_gn, b_sn, b_gs, mut b_maps) = if cfg.b_kn {
        (
            vec![1, tk64, tn64],
            vec![tk64, tn64],
            ["b", "k", "n"],
            ["k", "n"],
            vec![bb64, cfg.k, cfg.n],
            vec![
                TileDimMap { axis: 0, source: b_z_src, step: 1 },
                TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        )
    } else {
        (
            vec![1, tn64, tk64],
            vec![tn64, tk64],
            ["b", "n", "k"],
            ["n", "k"],
            vec![bb64, cfg.n, cfg.k],
            vec![
                TileDimMap { axis: 0, source: b_z_src, step: 1 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        )
    };
    b_maps.extend(k_maps(if cfg.b_kn { 1 } else { 2 }));

    let a_bytes = cfg.dtype.byte_size_of(tm64 * tk64);
    let b_bytes = cfg.dtype.byte_size_of(tn64 * tk64);
    let stage_bytes = a_bytes.next_multiple_of(128) + b_bytes.next_multiple_of(128);
    let tmem_cols = cfg.tile_n.next_power_of_two().clamp(32, 512);
    let out_bytes = cfg.out_dtype.byte_size_of(tm64 * tn64);
    let atomic_split = splits > 1 && !cfg.ordered_partials;

    let mut a_smem = TensorView::row_major(3, cfg.dtype, a_s, &a_sn, MemorySpace::Smem, false);
    a_smem.swizzle = SwizzleMode::B128;
    let mut b_smem = TensorView::row_major(4, cfg.dtype, b_s, &b_sn, MemorySpace::Smem, false);
    b_smem.swizzle = SwizzleMode::B128;

    let c_batch = if cfg.ordered_partials && splits > 1 { u64::from(gz) } else { b64 };
    let c_z_src = if cfg.ordered_partials && splits > 1 {
        TileIndexSource::Grid(GridAxis::Z)
    } else {
        a_z_src
    };
    let mut c_view = TensorView::row_major(2, cfg.out_dtype, vec![1, tm64, tn64], &["b", "m", "n"], MemorySpace::Gmem, true);

    let mut views = vec![
        TensorView::row_major(0, cfg.dtype, a_g, &a_gn, MemorySpace::Gmem, false),
        TensorView::row_major(1, cfg.dtype, b_g, &b_gn, MemorySpace::Gmem, false),
        c_view.clone(),
        a_smem,
        b_smem,
    ];
    let c_mappings = vec![
        TileDimMap { axis: 0, source: c_z_src, step: 1 },
        TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::X), step: tm64 },
        TileDimMap { axis: 2, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
    ];
    let mut tile_maps = vec![
        ViewTileMap { view_id: 0, global_shape: a_gs, mappings: a_maps },
        ViewTileMap { view_id: 1, global_shape: b_gs, mappings: b_maps },
        ViewTileMap {
            view_id: 2,
            global_shape: vec![c_batch, cfg.m, cfg.n],
            mappings: c_mappings.clone(),
        },
    ];

    let mut next_id = 5u32;
    let acc_space = if cfg.use_tmem { MemorySpace::Tmem } else { MemorySpace::Smem };
    let acc_id = next_id;
    next_id += 1;
    views.push(TensorView::row_major(acc_id, ScalarDType::F32, vec![tm64, tn64], &["m", "n"], acc_space, false));
    let acc_view_opt = Some(acc_id);

    let mut side_ids = Vec::with_capacity(cfg.hook_sides.len());
    for (sdt, sshape, aliased) in &cfg.hook_sides {
        let id = next_id;
        next_id += 1;
        let names: &[&str] = match sshape.len() {
            1 => &["n"],
            2 => &["b", "n"],
            _ => &["b", "m", "n"],
        };
        if *aliased {
            views.push(TensorView::row_major(id, *sdt, vec![1, tm64, tn64], names, MemorySpace::Gmem, false));
            tile_maps.push(ViewTileMap {
                view_id: id,
                global_shape: sshape.clone(),
                mappings: c_mappings.clone(),
            });
            c_view.aliased_input = Some(id);
            views[2] = c_view.clone();
        } else {
            views.push(TensorView::row_major(id, *sdt, sshape.clone(), names, MemorySpace::Gmem, false));
        }
        side_ids.push(id);
    }

    let barriers = vec![
        BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
        BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
    ];
    let rings = vec![RingSpec {
        id: 0,
        space: MemorySpace::Smem,
        stages: cfg.stages,
        bytes_per_stage: stage_bytes,
        full_barrier: 0,
        empty_barrier: 1,
        producer_role: 0,
        consumer_role: 1,
    }];
    let roles = vec![
        RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: Some(40) },
        RoleSpec { id: 1, kind: RoleKind::Consumer, threads: cfg.consumer_threads, reg_target: Some(cfg.consumer_regs) },
    ];

    let mut ops = vec![
        ScheduleOp::BarrierInit { barrier: 0, role: 0 },
        ScheduleOp::BarrierInit { barrier: 1, role: 0 },
    ];
    if cfg.use_tmem {
        ops.push(ScheduleOp::TmemAlloc { alloc_id: 0, columns: tmem_cols, cta_group: 1, role: 1 });
    }
    let mut op_attachments = BTreeMap::new();
    let push_cycled = |ops: &mut Vec<ScheduleOp>, atts: &mut BTreeMap<usize, TileOpAttachment>, op: ScheduleOp| {
        atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: 0 });
        ops.push(op);
    };
    ops.push(ScheduleOp::LoopStart { trip_count_hint: k_tiles_per_split, role: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: a_bytes + b_bytes, masked_drain: false });
    op_attachments.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(0), drain: DrainMode::Store, defer_wait: false });
    ops.push(ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: Some(0), slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 });
    op_attachments.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(0), drain: DrainMode::Store, defer_wait: false });
    ops.push(ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: Some(0), slot: 0, bytes: b_bytes, role: 0, multicast_mask: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 });

    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 1 });
    let prod_acc = acc_view_opt.unwrap_or(2);
    op_attachments.insert(
        ops.len(),
        TileOpAttachment::ProductAccum {
            transpose_lhs: cfg.a_km,
            transpose_rhs: !cfg.b_kn,
            accumulate_after_first: true,
            defer_wait: true,
        },
    );
    ops.push(ScheduleOp::Product {
        lhs: 3,
        rhs: 4,
        acc: prod_acc,
        m: cfg.tile_m,
        n: cfg.tile_n,
        k: cfg.tile_k,
        cta_group: 1,
        role: 1,
    });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 0 });

    if let Some(acc_id) = acc_view_opt {
        if let Some(canon) = cfg.epilogue_hook {
            let mut ew_in = vec![acc_id];
            ew_in.extend(side_ids);
            let ew_idx = ops.len();
            ops.push(ScheduleOp::elementwise(ew_in, 2, 1));
            op_attachments.insert(ew_idx, TileOpAttachment::Hook { program_canonical: canon });
        } else {
            let drain_idx = ops.len();
            ops.push(ScheduleOp::AsyncCopy {
                src: acc_id,
                dst: 2,
                ring: None,
                slot: 0,
                bytes: out_bytes,
                role: 1,
                multicast_mask: 0,
            });
            let drain_mode = if atomic_split { DrainMode::ReduceAdd } else { DrainMode::Store };
            if cfg.use_tma_store && cfg.use_tmem && cfg.tile_m == 128 {
                op_attachments.insert(
                    drain_idx,
                    TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: drain_mode, defer_wait: false },
                );
            } else if atomic_split {
                op_attachments.insert(drain_idx, TileOpAttachment::Drain(DrainMode::ReduceAdd));
            } else if cfg.use_tmem && cfg.tile_n <= 128 && cfg.tile_m == 128 {
                op_attachments.insert(drain_idx, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore));
            }
        }
    }
    if cfg.use_tmem {
        ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns: tmem_cols, cta_group: 1, role: 1 });
    }

    let schedule = KernelSchedule {
        name: cfg.name,
        family: KernelFamily::Gemm,
        variant: LaunchVariant::Main,
        precision: PrecisionMode::FastDefault,
        grid: [gx, gy, gz],
        block: [128 + cfg.consumer_threads, 1, 1],
        cluster: [1, 1, 1],
        cta_group: 1,
        roles,
        views,
        barriers,
        rings,
        ops,
        requires_gradient_barrier: false,
    };
    let prog = TiledProgram {
        schedule,
        grid_remap: cfg.grid_remap,
        tile_maps,
        op_attachments,
        shared_backing: BTreeMap::new(),
        physical_layout: None,
    };
    crate::tile_graph::validate_tiled_program(&prog)?;
    Ok(prog)
}

// =================================================================================================
// 4. Blackwell 2-CTA Wide-N (`256×{192,256,384,512}`) Explicit-TMEM Multi-Stage Ring GEMM
// =================================================================================================

#[derive(Debug, Clone)]
pub struct BlackwellWideGemmConfig {
    pub name: String,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    /// Per-CTA local M rows (`128` for `256`-row 2-CTA pair, `64` for Layout B `128`-row pair).
    pub local_m: u32,
    /// Full logical pair N columns (`128`, `192`, `256`, `384`, or `512`; each CTA holds `tile_n / cta_group`).
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u32,
    pub cta_group: u8,
    pub cluster_x: u32,
    pub dtype: ScalarDType,
    pub out_dtype: ScalarDType,
    /// When `true`, drains TMEM via chunked bank-conflict-free `B128` hardware 2D TMA Store.
    pub use_tma_store: bool,
    pub b_kn: bool,
    pub grid_remap: GridRemap,
    /// Optional resident cluster-unit count for persistent multi-wave execution
    /// (`TileOpAttachment::PersistentTileLoop`, e.g. `Some(74)` 2-CTA pairs on 148-SM B300).
    pub persistent_workers: Option<u32>,
}

/// Builds a verified Blackwell explicit-TMEM multi-stage ring [`TiledProgram`] (`cta_group ∈ {1, 2}`,
/// wide-N `N ∈ {128, 192, 256, 384, 512}`, `ProductAccum { accumulate_after_first: true, defer_wait: true }`,
/// `DrainMode::ReleaseBeforeStore`).
pub fn build_tiled_blackwell_dense_gemm_program(
    cfg: BlackwellWideGemmConfig,
) -> Result<TiledProgram, TiledProgramError> {
    if !matches!(cfg.cta_group, 1 | 2)
        || cfg.stages < 2
        || cfg.local_m == 0
        || cfg.tile_n == 0
        || cfg.tile_n > 512
        || cfg.tile_k == 0
        || cfg.cluster_x == 0
        || !cfg.cluster_x.is_multiple_of(u32::from(cfg.cta_group))
    {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "BlackwellWideGemm invalid cta_group, stages, cluster_x, or tile bounds".into(),
        });
    }
    let cg = u32::from(cfg.cta_group);
    if !cfg.tile_n.is_multiple_of(cg) {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 1,
            detail: "BlackwellWideGemm tile_n must be divisible by cta_group".into(),
        });
    }
    let local_m = u64::from(cfg.local_m);
    let local_n = u64::from(cfg.tile_n / cg);
    let tn64 = u64::from(cfg.tile_n);
    let tk64 = u64::from(cfg.tile_k);
    let bw_a_peers = if cfg.cta_group == 2 && cfg.cluster_x == 4 { 2u32 } else { 1u32 };
    let cx_phys = if bw_a_peers == 2 { 2u32 } else { cfg.cluster_x };
    let gx_raw = ceil_u32(cfg.m, local_m, 0, "BlackwellWideGemm M")?;
    // Round grid axes up to physical cluster multiples so every cluster is full.
    let gx = gx_raw.div_ceil(cx_phys) * cx_phys;
    let gx_units = gx / cx_phys;
    let gy_raw = ceil_u32(cfg.n, tn64, 1, "BlackwellWideGemm N")?;
    let gy = gy_raw.div_ceil(bw_a_peers) * bw_a_peers;
    let gy_units = gy / bw_a_peers;
    let total_units = u64::from(gx_units).saturating_mul(u64::from(gy_units));
    let pers_workers = cfg
        .persistent_workers
        .filter(|&w| w > 0 && u64::from(w) < total_units);
    let pers_waves = pers_workers.map_or(1u64, |w| total_units.div_ceil(u64::from(w)));
    // Enable 3-role 2-turn TMEM accumulator pipelining (`Producer 64t` + `MMA 64t` in WG 0,
    // `Epilogue 128t` in WG 1) whenever two accumulator turns fit inside 512 TMEM columns across
    // multi-wave persistent TMA-store schedules (`256×192 st=7`, `256×256 st=6`, `128×256 st=8` Layout B).
    let is_layout_b = cfg.cta_group == 2 && cfg.local_m == 64;
    let phys_turn_cols = if is_layout_b { cfg.tile_n / 2 } else { cfg.tile_n };
    let use_2turn_tmem = pers_workers.is_some()
        && pers_waves >= 2
        && cfg.use_tma_store
        && phys_turn_cols * 2 <= 512
        && (cfg.local_m == 128 || is_layout_b);
    let tmem_turns = if use_2turn_tmem { 2u32 } else { 1u32 };
    let k_depth = u32::from(pers_workers.is_some());
    let k_depth_u8 = k_depth as u8;
    let k_tiles = cfg.k.div_ceil(tk64);
    let a_bytes = cfg.dtype.byte_size_of(local_m * tk64);
    let b_bytes = cfg.dtype.byte_size_of(local_n * tk64);
    let stage_bytes = a_bytes.next_multiple_of(128) + b_bytes.next_multiple_of(128);
    let tmem_cols = (phys_turn_cols * tmem_turns).next_power_of_two().clamp(32, 512);
    let c_bytes = cfg.out_dtype.byte_size_of(local_m * tn64);
    let full_scope = if cfg.cta_group == 2 { Scope::Cluster } else { Scope::Cta };

    let best_tma_swizzle = |inner_bytes: u64| -> SwizzleMode {
        if inner_bytes.is_multiple_of(128) {
            SwizzleMode::B128
        } else if inner_bytes.is_multiple_of(64) {
            SwizzleMode::B64
        } else if inner_bytes.is_multiple_of(32) {
            SwizzleMode::B32
        } else {
            SwizzleMode::None
        }
    };
    let mut a_smem = TensorView::row_major(3, cfg.dtype, vec![local_m, tk64], &["m", "k"], MemorySpace::Smem, false);
    a_smem.swizzle = best_tma_swizzle(cfg.dtype.byte_size_of(tk64));
    let mut b_n_maps = vec![TileDimMap {
        axis: usize::from(cfg.b_kn),
        source: TileIndexSource::Grid(GridAxis::Y),
        step: tn64,
    }];
    if cfg.cta_group == 2 {
        b_n_maps.push(TileDimMap {
            axis: usize::from(cfg.b_kn),
            source: TileIndexSource::GridMod { axis: GridAxis::X, modulus: 2 },
            step: local_n,
        });
    }
    let (b_gshape, b_tshape, b_names, mut b_maps) = if cfg.b_kn {
        (
            vec![cfg.k, cfg.n],
            vec![tk64, local_n],
            ["k", "n"],
            vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(k_depth), step: tk64 }],
        )
    } else {
        (
            vec![cfg.n, cfg.k],
            vec![local_n, tk64],
            ["n", "k"],
            vec![TileDimMap { axis: 1, source: TileIndexSource::Loop(k_depth), step: tk64 }],
        )
    };
    b_maps.extend(b_n_maps);
    let mut b_smem = TensorView::row_major(4, cfg.dtype, b_tshape.clone(), &b_names, MemorySpace::Smem, false);
    b_smem.swizzle = best_tma_swizzle(cfg.dtype.byte_size_of(b_tshape[1]));

    let views = vec![
        TensorView::row_major(0, cfg.dtype, vec![local_m, tk64], &["m", "k"], MemorySpace::Gmem, false),
        TensorView::row_major(1, cfg.dtype, b_tshape, &b_names, MemorySpace::Gmem, false),
        TensorView::row_major(2, cfg.out_dtype, vec![local_m, tn64], &["m", "n"], MemorySpace::Gmem, true),
        a_smem,
        b_smem,
        TensorView::row_major(5, ScalarDType::F32, vec![local_m, tn64], &["m", "n"], MemorySpace::Tmem, false),
    ];
    let tile_maps = vec![
        ViewTileMap {
            view_id: 0,
            global_shape: vec![cfg.m, cfg.k],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: local_m },
                TileDimMap { axis: 1, source: TileIndexSource::Loop(k_depth), step: tk64 },
            ],
        },
        ViewTileMap { view_id: 1, global_shape: b_gshape, mappings: b_maps },
        ViewTileMap {
            view_id: 2,
            global_shape: vec![cfg.m, cfg.n],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: local_m },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        },
    ];

    let mut barriers = vec![
        BarrierSpec { id: 0, scope: full_scope, expected_arrivals: 1, track_tx_bytes: true },
        BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
    ];
    let mut rings = vec![RingSpec {
        id: 0,
        space: MemorySpace::Smem,
        stages: cfg.stages,
        bytes_per_stage: stage_bytes,
        full_barrier: 0,
        empty_barrier: 1,
        producer_role: 0,
        consumer_role: 1,
    }];
    let roles = if use_2turn_tmem {
        barriers.push(BarrierSpec { id: 2, scope: full_scope, expected_arrivals: 1, track_tx_bytes: false });
        barriers.push(BarrierSpec { id: 3, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false });
        rings.push(RingSpec {
            id: 1,
            space: MemorySpace::Tmem,
            stages: 2,
            bytes_per_stage: u64::from(phys_turn_cols) * 128 * 4,
            full_barrier: 2,
            empty_barrier: 3,
            producer_role: 1,
            consumer_role: 2,
        });
        vec![
            RoleSpec { id: 0, kind: RoleKind::Producer, threads: 64, reg_target: Some(40) },
            RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 64, reg_target: Some(40) },
            RoleSpec { id: 2, kind: RoleKind::Epilogue, threads: 128, reg_target: Some(256) },
        ]
    } else {
        vec![
            RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: Some(40) },
            RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 128, reg_target: Some(256) },
        ]
    };
    let ep_role = if use_2turn_tmem { 2u32 } else { 1u32 };

    let mut ops = vec![
        ScheduleOp::BarrierInit { barrier: 0, role: 0 },
        ScheduleOp::BarrierInit { barrier: 1, role: 0 },
    ];
    if use_2turn_tmem {
        ops.push(ScheduleOp::BarrierInit { barrier: 2, role: 0 });
        ops.push(ScheduleOp::BarrierInit { barrier: 3, role: 0 });
    }
    ops.push(ScheduleOp::TmemAlloc { alloc_id: 0, columns: tmem_cols, cta_group: cfg.cta_group, role: 1 });
    let mut op_attachments = BTreeMap::new();
    let push_cycled_at = |ops: &mut Vec<ScheduleOp>, atts: &mut BTreeMap<usize, TileOpAttachment>, depth: u8, op: ScheduleOp| {
        atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: depth });
        ops.push(op);
    };
    let push_cycled = |ops: &mut Vec<ScheduleOp>, atts: &mut BTreeMap<usize, TileOpAttachment>, op: ScheduleOp| {
        push_cycled_at(ops, atts, k_depth_u8, op);
    };
    if let Some(_workers) = pers_workers {
        let waves = pers_waves;
        let group_x = match cfg.grid_remap {
            GridRemap::SwizzleGroup { group_x } | GridRemap::CausalBandPartition { group_x, .. } => {
                group_x.max(1)
            }
            GridRemap::Identity => 1,
        };
        op_attachments.insert(
            ops.len(),
            TileOpAttachment::PersistentTileLoop {
                tiles_m: gx_units,
                tiles_n: gy_units,
                group_x,
                unit_ctas: cx_phys * bw_a_peers,
                k_tiles,
            },
        );
        ops.push(ScheduleOp::LoopStart { trip_count_hint: waves, role: 0 });
    }
    if use_2turn_tmem {
        push_cycled_at(
            &mut ops,
            &mut op_attachments,
            0,
            ScheduleOp::RingAcquire { ring: 1, slot: 0, phase: 0, for_producer: true, role: 1 },
        );
    }
    let a_mcast_mask = if bw_a_peers == 2 { 0x5u16 } else { 0u16 };
    ops.push(ScheduleOp::LoopStart { trip_count_hint: k_tiles, role: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: full_scope, slot: 0, tx_bytes: a_bytes + b_bytes, masked_drain: false });
    op_attachments.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(k_depth_u8), drain: DrainMode::Store, defer_wait: false });
    ops.push(ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: Some(0), slot: 0, bytes: a_bytes, role: 0, multicast_mask: a_mcast_mask });
    op_attachments.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(k_depth_u8), drain: DrainMode::Store, defer_wait: false });
    ops.push(ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: Some(0), slot: 0, bytes: b_bytes, role: 0, multicast_mask: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 });

    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: full_scope, slot: 0, phase: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 1 });
    op_attachments.insert(
        ops.len(),
        TileOpAttachment::ProductAccum {
            transpose_lhs: false,
            transpose_rhs: !cfg.b_kn,
            accumulate_after_first: true,
            defer_wait: true,
        },
    );
    ops.push(ScheduleOp::Product {
        lhs: 3,
        rhs: 4,
        acc: 5,
        m: cfg.local_m,
        n: cfg.tile_n,
        k: cfg.tile_k,
        cta_group: cfg.cta_group,
        role: 1,
    });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 0 });
    if use_2turn_tmem {
        push_cycled_at(
            &mut ops,
            &mut op_attachments,
            0,
            ScheduleOp::BarrierArrive { barrier: 2, role: 1, scope: full_scope, slot: 0, tx_bytes: 0, masked_drain: false },
        );
        push_cycled_at(
            &mut ops,
            &mut op_attachments,
            0,
            ScheduleOp::RingRelease { ring: 1, slot: 0, for_producer: true, role: 1 },
        );
        push_cycled_at(
            &mut ops,
            &mut op_attachments,
            0,
            ScheduleOp::BarrierWait { barrier: 2, role: 2, scope: full_scope, slot: 0, phase: 0 },
        );
        push_cycled_at(
            &mut ops,
            &mut op_attachments,
            0,
            ScheduleOp::RingAcquire { ring: 1, slot: 0, phase: 0, for_producer: false, role: 2 },
        );
    }
    let drain_idx = ops.len();
    ops.push(ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: c_bytes, role: ep_role, multicast_mask: 0 });
    if cfg.use_tma_store {
        op_attachments.insert(drain_idx, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false });
    } else if cfg.tile_n <= 128 && pers_workers.is_none() {
        op_attachments.insert(drain_idx, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore));
    }
    if use_2turn_tmem {
        push_cycled_at(
            &mut ops,
            &mut op_attachments,
            0,
            ScheduleOp::RingRelease { ring: 1, slot: 0, for_producer: false, role: 2 },
        );
        push_cycled_at(
            &mut ops,
            &mut op_attachments,
            0,
            ScheduleOp::BarrierArrive { barrier: 3, role: 2, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false },
        );
        push_cycled_at(
            &mut ops,
            &mut op_attachments,
            0,
            ScheduleOp::BarrierWait { barrier: 3, role: 1, scope: Scope::Cta, slot: 0, phase: 0 },
        );
    }
    if pers_workers.is_some() {
        ops.push(ScheduleOp::LoopEnd { role: 0 });
    }
    if cfg.cta_group == 2 {
        ops.push(ScheduleOp::ClusterPeerRelease { alloc_id: 0, scope: Scope::Cluster, role: ep_role });
    }
    ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns: tmem_cols, cta_group: cfg.cta_group, role: ep_role });

    let (launch_grid, launch_remap) = if let Some(workers) = pers_workers {
        ([workers * cx_phys, bw_a_peers, 1], GridRemap::Identity)
    } else if bw_a_peers == 2 {
        ([gx, gy, 1], GridRemap::Identity)
    } else {
        ([gx, gy, 1], cfg.grid_remap)
    };
    let schedule = KernelSchedule {
        name: cfg.name,
        family: KernelFamily::Gemm,
        variant: LaunchVariant::Main,
        precision: PrecisionMode::FastDefault,
        grid: launch_grid,
        block: [256, 1, 1],
        cluster: [cx_phys, bw_a_peers, 1],
        cta_group: cfg.cta_group,
        roles,
        views,
        barriers,
        rings,
        ops,
        requires_gradient_barrier: false,
    };
    let prog = TiledProgram {
        schedule,
        grid_remap: launch_remap,
        tile_maps,
        op_attachments,
        shared_backing: BTreeMap::new(),
        physical_layout: None,
    };
    crate::tile_graph::validate_tiled_program(&prog)?;
    Ok(prog)
}

// =================================================================================================
// 5. Hopper Clustered 2-WG Alternating Ping-Pong GEMM (384t, 128-row logical tile)
// =================================================================================================

#[derive(Debug, Clone)]
pub struct HopperPingPongGemmConfig {
    pub name: String,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u32,
    /// `1` (single CTA) or `2` (2-CTA cluster B-multicast).
    pub cluster_x: u32,
    pub shared_epilogue_bank: bool,
    pub use_tma_store: bool,
    pub dtype: ScalarDType,
    pub out_dtype: ScalarDType,
    pub b_kn: bool,
    pub grid_remap: GridRemap,
    /// Resident persistent worker clusters (`Some(w)` emits a multi-wave `PersistentTileLoop`
    /// with continuous rolling rings and a 3-barrier `WG0 <-> WG1` overlap handshake).
    pub persistent_workers: Option<u32>,
}

/// Builds a verified Hopper 3-role warp-specialized ping-pong [`TiledProgram`] (`128`-row logical
/// tile = two alternating `64`-row WGMMA consumer warpgroups + 1 TMA producer warpgroup, 384t total)
/// using `shared_backing` + `TileIndexSource::Const` (`WG0: [0..64)`, `WG1: [64..128)`), fused
/// zero-SMEM WGMMA K-loops, and ordered `[MMA, EPI] × [WG0, WG1]` barriers certified via
/// [`model_check_ping_pong`].
pub fn build_tiled_hopper_pingpong_gemm_program(
    cfg: HopperPingPongGemmConfig,
) -> Result<TiledProgram, TiledProgramError> {
    if !matches!(cfg.cluster_x, 1 | 2) || cfg.stages < 2 || cfg.tile_n == 0 || cfg.tile_k == 0 || cfg.k == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "HopperPingPong requires cluster_x in {1, 2}, stages >= 2, positive k/tile_n/tile_k".into(),
        });
    }
    let tn64 = u64::from(cfg.tile_n);
    let tk64 = u64::from(cfg.tile_k);
    // Each CTA covers a full 128-row logical tile (WG0 rows 0..64, WG1 rows 64..128).
    let gx_raw = ceil_u32(cfg.m, 128, 0, "HopperPingPong M")?;
    let gx = gx_raw.div_ceil(cfg.cluster_x) * cfg.cluster_x;
    let gx_units = gx / cfg.cluster_x;
    let gy = ceil_u32(cfg.n, tn64, 1, "HopperPingPong N")?;
    let total_units = u64::from(gx_units).saturating_mul(u64::from(gy));
    let pers_workers = cfg
        .persistent_workers
        .filter(|&w| w > 0 && u64::from(w) < total_units);
    let k_depth = u32::from(pers_workers.is_some());
    let k_depth_u8 = k_depth as u8;
    let k_tiles = cfg.k.div_ceil(tk64);

    // Exhaustively certify the ordered 2-WG ping-pong LTS for this ring depth & cluster geometry.
    let pp_cfg = PingPongConfig {
        stages: cfg.stages,
        in_flight: 1,
        cluster_ctas: cfg.cluster_x,
        peer_sliced_b: cfg.cluster_x == 2,
        private_epi_banks: !cfg.shared_epilogue_bank,
        tx_bytes_per_step: cfg.dtype.byte_size_of((64 + tn64) * tk64),
    };
    let steps = [k_tiles.min(4) as u32; 3];
    if let Err(why) = model_check_ping_pong(pp_cfg, &steps, 4096) {
        return Err(TiledProgramError::InvalidGridRemap(format!(
            "HopperPingPong protocol verification failed: {why:?}"
        )));
    }

    let a_bytes = cfg.dtype.byte_size_of(64 * tk64);
    let b_bytes = cfg.dtype.byte_size_of(tn64 * tk64);
    let c_bytes = cfg.out_dtype.byte_size_of(64 * tn64);
    // TMA rings always use CTA-local barrier specs: `cute/schedule.rs` automatically promotes
    // cluster multicast wait scopes, leader `mbar.init` arrival counts, and `mapa` peer arrivals
    // whenever any `AsyncCopy` on the ring carries a non-zero `multicast_mask`.
    let scope = Scope::Cta;

    let mut a_smem0 = TensorView::row_major(3, cfg.dtype, vec![64, tk64], &["m", "k"], MemorySpace::Smem, false);
    a_smem0.swizzle = SwizzleMode::B128;
    let (b_gshape, b_tshape, b_names, b_maps) = if cfg.b_kn {
        (
            vec![cfg.k, cfg.n],
            vec![tk64, tn64],
            ["k", "n"],
            vec![
                TileDimMap { axis: 0, source: TileIndexSource::Loop(k_depth), step: tk64 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        )
    } else {
        (
            vec![cfg.n, cfg.k],
            vec![tn64, tk64],
            ["n", "k"],
            vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
                TileDimMap { axis: 1, source: TileIndexSource::Loop(k_depth), step: tk64 },
            ],
        )
    };
    let mut b_smem0 = TensorView::row_major(4, cfg.dtype, b_tshape.clone(), &b_names, MemorySpace::Smem, false);
    let b_inner_bytes = cfg.dtype.byte_size_of(b_tshape[1]);
    b_smem0.swizzle = if b_inner_bytes.is_multiple_of(128) {
        SwizzleMode::B128
    } else if b_inner_bytes.is_multiple_of(64) {
        SwizzleMode::B64
    } else if b_inner_bytes.is_multiple_of(32) {
        SwizzleMode::B32
    } else {
        SwizzleMode::None
    };

    let mut a_smem1 = a_smem0.clone();
    a_smem1.id = 5;
    let mut b_smem1 = b_smem0.clone();
    b_smem1.id = 6;

    // Views:
    //  0: GMEM A_wg0 [64, tile_k] at Grid(X)*128
    //  1: GMEM B     [tile_n, tile_k] / [tile_k, tile_n] at Grid(Y)*tile_n
    //  2: GMEM C_wg0 [64, tile_n] at Grid(X)*128
    //  3, 4: Ring 0 SMEM A_0, B_0 (elided outside ring)
    //  5, 6: Ring 1 SMEM A_1, B_1 (elided outside ring)
    //  7: GMEM A_wg1 [64, tile_k] at Grid(X)*128 + Const(64) (shares backing 0)
    //  8: GMEM C_wg1 [64, tile_n] at Grid(X)*128 + Const(64) (shares backing 2)
    //  9: WG0 register accumulator [64, tile_n] (`MemorySpace::Reg` -> 0 B SMEM, drained after MMA order)
    // 10: WG1 register accumulator [64, tile_n] (`MemorySpace::Reg` -> 0 B SMEM, drained after EPI order)
    // Zero SMEM accumulator staging: WGMMA accumulates in-place in `%f_wg*` across the entire
    // K-loop, signals MMA-order barrier 2 BEFORE draining, and overlaps WG0's GMEM epilogue drain
    // with WG1's WGMMA K-loop!
    let views = vec![
        TensorView::row_major(0, cfg.dtype, vec![64, tk64], &["m", "k"], MemorySpace::Gmem, false),
        TensorView::row_major(1, cfg.dtype, b_tshape, &b_names, MemorySpace::Gmem, false),
        TensorView::row_major(2, cfg.out_dtype, vec![64, tn64], &["m", "n"], MemorySpace::Gmem, true),
        a_smem0,
        b_smem0,
        a_smem1,
        b_smem1,
        TensorView::row_major(7, cfg.dtype, vec![64, tk64], &["m", "k"], MemorySpace::Gmem, false),
        TensorView::row_major(8, cfg.out_dtype, vec![64, tn64], &["m", "n"], MemorySpace::Gmem, true),
        TensorView::row_major(9, ScalarDType::F32, vec![64, tn64], &["m", "n"], MemorySpace::Reg, false),
        TensorView::row_major(10, ScalarDType::F32, vec![64, tn64], &["m", "n"], MemorySpace::Reg, false),
    ];
    let tile_maps = vec![
        ViewTileMap {
            view_id: 0,
            global_shape: vec![cfg.m, cfg.k],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 },
                TileDimMap { axis: 1, source: TileIndexSource::Loop(k_depth), step: tk64 },
            ],
        },
        ViewTileMap { view_id: 1, global_shape: b_gshape, mappings: b_maps },
        ViewTileMap {
            view_id: 2,
            global_shape: vec![cfg.m, cfg.n],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        },
        ViewTileMap {
            view_id: 7,
            global_shape: vec![cfg.m, cfg.k],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 },
                TileDimMap { axis: 0, source: TileIndexSource::Const, step: 64 },
                TileDimMap { axis: 1, source: TileIndexSource::Loop(k_depth), step: tk64 },
            ],
        },
        ViewTileMap {
            view_id: 8,
            global_shape: vec![cfg.m, cfg.n],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 },
                TileDimMap { axis: 0, source: TileIndexSource::Const, step: 64 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        },
    ];

    // Barriers: 0/1 = ring0 full/empty (WG0), 2 = mma_order_wg0_to_wg1, 3 = epi_order_wg0_to_wg1,
    // 4/5 = ring1 full/empty (WG1), 6 = wave_ack_wg1_to_wg0 (persistent multi-wave overlap).
    let stages_per_ring = (cfg.stages / 2).max(1);
    let stage_bytes = a_bytes.next_multiple_of(128) + b_bytes.next_multiple_of(128);
    let mut barriers = vec![
        BarrierSpec { id: 0, scope, expected_arrivals: 1, track_tx_bytes: true },
        BarrierSpec { id: 1, scope, expected_arrivals: 1, track_tx_bytes: false },
        BarrierSpec { id: 2, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        BarrierSpec { id: 4, scope, expected_arrivals: 1, track_tx_bytes: true },
        BarrierSpec { id: 5, scope, expected_arrivals: 1, track_tx_bytes: false },
    ];
    if cfg.shared_epilogue_bank {
        barriers.push(BarrierSpec { id: 3, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false });
    }
    if pers_workers.is_some() {
        barriers.push(BarrierSpec { id: 6, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false });
    }
    let rings = vec![
        RingSpec {
            id: 0,
            space: MemorySpace::Smem,
            stages: stages_per_ring,
            bytes_per_stage: stage_bytes,
            full_barrier: 0,
            empty_barrier: 1,
            producer_role: 0,
            consumer_role: 1,
        },
        RingSpec {
            id: 1,
            space: MemorySpace::Smem,
            stages: stages_per_ring,
            bytes_per_stage: stage_bytes,
            full_barrier: 4,
            empty_barrier: 5,
            producer_role: 0,
            consumer_role: 2,
        },
    ];
    let roles = vec![
        RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: Some(40) },
        RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 128, reg_target: Some(232) },
        RoleSpec { id: 2, kind: RoleKind::Consumer, threads: 128, reg_target: Some(232) },
    ];

    let b_mcast = if cfg.cluster_x == 2 { 0b11 } else { 0 };
    let mut ops = vec![
        ScheduleOp::BarrierInit { barrier: 0, role: 0 },
        ScheduleOp::BarrierInit { barrier: 1, role: 0 },
        ScheduleOp::BarrierInit { barrier: 2, role: 0 },
        ScheduleOp::BarrierInit { barrier: 4, role: 0 },
        ScheduleOp::BarrierInit { barrier: 5, role: 0 },
    ];
    if cfg.shared_epilogue_bank {
        ops.push(ScheduleOp::BarrierInit { barrier: 3, role: 0 });
    }
    if pers_workers.is_some() {
        ops.push(ScheduleOp::BarrierInit { barrier: 6, role: 0 });
    }
    let mut op_attachments = BTreeMap::new();
    let push_cycled = |ops: &mut Vec<ScheduleOp>, atts: &mut BTreeMap<usize, TileOpAttachment>, op: ScheduleOp| {
        atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: k_depth_u8 });
        ops.push(op);
    };
    if let Some(workers) = pers_workers {
        let waves = total_units.div_ceil(u64::from(workers));
        let group_x = match cfg.grid_remap {
            GridRemap::SwizzleGroup { group_x } | GridRemap::CausalBandPartition { group_x, .. } => {
                group_x.max(1)
            }
            GridRemap::Identity => 1,
        };
        op_attachments.insert(
            ops.len(),
            TileOpAttachment::PersistentTileLoop {
                tiles_m: gx_units,
                tiles_n: gy,
                group_x,
                unit_ctas: cfg.cluster_x,
                k_tiles,
            },
        );
        ops.push(ScheduleOp::LoopStart { trip_count_hint: waves, role: 0 });
    }
    // Turn 0 (WG0, rows [0..64)) zero-SMEM register-accumulated WGMMA K-loop on Ring 0: arrives
    // on MMA-order barrier 2 IMMEDIATELY after K-loop completion so WG1 starts WGMMA while WG0 drains!
    ops.push(ScheduleOp::LoopStart { trip_count_hint: k_tiles, role: 1 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope, slot: 0, tx_bytes: a_bytes + b_bytes, masked_drain: false });
    op_attachments.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(k_depth_u8), drain: DrainMode::Store, defer_wait: false });
    ops.push(ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: Some(0), slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 });
    op_attachments.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(k_depth_u8), drain: DrainMode::Store, defer_wait: false });
    ops.push(ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: Some(0), slot: 0, bytes: b_bytes, role: 0, multicast_mask: b_mcast });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 0, role: 1, scope, slot: 0, phase: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 1 });
    op_attachments.insert(
        ops.len(),
        TileOpAttachment::ProductAccum {
            transpose_lhs: false,
            transpose_rhs: !cfg.b_kn,
            accumulate_after_first: true,
            defer_wait: true,
        },
    );
    ops.push(ScheduleOp::Product { lhs: 3, rhs: 4, acc: 9, m: 64, n: cfg.tile_n, k: cfg.tile_k, cta_group: 1, role: 1 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope, slot: 0, tx_bytes: 0, masked_drain: false });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 1, role: 0, scope, slot: 0, phase: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 1 });
    ops.push(ScheduleOp::BarrierArrive { barrier: 2, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    let c_drain_0 = ops.len();
    ops.push(ScheduleOp::AsyncCopy { src: 9, dst: 2, ring: None, slot: 0, bytes: c_bytes, role: 1, multicast_mask: 0 });
    if cfg.use_tma_store {
        op_attachments.insert(c_drain_0, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false });
    }
    if cfg.shared_epilogue_bank {
        ops.push(ScheduleOp::BarrierArrive { barrier: 3, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    }
    // Turn 1 (WG1, rows [64..128)) waits MMA order barrier 2, executes register-accumulated WGMMA
    // K-loop on Ring 1 overlapped with WG0's GMEM drain, optionally waits EPI barrier 3 when
    // sharing one epilogue bank, releases WG0 onto the next wave via barrier 6, and overlaps WG1's
    // drain with WG0's next wave's WGMMA K-loop!
    ops.push(ScheduleOp::BarrierWait { barrier: 2, role: 2, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::LoopStart { trip_count_hint: k_tiles, role: 2 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 1, slot: 0, phase: 0, for_producer: true, role: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 4, role: 0, scope, slot: 0, tx_bytes: a_bytes + b_bytes, masked_drain: false });
    op_attachments.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(k_depth_u8), drain: DrainMode::Store, defer_wait: false });
    ops.push(ScheduleOp::AsyncCopy { src: 7, dst: 5, ring: Some(1), slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 });
    op_attachments.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(k_depth_u8), drain: DrainMode::Store, defer_wait: false });
    ops.push(ScheduleOp::AsyncCopy { src: 1, dst: 6, ring: Some(1), slot: 0, bytes: b_bytes, role: 0, multicast_mask: b_mcast });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 1, slot: 0, for_producer: true, role: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 4, role: 2, scope, slot: 0, phase: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 1, slot: 0, phase: 0, for_producer: false, role: 2 });
    op_attachments.insert(
        ops.len(),
        TileOpAttachment::ProductAccum {
            transpose_lhs: false,
            transpose_rhs: !cfg.b_kn,
            accumulate_after_first: true,
            defer_wait: true,
        },
    );
    ops.push(ScheduleOp::Product { lhs: 5, rhs: 6, acc: 10, m: 64, n: cfg.tile_n, k: cfg.tile_k, cta_group: 1, role: 2 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 1, slot: 0, for_producer: false, role: 2 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 5, role: 2, scope, slot: 0, tx_bytes: 0, masked_drain: false });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 5, role: 0, scope, slot: 0, phase: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 2 });
    if cfg.shared_epilogue_bank {
        ops.push(ScheduleOp::BarrierWait { barrier: 3, role: 2, scope: Scope::Cta, slot: 0, phase: 0 });
    }
    if pers_workers.is_some() {
        ops.push(ScheduleOp::BarrierArrive { barrier: 6, role: 2, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
        ops.push(ScheduleOp::BarrierWait { barrier: 6, role: 1, scope: Scope::Cta, slot: 0, phase: 0 });
    }
    let c_drain_1 = ops.len();
    ops.push(ScheduleOp::AsyncCopy { src: 10, dst: 8, ring: None, slot: 0, bytes: c_bytes, role: 2, multicast_mask: 0 });
    if cfg.use_tma_store {
        op_attachments.insert(c_drain_1, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false });
    }
    if pers_workers.is_some() {
        ops.push(ScheduleOp::LoopEnd { role: 0 });
    }

    let (launch_grid, launch_remap) = if let Some(workers) = pers_workers {
        ([workers * cfg.cluster_x, 1, 1], GridRemap::Identity)
    } else {
        ([gx, gy, 1], cfg.grid_remap)
    };
    let schedule = KernelSchedule {
        name: cfg.name,
        family: KernelFamily::Gemm,
        variant: LaunchVariant::Main,
        precision: PrecisionMode::FastDefault,
        grid: launch_grid,
        block: [384, 1, 1],
        cluster: [cfg.cluster_x, 1, 1],
        cta_group: 1,
        roles,
        views,
        barriers,
        rings,
        ops,
        requires_gradient_barrier: false,
    };
    let prog = TiledProgram {
        schedule,
        grid_remap: launch_remap,
        tile_maps,
        op_attachments,
        shared_backing: BTreeMap::from([(7, 0), (8, 2)]),
        physical_layout: None,
    };
    crate::tile_graph::validate_tiled_program(&prog)?;
    Ok(prog)
}

// =================================================================================================
// 6. Hopper Clustered 2-WG Cooperative GEMM (384t, shared B across WG0/WG1, stmatrix TMA Store)
// =================================================================================================

#[derive(Debug, Clone)]
pub struct HopperCoopGemmConfig {
    pub name: String,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u32,
    /// `1` (single CTA `128×N`) or `2` (2-CTA cluster B-multicast `256×N`).
    pub cluster_x: u32,
    pub use_tma_store: bool,
    pub dtype: ScalarDType,
    pub out_dtype: ScalarDType,
    pub b_kn: bool,
    pub grid_remap: GridRemap,
    pub persistent_workers: Option<u32>,
}

/// Builds a verified Hopper 2-role warp-specialized cooperative 2-WG [`TiledProgram`] (`128`-row
/// per CTA: Producer 128t @ 40r + Cooperative Consumer 256t @ 232r sharing ONE `B` tile across
/// both WGs, single `stages`-deep TMA ring, `WgmmaRingPipe` `wgmma.wait_group 1`, and 256-thread
/// `stmatrix.x4` + double-buffered 2D `B128` TMA Store).
pub fn build_tiled_hopper_coop_gemm_program(
    cfg: HopperCoopGemmConfig,
) -> Result<TiledProgram, TiledProgramError> {
    if !matches!(cfg.cluster_x, 1 | 2) || cfg.stages < 2 || cfg.tile_n == 0 || cfg.tile_n > 256 || cfg.tile_k == 0 || cfg.k == 0 {
        return Err(TiledProgramError::InvalidGlobalShape {
            view: 0,
            detail: "HopperCoop requires cluster_x in {1, 2}, stages >= 2, tile_n in 1..=256, positive k/tile_k".into(),
        });
    }
    let tn64 = u64::from(cfg.tile_n);
    let tk64 = u64::from(cfg.tile_k);
    let gx_raw = ceil_u32(cfg.m, 128, 0, "HopperCoop M")?;
    let gx = gx_raw.div_ceil(cfg.cluster_x) * cfg.cluster_x;
    let gx_units = gx / cfg.cluster_x;
    let gy = ceil_u32(cfg.n, tn64, 1, "HopperCoop N")?;
    let total_units = u64::from(gx_units).saturating_mul(u64::from(gy));
    let pers_workers = cfg
        .persistent_workers
        .filter(|&w| w > 0 && u64::from(w) < total_units);
    let k_depth = u32::from(pers_workers.is_some());
    let k_depth_u8 = k_depth as u8;
    let k_tiles = cfg.k.div_ceil(tk64);

    let a_bytes = cfg.dtype.byte_size_of(128 * tk64);
    let b_bytes = cfg.dtype.byte_size_of(tn64 * tk64);
    let c_bytes = cfg.out_dtype.byte_size_of(128 * tn64);
    let stage_bytes = a_bytes.next_multiple_of(128) + b_bytes.next_multiple_of(128);
    let best_swz = |inner_bytes: u64| -> SwizzleMode {
        if inner_bytes.is_multiple_of(128) {
            SwizzleMode::B128
        } else if inner_bytes.is_multiple_of(64) {
            SwizzleMode::B64
        } else if inner_bytes.is_multiple_of(32) {
            SwizzleMode::B32
        } else {
            SwizzleMode::None
        }
    };
    let mut a_smem = TensorView::row_major(3, cfg.dtype, vec![128, tk64], &["m", "k"], MemorySpace::Smem, false);
    a_smem.swizzle = best_swz(cfg.dtype.byte_size_of(tk64));
    let (b_gshape, b_tshape, b_names, b_maps) = if cfg.b_kn {
        (
            vec![cfg.k, cfg.n],
            vec![tk64, tn64],
            ["k", "n"],
            vec![
                TileDimMap { axis: 0, source: TileIndexSource::Loop(k_depth), step: tk64 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        )
    } else {
        (
            vec![cfg.n, cfg.k],
            vec![tn64, tk64],
            ["n", "k"],
            vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
                TileDimMap { axis: 1, source: TileIndexSource::Loop(k_depth), step: tk64 },
            ],
        )
    };
    let mut b_smem = TensorView::row_major(4, cfg.dtype, b_tshape.clone(), &b_names, MemorySpace::Smem, false);
    b_smem.swizzle = best_swz(cfg.dtype.byte_size_of(b_tshape[1]));

    let views = vec![
        TensorView::row_major(0, cfg.dtype, vec![128, tk64], &["m", "k"], MemorySpace::Gmem, false),
        TensorView::row_major(1, cfg.dtype, b_tshape, &b_names, MemorySpace::Gmem, false),
        TensorView::row_major(2, cfg.out_dtype, vec![128, tn64], &["m", "n"], MemorySpace::Gmem, true),
        a_smem,
        b_smem,
        TensorView::row_major(5, ScalarDType::F32, vec![128, tn64], &["m", "n"], MemorySpace::Reg, false),
    ];
    let tile_maps = vec![
        ViewTileMap {
            view_id: 0,
            global_shape: vec![cfg.m, cfg.k],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 },
                TileDimMap { axis: 1, source: TileIndexSource::Loop(k_depth), step: tk64 },
            ],
        },
        ViewTileMap { view_id: 1, global_shape: b_gshape, mappings: b_maps },
        ViewTileMap {
            view_id: 2,
            global_shape: vec![cfg.m, cfg.n],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        },
    ];
    let barriers = vec![
        BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
        BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
    ];
    let rings = vec![RingSpec {
        id: 0,
        space: MemorySpace::Smem,
        stages: cfg.stages,
        bytes_per_stage: stage_bytes,
        full_barrier: 0,
        empty_barrier: 1,
        producer_role: 0,
        consumer_role: 1,
    }];
    let roles = vec![
        RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: Some(40) },
        RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 256, reg_target: Some(232) },
    ];
    let b_mcast = if cfg.cluster_x == 2 { 0b11 } else { 0 };
    let mut ops = vec![
        ScheduleOp::BarrierInit { barrier: 0, role: 0 },
        ScheduleOp::BarrierInit { barrier: 1, role: 0 },
    ];
    let mut op_attachments = BTreeMap::new();
    let push_cycled = |ops: &mut Vec<ScheduleOp>, atts: &mut BTreeMap<usize, TileOpAttachment>, op: ScheduleOp| {
        atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: k_depth_u8 });
        ops.push(op);
    };
    if let Some(workers) = pers_workers {
        let waves = total_units.div_ceil(u64::from(workers));
        let group_x = match cfg.grid_remap {
            GridRemap::SwizzleGroup { group_x } | GridRemap::CausalBandPartition { group_x, .. } => {
                group_x.max(1)
            }
            GridRemap::Identity => 1,
        };
        op_attachments.insert(
            ops.len(),
            TileOpAttachment::PersistentTileLoop {
                tiles_m: gx_units,
                tiles_n: gy,
                group_x,
                unit_ctas: cfg.cluster_x,
                k_tiles,
            },
        );
        ops.push(ScheduleOp::LoopStart { trip_count_hint: waves, role: 0 });
    }
    ops.push(ScheduleOp::LoopStart { trip_count_hint: k_tiles, role: 1 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: true, role: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 0, role: 0, scope: Scope::Cta, slot: 0, tx_bytes: a_bytes + b_bytes, masked_drain: false });
    op_attachments.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(k_depth_u8), drain: DrainMode::Store, defer_wait: false });
    ops.push(ScheduleOp::AsyncCopy { src: 0, dst: 3, ring: Some(0), slot: 0, bytes: a_bytes, role: 0, multicast_mask: 0 });
    op_attachments.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(k_depth_u8), drain: DrainMode::Store, defer_wait: false });
    ops.push(ScheduleOp::AsyncCopy { src: 1, dst: 4, ring: Some(0), slot: 0, bytes: b_bytes, role: 0, multicast_mask: b_mcast });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: true, role: 0 });

    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 0, role: 1, scope: Scope::Cta, slot: 0, phase: 0 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 0, slot: 0, phase: 0, for_producer: false, role: 1 });
    op_attachments.insert(
        ops.len(),
        TileOpAttachment::ProductAccum {
            transpose_lhs: false,
            transpose_rhs: !cfg.b_kn,
            accumulate_after_first: true,
            defer_wait: true,
        },
    );
    ops.push(ScheduleOp::Product { lhs: 3, rhs: 4, acc: 5, m: 128, n: cfg.tile_n, k: cfg.tile_k, cta_group: 1, role: 1 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 0, slot: 0, for_producer: false, role: 1 });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 1, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
    push_cycled(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 1, role: 0, scope: Scope::Cta, slot: 0, phase: 0 });
    ops.push(ScheduleOp::LoopEnd { role: 1 });
    let drain_idx = ops.len();
    ops.push(ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: c_bytes, role: 1, multicast_mask: 0 });
    if cfg.use_tma_store {
        op_attachments.insert(drain_idx, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false });
    }
    if pers_workers.is_some() {
        ops.push(ScheduleOp::LoopEnd { role: 0 });
    }

    let (launch_grid, launch_remap) = if let Some(workers) = pers_workers {
        ([workers * cfg.cluster_x, 1, 1], GridRemap::Identity)
    } else {
        ([gx, gy, 1], cfg.grid_remap)
    };
    let schedule = KernelSchedule {
        name: cfg.name,
        family: KernelFamily::Gemm,
        variant: LaunchVariant::Main,
        precision: PrecisionMode::FastDefault,
        grid: launch_grid,
        block: [384, 1, 1],
        cluster: [cfg.cluster_x, 1, 1],
        cta_group: 1,
        roles,
        views,
        barriers,
        rings,
        ops,
        requires_gradient_barrier: false,
    };
    let prog = TiledProgram {
        schedule,
        grid_remap: launch_remap,
        tile_maps,
        op_attachments,
        shared_backing: BTreeMap::new(),
        physical_layout: None,
    };
    crate::tile_graph::validate_tiled_program(&prog)?;
    Ok(prog)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::TargetCapabilities;
    use crate::tile_graph::validate_tiled_program_with_access_plan;
    use rime_facts::TargetSm;

    fn caps(sm: TargetSm) -> TargetCapabilities {
        let spec = rime_facts::catalog::target_for_sm(sm).expect("target catalog");
        TargetCapabilities::from_target_spec(&spec)
    }

    fn verify_all(prog: &TiledProgram, sm: TargetSm) {
        let mut owned = std::borrow::Cow::Borrowed(prog);
        let (_, access) = TiledProgram::prepare_access(&mut owned, caps(sm), |e| format!("{e:?}"), |e| format!("{e:?}"))
            .unwrap_or_else(|e| panic!("prepare_access failed for {} on {sm}: {e}", prog.schedule.name));
        validate_tiled_program_with_access_plan(owned.as_ref(), Some(&access))
            .unwrap_or_else(|e| panic!("validate_tiled_program failed for {} on {sm}: {e:?}", prog.schedule.name));
    }

    #[test]
    fn tiled_gemm_program_builders_verify_syrk_chained_batched_blackwell_wide_and_hopper_pingpong() {
        // 1. SYRK (2D & 3D batched, a_km, accumulate)
        for (batch, a_km, acc) in [(None, false, false), (Some(4), true, true)] {
            let syrk = build_tiled_syrk_program(SyrkTiledConfig {
                name: format!("test_syrk_{batch:?}_{a_km}_{acc}"),
                batch,
                m: 256,
                k: 128,
                tile: 64,
                tile_k: 64,
                dtype: ScalarDType::Bf16,
                out_dtype: ScalarDType::F32,
                a_km,
                accumulate: acc,
                stage_space: MemorySpace::Smem,
                block_threads: 128,
            })
            .expect("build_tiled_syrk_program");
            verify_all(&syrk, TargetSm::Sm103a);
            verify_all(&syrk, TargetSm::Sm80);
        }
        // 1b. Pipelined Blackwell TMEM + Hopper WGMMA SYRK (`stages=3`, single TMA self-operand)
        let syrk_bw = build_tiled_syrk_pipelined_program(SyrkPipelinedConfig {
            name: "test_syrk_bw_pipe".into(),
            batch: Some(2),
            m: 256,
            k: 192,
            tile: 128,
            tile_k: 64,
            stages: 3,
            dtype: ScalarDType::Bf16,
            out_dtype: ScalarDType::F32,
            a_km: false,
            accumulate: true,
            use_tmem: true,
            consumer_threads: 128,
            consumer_regs: 256,
        })
        .expect("build_tiled_syrk_pipelined_program bw");
        verify_all(&syrk_bw, TargetSm::Sm103a);

        // 2. Chained / QKV shared-X multi-output GEMM with independent widths + bias
        let chained = build_tiled_chained_gemm_program(ChainedGemmTiledConfig {
            name: "test_chained_qkv".into(),
            m: 256,
            k: 128,
            n_dims: vec![256, 128, 128],
            tile_m: 64,
            tile_n: 64,
            tile_k: 64,
            dtype: ScalarDType::Bf16,
            out_dtype: ScalarDType::Bf16,
            has_bias: true,
            stage_space: MemorySpace::Smem,
            block_threads: 128,
        })
        .expect("build_tiled_chained_gemm_program");
        verify_all(&chained, TargetSm::Sm103a);
        verify_all(&chained, TargetSm::Sm90a);

        // 2b. Pipelined Blackwell TMEM ChainedGemm (shared-X single TMA, 3 outputs + bias Hook)
        let chained_bw = build_tiled_chained_gemm_pipelined_program(ChainedGemmPipelinedConfig {
            name: "test_chained_bw_pipe".into(),
            m: 256,
            k: 192,
            n_dims: vec![128, 256, 64],
            tile_m: 128,
            tile_n: 64,
            tile_k: 64,
            stages: 3,
            dtype: ScalarDType::Bf16,
            out_dtype: ScalarDType::Bf16,
            has_bias: true,
            use_tmem: true,
            consumer_threads: 128,
            consumer_regs: 216,
        })
        .expect("build_tiled_chained_gemm_pipelined_program bw");
        verify_all(&chained_bw, TargetSm::Sm103a);

        // 3. 3D Batched GEMM with GQA B-batch broadcast (`batch=16, b_batch=4 -> GridDiv(Z, 4)`)
        let batched = build_tiled_batched_gemm_program(BatchedGemmTiledConfig {
            name: "test_batched_broadcast".into(),
            batch: 16,
            b_batch: 4,
            m: 128,
            n: 128,
            k: 128,
            tile_m: 64,
            tile_n: 64,
            tile_k: 64,
            splits: 1,
            ordered_partials: false,
            dtype: ScalarDType::Bf16,
            out_dtype: ScalarDType::F32,
            a_km: false,
            b_kn: true,
            epilogue_hook: None,
            hook_sides: Vec::new(),
            stage_space: MemorySpace::Smem,
            block_threads: 128,
            grid_remap: GridRemap::SwizzleGroup { group_x: 2 },
        })
        .expect("build_tiled_batched_gemm_program");
        verify_all(&batched, TargetSm::Sm103a);

        // 3b. Pipelined Blackwell 3D TMA BatchedGemm (half-SMEM 2-CTA `128x256` + GQA + TMA Store + Split-K)
        let batched_bw = build_tiled_batched_gemm_pipelined_program(BatchedGemmPipelinedConfig {
            name: "test_batched_bw_pipe_2cta".into(),
            batch: 8,
            b_batch: 2,
            m: 256,
            n: 512,
            k: 256,
            tile_m: 128,
            tile_n: 256,
            tile_k: 64,
            stages: 2,
            splits: 2,
            ordered_partials: false,
            dtype: ScalarDType::Bf16,
            out_dtype: ScalarDType::F32,
            a_km: false,
            b_kn: true,
            use_tmem: true,
            use_tma_store: true,
            consumer_threads: 128,
            consumer_regs: 216,
            epilogue_hook: None,
            hook_sides: Vec::new(),
            grid_remap: GridRemap::Identity,
        })
        .expect("build_tiled_batched_gemm_pipelined_program bw");
        verify_all(&batched_bw, TargetSm::Sm103a);

        // 4. Blackwell 2-CTA wide-N (`256×384` st=5 = 200 KiB, `256×512` st=4 = 192 KiB, `256×192` st=7 = 196 KiB)
        for (tile_n, stages, use_tma_store) in [(384u32, 5u32, true), (512, 4, true), (192, 7, false)] {
            let bw = build_tiled_blackwell_dense_gemm_program(BlackwellWideGemmConfig {
                name: format!("test_bw_2cta_256x{tile_n}_s{stages}"),
                m: 4096,
                n: 4096,
                k: 4096,
                local_m: 128,
                tile_n,
                tile_k: 64,
                stages,
                cta_group: 2,
                cluster_x: 2,
                dtype: ScalarDType::Bf16,
                out_dtype: ScalarDType::Bf16,
                use_tma_store,
                b_kn: true,
                grid_remap: GridRemap::SwizzleGroup { group_x: 4 },
                persistent_workers: Some(74),
            })
            .expect("build_tiled_blackwell_dense_gemm_program");
            verify_all(&bw, TargetSm::Sm103a);
        }

        // 4b. Blackwell 3-role 2-turn TMEM accumulator ring (`256×192 st=7` persistent)
        let bw_2turn = build_tiled_blackwell_dense_gemm_program(BlackwellWideGemmConfig {
            name: "test_bw_2cta_256x192_2turn".into(),
            m: 4096,
            n: 4096,
            k: 4096,
            local_m: 128,
            tile_n: 192,
            tile_k: 64,
            stages: 7,
            cta_group: 2,
            cluster_x: 2,
            dtype: ScalarDType::Bf16,
            out_dtype: ScalarDType::Bf16,
            use_tma_store: true,
            b_kn: true,
            grid_remap: GridRemap::SwizzleGroup { group_x: 4 },
            persistent_workers: Some(74),
        })
        .expect("build_tiled_blackwell_dense_gemm_program 2-turn");
        assert_eq!(bw_2turn.schedule.roles.len(), 3, "2-turn TMEM must emit 3 roles");
        assert_eq!(bw_2turn.schedule.rings.len(), 2, "2-turn TMEM must emit SMEM + TMEM rings");
        verify_all(&bw_2turn, TargetSm::Sm103a);

        // 5. Hopper 2-CTA clustered 2-WG alternating ping-pong (`128×192`, 384t, B-multicast,
        //    both single-wave and multi-wave persistent!)
        for pers in [None, Some(64)] {
            let hop = build_tiled_hopper_pingpong_gemm_program(HopperPingPongGemmConfig {
                name: format!("test_hopper_2cta_pingpong_{pers:?}"),
                m: 4096,
                n: 4096,
                k: 4096,
                tile_n: 192,
                tile_k: 64,
                stages: 6,
                cluster_x: 2,
                shared_epilogue_bank: false,
                use_tma_store: true,
                dtype: ScalarDType::Bf16,
                out_dtype: ScalarDType::Bf16,
                b_kn: true,
                grid_remap: GridRemap::SwizzleGroup { group_x: 2 },
                persistent_workers: pers,
            })
            .expect("build_tiled_hopper_pingpong_gemm_program");
            verify_all(&hop, TargetSm::Sm90a);
        }

        // 6. Hopper 2-CTA clustered 2-WG cooperative (`256×256 st=4`, `256×192 st=5`, shared B,
        //    384t, stmatrix 2D B128 TMA store, single-wave and persistent!)
        for (tn, st, pers) in [(256u32, 4u32, Some(66u32)), (192, 4, None)] {
            let coop = build_tiled_hopper_coop_gemm_program(HopperCoopGemmConfig {
                name: format!("test_hopper_coop_256x{tn}_{pers:?}"),
                m: 4096,
                n: 4096,
                k: 4096,
                tile_n: tn,
                tile_k: 64,
                stages: st,
                cluster_x: 2,
                use_tma_store: true,
                dtype: ScalarDType::Bf16,
                out_dtype: ScalarDType::Bf16,
                b_kn: true,
                grid_remap: GridRemap::SwizzleGroup { group_x: 8 },
                persistent_workers: pers,
            })
            .expect("build_tiled_hopper_coop_gemm_program");
            verify_all(&coop, TargetSm::Sm90a);
        }
    }
}
