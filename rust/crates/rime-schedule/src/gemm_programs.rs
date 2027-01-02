//! Tiled matrix products over mapped inputs, shared K scans and producer/consumer rings.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::ir::{
    BarrierSpec, KernelFamily, KernelSchedule, LaunchVariant, MemorySpace, PrecisionMode,
    RingSpec, RoleKind, RoleSpec, ScalarDType, ScheduleOp, Scope, SwizzleMode, TensorView,
};
use crate::protocol::PingPongConfig;
use crate::tile_graph::{
    DrainMode, GridAxis, GridRemap, TileDimMap, TileIndexSource, TileOpAttachment, TiledProgram,
    TiledProgramError, ViewTileMap,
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

fn bias_hook_canonical(out_dtype: ScalarDType, label: &str) -> Result<String, TiledProgramError> {
    let hook_out_dt = match out_dtype {
        ScalarDType::Bf16 => crate::hook_ir::Dtype::Bf16,
        ScalarDType::F16 => crate::hook_ir::Dtype::F16,
        ScalarDType::F32 => crate::hook_ir::Dtype::F32,
        other => {
            return Err(TiledProgramError::InvalidGlobalShape {
                view: 0,
                detail: format!("{label} unsupported output dtype {other:?}"),
            });
        }
    };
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
    Ok(b.finish()
        .map_err(|e| TiledProgramError::InvalidGlobalShape { view: 0, detail: format!("{e}") })?
        .canonical())
}

fn push_persistent_tile_loop(
    ops: &mut Vec<ScheduleOp>,
    op_attachments: &mut BTreeMap<usize, TileOpAttachment>,
    pers_workers: Option<u32>,
    total_units: u64,
    tiles_mn: (u32, u32),
    grid_remap: GridRemap,
    unit_ctas_and_k: (u32, u64),
) {
    let Some(workers) = pers_workers else {
        return;
    };
    let waves = crate::work_domain::worker_waves(total_units, u64::from(workers), 0);
    let group_x = match grid_remap {
        GridRemap::SwizzleGroup { group_x } | GridRemap::CausalBandPartition { group_x, .. } => {
            group_x
        }
        GridRemap::Identity => 1,
    };
    op_attachments.insert(
        ops.len(),
        TileOpAttachment::PersistentTileLoop {
            tiles_m: tiles_mn.0,
            tiles_n: tiles_mn.1,
            group_x,
            unit_ctas: unit_ctas_and_k.0,
            k_tiles: unit_ctas_and_k.1,
        },
    );
    ops.push(ScheduleOp::LoopStart { trip_count_hint: waves, role: 0 });
}

enum RingLoopProduct {
    Accum {
        lhs: u32,
        rhs: u32,
        acc: u32,
        mnk: [u32; 3],
        cta_group: u8,
        transpose_lhs: bool,
        transpose_rhs: bool,
    },
    Scan {
        lhs: u32,
        rhs: u32,
        part: u32,
        state: u32,
        scan: u32,
        mnk: [u32; 3],
        transpose_lhs: bool,
        transpose_rhs: bool,
    },
}

struct TmaRingKLoop {
    k_tiles: u64,
    k_depth: u8,
    ring: u32,
    full_barrier: u32,
    empty_barrier: u32,
    full_scope: Scope,
    empty_scope: Scope,
    loop_role: u32,
    consumer_role: u32,
    loads: Vec<(u32, u32, u64, u16)>,
    products: Vec<RingLoopProduct>,
}

fn push_tma_ring_k_loop(
    ops: &mut Vec<ScheduleOp>,
    op_attachments: &mut BTreeMap<usize, TileOpAttachment>,
    spec: TmaRingKLoop,
) {
    let push_cycled = |ops: &mut Vec<ScheduleOp>, atts: &mut BTreeMap<usize, TileOpAttachment>, op: ScheduleOp| {
        atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: spec.k_depth });
        ops.push(op);
    };
    let tx_bytes: u64 = spec.loads.iter().map(|l| l.2).sum();
    ops.push(ScheduleOp::LoopStart { trip_count_hint: spec.k_tiles, role: spec.loop_role });
    push_cycled(ops, op_attachments, ScheduleOp::RingAcquire { ring: spec.ring, slot: 0, phase: 0, for_producer: true, role: 0 });
    push_cycled(ops, op_attachments, ScheduleOp::BarrierArrive { barrier: spec.full_barrier, role: 0, scope: spec.full_scope, slot: 0, tx_bytes, masked_drain: false });
    for (src, dst, bytes, multicast_mask) in spec.loads {
        op_attachments.insert(ops.len(), TileOpAttachment::TmaTransfer { ring_cycle_depth: Some(spec.k_depth), drain: DrainMode::Store, defer_wait: false });
        ops.push(ScheduleOp::AsyncCopy { src, dst, ring: Some(spec.ring), slot: 0, bytes, role: 0, multicast_mask });
    }
    push_cycled(ops, op_attachments, ScheduleOp::RingRelease { ring: spec.ring, slot: 0, for_producer: true, role: 0 });

    push_cycled(ops, op_attachments, ScheduleOp::BarrierWait { barrier: spec.full_barrier, role: spec.consumer_role, scope: spec.full_scope, slot: 0, phase: 0 });
    push_cycled(ops, op_attachments, ScheduleOp::RingAcquire { ring: spec.ring, slot: 0, phase: 0, for_producer: false, role: spec.consumer_role });
    push_products(ops, op_attachments, spec.products, spec.consumer_role);
    push_cycled(ops, op_attachments, ScheduleOp::RingRelease { ring: spec.ring, slot: 0, for_producer: false, role: spec.consumer_role });
    push_cycled(ops, op_attachments, ScheduleOp::BarrierArrive { barrier: spec.empty_barrier, role: spec.consumer_role, scope: spec.empty_scope, slot: 0, tx_bytes: 0, masked_drain: false });
    push_cycled(ops, op_attachments, ScheduleOp::BarrierWait { barrier: spec.empty_barrier, role: 0, scope: spec.empty_scope, slot: 0, phase: 0 });
    ops.push(ScheduleOp::LoopEnd { role: spec.loop_role });
}

struct SingleRingWs {
    barriers: Vec<BarrierSpec>,
    rings: Vec<RingSpec>,
    roles: Vec<RoleSpec>,
    ops: Vec<ScheduleOp>,
}

/// Producer allocation for a staged product. A full-register consumer
/// has no co-resident block, so its descriptor lanes keep their entry allocation.
pub fn product_producer_registers(consumer_threads: u32, consumer_regs: u32) -> u32 {
    if consumer_threads == 128 && consumer_regs == 256 { 128 } else { 40 }
}

fn single_ring_ws_scaffold(
    stages: u32,
    stage_bytes: u64,
    consumer_threads: u32,
    consumer_regs: u32,
    tmem_cols: Option<u32>,
) -> SingleRingWs {
    let barriers = vec![
        BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
        BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
    ];
    let rings = vec![RingSpec {
        id: 0, space: MemorySpace::Smem, stages, bytes_per_stage: stage_bytes,
        full_barrier: 0, empty_barrier: 1, producer_role: 0, consumer_role: 1,
    }];
    let producer_regs = product_producer_registers(consumer_threads, consumer_regs);
    let roles = vec![
        RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: Some(producer_regs) },
        RoleSpec { id: 1, kind: RoleKind::Consumer, threads: consumer_threads, reg_target: Some(consumer_regs) },
    ];
    let mut ops = vec![
        ScheduleOp::BarrierInit { barrier: 0, role: 0 },
        ScheduleOp::BarrierInit { barrier: 1, role: 0 },
    ];
    if let Some(cols) = tmem_cols {
        ops.push(ScheduleOp::TmemAlloc { alloc_id: 0, columns: cols, cta_group: 1, role: 1 });
    }
    SingleRingWs { barriers, rings, roles, ops }
}

type SchedParts = (Vec<RoleSpec>, Vec<TensorView>, Vec<BarrierSpec>, Vec<RingSpec>, Vec<ScheduleOp>);
type ProgParts = (GridRemap, Vec<ViewTileMap>, BTreeMap<usize, TileOpAttachment>, BTreeMap<u32, u32>);

fn wgmma_or_tmem_acc_space(
    use_tmem: bool,
    dtype: ScalarDType,
    tile_m: u32,
    tile_n: u32,
    consumer_threads: u32,
) -> MemorySpace {
    let use_wgmma_reg = !use_tmem
        && matches!(dtype, ScalarDType::Bf16 | ScalarDType::F16 | ScalarDType::F8E4M3 | ScalarDType::F8E5M2)
        && tile_m >= 64
        && tile_m.is_multiple_of(64)
        && (8..=256).contains(&tile_n)
        && tile_n.is_multiple_of(8)
        && (tile_m / 64) <= consumer_threads / 128;
    if use_tmem {
        MemorySpace::Tmem
    } else if use_wgmma_reg {
        MemorySpace::Reg
    } else {
        MemorySpace::Smem
    }
}

fn push_products(
    ops: &mut Vec<ScheduleOp>,
    op_attachments: &mut BTreeMap<usize, TileOpAttachment>,
    products: Vec<RingLoopProduct>,
    role: u32,
) {
    for prod in products {
        match prod {
            RingLoopProduct::Accum { lhs, rhs, acc, mnk: [m, n, k], cta_group, transpose_lhs, transpose_rhs } => {
                op_attachments.insert(
                    ops.len(),
                    TileOpAttachment::ProductAccum {
                        transpose_lhs,
                        transpose_rhs,
                        accumulate_after_first: true,
                        defer_wait: true,
                    },
                );
                ops.push(ScheduleOp::Product { lhs, rhs, acc, m, n, k, cta_group, role });
            }
            RingLoopProduct::Scan { lhs, rhs, part, state, scan, mnk: [m, n, k], transpose_lhs, transpose_rhs } => {
                op_attachments.insert(
                    ops.len(),
                    TileOpAttachment::Product { transpose_lhs, transpose_rhs },
                );
                ops.push(ScheduleOp::Product { lhs, rhs, acc: part, m, n, k, cta_group: 1, role });
                ops.push(ScheduleOp::ScanStep { state, input: part, output: scan, role });
            }
        }
    }
}

fn dense_b_layout(
    [n, k]: [u64; 2],
    local_n: u64,
    tn64: u64,
    tk64: u64,
    k_depth: u32,
    b_kn: bool,
    cta_group: u8,
) -> (Vec<u64>, Vec<u64>, [&'static str; 2], Vec<TileDimMap>) {
    let mut b_n_maps = vec![TileDimMap {
        axis: usize::from(b_kn),
        source: TileIndexSource::Grid(GridAxis::Y),
        step: tn64,
    }];
    if cta_group == 2 {
        b_n_maps.push(TileDimMap {
            axis: usize::from(b_kn),
            source: TileIndexSource::GridMod { axis: GridAxis::X, modulus: 2 },
            step: local_n,
        });
    }
    let (b_gshape, b_tshape, b_names, mut b_maps) = if b_kn {
        (
            vec![k, n],
            vec![tk64, local_n],
            ["k", "n"],
            vec![TileDimMap { axis: 0, source: TileIndexSource::Loop(k_depth), step: tk64 }],
        )
    } else {
        (
            vec![n, k],
            vec![local_n, tk64],
            ["n", "k"],
            vec![TileDimMap { axis: 1, source: TileIndexSource::Loop(k_depth), step: tk64 }],
        )
    };
    b_maps.extend(b_n_maps);
    (b_gshape, b_tshape, b_names, b_maps)
}

fn dense_tile_maps(
    dims: [u64; 3],
    (step_m, tn64, tk64): (u64, u64, u64),
    k_depth: u32,
    (b_gshape, b_maps): (Vec<u64>, Vec<TileDimMap>),
) -> Vec<ViewTileMap> {
    let [m, n, k] = dims;
    vec![
        ViewTileMap {
            view_id: 0,
            global_shape: vec![m, k],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: step_m },
                TileDimMap { axis: 1, source: TileIndexSource::Loop(k_depth), step: tk64 },
            ],
        },
        ViewTileMap { view_id: 1, global_shape: b_gshape, mappings: b_maps },
        ViewTileMap {
            view_id: 2,
            global_shape: vec![m, n],
            mappings: vec![
                TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: step_m },
                TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
            ],
        },
    ]
}

fn finish_gemm_program(
    name: String,
    dims: [[u32; 3]; 3],
    cta_group: u8,
    sched_parts: SchedParts,
    prog_parts: ProgParts,
) -> Result<TiledProgram, TiledProgramError> {
    let [grid, block, cluster] = dims;
    let (roles, views, barriers, rings, ops) = sched_parts;
    let (grid_remap, tile_maps, op_attachments, shared_backing) = prog_parts;
    let schedule = KernelSchedule {
        name,
        family: KernelFamily::Gemm,
        variant: LaunchVariant::Main,
        precision: PrecisionMode::FastDefault,
        grid,
        block,
        cluster,
        cta_group,
        roles,
        views,
        barriers,
        rings,
        ops,
        requires_gradient_barrier: false,
    };
    let prog = TiledProgram {
        schedule,
        grid_remap,
        tile_maps,
        op_attachments,
        physical_layout: None,
    };
    let prog = shared_backing.into_iter().fold(prog, |p, (alias, backing)| p.with_shared_backing(alias, backing));
    crate::tile_graph::validate_tiled_program(&prog)?;
    Ok(prog)
}

/// A serial K scan or a producer/consumer ring. The caller selects the
/// transport and the matrix layout independently of batching and epilogues.
#[derive(Clone, Copy, Debug)]
pub enum ProductPipeline {
    Scan { space: MemorySpace, threads: u32 },
    Ring {
        stages: u32,
        use_tmem: bool,
        consumer_threads: u32,
        consumer_regs: u32,
        use_tma_store: bool,
        swizzles: [SwizzleMode; 2],
    },
}

impl ProductPipeline {
    fn stage(self) -> MemorySpace {
        match self {
            Self::Scan { space, .. } => space,
            Self::Ring { .. } => MemorySpace::Smem,
        }
    }
}

struct Output {
    rhs: u32,
    dst: u32,
    narrower: bool,
    drain: DrainMode,
    hook: Option<(String, Vec<u32>)>,
}

/// Products sharing one LHS, one K induction and one lifetime for their
/// staging buffers. A scan can reuse the same partial across all outputs.
struct Products {
    name: String,
    grid: [u32; 3],
    remap: GridRemap,
    views: Vec<TensorView>,
    maps: Vec<ViewTileMap>,
    lhs: u32,
    outputs: Vec<Output>,
    tile: [u32; 3],
    transpose: [bool; 2],
    k_tiles: u64,
    predicate_inputs: bool,
    backing: BTreeMap<u32, u32>,
}

impl Products {
    fn build(mut self, pipeline: ProductPipeline) -> Result<TiledProgram, TiledProgramError> {
        let [m, n, k] = self.tile;
        let [transpose_lhs, transpose_rhs] = self.transpose;
        let stage = pipeline.stage();
        let (threads, swizzles, acc_space, tma_store, consumer) = match pipeline {
            ProductPipeline::Scan { threads, .. } => (threads, [SwizzleMode::None; 2], stage, false, 0),
            ProductPipeline::Ring { use_tmem, consumer_threads, use_tma_store, swizzles, .. } => {
                let acc = wgmma_or_tmem_acc_space(
                    use_tmem, self.views[self.lhs as usize].dtype, m, n, consumer_threads,
                );
                (128 + consumer_threads, swizzles, acc, use_tma_store, 1)
            }
        };
        let mut loads = Vec::new();
        for (i, src) in std::iter::once(self.lhs).chain(self.outputs.iter().map(|o| o.rhs)).enumerate() {
            let input = &self.views[src as usize];
            let (extent, transposed, axis) = if i == 0 { (m, transpose_lhs, "m") } else { (n, !transpose_rhs, "n") };
            let shape = [u64::from(extent), u64::from(k)];
            let bytes = input.dtype.byte_size_of(shape[0] * shape[1]);
            let dst = self.views.len() as u32;
            let (shape, axes) = if transposed { ([shape[1], shape[0]], ["k", axis]) } else { (shape, [axis, "k"]) };
            let mut tile = TensorView::row_major(dst, input.dtype, shape.to_vec(), &axes, stage, false);
            tile.swizzle = swizzles[usize::from(i != 0)];
            if consumer == 0 && stage == MemorySpace::Smem && transposed
                && matches!(input.dtype, ScalarDType::F8E4M3 | ScalarDType::F8E5M2 | ScalarDType::F32)
            {
                tile.major_to_minor = vec![1, 0];
            }
            self.views.push(tile);
            loads.push((src, dst, bytes, 0));
        }
        let mut matrix = |space| {
            let id = self.views.len() as u32;
            self.views.push(TensorView::row_major(id, ScalarDType::F32, vec![m.into(), n.into()], &["m", "n"], space, false));
            id
        };
        let accs: Vec<_> = self.outputs.iter().map(|_| matrix(acc_space)).collect();
        let scan = (self.outputs.len() > 1 && acc_space == stage)
            .then(|| (matrix(stage), matrix(stage)));
        let columns = (acc_space == MemorySpace::Tmem).then(|| crate::plan::tmem_alloc_ncols(n * accs.len() as u32));
        let mut atts = BTreeMap::new();
        let SingleRingWs { roles, barriers, rings, mut ops } = match pipeline {
            ProductPipeline::Ring { stages, consumer_threads, consumer_regs, .. } => {
                let bytes = loads.iter().map(|l| l.2.next_multiple_of(128)).sum();
                single_ring_ws_scaffold(stages, bytes, consumer_threads, consumer_regs, columns)
            }
            ProductPipeline::Scan { .. } => SingleRingWs {
                roles: vec![RoleSpec { id: 0, kind: RoleKind::Uniform, threads, reg_target: None }],
                barriers: vec![], rings: vec![], ops: vec![],
            },
        };
        if scan.is_some() {
            for &dst in &accs {
                ops.push(ScheduleOp::GenericStore { dst, space: stage, role: consumer });
            }
            if stage == MemorySpace::Smem {
                ops.push(ScheduleOp::ProxyFence { space: stage, scope: Scope::Cta, role: consumer });
            }
        }
        let lhs = loads[0].1;
        let products = accs.iter().zip(&loads[1..]).map(|(&acc, &(_, rhs, _, _))| match scan {
            Some((part, scan)) => RingLoopProduct::Scan {
                lhs, rhs, part, scan, state: acc, mnk: self.tile, transpose_lhs, transpose_rhs,
            },
            None => RingLoopProduct::Accum {
                lhs, rhs, acc, mnk: self.tile, cta_group: 1, transpose_lhs, transpose_rhs,
            },
        }).collect();
        let k_tiles = self.k_tiles;
        if matches!(pipeline, ProductPipeline::Ring { .. }) {
            push_tma_ring_k_loop(&mut ops, &mut atts, TmaRingKLoop {
                k_tiles, k_depth: 0, ring: 0, full_barrier: 0, empty_barrier: 1,
                full_scope: Scope::Cta, empty_scope: Scope::Cta, loop_role: 0, consumer_role: consumer,
                loads, products,
            });
        } else {
            ops.push(ScheduleOp::LoopStart { trip_count_hint: k_tiles, role: 0 });
            for (i, (src, dst, bytes, multicast_mask)) in loads.into_iter().enumerate() {
                if self.predicate_inputs || (i != 0 && self.outputs[i - 1].narrower) {
                    atts.insert(ops.len(), TileOpAttachment::PredicatedOob);
                }
                ops.push(ScheduleOp::AsyncCopy { src, dst, ring: None, slot: 0, bytes, role: 0, multicast_mask });
            }
            push_products(&mut ops, &mut atts, products, consumer);
            ops.push(ScheduleOp::LoopEnd { role: 0 });
        }
        let single_output = accs.len() == 1;
        for (out, src) in self.outputs.into_iter().zip(accs) {
            let dst = out.dst;
            let dtype = self.views[dst as usize].dtype;
            let idx = ops.len();
            if let Some((program_canonical, sides)) = out.hook {
                let mut inputs = vec![src];
                inputs.extend(sides);
                ops.push(ScheduleOp::elementwise(inputs, dst, consumer));
                atts.insert(idx, TileOpAttachment::Hook { program_canonical });
                continue;
            }
            let mirror = matches!(out.drain, DrainMode::SymmetricMirror { .. });
            let acc_in = match out.drain { DrainMode::SymmetricMirror { acc_in } => acc_in, _ => None };
            if acc_space == stage && (dtype != ScalarDType::F32 || acc_in.is_some() || mirror) {
                let mut inputs = vec![src];
                inputs.extend(acc_in);
                ops.push(ScheduleOp::elementwise(inputs, dst, consumer));
            } else {
                let bytes = dtype.byte_size_of(u64::from(m) * u64::from(n));
                ops.push(ScheduleOp::AsyncCopy { src, dst, ring: None, slot: 0, bytes, role: consumer, multicast_mask: 0 });
            }
            if tma_store && !mirror && ((acc_space == MemorySpace::Tmem && m == 128)
                || (acc_space == MemorySpace::Reg && matches!(m, 64 | 128))) {
                atts.insert(idx, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: out.drain, defer_wait: false });
            } else if mirror || out.drain == DrainMode::ReduceAdd {
                atts.insert(idx, TileOpAttachment::Drain(out.drain));
            } else if out.narrower {
                atts.insert(idx, TileOpAttachment::PredicatedOob);
            } else if acc_space == MemorySpace::Tmem && n <= 128 && m == 128 && single_output {
                atts.insert(idx, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore));
            }
        }
        if let Some(columns) = columns {
            ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns, cta_group: 1, role: consumer });
        }
        finish_gemm_program(
            self.name, [self.grid, [threads, 1, 1], [1; 3]], 1,
            (roles, self.views, barriers, rings, ops), (self.remap, self.maps, atts, self.backing),
        )
    }
}

/// A matrix is described in logical (outer, K) order. Transposition
/// permutes shape, strides and tile sources together.
struct MatrixViews {
    views: Vec<TensorView>,
    maps: Vec<ViewTileMap>,
}

impl MatrixViews {
    fn matrix(
        &mut self,
        dtype: ScalarDType,
        batch: Option<(u64, TileIndexSource)>,
        axes: [(&str, u64, u64, TileIndexSource); 2],
        output: bool,
    ) -> u32 {
        let mut names = Vec::new();
        let mut shape = Vec::new();
        let mut global_shape = Vec::new();
        let mut mappings = Vec::new();
        let leading = batch.map(|(b, source)| ("b", b, 1, source));
        for (axis, (name, dim, step, source)) in leading.into_iter().chain(axes).enumerate() {
            names.push(name);
            global_shape.push(dim);
            shape.push(step);
            mappings.push(TileDimMap { axis, source, step });
        }
        let id = self.views.len() as u32;
        self.views.push(TensorView::row_major(id, dtype, shape, &names, MemorySpace::Gmem, output));
        self.maps.push(ViewTileMap { view_id: id, global_shape, mappings });
        id
    }
}

#[derive(Debug, Clone)]
pub struct MatrixProduct {
    pub name: String,
    pub dims: [u64; 3],
    pub tile: [u32; 3],
    pub dtype: ScalarDType,
    pub out_dtype: ScalarDType,
    pub grid_remap: GridRemap,
    pub pipeline: ProductPipeline,
}

#[derive(Debug, Clone)]
pub enum MatrixLayout {
    Symmetric { batch: Option<u32>, a_km: bool, accumulate: bool },
    Rectangular {
        batch: Option<(u32, u32)>,
        a_km: bool,
        b_kn: bool,
        splits: u32,
        ordered_partials: bool,
        epilogue_hook: Option<String>,
        hook_sides: Vec<(ScalarDType, Vec<u64>, bool)>,
    },
}

impl MatrixProduct {
    pub fn build(self, layout: MatrixLayout) -> Result<TiledProgram, TiledProgramError> {
        use TileIndexSource::{Grid, GridDiv, GridMod, Loop};
        let [m, n, k] = self.dims;
        let [tm, tn, tk] = self.tile.map(u64::from);
        let (batch, a_km, b_kn, splits, ordered, accumulate, hook, sides, symmetric) = match layout {
            MatrixLayout::Symmetric { batch, a_km, accumulate } => {
                if m != n || tm != tn {
                    return Err(TiledProgramError::InvalidGridRemap("mirror requires square tiles and output".into()));
                }
                (batch.map(|b| (b, b)), a_km, a_km, 1, false, accumulate, None, vec![], true)
            }
            MatrixLayout::Rectangular { batch, a_km, b_kn, splits, ordered_partials, epilogue_hook, hook_sides } => {
                (batch, a_km, b_kn, splits, ordered_partials, false, epilogue_hook, hook_sides, false)
            }
        };
        let (ba, bb) = batch.unwrap_or((1, 1));
        if ba == 0 || bb == 0 || !ba.is_multiple_of(bb) || splits == 0 || tk == 0 || k == 0 {
            return Err(TiledProgramError::InvalidGlobalShape { view: 0, detail: "invalid batch broadcast, splits or K extent".into() });
        }
        let gz = ba.checked_mul(splits).ok_or_else(|| TiledProgramError::InvalidGridRemap("batch grid overflow".into()))?;
        let k_tiles = k.div_ceil(tk).div_ceil(splits.into());
        let z = |count| batch.map(|_| {
            let div = gz / count;
            (u64::from(count), if div == 1 { Grid(GridAxis::Z) } else { GridDiv { axis: GridAxis::Z, div } })
        });
        let (x, y) = (ceil_u32(m, tm, 0, "M")?, ceil_u32(n, tn, 1, "N")?);
        let (row, col) = if symmetric { (GridAxis::Y, GridAxis::X) } else { (GridAxis::X, GridAxis::Y) };
        let m_axis = ("m", m, tm, Grid(row));
        let n_axis = (if symmetric { "m" } else { "n" }, n, tn, Grid(col));
        let k_axis = ("k", k, tk, Loop(0));
        let mut v = MatrixViews { views: vec![], maps: vec![] };
        for (outer, transpose, count) in [(m_axis, a_km, ba), (n_axis, b_kn, bb)] {
            let axes = if transpose { [k_axis, outer] } else { [outer, k_axis] };
            let id = v.matrix(self.dtype, z(count), axes, false);
            if splits > 1 {
                v.maps[id as usize].mappings.push(TileDimMap {
                    axis: usize::from(batch.is_some()) + usize::from(!transpose),
                    source: GridMod { axis: GridAxis::Z, modulus: splits }, step: k_tiles * tk,
                });
            }
        }
        let output_z = if ordered && splits > 1 {
            Some((u64::from(gz), Grid(GridAxis::Z)))
        } else {
            z(ba)
        };
        let axes = [m_axis, ("n", n, tn, Grid(col))];
        let dst = v.matrix(self.out_dtype, output_z, axes, true);
        let drain = if symmetric {
            let acc_in = accumulate.then(|| v.matrix(self.out_dtype, output_z, axes, false));
            v.views[dst as usize].aliased_input = acc_in;
            DrainMode::SymmetricMirror { acc_in }
        } else if splits > 1 && !ordered {
            DrainMode::ReduceAdd
        } else {
            DrainMode::Store
        };
        let mut side_ids = Vec::new();
        for (dtype, shape, aliased) in sides {
            let id = if aliased {
                let id = v.matrix(dtype, output_z, axes, false);
                v.views[dst as usize].aliased_input = Some(id);
                id
            } else {
                let id = v.views.len() as u32;
                let names: &[&str] = match shape.len() {
                    1 => &["n"], 2 => &["b", "n"], _ => &["b", "m", "n"],
                };
                v.views.push(TensorView::row_major(id, dtype, shape, names, MemorySpace::Gmem, false));
                id
            };
            side_ids.push(id);
        }
        Products {
            name: self.name, grid: [x, y, gz], remap: self.grid_remap, views: v.views, maps: v.maps,
            lhs: 0, outputs: vec![Output { rhs: 1, dst, narrower: false, drain, hook: hook.map(|h| (h, side_ids)) }],
            tile: self.tile, transpose: [a_km, !b_kn], k_tiles, predicate_inputs: splits > 1,
            backing: if symmetric { BTreeMap::from([(1, 0)]) } else { BTreeMap::new() },
        }.build(self.pipeline)
    }

    /// ABI order is X, all weights, optional biases, all outputs.
    pub fn shared_left(self, widths: &[u64], has_bias: bool) -> Result<TiledProgram, TiledProgramError> {
        use TileIndexSource::{Grid, Loop};
        let [m, n, k] = self.dims;
        let [tm, tn, tk] = self.tile.map(u64::from);
        if widths.len() < 2 || widths.contains(&0) || widths.iter().max() != Some(&n) || tk == 0 || k == 0 {
            return Err(TiledProgramError::InvalidGlobalShape { view: 0, detail: "invalid shared product widths or K extent".into() });
        }
        let mut v = MatrixViews { views: vec![], maps: vec![] };
        let row = ("m", m, tm, Grid(GridAxis::X));
        let col = |w| ("n", w, tn, Grid(GridAxis::Y));
        let inner = ("k", k, tk, Loop(0));
        let lhs = v.matrix(self.dtype, None, [row, inner], false);
        let weights: Vec<_> = widths.iter().map(|&w| v.matrix(self.dtype, None, [col(w), inner], false)).collect();
        let bias_start = v.views.len() as u32;
        if has_bias {
            for &w in widths {
                v.views.push(TensorView::row_major(v.views.len() as u32, ScalarDType::F32, vec![w], &["n"], MemorySpace::Gmem, false));
            }
        }
        let bias = has_bias.then(|| bias_hook_canonical(self.out_dtype, "shared product")).transpose()?;
        let outputs = widths.iter().zip(weights).enumerate().map(|(i, (&w, rhs))| Output {
            rhs, dst: v.matrix(self.out_dtype, None, [row, col(w)], true),
            narrower: w < n, drain: DrainMode::Store,
            hook: bias.as_ref().map(|h| (h.clone(), vec![bias_start + i as u32])),
        }).collect();
        Products {
            name: self.name, grid: [ceil_u32(m, tm, lhs, "M")?, ceil_u32(n, tn, 1, "N")?, 1],
            remap: self.grid_remap, views: v.views, maps: v.maps, lhs, outputs, tile: self.tile,
            transpose: [false, true], k_tiles: k.div_ceil(tk), predicate_inputs: false, backing: BTreeMap::new(),
        }.build(self.pipeline)
    }
}

fn push_register_drain(
    ops: &mut Vec<ScheduleOp>,
    op_attachments: &mut BTreeMap<usize, TileOpAttachment>,
    src_dst_role: (u32, u32, u32),
    c_bytes: u64,
    use_tma_store: bool,
    close_persistent: bool,
) {
    let drain_idx = ops.len();
    ops.push(ScheduleOp::AsyncCopy {
        src: src_dst_role.0,
        dst: src_dst_role.1,
        ring: None,
        slot: 0,
        bytes: c_bytes,
        role: src_dst_role.2,
        multicast_mask: 0,
    });
    if use_tma_store {
        op_attachments.insert(
            drain_idx,
            TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false },
        );
    }
    if close_persistent {
        ops.push(ScheduleOp::LoopEnd { role: 0 });
    }
}

/// Split a tensor-core tile along N, or share B across register consumers.
#[derive(Debug, Clone, Copy)]
pub enum Distribution {
    SplitColumns { local_rows: u32, group: u8, available_columns: u32 },
    Cooperative,
    Alternating { shared_epilogue_bank: bool },
}

#[derive(Debug, Clone)]
pub struct ClusterProduct {
    pub name: String,
    pub dims: [u64; 3],
    pub distribution: Distribution,
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u32,
    pub cluster_x: u32,
    pub dtype: ScalarDType,
    pub out_dtype: ScalarDType,
    pub swizzles: [SwizzleMode; 2],
    pub use_tma_store: bool,
    pub b_kn: bool,
    pub grid_remap: GridRemap,
    pub persistent_workers: Option<u32>,
}

pub fn build_cluster_product(cfg: ClusterProduct) -> Result<TiledProgram, TiledProgramError> {
    let [m, n, k] = cfg.dims;
    let (local_rows, cta_group, accumulator) = match cfg.distribution {
        Distribution::SplitColumns { local_rows, group, .. } => (local_rows, group, MemorySpace::Tmem),
        _ => (128, 1, MemorySpace::Reg),
    };
    let cg = u32::from(cta_group);
    if !matches!(cg, 1 | 2) || cfg.cluster_x == 0 || !cfg.cluster_x.is_multiple_of(cg)
        || cfg.stages < 2 || cfg.tile_k == 0 || k == 0 || !cfg.tile_n.is_multiple_of(cg) {
        return Err(TiledProgramError::InvalidGridRemap("invalid tiled cluster or reduction dimensions".into()));
    }
    let peers = if cg == 2 { cfg.cluster_x / cg } else { 1 };
    let cluster_m = cfg.cluster_x / peers;
    let gx_units = ceil_u32(m, u64::from(local_rows), 0, "M")?.div_ceil(cluster_m);
    let gy_units = ceil_u32(n, u64::from(cfg.tile_n), 1, "N")?.div_ceil(peers);
    let total_units = u64::from(gx_units) * u64::from(gy_units);
    if cfg.persistent_workers == Some(0) {
        return Err(TiledProgramError::InvalidGridRemap("persistent launch has no workers".into()));
    }
    let pers_workers = cfg.persistent_workers.filter(|&w| u64::from(w) < total_units);
    let k_depth = u32::from(pers_workers.is_some());
    let k_depth_u8 = k_depth as u8;
    let (tn64, tk64) = (u64::from(cfg.tile_n), u64::from(cfg.tile_k));
    let k_tiles = k.div_ceil(tk64);
    let gy = gy_units * peers;
    let (launch_grid, launch_remap) = if let Some(workers) = pers_workers {
        ([workers * cluster_m, peers, 1], GridRemap::Identity)
    } else {
        ([gx_units * cluster_m, gy, 1], if peers > 1 { GridRemap::Identity } else { cfg.grid_remap })
    };
    let local_n = tn64 / u64::from(cg);
    let local_m = u64::from(local_rows);
    let (b_gshape, b_tshape, b_names, b_maps) = dense_b_layout([n, k], local_n, tn64, tk64, k_depth, cfg.b_kn, cta_group);
    let mut tile_maps = dense_tile_maps(cfg.dims, (local_m, tn64, tk64), k_depth, (b_gshape, b_maps));
    let rows = if matches!(cfg.distribution, Distribution::Alternating { .. }) { local_m / 2 } else { local_m };
    let a_bytes = cfg.dtype.byte_size_of(rows * tk64);
    let b_bytes = cfg.dtype.byte_size_of(local_n * tk64);
    let stage_bytes = a_bytes.next_multiple_of(128) + b_bytes.next_multiple_of(128);
    let c_bytes = cfg.out_dtype.byte_size_of(rows * tn64);
    let mut views = vec![
        TensorView::row_major(0, cfg.dtype, vec![rows, tk64], &["m", "k"], MemorySpace::Gmem, false),
        TensorView::row_major(1, cfg.dtype, b_tshape.clone(), &b_names, MemorySpace::Gmem, false),
        TensorView::row_major(2, cfg.out_dtype, vec![rows, tn64], &["m", "n"], MemorySpace::Gmem, true),
        TensorView::row_major(3, cfg.dtype, vec![rows, tk64], &["m", "k"], MemorySpace::Smem, false),
        TensorView::row_major(4, cfg.dtype, b_tshape, &b_names, MemorySpace::Smem, false),
    ];
    views[3].swizzle = cfg.swizzles[0];
    views[4].swizzle = cfg.swizzles[1];
    if let Distribution::Alternating { shared_epilogue_bank } = cfg.distribution {
        let pp_cfg = PingPongConfig {
            stages: cfg.stages,
            in_flight: 1,
            cluster_ctas: cfg.cluster_x,
            peer_sliced_b: cfg.cluster_x == 2,
            private_epi_banks: !shared_epilogue_bank,
            tx_bytes_per_step: cfg.dtype.byte_size_of((64 + tn64) * tk64),
        };
        // Validate the actual geometry here. The finite interleaving model is
        // exercised independently of kernel construction in protocol tests.
        pp_cfg.validate().map_err(|why| TiledProgramError::InvalidGridRemap(
            format!("invalid alternating product pipeline: {why:?}"),
        ))?;

        for id in [3, 4, 0, 2] {
            let mut alias = views[id].clone();
            alias.id = views.len() as u32;
            views.push(alias);
        }
        for id in [9, 10] {
            views.push(TensorView::row_major(id, ScalarDType::F32, vec![rows, tn64], &["m", "n"], accumulator, false));
        }
        tile_maps.extend([
            ViewTileMap {
                view_id: 7,
                global_shape: vec![m, k],
                mappings: vec![
                    TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 },
                    TileDimMap { axis: 0, source: TileIndexSource::Const, step: 64 },
                    TileDimMap { axis: 1, source: TileIndexSource::Loop(k_depth), step: tk64 },
                ],
            },
            ViewTileMap {
                view_id: 8,
                global_shape: vec![m, n],
                mappings: vec![
                    TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 128 },
                    TileDimMap { axis: 0, source: TileIndexSource::Const, step: 64 },
                    TileDimMap { axis: 1, source: TileIndexSource::Grid(GridAxis::Y), step: tn64 },
                ],
            },
        ]);

        let mut barriers = vec![
            BarrierSpec { id: 0, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
            BarrierSpec { id: 1, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
            BarrierSpec { id: 2, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
            BarrierSpec { id: 4, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: true },
            BarrierSpec { id: 5, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false },
        ];
        if shared_epilogue_bank {
            barriers.push(BarrierSpec { id: 3, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false });
        }
        if pers_workers.is_some() {
            barriers.push(BarrierSpec { id: 6, scope: Scope::Cta, expected_arrivals: 1, track_tx_bytes: false });
        }
        let rings = vec![
            RingSpec { id: 0, space: MemorySpace::Smem, stages: cfg.stages.div_ceil(2), bytes_per_stage: stage_bytes, full_barrier: 0, empty_barrier: 1, producer_role: 0, consumer_role: 1 },
            RingSpec { id: 1, space: MemorySpace::Smem, stages: cfg.stages / 2, bytes_per_stage: stage_bytes, full_barrier: 4, empty_barrier: 5, producer_role: 0, consumer_role: 2 },
        ];
        let roles = vec![
            RoleSpec { id: 0, kind: RoleKind::Producer, threads: 128, reg_target: Some(40) },
            RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 128, reg_target: Some(232) },
            RoleSpec { id: 2, kind: RoleKind::Consumer, threads: 128, reg_target: Some(232) },
        ];

        let b_mcast = if cfg.cluster_x == 2 { 0b11 } else { 0 };
        let mut ops: Vec<ScheduleOp> = barriers
            .iter()
            .map(|b| ScheduleOp::BarrierInit { barrier: b.id, role: 0 })
            .collect();
        let mut op_attachments = BTreeMap::new();
        push_persistent_tile_loop(
            &mut ops, &mut op_attachments, pers_workers, total_units,
            (gx_units, gy), cfg.grid_remap, (cfg.cluster_x, k_tiles),
        );
        push_tma_ring_k_loop(
            &mut ops,
            &mut op_attachments,
            TmaRingKLoop {
                k_tiles, k_depth: k_depth_u8, ring: 0, full_barrier: 0, empty_barrier: 1,
                full_scope: Scope::Cta, empty_scope: Scope::Cta, loop_role: 1, consumer_role: 1,
                loads: vec![(0, 3, a_bytes, 0), (1, 4, b_bytes, b_mcast)],
                products: vec![RingLoopProduct::Accum {
                    lhs: 3, rhs: 4, acc: 9, mnk: [64, cfg.tile_n, cfg.tile_k], cta_group: 1,
                    transpose_lhs: false, transpose_rhs: !cfg.b_kn,
                }],
            },
        );
        ops.push(ScheduleOp::BarrierArrive { barrier: 2, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
        push_register_drain(&mut ops, &mut op_attachments, (9, 2, 1), c_bytes, cfg.use_tma_store, false);
        if shared_epilogue_bank {
            ops.push(ScheduleOp::BarrierArrive { barrier: 3, role: 1, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
        }
        ops.push(ScheduleOp::BarrierWait { barrier: 2, role: 2, scope: Scope::Cta, slot: 0, phase: 0 });
        push_tma_ring_k_loop(
            &mut ops,
            &mut op_attachments,
            TmaRingKLoop {
                k_tiles, k_depth: k_depth_u8, ring: 1, full_barrier: 4, empty_barrier: 5,
                full_scope: Scope::Cta, empty_scope: Scope::Cta, loop_role: 2, consumer_role: 2,
                loads: vec![(7, 5, a_bytes, 0), (1, 6, b_bytes, b_mcast)],
                products: vec![RingLoopProduct::Accum {
                    lhs: 5, rhs: 6, acc: 10, mnk: [64, cfg.tile_n, cfg.tile_k], cta_group: 1,
                    transpose_lhs: false, transpose_rhs: !cfg.b_kn,
                }],
            },
        );
        if shared_epilogue_bank {
            ops.push(ScheduleOp::BarrierWait { barrier: 3, role: 2, scope: Scope::Cta, slot: 0, phase: 0 });
        }
        if pers_workers.is_some() {
            ops.push(ScheduleOp::BarrierArrive { barrier: 6, role: 2, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
            ops.push(ScheduleOp::BarrierWait { barrier: 6, role: 1, scope: Scope::Cta, slot: 0, phase: 0 });
        }
        push_register_drain(&mut ops, &mut op_attachments, (10, 8, 2), c_bytes, cfg.use_tma_store, pers_workers.is_some());

        return finish_gemm_program(
            cfg.name,
            [launch_grid, [384, 1, 1], [cfg.cluster_x, 1, 1]],
            1,
            (roles, views, barriers, rings, ops),
            (launch_remap, tile_maps, op_attachments, BTreeMap::from([(7, 0), (8, 2)])),
        );
    }
    views.push(TensorView::row_major(5, ScalarDType::F32, vec![rows, tn64], &["m", "n"], accumulator, false));
    let Distribution::SplitColumns { available_columns, .. } = cfg.distribution else {
        let SingleRingWs { barriers, rings, roles, mut ops } =
            single_ring_ws_scaffold(cfg.stages, stage_bytes, 256, 232, None);
        let b_mcast = if cfg.cluster_x == 2 { 0b11 } else { 0 };
        let mut op_attachments = BTreeMap::new();
        push_persistent_tile_loop(
            &mut ops, &mut op_attachments, pers_workers, total_units,
            (gx_units, gy), cfg.grid_remap, (cfg.cluster_x, k_tiles),
        );
        let coop_k_loop = TmaRingKLoop {
            k_tiles, k_depth: k_depth_u8, ring: 0, full_barrier: 0, empty_barrier: 1,
            full_scope: Scope::Cta, empty_scope: Scope::Cta, loop_role: 1, consumer_role: 1,
            loads: vec![(0, 3, a_bytes, 0), (1, 4, b_bytes, b_mcast)],
            products: vec![RingLoopProduct::Accum {
                lhs: 3, rhs: 4, acc: 5, mnk: [128, cfg.tile_n, cfg.tile_k], cta_group: 1,
                transpose_lhs: false, transpose_rhs: !cfg.b_kn,
            }],
        };
        push_tma_ring_k_loop(&mut ops, &mut op_attachments, coop_k_loop);
        push_register_drain(&mut ops, &mut op_attachments, (5, 2, 1), c_bytes, cfg.use_tma_store, pers_workers.is_some());

        return finish_gemm_program(
            cfg.name,
            [launch_grid, [384, 1, 1], [cfg.cluster_x, 1, 1]],
            1,
            (roles, views, barriers, rings, ops),
            (launch_remap, tile_maps, op_attachments, BTreeMap::new()),
        );
    };
    let is_layout_b = cta_group == 2 && local_rows == 64;
    let phys_turn_cols = if is_layout_b { cfg.tile_n / 2 } else { cfg.tile_n };
    let use_2turn_tmem = pers_workers.is_some() && cfg.use_tma_store
        && phys_turn_cols <= available_columns / 2 && (local_rows == 128 || is_layout_b);
    let tmem_turns = if use_2turn_tmem { 2 } else { 1 };
    let tmem_cols = crate::plan::tmem_alloc_ncols(phys_turn_cols * tmem_turns);
    let full_scope = if cta_group == 2 { Scope::Cluster } else { Scope::Cta };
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
            RoleSpec { id: 0, kind: RoleKind::Producer, threads: 96, reg_target: Some(40) },
            RoleSpec { id: 1, kind: RoleKind::Consumer, threads: 32, reg_target: Some(40) },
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
    ops.push(ScheduleOp::TmemAlloc { alloc_id: 0, columns: tmem_cols, cta_group, role: 1 });
    let mut op_attachments = BTreeMap::new();
    let push_cycled_0 = |ops: &mut Vec<ScheduleOp>, atts: &mut BTreeMap<usize, TileOpAttachment>, op: ScheduleOp| {
        atts.insert(ops.len(), TileOpAttachment::RingCycle { loop_depth: 0 });
        ops.push(op);
    };
    push_persistent_tile_loop(
        &mut ops,
        &mut op_attachments,
        pers_workers,
        total_units,
        (gx_units, gy_units),
        cfg.grid_remap,
        (cluster_m * peers, k_tiles),
    );
    if use_2turn_tmem {
        push_cycled_0(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 1, slot: 0, phase: 0, for_producer: true, role: 1 });
    }
    let a_mcast_mask = if peers == 2 { 0x5u16 } else { 0u16 };
    push_tma_ring_k_loop(
        &mut ops,
        &mut op_attachments,
        TmaRingKLoop {
            k_tiles,
            k_depth: k_depth_u8,
            ring: 0,
            full_barrier: 0,
            empty_barrier: 1,
            full_scope,
            empty_scope: Scope::Cta,
            loop_role: 0,
            consumer_role: 1,
            loads: vec![(0, 3, a_bytes, a_mcast_mask), (1, 4, b_bytes, 0)],
            products: vec![RingLoopProduct::Accum {
                lhs: 3,
                rhs: 4,
                acc: 5,
                mnk: [local_rows, cfg.tile_n, cfg.tile_k],
                cta_group,
                transpose_lhs: false,
                transpose_rhs: !cfg.b_kn,
            }],
        },
    );
    if use_2turn_tmem {
        push_cycled_0(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 2, role: 1, scope: full_scope, slot: 0, tx_bytes: 0, masked_drain: false });
        push_cycled_0(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 1, slot: 0, for_producer: true, role: 1 });
        push_cycled_0(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 2, role: 2, scope: full_scope, slot: 0, phase: 0 });
        push_cycled_0(&mut ops, &mut op_attachments, ScheduleOp::RingAcquire { ring: 1, slot: 0, phase: 0, for_producer: false, role: 2 });
    }
    let drain_idx = ops.len();
    ops.push(ScheduleOp::AsyncCopy { src: 5, dst: 2, ring: None, slot: 0, bytes: c_bytes, role: ep_role, multicast_mask: 0 });
    if cfg.use_tma_store {
        op_attachments.insert(drain_idx, TileOpAttachment::TmaTransfer { ring_cycle_depth: None, drain: DrainMode::Store, defer_wait: false });
    } else if cfg.tile_n <= 128 && pers_workers.is_none() {
        op_attachments.insert(drain_idx, TileOpAttachment::Drain(DrainMode::ReleaseBeforeStore));
    }
    if use_2turn_tmem {
        push_cycled_0(&mut ops, &mut op_attachments, ScheduleOp::RingRelease { ring: 1, slot: 0, for_producer: false, role: 2 });
        push_cycled_0(&mut ops, &mut op_attachments, ScheduleOp::BarrierArrive { barrier: 3, role: 2, scope: Scope::Cta, slot: 0, tx_bytes: 0, masked_drain: false });
        push_cycled_0(&mut ops, &mut op_attachments, ScheduleOp::BarrierWait { barrier: 3, role: 1, scope: Scope::Cta, slot: 0, phase: 0 });
    }
    if pers_workers.is_some() {
        ops.push(ScheduleOp::LoopEnd { role: 0 });
    }
    if cta_group == 2 {
        ops.push(ScheduleOp::ClusterPeerRelease { alloc_id: 0, scope: Scope::Cluster, role: ep_role });
    }
    ops.push(ScheduleOp::TmemDealloc { alloc_id: 0, columns: tmem_cols, cta_group, role: ep_role });

    finish_gemm_program(
        cfg.name,
        [launch_grid, [256, 1, 1], [cluster_m, peers, 1]],
        cta_group,
        (roles, views, barriers, rings, ops),
        (launch_remap, tile_maps, op_attachments, BTreeMap::new()),
    )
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
            let syrk = MatrixProduct {
                name: format!("test_syrk_{batch:?}_{a_km}_{acc}"), dims: [256, 256, 128], tile: [64, 64, 64],
                dtype: ScalarDType::Bf16, out_dtype: ScalarDType::F32, grid_remap: GridRemap::Identity,
                pipeline: ProductPipeline::Scan { threads: 128, space: MemorySpace::Smem },
            }.build(MatrixLayout::Symmetric { batch, a_km, accumulate: acc })
            .expect("matrix product");
            verify_all(&syrk, TargetSm::Sm103a);
            verify_all(&syrk, TargetSm::Sm80);
        }
        // 1b. Pipelined Blackwell TMEM + Hopper WGMMA SYRK (`stages=3`, single TMA self-operand)
        let syrk_bw = MatrixProduct {
            name: "test_syrk_bw_pipe".into(), dims: [256, 256, 192], tile: [128, 128, 64],
            dtype: ScalarDType::Bf16, out_dtype: ScalarDType::F32, grid_remap: GridRemap::Identity,
            pipeline: ProductPipeline::Ring { stages: 3, use_tmem: true, consumer_threads: 128, consumer_regs: 256, use_tma_store: false, swizzles: [SwizzleMode::B128; 2] },
        }.build(MatrixLayout::Symmetric { batch: Some(2), a_km: false, accumulate: true })
        .expect("matrix product");
        verify_all(&syrk_bw, TargetSm::Sm103a);

        for batch in [None, Some((3, 1))] {
            let ordered = MatrixProduct {
                name: "ordered_partials".into(), dims: [128, 64, 256], tile: [128, 64, 64],
                dtype: ScalarDType::Bf16, out_dtype: ScalarDType::F32, grid_remap: GridRemap::Identity,
                pipeline: ProductPipeline::Scan { threads: 128, space: MemorySpace::Smem },
            }.build(MatrixLayout::Rectangular {
                batch, a_km: false, b_kn: true, splits: 2, ordered_partials: true,
                epilogue_hook: None, hook_sides: vec![],
            }).unwrap();
            verify_all(&ordered, TargetSm::Sm103a);
            let out = ordered.tile_maps.iter().find(|v| v.view_id == 2).unwrap();
            assert_eq!(out.global_shape, vec![u64::from(ordered.schedule.grid[2]), 128, 64]);
        }

        // 2. Chained / QKV shared-X multi-output GEMM with independent widths + bias
        let chained = MatrixProduct {
            name: "test_chained_qkv".into(), dims: [256, 256, 128], tile: [64, 64, 64],
            dtype: ScalarDType::Bf16, out_dtype: ScalarDType::Bf16, grid_remap: GridRemap::Identity,
            pipeline: ProductPipeline::Scan { threads: 128, space: MemorySpace::Smem },
        }.shared_left(&[256, 128, 128], true)
        .expect("matrix product");
        verify_all(&chained, TargetSm::Sm103a);
        verify_all(&chained, TargetSm::Sm90a);

        // The bias epilogue reads each independent product in place, with
        // the same single TMA transfer for X as an unbiased projection.
        for (sm, tm, space) in [
            (TargetSm::Sm103a, 128, MemorySpace::Tmem),
            (TargetSm::Sm90a, 64, MemorySpace::Reg),
        ] {
            let chain = MatrixProduct {
                name: "test_panel_chain".into(), dims: [256, 256, 192], tile: [tm, 64, 64],
                dtype: ScalarDType::Bf16, out_dtype: ScalarDType::Bf16, grid_remap: GridRemap::Identity,
                pipeline: ProductPipeline::Ring {
                    stages: 3, use_tmem: space == MemorySpace::Tmem, consumer_threads: 128,
                    consumer_regs: 216, use_tma_store: false, swizzles: [SwizzleMode::B128; 2],
                },
            }.shared_left(&[128, 256, 64], true).expect("matrix product");
            verify_all(&chain, sm);
            let inputs: std::collections::BTreeSet<_> = chain.schedule.ops.iter().filter_map(|op| match op {
                ScheduleOp::Elementwise { inputs, .. } => Some(inputs[0]),
                _ => None,
            }).collect();
            assert_eq!(inputs.len(), 3);
            assert!(inputs.into_iter().all(|id| chain.schedule.views[id as usize].space == space));
        }

        // 3. 3D Batched GEMM with GQA B-batch broadcast (`batch=16, b_batch=4 -> GridDiv(Z, 4)`)
        let batched = MatrixProduct {
            name: "test_batched_broadcast".into(), dims: [128, 128, 128], tile: [64, 64, 64],
            dtype: ScalarDType::Bf16, out_dtype: ScalarDType::F32, grid_remap: GridRemap::SwizzleGroup { group_x: 2 },
            pipeline: ProductPipeline::Scan { threads: 128, space: MemorySpace::Smem },
        }.build(MatrixLayout::Rectangular {
            batch: Some((16, 4)), a_km: false, b_kn: true,
            splits: 1, ordered_partials: false, epilogue_hook: None, hook_sides: Vec::new(),
        })
        .expect("matrix product");
        verify_all(&batched, TargetSm::Sm103a);

        // 3b. Pipelined Blackwell 3D TMA BatchedGemm (half-SMEM 2-CTA `128x256` + GQA + TMA Store + Split-K)
        let batched_bw = MatrixProduct {
            name: "test_batched_bw_pipe_2cta".into(), dims: [256, 512, 256], tile: [128, 256, 64],
            dtype: ScalarDType::Bf16, out_dtype: ScalarDType::F32, grid_remap: GridRemap::Identity,
            pipeline: ProductPipeline::Ring { stages: 2, use_tmem: true, consumer_threads: 128, consumer_regs: 216, use_tma_store: true, swizzles: [SwizzleMode::B128; 2] },
        }.build(MatrixLayout::Rectangular {
            batch: Some((8, 2)), a_km: false, b_kn: true,
            splits: 2, ordered_partials: false, epilogue_hook: None, hook_sides: Vec::new(),
        })
        .expect("matrix product");
        verify_all(&batched_bw, TargetSm::Sm103a);

        // 4. Blackwell 2-CTA wide-N (`256×384` st=5 = 200 KiB, `256×512` st=4 = 192 KiB, `256×192` st=7 = 196 KiB)
        for (tile_n, stages, use_tma_store) in [(384u32, 5u32, true), (512, 4, true), (192, 7, false)] {
            let bw = build_cluster_product(ClusterProduct {
                swizzles: [SwizzleMode::B128; 2],
                name: format!("test_bw_2cta_256x{tile_n}_s{stages}"),
                dims: [4096; 3], distribution: Distribution::SplitColumns { local_rows: 128, group: 2, available_columns: 512 },
                tile_n,
                tile_k: 64,
                stages,
                cluster_x: 2,
                dtype: ScalarDType::Bf16,
                out_dtype: ScalarDType::Bf16,
                use_tma_store,
                b_kn: true,
                grid_remap: GridRemap::SwizzleGroup { group_x: 4 },
                persistent_workers: Some(74),
            })
            .expect("cluster product");
            verify_all(&bw, TargetSm::Sm103a);
        }

        // 4b. Blackwell 3-role 2-turn TMEM accumulator ring (`256×192 st=7` persistent)
        let bw_2turn = build_cluster_product(ClusterProduct {
            swizzles: [SwizzleMode::B128; 2],
            name: "test_bw_2cta_256x192_2turn".into(),
            dims: [4096; 3], distribution: Distribution::SplitColumns { local_rows: 128, group: 2, available_columns: 512 },
            tile_n: 192,
            tile_k: 64,
            stages: 7,
            cluster_x: 2,
            dtype: ScalarDType::Bf16,
            out_dtype: ScalarDType::Bf16,
            use_tma_store: true,
            b_kn: true,
            grid_remap: GridRemap::SwizzleGroup { group_x: 4 },
            persistent_workers: Some(74),
        })
        .expect("cluster product");
        assert_eq!(bw_2turn.schedule.roles.len(), 3, "2-turn TMEM must emit 3 roles");
        assert_eq!(bw_2turn.schedule.rings.len(), 2, "2-turn TMEM must emit SMEM + TMEM rings");
        verify_all(&bw_2turn, TargetSm::Sm103a);

        // 5. Hopper 2-CTA clustered 2-WG alternating ping-pong (`128×192`, 384t, B-multicast,
        //    both single-wave and multi-wave persistent!)
        for pers in [None, Some(64)] {
            let hop = build_cluster_product(ClusterProduct {
                swizzles: [SwizzleMode::B128; 2],
                name: format!("test_hopper_2cta_pingpong_{pers:?}"),
                dims: [4096; 3], distribution: Distribution::Alternating { shared_epilogue_bank: false },
                tile_n: 192,
                tile_k: 64,
                stages: 6,
                cluster_x: 2,
                use_tma_store: true,
                dtype: ScalarDType::Bf16,
                out_dtype: ScalarDType::Bf16,
                b_kn: true,
                grid_remap: GridRemap::SwizzleGroup { group_x: 2 },
                persistent_workers: pers,
            })
            .expect("cluster product");
            verify_all(&hop, TargetSm::Sm90a);
            // Exercise the full three-turn handoff that exceeds the old
            // construction-time exploration bound. Derive the protocol
            // from the generated schedule, including its cluster scope.
            let ring = &hop.schedule.rings[0];
            let cfg = PingPongConfig {
                stages: hop.schedule.rings.iter().map(|r| r.stages).sum(), in_flight: 1,
                cluster_ctas: hop.schedule.cluster[0], peer_sliced_b: true,
                private_epi_banks: true, tx_bytes_per_step: ring.bytes_per_stage,
            };
            crate::protocol::model_check_ping_pong(cfg, &[4, 4, 4], usize::MAX)
                .expect("the alternating products exhaust the whole reachable frontier");
        }

        // 6. Hopper 2-CTA clustered 2-WG cooperative (`256×256 st=4`, `256×192 st=5`, shared B,
        //    384t, stmatrix 2D B128 TMA store, single-wave and persistent!)
        for (tn, st, pers) in [(256u32, 4u32, Some(66u32)), (192, 4, None)] {
            let coop = build_cluster_product(ClusterProduct {
                swizzles: [SwizzleMode::B128; 2],
                name: format!("test_hopper_coop_256x{tn}_{pers:?}"),
                dims: [4096; 3], distribution: Distribution::Cooperative,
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
            .expect("cluster product");
            verify_all(&coop, TargetSm::Sm90a);
        }

        // 7. Ampere / Ada / SM120 `MmaSync` dense GEMM (`sm_80`..`sm_120a`)
        for (sm, b_kn) in [(TargetSm::Sm80, false), (TargetSm::Sm89, true), (TargetSm::Sm120a, false)] {
            let ms = MatrixProduct {
                name: format!("test_ms_dense_{sm:?}_{b_kn}"), dims: [256, 256, 128], tile: [64, 64, 32],
                dtype: ScalarDType::Bf16, out_dtype: ScalarDType::Bf16, grid_remap: GridRemap::SwizzleGroup { group_x: 2 },
                pipeline: ProductPipeline::Scan { threads: 128, space: MemorySpace::Smem },
            }.build(MatrixLayout::Rectangular {
                batch: None, a_km: false, b_kn,
                splits: 1, ordered_partials: false, epilogue_hook: None, hook_sides: vec![],
            })
            .expect("matrix product");
            verify_all(&ms, sm);
        }
    }
}
