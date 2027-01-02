//! Entry control shared by the tiled lowerer and single-kernel launches.
//! No thread may reserve, produce or wait on a resource before its entire
//! cluster knows whether it owns a logical tile in this replay.

use rime_schedule::dynamic_work::{
    DYNAMIC_WORK_HEADER_BYTES, DYN_FLAG_ACTIVE, DYN_FLAG_EARLY_EXIT_ENABLED,
    OFF_EARLY_EXIT_FLAG, OFF_FLAGS, OFF_KV_ACTIVE_SLOTS, ResultExtent, WorkLaunch, WorkSource,
};
use rime_schedule::tile_graph::{GridAxis, GridRemap, PersistentGrid};
use crate::codegen::abi::{
    DimConstraint, FormalKernelAbi, FormalParamRole, ScalarParamRule, dtype_bit,
};
use crate::codegen::inst::{Guard, Operand, PtxBody, PtxInst, PtxStmt, Space, parse_ptx_body};
use crate::codegen::ir::{GeneratedKernel, PtxKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::tma::BufferDType;
use super::{LoweredSchedule, ScheduleLowerError, builder};

fn load_extent(body: &mut Vec<String>, source: WorkSource) -> Result<(), ScheduleLowerError> {
    body.extend([
        "ld.param.u64 %rd_work_header, [p_dyn_hdr];".into(),
        "cvta.to.global.u64 %rd_work_header, %rd_work_header;".into(),
        format!("ld.global.u32 %r_work_flags, [%rd_work_header + {OFF_FLAGS}];"),
        format!("and.b32 %r_work_tmp, %r_work_flags, {DYN_FLAG_ACTIVE};"),
        "setp.eq.u32 %p_work_idle, %r_work_tmp, 0;".into(),
        "@%p_work_idle bra L_WORK_IDLE;".into(),
        format!("and.b32 %r_work_tmp, %r_work_flags, {DYN_FLAG_EARLY_EXIT_ENABLED};"),
        "setp.ne.u32 %p_work_idle, %r_work_tmp, 0;".into(),
        format!("@%p_work_idle ld.global.u32 %r_work_tmp, [%rd_work_header + {OFF_EARLY_EXIT_FLAG}];"),
        "setp.ne.u32 %p_work_idle, %r_work_tmp, 0;".into(),
        "@%p_work_idle bra L_WORK_IDLE;".into(),
    ]);
    if let WorkSource::Header(word) = source {
        if !word.is_valid() {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "invalid work header word at byte {}", word.tile_limit_offset
            )));
        }
        body.push(format!("ld.global.u32 %r_work_size, [%rd_work_header + {}];", word.tile_limit_offset));
    } else if let Some((pointer, capacity, slot, pitch)) = source.table() {
        body.push(format!("ld.global.u32 %r_work_tmp, [%rd_work_header + {capacity}];"));
        if matches!(source, WorkSource::RowReads(_)) {
            body.extend([
                format!("ld.global.u32 %r_work_size, [%rd_work_header + {OFF_KV_ACTIVE_SLOTS}];"),
                "min.u32 %r_work_tmp, %r_work_tmp, %r_work_size;".into(),
            ]);
        }
        body.extend([
            format!("setp.le.u32 %p_work_idle, %r_work_tmp, {slot};"),
            "@%p_work_idle bra L_WORK_IDLE;".into(),
            format!("ld.global.u64 %rd_work_header, [%rd_work_header + {pointer}];"),
            "setp.eq.u64 %p_work_idle, %rd_work_header, 0;".into(),
            "@%p_work_idle bra L_WORK_IDLE;".into(),
            format!("add.u64 %rd_work_header, %rd_work_header, {};", u64::from(slot) * u64::from(pitch)),
            "ld.global.u32 %r_work_size, [%rd_work_header];".into(),
        ]);
    }
    Ok(())
}

pub(super) fn group_width(axis: GridAxis, group: u8) -> u32 {
    if axis == GridAxis::X { u32::from(group) } else { 1 }
}

#[derive(Clone, Copy)]
pub(super) enum Projection {
    Entry,
    Lane(LogicalTile),
    Ordered(super::order::TileOrder),
    Grid([u32; 3], GridRemap, u32),
    Persistent(PersistentGrid, u32),
}

impl Projection {
    fn peer_stores(self, launch: WorkLaunch, cluster: [u32; 3]) -> bool {
        match self {
            Self::Ordered(_) => false,
            Self::Persistent(_, group) => cluster[launch.axis.index()] > group,
            Self::Grid(_, remap, _) if remap != GridRemap::Identity && launch.axis != GridAxis::Z =>
                cluster[0] > 1 || cluster[1] > 1,
            _ => cluster[launch.axis.index()] > 1,
        }
    }
}

/// Take the minimum *logical* coordinate of the cluster. Every peer
/// evaluates the same set, so early exit never strands a barrier wait.
fn project_grid(
    body: &mut Vec<String>, grid: [u32; 3], remap: GridRemap, cluster: [u32; 3], axis: GridAxis,
) {
    let logical = if axis == GridAxis::X { "%r_bx" } else { "%r_by" };
    for x in 0..cluster[0] {
        for y in 0..cluster[1] {
            for (dst, coord, size, rank) in [("%r_bx", "x", cluster[0], x), ("%r_by", "y", cluster[1], y)] {
                body.push(format!("mov.u32 {dst}, %ctaid.{coord};"));
                if size > 1 {
                    body.push(format!("div.u32 {dst}, {dst}, {size};"));
                    body.push(format!("mad.lo.u32 {dst}, {dst}, {size}, {rank};"));
                }
            }
            super::emit_grid_remap(body, grid, remap);
            if x == 0 && y == 0 {
                body.push(format!("mov.u32 %r_work_worker, {logical};"));
            } else {
                body.push(format!("min.u32 %r_work_worker, %r_work_worker, {logical};"));
            }
        }
    }
    if cluster[0] > 1 || cluster[1] > 1 {
        super::emit_grid_remap_prologue(body, grid, remap);
        body.push(format!("setp.lt.u32 %p_work_store, {logical}, %r_work_limit;"));
    }
}

/// A persistent ordinal ranges over the current rectangle, including
/// every column of every active row, independent of resident workers.
pub(super) fn project_persistent(body: &mut Vec<String>, layout: PersistentGrid) {
    let group = layout.group_x.min(layout.tiles[0]);
    if group > 1 && group < layout.tiles[0] {
        body.extend([
            format!("mul.lo.u32 %r_k, %r_work_n, {group};"),
            "div.u32 %r_off, %r_tmp, %r_k;".into(),
            "rem.u32 %r_idx, %r_tmp, %r_k;".into(),
            format!("mul.lo.u32 %r_off, %r_off, {group};"),
            "sub.u32 %r_k, %r_work_m, %r_off;".into(),
            format!("min.u32 %r_k, %r_k, {group};"),
            "div.u32 %r_by, %r_idx, %r_k;".into(),
            "rem.u32 %r_bx, %r_idx, %r_k;".into(),
            "add.u32 %r_bx, %r_bx, %r_off;".into(),
        ]);
    } else {
        body.extend([
            "div.u32 %r_by, %r_tmp, %r_work_m;".into(),
            "rem.u32 %r_bx, %r_tmp, %r_work_m;".into(),
        ]);
    }
}

/// A vector or cooperative group in a flattened loop still belongs to
/// the tile selected by the source TiledProgram. The period resets
/// after every repetition of the original axis.
#[derive(Clone, Copy)]
pub(crate) struct LogicalTile {
    pub threads: u64,
    pub period: u64,
    pub divisor: u64,
}

impl LogicalTile {
    fn project(self, ops: &mut Vec<PtxStmt>) {
        use crate::codegen::inst::{Axis, Imm, ScalarOp, SpecialReg};
        use ScalarOp::*;
        let mut emit = |name: &str, op, srcs| {
            let dst = name.into();
            ops.push(PtxStmt::Op { guard: None, inst: PtxInst::Scalar { op, dst, srcs } });
            Operand::Reg(name.into())
        };
        let number = |n| Operand::Imm(Imm::Dec(n));
        if self.period <= self.divisor {
            emit("%r_work_worker", MovU32, vec![number(0)]);
            return;
        }
        let block = emit("%r_work_worker", MovU32, vec![Operand::Special(SpecialReg::Ctaid(Axis::X))]);
        let first = emit("%rd_work_header", MulWideU32, vec![block, number(self.threads)]);
        let lane = emit("%r_work_tmp", MovU32, vec![Operand::Special(SpecialReg::Tid(Axis::X))]);
        let lane = emit("%rd_work_lane", CvtU64U32, vec![lane]);
        let step = emit("%rd_work_lane", AddU64, vec![first, lane]);
        let local = emit("%rd_work_lane", RemU64, vec![step, number(self.period)]);
        let tile = emit("%rd_work_lane", DivU64, vec![local, number(self.divisor)]);
        emit("%r_work_worker", CvtU32U64, vec![tile]);
    }
}

/// Entry point for loops that keep a verified tile map while
/// vectorizing or distributing a reduction across a warp.
pub(crate) fn bind_loop(
    kernel: &mut PtxKernel, abi: &mut FormalKernelAbi, launch: WorkLaunch, tile: Option<LogicalTile>,
) -> Result<(), ScheduleLowerError> {
    if tile.is_some() {
        kernel.reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_work_lane"]));
    }
    bind(kernel, abi, launch, tile.map_or(Projection::Entry, Projection::Lane))
}

fn gate(
    launch: WorkLaunch, cluster: [u32; 3], projection: Projection,
    producer: bool,
) -> Result<Vec<PtxStmt>, ScheduleLowerError> {
    let mut body = Vec::new();
    load_extent(&mut body, launch.source)?;
    let axis = match launch.axis {
        GridAxis::X => "x", GridAxis::Y => "y", GridAxis::Z => "z",
    };
    let width = cluster[launch.axis.index()];
    let units = launch.units_per_tile.get();
    body.extend([
        "setp.eq.u32 %p_work_idle, %r_work_size, 0;".into(),
        "@%p_work_idle bra L_WORK_IDLE;".into(),
    ]);
    if units == 1 {
        body.push("mov.u32 %r_work_limit, %r_work_size;".into());
    } else {
        body.extend([
            "sub.u32 %r_work_tmp, %r_work_size, 1;".into(),
            format!("div.u32 %r_work_tmp, %r_work_tmp, {units};"),
            "add.u32 %r_work_limit, %r_work_tmp, 1;".into(),
        ]);
    }
    // A logical result tile belongs to a cooperating CTA group.
    // A cluster can carry several such tiles; residency decides only
    // which cluster executes them. Express the active bound in CTAs
    // before deriving the worker rectangle or guarding peer stores.
    if let Projection::Grid(grid, _, group) = projection {
        body.push(format!("min.u32 %r_work_limit, %r_work_limit, {};", grid[launch.axis.index()] / group));
        if group > 1 {
            body.push(format!("mul.lo.u32 %r_work_limit, %r_work_limit, {group};"));
        }
    }
    let mut entry = Vec::new();
    match projection {
        Projection::Lane(tile) => {
            entry = parse_ptx_body(&body).map_err(ScheduleLowerError::Emit)?;
            body.clear();
            tile.project(&mut entry);
        }
        Projection::Ordered(order) => order.ordinal(&mut body, launch.axis),
        Projection::Persistent(layout, group) => {
            let [m, n] = layout.tiles;
            body.push(format!("mov.u32 %r_work_m, {m};"));
            body.push(format!("mov.u32 %r_work_n, {n};"));
            if launch.axis != GridAxis::Z {
                let dim = if launch.axis == GridAxis::X { "%r_work_m" } else { "%r_work_n" };
                let tiles_per_cluster = width / group;
                if tiles_per_cluster > 1 {
                    let capacity = layout.tiles[launch.axis.index()] * tiles_per_cluster;
                    body.push(format!("min.u32 %r_work_limit, %r_work_limit, {capacity};"));
                    body.push(format!("mul.lo.u32 %r_work_publish, %r_work_limit, {group};"));
                    body.push("sub.u32 %r_work_tmp, %r_work_limit, 1;".into());
                    body.push(format!("div.u32 %r_work_tmp, %r_work_tmp, {tiles_per_cluster};"));
                    body.push("add.u32 %r_work_limit, %r_work_tmp, 1;".into());
                }
                body.push(format!("min.u32 {dim}, {dim}, %r_work_limit;"));
            }
            body.push("mul.lo.u32 %r_work_limit, %r_work_m, %r_work_n;".into());
            body.push("mov.u32 %r_work_worker, %ctaid.x;".into());
            if cluster[0] > 1 {
                body.push(format!("div.u32 %r_work_worker, %r_work_worker, {};", cluster[0]));
            }
        }
        Projection::Grid(grid, remap, _) if remap != GridRemap::Identity && launch.axis != GridAxis::Z => {
            project_grid(&mut body, grid, remap, cluster, launch.axis);
        }
        _ => {
            body.push(format!("mov.u32 %r_work_worker, %ctaid.{axis};"));
            if width > 1 {
                body.push("setp.lt.u32 %p_work_store, %r_work_worker, %r_work_limit;".into());
                body.push(format!("div.u32 %r_work_worker, %r_work_worker, {width};"));
                body.push(format!("mul.lo.u32 %r_work_worker, %r_work_worker, {width};"));
            }
        }
    }
    body.extend([
        "setp.lt.u32 %p_work_idle, %r_work_worker, %r_work_limit;".into(),
        "@%p_work_idle bra L_WORK_ACTIVE;".into(),
        "L_WORK_IDLE:".into(),
    ]);
    if producer {
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.extend(["ret;".into(), "L_WORK_ACTIVE:".into()]);
    entry.extend(parse_ptx_body(&body).map_err(ScheduleLowerError::Emit)?);
    Ok(entry)
}

/// Bind a new trailing argument without shifting tensor map indices,
/// scratch bindings, free scalars or the aliasing of earlier arguments.
pub(super) fn bind(
    kernel: &mut PtxKernel, abi: &mut FormalKernelAbi, launch: WorkLaunch,
    projection: Projection,
) -> Result<(), ScheduleLowerError> {
    let index = u16::try_from(abi.arg_specs.len()).map_err(|_| ScheduleLowerError::Emit("work header argument index overflow".into()))?;
    let extent = kernel.body.samples.extent_operand.map(|(i, _)| {
        match (kernel.params.get(i), abi.param_roles.get(i)) {
            (Some(PtxParam { name, kind: PtxParamKind::Scalar(PtxType::U32) }), Some(FormalParamRole::ScalarU32)) => Ok(name.clone()),
            _ => Err(ScheduleLowerError::Emit(format!("work extent #{i} must be a scalar u32"))),
        }
    }).transpose()?;
    kernel.params.push(PtxParam { name: "p_dyn_hdr".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    abi.param_roles.push(FormalParamRole::DeviceArg(index));
    abi.scalar_rules.push(ScalarParamRule::Any);
    abi.arg_specs.push(builder::buf_spec_1d(dtype_bit(BufferDType::U8), DimConstraint::Fixed(DYNAMIC_WORK_HEADER_BYTES as u64)));
    abi.starts.args.push(64);
    if launch.results == ResultExtent::Full {
        // Optional aliases cannot be cleared in place. Preserve only
        // required donations, whose inactive values remain observable.
        abi.allowed_aliases.retain(|rule| rule.required);
        for ret in 0..abi.ret_specs.len() {
            let ret = ret as u16;
            if !abi.allowed_aliases.iter().any(|r| r.ret_index == ret) && !abi.zeroed_ret_indices.contains(&ret) {
                abi.zeroed_ret_indices.push(ret);
            }
        }
    }
    kernel.reg_decls.extend([
        PtxRegDecl::named(PtxType::Pred, &["%p_work_idle", "%p_work_store", "%p_work_write"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_work_header"]),
        PtxRegDecl::named(PtxType::U32, &["%r_work_worker", "%r_work_flags", "%r_work_limit", "%r_work_size", "%r_work_tmp", "%r_work_m", "%r_work_n", "%r_work_publish"]),
    ]);
    let projection = kernel.body.samples.tile_order.map_or(projection, Projection::Ordered);
    if matches!(projection, Projection::Ordered(_)) {
        kernel.reg_decls.extend(super::order::causal_grid_remap_registers(true));
        kernel.reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_work_extent", "%r_q_last"]));
        super::dedup_reg_decls(&mut kernel.reg_decls);
    }
    let old = kernel.body.stmts().map_err(ScheduleLowerError::Emit)?;
    let producer = old.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::LaunchDependents, .. }));
    let physical = match kernel.body.samples.extent_operand {
        Some((_, axis)) => WorkLaunch { axis, ..launch },
        None => launch,
    };
    let mut stmts = gate(physical, abi.required_cluster, projection, producer)?;
    let partial = projection.peer_stores(physical, abi.required_cluster);
    let mut entry = Vec::new();
    for stmt in old {
        // Every incoming programmatic edge waits before the first
        // header read. Keep its single wait on all paths.
        if matches!(stmt, PtxStmt::Op { guard: None, inst: PtxInst::DependencyWait }) {
            entry.push(stmt.clone());
            continue;
        }
        if partial && let PtxStmt::Op { inst, guard } = stmt
            && matches!(inst, PtxInst::Store { space: Space::Global | Space::Cached(_), .. }
                | PtxInst::TmaStore { .. } | PtxInst::TmaReduceAdd { .. } | PtxInst::RedGlobal { .. })
        {
            // Stores alone are conditional. Every peer still executes
            // the same producer, collective and release instructions.
            let pred = if let Some(old) = guard {
                let mut ops = Vec::new();
                let old_pred = if old.negated {
                    ops.push(format!("not.pred %p_work_write, {};", old.pred));
                    "%p_work_write"
                } else {
                    old.pred.as_str()
                };
                ops.push(format!("and.pred %p_work_write, %p_work_store, {old_pred};"));
                stmts.extend(parse_ptx_body(&ops).map_err(ScheduleLowerError::Emit)?);
                "%p_work_write"
            } else {
                "%p_work_store"
            };
            stmts.push(PtxStmt::Op { inst: inst.clone(), guard: Some(Guard { pred: pred.into(), negated: false }) });
        } else {
            stmts.push(stmt.clone());
        }
        if let Some(name) = &extent
            && let PtxStmt::Op { inst: PtxInst::Load { space: Space::Param, ty: PtxType::U32, dst, addr }, .. } = stmt
            && matches!(&addr.base, Operand::Symbol(symbol) if symbol == name)
        {
            stmts.extend(parse_ptx_body(&[format!(
                "min.u32 {}, {}, %r_work_size;", dst[0], dst[0]
            )]).map_err(ScheduleLowerError::Emit)?);
        }
    }
    entry.extend(stmts);
    let mut body = PtxBody::from(entry).with_rings(kernel.body.rings());
    body.samples = kernel.body.samples.clone();
    body.samples.work = Some((index, launch.source));
    kernel.body = body;
    Ok(())
}

pub(super) fn bind_rows(
    mut lowered: LoweredSchedule, launch: WorkLaunch,
) -> Result<LoweredSchedule, ScheduleLowerError> {
    bind(&mut lowered.kernel, &mut lowered.abi, launch, Projection::Entry)?;
    let facts = crate::codegen::legalize::NvidiaTargetFacts::for_sm(lowered.module.target_sm)
        .map_err(|e| ScheduleLowerError::TargetLookup(format!("{e:?}")))?;
    (lowered.module, lowered.ptx_text) = crate::codegen::certify::certify_static_kernel(
        lowered.kernel, facts.target_sm, facts.into(), lowered.module.ptx_version, &mut lowered.abi,
    ).map_err(ScheduleLowerError::Emit)?;
    lowered.kernel = lowered.module.kernels[0].clone();
    Ok(lowered)
}

impl GeneratedKernel {
    /// Gate a generated row, matrix, attention, recurrence or routed
    /// launch whose workers each own a tile along the selected axis.
    /// Persistent schedules use `lower_tiled_schedule_for_work` instead
    /// so every wave sees the same live logical bound.
    pub fn with_work_launch(mut self, launch: WorkLaunch) -> Result<Self, ScheduleLowerError> {
        let facts = crate::codegen::legalize::NvidiaTargetFacts::for_sm(self.module.target_sm)
            .map_err(|e| ScheduleLowerError::TargetLookup(format!("{e:?}")))?;
        let [mut kernel] = <[_; 1]>::try_from(self.module.kernels)
            .map_err(|_| ScheduleLowerError::Emit("a launch binds one kernel entry".into()))?;
        bind(&mut kernel, &mut self.formal_abi, launch, Projection::Entry)?;
        let mut generated = crate::codegen::certify::certify_kernel_turning::<String>(
            self.emitter, facts, self.plan, self.tmem_columns, kernel, self.formal_abi, self.turns,
        ).map_err(|e| ScheduleLowerError::Emit(e.to_string()))?;
        generated.prefers_mma_throughput = self.prefers_mma_throughput;
        if self.module.mma_throughput {
            generated.with_mma_throughput().map_err(ScheduleLowerError::Emit)
        } else {
            Ok(generated)
        }
    }
}

#[cfg(test)]
impl GeneratedKernel {
    /// An idle launch has no tensor arguments, maps, scratch, or
    /// shared memory available. Only the header can be touched.
    pub(crate) fn check_idle_launch(&self, source: WorkSource) {
        use rime_schedule::dynamic_work::DynamicWorkHeader;
        use crate::codegen::numbers::{self, Argument, Shape};
        let work = WorkLaunch::tiles(source);
        let bound = self.clone().with_work_launch(work.active_only()).unwrap();
        let abi = &bound.formal_abi;
        assert_eq!(abi.allowed_aliases, self.formal_abi.allowed_aliases);
        assert_eq!(abi.zeroed_ret_indices, self.formal_abi.zeroed_ret_indices);
        assert_eq!(abi.starts.args.last(), Some(&64));
        let shape = Shape {
            grid: abi.required_cluster, block: abi.required_block, cluster: abi.required_cluster,
            shared_bytes: 0, turns: 1,
        };
        let mut header = DynamicWorkHeader::new();
        header.flags = 0;
        numbers::run(bound.module.kernels[0].body.stmts().unwrap(), None, shape,
            &[("p_dyn_hdr", Argument::Buffer { buffer: 0, first: 0 })], vec![header.to_le_bytes().to_vec()]).unwrap();
    }
}
