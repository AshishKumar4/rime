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
use crate::codegen::inst::{Addr, Axis, Operand, PtxInst, PtxStmt, ScalarOp as S, Space, SpecialReg, EmitPtx, immediate as n, register as r};
use crate::codegen::inst::{Guard, PtxBody};
use crate::codegen::ir::{GeneratedKernel, PtxKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::tma::BufferDType;
use super::{LoweredSchedule, ScheduleLowerError, builder};

fn load_extent(body: &mut impl EmitPtx, source: WorkSource) -> Result<(), ScheduleLowerError> {
    body.emit_all([
        PtxStmt::instruction(PtxInst::Load { space: Space::Param, ty: PtxType::U64, dst: vec!["%rd_work_header".into()], addr: Addr { base: Operand::Symbol("p_dyn_hdr".into()), offset: 0 } }),
        PtxStmt::scalar(S::CvtaGlobalU64, "%rd_work_header", [r("%rd_work_header")]),
        PtxStmt::instruction(PtxInst::Load { space: Space::Global, ty: PtxType::U32, dst: vec!["%r_work_flags".into()], addr: Addr { base: r("%rd_work_header"), offset: OFF_FLAGS as i64 } }),
        PtxStmt::scalar(S::AndB32, "%r_work_tmp", [r("%r_work_flags"), n(DYN_FLAG_ACTIVE as u64)]),
        PtxStmt::scalar(S::SetpEqU32, "%p_work_idle", [r("%r_work_tmp"), n(0)]),
        PtxStmt::guarded("%p_work_idle", false, PtxInst::Bra { target: "L_WORK_IDLE".into() }),
        PtxStmt::scalar(S::AndB32, "%r_work_tmp", [r("%r_work_flags"), n(DYN_FLAG_EARLY_EXIT_ENABLED as u64)]),
        PtxStmt::scalar(S::SetpNeU32, "%p_work_idle", [r("%r_work_tmp"), n(0)]),
        PtxStmt::guarded("%p_work_idle", false, PtxInst::Load { space: Space::Global, ty: PtxType::U32, dst: vec!["%r_work_tmp".into()], addr: Addr { base: r("%rd_work_header"), offset: OFF_EARLY_EXIT_FLAG as i64 } }),
        PtxStmt::scalar(S::SetpNeU32, "%p_work_idle", [r("%r_work_tmp"), n(0)]),
        PtxStmt::guarded("%p_work_idle", false, PtxInst::Bra { target: "L_WORK_IDLE".into() }),
    ]);
    if let WorkSource::Header(word) = source {
        if !word.is_valid() {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "invalid work header word at byte {}", word.tile_limit_offset
            )));
        }
        body.emit(PtxStmt::instruction(PtxInst::Load { space: Space::Global, ty: PtxType::U32, dst: vec!["%r_work_size".into()], addr: Addr { base: r("%rd_work_header"), offset: word.tile_limit_offset as i64 } }));
    } else if let Some((pointer, capacity, slot, pitch)) = source.table() {
        body.emit(PtxStmt::instruction(PtxInst::Load { space: Space::Global, ty: PtxType::U32, dst: vec!["%r_work_tmp".into()], addr: Addr { base: r("%rd_work_header"), offset: capacity as i64 } }));
        if matches!(source, WorkSource::RowReads(_)) {
            body.emit_all([
                PtxStmt::instruction(PtxInst::Load { space: Space::Global, ty: PtxType::U32, dst: vec!["%r_work_size".into()], addr: Addr { base: r("%rd_work_header"), offset: OFF_KV_ACTIVE_SLOTS as i64 } }),
                PtxStmt::scalar(S::MinU32, "%r_work_tmp", [r("%r_work_tmp"), r("%r_work_size")]),
            ]);
        }
        body.emit_all([
            PtxStmt::scalar(S::SetpLeU32, "%p_work_idle", [r("%r_work_tmp"), n(slot as u64)]),
            PtxStmt::guarded("%p_work_idle", false, PtxInst::Bra { target: "L_WORK_IDLE".into() }),
            PtxStmt::instruction(PtxInst::Load { space: Space::Global, ty: PtxType::U64, dst: vec!["%rd_work_header".into()], addr: Addr { base: r("%rd_work_header"), offset: pointer as i64 } }),
            PtxStmt::scalar(S::SetpEqU64, "%p_work_idle", [r("%rd_work_header"), n(0)]),
            PtxStmt::guarded("%p_work_idle", false, PtxInst::Bra { target: "L_WORK_IDLE".into() }),
            PtxStmt::scalar(S::AddU64, "%rd_work_header", [r("%rd_work_header"), n(u64::from(slot) * u64::from(pitch))]),
            PtxStmt::instruction(PtxInst::Load { space: Space::Global, ty: PtxType::U32, dst: vec!["%r_work_size".into()], addr: Addr { base: r("%rd_work_header"), offset: 0 } }),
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
    Ordered(super::order::TileOrder),
    Grid([u32; 3], GridRemap, u32),
    Persistent(PersistentGrid, u32),
}

/// Persistent layouts iterate a two-dimensional rectangle of clusters.
/// Only an incomplete cluster needs a separate per-peer publication bound.
pub(super) fn published_tiles(launch: WorkLaunch, cluster: [u32; 3], group: u32) -> Option<u32> {
    let width = cluster[launch.axis.index()];
    (launch.axis != GridAxis::Z && width > group).then(|| width / group)
}

impl Projection {
    fn peer_stores(self, launch: WorkLaunch, cluster: [u32; 3]) -> bool {
        match self {
            Self::Ordered(_) => false,
            Self::Persistent(_, group) => published_tiles(launch, cluster, group).is_some(),
            Self::Grid(_, remap, _) if remap != GridRemap::Identity && launch.axis != GridAxis::Z =>
                cluster[0] > 1 || cluster[1] > 1,
            _ => cluster[launch.axis.index()] > 1,
        }
    }
}

/// Take the minimum *logical* coordinate of the cluster. Every peer
/// evaluates the same set, so early exit never strands a barrier wait.
fn project_grid(
    body: &mut impl EmitPtx, grid: [u32; 3], remap: GridRemap, cluster: [u32; 3], axis: GridAxis,
) {
    let logical = if axis == GridAxis::X { "%r_bx" } else { "%r_by" };
    for x in 0..cluster[0] {
        for y in 0..cluster[1] {
            for (dst, coord, size, rank) in [("%r_bx", Axis::X, cluster[0], x), ("%r_by", Axis::Y, cluster[1], y)] {
                body.emit(PtxStmt::scalar(S::MovU32, dst, [Operand::Special(SpecialReg::Ctaid(coord))]));
                if size > 1 {
                    body.emit(PtxStmt::scalar(S::DivU32, dst, [r(dst), n(size as u64)]));
                    body.emit(PtxStmt::scalar(S::MadLoU32, dst, [r(dst), n(size as u64), n(rank as u64)]));
                }
            }
            super::emit_grid_remap(body, grid, remap);
            if x == 0 && y == 0 {
                body.emit(PtxStmt::scalar(S::MovU32, "%r_work_worker", [r(logical)]));
            } else {
                body.emit(PtxStmt::scalar(S::MinU32, "%r_work_worker", [r("%r_work_worker"), r(logical)]));
            }
        }
    }
    if cluster[0] > 1 || cluster[1] > 1 {
        super::emit_grid_remap_prologue(body, grid, remap);
        body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_work_store", [r(logical), r("%r_work_limit")]));
    }
}

/// A persistent ordinal ranges over the current rectangle, including
/// every column of every active row, independent of resident workers.
pub(super) fn project_persistent(body: &mut impl EmitPtx, layout: PersistentGrid) {
    let group = layout.group_x.min(layout.tiles[0]);
    if group > 1 && group < layout.tiles[0] {
        body.emit_all([
            PtxStmt::scalar(S::MulLoU32, "%r_k", [r("%r_work_n"), n(group as u64)]),
            PtxStmt::scalar(S::DivU32, "%r_off", [r("%r_tmp"), r("%r_k")]),
            PtxStmt::scalar(S::RemU32, "%r_idx", [r("%r_tmp"), r("%r_k")]),
            PtxStmt::scalar(S::MulLoU32, "%r_off", [r("%r_off"), n(group as u64)]),
            PtxStmt::scalar(S::SubU32, "%r_k", [r("%r_work_m"), r("%r_off")]),
            PtxStmt::scalar(S::MinU32, "%r_k", [r("%r_k"), n(group as u64)]),
            PtxStmt::scalar(S::DivU32, "%r_by", [r("%r_idx"), r("%r_k")]),
            PtxStmt::scalar(S::RemU32, "%r_bx", [r("%r_idx"), r("%r_k")]),
            PtxStmt::scalar(S::AddU32, "%r_bx", [r("%r_bx"), r("%r_off")]),
        ]);
    } else {
        body.emit_all([
            PtxStmt::scalar(S::DivU32, "%r_by", [r("%r_tmp"), r("%r_work_m")]),
            PtxStmt::scalar(S::RemU32, "%r_bx", [r("%r_tmp"), r("%r_work_m")]),
        ]);
    }
}

fn gate(
    launch: WorkLaunch, cluster: [u32; 3], projection: Projection,
    producer: bool,
) -> Result<Vec<PtxStmt>, ScheduleLowerError> {
    let mut body = Vec::<PtxStmt>::new();
    load_extent(&mut body, launch.source)?;
    let axis = Axis::ALL[launch.axis.index()];
    let width = cluster[launch.axis.index()];
    let units = launch.units_per_tile.get();
    body.emit_all([
        PtxStmt::scalar(S::SetpEqU32, "%p_work_idle", [r("%r_work_size"), n(0)]),
        PtxStmt::guarded("%p_work_idle", false, PtxInst::Bra { target: "L_WORK_IDLE".into() }),
    ]);
    if units == 1 {
        body.emit(PtxStmt::scalar(S::MovU32, "%r_work_limit", [r("%r_work_size")]));
    } else {
        body.emit_all([
            PtxStmt::scalar(S::SubU32, "%r_work_tmp", [r("%r_work_size"), n(1)]),
            PtxStmt::scalar(S::DivU32, "%r_work_tmp", [r("%r_work_tmp"), n(units as u64)]),
            PtxStmt::scalar(S::AddU32, "%r_work_limit", [r("%r_work_tmp"), n(1)]),
        ]);
    }
    // A logical result tile belongs to a cooperating CTA group.
    // A cluster can carry several such tiles; residency decides only
    // which cluster executes them. Express the active bound in CTAs
    // before deriving the worker rectangle or guarding peer stores.
    if let Projection::Grid(grid, _, group) = projection {
        body.emit(PtxStmt::scalar(S::MinU32, "%r_work_limit", [r("%r_work_limit"), n(u64::from(grid[launch.axis.index()] / group))]));
        if group > 1 {
            body.emit(PtxStmt::scalar(S::MulLoU32, "%r_work_limit", [r("%r_work_limit"), n(group as u64)]));
        }
    }
    match projection {
        Projection::Ordered(order) => order.ordinal(&mut body, launch.axis),
        Projection::Persistent(layout, group) => {
            let [m, columns] = layout.tiles;
            body.emit(PtxStmt::scalar(S::MovU32, "%r_work_m", [n(m as u64)]));
            body.emit(PtxStmt::scalar(S::MovU32, "%r_work_n", [n(columns as u64)]));
            if launch.axis != GridAxis::Z {
                let dim = if launch.axis == GridAxis::X { "%r_work_m" } else { "%r_work_n" };
                if let Some(tiles_per_cluster) = published_tiles(launch, cluster, group) {
                    let capacity = layout.tiles[launch.axis.index()] * tiles_per_cluster;
                    body.emit(PtxStmt::scalar(S::MinU32, "%r_work_limit", [r("%r_work_limit"), n(capacity as u64)]));
                    body.emit(PtxStmt::scalar(S::MulLoU32, "%r_work_publish", [r("%r_work_limit"), n(group as u64)]));
                    body.emit(PtxStmt::scalar(S::SubU32, "%r_work_tmp", [r("%r_work_limit"), n(1)]));
                    body.emit(PtxStmt::scalar(S::DivU32, "%r_work_tmp", [r("%r_work_tmp"), n(tiles_per_cluster as u64)]));
                    body.emit(PtxStmt::scalar(S::AddU32, "%r_work_limit", [r("%r_work_tmp"), n(1)]));
                }
                body.emit(PtxStmt::scalar(S::MinU32, dim, [r(dim), r("%r_work_limit")]));
            }
            body.emit(PtxStmt::scalar(S::MulLoU32, "%r_work_limit", [r("%r_work_m"), r("%r_work_n")]));
            body.emit(PtxStmt::scalar(S::MovU32, "%r_work_worker", [Operand::Special(SpecialReg::Ctaid(Axis::X))]));
            if cluster[0] > 1 {
                body.emit(PtxStmt::scalar(S::DivU32, "%r_work_worker", [r("%r_work_worker"), n((cluster[0]) as u64)]));
            }
        }
        Projection::Grid(grid, remap, _) if remap != GridRemap::Identity && launch.axis != GridAxis::Z => {
            project_grid(&mut body, grid, remap, cluster, launch.axis);
        }
        _ => {
            body.emit(PtxStmt::scalar(S::MovU32, "%r_work_worker", [Operand::Special(SpecialReg::Ctaid(axis))]));
            if width > 1 {
                body.emit(PtxStmt::scalar(S::SetpLtU32, "%p_work_store", [r("%r_work_worker"), r("%r_work_limit")]));
                body.emit(PtxStmt::scalar(S::DivU32, "%r_work_worker", [r("%r_work_worker"), n(width as u64)]));
                body.emit(PtxStmt::scalar(S::MulLoU32, "%r_work_worker", [r("%r_work_worker"), n(width as u64)]));
            }
        }
    }
    body.emit_all([
        PtxStmt::scalar(S::SetpLtU32, "%p_work_idle", [r("%r_work_worker"), r("%r_work_limit")]),
        PtxStmt::guarded("%p_work_idle", false, PtxInst::Bra { target: "L_WORK_ACTIVE".into() }),
        PtxStmt::Label("L_WORK_IDLE".into()),
    ]);
    if producer {
        body.emit(PtxStmt::instruction(PtxInst::LaunchDependents));
    }
    body.emit_all([PtxStmt::instruction(PtxInst::Ret), PtxStmt::Label("L_WORK_ACTIVE".into())]);
    Ok(body)
}

/// Bind a new trailing argument without shifting tensor map indices,
/// scratch bindings, free scalars or the aliasing of earlier arguments.
pub(super) fn bind(
    kernel: &mut PtxKernel, abi: &mut FormalKernelAbi, launch: WorkLaunch,
    projection: Projection,
) -> Result<(), ScheduleLowerError> {
    let index = u8::try_from(abi.arg_specs.len()).map_err(|_| ScheduleLowerError::Emit("work header argument index overflow".into()))?;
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
            let ret = ret as u8;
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
                let old_pred = if old.negated {
                    stmts.push(PtxStmt::scalar(S::NotPred, "%p_work_write", [Operand::Reg(old.pred.clone())]));
                    "%p_work_write"
                } else {
                    old.pred.as_str()
                };
                stmts.push(PtxStmt::scalar(S::AndPred, "%p_work_write", [r("%p_work_store"), r(old_pred)]));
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
            let [reg] = dst.as_slice() else {
                return Err(ScheduleLowerError::Emit("row extent must be loaded as one scalar".into()));
            };
            stmts.push(PtxStmt::scalar(S::MinU32, reg.as_str(), [Operand::Reg(reg.clone()), r("%r_work_size")]));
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

#[cfg(test)]
#[test]
fn replay_gates_reversed_peer_groups_and_copies_on_every_axis() {
    use crate::codegen::numbers::{self, Argument, Shape};
    use crate::codegen::inst::TileOrder;
    use rime_schedule::dynamic_work::DynamicWorkHeader;
    let mut header = DynamicWorkHeader::new();
    header.active_rows = 2;
    for axis in GridAxis::ALL {
        for reverse in [false, true] {
            let mut launch = WorkLaunch::rows(std::num::NonZeroU32::MIN).active_only();
            launch.axis = axis;
            let order = TileOrder::Linear { axis, reverse, peers: 2, copies: 3 };
            let mut shape = Shape { grid: [1; 3], block: [1; 3], cluster: [1; 3], shared_bytes: 0, turns: 0 };
            shape.grid[axis.index()] = 18;
            shape.cluster[axis.index()] = 2;
            let mut code = gate(launch, shape.cluster, Projection::Ordered(order), false).unwrap();
            code.extend([
                PtxStmt::instruction(PtxInst::Load { space: Space::Param, ty: PtxType::U64, dst: vec!["%dst".into()],
                    addr: Addr { base: Operand::Symbol("out".into()), offset: 0 } }),
                PtxStmt::scalar(S::MovU32, "%worker", [Operand::Special(SpecialReg::Ctaid(Axis::ALL[axis.index()]))]),
                PtxStmt::scalar(S::MadWideU32, "%dst", [r("%worker"), n(4), r("%dst")]),
                PtxStmt::instruction(PtxInst::Store { space: Space::Global, ty: PtxType::U32,
                    addr: Addr { base: r("%dst"), offset: 0 }, src: vec![r("%r_work_worker")] }),
                PtxStmt::instruction(PtxInst::Ret),
            ]);
            let result = numbers::run(&code, None, shape, &[
                ("p_dyn_hdr", Argument::Buffer { buffer: 0, first: 0 }),
                ("out", Argument::Buffer { buffer: 1, first: 0 }),
            ], vec![header.to_le_bytes().to_vec(), vec![0xff; 18 * 4]]).unwrap();
            for (worker, value) in result.buffers[1].chunks_exact(4).enumerate() {
                let tile = (if reverse { 17 - worker } else { worker }) / 6;
                let want = if tile < 2 { tile as u32 } else { u32::MAX };
                assert_eq!(u32::from_le_bytes(value.try_into().unwrap()), want);
            }
        }
    }
}
