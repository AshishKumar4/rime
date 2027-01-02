//! Entry control shared by the tiled lowerer and single-kernel launches.
//! No thread may reserve, produce or wait on a resource before its entire
//! cluster knows whether it owns a logical tile in this replay.

use rime_schedule::dynamic_work::{
    DYNAMIC_WORK_HEADER_BYTES, DYN_FLAG_ACTIVE, DYN_FLAG_EARLY_EXIT_ENABLED,
    OFF_EARLY_EXIT_FLAG, OFF_FLAGS, OFF_KV_ACTIVE_SLOTS, ResultExtent, WorkLaunch, WorkSource,
};
use rime_schedule::tile_graph::{GridAxis, PersistentGrid};
use crate::codegen::abi::{
    DimConstraint, FormalKernelAbi, FormalParamRole, ScalarParamRule, dtype_bit,
};
use crate::codegen::inst::{Operand, PtxBody, PtxInst, PtxStmt, parse_ptx_body};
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

fn gate(
    launch: WorkLaunch, cluster: [u32; 3], persistent: Option<PersistentGrid>,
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
        format!("mov.u32 %r_work_worker, %ctaid.{axis};"),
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
    if width > 1 {
        body.push(format!("div.u32 %r_work_worker, %r_work_worker, {width};"));
    }
    if let Some(layout) = persistent {
        if launch.axis != GridAxis::X {
            return Err(ScheduleLowerError::Emit("persistent workers advance along grid x".into()));
        }
        body.push(format!("min.u32 %r_work_limit, %r_work_limit, {};", layout.domain.tiles()));
    } else if width > 1 {
        // A partially active cluster still executes on every peer.
        body.push(format!("mul.lo.u32 %r_work_worker, %r_work_worker, {width};"));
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
    parse_ptx_body(&body).map_err(ScheduleLowerError::Emit)
}

/// Bind a new trailing argument without shifting tensor map indices,
/// scratch bindings, free scalars or the aliasing of earlier arguments.
pub(super) fn bind(
    kernel: &mut PtxKernel, abi: &mut FormalKernelAbi, launch: WorkLaunch,
    persistent: Option<PersistentGrid>, row_limit: bool,
) -> Result<(), ScheduleLowerError> {
    let index = u8::try_from(abi.arg_specs.len()).map_err(|_| ScheduleLowerError::Emit("work header argument index overflow".into()))?;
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
        PtxRegDecl::named(PtxType::Pred, &["%p_work_idle"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_work_header"]),
        PtxRegDecl::named(PtxType::U32, &["%r_work_worker", "%r_work_flags", "%r_work_limit", "%r_work_size", "%r_work_tmp"]),
    ]);
    let old = kernel.body.stmts().map_err(ScheduleLowerError::Emit)?;
    let producer = old.iter().any(|s| matches!(s, PtxStmt::Op { inst: PtxInst::LaunchDependents, .. }));
    let mut stmts = gate(launch, abi.required_cluster, persistent, producer)?;
    let mut entry = Vec::new();
    for stmt in old {
        // Every incoming programmatic edge waits before the first
        // header read. Keep its single wait on all paths.
        if matches!(stmt, PtxStmt::Op { guard: None, inst: PtxInst::DependencyWait }) {
            entry.push(stmt.clone());
            continue;
        }
        stmts.push(stmt.clone());
        if row_limit && let PtxStmt::Op { inst: PtxInst::Load { dst, addr, .. }, .. } = stmt
            && matches!(&addr.base, Operand::Symbol(symbol) if symbol == "p_rows")
        {
            stmts.extend(parse_ptx_body(&[format!(
                "min.u32 {}, {}, %r_work_size;", dst[0], dst[0]
            )]).map_err(ScheduleLowerError::Emit)?);
        }
    }
    entry.extend(stmts);
    let mut body = PtxBody::from(entry).with_rings(kernel.body.rings());
    body.samples = kernel.body.samples.clone();
    kernel.body = body;
    Ok(())
}

fn clips_rows(launch: WorkLaunch) -> bool {
    matches!(launch.source, WorkSource::Header(b) if b.tile_limit_offset == rime_schedule::dynamic_work::OFF_ACTIVE_ROWS)
        || matches!(launch.source, WorkSource::Auxiliary(_))
}

pub(super) fn bind_rows(
    mut lowered: LoweredSchedule, launch: WorkLaunch,
) -> Result<LoweredSchedule, ScheduleLowerError> {
    bind(&mut lowered.kernel, &mut lowered.abi, launch, None, clips_rows(launch))?;
    let facts = crate::codegen::legalize::NvidiaTargetFacts::for_sm(lowered.module.target_sm)
        .map_err(|e| ScheduleLowerError::TargetLookup(format!("{e:?}")))?;
    (lowered.module, lowered.ptx_text) = crate::codegen::certify::certify_static_kernel(
        lowered.kernel, facts, lowered.module.ptx_version, &mut lowered.abi,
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
        bind(&mut kernel, &mut self.formal_abi, launch, None, clips_rows(launch))?;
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
    pub(crate) fn check_idle_launch(&self, tile_limit_offset: u32) {
        use rime_schedule::dynamic_work::{DynamicWorkBinding, DynamicWorkHeader};
        use crate::codegen::numbers::{self, Argument, Shape};
        let work = WorkLaunch::tiles(WorkSource::Header(DynamicWorkBinding { tile_limit_offset }));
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
