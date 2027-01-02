//! Fusion of a loop-invariant operand, a reduction over a streamed
//! matrix product, and an update of a running accumulator. Physical
//! engines can own disjoint parts of this graph or share one warp.
use super::{
    BTreeMap, CopyExecKind, FormalKernelAbi, LoweredSchedule, NvidiaTargetFacts,
    ProductExecKind, PtxParam, PtxRegDecl, ScheduleLowerError,
    ScheduleOp, TiledProgram, VerifiedReport, builder,
};
use crate::codegen::inst::{AuditSamples, PtxStmt};
use rime_schedule::tile_graph::{ReduceKind, TileOpAttachment};

type Bind<'a> = Box<dyn FnOnce(&Pipeline) -> Result<Emission, ScheduleLowerError> + 'a>;

pub(crate) struct Launch<'a> {
    pub params: Vec<PtxParam>,
    pub abi: FormalKernelAbi,
    pub(in crate::codegen) samples: AuditSamples,
    pub cluster: u32,
    pub uses_pdl: bool,
    pub tmem_columns: u32,
    pub bind: Bind<'a>,
}

/// All register banks belong to one invocation. The tiled lowerer
/// owns the launch shape, resource checks, ABI and final certification.
pub(crate) struct Emission {
    pub body: Vec<PtxStmt>,
    pub registers: Vec<PtxRegDecl>,
    pub residency: u32,
}

/// A projection covers one accepted tile. The host supplies the score
/// transform, dynamic tile bounds and physical address bindings. The
/// reduction dataflow supplies both contractions and the running output.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OnlineTile {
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
        products: [rime_schedule::tile_graph::ProductTile; 2], source: [u32; 3], valid_rows: u32, peers: u32, shares: bool,
    ) -> Result<Self, ScheduleLowerError> {
        let [scores, _] = products;
        // The query and key streams partition rows. The weighted
        // product partitions columns of its right operand instead.
        let [q, key, value] = source;
        let raw_q_bytes = q / peers;
        let q_tx_bytes = (q / scores.m).checked_mul(valid_rows)
            .ok_or_else(|| ScheduleLowerError::Emit("query transfer exceeds u32".into()))?;
        let kv_tile_bytes = key / peers;
        let v_tile_bytes = if shares { 0 } else { value / peers };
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

/// Operation indices in the original schedule, including the scan
/// that commits each contribution and the final materializations.
pub(crate) struct Pipeline {
    pub tile: OnlineTile,
    pub threads: u32,
    pub facts: NvidiaTargetFacts,
    pub window: rime_schedule::tile_graph::StreamWindow,
    pub tiles: u32,
    uses_pdl: bool,
    reads: [usize; 3],
    schedule: Vec<Region>,
}

#[derive(Clone, Copy)]
enum Region {
    Resident,
    Products,
    Transfer,
    Update,
    Retire,
}

type Issue<'a> = Box<dyn FnOnce(&mut Vec<PtxStmt>) + 'a>;

/// Ownership of the loop's two products. An independent issue warp
/// runs ahead of its row consumers. With warpgroup products the row
/// consumer issues its own matrices, leaving just the copies separate.
pub(crate) enum Workers<'a> {
    Uniform,
    Producer { transfer: Issue<'a> },
    Asynchronous { product: Issue<'a>, transfer: Issue<'a> },
}

impl Pipeline {
    fn plan(program: &TiledProgram, launch: &Launch<'_>, facts: NvidiaTargetFacts) -> Result<Self, ScheduleLowerError> {
        let ops = &program.schedule.ops;
        let invalid = || ScheduleLowerError::Emit("disconnected streamed contraction".into());
        let mut pairs = program.online_products();
        let products = pairs.next().ok_or_else(invalid)?;
        let [first, second] = products;
        let read = |before: usize, input| {
            let index = (0..before).rev().find(|&i| {
                let mut writes = false;
                program.visit_writes(i, |v, _| writes |= v == input);
                writes
            }).ok_or_else(invalid)?;
            let ScheduleOp::AsyncCopy { bytes, dst, .. } = ops[index] else { return Err(invalid()) };
            let view = program.schedule.views.iter().find(|v| v.id == dst).ok_or_else(invalid)?;
            if dst != input || view.checked_bytes() != Some(bytes) { return Err(invalid()); }
            Ok((index, u32::try_from(bytes).map_err(|_| invalid())?))
        };
        let (resident, a) = read(first.op, first.lhs)?;
        let (stream, b) = read(first.op, first.rhs)?;
        let (weight, c) = read(second.op, second.rhs)?;
        let (reduction, running, stats) = (first.op + 1..second.op).find_map(|i| {
            let ScheduleOp::Reduce { src, dst, axis: 1, .. } = ops[i] else { return None };
            let TileOpAttachment::Reduce(ReduceKind::OnlineSoftmax {
                p_view, sum_view, acc_view: Some(state), ..
            }) = program.op_attachment(i)? else { return None };
            (src == first.acc && *p_view == second.lhs).then_some((i, *state, [dst, *sum_view]))
        }).ok_or_else(invalid)?;
        let update = (second.op + 1..ops.len()).find(|&i| matches!(ops[i],
            ScheduleOp::ScanStep { input, state, .. } if input == second.acc && state == running
        )).ok_or_else(invalid)?;
        let mut schedule = Vec::new();
        let mut window = None;
        let mut open = false;
        let mut committed = false;
        for (i, op) in ops.iter().enumerate() {
            match op {
                ScheduleOp::AsyncCopy { .. } if i == resident => schedule.push(Region::Resident),
                ScheduleOp::LoopStart { .. } if resident < i && i < stream && i < weight && !open => {
                    let Some(TileOpAttachment::LoopDomain(domain)) = program.op_attachment(i) else { return Err(invalid()) };
                    let staging = domain.stream.ok_or_else(invalid)?;
                    if domain.tile_step != first.n || domain.axes.tile_rows > first.m
                        || staging.resident_rows > first.m || !first.m.is_multiple_of(staging.peers)
                        || !first.n.is_multiple_of(staging.peers) || !second.n.is_multiple_of(staging.peers)
                        || !domain.runtime_bounded
                    { return Err(invalid()); }
                    window = Some((staging, domain.axes.max_tiles));
                    open = true;
                }
                // The detached issuer consumes both product nodes. In
                // the other topologies each consumer issues its own work.
                ScheduleOp::AsyncCopy { .. } if open && i == stream.min(weight) => {
                    if facts.family.uses_tmem() { schedule.push(Region::Products); }
                    if facts.family.uses_tmem() || facts.family.warpgroup() { schedule.push(Region::Transfer); }
                }
                ScheduleOp::AsyncCopy { .. } if open && i == stream.max(weight) => {}
                ScheduleOp::Product { .. } if open && (i == first.op || i == second.op) => {}
                ScheduleOp::Reduce { .. } if open && i == reduction => {}
                ScheduleOp::ScanStep { .. } if open && i == update => schedule.push(Region::Update),
                ScheduleOp::LoopEnd { .. } if open && i > update => { open = false; committed = true; }
                ScheduleOp::AsyncCopy { src, .. } if committed && *src == running => schedule.push(Region::Retire),
                ScheduleOp::AsyncCopy { src, .. } if committed && stats.contains(src) => {}
                _ => return Err(invalid()),
            }
        }
        if !committed || pairs.next().is_some() || !matches!(schedule.last(), Some(Region::Retire)) {
            return Err(invalid());
        }
        let (window, tiles) = window.ok_or_else(invalid)?;
        let tile = OnlineTile::project(products, [a,b,c], window.resident_rows, window.peers, window.reuse_right_panel)?;
        Ok(Self {
            tile, facts, threads: program.schedule.block[0], window, tiles, uses_pdl: launch.uses_pdl,
            reads: [resident, stream, weight], schedule,
        })
    }

    pub fn steps(&self) -> u32 {
        self.tiles.saturating_mul(self.window.passes)
    }

    pub fn issue(
        &self, initialize: impl FnOnce(&mut Vec<PtxStmt>), workers: Workers<'_>,
        fold: impl FnOnce(&mut Vec<PtxStmt>), store: impl FnOnce(&mut Vec<PtxStmt>),
    ) -> Result<Vec<PtxStmt>, ScheduleLowerError> {
        use crate::codegen::inst::{EmitPtx, Axis, Operand, PtxInst, ScalarOp, SpecialReg};
        let mut body = Vec::new();
        if self.uses_pdl { body.emit(PtxStmt::instruction(PtxInst::DependencyWait)); }
        body.emit(PtxStmt::scalar(ScalarOp::MovU32, "%r_tid", [Operand::Special(SpecialReg::Tid(Axis::X))]));
        let (mut product, mut transfer) = match workers {
            Workers::Uniform => (None, None),
            Workers::Producer { transfer } => (None, Some(transfer)),
            Workers::Asynchronous { product, transfer } => (Some(product), Some(transfer)),
        };
        let (mut start, mut consume, mut end) = (Some(initialize), Some(fold), Some(store));
        let conflict = || ScheduleLowerError::Emit("no unique owner for a streaming operation".into());
        for region in &self.schedule {
            match region {
                Region::Resident => start.take().ok_or_else(conflict)?(&mut body),
                Region::Products => product.take().ok_or_else(conflict)?(&mut body),
                Region::Transfer => transfer.take().ok_or_else(conflict)?(&mut body),
                Region::Update => consume.take().ok_or_else(conflict)?(&mut body),
                Region::Retire => end.take().ok_or_else(conflict)?(&mut body),
            }
        }
        if product.is_some() || transfer.is_some() || start.is_some() || consume.is_some() || end.is_some() {
            return Err(conflict());
        }
        Ok(body)
    }
}

impl Launch<'_> {
    pub(super) fn lower(
        self, program: &TiledProgram, facts: NvidiaTargetFacts, mut report: VerifiedReport, version: (u32, u32),
    ) -> Result<LoweredSchedule, ScheduleLowerError> {
        let plan = Pipeline::plan(program, &self, facts)?;
        let smem_bytes = self.abi.smem_bytes;
        if smem_bytes > facts.max_smem_bytes {
            return Err(ScheduleLowerError::SmemOverflow { needed: smem_bytes.into(), limit: facts.max_smem_bytes.into() });
        }
        if self.tmem_columns > facts.max_tmem_columns || program.schedule.block != self.abi.required_block {
            return Err(ScheduleLowerError::Emit("streaming launch exceeds its placement".into()));
        }
        let Emission { body, registers, residency } = (self.bind)(&plan)?;
        let cluster = (self.cluster > 1).then_some([self.cluster, 1, 1]);
        let mut kernel = builder::block_kernel(
            program.schedule.name.clone(), self.params, program.schedule.block, (Some(residency), cluster),
            Some("smem_buf".into()), registers, body.into(),
        );
        kernel.body.samples = self.samples;
        let mut abi = self.abi;
        let (module, ptx_text) = crate::codegen::certify::certify_static_kernel(
            kernel, facts.target_sm, facts.into(), version, &mut abi,
        ).map_err(ScheduleLowerError::Emit)?;
        let kind = if facts.family.uses_tmem() || facts.family.warpgroup() {
            ProductExecKind::Tcgen05OrWgmma
        } else { ProductExecKind::MmaSync };
        let product_exec_kinds = plan.tile.products.map(|p| (p.op, kind)).into();
        let mut copy_exec_kinds = BTreeMap::new();
        for op in plan.reads { copy_exec_kinds.insert(op, CopyExecKind::HardwareAsync); }
        // Final writes retire with the fold.
        report.smem_bytes = smem_bytes.into();
        report.peak_tmem_columns = self.tmem_columns;
        Ok(LoweredSchedule {
            kernel: module.kernels[0].clone(), module, ptx_text, abi, smem_bytes, peak_tmem_columns: self.tmem_columns,
            report, product_exec_kinds, copy_exec_kinds,
        })
    }
}
