//! Stable bucket permutation. A chunk histogram has one writer per
//! (bucket, chunk) cell. The placement pass uses exclusive prefixes in
//! bucket, chunk, iteration, warp and lane order. Scheduling the blocks
//! in any other order therefore cannot change a tie.

use super::math::{Bank, Writer};
use super::write::Written;
use super::{BufferDType, EmitError, Emitter, FormalKernelAbi, FormalParamRole, GeneratedKernel, GridDimRule,
    LoopsError, NvidiaTargetFacts, PtxType, ScalarParamRule, emit_checked, loop_isa, vector_spec};
use crate::codegen::abi::FormalScratchSpec;
use crate::codegen::inst::{Addr, Axis, Imm, Operand, PtxInst, Reg, ScalarOp, ShflMode, Space, SpecialReg};
use crate::codegen::cost::calibrated_launch_seconds;
use crate::codegen::legalize::{IsaLegalityError, LegalizedIsaPlan};

const WARP: u32 = super::write::WARP as u32;

/// Stable counting sort on indices in `[0, buckets)`. The final bucket
/// may be the overflow sentinel. Its start counts all retained entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StableOrder {
    slots: u32,
    buckets: u32,
    threads: u32,
    chunks: u32,
    tiles: u32,
    turns: u32,
    uses_pdl: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrderPass {
    order: StableOrder,
    scatter: bool,
}

impl StableOrder {
    pub fn new(
        slots: u32, buckets: u32, uses_pdl: bool, facts: NvidiaTargetFacts,
    ) -> Result<Self, LoopsError> {
        Self::from_choice(slots, buckets, uses_pdl, facts, None)
    }

    /// Rebuild a measured schedule without consulting another node's
    /// timing oracle. A saved split must still be a legal candidate.
    pub fn from_choice(
        slots: u32, buckets: u32, uses_pdl: bool, facts: NvidiaTargetFacts, chosen: Option<u32>,
    ) -> Result<Self, LoopsError> {
        // Both positions and bucket ids are signed 32-bit outputs.
        if slots == 0 || buckets == 0 || slots > i32::MAX as u32 || buckets - 1 > i32::MAX as u32 {
            return Err(LoopsError::Malformed("stable permutation requires positive s32 extents".into()));
        }
        // One row of counters per warp, one column per thread. Larger
        // bucket domains are striped across independent tiles.
        let limit = facts.max_threads_per_block / WARP;
        let warps = (1..=limit.min(buckets.div_ceil(WARP))).rev()
            .find(|&n| n * n * WARP * 4 <= facts.max_smem_bytes)
            .ok_or(LoopsError::TooLarge)?;
        let threads = warps * WARP;
        let tiles = buckets.div_ceil(threads);
        // Splitting saves a serial turn, but every additional placement
        // CTA also reads the complete histogram. Compare both passes on
        // the busiest SM, including their different residency and fills.
        // For a fixed number of turns extra chunks only add padded work.
        let mut best = None;
        let rounds = slots.div_ceil(threads);
        let mut chunks = 1;
        while chunks <= rounds {
            let cells = u64::from(chunks) * u64::from(threads) * u64::from(tiles);
            if cells > u64::from(u32::MAX) { break; }
            let turns = rounds.div_ceil(chunks);
            let order = Self { slots, buckets, threads, chunks, tiles, turns, uses_pdl };
            if let Some(n) = chosen {
                if chunks == n { return Ok(order); }
            } else {
                let seconds = order.passes().try_fold(0.0, |total, pass| {
                    pass.seconds(&facts).map(|time| total + time)
                }).map_err(LoopsError::Target)?;
                if best.is_none_or(|(time, _)| seconds < time) {
                    best = Some((seconds, order));
                }
            }
            if turns == 1 { break; }
            chunks = rounds.div_ceil(turns - 1);
        }
        best.map(|(_, order)| order).ok_or(LoopsError::TooLarge)
    }

    pub fn chunks(self) -> u32 { self.chunks }

    pub fn blocks(self) -> u32 { self.tiles * self.chunks }

    pub fn passes(self) -> impl Iterator<Item = OrderPass> {
        (self.scratch_bytes() != 0).then_some(OrderPass { order: self, scatter: false })
            .into_iter().chain([OrderPass { order: self, scatter: true }])
    }

    pub fn scratch_bytes(self) -> u64 {
        if self.chunks == 1 && self.tiles == 1 { 0 }
        else { u64::from(self.chunks) * u64::from(self.tiles) * u64::from(self.threads) * 4 }
    }

    fn plan(self, scatter: bool, facts: NvidiaTargetFacts) -> Result<(FormalKernelAbi, LegalizedIsaPlan), LoopsError> {
        let words = |n: u32| vector_spec(BufferDType::S32, u64::from(n));
        let mut param_roles = vec![FormalParamRole::DeviceArg(0)];
        if scatter { param_roles.extend((0..4).map(FormalParamRole::DeviceRet)); }
        let mut scratch_specs = Vec::new();
        if self.scratch_bytes() != 0 {
            param_roles.push(FormalParamRole::Scratch(0));
            let spec = FormalScratchSpec::fixed(4, self.scratch_bytes(), scatter, !scatter);
            scratch_specs.push(if scatter { spec } else { spec.unique_writes() });
        }
        let abi = FormalKernelAbi {
            scalar_rules: vec![ScalarParamRule::Any; param_roles.len()],
            param_roles, tma_expectations: Vec::new(),
            arg_specs: vec![words(self.slots)],
            ret_specs: if scatter {
                [self.slots, self.slots, self.buckets, self.slots].into_iter().map(words).collect()
            } else { Vec::new() },
            scratch_specs, allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(),
            required_block: [self.threads, 1, 1], required_cluster: [1; 3],
            grid_rules: [GridDimRule::Fixed(self.blocks()), GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
            smem_bytes: self.shared_storage(scatter),
            subbyte_fp4: false, starts: Default::default(), ptx_blake3: [0; 32],
        };
        let isa = loop_isa(facts, &abi, self.uses_pdl)?;
        Ok((abi, isa))
    }

    fn shared_storage(self, scatter: bool) -> u32 {
        self.threads * 4 * if scatter { self.threads / WARP } else { 1 }
    }

    /// Inactive lanes load a safe key and issue the same ballots, scans
    /// and shared counter sweeps as live lanes. Only publication of the
    /// global results and per-class leaders is predicated.
    fn work(self, scatter: bool) -> rime_facts::work::Work {
        let mut work = rime_facts::work::Work { kernels: 1.0, ..Default::default() };
        let blocks = f64::from(self.blocks());
        let warps = f64::from(self.threads / WARP);
        let threads = blocks * f64::from(self.threads);
        let visits = threads * f64::from(self.turns);
        let slots = f64::from(self.slots);
        let histogram = !scatter || self.scratch_bytes() == 0;
        let walks = f64::from(u32::from(scatter) + u32::from(histogram));
        work.device_bytes = 4.0 * slots + self.scratch_bytes() as f64;
        work.l2_bytes = 4.0 * visits * walks;
        work.integer_operations = 8.0 * visits * walks;
        if histogram {
            // Initialize and read the counters once, then one shared
            // read-modify-write per padded key (inactive lanes add zero).
            work.shared_bytes += 8.0 * (threads + visits);
            work.integer_operations += 2.0 * visits;
            if !scatter { work.l2_bytes += 4.0 * threads; }
        } else {
            // Each placement CTA traverses every histogram column.
            let reads = threads * blocks;
            work.l2_bytes += 4.0 * reads;
            work.integer_operations += reads * if self.tiles > 1 { 12.0 } else { 5.0 };
        }
        if scatter {
            let outputs = 4.0 * (3.0 * slots + f64::from(self.buckets));
            work.device_bytes += outputs;
            work.l2_bytes += outputs;
            let digits = f64::from((self.threads - 1).ilog2() + 1);
            let scans = threads * (1.0 + f64::from(u32::from(self.tiles > 1)));
            let levels = f64::from(WARP.ilog2());
            // Inclusive warp scan followed by an exclusive prefix over
            // the published last lanes. A second scan joins prior tiles.
            work.shuffles = levels * scans + visits * (1.0 + digits);
            work.integer_operations += scans * (3.0 * levels + 2.0);
            if self.threads > WARP {
                work.shuffles += levels * scans;
                work.shared_bytes += 4.0 * (scans + scans / f64::from(WARP));
                work.integer_operations += scans * (levels + 5.0);
            }
            if self.tiles > 1 { work.shared_bytes += 8.0 * threads; }
            // Zero, read and replace every per-warp counter, plus a
            // base read per lane and at most one leader per active slot.
            work.shared_bytes += visits * (12.0 * warps + 4.0) + 4.0 * slots;
            work.integer_operations += visits * (5.0 * digits + warps + 10.0);
        }
        work.compulsory_l2_bytes = work.device_bytes;
        work
    }
}
impl OrderPass {
    pub fn publishes_results(self) -> bool { self.scatter }

    pub fn work(self) -> rime_facts::work::Work { self.order.work(self.scatter) }

    fn geometry(self, facts: &NvidiaTargetFacts) -> (i64, i64, u32, u32) {
        let threads = self.order.threads;
        let shared = self.order.shared_storage(self.scatter);
        let resident = facts.resident_blocks.min(facts.resident_threads / threads)
            .min(facts.smem_per_sm / (shared + facts.reserved_smem_per_cta));
        (i64::from(self.order.blocks()), i64::from(resident), threads, shared)
    }

    pub fn seconds(self, facts: &NvidiaTargetFacts) -> Result<f64, IsaLegalityError> {
        calibrated_launch_seconds(facts, "rows", self.work(), self.geometry(facts), &[])
    }

    pub fn plan(self, facts: NvidiaTargetFacts) -> Result<(FormalKernelAbi, LegalizedIsaPlan), LoopsError> {
        self.order.plan(self.scatter, facts)
    }

    pub fn emit(self, facts: NvidiaTargetFacts) -> Result<GeneratedKernel, EmitError<LoopsError>> {
        let (abi, isa) = self.plan(facts)?;
        let written = self.order.write(self.scatter, &abi, facts);
        emit_checked(Emitter::Loops, facts, written, abi, isa, None)
    }
}

fn imm(n: u32) -> Operand { Operand::Imm(Imm::Dec(n.into())) }
fn reg(r: &Reg) -> Operand { Operand::Reg(r.clone()) }
fn at(r: &Reg) -> Addr { Addr { base: reg(r), offset: 0 } }

/// Structured primitives shared by the histogram, scan and scatter.
struct Block(Writer);

impl Block {
    fn alloc(&mut self, bank: Bank) -> Reg { self.0.reg(bank).as_str().into() }

    fn assign(&mut self, dst: &Reg, op: ScalarOp, srcs: impl Into<Vec<Operand>>) {
        self.0.instruction(PtxInst::Scalar { op, dst: dst.clone(), srcs: srcs.into() });
    }

    fn value(&mut self, op: ScalarOp, srcs: impl Into<Vec<Operand>>) -> Reg {
        let bank = match op {
            ScalarOp::SetpEqU32 | ScalarOp::SetpLtU32 | ScalarOp::SetpNeU32 | ScalarOp::SetpGeU32
            | ScalarOp::AndPred => Bank::Pred,
            ScalarOp::AddU64 | ScalarOp::MulWideU32 => Bank::B64,
            _ => Bank::B32,
        };
        let dst = self.alloc(bank);
        self.assign(&dst, op, srcs);
        dst
    }

    fn barrier(&mut self) {
        self.0.instruction(PtxInst::BarSync { id: 0, threads: None, aligned: true });
    }

    fn param(&mut self, name: &str) -> Reg {
        let dst = self.alloc(Bank::B64);
        self.0.instruction(PtxInst::Load {
            space: Space::Param, ty: PtxType::U64, dst: vec![dst.clone()],
            addr: Addr { base: Operand::Symbol(name.into()), offset: 0 },
        });
        dst
    }

    fn load(&mut self, space: Space, addr: Addr) -> Reg {
        let dst = self.alloc(Bank::B32);
        self.0.instruction(PtxInst::Load { space, ty: PtxType::U32, dst: vec![dst.clone()], addr });
        dst
    }

    fn global(&mut self, base: &Reg, index: &Reg) -> Addr {
        let off = self.value(ScalarOp::MulWideU32, [reg(index), imm(4)]);
        at(&self.value(ScalarOp::AddU64, [reg(base), reg(&off)]))
    }

    fn shared(&mut self, base: &Reg, index: &Reg) -> Addr {
        at(&self.value(ScalarOp::MadLoU32, [reg(index), imm(4), reg(base)]))
    }

    fn write_global(&mut self, base: &Reg, index: &Reg, value: &Reg, pred: &Reg) {
        let addr = self.global(base, index);
        self.0.guarded(pred.as_str(), PtxInst::Store { space: Space::Global, ty: PtxType::U32, addr, src: vec![reg(value)] });
    }

    fn write_shared(&mut self, addr: Addr, value: &Reg) {
        self.0.instruction(PtxInst::Store { space: Space::Shared, ty: PtxType::U32, addr, src: vec![reg(value)] });
    }

    fn shuffle(&mut self, mode: ShflMode, src: &Reg, distance: u32) -> Reg {
        let dst = self.alloc(Bank::B32);
        let limit = if mode == ShflMode::Up { 0 } else { WARP - 1 };
        self.0.instruction(PtxInst::Shfl {
            mode, dst: dst.clone(), src: src.clone(), lane: imm(distance), limit: imm(limit), mask: imm(u32::MAX),
        });
        dst
    }

    /// Each warp scans its own bins in registers. Only the final sum
    /// crosses warps, leaving one publish and one reuse barrier.
    fn prefix(&mut self, shared: &Reg, tid: &Reg, count: &Reg, threads: u32) -> Reg {
        use ScalarOp::*;
        let lane = self.value(RemU32, [reg(tid), imm(WARP)]);
        let mut sum = count.clone();
        for bit in 0..WARP.ilog2() {
            let delta = 1 << bit;
            let prev = self.shuffle(ShflMode::Up, &sum, delta);
            let valid = self.value(SetpGeU32, [reg(&lane), imm(delta)]);
            let add = self.value(SelpU32, [reg(&prev), imm(0), reg(&valid)]);
            sum = self.value(AddU32, [reg(&sum), reg(&add)]);
        }
        let local = self.value(SubU32, [reg(&sum), reg(count)]);
        if threads == WARP { return local; }
        let warp = self.value(DivU32, [reg(tid), imm(WARP)]);
        let addr = self.shared(shared, &warp);
        let last = self.value(SetpEqU32, [reg(&lane), imm(WARP - 1)]);
        self.0.guarded(last.as_str(), PtxInst::Store {
            space: Space::Shared, ty: PtxType::U32, addr, src: vec![reg(&sum)],
        });
        self.barrier();
        let before = self.value(SetpLtU32, [reg(&lane), reg(&warp)]);
        let active = self.value(SelpU32, [reg(&lane), imm(0), reg(&before)]);
        let src = self.shared(shared, &active);
        let word = self.load(Space::Shared, src);
        let mut total = self.value(SelpU32, [reg(&word), imm(0), reg(&before)]);
        for bit in 0..WARP.ilog2() {
            let other = self.shuffle(ShflMode::Bfly, &total, 1 << bit);
            total = self.value(AddU32, [reg(&total), reg(&other)]);
        }
        self.barrier();
        self.value(AddU32, [reg(&total), reg(&local)])
    }

    fn ballot(&mut self, pred: &Reg) -> Reg {
        let dst = self.alloc(Bank::B32);
        self.0.instruction(PtxInst::VoteBallot { dst: dst.clone(), pred: pred.clone(), mask: imm(u32::MAX) });
        dst
    }

    fn repeat(&mut self, limit: u32, mut body: impl FnMut(&mut Self, &Reg)) {
        use ScalarOp::*;
        let turn = self.value(MovU32, [imm(0)]);
        let label = self.0.label();
        self.0.mark_label(&label);
        body(self, &turn);
        if limit > 1 {
            self.assign(&turn, AddU32, [reg(&turn), imm(1)]);
            let again = self.value(SetpLtU32, [reg(&turn), imm(limit)]);
            self.0.branch(&label, Some((again.as_str(), false)));
        }
    }
}

impl StableOrder {
    fn write(self, scatter: bool, abi: &FormalKernelAbi, facts: NvidiaTargetFacts) -> Written {
        use ScalarOp::*;
        let mut block = Block(Writer::new(facts.target_sm));
        let params: Vec<_> = (0..abi.param_roles.len()).map(|i| format!("p{i}")).collect();
        let ptr: Vec<_> = params.iter().map(|name| block.param(name)).collect();
        if self.uses_pdl { block.0.instruction(PtxInst::DependencyWait); }
        let tid = block.value(MovU32, [Operand::Special(SpecialReg::Tid(Axis::X))]);
        let cta = block.value(MovU32, [Operand::Special(SpecialReg::Ctaid(Axis::X))]);
        let chunk = block.value(RemU32, [reg(&cta), imm(self.chunks)]);
        let tile = block.value(DivU32, [reg(&cta), imm(self.chunks)]);
        let bin = block.value(MadLoU32, [reg(&tile), imm(self.threads), reg(&tid)]);
        let smem = block.value(MovU32, [Operand::Symbol(super::sort::SHARED.into())]);
        let zero = block.value(MovU32, [imm(0)]);
        let cell = block.shared(&smem, &tid);
        let chunk_start = block.value(MadLoU32, [reg(&chunk), imm(self.turns * self.threads), reg(&tid)]);
        let position = |b: &mut Block, turn: &Reg| {
            let slot = b.value(MadLoU32, [reg(turn), imm(self.threads), reg(&chunk_start)]);
            let within = b.value(SetpLtU32, [reg(&slot), imm(self.slots)]);
            let safe = b.value(MinU32, [reg(&slot), imm(self.slots - 1)]);
            let addr = b.global(&ptr[0], &safe);
            let input = b.load(Space::Global, addr);
            let key = b.value(MinU32, [reg(&input), imm(self.buckets - 1)]);
            let stripe = b.value(DivU32, [reg(&key), imm(self.threads)]);
            let mine = b.value(SetpEqU32, [reg(&stripe), reg(&tile)]);
            let valid = b.value(AndPred, [reg(&within), reg(&mine)]);
            let local = b.value(RemU32, [reg(&key), imm(self.threads)]);
            (slot, key, local, valid)
        };
        let local_hist = !scatter || self.scratch_bytes() == 0;
        let (count, earlier, previous) = if local_hist {
            block.write_shared(cell.clone(), &zero);
            block.barrier();
            block.repeat(self.turns, |b, turn| {
                let (_, _, local, valid) = position(b, turn);
                let addr = b.shared(&smem, &local);
                let dst = b.alloc(Bank::B32);
                let contribution = b.value(SelpU32, [imm(1), imm(0), reg(&valid)]);
                b.0.instruction(PtxInst::AtomSharedAddU32 { dst, addr, src: reg(&contribution) });
            });
            block.barrier();
            let count = block.load(Space::Shared, cell.clone());
            block.barrier();
            if !scatter {
                let index = block.value(MadLoU32, [reg(&cta), imm(self.threads), reg(&tid)]);
                let addr = block.global(&ptr[1], &index);
                block.0.instruction(PtxInst::Store { space: Space::Global, ty: PtxType::U32, addr, src: vec![reg(&count)] });
            }
            (count, zero.clone(), zero.clone())
        } else {
            let counts = ptr.last().expect("the two passes share one plane");
            // Each thread owns its column. The fixed traversal keeps
            // every scratch address affine in the turn and thread,
            // independent of the bucket or chunk of the requesting CTA.
            let count = block.value(MovU32, [imm(0)]);
            let earlier = block.value(MovU32, [imm(0)]);
            let lower = block.value(MovU32, [imm(0)]);
            let before = block.value(SubU32, [reg(&cta), reg(&chunk)]);
            let end = block.value(AddU32, [reg(&before), imm(self.chunks)]);
            block.repeat(self.blocks(), |b, j| {
                let index = b.value(MadLoU32, [reg(j), imm(self.threads), reg(&tid)]);
                let addr = b.global(counts, &index);
                let x = b.load(Space::Global, addr);
                let same_tile = if self.tiles == 1 { x } else {
                    let prior = b.value(SetpLtU32, [reg(j), reg(&before)]);
                    let n = b.value(SelpU32, [reg(&x), imm(0), reg(&prior)]);
                    b.assign(&lower, AddU32, [reg(&lower), reg(&n)]);
                    let here = b.value(SetpGeU32, [reg(j), reg(&before)]);
                    let within = b.value(SetpLtU32, [reg(j), reg(&end)]);
                    let mine = b.value(AndPred, [reg(&here), reg(&within)]);
                    b.value(SelpU32, [reg(&x), imm(0), reg(&mine)])
                };
                let prior = b.value(SetpLtU32, [reg(j), reg(&cta)]);
                let partial = b.value(SelpU32, [reg(&same_tile), imm(0), reg(&prior)]);
                b.assign(&count, AddU32, [reg(&count), reg(&same_tile)]);
                b.assign(&earlier, AddU32, [reg(&earlier), reg(&partial)]);
            });
            let previous = if self.tiles == 1 { zero.clone() } else {
                let prefix = block.prefix(&smem, &tid, &lower, self.threads);
                let sum = block.value(AddU32, [reg(&prefix), reg(&lower)]);
                block.write_shared(cell.clone(), &sum);
                block.barrier();
                let total = block.load(Space::Shared, Addr {
                    base: reg(&smem), offset: i64::from((self.threads - 1) * 4),
                });
                block.barrier();
                total
            };
            (count, earlier, previous)
        };

        if scatter {
            let prefix = block.prefix(&smem, &tid, &count, self.threads);
            let start = block.value(AddU32, [reg(&prefix), reg(&previous)]);
            let active = block.value(SetpLtU32, [reg(&bin), imm(self.buckets)]);
            let first = block.value(SetpEqU32, [reg(&chunk), imm(0)]);
            let publish = block.value(AndPred, [reg(&active), reg(&first)]);
            block.write_global(&ptr[3], &bin, &start, &publish);
            let next = block.value(AddU32, [reg(&start), reg(&earlier)]);
            let warp = block.value(DivU32, [reg(&tid), imm(WARP)]);
            let lane = block.value(RemU32, [reg(&tid), imm(WARP)]);
            let bit = block.value(ShlB32, [imm(1), reg(&lane)]);
            let low = block.value(SubU32, [reg(&bit), imm(1)]);
            let column = |row: u32| Addr { base: cell.base.clone(), offset: i64::from(row * self.threads * 4) };
            block.repeat(self.turns, |b, turn| {
                let (slot, key, local, valid) = position(b, turn);
                let warps = self.threads / WARP;
                for w in 0..warps { b.write_shared(column(w), &zero); }
                // Intersect one ballot per key digit. Each class has
                // exactly one leader and its lanes keep input order.
                let mut equal = b.ballot(&valid);
                for i in 0..u32::BITS - (self.threads - 1).leading_zeros() {
                    let digit = b.value(AndB32, [reg(&local), imm(1 << i)]);
                    let set = b.value(SetpNeU32, [reg(&digit), imm(0)]);
                    let ones = b.ballot(&set);
                    let zeros = b.value(NotB32, [reg(&ones)]);
                    let same = b.value(SelpU32, [reg(&ones), reg(&zeros), reg(&set)]);
                    equal = b.value(AndB32, [reg(&equal), reg(&same)]);
                }
                let preceding = b.value(AndB32, [reg(&equal), reg(&low)]);
                let rank = b.value(PopcB32, [reg(&preceding)]);
                let first = b.value(SetpEqU32, [reg(&rank), imm(0)]);
                let leader = b.value(AndPred, [reg(&valid), reg(&first)]);
                let size = b.value(PopcB32, [reg(&equal)]);
                let index = b.value(MadLoU32, [reg(&warp), imm(self.threads), reg(&local)]);
                let address = b.shared(&smem, &index);
                b.barrier();
                b.0.guarded(leader.as_str(), PtxInst::Store {
                    space: Space::Shared, ty: PtxType::U32, addr: address.clone(), src: vec![reg(&size)],
                });
                b.barrier();
                for w in 0..warps {
                    let n = b.load(Space::Shared, column(w));
                    b.write_shared(column(w), &next);
                    b.assign(&next, AddU32, [reg(&next), reg(&n)]);
                }
                b.barrier();
                let base = b.load(Space::Shared, address);
                let dest = b.value(AddU32, [reg(&base), reg(&rank)]);
                b.write_global(&ptr[1], &dest, &slot, &valid);
                b.write_global(&ptr[2], &dest, &key, &valid);
                b.write_global(&ptr[4], &slot, &dest, &valid);
                b.barrier();
            });
        }
        if self.uses_pdl { block.0.instruction(PtxInst::LaunchDependents); }
        block.0.instruction(PtxInst::Ret);
        let registers = block.0.registers();
        Written {
            coordinate: None,
            body: block.0.finish(), registers, params, steps: u64::from(self.tiles * self.chunks * self.threads),
            fold_edges: Vec::new(), turns: u64::from(self.turns.max(self.tiles * self.chunks)),
            shared_bytes: u64::from(abi.smem_bytes),
        }
    }
}
