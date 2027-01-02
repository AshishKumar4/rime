//! Stable bucket permutation. A chunk histogram has one writer per
//! (bucket, chunk) cell. The placement pass uses exclusive prefixes in
//! bucket, chunk, iteration, warp and lane order. Scheduling the blocks
//! in any other order therefore cannot change a tie.

use super::math::{Bank, Writer};
use super::write::Written;
use super::{Buffer, EmitError, Emitter, FormalKernelAbi, FormalParamRole, GeneratedKernel, GridDimRule,
    LoopsError, NvidiaTargetFacts, PtxType, ScalarParamRule, Ty, buffer_specs, emit_checked, loop_isa};
use crate::codegen::abi::FormalScratchSpec;
use crate::codegen::inst::{Addr, Axis, Imm, Operand, PtxInst, Reg, ScalarOp, ShflMode, Space, SpecialReg};
use crate::codegen::legalize::LegalizedIsaPlan;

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
        // Each round touches one bin per thread per warp in the shared
        // histogram. Amortize that traffic over as many slots.
        let chunks = slots.div_ceil(threads * warps).min(facts.multiprocessors.max(1));
        let turns = slots.div_ceil(chunks * threads);
        let cells = u64::from(chunks) * u64::from(threads) * u64::from(tiles);
        if cells > u64::from(u32::MAX) { return Err(LoopsError::TooLarge); }
        Ok(Self { slots, buckets, threads, chunks, tiles, turns, uses_pdl })
    }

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
        let words = |n: u32| Buffer { ty: Ty::S32, count: n.into() };
        let rows = words(self.slots);
        let outputs = [rows, rows, words(self.buckets), rows];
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
            arg_specs: buffer_specs(&[rows]),
            ret_specs: if scatter { buffer_specs(&outputs) } else { Vec::new() },
            scratch_specs, allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(),
            required_block: [self.threads, 1, 1], required_cluster: [1; 3],
            grid_rules: [GridDimRule::Fixed(self.blocks()), GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
            smem_bytes: self.threads * 4 * if scatter { self.threads / WARP } else { 1 },
            subbyte_fp4: false, starts: Default::default(), ptx_blake3: [0; 32],
        };
        let isa = loop_isa(facts, &abi, self.uses_pdl)?;
        Ok((abi, isa))
    }

    /// Every tile streams its slots once. Each placement CTA also
    /// reads the histogram of every bucket tile through its own.
    fn work(self, scan: bool) -> rime_facts::work::Work {
        let items = f64::from(self.slots);
        let buckets = f64::from(self.buckets);
        let tiles = f64::from(self.tiles);
        let histogram = !scan || self.scratch_bytes() == 0;
        let counter_reads = if scan { self.scratch_bytes() as f64 * f64::from(self.chunks) * (tiles + 1.0) / 2.0 } else { 0.0 };
        let counter_writes = if scan { 0.0 } else { self.scratch_bytes() as f64 };
        let writes = if scan { 4.0 * (3.0 * items + buckets) } else { 0.0 };
        let rounds = f64::from(u32::from(scan) + u32::from(histogram));
        let reads = 4.0 * items * tiles * rounds;
        let counters = f64::from(self.threads / WARP) * items * tiles;
        let digits = f64::from((self.threads - 1).ilog2() + 1);
        let scans = f64::from(1 + u32::from(self.tiles > 1));
        let scan_threads = f64::from(self.blocks() * self.threads) * scans;
        let levels = WARP.ilog2() * (1 + u32::from(self.threads > WARP));
        rime_facts::work::Work {
            device_bytes: reads + writes + counter_writes + self.scratch_bytes() as f64 * f64::from(u32::from(scan)),
            l2_bytes: reads + writes + counter_writes + counter_reads,
            shared_bytes: if scan { counters * 12.0 + items * 8.0 } else { items * 8.0 },
            shuffles: if scan { scan_threads * f64::from(levels) } else { 0.0 },
            integer_operations: if scan { (5.0 * digits + 12.0) * items * tiles + counter_reads / 4.0 } else { items * 4.0 },
            kernels: 1.0,
            ..Default::default()
        }
    }

}
impl OrderPass {
    pub fn publishes_results(self) -> bool { self.scatter }

    pub fn work(self) -> rime_facts::work::Work { self.order.work(self.scatter) }

    pub fn plan(self, facts: NvidiaTargetFacts) -> Result<(FormalKernelAbi, LegalizedIsaPlan), LoopsError> {
        self.order.plan(self.scatter, facts)
    }

    pub fn emit(self, facts: NvidiaTargetFacts) -> Result<GeneratedKernel, EmitError<LoopsError>> {
        let (abi, isa) = self.plan(facts)?;
        let written = self.order.write(self.scatter, &abi, facts);
        emit_checked(Emitter::Loops, facts, written, abi, isa)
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
            let start = block.value(MadLoU32, [reg(&tile), imm(self.threads * self.chunks), reg(&tid)]);
            let count = block.value(MovU32, [imm(0)]);
            let earlier = block.value(MovU32, [imm(0)]);
            block.repeat(self.chunks, |b, j| {
                let index = b.value(MadLoU32, [reg(j), imm(self.threads), reg(&start)]);
                let addr = b.global(counts, &index);
                let x = b.load(Space::Global, addr);
                let prior = b.value(SetpLtU32, [reg(j), reg(&chunk)]);
                let partial = b.value(SelpU32, [reg(&x), imm(0), reg(&prior)]);
                b.assign(&count, AddU32, [reg(&count), reg(&x)]);
                b.assign(&earlier, AddU32, [reg(&earlier), reg(&partial)]);
            });
            let previous = if self.tiles == 1 { zero.clone() } else {
                let lower = block.value(MovU32, [imm(0)]);
                let before = block.value(MulLoU32, [reg(&tile), imm(self.chunks)]);
                let j = block.value(MovU32, [imm(0)]);
                let label = block.0.label();
                let done = block.0.label();
                block.0.mark_label(&label);
                let stop = block.value(SetpGeU32, [reg(&j), reg(&before)]);
                block.0.branch(&done, Some((stop.as_str(), false)));
                let index = block.value(MadLoU32, [reg(&j), imm(self.threads), reg(&tid)]);
                let addr = block.global(counts, &index);
                let x = block.load(Space::Global, addr);
                block.assign(&lower, AddU32, [reg(&lower), reg(&x)]);
                block.assign(&j, AddU32, [reg(&j), imm(1)]);
                block.0.branch(&label, None);
                block.0.mark_label(&done);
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
            body: block.0.finish(), registers, params, steps: u64::from(self.tiles * self.chunks * self.threads),
            fold_edges: Vec::new(), turns: u64::from(self.turns.max(self.tiles * self.chunks)),
            shared_bytes: u64::from(abi.smem_bytes),
        }
    }
}
