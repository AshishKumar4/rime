//! What a launch makes of the numbers in its buffers (`#![forbid(unsafe_code)]`).
//!
//! [`run`] takes every cluster of a launch through the run that the audit makes of one, which checks each instruction as
//! it does there. Tensor data is unknown to the audit. Here it is worked out beside it: from what registers and memory
//! hold before an instruction, and put there once that was checked. So a kernel that comes out with the right numbers
//! did not do so by luck, in the order that its threads happened to run in.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::atomic::AtomicBool;

use super::shadow::PAGE;
use super::values::{ALL_LANES, LANES, NOTHING, Out, Val, lanes};
use super::{
    BoxShape, Buffer, Coverage, GROUP_WARPS, Launch, Machine, PARAM_BASE, PARAM_SHIFT, ParamValue, Product, Program,
    Run, Step, TMEM_COLUMNS, TensorMapTarget, Transfer, Watch, elem_bits, matrix,
};
use crate::codegen::abi::GridDimRule;
use crate::codegen::inst::{
    Addr, Elem, Operand, PtxInst, PtxStmt, RedOp, ScalarOp, Space, Tcgen05A, Tcgen05Kind, WgmmaA,
};
use crate::codegen::ir::GeneratedKernel;
use crate::codegen::semantics::{self, BF16, E2M1, E4M3, E5M2, F16, F32, F64, Format, Matrix, Rounding, Swizzle};
use crate::codegen::tma::TmaDataType;

/// What a launch passes for a parameter.
#[derive(Debug, Clone, Copy)]
pub enum Argument {
    /// A scalar, as the 8 bytes that `ld.param` reads.
    Word(u64),
    /// The address of byte `first` of a buffer. What is before it is not the kernel's to touch.
    Buffer { buffer: usize, first: usize },
    Map(TensorMap),
}

/// A tensor map of up to rank 4 (`[d0, d1, d2, d3]`, innermost dimension first). Whatever a box has beyond
/// the tensor bounds is zero on loads and dropped on reductions.
#[derive(Debug, Clone, Copy)]
pub struct TensorMap {
    pub buffer: usize,
    pub rank: u8,
    /// Global extents, innermost dimension first (unused trailing slots are 1).
    pub global_dims: [u32; 4],
    /// Box extents, innermost dimension first (unused trailing slots are 1).
    pub box_dims: [u32; 4],
    /// Byte strides of dimensions `1..rank` (unused trailing slots are 0).
    pub strides_bytes: [u64; 3],
    pub element_bytes: u32,
    pub data_type: TmaDataType,
    pub writable: bool,
    pub swizzle: Swizzle,
}

/// How a kernel is launched.
#[derive(Debug, Clone, Copy)]
pub struct Shape {
    /// In blocks.
    pub grid: [u32; 3],
    /// In threads.
    pub block: [u32; 3],
    /// In blocks.
    pub cluster: [u32; 3],
    pub shared_bytes: u32,
    /// The most turns a thread takes around loops that walk none of the launch's memory (`GeneratedKernel::turns`).
    pub turns: u64,
}

/// What a launch did.
#[derive(Debug, Clone)]
pub struct Outcome {
    /// What the buffers hold afterwards.
    pub buffers: Vec<Vec<u8>>,
    /// How often the first threads of all blocks came to each label.
    pub label_hits: BTreeMap<String, usize>,
    /// The threads that ever looked whether a barrier is through, by the byte of shared memory it is at.
    pub waiters: BTreeMap<u32, BTreeSet<usize>>,
    /// Distinct byte widths of executed `st.global` instructions per destination buffer index.
    pub buffer_store_bytes: BTreeMap<usize, BTreeSet<u32>>,
    /// Executed `st.global` `(min_start, max_end)` byte range per `(cluster_origin, destination buffer)`.
    pub block_store_ranges: BTreeMap<([u32; 3], usize), (usize, usize)>,
    /// Total bytes read by executed `ld.global` instructions per source buffer index.
    pub buffer_read_bytes: BTreeMap<usize, u64>,
}

/// Launches the kernel with statements `body`, whose shared memory is called `shared`, and runs its clusters one after
/// the other. An error is what the audit would say of the one that is wrong.
pub fn run(
    body: &[PtxStmt],
    shared: Option<&str>,
    shape: Shape,
    arguments: &[(&str, Argument)],
    buffers: Vec<Vec<u8>>,
) -> Result<Outcome, String> {
    let program = Program::lower(body)?;
    // What is before the first byte that any parameter gives of a buffer is no kernel's to touch.
    let mut firsts: Vec<Option<u64>> = vec![None; buffers.len()];
    for (name, argument) in arguments {
        if let Argument::Buffer { buffer, first } = *argument {
            let least = firsts.get_mut(buffer).ok_or_else(|| format!("`{name}` is of no buffer"))?;
            *least = Some(least.map_or(first as u64, |least| least.min(first as u64)));
        }
    }
    let mut maps = BTreeMap::new();
    let mut params = Vec::with_capacity(arguments.len());
    for (nth, (name, argument)) in arguments.iter().enumerate() {
        let value = match *argument {
            Argument::Word(word) => ParamValue::Word(word),
            Argument::Buffer { buffer, first } => {
                ParamValue::Buffer { buffer, offset: first as u64 - firsts[buffer].unwrap_or(0) }
            }
            Argument::Map(map) => {
                let rank = usize::from(map.rank);
                if !(1..=4).contains(&rank) {
                    return Err(format!("`{name}` has unsupported TMA rank {}", map.rank));
                }
                let bytes = if map.global_dims[..rank].contains(&0) {
                    0
                } else {
                    let mut last_byte = u64::from(map.global_dims[0] - 1) * u64::from(map.element_bytes);
                    for d in 1..rank {
                        last_byte = last_byte.saturating_add(
                            u64::from(map.global_dims[d] - 1) * map.strides_bytes[d - 1],
                        );
                    }
                    usize::try_from(last_byte.saturating_add(u64::from(map.element_bytes)))
                        .unwrap_or(usize::MAX)
                };
                if buffers.get(map.buffer).is_none_or(|buffer| buffer.len() < bytes) {
                    return Err(format!("`{name}` is of {bytes} bytes, which no buffer {} has", map.buffer));
                }
                maps.insert(nth, map);
                ParamValue::TensorMap(map.shape(), TensorMapTarget::Numerical)
            }
        };
        params.push(((*name).to_string(), value));
    }
    let launch = Launch {
        grid: shape.grid,
        block: shape.block,
        cluster: shape.cluster,
        smem_bytes: shape.shared_bytes,
        params,
        shared_symbol: shared.map(String::from),
        buffers: buffers.iter().zip(&firsts).map(|(bytes, first)| Buffer {
            bytes: (bytes.len() as u64).saturating_sub(first.unwrap_or(0)),
            first: first.unwrap_or(0),
            words: None,
            word_bytes: 1,
            writable: true,
            initialized: true,
            is_scratch: false,
            unique_writes: false,
            async_rows: true,
        }).collect(),
        vector_reductions: true,
        in_bounds: true,
        track_scratch_races: false,
        pending_tiles: Vec::new(),
        turns: shape.turns,
    };
    let mut numbers = Numbers {
        buffers,
        maps,
        tensor_memory: BTreeMap::new(),
        visits: vec![0; program.len()],
        waiters: BTreeMap::new(),
        buffer_store_bytes: BTreeMap::new(),
        block_store_ranges: BTreeMap::new(),
        current_origin: [0; 3],
        buffer_read_bytes: BTreeMap::new(),
    };
    let mut coverage = Coverage::new(&program, shape.shared_bytes);
    coverage.begin([(&launch, Vec::new())]);
    coverage.pipelines.start(0);
    let needless = AtomicBool::new(false);
    let starts = |axis: usize| (0..shape.grid[axis]).step_by(shape.cluster[axis] as usize);
    for origin in starts(2).flat_map(|z| starts(1).flat_map(move |y| starts(0).map(move |x| [x, y, z]))) {
        numbers.tensor_memory.clear();
        numbers.current_origin = origin;
        let watch = Watch { left: &|_| (), needless: &needless };
        let lead = Run { launch: &launch, index: 0, origin };
        Machine::run(&program, lead, (&[], watch), &mut coverage, (Some(&mut numbers), None))?;
    }
    let mut label_hits = BTreeMap::new();
    let mut pc = 0;
    for stmt in body {
        match stmt {
            // After the last instruction there is nothing to come to.
            PtxStmt::Label(name) => drop(label_hits.insert(name.clone(), numbers.visits.get(pc).copied().unwrap_or(0))),
            PtxStmt::Op { .. } => pc += 1,
        }
    }
    Ok(Outcome {
        buffers: numbers.buffers,
        label_hits,
        waiters: numbers.waiters,
        buffer_store_bytes: numbers.buffer_store_bytes,
        block_store_ranges: numbers.block_store_ranges,
        buffer_read_bytes: numbers.buffer_read_bytes,
    })
}

/// Launches a kernel whose grid is the same for all tensors, which is as [`run`] says.
pub fn launch(
    kernel: &GeneratedKernel,
    arguments: &[(&str, Argument)],
    buffers: Vec<Vec<u8>>,
) -> Result<Outcome, String> {
    let [own] = &kernel.module.kernels[..] else {
        return Err(format!("a module of {} kernels", kernel.module.kernels.len()));
    };
    let mut grid = [0; 3];
    for (blocks, rule) in grid.iter_mut().zip(&kernel.formal_abi.grid_rules) {
        let GridDimRule::Fixed(count) = rule else {
            return Err("its grid depends on its tensors".into());
        };
        *blocks = *count;
    }
    let abi = &kernel.formal_abi;
    let shape = Shape {
        grid,
        block: abi.required_block,
        cluster: abi.required_cluster,
        shared_bytes: kernel.smem_bytes,
        turns: kernel.turns,
    };
    run(own.body.stmts()?, own.extern_shared_sym.as_deref(), shape, arguments, buffers)
}

/// The data of a launch, but for what registers and shared memory hold: that the machine has itself.
#[derive(Debug)]
pub(crate) struct Numbers {
    buffers: Vec<Vec<u8>>,
    /// By the number of the parameter.
    maps: BTreeMap<usize, TensorMap>,
    /// The words of each CTA of the cluster, lane by lane.
    tensor_memory: BTreeMap<usize, Vec<u32>>,
    /// How often the first threads of blocks came to each instruction.
    visits: Vec<usize>,
    waiters: BTreeMap<u32, BTreeSet<usize>>,
    buffer_store_bytes: BTreeMap<usize, BTreeSet<u32>>,
    block_store_ranges: BTreeMap<([u32; 3], usize), (usize, usize)>,
    current_origin: [u32; 3],
    buffer_read_bytes: BTreeMap<usize, u64>,
}

type Row = [u64; LANES];
type Lane = (usize, usize, usize);

/// What an instruction leaves in the registers and the shared memory of a CTA. What the machine has as never written
/// stays so.
#[derive(Debug, Default)]
pub(super) struct Results {
    /// By warp and register, for the lanes of a mask.
    registers: Vec<(usize, u32, u32, Row)>,
    /// Whole words, by the CTA of the cluster whose shared memory takes them and the byte they start at.
    shared: Vec<(usize, u32, Vec<u8>)>,
}

impl Machine<'_> {
    /// What `inst`, run by the lanes `mask` of a warp, makes of the numbers there are, if there are any. What goes to
    /// global or tensor memory is there at once.
    pub(super) fn results(&mut self, at: (usize, usize), mask: u32, inst: &PtxInst<u32>) -> Step<Option<Results>> {
        let Some(numbers) = self.numbers.take() else { return Ok(None) };
        let results = numbers.results(self, at, mask, inst);
        self.numbers = Some(numbers);
        results.map(Some)
    }

    pub(super) fn put_results(&mut self, c: usize, results: Option<Results>) {
        let Some(Results { registers, shared }) = results else { return };
        for (warp, reg, mask, vals) in registers {
            let regs = &mut self.ctas[c].warps[warp].regs;
            let written = lanes(mask).filter(|lane| regs.get(reg, *lane).by != NOTHING).fold(0, |all, l| all | 1 << l);
            if written != 0 {
                lanes(written).for_each(|lane| regs.compute(lane, Val::known(vals[lane])));
                regs.put(reg, written, Out::Row);
            }
        }
        for (target, at, bytes) in shared {
            for (word, val) in (at as usize / 4..).zip(bytes.as_chunks::<4>().0) {
                // Rows of a box may be further apart than they are long, the last of them too.
                if let Some(page) = self.ctas[target].smem.pages.get_mut(word / PAGE) {
                    page.set_val(word % PAGE, Val::known(u32::from_le_bytes(*val).into()));
                }
            }
        }
    }

    /// The lanes `mask` of a warp came to the instruction at `pc`.
    #[inline(always)]
    pub(super) fn note_visit(&mut self, w: usize, mask: u32, pc: usize) {
        if let Some(numbers) = &mut self.numbers
            && w == 0
            && mask & 1 == 1
        {
            // Whoever runs past the last of them is told so.
            if let Some(visits) = numbers.visits.get_mut(pc) {
                *visits += 1;
            }
        }
    }

    /// Byte `at` of the shared memory of CTA `c`.
    fn shared_byte(&self, c: usize, at: u32) -> Step<u8> {
        let val = self.ctas[c].smem.val(at as usize / 4);
        Ok((self.known(val, "a number")? >> (8 * (at % 4))) as u8)
    }

    /// Element `k` of row `row` of an operand in the shared memory of CTA `c`. Two of 4 bits share a byte.
    fn element(&self, c: usize, of: Matrix, elem: Elem, by_row: bool, (row, k): (u32, u32)) -> Step<f32> {
        let bits = elem_bits(elem);
        if bits < 8 {
            let byte = self.shared_byte(c, semantics::operand_address(of, 1, by_row, row, k / 2))?;
            return Ok(number(elem, u32::from(byte) >> (4 * (k % 2)) & 0xf));
        }
        let at = semantics::operand_address(of, bits / 8, by_row, row, k);
        let val = (0..bits / 8).try_fold(0, |val, nth| {
            Ok::<_, String>(val | u32::from(self.shared_byte(c, at + nth)?) << (8 * nth))
        })?;
        Ok(number(elem, val))
    }

    /// The `rows` rows of an operand, `k` elements each, of which every one of `ctas` has its share.
    fn operand_rows(
        &self,
        ctas: &Range<usize>,
        of: Matrix,
        (elem, by_row): (Elem, bool),
        (rows, k): (u32, u32),
    ) -> Step<Vec<Vec<f32>>> {
        let share = rows / ctas.len() as u32;
        let row = |row: u32| {
            let c = ctas.start + (row / share) as usize;
            (0..k).map(|k| self.element(c, of, elem, by_row, (row % share, k))).collect()
        };
        (0..rows).map(row).collect()
    }
}

impl Numbers {
    fn results(
        &mut self,
        machine: &Machine<'_>,
        (c, w): (usize, usize),
        mask: u32,
        inst: &PtxInst<u32>,
    ) -> Step<Results> {
        let mut results = Results::default();
        let row = |of: &mut dyn FnMut(usize) -> Step<u64>| -> Step<Row> {
            let mut row = [0; LANES];
            lanes(mask).try_for_each(|lane| of(lane).map(|val| row[lane] = val))?;
            Ok(row)
        };
        let known = |lane: usize, operand: &Operand<u32>| machine.known_operand((c, w, lane), operand, "a number");
        let held = |lane: usize, reg: u32| machine.known(machine.ctas[c].warps[w].regs.get(reg, lane), "a number");
        match inst {
            PtxInst::Scalar { op, dst, srcs } => {
                let Some(of) = approximation(*op) else { return Ok(results) };
                let vals = row(&mut |lane| {
                    let mut args = [0.0; 2];
                    for (arg, src) in args.iter_mut().zip(srcs) {
                        let value = machine.operand((c, w, lane), src);
                        if value.by == NOTHING {
                            // put_results leaves this lane undefined.
                            return Ok(0);
                        }
                        *arg = f32::from_bits(machine.known(value, "a number")? as u32);
                    }
                    Ok(of(args).to_bits().into())
                })?;
                results.registers.push((w, *dst, mask, vals));
            }
            PtxInst::Load { space: Space::Global | Space::Cached(_), ty, dst, addr } => {
                let bytes = ty.bytes() as usize;
                if bytes > 8 {
                    return Err("loads more into a register than this keeps".into());
                }
                let width = ty.bytes() * dst.len() as u32;
                for lane in lanes(mask) {
                    let at = machine.known(machine.global_addr((c, w, lane), addr), "an address")?;
                    if let Some((buf_idx, _)) = machine.launch.place(at, width) {
                        *self.buffer_read_bytes.entry(buf_idx).or_default() += u64::from(width);
                    }
                }
                for (nth, reg) in dst.iter().enumerate() {
                    let vals = row(&mut |lane| {
                        let Some(from) = self.global(machine, (c, w, lane), addr, bytes * dst.len())? else { return Ok(0) };
                        Ok(little(&from[nth * bytes..][..bytes]))
                    })?;
                    results.registers.push((w, *reg, mask, vals));
                }
            }
            PtxInst::Store { space: Space::Global | Space::Cached(_), ty, addr, src } => {
                let bytes = ty.bytes() as usize;
                if bytes > 8 {
                    return Err("stores more from a register than this keeps".into());
                }
                let width = ty.bytes() * src.len() as u32;
                for lane in lanes(mask) {
                    let vals: Vec<u64> = src.iter().map(|src| known(lane, src)).collect::<Step<_>>()?;
                    let at = machine.known(machine.global_addr((c, w, lane), addr), "an address")?;
                    let Some((buf_idx, offset)) = machine.launch.place(at, width) else { continue };
                    let Some(to) = self.buffers[buf_idx].get_mut(offset..offset + width as usize) else { continue };
                    for (to, val) in to.chunks_exact_mut(bytes).zip(vals) {
                        to.copy_from_slice(&val.to_le_bytes()[..bytes]);
                    }
                    self.buffer_store_bytes.entry(buf_idx).or_default().insert(width);
                    let end = offset + width as usize;
                    self.block_store_ranges
                        .entry((self.current_origin, buf_idx))
                        .and_modify(|(lo, hi)| {
                            *lo = (*lo).min(offset);
                            *hi = (*hi).max(end);
                        })
                        .or_insert((offset, end));
                }
            }
            PtxInst::RedGlobal { op, addr, src } => {
                let bytes = op.bytes() as usize;
                for lane in lanes(mask) {
                    let vals: Vec<u64> = src.iter().map(|src| known(lane, src)).collect::<Step<_>>()?;
                    let Some(to) = self.global(machine, (c, w, lane), addr, bytes * src.len())? else { continue };
                    for (to, val) in to.chunks_exact_mut(bytes).zip(vals) {
                        let new = reduced(*op, little(to), val);
                        to.copy_from_slice(&new.to_le_bytes()[..bytes]);
                    }
                }
            }
            PtxInst::AtomGlobalCas { ty, dst, addr, old, new } => {
                let bytes = ty.bytes() as usize;
                let vals = row(&mut |lane| {
                    let [old, new] = [known(lane, old)?, known(lane, new)?].map(u64::to_le_bytes);
                    let Some(at) = self.global(machine, (c, w, lane), addr, bytes)? else { return Ok(0) };
                    let was = little(at);
                    if at[..] == old[..bytes] {
                        at.copy_from_slice(&new[..bytes]);
                    }
                    Ok(was)
                })?;
                results.registers.push((w, *dst, mask, vals));
            }
            PtxInst::AtomGlobalAddU32 { dst, addr, src, .. } => {
                let vals = row(&mut |lane| {
                    let add = known(lane, src)?;
                    let Some(at) = self.global(machine, (c, w, lane), addr, 4)? else { return Ok(0) };
                    let was = little(at);
                    at.copy_from_slice(&semantics::int_add(32, was, add).to_le_bytes()[..4]);
                    Ok(was)
                })?;
                results.registers.push((w, *dst, mask, vals));
            }
            PtxInst::LoadAcquireU32 { dst, addr } => {
                let vals = row(&mut |lane| {
                    let Some(from) = self.global(machine, (c, w, lane), addr, 4)? else { return Ok(0) };
                    Ok(little(from))
                })?;
                results.registers.push((w, *dst, mask, vals));
            }
            PtxInst::StoreReleaseU32 { addr, src } => {
                for lane in lanes(mask) {
                    let val = known(lane, src)?;
                    let Some(to) = self.global(machine, (c, w, lane), addr, 4)? else { continue };
                    to.copy_from_slice(&val.to_le_bytes()[..4]);
                }
            }
            PtxInst::AtomSharedAddU32 { dst, addr, src } => {
                let mut sums = BTreeMap::new();
                let vals = row(&mut |lane| {
                    let at = machine.shared_addr((c, w, lane), addr)?;
                    let before = match sums.get(&at) {
                        Some(sum) => *sum,
                        None => machine.known(machine.ctas[c].smem.val(at as usize / 4), "a number")?,
                    };
                    sums.insert(at, semantics::int_add(32, before, known(lane, src)?));
                    Ok(before)
                })?;
                results.registers.push((w, *dst, mask, vals));
            }
            PtxInst::CpAsync { dst, src, bytes: cp_bytes, src_bytes, .. } => {
                let cp = *cp_bytes as usize;
                for lane in lanes(mask) {
                    let bytes = src_bytes.as_ref().map_or(Ok(cp as u64), |bytes| known(lane, bytes))? as usize;
                    let mut moved = vec![0; cp];
                    if bytes > 0
                        && let Some(from) = self.global(machine, (c, w, lane), src, bytes)?
                    {
                        moved[..bytes].copy_from_slice(from);
                    }
                    results.shared.push((c, machine.shared_addr((c, w, lane), dst)?, moved));
                }
            }
            PtxInst::BulkLoad { dst, src, bytes, cluster, .. } => {
                for lane in lanes(mask) {
                    let nbytes = known(lane, bytes)? as usize;
                    let mut moved = vec![0u8; nbytes];
                    if nbytes > 0
                        && let Some(from) = self.global(machine, (c, w, lane), src, nbytes)?
                    {
                        moved.copy_from_slice(from);
                    }
                    let (dst_cta, at) = if *cluster {
                        machine.resolve_cluster_or_local_addr((c, w, lane), dst, "a bulk destination address")?
                    } else {
                        (c, machine.shared_addr((c, w, lane), dst)?)
                    };
                    results.shared.push((dst_cta, at, moved));
                }
            }
            PtxInst::TmaLoad { dst, map, coords, peers, gather4, .. } => {
                for lane in lanes(mask) {
                    let map = &self.maps[&(((held(lane, *map)? ^ PARAM_BASE) >> PARAM_SHIFT) as usize)];
                    let from: Vec<i64> =
                        coords.iter().map(|at| known(lane, at).map(|at| i64::from(at as i32))).collect::<Step<_>>()?;
                    let to = machine.shared_addr((c, w, lane), dst)?;
                    let (copied, eff_shape) = if *gather4 {
                        let [x, y0, y1, y2, y3] = from.as_slice() else {
                            return Err(format!("TMA gather4 requires 5 coordinates, got {}", from.len()));
                        };
                        let cpy = map.read_gather4(&self.buffers[map.buffer], *x, &[*y0, *y1, *y2, *y3], to)?;
                        (cpy, BoxShape { rows: 4, ..map.shape() })
                    } else {
                        (map.read(&self.buffers[map.buffer], &from, to)?, map.shape())
                    };
                    let targets = machine.cta_mask((c, w, lane), peers.as_ref())?;
                    // Only what the copy writes: rows may lie further apart than they are long.
                    for target in (0..machine.ctas.len()).filter(|t| targets >> t & 1 == 1) {
                        for (at, bytes) in eff_shape.pieces(to) {
                            results.shared.push((target, at, copied[(at - to) as usize..][..bytes as usize].to_vec()));
                        }
                    }
                }
            }
            PtxInst::TmaStore { map, coords, src } => {
                for lane in lanes(mask) {
                    let map = self.maps[&(((held(lane, *map)? ^ PARAM_BASE) >> PARAM_SHIFT) as usize)];
                    let to_coords: Vec<i64> =
                        coords.iter().map(|at| known(lane, at).map(|at| i64::from(at as i32))).collect::<Step<_>>()?;
                    let from_smem = machine.shared_addr((c, w, lane), src)?;
                    let smem_byte = |addr: u32| -> Step<u8> {
                        let word = machine.known(machine.ctas[c].smem.val(addr as usize / 4), "a number")?;
                        Ok(((word >> (8 * (addr % 4))) & 0xff) as u8)
                    };
                    map.write(&mut self.buffers[map.buffer], &to_coords, from_smem, smem_byte)?;
                }
            }
            PtxInst::TmaReduceAdd { map, coords, src } => {
                for lane in lanes(mask) {
                    let map = self.maps[&(((held(lane, *map)? ^ PARAM_BASE) >> PARAM_SHIFT) as usize)];
                    let to: Vec<i64> =
                        coords.iter().map(|at| known(lane, at).map(|at| i64::from(at as i32))).collect::<Step<_>>()?;
                    let from = machine.shared_addr((c, w, lane), src)?;
                    map.add_into(&mut self.buffers[map.buffer], &to, from, &|at| machine.shared_byte(c, at))?;
                }
            }
            PtxInst::StMatrix { trans, addr, src } => {
                for (nth, reg) in src.iter().enumerate() {
                    let words = row(&mut |lane| held(lane, *reg))?;
                    for r in 0..8usize {
                        let at = machine.shared_addr((c, w, 8 * nth + r), addr)?;
                        let mut bytes = [0u8; 16];
                        if *trans {
                            let (pair, half) = (r / 2, r % 2);
                            for h in 0..8usize {
                                let v = ((words[h * 4 + pair] >> (16 * half)) & 0xffff) as u16;
                                bytes[2 * h..2 * h + 2].copy_from_slice(&v.to_le_bytes());
                            }
                        } else {
                            for pair in 0..4usize {
                                let v = words[r * 4 + pair] as u32;
                                bytes[4 * pair..4 * pair + 4].copy_from_slice(&v.to_le_bytes());
                            }
                        }
                        results.shared.push((c, at, bytes.to_vec()));
                    }
                }
            }
            PtxInst::LdMatrix { trans, dst, addr } => {
                let word = |lane: usize, nth: u32| {
                    let at = machine.shared_addr((c, w, lane), addr)?;
                    machine.known(machine.ctas[c].smem.val(at as usize / 4 + nth as usize), "a number")
                };
                let half = |lane: usize, nth: u32| word(lane, nth / 2).map(|word| word >> (16 * (nth % 2)) & 0xffff);
                for (nth, reg) in dst.iter().enumerate() {
                    // Every eight lanes say where the eight rows of a matrix are.
                    let vals = row(&mut |lane| {
                        let (row, pair) = (lane / 4, lane % 4);
                        if *trans {
                            let [low, high] = [2 * pair, 2 * pair + 1].map(|from| half(8 * nth + from, row as u32));
                            return Ok(semantics::joined(16, high?, low?));
                        }
                        word(8 * nth + row, pair as u32)
                    })?;
                    results.registers.push((w, *reg, mask, vals));
                }
            }
            PtxInst::MmaSync { k, a_elem, b_elem, d, a, b, c: before, scales, .. } => {
                if scales.is_some() {
                    return Err("block scales of `mma.sync` are not worked out".into());
                }
                let fragments = |regs: &[u32], rows: u32, elem: Elem, halves: usize| -> Step<Vec<Vec<f32>>> {
                    let mut all = vec![[0; 8]; rows as usize];
                    for (nth, lane) in (0..regs.len()).flat_map(|nth| (0..LANES).map(move |lane| (nth, lane))) {
                        let (row, word) = semantics::fragment_place(0, lane as u32, (nth * halves) as u32);
                        all[row as usize][word as usize] = held(lane, regs[nth])? as u32;
                    }
                    Ok(all.iter().map(|words| elements(elem, words).take(*k as usize).collect()).collect())
                };
                let (rows, columns) = (fragments(a, 16, *a_elem, 1)?, fragments(b, 8, *b_elem, 2)?);
                for (nth, (reg, before)) in d.iter().zip(before).enumerate() {
                    let vals = row(&mut |lane| {
                        let (row, column) = semantics::accumulator_place(0, lane as u32, nth as u32);
                        let sum = f32::from_bits(held(lane, *before)? as u32);
                        Ok(dot(sum, &rows[row as usize], &columns[column as usize]).to_bits().into())
                    })?;
                    results.registers.push((w, *reg, mask, vals));
                }
            }
            PtxInst::WgmmaMma { n, k, a_elem, b_elem, acc, a, b, flags } => {
                results.registers = shared_product(machine, (c, w), (*n, *k), [*a_elem, *b_elem], (acc, a, *b), flags)?;
            }
            PtxInst::Tcgen05Mma { .. } => self.tensor_product(machine, (c, w, mask.trailing_zeros() as usize), inst)?,
            PtxInst::Tcgen05Cp { group, dst, src } => {
                let lane = mask.trailing_zeros() as usize;
                let (from, to) = (matrix(held(lane, *src)?), machine.shared_addr((c, w, lane), dst)?);
                let ctas = machine.product_ctas(c, *group)?;
                for c in ctas {
                    for (row, nth) in (0..32).flat_map(|row| (0..4).map(move |nth| (row, nth))) {
                        let at = semantics::operand_address(from, 1, true, row, 4 * nth);
                        let bytes = (0..4).map(|byte| machine.shared_byte(c, at + byte)).collect::<Step<Vec<u8>>>()?;
                        for quarter in 0..GROUP_WARPS as u32 {
                            let at = (32 * quarter + row, semantics::tmem_column(to) + nth);
                            *self.cell(c, at)? = little(&bytes) as u32;
                        }
                    }
                }
            }
            PtxInst::Tcgen05Ld { shape, dst, addr } => {
                let transfer = Transfer::new(*shape, w, machine.warp_uniform(c, w, addr)?)?;
                for (nth, reg) in (0..).zip(dst) {
                    let vals = row(&mut |lane| Ok((*self.cell(c, transfer.position(lane, nth))?).into()))?;
                    results.registers.push((w, *reg, mask, vals));
                }
            }
            PtxInst::Tcgen05St { shape, addr, src } => {
                let transfer = Transfer::new(*shape, w, machine.warp_uniform(c, w, addr)?)?;
                for (nth, reg) in (0..).zip(src) {
                    for lane in lanes(mask) {
                        let value = machine.ctas[c].warps[w].regs.get(*reg, lane);
                        if value.by != NOTHING {
                            *self.cell(c, transfer.position(lane, nth))? = machine.known(value, "a number")? as u32;
                        }
                    }
                }
            }
            PtxInst::MbarTryWait { addr, .. } => {
                for lane in lanes(mask) {
                    let at = machine.shared_addr((c, w, lane), addr)?;
                    self.waiters.entry(at).or_default().insert(w * LANES + lane);
                }
            }
            _ => {}
        }
        Ok(results)
    }

    /// The bytes that `lane` reads or writes at `addr`; `None` where there are none, which the machine finds itself.
    fn global(&mut self, machine: &Machine<'_>, lane: Lane, addr: &Addr<u32>, bytes: usize) -> Step<Option<&mut [u8]>> {
        let at = machine.known(machine.global_addr(lane, addr), "an address")?;
        let place = machine.launch.place(at, bytes as u32);
        Ok(place.and_then(|(buffer, offset)| self.buffers[buffer].get_mut(offset..offset + bytes)))
    }

    /// The word in a lane and a column of the tensor memory of CTA `c`.
    fn cell(&mut self, c: usize, (lane, column): (u32, u32)) -> Step<&mut u32> {
        const WORDS: usize = LANES * GROUP_WARPS * TMEM_COLUMNS as usize;
        let words = self.tensor_memory.entry(c).or_insert_with(|| vec![0; WORDS]);
        let word = words.get_mut((lane * TMEM_COLUMNS + column) as usize);
        word.filter(|_| column < TMEM_COLUMNS).ok_or_else(|| format!("there is no column {column} in lane {lane}"))
    }

    fn tensor_product(&mut self, machine: &Machine<'_>, place: Lane, inst: &PtxInst<u32>) -> Step<()> {
        let (c, w, lane) = place;
        let PtxInst::Tcgen05Mma { group, kind, dst, a, b, idesc, scales, accumulate, .. } = inst else {
            return Err("is not a tensor product".into());
        };
        let held = |reg: u32| machine.known(machine.ctas[c].warps[w].regs.get(reg, lane), "a descriptor");
        let idesc = held(*idesc)?;
        let bit = |at: u32| idesc >> at & 1 == 1;
        let Product { rows: m, columns: n, k, by_row, .. } = Product::of(*kind, idesc)?;
        let ctas = machine.product_ctas(c, *group)?;
        if ctas.len() > 1 && m != 256 && m != 128 {
            return Err(format!("{m} rows of two CTAs are not worked out"));
        }
        if scales.is_none() && idesc >> 4 & 3 != 1 {
            return Err("sums in another type than F32 are not worked out".into());
        }
        let elem = |code: u64| match (kind, code & 7) {
            (Tcgen05Kind::F16, 0) => Ok(Elem::F16),
            (Tcgen05Kind::F16, 1) => Ok(Elem::Bf16),
            (Tcgen05Kind::F16 | Tcgen05Kind::Tf32, 2) => Ok(Elem::Tf32),
            (Tcgen05Kind::F8f6f4 | Tcgen05Kind::Mxf8f6f4, 0) => Ok(Elem::E4m3),
            (Tcgen05Kind::F8f6f4 | Tcgen05Kind::Mxf8f6f4, 1) => Ok(Elem::E5m2),
            (Tcgen05Kind::Mxf4 | Tcgen05Kind::Mxf4Nvf4 | Tcgen05Kind::Mxf4Nvf4Block16, code)
                if code & 3 == 1 =>
            {
                Ok(Elem::E2m1)
            }
            (_, code) => Err(format!("type {code} of {kind:?} is not worked out")),
        };
        let (a_elem, b_elem) = (elem(idesc >> 7)?, elem(idesc >> 10)?);
        // Where row `row` is, of A in tensor memory and of the result.
        let share = m / ctas.len() as u32;
        let row_at = |first: u32, row: u32| {
            let lane = semantics::product_lane(share, semantics::tmem_lane(first), row % share);
            (ctas.start + (row / share) as usize, lane, semantics::tmem_column(first))
        };
        let mut rows = match a {
            Tcgen05A::Desc(desc) => {
                machine.operand_rows(&ctas, matrix(held(*desc)?), (a_elem, by_row[0]), (m, k))?
            }
            Tcgen05A::Tmem(at) => {
                let at = machine.shared_addr(place, at)?;
                let mut row = |row: u32| {
                    let (c, lane, column) = row_at(at, row);
                    let words = (0..8).map(|nth| self.cell(c, (lane, column + nth)).map(|word| *word));
                    Ok(elements(a_elem, &words.collect::<Step<Vec<u32>>>()?).collect())
                };
                (0..m).map(&mut row).collect::<Step<Vec<Vec<f32>>>>()?
            }
        };
        let mut columns = machine.operand_rows(&ctas, matrix(held(*b)?), (b_elem, by_row[1]), (n, k))?;
        for (is_negative, side) in [(bit(13), &mut rows), (bit(14), &mut columns)] {
            if is_negative {
                side.iter_mut().flatten().for_each(|val| *val = -*val);
            }
        }
        // The scales of each block of a row of A, and of each column of B as the lanes of a warp have it.
        // For K=96 (`blocks = 6`), block indices span two consecutive quartets separated by `stride_cols`
        // (`4` for A, `4 * ceil(N/128)` for B).
        let mut scale_of = |c: usize, at: (u32, u32), first: u64, stride_cols: u32| -> Step<Vec<f32>> {
            let (is_power, blocks) = if bit(23) { (true, k / 32) } else { (false, k / 16) };
            (0..blocks)
                .map(|block| {
                    let idx = first as u32 + block;
                    let word = *self.cell(c, (at.0, at.1 + (idx / 4) * stride_cols))?;
                    Ok(scale(is_power, word >> (8 * (idx % 4))))
                })
                .collect()
        };
        let scaled = |vals: &[f32], scales: &[f32]| -> Vec<f32> {
            let block = vals.len() / scales.len();
            vals.iter().enumerate().map(|(nth, val)| val * scales[nth / block]).collect()
        };
        let mut warps = vec![columns; if scales.is_some() { m as usize / 32 } else { 1 }];
        if let Some(at) = scales {
            let [a, b] = [machine.shared_addr(place, &at[0])?, machine.shared_addr(place, &at[1])?];
            let sfb_stride_cols = 4 * n.div_ceil(128);
            for (row, vals) in (0..m).zip(&mut rows) {
                let (c, ..) = row_at(0, row);
                *vals = scaled(vals, &scale_of(c, semantics::row_scale(a, row % share), idesc >> 29 & 3, 4)?);
            }
            for (quarter, columns) in (0..).zip(&mut warps) {
                let (c, ..) = row_at(0, 32 * quarter);
                for (column, vals) in (0..n).zip(columns) {
                    let at = semantics::column_scale(b, 32 * quarter % share, column);
                    *vals = scaled(vals, &scale_of(c, at, idesc >> 4 & 3, sfb_stride_cols)?);
                }
            }
        }
        let accumulates = machine.known_operand(place, accumulate, "whether a product is added")? != 0;
        let to = machine.shared_addr(place, dst)?;
        let layout_b = ctas.len() == 2 && m == 128;
        let half_n = n / 2;
        let first_lane = semantics::tmem_lane(to);
        let first_col = semantics::tmem_column(to);
        for (nth, row) in rows.iter().enumerate() {
            let row_i = nth as u32;
            let cta = ctas.start + (row_i / share) as usize;
            let local_row = row_i % share;
            for (col_idx, vals) in warps[if scales.is_some() { nth / 32 } else { 0 }].iter().enumerate() {
                let col_i = col_idx as u32;
                let (lane, column) = if layout_b {
                    (first_lane + 64 * (col_i / half_n) + local_row, first_col + (col_i % half_n))
                } else {
                    (semantics::product_lane(share, first_lane, local_row), first_col + col_i)
                };
                let cell = self.cell(cta, (lane, column))?;
                *cell = dot(if accumulates { f32::from_bits(*cell) } else { 0.0 }, row, vals).to_bits();
            }
        }
        Ok(())
    }
}

/// What `wgmma` leaves in the accumulators of the four warps from `first` on.
fn shared_product(
    machine: &Machine<'_>,
    (c, first): (usize, usize),
    (n, k): (u32, u32),
    [a_elem, b_elem]: [Elem; 2],
    (acc, a, b): (&[u32], &WgmmaA<u32>, u32),
    flags: &[Operand<u32>],
) -> Step<Vec<(usize, u32, u32, Row)>> {
    let held = |w: usize, lane: usize, reg: u32| machine.known(machine.ctas[c].warps[w].regs.get(reg, lane), "a number");
    let flag = |nth: usize| {
        let flag = flags.get(nth).ok_or("has too few flags")?;
        machine.known_operand((c, first, 0), flag, "a flag").map(|flag| flag as i32)
    };
    let ctas = c..c + 1;
    let [a_by_column, b_by_column] = machine.wgmma_majors((c, first), a, flags)?;
    let mut rows = match a {
        WgmmaA::Desc(desc) => {
            let of = matrix(held(first, 0, *desc)?);
            machine.operand_rows(&ctas, of, (a_elem, !a_by_column), (64, k))?
        }
        WgmmaA::Regs(regs) => {
            let mut all = vec![[0; 8]; 64];
            for (warp, (nth, reg)) in (0..GROUP_WARPS).flat_map(|warp| regs.iter().enumerate().map(move |reg| (warp, reg))) {
                for lane in 0..LANES {
                    let (row, word) = semantics::fragment_place(warp as u32, lane as u32, nth as u32);
                    all[row as usize][word as usize] = held(first + warp, lane, *reg)? as u32;
                }
            }
            all.iter().map(|words| elements(a_elem, words).collect()).collect()
        }
    };
    let of = matrix(held(first, 0, b)?);
    let columns = machine.operand_rows(&ctas, of, (b_elem, !b_by_column), (n, k))?;
    // The first flag scales what is there already, by nothing or by one, and the next two the operands by a sign.
    let (keeps, sign) = (flag(0)? != 0, (flag(1)? * flag(2)?) as f32);
    rows.iter_mut().flatten().for_each(|val| *val *= sign);
    let mut out = Vec::with_capacity(GROUP_WARPS * acc.len());
    for (warp, (nth, reg)) in (0..GROUP_WARPS).flat_map(|warp| acc.iter().enumerate().map(move |reg| (warp, reg))) {
        let mut vals = [0; LANES];
        for (lane, val) in vals.iter_mut().enumerate() {
            let (row, column) = semantics::accumulator_place(warp as u32, lane as u32, nth as u32);
            let before = if keeps { f32::from_bits(held(first + warp, lane, *reg)? as u32) } else { 0.0 };
            *val = dot(before, &rows[row as usize], &columns[column as usize]).to_bits().into();
        }
        out.push((first + warp, *reg, ALL_LANES, vals));
    }
    Ok(out)
}

impl TensorMap {
    fn shape(&self) -> BoxShape {
        let rows = self.box_dims[1] * self.box_dims[2] * self.box_dims[3];
        BoxShape {
            rows,
            row_bytes: self.box_dims[0] * self.element_bytes,
            swizzle: self.swizzle,
            rank: self.rank,
            data_type: self.data_type,
            is_output: self.writable,
            writable: self.writable,
            initialized: true,
        }
    }

    fn box_coords(&self, origin: &[i64], b: [u32; 4]) -> Option<usize> {
        let rank = usize::from(self.rank);
        let mut byte_off: u64 = 0;
        for d in 0..rank {
            let at = origin[d] + i64::from(b[d]);
            if !(0..i64::from(self.global_dims[d])).contains(&at) {
                return None;
            }
            let stride = if d == 0 { u64::from(self.element_bytes) } else { self.strides_bytes[d - 1] };
            byte_off += (at as u64) * stride;
        }
        usize::try_from(byte_off).ok()
    }

    /// The words that a copy of the box at `from`, which is by element first, leaves from byte `to` of shared memory on.
    fn read(&self, buffer: &[u8], from: &[i64], to: u32) -> Step<Vec<u8>> {
        if !(1..=4).contains(&self.rank) || from.len() != usize::from(self.rank) {
            return Err(format!("TMA read with {} coords on rank-{} map", from.len(), self.rank));
        }
        let bytes = self.element_bytes;
        let box_rows = self.box_dims[1] * self.box_dims[2] * self.box_dims[3];
        let box_cols = self.box_dims[0];
        let pitch = (box_cols * bytes).max(self.swizzle.span());
        let mut out = vec![0; (box_rows * pitch) as usize];
        for b3 in 0..self.box_dims[3] {
            for b2 in 0..self.box_dims[2] {
                for b1 in 0..self.box_dims[1] {
                    let row = (b3 * self.box_dims[2] + b2) * self.box_dims[1] + b1;
                    for b0 in 0..box_cols {
                        let Some(byte_off) = self.box_coords(from, [b0, b1, b2, b3]) else {
                            continue;
                        };
                        let own = &buffer[byte_off..][..bytes as usize];
                        let first = semantics::box_address(self.swizzle, to, row, box_cols * bytes, b0 * bytes) - to;
                        out[first as usize..][..own.len()].copy_from_slice(own);
                    }
                }
            }
        }
        Ok(out)
    }

    /// `.tile::gather4` (PTX ISA §5.5.3.4): four rows `ys[0..4]` from column `x` on a rank-2 map
    /// with `box_dims[1] == 1`, laid out contiguously from `to` at the swizzled row pitch.
    fn read_gather4(&self, buffer: &[u8], x: i64, ys: &[i64], to: u32) -> Step<Vec<u8>> {
        if self.rank != 2 || self.box_dims[1] != 1 || ys.len() != 4 {
            return Err(format!(
                "TMA gather4 requires rank-2 box_dims[1]==1 and 4 rows, got rank={}, box_rows={}, ys={}",
                self.rank,
                self.box_dims[1],
                ys.len()
            ));
        }
        let bytes = self.element_bytes;
        let box_cols = self.box_dims[0];
        let pitch = (box_cols * bytes).max(self.swizzle.span());
        let mut out = vec![0; (4 * pitch) as usize];
        for (row, &y) in ys.iter().enumerate() {
            let row = row as u32;
            for b0 in 0..box_cols {
                let Some(byte_off) = self.box_coords(&[x, y], [b0, 0, 0, 0]) else {
                    continue;
                };
                let own = &buffer[byte_off..][..bytes as usize];
                let first = semantics::box_address(self.swizzle, to, row, box_cols * bytes, b0 * bytes) - to;
                out[first as usize..][..own.len()].copy_from_slice(own);
            }
        }
        Ok(out)
    }

    /// Adds the fp32 words of the box that lies in shared memory from byte `from` on, as a copy of it lands there
    /// (`read`), into those of `buffer` at `to`, by element first. Those outside the tensor go nowhere.
    fn add_into(&self, buffer: &mut [u8], to: &[i64], from: u32, byte: &dyn Fn(u32) -> Step<u8>) -> Step<()> {
        if !self.writable {
            return Err("TMA reduction targets a read-only tensor map".into());
        }
        if self.data_type != TmaDataType::Float32 || self.element_bytes != 4 {
            return Err(format!(
                "FP32 TMA reduction requires Float32 (4-byte) elements, got {:?} ({} bytes)",
                self.data_type, self.element_bytes
            ));
        }
        if !(1..=4).contains(&self.rank) || to.len() != usize::from(self.rank) {
            return Err(format!("TMA reduction with {} coords on rank-{} map", to.len(), self.rank));
        }
        let box_cols = self.box_dims[0];
        for b3 in 0..self.box_dims[3] {
            for b2 in 0..self.box_dims[2] {
                for b1 in 0..self.box_dims[1] {
                    let row = (b3 * self.box_dims[2] + b2) * self.box_dims[1] + b1;
                    for b0 in 0..box_cols {
                        let Some(byte_off) = self.box_coords(to, [b0, b1, b2, b3]) else {
                            continue;
                        };
                        let first = semantics::box_address(self.swizzle, from, row, box_cols * 4, b0 * 4);
                        let add = (0..4).try_fold(0u32, |word, nth| {
                            Ok::<_, String>(word | u32::from(byte(first + nth)?) << (8 * nth))
                        })?;
                        let own = &mut buffer[byte_off..][..4];
                        let sum = f32::from_le_bytes([own[0], own[1], own[2], own[3]]) + f32::from_bits(add);
                        own.copy_from_slice(&sum.to_le_bytes());
                    }
                }
            }
        }
        Ok(())
    }

    fn write(
        &self,
        buffer: &mut [u8],
        to_coords: &[i64],
        from_smem: u32,
        mut smem_byte: impl FnMut(u32) -> Step<u8>,
    ) -> Step<()> {
        if !(1..=4).contains(&self.rank) || to_coords.len() != usize::from(self.rank) {
            return Err(format!("TMA store with {} coords on rank-{} map", to_coords.len(), self.rank));
        }
        let bytes = self.element_bytes;
        let box_cols = self.box_dims[0];
        for b3 in 0..self.box_dims[3] {
            for b2 in 0..self.box_dims[2] {
                for b1 in 0..self.box_dims[1] {
                    let row = (b3 * self.box_dims[2] + b2) * self.box_dims[1] + b1;
                    for b0 in 0..box_cols {
                        let Some(byte_off) = self.box_coords(to_coords, [b0, b1, b2, b3]) else {
                            continue;
                        };
                        let first = semantics::box_address(self.swizzle, from_smem, row, box_cols * bytes, b0 * bytes);
                        let dst = &mut buffer[byte_off..][..bytes as usize];
                        for (i, byte) in dst.iter_mut().enumerate() {
                            *byte = smem_byte(first + i as u32)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// The products of two rows, one after the other added to `sum`.
fn dot(sum: f32, a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(sum, |sum, (a, b)| sum + a * b)
}

/// The unsigned integer in up to 8 bytes.
fn little(bytes: &[u8]) -> u64 {
    bytes.iter().rev().fold(0, |val, byte| val << 8 | u64::from(*byte))
}

/// The elements in `words`, the lowest bits first.
fn elements(elem: Elem, words: &[u32]) -> impl Iterator<Item = f32> + '_ {
    let bits = elem_bits(elem);
    let each = words.iter().flat_map(move |word| (0..32 / bits).map(move |nth| u64::from(*word) >> (bits * nth)));
    each.map(move |val| number(elem, (val % (1 << bits)) as u32))
}

/// An operand's element as tensor cores have it.
fn number(elem: Elem, bits: u32) -> f32 {
    let of = match elem {
        // It is an F32 of which they take the first 19 bits.
        Elem::Tf32 => return f32::from_bits(bits & !0x1fff),
        Elem::Bf16 => BF16,
        Elem::F16 => F16,
        Elem::E4m3 => E4M3,
        Elem::E5m2 => E5M2,
        Elem::E2m1 => E2M1,
    };
    single(of, bits.into())
}

fn single(of: Format, bits: u64) -> f32 {
    f32::from_bits(semantics::convert(of, F32, Rounding::Nearest, false, bits) as u32)
}

/// The scale in the last byte of `word`: a power of two, or the size of an E4M3.
fn scale(is_power: bool, word: u32) -> f32 {
    match (is_power, word % 256) {
        (true, 255) => f32::NAN,
        // 2^-127 is too small to be normal.
        (true, 0) => f32::from_bits(1 << 22),
        (true, exponent) => f32::from_bits(exponent << 23),
        (false, bits) => single(E4M3, (bits % 128).into()),
    }
}

/// What a target only comes near to, as good as it can be; `None` for what the machine computes itself.
fn approximation(op: ScalarOp) -> Option<fn([f32; 2]) -> f32> {
    const fn flushed(val: f32) -> f32 {
        f32::from_bits(semantics::flushed(F32, val.to_bits() as u64) as u32)
    }
    Some(match op {
        ScalarOp::DivApproxF32 | ScalarOp::DivFullF32 => |[a, b]| a / b,
        ScalarOp::Ex2F32 => |[a, _]| a.exp2(),
        ScalarOp::Ex2FtzF32 => |[a, _]| flushed(flushed(a).exp2()),
        ScalarOp::Lg2F32 => |[a, _]| a.log2(),
        ScalarOp::Lg2FtzF32 => |[a, _]| flushed(a).log2(),
        ScalarOp::RcpF32 => |[a, _]| a.recip(),
        ScalarOp::RcpFtzF32 => |[a, _]| flushed(flushed(a).recip()),
        ScalarOp::RsqrtF32 => |[a, _]| a.sqrt().recip(),
        ScalarOp::RsqrtFtzF32 => |[a, _]| flushed(a).sqrt().recip(),
        ScalarOp::TanhF32 => |[a, _]| a.tanh(),
        _ => return None,
    })
}

/// What `op` makes of an element of global memory and another.
pub(crate) const fn reduced(op: RedOp, old: u64, new: u64) -> u64 {
    use semantics::{int_add, int_min_max};
    const fn add_half_x2(fmt: Format, old: u64, new: u64) -> u64 {
        let lo = semantics::add(fmt, Rounding::Nearest, old & 0xffff, new & 0xffff) & 0xffff;
        let hi = semantics::add(fmt, Rounding::Nearest, (old >> 16) & 0xffff, (new >> 16) & 0xffff) & 0xffff;
        lo | (hi << 16)
    }
    match op {
        RedOp::AddBf16 => semantics::add(BF16, Rounding::Nearest, old & 0xffff, new & 0xffff) & 0xffff,
        RedOp::AddBf16x2 => add_half_x2(BF16, old, new),
        RedOp::AddF16 => semantics::add(F16, Rounding::Nearest, old & 0xffff, new & 0xffff) & 0xffff,
        RedOp::AddF16x2 => add_half_x2(F16, old, new),
        // Of numbers too small to be normal it takes and leaves the zero.
        RedOp::AddF32 => {
            let sum = semantics::add(F32, Rounding::Nearest, semantics::flushed(F32, old), semantics::flushed(F32, new));
            semantics::flushed(F32, sum)
        }
        RedOp::AddF64 => semantics::add(F64, Rounding::Nearest, old, new),
        RedOp::AddU32 => int_add(32, old, new),
        RedOp::AddU64 => int_add(64, old, new),
        RedOp::AndB32 | RedOp::AndB64 => old & new,
        RedOp::OrB32 | RedOp::OrB64 => old | new,
        RedOp::XorB32 | RedOp::XorB64 => old ^ new,
        RedOp::MaxS32 => int_min_max(true, true, 32, old, new),
        RedOp::MaxS64 => int_min_max(true, true, 64, old, new),
        RedOp::MaxU32 => int_min_max(false, true, 32, old, new),
        RedOp::MaxU64 => int_min_max(false, true, 64, old, new),
        RedOp::MinS32 => int_min_max(true, false, 32, old, new),
        RedOp::MinS64 => int_min_max(true, false, 64, old, new),
        RedOp::MinU32 => int_min_max(false, false, 32, old, new),
        RedOp::MinU64 => int_min_max(false, false, 64, old, new),
    }
}
