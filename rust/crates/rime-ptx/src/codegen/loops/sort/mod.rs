//! Kernels that put lines of elements in order.
//!
//! A line is sorted in passes, each a kernel ([`passes`]). The first sorts pieces of it that fit in shared memory, and
//! each after that merges two sorted runs that lie side by side, until there is one. Where only the first elements of a
//! line are wanted, runs keep no more than those, and soon many fit in shared memory again.
//!
//! Elements that neither comes before the other of keep their order: of two such, a merge takes the one of the earlier
//! run.
//!
//! # How two runs are merged by many
//!
//! The first `d` elements of what runs `a` and `b` come to are the first `x` of `a` and the first `d - x` of `b`, where
//! `x` is the least number for which `b[d - 1 - x]` comes before `a[x]`. As it does for every larger `x` too, halving finds
//! it. So each thread finds alone where the few elements start that it is to merge, and merges those one by one. Runs in
//! global memory are first cut into tiles the same way, and a tile is merged in shared memory. There it is the time that
//! memory takes to answer that counts, and so 16 lanes look at 16 places at once.
//!
//! What a thread does next never depends on the elements, and every index they decide is moved to be inside, whatever a
//! comparison says that is no order.

mod bitonic;

use super::math::Bank;
use super::write::{Body, Written, moved_as, moved_in, place};
use super::{Buffer, Loops, LoopsError, Node, Ty, malformed};
use crate::codegen::legalize::NvidiaTargetFacts;

/// What shared memory is called.
pub(super) const SHARED: &str = "smem";

/// Elements that a thread merges at a time: as many as take it about as long to merge as to find.
const OWN: u64 = 16;

/// Tiles that a processor is to have room for, so that some are sorted while others wait for memory.
const TILES: u64 = 3;

/// Places that lanes look at at once for the start of a tile, and as many for its end.
const PLACES: u64 = 16;

/// Lines of elements of which each is, after a pass, made of longer sorted runs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Sort {
    /// What is sorted: tensors with elements of these types, of which those at the same place stay together.
    pub of: Vec<Ty>,
    /// How many lines there are, one after the other, and how many elements each has.
    pub lines: u64,
    pub length: u64,
    pub pass: Pass,
    /// Whether an element comes before another: one step that stores one truth, of an input for the one and one for the
    /// other from each tensor in turn.
    pub before: Loops,
}

/// What becomes of the runs of a line. All of its numbers are powers of two.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Pass {
    /// Elements that are in order already. The last run may have fewer.
    pub from: u64,
    /// Elements that become one run.
    pub to: u64,
    /// Elements that such a run has in the end, the first of it.
    pub keep: u64,
}

impl Pass {
    /// Elements that a line of `length` has after it.
    pub const fn left(self, length: u64) -> u64 {
        let last = length % self.to;
        length / self.to * self.keep + if last < self.keep { last } else { self.keep }
    }
}

/// Shared memory that a tile of `tile` elements takes, of `bytes` bytes in all tensors: twice, and where two runs are cut.
const fn shared_bytes(tile: u64, bytes: u64) -> u64 {
    (2 * tile * bytes + 16).next_multiple_of(128)
}

/// Elements of a tile where those at one place take `bytes` bytes: the most that a processor has room for some of, or
/// what one warp sorts where it has room for one.
fn tile(bytes: u64, facts: &NvidiaTargetFacts) -> Result<u64, LoopsError> {
    let (memory, threads) = (u64::from(facts.max_smem_bytes), u64::from(facts.resident_threads));
    let fits = |tile: u64, tiles: u64| tiles * shared_bytes(tile, bytes) <= memory && tiles * tile / OWN <= threads;
    let least = 32 * OWN;
    let sizes = std::iter::successors(Some(least), |size| Some(2 * size));
    let most = sizes.take_while(|size| fits(*size, TILES) && size / OWN <= u64::from(facts.max_threads_per_block)).last();
    most.or_else(|| fits(least, 1).then_some(least)).ok_or(LoopsError::TooLarge)
}

fn plan_passes(
    length: u64,
    wanted: u64,
    bytes: u64,
    radix_packed_bytes: Option<u64>,
    facts: &NvidiaTargetFacts,
) -> Result<Vec<Pass>, LoopsError> {
    let wanted = wanted.max(1).next_power_of_two();
    let tile = if radix_packed_bytes.is_some()
        && (2..=bitonic::TOP_K_MAX_KEEP).contains(&wanted)
        && let Some(top_k_tile) = bitonic::top_k_max_to(facts)
    {
        top_k_tile
    } else {
        match tile(bytes, facts) {
            Ok(tile) => tile,
            Err(err) => {
                let Some(packed_bytes) = radix_packed_bytes else {
                    return Err(err);
                };
                if wanted == 1 {
                    bitonic::keep_one_max_to(facts).ok_or(err)?
                } else if u64::from(facts.max_threads_per_block) >= 32
                    && wanted <= bitonic::WARP_MAX_TO
                    && (length <= bitonic::WARP_MAX_TO || wanted < bitonic::WARP_MAX_TO)
                {
                    bitonic::WARP_MAX_TO
                } else if let Some(btile) = bitonic::block_tile_for(length, wanted, packed_bytes, facts) {
                    btile
                } else {
                    return Err(err);
                }
            }
        }
    };
    let (mut left, mut from) = (length, 1);
    let mut passes = Vec::new();
    while left > from {
        let to = if 2 * from <= tile { tile.min(left.next_power_of_two()) } else { 2 * from };
        let pass = Pass { from, to, keep: wanted.min(to) };
        passes.push(pass);
        (left, from) = (pass.left(left), pass.keep);
    }
    Ok(passes)
}

/// The passes that leave the first `wanted` elements of a line of `length` in order, or somewhat more, where those at one
/// place take `bytes` bytes (conservative when the comparator is unknown).
pub fn passes(length: u64, wanted: u64, bytes: u64, facts: &NvidiaTargetFacts) -> Result<Vec<Pass>, LoopsError> {
    plan_passes(length, wanted, bytes, None, facts)
}

/// Comparator-aware pass planning: allows eligible single-key `<= 32`-bit radix sorts (zero-SMEM
/// warp bitonic, `keep == 1`, or key-only SMEM block bitonic) to plan even when heavy payloads
/// exceed legacy double-buffered SMEM `tile(bytes, facts)`.
pub fn passes_for(
    length: u64,
    wanted: u64,
    of: &[Ty],
    before: &Loops,
    facts: &NvidiaTargetFacts,
) -> Result<Vec<Pass>, LoopsError> {
    if !super::fits_buffer_abi(of.len(), of.len()) {
        return Err(LoopsError::TooLarge);
    }
    let bytes = of.iter().map(|ty| ty.bytes()).sum();
    let radix_packed_bytes = bitonic::match_radix_key(of, before).map(bitonic::RadixKey::packed_bytes);
    plan_passes(length, wanted, bytes, radix_packed_bytes, facts)
}

impl Sort {
    fn bytes(&self) -> u64 {
        self.of.iter().map(|ty| ty.bytes()).sum()
    }

    /// The runs of a line that the pass makes.
    const fn runs(&self) -> u64 {
        self.length.div_ceil(self.pass.to)
    }

    /// Elements of the last run of a line before it is cut.
    const fn last(&self) -> u64 {
        self.length - (self.runs() - 1) * self.pass.to
    }

    /// The buffers of its tensors before the pass, and after it, if there is such a pass.
    pub fn buffers(&self) -> Result<[Vec<Buffer>; 2], LoopsError> {
        self.check()?;
        let of = |length: u64| {
            let count = self.lines.saturating_mul(length);
            self.of.iter().map(|ty| Buffer { ty: *ty, count }).collect()
        };
        Ok([of(self.length), of(self.pass.left(self.length))])
    }

    fn check(&self) -> Result<(), LoopsError> {
        let Pass { from, to, keep } = self.pass;
        let runs = from.is_power_of_two() && to.is_power_of_two() && keep.is_power_of_two() && from < to && keep <= to;
        if !runs || self.lines == 0 || self.length == 0 || self.of.is_empty() {
            return malformed(format!("no pass sorts {} lines of {} by {:?}", self.lines, self.length, self.pass));
        }
        let pairs = self.of.iter().flat_map(|ty| [Buffer { ty: *ty, count: 1 }; 2]);
        let truth = [Buffer { ty: Ty::Pred, count: 1 }];
        let Loops { inputs, outputs, parts, in_place, scalars } = &self.before;
        let one = match &parts[..] {
            [part] => part.dims.is_empty() && part.fold.is_none() && part.stores.len() == 1,
            _ => false,
        };
        if !one || !in_place.is_empty() || !scalars.is_empty() || outputs[..] != truth || !pairs.eq(inputs.iter().copied()) {
            return malformed("what says which element comes first is no truth of two of them");
        }
        parts[0].check(&self.before)
    }
}

/// What a kernel that sorts is, for its ABI.
pub(super) struct Sorting {
    pub(super) written: Written,
    pub(super) threads: u64,
    pub(super) shared_bytes: u64,
}

/// An element that a thread moves between shared memory and a buffer. Where it is in either is a register and a number of
/// elements after that.
struct Moved {
    /// It only goes to the buffer if the first is less than the second. Shared memory has room for more than there is, and
    /// what comes to the rest of it is read by none.
    inside: (String, String),
    buffer: (String, u64),
    shared: (String, u64),
}

/// A run and what becomes of it: where it starts, how many elements it has, and where those that are kept go.
struct Run {
    first: String,
    count: String,
    to: String,
}

struct Sorter<'a> {
    body: Body<'a>,
    sort: &'a Sort,
    tile: u64,
    threads: u64,
    /// Where each tensor is in a half of shared memory.
    offsets: Vec<u64>,
    /// Whether it says something of what comes first.
    compared: Vec<bool>,
    block: String,
    thread: String,
}

/// Writes the kernel that `sort`, which has buffers, is on a device of `facts`.
pub(super) fn write(sort: &Sort, facts: &NvidiaTargetFacts) -> Result<Sorting, LoopsError> {
    let Pass { from, to, .. } = sort.pass;
    let bytes = sort.bytes();
    let count = sort.lines.checked_mul(sort.length).ok_or(LoopsError::TooLarge)?;
    let runs = sort.lines * sort.runs();
    let largest = tile(bytes, facts).ok();
    let bitonic = bitonic::plan_bitonic(sort, largest, runs, bytes, facts);
    // Zero-SMEM warp-bitonic and `keep == 1` paths do not depend on `tile(bytes, facts)`;
    // only legacy SMEM sort/merge paths require double-buffered shared memory to fit.
    let (tile, threads, smem_bytes, inside) = match bitonic {
        Some(plan) => (plan.tile, plan.threads, plan.smem_bytes, true),
        None => {
            let largest = largest.ok_or(LoopsError::TooLarge)?;
            let inside = to <= largest;
            if !inside && (to != 2 * from || from < largest) {
                return malformed(format!("runs of {from} cannot be merged to ones of {to} in tiles of {largest}"));
            }
            let tile = if inside { largest.min((runs * to).next_power_of_two().max(32 * OWN)) } else { largest };
            (tile, tile / OWN, shared_bytes(tile, bytes), inside)
        }
    };
    let tensors = sort.of.len();
    let (body, params) = Body::new(&sort.before, (tensors, tensors), &[], count > i32::MAX as u64, false, facts);
    let offsets = sort.of.iter().scan(0, |next, ty| {
        let own = *next;
        *next += tile * ty.bytes();
        Some(own)
    });
    let part = &sort.before.parts[0];
    let looks = |tensor: usize| part.nodes.iter().any(|node| matches!(node, Node::Load { input, .. } if input / 2 == tensor));
    let mut sorter = Sorter {
        offsets: offsets.collect(),
        compared: (0..tensors).map(looks).collect(),
        body,
        sort,
        tile,
        threads,
        block: String::new(),
        thread: String::new(),
    };
    sorter.block = sorter.v("mov.u32", &["%ctaid.x"]);
    sorter.thread = sorter.v("mov.u32", &["%tid.x"]);
    let (blocks, turns) = if let Some(plan) = bitonic {
        match plan.mode {
            bitonic::BitonicMode::KeepOne => (sorter.bitonic_keep_one(runs, plan.rk), 0),
            bitonic::BitonicMode::Warp => (sorter.bitonic_warp_sorted(runs, plan.rk), 0),
            bitonic::BitonicMode::TopK => sorter.bitonic_top_k(runs, plan.rk),
            bitonic::BitonicMode::Block { stage_payloads } => (sorter.bitonic_sorted(runs, plan.rk, stage_payloads), 0),
        }
    } else if inside {
        (sorter.sorted(runs)?, 0)
    } else {
        (sorter.merged()?, 0)
    };
    sorter.body.out.instruction(crate::codegen::inst::PtxInst::Ret);
    let threads = sorter.threads;
    let steps = blocks.checked_mul(threads).ok_or(LoopsError::TooLarge)?;
    let registers = sorter.body.out.registers();
    // Its loops walk the line in shared memory (or stream fixed chunks in `BitonicMode::TopK`).
    let written = Written {
        coordinate: None,
        body: sorter.body.out.finish(),
        registers,
        params,
        steps,
        turns,
        fold_edges: Vec::new(),
        shared_bytes: 0,
    };
    Ok(Sorting { written, threads, shared_bytes: smem_bytes })
}

impl Sorter<'_> {
    fn put(&mut self, statement: String) {
        self.body.out.put(statement);
    }

    fn v(&mut self, op: &str, args: &[&str]) -> String {
        self.body.out.op(Bank::B32, op, args)
    }

    fn p(&mut self, op: &str, args: &[&str]) -> String {
        self.body.out.op(Bank::Pred, op, args)
    }

    fn own(&mut self, from: &str) -> String {
        self.body.copy(Bank::B32, from)
    }

    fn set(&mut self, to: &str, from: &str) {
        self.body.set(Bank::B32, to, from);
    }

    /// The first where `pred` is true, else the second.
    fn select(&mut self, yes: &str, no: &str, pred: &str) -> String {
        self.v("selp.b32", &[yes, no, pred])
    }

    /// A number of 32 bits as an index.
    fn index(&mut self, val: &str) -> String {
        if self.body.wide { self.body.out.op(Bank::B64, "cvt.u64.u32", &[val]) } else { val.to_owned() }
    }

    /// An index that is known to be small.
    fn small(&mut self, index: &str) -> String {
        if self.body.wide { self.v("cvt.u32.u64", &[index]) } else { index.to_owned() }
    }

    fn select_index(&mut self, yes: &str, no: &str, pred: &str) -> String {
        let op = if self.body.wide { "selp.b64" } else { "selp.b32" };
        self.body.out.op(self.body.bank(), op, &[yes, no, pred])
    }

    fn compare_index(&mut self, op: &str, a: &str, b: &str) -> String {
        let bits = if self.body.wide { 64 } else { 32 };
        self.p(&format!("setp.{op}.u{bits}"), &[a, b])
    }

    fn barrier(&mut self) {
        self.body.out.instruction(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true });
    }

    /// Where the halves of shared memory start.
    fn halves(&mut self) -> [String; 2] {
        let first = self.v("mov.u32", &[SHARED]);
        let half = (self.tile * self.sort.bytes()).to_string();
        let second = self.v("add.u32", &[&first, &half]);
        [first, second]
    }

    /// Where the element of tensor `of` that is `after` more than `at` is in the half of shared memory from `half` on.
    fn shared(&mut self, half: &str, at: &str, of: usize, after: u64) -> String {
        let bytes = self.sort.of[of].bytes();
        let first = self.v("mad.lo.u32", &[at, &bytes.to_string(), half]);
        place(&first, (self.offsets[of] + after * bytes) as i64)
    }

    fn load(&mut self, from: &str, of: usize) -> String {
        let ty = self.sort.of[of];
        self.body.out.op(moved_in(ty), &format!("ld.shared.{}", moved_as(ty)), &[from])
    }

    /// The first of two elements of tensor `of` where `pred` is true, else the second.
    fn either(&mut self, of: usize, yes: &str, no: &str, pred: &str) -> String {
        let bank = moved_in(self.sort.of[of]);
        let op = match bank {
            Bank::B64 => "selp.b64",
            Bank::B16 => "selp.u16",
            _ => "selp.b32",
        };
        self.body.out.op(bank, op, &[yes, no, pred])
    }

    /// Whether element `a` comes before element `b`, each with what it has in the tensors that say so.
    fn before(&mut self, a: &[String], b: &[String]) -> Result<String, LoopsError> {
        let pairs: Vec<String> = a.iter().zip(b).flat_map(|(a, b)| [a.clone(), b.clone()]).collect();
        self.body.number(&pairs)
    }

    /// Loads elements from the inputs into the half of shared memory from `half` on. All of them are on their way before
    /// the first arrives.
    fn bring(&mut self, half: &str, elements: &[Moved]) {
        // As many tensors at a time as there are registers for.
        let mut groups: Vec<(u64, Vec<usize>)> = Vec::new();
        for (tensor, ty) in self.sort.of.iter().enumerate() {
            match groups.last_mut() {
                Some((bytes, group)) if *bytes + ty.bytes() <= 16 => {
                    *bytes += ty.bytes();
                    group.push(tensor);
                }
                _ => groups.push((ty.bytes(), vec![tensor])),
            }
        }
        for (nth, (_, group)) in groups.into_iter().enumerate() {
            // The assembler has every load it may as early as it can, however many registers that takes.
            if nth > 0 {
                self.barrier();
            }
            let mut late = Vec::new();
            for tensor in group {
                let (ty, base) = (self.sort.of[tensor], self.body.inputs[tensor].clone());
                for Moved { buffer, shared, .. } in elements {
                    let from = self.body.element_address(&base, &buffer.0, ty.bytes());
                    let from = place(&from, (buffer.1 * ty.bytes()) as i64);
                    let element = self.body.out.op(moved_in(ty), &format!("ld.global.{}", moved_as(ty)), &[&from]);
                    late.push((tensor, shared, element));
                }
            }
            for (tensor, (at, after), element) in late {
                let to = self.shared(half, at, tensor, *after);
                self.put(format!("st.shared.{} {to}, {element};", moved_as(self.sort.of[tensor])));
            }
        }
    }

    /// Stores elements from the half of shared memory from `half` on in the outputs, one after the other: they are not long
    /// on their way, and a truth for each at once would be more than there are registers for.
    fn give(&mut self, half: &str, elements: &[Moved]) {
        for Moved { inside: (at, count), buffer, shared } in elements {
            let next = self.body.out.label();
            let outside = self.p("setp.ge.u32", &[at, count]);
            self.body.out.branch(next.as_ref(), Some((outside.as_ref(), false)));
            for tensor in 0..self.sort.of.len() {
                let (ty, base) = (self.sort.of[tensor], self.body.outputs[tensor].clone());
                let from = self.shared(half, &shared.0, tensor, shared.1);
                let element = self.load(&from, tensor);
                let to = self.body.element_address(&base, &buffer.0, ty.bytes());
                let to = place(&to, (buffer.1 * ty.bytes()) as i64);
                self.put(format!("st.global.{} {to}, {element};", moved_as(ty)));
            }
            self.body.out.mark_label(next.as_ref());
        }
    }

    /// The elements of this thread where the first `count` of a tile, `most` or fewer, go to the buffers side by side, from
    /// `first` on.
    fn side_by_side(&mut self, first: &str, count: &str, most: u64) -> Vec<Moved> {
        let own = self.index(&self.thread.clone());
        let first = self.body.index_op("add", &[first, &own]);
        let mut elements = Vec::with_capacity(OWN as usize);
        for nth in 0..most.div_ceil(self.threads) {
            let after = nth * self.threads;
            let at = self.v("add.u32", &[&self.thread.clone(), &after.to_string()]);
            let shared = (self.thread.clone(), after);
            elements.push(Moved { inside: (at, count.to_owned()), buffer: (first.clone(), after), shared });
        }
        elements
    }

    /// The place `after` elements from `first` in the inputs, or that of the last element there is.
    fn somewhere(&mut self, first: &str, after: &str) -> String {
        let after = self.index(after);
        let place = self.body.index_op("add", &[first, &after]);
        self.body.index_op("min", &[&place, &(self.sort.lines * self.sort.length - 1).to_string()])
    }

    /// Run number `number` of all that the pass makes. Past the last there are ones of no elements.
    fn run(&mut self, number: &str) -> Run {
        let sort = self.sort;
        let (runs, length, left) = (sort.runs(), sort.length, sort.pass.left(sort.length));
        let there = self.body.below(number, sort.lines * runs);
        let last = sort.last().to_string();
        let (first, to, count) = if runs == 1 {
            let [first, to] = [length, left].map(|size| self.body.index_op("mul.lo", &[number, &size.to_string()]));
            (first, to, self.own(&last))
        } else {
            let line = self.body.index_op("div", &[number, &runs.to_string()]);
            let nth = self.body.index_op("rem", &[number, &runs.to_string()]);
            let [first, to] = [(length, sort.pass.to), (left, sort.pass.keep)].map(|(line_size, size)| {
                let line = self.body.index_op("mul.lo", &[&line, &line_size.to_string()]);
                self.body.index_op("mad.lo", &[&nth, &size.to_string(), &line])
            });
            let is_last = self.compare_index("eq", &nth, &(runs - 1).to_string());
            (first, to, self.select(&last, &sort.pass.to.to_string(), &is_last))
        };
        Run { first, count: self.select(&count, "0", &there), to }
    }

    // --- in shared memory -----------------------------------------------------------------------

    /// Sorts tiles of whole runs. How many blocks that takes.
    fn sorted(&mut self, runs: u64) -> Result<u64, LoopsError> {
        let Pass { from, to, keep } = self.sort.pass;
        let each = self.tile / to;
        let [first_half, second_half] = self.halves();
        let block = self.index(&self.block.clone());
        let elements = self.apart(&block, None);
        self.bring(&first_half, &elements);
        self.barrier();

        // The one run of a tile has all of it.
        let one = (each == 1).then(|| self.run(&block));
        let halves = [self.own(&first_half), self.own(&second_half)];
        let width = self.own(&from.to_string());
        let first = self.v("mul.lo.u32", &[&self.thread.clone(), &OWN.to_string()]);
        let own_end = self.v("add.u32", &[&first, &OWN.to_string()]);
        let again = self.body.out.label();
        self.body.out.mark_label(again.as_ref());
        let at = self.own(&first);
        let both = self.v("shl.b32", &[&width, "1"]);
        let below = self.v("sub.u32", &[&both, "1"]);
        let above = self.v("not.b32", &[&below]);
        // The first passes have several pairs of runs for a thread.
        let (next_pair, done) = (self.body.out.label(), self.body.out.label());
        self.body.out.mark_label(next_pair.as_ref());
        let start = self.v("and.b32", &[&at, &above]);
        let end = match &one {
            Some(run) => run.count.clone(),
            None => {
                let nth = self.v("shr.u32", &[&at, &to.trailing_zeros().to_string()]);
                let run = self.run_of_tile(&block, &nth);
                self.v("mad.lo.u32", &[&nth, &to.to_string(), &run.count])
            }
        };
        let next = self.v("add.u32", &[&start, &both]);
        let bound = self.v("min.u32", &[&next, &own_end]);
        let stop = self.v("min.u32", &[&bound, &end]);
        let nothing = self.p("setp.ge.u32", &[&at, &stop]);
        self.body.out.branch(done.as_ref(), Some((nothing.as_ref(), false)));
        let middle = self.v("add.u32", &[&start, &width]);
        let [middle, end] = [&middle, &next].map(|at| self.v("min.u32", &[at, &end]));
        self.merge([&halves[0], &halves[1]], [&start, &middle, &end], (&at, &stop), &width)?;
        self.body.out.mark_label(done.as_ref());
        if 2 * from < OWN {
            self.set(&at, &bound);
            let more = self.p("setp.lt.u32", &[&at, &own_end]);
            self.body.out.branch(next_pair.as_ref(), Some((more.as_ref(), false)));
        }
        self.barrier();
        let old = self.own(&halves[0]);
        self.set(&halves[0], &halves[1]);
        self.set(&halves[1], &old);
        if 2 * from < to {
            self.set(&width, &both);
            let more = self.p("setp.lt.u32", &[&width, &to.to_string()]);
            self.body.out.branch(again.as_ref(), Some((more.as_ref(), false)));
        }

        let elements = match &one {
            Some(run) => {
                let kept = self.v("min.u32", &[&run.count, &keep.to_string()]);
                self.side_by_side(&run.to, &kept, keep)
            }
            None => self.apart(&block, Some(keep)),
        };
        self.give(&halves[0], &elements);
        Ok(runs.div_ceil(each))
    }

    /// Run number `nth` of those in the tile of block `block`.
    fn run_of_tile(&mut self, block: &str, nth: &str) -> Run {
        let (nth, each) = (self.index(nth), self.tile / self.sort.pass.to);
        let number = self.body.index_op("mad.lo", &[block, &each.to_string(), &nth]);
        self.run(&number)
    }

    /// The elements of this thread, of all runs of a tile: before the pass, or the `kept` ones of each after it.
    fn apart(&mut self, block: &str, kept: Option<u64>) -> Vec<Moved> {
        let (size, each) = (self.sort.pass.to, kept.unwrap_or(self.sort.pass.to));
        let mut elements = Vec::with_capacity(OWN as usize);
        // Those of one run after those of the last, as they are in the buffers. There may be fewer than threads.
        let all = self.tile / size * each;
        for nth in 0..all.div_ceil(self.threads) {
            let number = self.v("add.u32", &[&self.thread.clone(), &(nth * self.threads).to_string()]);
            let run = self.v("shr.u32", &[&number, &each.trailing_zeros().to_string()]);
            let at = self.v("and.b32", &[&number, &(each - 1).to_string()]);
            let shared = self.v("mad.lo.u32", &[&run, &size.to_string(), &at]);
            let Run { first, mut count, to } = self.run_of_tile(block, &run);
            if all < self.threads {
                let is_one = self.p("setp.lt.u32", &[&number, &all.to_string()]);
                count = self.select(&count, "0", &is_one);
            }
            let place = if kept.is_some() {
                let own = self.index(&at);
                self.body.index_op("add", &[&to, &own])
            } else {
                self.somewhere(&first, &at)
            };
            elements.push(Moved { inside: (at, count), buffer: (place, 0), shared: (shared, 0) });
        }
        elements
    }

    /// What says which comes first of the elements at `at` in the half from `half` on.
    fn heads(&mut self, half: &str, at: &str) -> Vec<String> {
        let mut heads = Vec::with_capacity(self.compared.len());
        for tensor in 0..self.compared.len() {
            heads.push(if self.compared[tensor] {
                let from = self.shared(half, at, tensor, 0);
                self.load(&from, tensor)
            } else {
                String::new()
            });
        }
        heads
    }

    /// Merges the runs of the first half from `start` to `middle` and from there to `end`, neither longer than `most`, into
    /// the second: the elements that go from `at` on, which is moved along, to `stop`, of which there is one at least.
    fn merge(
        &mut self,
        [from, to]: [&str; 2],
        [start, middle, end]: [&str; 3],
        (at, stop): (&str, &str),
        most: &str,
    ) -> Result<(), LoopsError> {
        let last = self.v("sub.u32", &[end, "1"]);
        // Of the elements before `at`, how many are of the first run: from `low` to `high`.
        let before = self.v("sub.u32", &[at, start]);
        let first_size = self.v("sub.u32", &[middle, start]);
        let second_size = self.v("sub.u32", &[end, middle]);
        let more = self.v("sub.u32", &[&before, &second_size]);
        let low = self.v("max.s32", &[&more, "0"]);
        let high = self.v("min.u32", &[&before, &first_size]);
        let left = self.own(most);
        // The other element of a comparison, where the one is the first.
        let top = self.v("add.u32", &[middle, &before]);
        let other = self.v("sub.u32", &[&top, "1"]);
        let (again, found) = (self.body.out.label(), self.body.out.label());
        let is_start = self.p("setp.eq.u32", &[&before, "0"]);
        self.body.out.branch(found.as_ref(), Some((is_start.as_ref(), false)));
        self.body.out.mark_label(again.as_ref());
        {
            let both = self.v("add.u32", &[&low, &high]);
            let mid = self.v("shr.u32", &[&both, "1"]);
            let open = self.p("setp.lt.u32", &[&low, &high]);
            let one = self.v("add.u32", &[start, &mid]);
            let two = self.v("sub.u32", &[&other, &mid]);
            let [one, two] = [one, two].map(|at| self.v("min.u32", &[&at, &last]));
            let (one, two) = (self.heads(from, &one), self.heads(from, &two));
            let is_after = self.before(&two, &one)?;
            let lower = self.p("and.pred", &[&open, &is_after]);
            let after = self.v("add.u32", &[&mid, "1"]);
            let raised = self.select(&low, &after, &is_after);
            let raised = self.select(&raised, &low, &open);
            let lowered = self.select(&mid, &high, &lower);
            self.set(&low, &raised);
            self.set(&high, &lowered);
            self.put(format!("shr.u32 {left}, {left}, 1;"));
            let more = self.p("setp.ne.u32", &[&left, "0"]);
            self.body.out.branch(again.as_ref(), Some((more.as_ref(), false)));
        }
        self.body.out.mark_label(found.as_ref());

        let one = self.v("add.u32", &[start, &low]);
        let two = self.v("sub.u32", &[&top, &low]);
        let heads = [&one, &two].map(|at| {
            let at = self.v("min.u32", &[at, &last]);
            self.heads(from, &at)
        });
        let again = self.body.out.label();
        self.body.out.mark_label(again.as_ref());
        let has_one = self.p("setp.lt.u32", &[&one, middle]);
        let has_two = self.p("setp.lt.u32", &[&two, end]);
        let is_after = self.before(&heads[1], &heads[0])?;
        let no_one = self.p("not.pred", &[&has_one]);
        let second = self.p("or.pred", &[&is_after, &no_one]);
        let second = self.p("and.pred", &[&second, &has_two]);
        let own = self.select(&two, &one, &second);
        let inside = self.v("min.u32", &[&own, &last]);
        let after = self.v("add.u32", &[&own, "1"]);
        let next = self.v("min.u32", &[&after, &last]);
        for tensor in 0..self.sort.of.len() {
            let element = if self.compared[tensor] {
                self.either(tensor, &heads[1][tensor], &heads[0][tensor], &second)
            } else {
                let from = self.shared(from, &inside, tensor, 0);
                self.load(&from, tensor)
            };
            let to = self.shared(to, at, tensor, 0);
            self.put(format!("st.shared.{} {to}, {element};", moved_as(self.sort.of[tensor])));
        }
        let raised = [self.select(&one, &after, &second), self.select(&after, &two, &second)];
        self.set(&one, &raised[0]);
        self.set(&two, &raised[1]);
        for tensor in (0..self.sort.of.len()).filter(|tensor| self.compared[*tensor]).collect::<Vec<_>>() {
            let from = self.shared(from, &next, tensor, 0);
            let element = self.load(&from, tensor);
            let first = self.either(tensor, &heads[0][tensor], &element, &second);
            let other = self.either(tensor, &element, &heads[1][tensor], &second);
            let bank = moved_in(self.sort.of[tensor]);
            self.body.set(bank, &heads[0][tensor], &first);
            self.body.set(bank, &heads[1][tensor], &other);
        }
        self.put(format!("add.u32 {at}, {at}, 1;"));
        let more = self.p("setp.lt.u32", &[at, stop]);
        self.body.out.branch(again.as_ref(), Some((more.as_ref(), false)));
        Ok(())
    }

    // --- in global memory -----------------------------------------------------------------------

    /// Merges tiles of pairs of runs. How many blocks that takes.
    fn merged(&mut self) -> Result<u64, LoopsError> {
        let sort = self.sort;
        let Pass { from, to, keep } = sort.pass;
        let (tile, pairs, left) = (self.tile, sort.runs(), sort.pass.left(sort.length));
        // The tiles of a pair, of the last pair, and of a line.
        let [each, rest] = [to, sort.last()].map(|count| count.min(keep).div_ceil(tile));
        let all = (pairs - 1) * each + rest;
        let block = self.index(&self.block.clone());
        let line = self.body.index_op("div", &[&block, &all.to_string()]);
        let nth = self.body.index_op("rem", &[&block, &all.to_string()]);
        let pair = self.body.index_op("div", &[&nth, &each.to_string()]);
        let nth = self.body.index_op("rem", &[&nth, &each.to_string()]);
        let [first, out] = [(sort.length, to), (left, keep)].map(|(line_size, size)| {
            let line = self.body.index_op("mul.lo", &[&line, &line_size.to_string()]);
            self.body.index_op("mad.lo", &[&pair, &size.to_string(), &line])
        });
        let is_last = self.compare_index("eq", &pair, &(pairs - 1).to_string());
        let last = sort.last();
        // Elements of either run, and of what is kept of both.
        let sizes = [(from, last.min(from)), (from, last - last.min(from)), (keep, last.min(keep))];
        let [one, two, kept] = sizes.map(|(size, last)| self.select_index(&last.to_string(), &size.to_string(), &is_last));
        let start = self.body.index_op("mul.lo", &[&nth, &tile.to_string()]);
        let out = self.body.index_op("add", &[&out, &start]);
        let stop = self.body.index_op("add", &[&start, &tile.to_string()]);
        let stop = self.body.index_op("min", &[&stop, &kept]);
        let count = self.body.index_op("sub", &[&stop, &start]);
        let count = self.small(&count);
        let second = self.body.index_op("add", &[&first, &one]);

        let [first_half, second_half] = self.halves();
        let cuts = place(&first_half, 2 * (tile * sort.bytes()) as i64);
        let cuts = [cuts, place(&first_half, (2 * tile * sort.bytes() + 8) as i64)];
        let found = self.body.out.label();
        let others = self.p("setp.ge.u32", &[&self.thread.clone(), "32"]);
        self.body.out.branch(found.as_ref(), Some((others.as_ref(), false)));
        let is_start = self.p("setp.lt.u32", &[&self.thread.clone(), &PLACES.to_string()]);
        let at = self.select_index(&start, &stop, &is_start);
        let low = self.cut([&first, &second], [&one, &two], &at, &is_start)?;
        let bits = if self.body.wide { "b64" } else { "b32" };
        for (lane, to) in [0, PLACES].into_iter().zip(&cuts) {
            let is = self.p("setp.eq.u32", &[&self.thread.clone(), &lane.to_string()]);
            self.put(format!("@{is} st.shared.{bits} {to}, {low};"));
        }
        self.body.out.mark_label(found.as_ref());
        self.barrier();
        let cuts = cuts.map(|from| self.body.out.op(self.body.bank(), &format!("ld.shared.{bits}"), &[&from]));

        // How many of the tile are of the first run, and where those of each are in the buffers.
        let own = self.body.index_op("sub", &[&cuts[1], &cuts[0]]);
        let own = self.small(&own);
        let own = self.v("min.u32", &[&own, &count]);
        let from_one = self.body.index_op("add", &[&first, &cuts[0]]);
        let before = self.body.index_op("sub", &[&start, &cuts[0]]);
        let from_two = self.body.index_op("add", &[&second, &before]);
        let own_index = self.index(&own);
        let from_two = self.body.index_op("sub", &[&from_two, &own_index]);
        let mut elements = Vec::with_capacity(OWN as usize);
        for nth in 0..OWN {
            let after = nth * self.threads;
            let at = self.v("add.u32", &[&self.thread.clone(), &after.to_string()]);
            let is_one = self.p("setp.lt.u32", &[&at, &own]);
            let base = self.select_index(&from_one, &from_two, &is_one);
            let place = self.somewhere(&base, &at);
            let shared = (self.thread.clone(), after);
            elements.push(Moved { inside: (at, count.clone()), buffer: (place, 0), shared });
        }
        self.bring(&first_half, &elements);
        self.barrier();

        let at = self.v("mul.lo.u32", &[&self.thread.clone(), &OWN.to_string()]);
        let stop = self.v("add.u32", &[&at, &OWN.to_string()]);
        let stop = self.v("min.u32", &[&stop, &count]);
        let nothing = self.p("setp.ge.u32", &[&at, &stop]);
        let done = self.body.out.label();
        self.body.out.branch(done.as_ref(), Some((nothing.as_ref(), false)));
        let start = self.own("0");
        // The shorter run of a tile, by which it is found where an element goes, is half of it at most.
        let most = (tile / 2).to_string();
        self.merge([&first_half, &second_half], [&start, &own, &count], (&at, &stop), &most)?;
        self.body.out.mark_label(done.as_ref());
        self.barrier();
        let elements = self.side_by_side(&out, &count, tile.min(keep));
        self.give(&second_half, &elements);
        sort.lines.checked_mul(all).ok_or(LoopsError::TooLarge)
    }

    /// How many of the first `at` elements of what two runs come to are of the first, of which the lanes of a warp that
    /// have the same `at` find the same: those that `are_first`, and the others.
    fn cut(
        &mut self,
        [first, second]: [&str; 2],
        [one, two]: [&str; 2],
        at: &str,
        are_first: &str,
    ) -> Result<String, LoopsError> {
        let bank = self.body.bank();
        let has_more = self.compare_index("gt", at, two);
        let more = self.body.index_op("sub", &[at, two]);
        let low = self.select_index(&more, "0", &has_more);
        let high = self.body.index_op("min", &[at, one]);
        let place = self.v("and.b32", &[&self.thread.clone(), &(PLACES - 1).to_string()]);
        let place = self.v("add.u32", &[&place, "1"]);
        let place = self.index(&place);
        let end = (self.sort.lines * self.sort.length - 1).to_string();
        // The element of the second run beside number 0 of the first.
        let other = self.body.index_op("add", &[second, at]);
        let other = self.body.index_op("sub", &[&other, "1"]);
        let bits = if self.body.wide { 64 } else { 32 };
        // Each time what is left between two places.
        let turns = std::iter::successors(Some(self.sort.pass.from), |left| Some(left / (PLACES + 1)));
        for _ in turns.take_while(|left| *left > 0) {
            let size = self.body.index_op("sub", &[&high, &low]);
            let by = self.body.index_op("div", &[&size, &(PLACES + 1).to_string()]);
            let by = self.body.index_op("add", &[&by, "1"]);
            let next = self.body.index_op("mad.lo", &[&place, &by, &low]);
            let own = self.body.index_op("sub", &[&next, "1"]);
            let open = self.compare_index("lt", &own, &high);
            let a = self.body.index_op("add", &[first, &own]);
            let b = self.body.index_op("sub", &[&other, &own]);
            let [a, b] = [a, b].map(|at| {
                let at = self.body.index_op("min", &[&at, &end]);
                self.elements(&at)
            });
            let is_after = self.before(&b, &a)?;
            let goes_first = self.p("not.pred", &[&is_after]);
            let goes_first = self.p("and.pred", &[&open, &goes_first]);
            let votes = self.v("vote.sync.ballot.b32", &[&goes_first, "0xffffffff"]);
            let own = self.v("and.b32", &[&votes, &((1u32 << PLACES) - 1).to_string()]);
            let others = self.v("shr.u32", &[&votes, &PLACES.to_string()]);
            let votes = self.select(&own, &others, are_first);
            let count = self.v("popc.b32", &[&votes]);
            let count = self.index(&count);
            let raised = self.body.index_op("mad.lo", &[&count, &by, &low]);
            let bound = self.body.index_op("add", &[&raised, &by]);
            let bound = self.body.index_op("sub", &[&bound, "1"]);
            self.put(format!("min.u{bits} {high}, {high}, {bound};"));
            self.body.set(bank, &low, &raised);
        }
        Ok(low)
    }

    /// What says which comes first of the elements number `at` of the inputs.
    fn elements(&mut self, at: &str) -> Vec<String> {
        let mut elements = Vec::with_capacity(self.compared.len());
        for tensor in 0..self.compared.len() {
            elements.push(if self.compared[tensor] {
                let ty = self.sort.of[tensor];
                let base = self.body.inputs[tensor].clone();
                let from = self.body.element_address(&base, at, ty.bytes());
                self.body.out.op(moved_in(ty), &format!("ld.global.{}", moved_as(ty)), &[&place(&from, 0)])
            } else {
                String::new()
            });
        }
        elements
    }
}
