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

use super::math::Bank;
use super::write::{Body, Written, moved_as, moved_in, place};
use super::{Binary, Buffer, Compare, Loops, LoopsError, Node, Ty, malformed};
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

/// The passes that leave the first `wanted` elements of a line of `length` in order, or somewhat more, where those at one
/// place take `bytes` bytes.
pub fn passes(length: u64, wanted: u64, bytes: u64, facts: &NvidiaTargetFacts) -> Result<Vec<Pass>, LoopsError> {
    let tile = tile(bytes, facts)?;
    let wanted = wanted.max(1).next_power_of_two();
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

/// Order-preserving radix key extracted from a standard single-tensor comparator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyKind {
    /// Direct integer/predicate compare (`Compare::Lt|Gt` on `Pred/U8/S8/U16/S16/U32/S32/U64/S64`).
    DirectInt,
    /// IEEE 754 `totalOrder` compare (`flipped(bitcast(x))` emitted by `composed.rs:key()`).
    FloatTotalOrder,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RadixKey {
    tensor: usize,
    ty: Ty,
    kind: KeyKind,
    descending: bool,
}

impl RadixKey {
    const fn packed_bytes(self) -> u64 {
        if self.ty.bytes() <= 2 { 4 } else { 8 }
    }

    const fn is_packed_64(self) -> bool {
        self.ty.bytes() > 2
    }
}

/// Recognizes a standard single-tensor `<= 32`-bit strict total-order comparator (`Compare::Lt|Gt`
/// on an integer/predicate tensor or IEEE `totalOrder` float key transform) so initial single-run
/// CTA tiles can run data-oblivious register/warp-shuffle bitonic sort.
fn match_radix_key(sort: &Sort) -> Option<RadixKey> {
    let part = &sort.before.parts[0];
    let nodes = &part.nodes;
    let Node::Compare(op @ (Compare::Lt | Compare::Gt), lhs, rhs) = nodes[part.stores[0].of] else {
        return None;
    };
    let zero_load = |idx: usize| -> Option<usize> {
        match &nodes[idx] {
            Node::Load { input, at } if at.terms.is_empty() && at.constant == 0 => Some(*input),
            _ => None,
        }
    };
    let match_key_expr = |idx: usize| -> Option<(usize, usize, KeyKind)> {
        if let Some(input) = zero_load(idx) {
            let tensor = input / 2;
            let ty = sort.of[tensor];
            if !ty.is_float() && ty != Ty::E2m1 && ty.bytes() <= 4 {
                return Some((tensor, input % 2, KeyKind::DirectInt));
            }
            return None;
        }
        // Match `composed.rs::key()` IEEE totalOrder: `xor(bits, and(ashr(bits, last), most))`
        // where `bits = Bitcast(signed_int, Load(input))`.
        let Node::Binary(Binary::Xor, xa, xb) = nodes[idx] else {
            return None;
        };
        for (bits_idx, turned_idx) in [(xa, xb), (xb, xa)] {
            let Node::Bitcast(int_ty, load_idx) = nodes[bits_idx] else {
                continue;
            };
            let Some(input) = zero_load(load_idx) else {
                continue;
            };
            let tensor = input / 2;
            let ty = sort.of[tensor];
            let expected_int = match ty {
                Ty::F16 | Ty::Bf16 => Ty::S16,
                Ty::F32 => Ty::S32,
                _ => continue,
            };
            if int_ty != expected_int {
                continue;
            }
            let last = ty.bytes() * 8 - 1;
            let most = (1u64 << last) - 1;
            let Node::Binary(Binary::And, aa, ab) = nodes[turned_idx] else {
                continue;
            };
            let is_bits_of_input = |n: usize| {
                n == bits_idx
                    || matches!(nodes[n], Node::Bitcast(it, li) if it == int_ty && zero_load(li) == Some(input))
            };
            let matched = [(aa, ab), (ab, aa)].into_iter().any(|(shr_idx, mask_idx)| {
                matches!(nodes[mask_idx], Node::Const(ct, v) if ct == int_ty && v == most)
                    && matches!(
                        nodes[shr_idx],
                        Node::Binary(Binary::ShiftRightArithmetic, src, sh)
                            if is_bits_of_input(src)
                                && matches!(nodes[sh], Node::Const(ct, v) if ct == int_ty && v == last)
                    )
            });
            if matched {
                return Some((tensor, input % 2, KeyKind::FloatTotalOrder));
            }
        }
        None
    };
    let (t0, s0, k0) = match_key_expr(lhs)?;
    let (t1, s1, k1) = match_key_expr(rhs)?;
    if t0 != t1 || k0 != k1 || s0 == s1 {
        return None;
    }
    let swapped = s0 == 1;
    let descending = matches!(op, Compare::Gt) ^ swapped;
    Some(RadixKey { tensor: t0, ty: sort.of[t0], kind: k0, descending })
}

/// Shared memory bytes required for single-run CTA bitonic sort (`tile * bytes` original tensors
/// plus `n * packed_bytes` packed `(key, orig_idx)` scratch for cross-warp merges & coalesced writeout).
const fn bitonic_shared_bytes(tile: u64, bytes: u64, n: u64, packed_bytes: u64) -> u64 {
    let second = (tile * bytes).next_multiple_of(8);
    (second + n * packed_bytes).next_multiple_of(128)
}

/// Writes the kernel that `sort`, which has buffers, is on a device of `facts`.
pub(super) fn write(sort: &Sort, facts: &NvidiaTargetFacts) -> Result<Sorting, LoopsError> {
    let Pass { from, to, .. } = sort.pass;
    let bytes = sort.bytes();
    let largest = tile(bytes, facts)?;
    let count = sort.lines.checked_mul(sort.length).ok_or(LoopsError::TooLarge)?;
    let runs = sort.lines * sort.runs();
    let inside = to <= largest;
    if !inside && (to != 2 * from || from < largest) {
        return malformed(format!("runs of {from} cannot be merged to ones of {to} in tiles of {largest}"));
    }
    // Single-run-per-CTA register/warp-shuffle bitonic sort for `from == 1` tiles with standard
    // `<= 32`-bit total-order keys: sorts packed `(key, orig_idx)` values purely in registers and
    // warp shuffles up to 512 elements (0 barriers), with 1..6 cross-warp exchanges for 1024..4096
    // and zero payload SMEM ping-pong. `orig_idx < 0xffff` guarantees strict stability and sentinel
    // separation.
    let bitonic = (inside && from == 1 && (to >= 32 * OWN || runs == 1))
        .then(|| match_radix_key(sort))
        .flatten()
        .and_then(|rk| {
            let btile = to.max(32 * OWN);
            let bthreads = btile / OWN;
            let n = to.max(bthreads);
            let bsmem = bitonic_shared_bytes(btile, bytes, n, rk.packed_bytes());
            (n < u16::MAX as u64 && bsmem <= u64::from(facts.max_smem_bytes))
                .then_some((rk, btile, bsmem))
        });
    // Where all there is fits in a smaller tile, it is that.
    let (tile, smem_bytes) = match bitonic {
        Some((_, btile, bsmem)) => (btile, bsmem),
        None => {
            let tile = if inside { largest.min((runs * to).next_power_of_two().max(32 * OWN)) } else { largest };
            (tile, shared_bytes(tile, bytes))
        }
    };
    let tensors = sort.of.len();
    let (body, params) = Body::new(&sort.before, (tensors, tensors), &[], count > i32::MAX as u64, facts.target_sm);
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
        threads: tile / OWN,
        block: String::new(),
        thread: String::new(),
    };
    sorter.block = sorter.v("mov.u32", &["%ctaid.x"]);
    sorter.thread = sorter.v("mov.u32", &["%tid.x"]);
    let blocks = if let Some((rk, _, _)) = bitonic {
        sorter.bitonic_sorted(runs, rk)
    } else if inside {
        sorter.sorted(runs)?
    } else {
        sorter.merged()?
    };
    sorter.put("ret;".into());
    let threads = sorter.threads;
    let steps = blocks.checked_mul(threads).ok_or(LoopsError::TooLarge)?;
    let registers = sorter.body.out.registers();
    // Its loops walk the line in shared memory.
    let written = Written { body: sorter.body.out.text, registers, params, steps, turns: 0, fold_edges: Vec::new() };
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
        self.put("bar.sync 0;".into());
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
            self.put(format!("@{outside} bra {next};"));
            for tensor in 0..self.sort.of.len() {
                let (ty, base) = (self.sort.of[tensor], self.body.outputs[tensor].clone());
                let from = self.shared(half, &shared.0, tensor, shared.1);
                let element = self.load(&from, tensor);
                let to = self.body.element_address(&base, &buffer.0, ty.bytes());
                let to = place(&to, (buffer.1 * ty.bytes()) as i64);
                self.put(format!("st.global.{} {to}, {element};", moved_as(ty)));
            }
            self.put(format!("{next}:"));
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

    // --- in shared memory (bitonic sort) --------------------------------------------------------

    /// Transforms raw loaded bits of `rk.tensor` (`<= 32` bits) into an order-preserving unsigned
    /// key in `Bank::B32`.
    fn radix_key(&mut self, rk: RadixKey, raw: &str) -> String {
        let desc = rk.descending;
        match (rk.ty, rk.kind) {
            (Ty::Pred, _) => {
                let nz = self.p("setp.ne.u32", &[raw, "0"]);
                self.select(if desc { "0" } else { "1" }, if desc { "1" } else { "0" }, &nz)
            }
            (Ty::U8, _) => if desc { self.v("xor.b32", &[raw, "0xff"]) } else { raw.to_owned() },
            (Ty::S8, _) => self.v("xor.b32", &[raw, if desc { "0x7f" } else { "0x80" }]),
            (Ty::U16, _) => if desc { self.v("xor.b32", &[raw, "0xffff"]) } else { raw.to_owned() },
            (Ty::S16, _) => self.v("xor.b32", &[raw, if desc { "0x7fff" } else { "0x8000" }]),
            (Ty::F16 | Ty::Bf16, KeyKind::FloatTotalOrder) => {
                let bits = self.v("cvt.u32.u16", &[raw]);
                let neg = self.p("setp.ge.u32", &[&bits, "0x8000"]);
                let mask = self.select(if desc { "0" } else { "0xffff" }, if desc { "0x7fff" } else { "0x8000" }, &neg);
                self.v("xor.b32", &[&bits, &mask])
            }
            (Ty::U32, _) => if desc { self.v("not.b32", &[raw]) } else { raw.to_owned() },
            (Ty::S32, _) => self.v("xor.b32", &[raw, if desc { "0x7fffffff" } else { "0x80000000" }]),
            (Ty::F32, KeyKind::FloatTotalOrder) => {
                let neg = self.p("setp.lt.s32", &[raw, "0"]);
                let mask = self.select(
                    if desc { "0" } else { "0xffffffff" },
                    if desc { "0x7fffffff" } else { "0x80000000" },
                    &neg,
                );
                self.v("xor.b32", &[raw, &mask])
            }
            _ => unreachable!("match_radix_key filtered unsupported types"),
        }
    }

    fn keep_lo_pred(&mut self, delta: u64, thread_asc: Option<&str>) -> String {
        let bit = self.v("and.b32", &[&self.thread.clone(), &delta.to_string()]);
        let low_lane = self.p("setp.eq.u32", &[&bit, "0"]);
        match thread_asc {
            None => low_lane,
            Some(asc) => {
                let ne = self.p("xor.pred", &[&low_lane, asc]);
                self.p("not.pred", &[&ne])
            }
        }
    }

    /// Warp butterfly shuffle of a packed `(key, orig_idx)` register (`Bank::B32` or `Bank::B64`).
    fn shuffle_packed(&mut self, wide: bool, val: &str, delta: u64) -> String {
        let delta = delta.to_string();
        if !wide {
            return self.v("shfl.sync.bfly.b32", &[val, &delta, "31", "0xffffffff"]);
        }
        let lo = self.v("cvt.u32.u64", &[val]);
        let hi64 = self.body.out.op(Bank::B64, "shr.u64", &[val, "32"]);
        let hi = self.v("cvt.u32.u64", &[&hi64]);
        let plo = self.v("shfl.sync.bfly.b32", &[&lo, &delta, "31", "0xffffffff"]);
        let phi = self.v("shfl.sync.bfly.b32", &[&hi, &delta, "31", "0xffffffff"]);
        let plo64 = self.body.out.op(Bank::B64, "cvt.u64.u32", &[&plo]);
        let phi64 = self.body.out.op(Bank::B64, "cvt.u64.u32", &[&phi]);
        let phi64 = self.body.out.op(Bank::B64, "shl.b64", &[&phi64, "32"]);
        self.body.out.op(Bank::B64, "or.b64", &[&plo64, &phi64])
    }

    fn min_max_packed(&mut self, wide: bool, a: &str, b: &str) -> (String, String) {
        if !wide {
            (self.v("min.u32", &[a, b]), self.v("max.u32", &[a, b]))
        } else {
            (
                self.body.out.op(Bank::B64, "min.u64", &[a, b]),
                self.body.out.op(Bank::B64, "max.u64", &[a, b]),
            )
        }
    }

    fn select_packed(&mut self, wide: bool, yes: &str, no: &str, pred: &str) -> String {
        if !wide {
            self.select(yes, no, pred)
        } else {
            self.body.out.op(Bank::B64, "selp.b64", &[yes, no, pred])
        }
    }

    /// Stable, 100% data-oblivious CTA bitonic sort for one run per block.
    /// Packs `(radix_key, orig_idx)` into one `u32` (for `<= 16`-bit keys) or `u64` (for `32`-bit
    /// keys), sorts purely in registers and warp shuffles up to 512 elements (0 barriers), runs
    /// fixed-address cross-warp exchanges only for `j >= 32 * steps`, and gathers original payload
    /// tensors once at final coalesced global writeout.
    fn bitonic_sorted(&mut self, runs: u64, rk: RadixKey) -> u64 {
        let Pass { to, keep, .. } = self.sort.pass;
        let wide = rk.is_packed_64();
        let packed_bytes = rk.packed_bytes();
        let packed_as = if wide { "b64" } else { "b32" };
        let packed_bank = if wide { Bank::B64 } else { Bank::B32 };
        let n = to.max(self.threads);
        let steps = n / self.threads;
        let second_off = (self.tile * self.sort.bytes()).next_multiple_of(8);
        let first_half = self.v("mov.u32", &[SHARED]);
        let second_half = self.v("add.u32", &[&first_half, &second_off.to_string()]);
        let block = self.index(&self.block.clone());
        let run = self.run(&block);

        // Coalesced global -> SMEM load of `run` into `first_half[0..to]`, clamping OOB lanes.
        let load_steps = to.div_ceil(self.threads);
        let mut load_elements = Vec::with_capacity(load_steps as usize);
        for nth in 0..load_steps {
            let after = nth * self.threads;
            let at = self.v("add.u32", &[&self.thread.clone(), &after.to_string()]);
            let buf = self.somewhere(&run.first, &at);
            load_elements.push(Moved {
                inside: (at, run.count.clone()),
                buffer: (buf, 0),
                shared: (self.thread.clone(), after),
            });
        }
        self.bring(&first_half, &load_elements);
        self.barrier();

        let thread = self.thread.clone();
        let last = self.v("sub.u32", &[&run.count, "1"]);
        let own_base = self.v("mul.lo.u32", &[&thread, &steps.to_string()]);

        // Pack `(radix_key << 16) | orig_idx` into `steps` private registers; OOB slots get `!0`
        // (strictly greater than every valid entry since `orig_idx < count <= n < 0xffff`).
        let sentinel = if wide { "0xffffffffffffffff" } else { "0xffffffff" };
        let mut regs: Vec<String> = Vec::with_capacity(steps as usize);
        for i in 0..steps {
            let idx = if i == 0 { own_base.clone() } else { self.v("add.u32", &[&own_base, &i.to_string()]) };
            let valid = self.p("setp.lt.u32", &[&idx, &run.count]);
            let safe = self.v("min.u32", &[&idx, &last]);
            let from = self.shared(&first_half, &safe, rk.tensor, 0);
            let raw = self.load(&from, rk.tensor);
            let key = self.radix_key(rk, &raw);
            let packed = if !wide {
                let hi = self.v("shl.b32", &[&key, "16"]);
                let val = self.v("or.b32", &[&hi, &idx]);
                self.select(&val, sentinel, &valid)
            } else {
                let k64 = self.body.out.op(Bank::B64, "cvt.u64.u32", &[&key]);
                let hi = self.body.out.op(Bank::B64, "shl.b64", &[&k64, "16"]);
                let i64 = self.body.out.op(Bank::B64, "cvt.u64.u32", &[&idx]);
                let val = self.body.out.op(Bank::B64, "or.b64", &[&hi, &i64]);
                self.select_packed(true, &val, sentinel, &valid)
            };
            regs.push(packed);
        }

        // Bitonic sorting network over `n` elements (`k = 2, 4, ..., n`; `j = k/2, ..., 1`).
        let own_smem_addr = self.v("mad.lo.u32", &[&own_base, &packed_bytes.to_string(), &second_half]);
        let mut k = 2u64;
        while k <= n {
            // Direction for all elements owned by this thread when `steps <= k < n`.
            let thread_asc = if k >= steps && k < n {
                let bit = self.v("and.b32", &[&thread, &(k / steps).to_string()]);
                Some(self.p("setp.eq.u32", &[&bit, "0"]))
            } else {
                None
            };
            let mut j = k / 2;
            while j >= 1 {
                if j < steps {
                    // Case 1: purely register-local compare-exchange (`reg[i]` vs `reg[i ^ j]`).
                    for i in 0..steps as usize {
                        if (i as u64 & j) != 0 {
                            continue;
                        }
                        let mate = i ^ j as usize;
                        let (lo, hi) = self.min_max_packed(wide, &regs[i], &regs[mate]);
                        if let Some(asc) = &thread_asc {
                            regs[i] = self.select_packed(wide, &lo, &hi, asc);
                            regs[mate] = self.select_packed(wide, &hi, &lo, asc);
                        } else {
                            let const_asc = k == n || (i as u64 & k) == 0;
                            if const_asc {
                                regs[i] = lo;
                                regs[mate] = hi;
                            } else {
                                regs[i] = hi;
                                regs[mate] = lo;
                            }
                        }
                    }
                } else if j < 32 * steps {
                    // Case 2: intra-warp compare-exchange via `shfl.sync.bfly.b32` (0 SMEM, 0 barriers).
                    let delta = j / steps;
                    let keep_lo = self.keep_lo_pred(delta, thread_asc.as_deref());
                    for reg in &mut regs {
                        let peer = self.shuffle_packed(wide, reg, delta);
                        let (lo, hi) = self.min_max_packed(wide, reg, &peer);
                        *reg = self.select_packed(wide, &lo, &hi, &keep_lo);
                    }
                } else {
                    // Case 3: cross-warp exchange at fixed, data-oblivious SMEM addresses.
                    let delta = j / steps;
                    let partner_thread = self.v("xor.b32", &[&thread, &delta.to_string()]);
                    let partner_base = self.v("mul.lo.u32", &[&partner_thread, &steps.to_string()]);
                    let partner_addr = self.v("mad.lo.u32", &[&partner_base, &packed_bytes.to_string(), &second_half]);
                    for (i, reg) in regs.iter().enumerate() {
                        let to = place(&own_smem_addr, (i as u64 * packed_bytes) as i64);
                        self.put(format!("st.shared.{packed_as} {to}, {reg};"));
                    }
                    self.barrier();
                    let keep_lo = self.keep_lo_pred(delta, thread_asc.as_deref());
                    for (i, reg) in regs.iter_mut().enumerate() {
                        let from = place(&partner_addr, (i as u64 * packed_bytes) as i64);
                        let peer = self.body.out.op(packed_bank, &format!("ld.shared.{packed_as}"), &[&from]);
                        let (lo, hi) = self.min_max_packed(wide, reg, &peer);
                        *reg = self.select_packed(wide, &lo, &hi, &keep_lo);
                    }
                    self.barrier();
                }
                j /= 2;
            }
            k *= 2;
        }

        // Write sorted `orig_idx` (`u16` zero-extended to `u32`, packed in low 16 bits of `regs`)
        // to `second_half` for unit-stride coalesced global writeout across all payload tensors.
        let own_idx_addr = self.v("mad.lo.u32", &[&own_base, "4", &second_half]);
        for (i, reg) in regs.iter().enumerate() {
            let orig = if !wide {
                self.v("and.b32", &[reg, "0xffff"])
            } else {
                let lo = self.v("cvt.u32.u64", &[reg]);
                self.v("and.b32", &[&lo, "0xffff"])
            };
            let to = place(&own_idx_addr, (i as u64 * 4) as i64);
            self.put(format!("st.shared.u32 {to}, {orig};"));
        }
        self.barrier();

        let kept = self.v("min.u32", &[&run.count, &keep.to_string()]);
        let store_steps = keep.div_ceil(self.threads);
        let own_t = self.index(&thread);
        let out_first = self.body.index_op("add", &[&run.to, &own_t]);
        let read_idx_base = self.v("mad.lo.u32", &[&thread, "4", &second_half]);
        for nth in 0..store_steps {
            let after = nth * self.threads;
            let at = self.v("add.u32", &[&thread, &after.to_string()]);
            let next = self.body.out.label();
            let outside = self.p("setp.ge.u32", &[&at, &kept]);
            self.put(format!("@{outside} bra {next};"));
            let idx_from = place(&read_idx_base, (after * 4) as i64);
            let orig = self.v("ld.shared.u32", &[&idx_from]);
            let orig_safe = self.v("min.u32", &[&orig, &last]);
            for tensor in 0..self.sort.of.len() {
                let (ty, base) = (self.sort.of[tensor], self.body.outputs[tensor].clone());
                let from = self.shared(&first_half, &orig_safe, tensor, 0);
                let element = self.load(&from, tensor);
                let to = self.body.element_address(&base, &out_first, ty.bytes());
                let to = place(&to, (after * ty.bytes()) as i64);
                self.put(format!("st.global.{} {to}, {element};", moved_as(ty)));
            }
            self.put(format!("{next}:"));
        }
        runs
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
        self.put(format!("{again}:"));
        let at = self.own(&first);
        let both = self.v("shl.b32", &[&width, "1"]);
        let below = self.v("sub.u32", &[&both, "1"]);
        let above = self.v("not.b32", &[&below]);
        // The first passes have several pairs of runs for a thread.
        let (next_pair, done) = (self.body.out.label(), self.body.out.label());
        self.put(format!("{next_pair}:"));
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
        self.put(format!("@{nothing} bra {done};"));
        let middle = self.v("add.u32", &[&start, &width]);
        let [middle, end] = [&middle, &next].map(|at| self.v("min.u32", &[at, &end]));
        self.merge([&halves[0], &halves[1]], [&start, &middle, &end], (&at, &stop), &width)?;
        self.put(format!("{done}:"));
        if 2 * from < OWN {
            self.set(&at, &bound);
            let more = self.p("setp.lt.u32", &[&at, &own_end]);
            self.put(format!("@{more} bra {next_pair};"));
        }
        self.barrier();
        let old = self.own(&halves[0]);
        self.set(&halves[0], &halves[1]);
        self.set(&halves[1], &old);
        if 2 * from < to {
            self.set(&width, &both);
            let more = self.p("setp.lt.u32", &[&width, &to.to_string()]);
            self.put(format!("@{more} bra {again};"));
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
        self.put(format!("@{is_start} bra {found};"));
        self.put(format!("{again}:"));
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
            self.put(format!("@{more} bra {again};"));
        }
        self.put(format!("{found}:"));

        let one = self.v("add.u32", &[start, &low]);
        let two = self.v("sub.u32", &[&top, &low]);
        let heads = [&one, &two].map(|at| {
            let at = self.v("min.u32", &[at, &last]);
            self.heads(from, &at)
        });
        let again = self.body.out.label();
        self.put(format!("{again}:"));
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
        self.put(format!("@{more} bra {again};"));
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
        self.put(format!("@{others} bra {found};"));
        let is_start = self.p("setp.lt.u32", &[&self.thread.clone(), &PLACES.to_string()]);
        let at = self.select_index(&start, &stop, &is_start);
        let low = self.cut([&first, &second], [&one, &two], &at, &is_start)?;
        let bits = if self.body.wide { "b64" } else { "b32" };
        for (lane, to) in [0, PLACES].into_iter().zip(&cuts) {
            let is = self.p("setp.eq.u32", &[&self.thread.clone(), &lane.to_string()]);
            self.put(format!("@{is} st.shared.{bits} {to}, {low};"));
        }
        self.put(format!("{found}:"));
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
        self.put(format!("@{nothing} bra {done};"));
        let start = self.own("0");
        // The shorter run of a tile, by which it is found where an element goes, is half of it at most.
        let most = (tile / 2).to_string();
        self.merge([&first_half, &second_half], [&start, &own, &count], (&at, &stop), &most)?;
        self.put(format!("{done}:"));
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
