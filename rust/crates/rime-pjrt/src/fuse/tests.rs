//! Programs compiled for a device compute what their operations are defined as. Kernels are worked out here from the
//! loops they were made of; that their code does the same is tested where it is written.

use std::rc::Rc;

use rime_xla::wire::{ArchSuffix, DeviceTarget};

use super::*;

use crate::Error;
use crate::compile::{Action, Compiled, Step, Target, Until, compile};
use crate::eval;
use crate::exchange::{Exchange, Kind, Peers, Room, together};
use crate::kernel::Plain;
use crate::number::{Number, fused};
use crate::options::Options;
use crate::program::{Along, Body, Function, Param};
use crate::sharding::{Axis, Dim, Sharding};

pub(crate) const B200: DeviceTarget = DeviceTarget {
    sm_major: 10,
    sm_minor: 0,
    arch_suffix: ArchSuffix::Accelerated,
    // Few, so that folds of some thousand elements are split.
    sm_count: 1,
    clock_mhz: 0,
    smem_per_block_optin: 227 * 1024,
    l2_bytes: 0,
    driver_ptx_major: 9,
    driver_ptx_minor: 0,
};

// --- running a compiled program -----------------------------------------------------------------

type Typed = (Element, Number);

fn element(ty: Ty) -> Element {
    use Element::{Bf16, F16, F32, F64, Pred, S8, S16, S32, S64, U8, U16, U32, U64};
    let all = [Pred, S8, S16, S32, S64, U8, U16, U32, U64, F16, Bf16, F32, F64];
    all.into_iter().find(|element| super::ty(*element) == Some(ty)).expect("a type of tensors")
}

/// `val` as tensors hold it.
fn held(element: Element, val: Number) -> Typed {
    let mut bytes = [0; 16];
    val.write(element, &mut bytes);
    (element, Number::read(element, &bytes))
}

/// The operation that a loop's is.
fn own(op: loops::Binary) -> Binary {
    const BINARY: [Binary; 15] = [
        Binary::Add, Binary::And, Binary::Atan2, Binary::Divide, Binary::Maximum, Binary::Minimum, Binary::Multiply,
        Binary::Or, Binary::Power, Binary::Remainder, Binary::ShiftLeft, Binary::ShiftRightArithmetic,
        Binary::ShiftRightLogical, Binary::Subtract, Binary::Xor,
    ];
    BINARY.into_iter().find(|own| binary(*own) == Some(op)).expect("an operation")
}

struct Turn<'a> {
    part: &'a Part,
    loops: &'a Loops,
    inputs: &'a [Vec<u8>],
    counters: Vec<u64>,
    held: Vec<Typed>,
}

impl Turn<'_> {
    fn at(&self, index: &Index) -> usize {
        let start = |node: usize| self.node(node).1.int();
        usize::try_from(index.value(&self.counters, &start)).expect("an index that is not below zero")
    }

    fn node(&self, nth: usize) -> Typed {
        const UNARY: [Unary; 23] = [
            Unary::Abs, Unary::Cbrt, Unary::Ceil, Unary::Cosine, Unary::Exp, Unary::ExpMinusOne, Unary::Floor,
            Unary::IsFinite, Unary::LeadingZeros, Unary::Log, Unary::LogPlusOne, Unary::Logistic, Unary::Negate,
            Unary::Not, Unary::Popcnt, Unary::RoundAwayFromZero, Unary::RoundEven, Unary::Rsqrt, Unary::Sign,
            Unary::Sine, Unary::Sqrt, Unary::Tan, Unary::Tanh,
        ];
        const COMPARE: [Compare; 6] =
            [Compare::Eq, Compare::Ne, Compare::Ge, Compare::Gt, Compare::Le, Compare::Lt];
        match &self.part.nodes[nth] {
            loops::Node::Const(ty, bits) => (element(*ty), Number::read(element(*ty), &bits.to_le_bytes())),
            loops::Node::Count(at) => (Element::S64, Number::Int(self.at(at) as i64)),
            loops::Node::Start { of, most } => {
                let (of, val) = self.node(*of);
                (Element::U64, Number::Int(val.integer(of).clamp(0, i128::from(*most)) as i64))
            }
            loops::Node::Load { input, at } => {
                let of = element(self.loops.inputs[*input].ty);
                (of, Number::read(of, &self.inputs[*input][self.at(at) * of.bytes()..]))
            }
            loops::Node::Held(nth) => self.held[*nth],
            loops::Node::Unary(op, a) => {
                let own = UNARY.into_iter().find(|own| unary(*own) == Some(*op)).expect("an operation");
                let (of, a) = self.node(*a);
                held(if own == Unary::IsFinite { Element::Pred } else { of }, eval::unary(own, of, a))
            }
            loops::Node::Binary(op, a, b) => {
                let ((of, a), (_, b)) = (self.node(*a), self.node(*b));
                held(of, eval::binary(own(*op), of, a, b))
            }
            loops::Node::Compare(op, a, b) => {
                let own = COMPARE.into_iter().find(|own| compare(*own) == *op).expect("an operation");
                let ((of, a), (_, b)) = (self.node(*a), self.node(*b));
                (Element::Pred, Number::Int(eval::compare(own, of, a, b).into()))
            }
            loops::Node::Select(p, a, b) => self.node(if self.node(*p).1.int() != 0 { *a } else { *b }),
            loops::Node::Fma(a, b, c) => {
                let of = self.node(*a).0;
                held(of, fused(of, [a, b, c].map(|node| self.node(*node).1)))
            }
            loops::Node::Convert(ty, a) => {
                let (of, a) = self.node(*a);
                held(element(*ty), a.convert(of, element(*ty)))
            }
            loops::Node::Bitcast(ty, a) => (element(*ty), Number::read(element(*ty), &self.bits(*a))),
        }
    }

    /// The bits of a number, which are those it was loaded with where it is only moved, as in a kernel.
    fn bits(&self, nth: usize) -> [u8; 8] {
        let mut bytes = [0; 8];
        match &self.part.nodes[nth] {
            loops::Node::Const(_, bits) => bytes = bits.to_le_bytes(),
            loops::Node::Load { input, at } => {
                let size = self.loops.inputs[*input].ty.bytes() as usize;
                bytes[..size].copy_from_slice(&self.inputs[*input][self.at(at) * size..][..size]);
            }
            loops::Node::Select(p, a, b) => return self.bits(if self.node(*p).1.int() != 0 { *a } else { *b }),
            loops::Node::Bitcast(_, a) => return self.bits(*a),
            _ => {
                let (of, val) = self.node(nth);
                val.write(of, &mut bytes);
            }
        }
        bytes
    }
}

fn launch(loops: &Loops, inputs: &[Vec<u8>], outputs: &mut [Vec<u8>]) {
    for part in &loops.parts {
        eval::indices(&part.dims, |at| {
            let counters = at.to_vec();
            let mut turn = Turn { part, loops, inputs, counters, held: Vec::new() };
            if let Some(Fold { dims, inits, next }) = &part.fold {
                turn.held = inits.iter().map(|init| turn.node(*init)).collect();
                eval::indices(dims, |over| {
                    turn.counters.truncate(at.len());
                    turn.counters.extend(over);
                    turn.held = next.iter().map(|next| turn.node(*next)).collect();
                });
            }
            for Store { output, at, of, when, by } in &part.stores {
                if when.is_some_and(|when| turn.node(when).1.int() == 0) {
                    continue;
                }
                let element = element(loops.outputs[*output].ty);
                let place = &mut outputs[*output][turn.at(at) * element.bytes()..][..element.bytes()];
                match by {
                    None => place.copy_from_slice(&turn.bits(*of)[..element.bytes()]),
                    Some(by) => {
                        let (old, new) = (Number::read(element, place), turn.node(*of).1);
                        eval::binary(own(*by), element, old, new).write(element, place);
                    }
                }
            }
        });
    }
}

/// What a pass of a sort leaves of `inputs`, whose runs have to be in order already.
fn sorted(sort: &Sort, inputs: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let sizes: Vec<usize> = sort.of.iter().map(|ty| ty.bytes() as usize).collect();
    let element = |tensor: usize, at: usize| &inputs[tensor][at * sizes[tensor]..][..sizes[tensor]];
    let part = &sort.before.parts[0];
    let before = |a: usize, b: usize| {
        let pairs: Vec<Vec<u8>> = (0..sizes.len()).flat_map(|nth| [element(nth, a).to_vec(), element(nth, b).to_vec()]).collect();
        let turn = Turn { part, loops: &sort.before, inputs: &pairs, counters: Vec::new(), held: Vec::new() };
        turn.node(part.stores[0].of).1.int() != 0
    };
    let mut outputs = vec![Vec::new(); sizes.len()];
    let all: Vec<usize> = (0..(sort.lines * sort.length) as usize).collect();
    for run in all.chunks_exact(sort.length as usize).flat_map(|line| line.chunks(sort.pass.to as usize)) {
        let in_order = |run: &[usize]| run.is_sorted_by(|a, b| !before(*b, *a));
        assert!(run.chunks(sort.pass.from as usize).all(in_order), "{:?} of what is in no order", sort.pass);
        let mut run = run.to_vec();
        run.sort_by(|a, b| before(*b, *a).cmp(&before(*a, *b)));
        for at in run.into_iter().take(sort.pass.keep as usize) {
            outputs.iter_mut().enumerate().for_each(|(tensor, bytes)| bytes.extend(element(tensor, at)));
        }
    }
    outputs
}

/// What a device gets of `mine` by an exchange of rows of elements.
fn exchange(what: &Exchange, element: Element, mine: &[u8], size: usize, peer: &dyn Peers) -> Result<Vec<u8>, Error> {
    let group = what.group(peer.own());
    // One alone does without a network, as on a device.
    if group.len() == 1 && what.givers(group) != [None] {
        return Ok(mine.to_vec());
    }
    let place = group.iter().position(|device| *device == peer.own()).expect("a group of its own");
    let all = peer.gather(group, mine.to_vec())?;
    let part = |whole: &[u8]| whole[place * whole.len() / group.len()..][..whole.len() / group.len()].to_vec();
    let reduced = |by: Binary| {
        let mut sum = all[0].to_vec();
        for one in &all[1..] {
            for (sum, one) in sum.chunks_exact_mut(element.bytes()).zip(one.chunks_exact(element.bytes())) {
                eval::binary(by, element, Number::read(element, sum), Number::read(element, one)).write(element, sum);
            }
        }
        sum
    };
    let found = match &what.kind {
        Kind::AllReduce(by) => reduced(*by),
        Kind::AllGather { .. } => all.iter().flat_map(|bytes| bytes.to_vec()).collect(),
        Kind::ReduceScatter { by, .. } => part(&reduced(*by)),
        Kind::AllToAll { .. } => all.iter().flat_map(|bytes| part(bytes)).collect(),
        Kind::Permute(_) => what.givers(group)[place].map_or_else(|| vec![0; size], |giver| all[giver].to_vec()),
    };
    assert_eq!(found.len(), size, "{what:?}");
    Ok(found)
}

fn steps(compiled: &Compiled, steps_: &[Step], memory: &mut [Vec<u8>], peer: &dyn Peers) -> Result<(), Error> {
    let program = &compiled.program;
    for Step { action, reads, writes } in steps_ {
        let ins: Vec<Vec<u8>> = reads.iter().map(|tensor| memory[*tensor].clone()).collect();
        match action {
            Action::Define(node) => {
                let results = eval::node(program, node, ins.into_iter().map(Rc::new).collect(), peer)?;
                writes.iter().zip(results).for_each(|(to, bytes)| memory[*to].clone_from(&bytes));
            }
            Action::Copy => {
                assert_eq!(memory[writes[0]].len(), ins[0].len());
                memory[writes[0]].clone_from(&ins[0]);
            }
            Action::Zero => memory[writes[0]].fill(0),
            Action::Exchange(what, elements) => {
                let given = |tensor: &usize| compiled.inputs.contains(tensor) || compiled.outputs.contains(tensor);
                assert!(!reads.iter().chain(writes).any(given), "an exchange of what the caller gives");
                for ((element, mine), to) in elements.iter().zip(&ins).zip(writes) {
                    memory[*to] = exchange(what, *element, mine, memory[*to].len(), peer)?;
                }
            }
            Action::Launch(kernel) => {
                let loops = match kernel.plain.as_ref().expect("a kernel for the program alone") {
                    Plain::Loops(loops) => loops,
                    Plain::Sort(sort) => {
                        writes.iter().zip(sorted(sort, &ins)).for_each(|(to, bytes)| memory[*to] = bytes);
                        continue;
                    }
                };
                for (nth, from) in reads.iter().enumerate() {
                    let to = writes.iter().position(|to| to == from);
                    assert!(to.is_none_or(|to| loops.in_place.contains(&(to, nth))), "a kernel writes what it reads");
                }
                assert!(loops.in_place.iter().all(|(to, from)| writes[*to] == reads[*from]));
                let mut outs: Vec<Vec<u8>> = writes.iter().map(|tensor| memory[*tensor].clone()).collect();
                launch(loops, &ins, &mut outs);
                writes.iter().zip(outs).for_each(|(to, bytes)| memory[*to] = bytes);
            }
            Action::Loop { until, own, steps: turn } => {
                let mut taken = 0;
                loop {
                    let goes_on = match until {
                        Until::Count(count) => taken < *count,
                        Until::Zero(flag) => memory[*flag].iter().any(|byte| *byte != 0),
                    };
                    if !goes_on {
                        break;
                    }
                    own.iter().for_each(|tensor| memory[*tensor].fill(0xa5));
                    steps(compiled, turn, memory, peer)?;
                    taken += 1;
                }
            }
        }
    }
    Ok(())
}

/// The bytes of some tensors on each device.
pub(crate) type Held = Vec<Vec<Vec<u8>>>;

/// The results of each device for the arguments of each.
pub(crate) fn run(compiled: &Compiled, inputs: &Held) -> Held {
    let ended = Room::run(inputs.iter().collect(), |peer, inputs| {
        let mut memory = Vec::with_capacity(compiled.tensors.len());
        for tensor in &compiled.tensors {
            memory.push(tensor.content(peer.own())?.unwrap_or_else(|| vec![0xa5; tensor.shape.bytes()]));
        }
        compiled.inputs.iter().zip(inputs).for_each(|(tensor, bytes)| memory[*tensor].clone_from(bytes));
        steps(compiled, &compiled.steps, &mut memory, &peer)?;
        Ok(compiled.outputs.iter().map(|tensor| memory[*tensor].clone()).collect())
    });
    ended.expect("results")
}

/// `program` for a device, and the results of each there and by definition, for arguments that `random` makes.
fn both(program: &Program, random: &mut Random) -> (Compiled, Held, Held) {
    let options = Options { partitions: program.partitions, ..Options::default() };
    let on = Target { device: Some(B200), devices: vec![0], ..Target::default() };
    let device = compile(program.clone(), &options, &on).unwrap_or_else(|why| panic!("{why}\n{program:#?}"));
    let defined = compile(program.clone(), &options, &Target::default()).expect("a program");
    let given = |_| device.inputs.iter().map(|tensor| random.tensor(&device.tensors[*tensor].shape)).collect();
    let inputs: Held = (0..program.partitions).map(given).collect();
    let (found, want) = (run(&device, &inputs), run(&defined, &inputs));
    assert_eq!((&device.results, &device.splits), (&defined.results, &defined.splits));
    (device, found, want)
}

// --- making programs ----------------------------------------------------------------------------

pub(crate) struct Random(pub(crate) u64);

impl Random {
    /// A number below `limit`.
    pub(crate) fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % limit
    }

    pub(crate) fn one<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())]
    }

    pub(crate) fn tensor(&mut self, shape: &Shape) -> Vec<u8> {
        let mut bytes = vec![0; shape.bytes()];
        for bytes in bytes.chunks_exact_mut(shape.element.bytes()) {
            let val = self.below(17) as i64 - 8;
            let val = if shape.element.is_integer() { Number::Int(val) } else { Number::Float(val as f64 / 4.0) };
            val.write(shape.element, bytes);
        }
        bytes
    }
}

pub(crate) struct Maker {
    pub(crate) program: Program,
    pub(crate) random: Random,
    /// The groups that devices may exchange tensors in where operations are added now, each a part of one of these:
    /// those of another group may not be there. None where a program is for one device.
    scope: Vec<Vec<u32>>,
}

/// Some ways to part four devices into groups.
const GROUPS: [&[&[u32]]; 4] = [&[&[0, 1], &[2, 3]], &[&[2, 0], &[1, 3]], &[&[3, 0, 2, 1]], &[&[0], &[1], &[2], &[3]]];

/// Whether all of `group` are in one of `scope`.
fn is_inside(group: &[u32], scope: &[Vec<u32>]) -> bool {
    scope.iter().any(|scope| group.iter().all(|device| scope.contains(device)))
}

/// The axes of the four devices of programs that have several, two by two.
const X: Axis = Axis { stride: 2, size: 2 };
const Y: Axis = Axis { stride: 1, size: 2 };

/// A sharding over them of a tensor that has dimension `dim` of `rank` split over `axes`.
fn split_along(rank: usize, dim: usize, axes: &[Axis]) -> Sharding {
    let mut dims = vec![Dim::default(); rank];
    if let Some(dim) = dims.get_mut(dim) {
        dim.axes = axes.to_vec();
    }
    Sharding { devices: vec![0, 1, 3, 2], dims, replicated: Vec::new() }
}

impl Maker {
    pub(crate) fn new(seed: u64) -> Self {
        let main = Function { name: "main".into(), body: 0, params: Vec::new(), results: Vec::new() };
        let program = Program {
            name: "made".into(),
            values: Vec::new(),
            functions: vec![main],
            main: 0,
            bodies: vec![Body::default()],
            replicas: 1,
            partitions: 1,
        };
        Self { program, random: Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1), scope: Vec::new() }
    }

    pub(crate) fn value(&mut self, element: Element, dims: &[u64]) -> Value {
        self.program.values.push(Shape { element, dims: dims.to_vec() });
        self.program.values.len() - 1
    }

    pub(crate) fn param(&mut self, element: Element, dims: &[u64]) -> Value {
        let value = self.value(element, dims);
        self.program.bodies[0].args.push(value);
        self.program.functions[0].params.push(Param::default());
        value
    }

    pub(crate) fn body(&mut self, args: &[Value]) -> usize {
        let args = args.iter().map(|arg| self.like(*arg)).collect();
        self.program.bodies.push(Body { args, ..Body::default() });
        self.program.bodies.len() - 1
    }

    pub(crate) fn like(&mut self, value: Value) -> Value {
        let Shape { element, dims } = self.shape(value);
        self.value(element, &dims)
    }

    pub(crate) fn shape(&self, value: Value) -> Shape {
        self.program.values[value].clone()
    }

    pub(crate) fn op(&mut self, body: usize, op: Op, operands: &[Value], (element, dims): (Element, &[u64])) -> Value {
        let result = self.value(element, dims);
        self.node(body, op, operands, vec![result]);
        result
    }

    pub(crate) fn node(&mut self, body: usize, op: Op, operands: &[Value], results: Vec<Value>) {
        let node = Node { op, operands: operands.to_vec(), results, captures: Vec::new() };
        self.program.bodies[body].nodes.push(node);
    }

    pub(crate) fn splat(&mut self, body: usize, element: Element, dims: &[u64], val: i64) -> Value {
        let mut bytes = vec![0; element.bytes()];
        Number::Int(val).write(element, &mut bytes);
        self.op(body, Op::Constant(Literal { bytes, splat: true }), &[], (element, dims))
    }

    pub(crate) fn returns(&mut self, results: &[Value]) -> Program {
        self.program.bodies[0].results = results.to_vec();
        self.program.functions[0].results = vec![None; results.len()];
        self.program.clone().checked().expect("a program that fits together")
    }

    /// A body that combines two scalars by `op`.
    fn combine(&mut self, element: Element, op: Binary) -> usize {
        let scalar = self.value(element, &[]);
        let body = self.body(&[scalar, scalar]);
        let args = self.program.bodies[body].args.clone();
        let result = self.op(body, Op::Binary(op), &args, (element, &[]));
        self.program.bodies[body].results = vec![result];
        body
    }

    pub(crate) fn reduce(&mut self, body: usize, of: Value, dims: &[usize], op: Binary, init: i64) -> Value {
        let shape = self.shape(of);
        let combine = self.combine(shape.element, op);
        let init = self.splat(body, shape.element, &[], init);
        let kept: Vec<u64> = (0..shape.dims.len()).filter(|dim| !dims.contains(dim)).map(|dim| shape.dims[dim]).collect();
        let op = Op::Reduce { dims: dims.to_vec(), body: combine };
        self.op(body, op, &[of, init], (shape.element, &kept))
    }

    /// An integer scalar.
    fn index(&mut self, body: usize, pool: &[Value]) -> Value {
        let known = |value: &&Value| self.program.values[**value] == Shape { element: Element::S32, dims: Vec::new() };
        let known: Vec<Value> = pool.iter().filter(known).copied().collect();
        if known.is_empty() || self.random.below(4) == 0 {
            let val = self.random.below(7) as i64 - 1;
            return self.splat(body, Element::S32, &[], val);
        }
        self.random.one(&known)
    }

    /// Another of `pool` of the shape of `value`, or itself.
    fn another(&mut self, pool: &[Value], value: Value) -> Value {
        let alike: Vec<Value> =
            pool.iter().filter(|other| self.program.values[**other] == self.program.values[value]).copied().collect();
        if alike.is_empty() { value } else { self.random.one(&alike) }
    }

    /// Groups in which devices can meet here.
    fn groups(&mut self) -> Vec<Vec<u32>> {
        let fits = |groups: &&[&[u32]]| groups.iter().all(|group| is_inside(group, &self.scope));
        let groups: Vec<&[&[u32]]> = GROUPS.into_iter().filter(fits).collect();
        self.random.one(&groups).iter().map(|group| group.to_vec()).collect()
    }

    /// An integer by which operations go one way or another: any where devices do not wait for each other, and else one
    /// that is the same for all of a group of `scope`.
    fn way(&mut self, body: usize, pool: &[Value], scope: &[Vec<u32>]) -> Value {
        if scope.is_empty() {
            return self.index(body, pool);
        }
        if self.random.below(3) == 0 {
            // What they agree on when it runs.
            let own = self.index(body, pool);
            let what = Exchange { kind: Kind::AllReduce(Binary::Maximum), groups: scope.to_vec() };
            return self.op(body, Op::Exchange(what), &[own], (Element::S32, &[]));
        }
        let ways: Vec<i32> = scope.iter().map(|_| self.random.below(5) as i32 - 1).collect();
        let group = |device: u32| scope.iter().position(|group| group.contains(&device)).expect("a group");
        let bytes = (0..4).flat_map(|device| ways[group(device)].to_le_bytes()).collect();
        let table = self.op(body, Op::Constant(Literal { bytes, splat: false }), &[], (Element::S32, &[4]));
        let device = self.op(body, Op::PartitionId, &[], (Element::U32, &[]));
        let own = self.op(body, Op::DynamicSlice, &[table, device], (Element::S32, &[1]));
        self.op(body, Op::Reshape, &[own], (Element::S32, &[]))
    }

    /// Adds an exchange of one of `pool` between devices.
    fn exchange(&mut self, body: usize, pool: &mut Vec<Value>) {
        let a = self.random.one(pool);
        let Shape { element, mut dims } = self.shape(a);
        let groups = self.groups();
        let count = groups[0].len() as u64;
        let by = if element == Element::Pred {
            self.random.one(&[Binary::And, Binary::Or, Binary::Add])
        } else if element == Element::F32 {
            self.random.one(&[Binary::Maximum, Binary::Minimum])
        } else {
            self.random.one(&[Binary::Add, Binary::Multiply, Binary::Maximum, Binary::Minimum])
        };
        let dim = self.random.below(dims.len().max(1));
        let split = dims.iter().position(|size| size.is_multiple_of(count));
        let (kind, groups) = match (self.random.below(5), split) {
            (0, _) if !dims.is_empty() => {
                dims[dim] *= count;
                (Kind::AllGather { dim }, groups)
            }
            (1, Some(dim)) => {
                dims[dim] /= count;
                (Kind::ReduceScatter { by, dim }, groups)
            }
            (2, Some(split)) => {
                dims[split] /= count;
                dims[dim] *= count;
                (Kind::AllToAll { split, concat: dim }, groups)
            }
            (3, _) => {
                let pairs: [&[(u32, u32)]; 5] =
                    [&[(0, 1), (1, 2), (2, 3), (3, 0)], &[(3, 1), (2, 2)], &[(0, 1), (3, 2)], &[(2, 0), (0, 2)], &[]];
                let fits = |pairs: &&[(u32, u32)]| pairs.iter().all(|(from, to)| is_inside(&[*from, *to], &self.scope));
                let pairs: Vec<&[(u32, u32)]> = pairs.into_iter().filter(fits).collect();
                let pairs = self.random.one(&pairs).to_vec();
                let joined: Vec<[u32; 2]> = pairs.iter().map(|(from, to)| [*from, *to]).collect();
                (Kind::Permute(pairs), together(4, joined.iter().map(|pair| &pair[..])))
            }
            _ => {
                let b = self.random.one(pool);
                let same = self.shape(b).element == element;
                let operands = if same { vec![a, b] } else { vec![a, a] };
                let results: Vec<Value> = operands.iter().map(|value| self.like(*value)).collect();
                let op = Op::Exchange(Exchange { kind: Kind::AllReduce(by), groups });
                self.node(body, op, &operands, results.clone());
                pool.extend(results);
                return;
            }
        };
        let found = self.op(body, Op::Exchange(Exchange { kind, groups }), &[a], (element, &dims));
        if self.shape(found).count() <= 600 {
            pool.push(found);
        }
    }

    /// Adds an operation on some of `pool` to `body`, and its result to `pool`. `depth` bodies may still be nested.
    pub(crate) fn add(&mut self, body: usize, pool: &mut Vec<Value>, depth: usize) {
        if !self.scope.is_empty() && self.random.below(4) == 0 {
            return self.exchange(body, pool);
        }
        let a = self.random.one(pool);
        let Shape { element, dims } = self.shape(a);
        let (rank, number) = (dims.len(), element != Element::Pred);
        let calculates = element.is_integer();
        let dim = self.random.below(rank.max(1));
        let own = (element, &dims[..]);
        let found = match self.random.below(30) {
            0 if number => {
                let op = self.random.one(&[Unary::Negate, Unary::Abs]);
                let op = if element == Element::U8 { Unary::Not } else { op };
                self.op(body, Op::Unary(op), &[a], own)
            }
            1..=4 => {
                let b = self.another(pool, a);
                let op = if calculates {
                    self.random.one(&[Binary::Add, Binary::Subtract, Binary::Multiply, Binary::Maximum, Binary::Xor])
                } else if number {
                    self.random.one(&[Binary::Maximum, Binary::Minimum])
                } else {
                    self.random.one(&[Binary::And, Binary::Or, Binary::Xor])
                };
                self.op(body, Op::Binary(op), &[a, b], own)
            }
            5 | 6 => {
                let (b, c) = (self.another(pool, a), self.another(pool, a));
                let op = self.random.one(&[Compare::Lt, Compare::Eq, Compare::Ge]);
                let pred = self.op(body, Op::Compare(op), &[a, b], (Element::Pred, &dims));
                pool.push(pred);
                self.op(body, Op::Select, &[pred, c, b], own)
            }
            7 | 8 if rank < 4 => {
                // One more dimension, and the others as they are, or more of those of 1.
                let mut to = dims.clone();
                to.iter_mut().filter(|size| **size == 1).for_each(|size| *size = 1 + self.random.below(3) as u64);
                to.insert(dim, 1 + self.random.below(4) as u64);
                let dims = (0..=rank).filter(|other| *other != dim).collect();
                self.op(body, Op::Broadcast { dims }, &[a], (element, &to))
            }
            9 | 10 => {
                let count: u64 = dims.iter().product();
                let by = [2, 3, 4, 5, 1][self.random.below(5)];
                let by = if count.is_multiple_of(by) { by } else { 1 };
                let to = [vec![count], vec![by, count / by], vec![count / by, 1, by]][self.random.below(3)].clone();
                self.op(body, Op::Reshape, &[a], (element, &to))
            }
            11 if rank > 1 => {
                let mut order: Vec<usize> = (0..rank).collect();
                order.rotate_left(1 + self.random.below(rank - 1));
                order.swap(0, dim);
                let to: Vec<u64> = order.iter().map(|dim| dims[*dim]).collect();
                self.op(body, Op::Transpose { dims: order }, &[a], (element, &to))
            }
            12 if rank > 0 => {
                let (mut start, mut stride, mut to) = (vec![0; rank], vec![1; rank], dims.clone());
                start[dim] = self.random.below(dims[dim] as usize) as u64;
                stride[dim] = 1 + self.random.below(3) as u64;
                to[dim] = (dims[dim] - start[dim]).div_ceil(stride[dim]);
                self.op(body, Op::Slice { start, stride }, &[a], (element, &to))
            }
            13 | 14 if rank > 0 => {
                let (b, mut to) = (self.another(pool, a), dims.clone());
                to[dim] *= 3;
                self.op(body, Op::Concatenate { dim }, &[a, b, a], (element, &to))
            }
            15 | 16 if rank > 0 => {
                let (mut low, mut interior, mut to) = (vec![0; rank], vec![0; rank], dims.clone());
                low[dim] = self.random.below(4) as i64 - 1;
                interior[dim] = self.random.below(3) as u64;
                let whole = dims[dim] as i64 + (dims[dim] as i64 - 1) * interior[dim] as i64 + low[dim];
                to[dim] = (whole + self.random.below(4) as i64 - 1).max(1) as u64;
                let with = self.splat(body, element, &[], 1);
                self.op(body, Op::Pad { low, interior }, &[a, with], (element, &to))
            }
            17 if rank > 0 => self.op(body, Op::Reverse { dims: vec![dim] }, &[a], own),
            18 | 19 if rank > 0 => {
                let mut size = dims.clone();
                size[dim] = 1 + self.random.below(dims[dim] as usize) as u64;
                let mut starts: Vec<Value> = (0..rank).map(|_| self.index(body, pool)).collect();
                let part = self.op(body, Op::DynamicSlice, &[&[a], &starts[..]].concat(), (element, &size));
                pool.push(part);
                let from = self.another(pool, part);
                starts[dim] = self.index(body, pool);
                self.op(body, Op::DynamicUpdateSlice, &[&[a, from], &starts[..]].concat(), own)
            }
            20 if rank > 0 && number => {
                let some: Vec<usize> = (0..rank).filter(|other| *other == dim || self.random.below(2) == 0).collect();
                let (op, init) = if calculates { (Binary::Add, 0) } else { (Binary::Maximum, -100) };
                self.reduce(body, a, &some, op, init)
            }
            21 if rank > 0 && calculates => {
                let b = self.another(pool, a);
                let batch = if rank > 1 && self.random.below(2) == 0 { vec![(0, 0)] } else { Vec::new() };
                let dot = Dot { batch, contract: vec![(rank - 1, rank - 1)] };
                let (rows, columns) = dot.free(rank, rank);
                let to: Vec<u64> = dot.batch.iter().map(|(dim, _)| dim).chain(&rows).chain(&columns).map(|dim| dims[*dim]).collect();
                self.op(body, Op::Dot(dot), &[a, b], (element, &to))
            }
            22 => {
                let to = self.random.one(&[Element::S32, Element::U8, Element::F32, Element::Pred, Element::S64]);
                self.op(body, Op::Convert, &[a], (to, &dims))
            }
            23 | 29 if depth > 0 => return self.nest(body, pool, depth - 1),
            24 | 25 if rank > 0 => self.gather(body, pool, a, dim),
            26 | 27 if rank > 0 => self.scatter(body, pool, a, dim),
            28 if rank > 0 => self.sort(body, pool, a, dim),
            _ if rank > 0 && number => self.op(body, Op::Iota { dim }, &[], own),
            _ => self.splat(body, element, &dims, 1),
        };
        if self.shape(found).count() <= 600 {
            pool.push(found);
        }
    }

    /// Puts slices into `a` where some integers of `pool` say, inside of it or not: as many of them as a gather of the same
    /// places finds, which is what goes there but for what is added to it.
    fn scatter(&mut self, body: usize, pool: &[Value], a: Value, first: usize) -> Value {
        let Shape { element, dims } = self.shape(a);
        let slices = self.gather(body, pool, a, first);
        let node = self.program.bodies[body].nodes.last().expect("a gather");
        let (Op::Gather(Gather { from, starts }), places) = (node.op.clone(), node.operands[1]) else {
            unreachable!("a gather is last");
        };
        let one = self.splat(body, element, &self.shape(slices).dims, 1);
        let more = if element == Element::Pred { Op::Binary(Binary::Xor) } else { Op::Binary(Binary::Add) };
        let updates = self.like(slices);
        self.node(body, more, &[slices, one], vec![updates]);
        // Some starts are below zero, or too large.
        let Shape { element: of, dims: own } = self.shape(places);
        let by = self.random.below(3) as i64;
        let by = self.splat(body, of, &own, by);
        let moved = self.op(body, Op::Binary(Binary::Subtract), &[places, by], (of, &own));
        let by = match element {
            Element::Pred => self.random.one(&[None, Some(Binary::Or), Some(Binary::And), Some(Binary::Xor)]),
            Element::F32 => self.random.one(&[None, Some(Binary::Add), Some(Binary::Maximum), Some(Binary::Minimum)]),
            _ => self.random.one(&[None, Some(Binary::Add), Some(Binary::Maximum), Some(Binary::Minimum), Some(Binary::Xor)]),
        };
        self.op(body, Op::Scatter(Scatter { to: from, starts, by }), &[a, moved, updates], (element, &dims))
    }

    /// Sorts `a` along `dim`, with where each of its elements was, and takes some from the start of either.
    fn sort(&mut self, body: usize, pool: &mut Vec<Value>, a: Value, dim: usize) -> Value {
        let Shape { element, dims } = self.shape(a);
        let places = self.op(body, Op::Iota { dim }, &[], (Element::S32, &dims));
        let less = self.body(&[]);
        let args = [element, element, Element::S32, Element::S32].map(|element| self.value(element, &[]));
        let op = self.random.one(&[Compare::Lt, Compare::Gt]);
        let op = if element == Element::F32 && self.random.below(2) == 0 { Op::Order(op) } else { Op::Compare(op) };
        let before = self.op(less, op, &args[..2], (Element::Pred, &[]));
        (self.program.bodies[less].args, self.program.bodies[less].results) = (args.to_vec(), vec![before]);
        let sorted = [a, places].map(|value| self.like(value));
        self.node(body, Op::Sort { dim, body: less }, &[a, places], sorted.to_vec());
        let mut first = dims.clone();
        first[dim] = 1 + self.random.below(dims[dim] as usize) as u64;
        if self.random.below(4) == 0 {
            pool.push(sorted[1]);
        }
        let cut = || Op::Slice { start: vec![0; dims.len()], stride: vec![1; dims.len()] };
        pool.push(self.op(body, cut(), &[sorted[1]], (Element::S32, &first)));
        self.op(body, cut(), &[sorted[0]], (element, &first))
    }

    /// Adds slices of `a` that start where some integers of `pool` say, along `first` and dimensions after it.
    fn gather(&mut self, body: usize, pool: &[Value], a: Value, first: usize) -> Value {
        let Shape { element, dims } = self.shape(a);
        let integers = pool.iter().copied().filter(|value| {
            let of = &self.program.values[*value];
            of.element.is_integer() && of.count() <= 60
        });
        let integers: Vec<Value> = integers.collect();
        let places = match integers[..] {
            [] => self.splat(body, Element::S32, &[2, 1], 1),
            _ => self.random.one(&integers),
        };
        let own = self.shape(places).dims;
        // The dimension along which the numbers of a start lie, if there is one.
        let along = own.iter().position(|size| *size <= dims.len() as u64).filter(|_| self.random.below(4) > 0);
        let numbers = along.map_or(1, |dim| own[dim] as usize);
        let mut to = Vec::new();
        let mut starts = Vec::new();
        for (dim, size) in own.iter().enumerate() {
            starts.push((along != Some(dim)).then_some(to.len()));
            to.extend((along != Some(dim)).then_some(*size));
        }
        let outer = to.clone();
        let mut from = Vec::new();
        for (dim, size) in dims.iter().enumerate() {
            let start = Some((dim + dims.len() - first) % dims.len()).filter(|nth| *nth < numbers);
            // Each start may have an element of its own along this one.
            if let (None, Some(at)) = (start, outer.iter().position(|other| other == size)) {
                from.push(Along { start, at: Some(at), size: 1 });
                continue;
            }
            let size = if start.is_some() { 1 + self.random.below(*size as usize) as u64 } else { *size };
            let at = (size > 1 || self.random.below(2) == 0).then_some(to.len());
            to.extend(at.map(|_| size));
            from.push(Along { start, at, size });
        }
        // The result's dimensions in any order.
        let (count, by) = (to.len(), self.random.below(to.len().max(1)));
        to.rotate_right(by);
        starts.iter_mut().flatten().for_each(|dim| *dim = (*dim + by) % count);
        from.iter_mut().filter_map(|along| along.at.as_mut()).for_each(|dim| *dim = (*dim + by) % count);
        self.op(body, Op::Gather(Gather { from, starts }), &[a, places], (element, &to))
    }

    /// Adds a loop or a branch.
    fn nest(&mut self, body: usize, pool: &mut Vec<Value>, depth: usize) {
        // Devices that exchange tensors in it have to go the same way, and others may go another.
        let around = self.scope.clone();
        let scope = if around.is_empty() { Vec::new() } else { self.groups() };
        let state: Vec<Value> = (0..1 + self.random.below(3)).map(|_| self.random.one(pool)).collect();
        if self.random.below(3) == 0 {
            let index = self.way(body, pool, &scope);
            self.scope = scope;
            let bodies: Vec<usize> = (0..1 + self.random.below(3)).map(|_| {
                let branch = self.body(&[]);
                self.fill(branch, pool.clone(), &state, depth);
                branch
            }).collect();
            self.scope = around;
            let results: Vec<Value> = state.iter().map(|value| self.like(*value)).collect();
            self.node(body, Op::Case { bodies }, &[index], results.clone());
            pool.extend(results);
            return;
        }
        let zero = self.splat(body, Element::S32, &[], 0);
        let state = [&[zero], &state[..]].concat();
        let (condition, turn) = (self.body(&state), self.body(&state));
        // A limit that is known, or is not.
        let turns = self.random.one(&[0, 1, 3]);
        let limit = self.splat(condition, Element::S32, &[], turns);
        let limit = match self.random.below(3) {
            0 => {
                let index = self.way(body, pool, &scope);
                self.op(condition, Op::Binary(Binary::Minimum), &[limit, index], (Element::S32, &[]))
            }
            _ => limit,
        };
        let counter = self.program.bodies[condition].args[0];
        let pred = self.op(condition, Op::Compare(Compare::Lt), &[counter, limit], (Element::Pred, &[]));
        self.program.bodies[condition].results = vec![pred];

        let args = self.program.bodies[turn].args.clone();
        let mut inside = pool.clone();
        inside.extend(&args);
        self.scope = scope;
        self.fill(turn, inside, &state[1..], depth);
        self.scope = around;
        let one = self.splat(turn, Element::S32, &[], 1);
        let next = self.op(turn, Op::Binary(Binary::Add), &[args[0], one], (Element::S32, &[]));
        self.program.bodies[turn].results.insert(0, next);
        let results: Vec<Value> = state.iter().map(|value| self.like(*value)).collect();
        self.node(body, Op::While { condition, body: turn }, &state, results.clone());
        pool.extend(results);
    }

    /// Fills `body` with operations on `pool`, and has it return values like `results`.
    fn fill(&mut self, body: usize, mut pool: Vec<Value>, results: &[Value], depth: usize) {
        for _ in 0..1 + self.random.below(6) {
            self.add(body, &mut pool, depth);
        }
        let last = |value: &Value| {
            let alike = pool.iter().rev().filter(|other| self.program.values[**other] == self.program.values[*value]);
            alike.copied().collect::<Vec<_>>()
        };
        let alike: Vec<Vec<Value>> = results.iter().map(last).collect();
        self.program.bodies[body].results =
            alike.iter().map(|alike| alike[self.random.below(alike.len().min(3))]).collect();
    }
}

#[test]
fn programs_compute_the_same_on_a_device_as_by_definition() {
    for seed in 1..=400 {
        let mut maker = Maker::new(seed);
        let mut pool = Vec::new();
        for _ in 0..3 {
            let rank = maker.random.below(4);
            let dims: Vec<u64> = (0..rank).map(|_| [1, 2, 3, 4, 5, 8, 17][maker.random.below(7)]).collect();
            let element = maker.random.one(&[Element::S32, Element::S32, Element::U8, Element::F32]);
            pool.push(maker.param(element, &dims));
        }
        for _ in 0..4 + seed as usize % 20 {
            maker.add(0, &mut pool, 2);
        }
        let count = 1 + maker.random.below(4);
        let mut results: Vec<Value> = (0..count).map(|_| maker.random.one(&pool)).collect();
        results.extend(pool.last());
        // Whichever results can take an argument's memory may.
        for param in 0..3 {
            let bytes = maker.shape(pool[param]).bytes();
            let free = (0..results.len()).find(|nth| {
                let taken = maker.program.functions[0].params.iter().any(|param| param.alias == Some(*nth));
                !taken && maker.shape(results[*nth]).bytes() == bytes
            });
            maker.program.functions[0].params[param].alias = free;
        }
        let program = maker.returns(&results);
        let (device, found, want) = both(&program, &mut maker.random);
        assert_eq!(found, want, "seed {seed}: {program:#?}\n{:#?}", device.steps);
    }
}

/// Each device does its own part of a random program between arguments and results that are split in any way.
#[test]
fn programs_compute_the_same_on_several_devices_as_by_definition() {
    let (mut exchanges, mut looped) = (0, 0);
    for seed in 1..=600 {
        let mut maker = Maker::new(seed);
        maker.program.partitions = 4;
        // How a tensor of the local extents `dims` is split, and its own.
        let split = |maker: &mut Maker, dims: &[u64]| {
            let axes: [&[Axis]; 4] = [&[X], &[Y], &[X, Y], &[Y, X]];
            let mut whole = dims.to_vec();
            if dims.is_empty() || maker.random.below(3) == 0 {
                return (split_along(dims.len(), 0, &[]), whole);
            }
            let (dim, axes) = (maker.random.below(dims.len()), maker.random.one(&axes));
            whole[dim] <<= axes.len();
            (split_along(dims.len(), dim, axes), whole)
        };
        let (mut params, mut inputs, mut local) = (Vec::new(), Vec::new(), Vec::new());
        for nth in 0..3 {
            let rank = maker.random.below(4);
            let dims: Vec<u64> = (0..rank).map(|_| [1, 2, 3, 4, 8, 17][maker.random.below(6)]).collect();
            let element = maker.random.one(&[Element::S32, Element::U8, Element::F32]);
            let (sharding, whole) = split(&mut maker, &dims);
            params.push(maker.param(element, &whole));
            local.push(maker.value(element, &dims));
            // It is said of the argument too, or only of that; or each device has all of it, and takes its part.
            maker.program.functions[0].params[nth].sharding = match maker.random.below(3) {
                0 => Some(sharding.clone()),
                1 => Some(split_along(rank, 0, &[])),
                _ => None,
            };
            inputs.push(sharding);
        }
        let body = maker.body(&local);
        maker.scope = vec![vec![0, 1, 2, 3]];
        let mut pool = maker.program.bodies[body].args.clone();
        let device = maker.op(body, Op::PartitionId, &[], (Element::U32, &[]));
        pool.push(maker.op(body, Op::Convert, &[device], (Element::S32, &[])));
        for _ in 0..4 + seed as usize % 16 {
            maker.add(body, &mut pool, 2);
        }
        let mut results: Vec<Value> = (0..3).map(|_| maker.random.one(&pool)).collect();
        results.extend(pool.last());
        maker.program.bodies[body].results.clone_from(&results);
        let (mut outputs, mut wholes) = (Vec::new(), Vec::new());
        for result in results {
            let shape = maker.shape(result);
            let (sharding, whole) = split(&mut maker, &shape.dims);
            outputs.push(sharding);
            wholes.push(maker.value(shape.element, &whole));
        }
        maker.node(0, Op::Manual { body, inputs, outputs, manual: vec![X, Y] }, &params, wholes.clone());
        for param in 0..3 {
            let bytes = maker.shape(params[param]).bytes();
            let free = wholes.iter().enumerate().find(|(nth, value)| {
                let taken = maker.program.functions[0].params.iter().any(|param| param.alias == Some(*nth));
                !taken && maker.shape(**value).bytes() == bytes
            });
            maker.program.functions[0].params[param].alias = free.map(|(nth, _)| nth);
        }
        let program = maker.returns(&wholes);
        let (compiled, found, want) = both(&program, &mut maker.random);
        assert_eq!(found, want, "seed {seed}: {program:#?}\n{:#?}", compiled.steps);
        let is_exchange = |step: &Step| matches!(step.action, Action::Exchange(..));
        let outside = compiled.steps.iter().filter(|step| is_exchange(step)).count();
        exchanges += outside;
        looped += count(&compiled.steps, &is_exchange) - outside;
    }
    // They are no test if nothing they compute is of use.
    assert!(exchanges > 600 && looped > 40, "{exchanges} {looped}");
}

/// Every pair of floats of a type is in the order of their bits: those with a sign from the last down, then the others from
/// zero up. One type has no sign.
#[test]
fn small_floats_have_their_places() {
    use Element::{F4E2M1FN, F8E3M4, F8E4M3, F8E4M3B11FNUZ, F8E4M3FN, F8E4M3FNUZ, F8E5M2, F8E5M2FNUZ, F8E8M0FNU};
    for element in [F4E2M1FN, F8E3M4, F8E4M3, F8E4M3B11FNUZ, F8E4M3FN, F8E4M3FNUZ, F8E5M2, F8E5M2FNUZ, F8E8M0FNU] {
        let bytes: Vec<u8> = (0..=u8::MAX).take(1 << element.width()).collect();
        let count = bytes.len() as u64;
        let mut maker = Maker::new(1);
        let all = maker.op(0, Op::Constant(Literal { bytes: bytes.clone(), splat: false }), &[], (element, &[count]));
        let [a, b] = [0, 1].map(|dim| maker.op(0, Op::Broadcast { dims: vec![dim] }, &[all], (element, &[count, count])));
        let before = maker.op(0, Op::Order(Compare::Lt), &[a, b], (Element::Pred, &[count, count]));
        let program = maker.returns(&[before]);
        let (_, found, want) = both(&program, &mut maker.random);
        assert!(found == want, "{element}");
        let signed = if element == F8E8M0FNU { bytes.len() } else { bytes.len() / 2 };
        let order: Vec<u8> = bytes[signed..].iter().rev().chain(&bytes[..signed]).copied().collect();
        let place = |bits: usize| order.iter().position(|other| usize::from(*other) == bits);
        for (nth, before) in want[0][0].iter().enumerate() {
            let (a, b) = (nth / bytes.len(), nth % bytes.len());
            assert_eq!(*before != 0, place(a) < place(b), "{element} {a:#x} {b:#x}");
        }
    }
}

/// The bytes of floats below zero, taken for integers, are in the memory of the floats and in another order.
#[test]
fn what_devices_reduce_is_of_the_type_that_they_reduce_it_as() {
    let mut maker = Maker::new(1);
    maker.program.partitions = 4;
    let (param, whole) = (maker.param(Element::F32, &[8]), maker.value(Element::S32, &[8]));
    let own = maker.value(Element::F32, &[2]);
    let body = maker.body(&[own]);
    let own = maker.program.bodies[body].args[0];
    let bits = maker.op(body, Op::Bitcast, &[own], (Element::S32, &[2]));
    let all = Exchange { kind: Kind::AllReduce(Binary::Maximum), groups: vec![vec![0, 1, 2, 3]] };
    let most = maker.op(body, Op::Exchange(all), &[bits], (Element::S32, &[2]));
    maker.program.bodies[body].results = vec![most];
    let split = vec![split_along(1, 0, &[X, Y])];
    maker.node(0, Op::Manual { body, inputs: split.clone(), outputs: split, manual: vec![X, Y] }, &[param], vec![whole]);
    let program = maker.returns(&[whole]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    assert_eq!(found, want, "{:#?}", compiled.steps);
}

/// Small sums are sent together, whatever is computed of them in between; one that needs another's result is not, nor
/// what is combined in another way or is too large to be worth it.
#[test]
fn small_exchanges_that_do_not_need_each_other_are_one() {
    for (size, calls) in [(4, 3), (4 << 20, 4)] {
        let mut maker = Maker::new(1);
        maker.program.partitions = 4;
        let of = (Element::S32, &[size][..]);
        let (param, whole) = (maker.param(Element::S32, &[4 * size]), [0; 4].map(|_| maker.value(Element::S32, &[4 * size])));
        let own = maker.value(Element::S32, &[size]);
        let body = maker.body(&[own]);
        let x = maker.program.bodies[body].args[0];
        let all = |by| Op::Exchange(Exchange { kind: Kind::AllReduce(by), groups: vec![vec![0, 1, 2, 3]] });
        let sum = maker.op(body, all(Binary::Add), &[x], of);
        let twice = maker.op(body, Op::Binary(Binary::Add), &[sum, sum], of);
        let most = maker.op(body, all(Binary::Maximum), &[x], of);
        let square = maker.op(body, Op::Binary(Binary::Multiply), &[x, x], of);
        let squares = maker.op(body, all(Binary::Add), &[square], of);
        let needs = maker.op(body, Op::Binary(Binary::Xor), &[twice, x], of);
        let last = maker.op(body, all(Binary::Add), &[needs], of);
        maker.program.bodies[body].results = vec![twice, most, squares, last];
        let split = |count| vec![split_along(1, 0, &[X, Y]); count];
        maker.node(0, Op::Manual { body, inputs: split(1), outputs: split(4), manual: vec![X, Y] }, &[param], whole.to_vec());
        let mut program = maker.returns(&whole);
        program.functions[0].results = split(4).into_iter().map(Some).collect();
        let (compiled, found, want) = both(&program, &mut maker.random);
        assert!(found == want, "{:#?}", compiled.steps);
        assert_eq!(count(&compiled.steps, &|step| matches!(step.action, Action::Exchange(..))), calls);
    }
}

/// How often a loop turns, by the number that a device has in its row.
#[derive(Clone, Copy, Debug)]
enum Limit {
    /// Once more than its number.
    Own,
    /// As often as the one of the row that turns most.
    Agreed,
    /// Twice, but for a step that is one more than its number.
    Step,
    /// Once, which takes floats to work out.
    Float,
    /// Once, by a sum of numbers that differ.
    Sum,
}

/// Two devices of each row meet once in a loop, in its first turn.
fn meeting(limit_by: Limit) -> Program {
    let mut maker = Maker::new(1);
    maker.program.partitions = 4;
    let scalar = (Element::S32, &[][..]);
    let pairs = |by| Op::Exchange(Exchange { kind: Kind::AllReduce(by), groups: vec![vec![0, 1], vec![2, 3]] });
    let param = maker.param(Element::S32, &[]);
    let body = maker.body(&[param]);
    let first = maker.program.bodies[body].args[0];
    let device = maker.op(body, Op::PartitionId, &[], (Element::U32, &[]));
    let device = maker.op(body, Op::Convert, &[device], scalar);
    let [none, one, two] = [0, 1, 2].map(|val| maker.splat(body, Element::S32, &[], val));
    let row = maker.op(body, Op::Binary(Binary::And), &[device, one], scalar);
    let next = maker.op(body, Op::Binary(Binary::Add), &[row, one], scalar);
    let (limit, step) = match limit_by {
        Limit::Own => (next, one),
        Limit::Agreed => (maker.op(body, pairs(Binary::Maximum), &[next], scalar), one),
        Limit::Step => (two, next),
        Limit::Float => {
            let floats = (Element::F32, &[][..]);
            let (row, none) = (maker.op(body, Op::Convert, &[row], floats), maker.splat(body, Element::F32, &[], 0));
            let none = maker.op(body, Op::Binary(Binary::Multiply), &[row, none], floats);
            let none = maker.op(body, Op::Convert, &[none], scalar);
            (maker.op(body, Op::Binary(Binary::Add), &[none, one], scalar), one)
        }
        Limit::Sum => {
            let rows = maker.op(body, Op::Broadcast { dims: Vec::new() }, &[row], (Element::S32, &[2]));
            let signs = [1i32, -1].iter().flat_map(|sign| sign.to_le_bytes()).collect();
            let signs = Op::Constant(Literal { bytes: signs, splat: false });
            let signs = maker.op(body, signs, &[], (Element::S32, &[2]));
            let apart = maker.op(body, Op::Binary(Binary::Multiply), &[rows, signs], (Element::S32, &[2]));
            (maker.reduce(body, apart, &[0], Binary::Add, 1), one)
        }
    };
    let state = [none, first];
    let (condition, turn) = (maker.body(&state), maker.body(&state));
    let at = maker.program.bodies[condition].args[0];
    let more = maker.op(condition, Op::Compare(Compare::Lt), &[at, limit], (Element::Pred, &[]));
    maker.program.bodies[condition].results = vec![more];
    let [at, val] = [0, 1].map(|nth| maker.program.bodies[turn].args[nth]);
    let is_first = maker.op(turn, Op::Compare(Compare::Eq), &[at, none], (Element::Pred, &[]));
    let (alone, together) = (maker.body(&[]), maker.body(&[]));
    let next = maker.op(alone, Op::Binary(Binary::Add), &[val, one], scalar);
    maker.program.bodies[alone].results = vec![next];
    let sum = maker.op(together, pairs(Binary::Add), &[val], scalar);
    maker.program.bodies[together].results = vec![sum];
    let val = maker.op(turn, Op::Case { bodies: vec![alone, together] }, &[is_first], scalar);
    let at = maker.op(turn, Op::Binary(Binary::Add), &[at, step], scalar);
    maker.program.bodies[turn].results = vec![at, val];
    let ended = [0, 1].map(|_| maker.value(Element::S32, &[]));
    maker.node(body, Op::While { condition, body: turn }, &state, ended.to_vec());
    let own = maker.op(body, Op::Reshape, &[ended[1]], (Element::S32, &[1]));
    maker.program.bodies[body].results = vec![own];
    let whole = maker.value(Element::S32, &[4]);
    let (inputs, outputs) = (vec![split_along(0, 0, &[])], vec![split_along(1, 0, &[X, Y])]);
    maker.node(0, Op::Manual { body, inputs, outputs, manual: vec![X, Y] }, &[param], vec![whole]);
    let mut program = maker.returns(&[whole]);
    program.functions[0].results = vec![Some(split_along(1, 0, &[X, Y]))];
    program
}

/// That each device comes to an exchange as often as those it meets there is no sign that they go the same way.
#[test]
fn conditions_that_may_differ_between_devices_that_meet_are_refused() {
    let options = Options { partitions: 4, ..Options::default() };
    let on = Target { device: Some(B200), devices: (0..4).collect(), ..Target::default() };
    let inputs = vec![vec![21i32.to_le_bytes().to_vec()]; 4];
    let val = |held: Held| held.iter().map(|own| i32::from_le_bytes(own[0][..].try_into().expect("a word"))).collect::<Vec<_>>();
    for (limit, want) in [
        (Limit::Own, [42, 43, 42, 43]),
        (Limit::Agreed, [43, 43, 43, 43]),
        (Limit::Step, [43, 42, 43, 42]),
        (Limit::Float, [42, 42, 42, 42]),
        (Limit::Sum, [42, 42, 42, 42]),
    ] {
        let program = meeting(limit);
        let defined = compile(program.clone(), &options, &Target::default()).expect("a program");
        assert_eq!(val(run(&defined, &inputs)), want);
        match compile(program, &options, &on) {
            Ok(compiled) if matches!(limit, Limit::Agreed) => assert_eq!(val(run(&compiled, &inputs)), want),
            Err(why) if !matches!(limit, Limit::Agreed) => assert!(why.message.contains("lax.pmax"), "{why}"),
            other => panic!("{limit:?}: {:?}", other.err()),
        }
    }
}

/// More tensors than a kernel can have are joined by several.
#[test]
fn any_number_of_tensors_is_concatenated() {
    let mut maker = Maker::new(1);
    let params: Vec<Value> = (0..300).map(|_| maker.param(Element::S32, &[2])).collect();
    for count in [254, 255, 300] {
        let all = maker.op(0, Op::Concatenate { dim: 0 }, &params[..count], (Element::S32, &[2 * count as u64]));
        let program = maker.returns(&[all]);
        let (_, found, want) = both(&program, &mut maker.random);
        assert!(found == want, "{count}");
    }
}

/// Devices that a program has wait for each other in vain are told so, and those that wait for nobody are not held up.
#[test]
fn devices_do_not_wait_for_what_never_comes() {
    let all = Exchange { kind: Kind::AllReduce(Binary::Maximum), groups: vec![vec![0, 1], vec![2, 3]] };
    // Device 0 comes to an exchange that device 1 does not come to.
    let left_out = |peer: &dyn Peers| match peer.own() {
        0 | 2 | 3 => peer.gather(all.group(peer.own()), vec![1]).map(drop),
        _ => Ok(()),
    };
    // Each waits for the next.
    let around = |peer: &dyn Peers| peer.gather(&[peer.own(), (peer.own() + 1) % 4], vec![1]).map(drop);
    // One fails, and says why.
    let fails = |peer: &dyn Peers| match peer.own() {
        3 => Err(Error::exhausted("no memory")),
        _ => peer.gather(all.group(peer.own()), vec![1]).map(drop),
    };
    for (each, code) in [
        (&left_out as &(dyn Fn(&dyn Peers) -> Result<(), Error> + Sync), crate::Code::InvalidArgument),
        (&around, crate::Code::InvalidArgument),
        (&fails, crate::Code::ResourceExhausted),
    ] {
        let ended = Room::run(vec![(); 4], |peer, ()| each(&peer));
        assert_eq!(ended.expect_err("an error").code, code);
    }
}

fn near(found: &Held, want: &Held, compiled: &Compiled) {
    let (found, want) = (&found[0], &want[0]);
    for ((found, want), shape) in found.iter().zip(want).zip(&compiled.results) {
        let numbers = |bytes: &[u8]| -> Vec<f64> {
            bytes.chunks_exact(shape.element.bytes()).map(|bytes| Number::read(shape.element, bytes).float()).collect()
        };
        for (found, want) in numbers(found).into_iter().zip(numbers(want)) {
            assert!(found == want || (found - want).abs() <= 1e-5 * want.abs().max(1.0), "{found} for {want}");
        }
    }
}

#[test]
fn exported_programs_compute_the_same_on_a_device() {
    for name in ["add_one", "consts", "loop", "loss_grad", "mlp", "rnd", "shapes"] {
        let program = Program::read(&crate::fixtures::read(&format!("{name}.1.27.3.mixed.mlirbc"))).expect(name);
        let (compiled, found, want) = both(&program, &mut Random(7));
        near(&found, &want, &compiled);
    }
}

/// How many steps `is` true of, in loops and out of them.
fn count(steps: &[Step], is: &dyn Fn(&Step) -> bool) -> usize {
    let inside = |step: &Step| if let Action::Loop { steps, .. } = &step.action { count(steps, is) } else { 0 };
    steps.iter().map(|step| usize::from(is(step)) + inside(step)).sum()
}

#[test]
fn operations_on_the_same_elements_are_one_kernel() {
    let mut maker = Maker::new(1);
    let (x, scale) = (maker.param(Element::F32, &[40, 7]), maker.param(Element::F32, &[7]));
    let of = (Element::F32, &[40, 7][..]);
    let mut value = x;
    for _ in 0..50 {
        let scale = maker.op(0, Op::Broadcast { dims: vec![1] }, &[scale], of);
        let product = maker.op(0, Op::Binary(Binary::Multiply), &[value, scale], of);
        value = maker.op(0, Op::Unary(Unary::Tanh), &[product], of);
    }
    let program = maker.returns(&[value]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    assert_eq!(compiled.steps.len(), 1);
    near(&found, &want, &compiled);
}

#[test]
fn long_reductions_and_products_are_folded_in_pieces() {
    let mut maker = Maker::new(2);
    let x = maker.param(Element::S32, &[3, 70, 41]);
    let y = maker.param(Element::Bf16, &[2, 5000]);
    let all = maker.reduce(0, x, &[0, 1, 2], Binary::Add, 0);
    let some = maker.reduce(0, x, &[2, 1], Binary::Add, 0);
    let dot = Dot { batch: vec![(0, 0)], contract: vec![(1, 1)] };
    let dot = maker.op(0, Op::Dot(dot), &[y, y], (Element::Bf16, &[2]));
    let program = maker.returns(&[all, some, dot]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    assert_eq!(count(&compiled.steps, &|step| matches!(step.action, Action::Launch(_))), 6);
    assert_eq!(found[0][..2], want[0][..2]);
    // The definition rounds every sum to 16 bits, so it is no measure of this.
    assert_eq!(found[0][2].len(), 4);
}

/// What a scan does: every turn reads a part of one array and stores a part of another, neither of which is copied.
#[test]
fn a_loop_updates_its_state_where_it_is() {
    let mut maker = Maker::new(3);
    let (xs, rows) = (maker.param(Element::F32, &[30, 64]), 30);
    let zero = maker.splat(0, Element::S32, &[], 0);
    let stacked = maker.splat(0, Element::F32, &[rows, 64], 0);
    let sum = maker.splat(0, Element::F32, &[1, 64], 0);
    let state = [zero, sum, stacked];
    let (condition, turn) = (maker.body(&state), maker.body(&state));
    let counter = maker.program.bodies[condition].args[0];
    let limit = maker.splat(condition, Element::S32, &[], rows as i64);
    let pred = maker.op(condition, Op::Compare(Compare::Lt), &[counter, limit], (Element::Pred, &[]));
    maker.program.bodies[condition].results = vec![pred];
    let [counter, sum, stacked] = maker.program.bodies[turn].args[..] else { unreachable!("it has three") };
    let start = maker.splat(turn, Element::S32, &[], 0);
    let row = maker.op(turn, Op::DynamicSlice, &[xs, counter, start], (Element::F32, &[1, 64]));
    let next = maker.op(turn, Op::Binary(Binary::Maximum), &[sum, row], (Element::F32, &[1, 64]));
    let stacked = maker.op(turn, Op::DynamicUpdateSlice, &[stacked, next, counter, start], (Element::F32, &[rows, 64]));
    let one = maker.splat(turn, Element::S32, &[], 1);
    let count_up = maker.op(turn, Op::Binary(Binary::Add), &[counter, one], (Element::S32, &[]));
    maker.program.bodies[turn].results = vec![count_up, next, stacked];
    let results: Vec<Value> = state.iter().map(|value| maker.like(*value)).collect();
    maker.node(0, Op::While { condition, body: turn }, &state, results.clone());
    let program = maker.returns(&results[1..]);
    let (compiled, found, want) = both(&program, &mut maker.random);
    assert_eq!(found, want);
    let turns = compiled.steps.iter().find_map(|step| match &step.action {
        Action::Loop { until: Until::Count(30), steps, .. } => Some(steps),
        _ => None,
    });
    let turns = turns.expect("a loop of 30 turns");
    let large = |step: &Step| step.writes.iter().any(|tensor| compiled.tensors[*tensor].shape.count() > 64);
    assert_eq!(count(turns, &|step| matches!(step.action, Action::Copy) && large(step)), 0);
}
