//! What each operation computes, by StableHLO's definition, one element at a time.
//!
//! This is the reference that programs can be run against anywhere, not a fast way to run them. Floats are
//! computed in 64 bits and rounded once, so sums, products, quotients and roots of narrower types come out as the
//! nearest value there is.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use crate::Error;
use crate::client::Transfers;
use crate::exchange::{Exchange, Kind, Peers};
use crate::number::{Class, Element, Number, fused};
use crate::program::{Binary, Compare, Composite, Dot, Grouped, Literal, Node, Op, Program, Shape, Unary, Value};

/// A tensor's elements in row-major order.
pub(crate) type Bytes = Rc<Vec<u8>>;

/// A device by itself, which knows nothing that others give it.
pub(crate) struct Alone(pub(crate) u32);

impl Peers for Alone {
    fn own(&self) -> u32 {
        self.0
    }

    fn gather_at(&self, _: &[u32], _: Option<usize>, _: Vec<u8>) -> Result<Vec<Arc<Vec<u8>>>, Error> {
        Err(Error::internal("an exchange is not known before it is made"))
    }
}

/// `count` zero bytes of the host's memory, if it has them: none of a device's, so not exhausted as that is.
pub(crate) fn zeroed(count: usize) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::new();
    let reserved = bytes.try_reserve_exact(count);
    reserved.map_err(|_| Error::unavailable(format!("the host has no memory for a tensor of {count} bytes")))?;
    bytes.resize(count, 0);
    Ok(bytes)
}

/// The elements that `literal` holds of `shape`.
pub(crate) fn literal(literal: &Literal, shape: &Shape) -> Result<Vec<u8>, Error> {
    let mut bytes = zeroed(shape.bytes())?;
    if literal.splat {
        bytes.chunks_exact_mut(literal.bytes.len()).for_each(|element| element.copy_from_slice(&literal.bytes));
    } else {
        bytes.copy_from_slice(&literal.bytes);
    }
    Ok(bytes)
}

/// Per-execution FFI context forwarded into [`node_with_ffi`] so nested control-flow custom calls
/// reuse the executable's instantiated handlers and share its logical `run_id`.
#[derive(Clone, Copy, Default)]
pub(crate) struct EvalContext<'a> {
    pub(crate) context: Option<&'a crate::ffi::ExecutionContext>,
    pub(crate) ffi: Option<&'a crate::ffi::CompiledFfi>,
    pub(crate) run_id: i64,
    pub(crate) dynamic_extents: &'a [u32],
}

/// Computes one operation of `program`, with all that is in its bodies. `ins` has its operands, then what its bodies
/// know as its captures. `peers` are the devices that compute it together.
pub(crate) fn node(
    program: &Program,
    node: &Node,
    ins: Vec<Bytes>,
    peers: &dyn Peers,
    transfers: Option<&dyn Transfers>,
) -> Result<Vec<Bytes>, Error> {
    node_with_ffi(program, node, ins, peers, transfers, EvalContext::default())
}

/// Computes one operation of `program`, forwarding an [`EvalContext`] to any nested
/// [`Op::CustomCall`].
pub(crate) fn node_with_ffi(
    program: &Program,
    node: &Node,
    mut ins: Vec<Bytes>,
    peers: &dyn Peers,
    transfers: Option<&dyn Transfers>,
    eval_ctx: EvalContext<'_>,
) -> Result<Vec<Bytes>, Error> {
    let captured = ins.split_off(node.operands.len());
    let around: HashMap<Value, Bytes> = node.captures.iter().copied().zip(captured).collect();
    // Each body can use the values of those around it, which are the frames below its own.
    let mut frames = Vec::new();
    // What the last frame to end was for.
    let mut done = match enter(program, None, node, ins, peers, transfers, eval_ctx)? {
        Entered::Done(results) => return Ok(results),
        Entered::Inside(frame) => {
            frames.push(frame);
            None
        }
    };
    while let Some(frame) = frames.last_mut() {
        let body = &program.bodies[frame.body];
        if let Some(results) = done.take() {
            frame.set(&body.nodes[frame.at].results, results);
            frame.at += 1;
        }
        if let Some(node) = body.nodes.get(frame.at) {
            let site = Some((frame.body, frame.at));
            match enter(program, site, node, get(&frames, &around, &node.operands)?, peers, transfers, eval_ctx)? {
                Entered::Done(results) => done = Some(results),
                Entered::Inside(frame) => frames.push(frame),
            }
            continue;
        }
        let results = get(&frames, &around, &body.results)?;
        let Some(ended) = frames.pop() else {
            break;
        };
        let next = match ended.then {
            Then::Return => None,
            Then::Repeat { condition, body } => {
                let then = Then::Test { state: results.clone(), condition, body };
                Some(Frame::new(program, condition, results.clone(), then))
            }
            Then::Test { state, condition, body } => {
                if results.first().is_some_and(|pred| pred[0] != 0) {
                    Some(Frame::new(program, body, state, Then::Repeat { condition, body }))
                } else {
                    done = Some(state);
                    if frames.is_empty() {
                        return Ok(done.unwrap_or_default());
                    }
                    continue;
                }
            }
        };
        match next {
            Some(frame) => frames.push(frame),
            None if frames.is_empty() => return Ok(results),
            None => done = Some(results),
        }
    }
    Err(Error::internal("a program ended without its results"))
}

/// A body being computed.
struct Frame {
    body: usize,
    /// The operation to compute next, or whose own bodies are being computed.
    at: usize,
    values: HashMap<Value, Bytes>,
    then: Then,
}

/// What becomes of a body's results.
enum Then {
    /// They are the results of the operation it belongs to.
    Return,
    /// They say whether to go on from `state`.
    Test { state: Vec<Bytes>, condition: usize, body: usize },
    /// They are the state to go on from, if there is reason to.
    Repeat { condition: usize, body: usize },
}

impl Frame {
    fn new(program: &Program, body: usize, args: Vec<Bytes>, then: Then) -> Self {
        let mut frame = Self { body, at: 0, values: HashMap::new(), then };
        frame.set(&program.bodies[body].args, args);
        frame
    }

    fn set(&mut self, values: &[Value], to: Vec<Bytes>) {
        self.values.extend(values.iter().copied().zip(to));
    }
}

/// `values`, as the innermost of `frames` sees them.
fn get(frames: &[Frame], around: &HashMap<Value, Bytes>, values: &[Value]) -> Result<Vec<Bytes>, Error> {
    let find = |value: &Value| {
        let inside = frames.iter().rev().find_map(|frame| frame.values.get(value));
        inside.or_else(|| around.get(value)).cloned()
    };
    let found = values.iter().map(find).collect::<Option<_>>();
    found.ok_or_else(|| Error::internal("a program uses a value that was not computed"))
}

enum Entered {
    Done(Vec<Bytes>),
    Inside(Frame),
}

/// A transfer made by a top-level host step or inside a control-flow region. The last
/// result is its token, carrying the order even though it has no bytes.
pub(crate) fn transfer(
    transfers: Option<&dyn Transfers>,
    channel: i64,
    to_host: bool,
    ins: &[Bytes],
    sizes: impl Iterator<Item = usize>,
) -> Result<Vec<Bytes>, Error> {
    let host = transfers.ok_or_else(|| Error::invalid(format!("a program that transfers on channel {channel} is run with no transfers")))?;
    let mut out = sizes.map(|bytes| zeroed(bytes).map(Rc::new)).collect::<Result<Vec<_>, _>>()?;
    match (to_host, ins.first(), out.first_mut()) {
        (true, Some(sent), _) => host.send(channel, sent)?,
        (false, _, Some(got)) => host.receive(channel, Rc::make_mut(got).as_mut_slice())?,
        _ => return Err(Error::internal("a transfer has nothing to send or receive")),
    }
    Ok(out)
}

fn enter(
    program: &Program,
    site: Option<(usize, usize)>,
    node: &Node,
    ins: Vec<Bytes>,
    peers: &dyn Peers,
    transfers: Option<&dyn Transfers>,
    eval_ctx: EvalContext<'_>,
) -> Result<Entered, Error> {
    let (body, args, then) = match &node.op {
        Op::Send { channel } | Op::Recv { channel } => {
            let sizes = node.results.iter().map(|id| program.values[*id].bytes());
            let to_host = matches!(node.op, Op::Send { .. });
            return transfer(transfers, *channel, to_host, &ins, sizes).map(Entered::Done);
        }
        Op::CustomCall(call) => {
            let cached = site.and_then(|(b, n)| eval_ctx.ffi.and_then(|f| f.node(b, n)));
            let owned;
            let instance = match cached {
                Some(inst) => inst.as_ref(),
                None => {
                    let operand_shapes: Vec<Shape> =
                        node.operands.iter().map(|&v| program.values[v].clone()).collect();
                    let result_shapes: Vec<Shape> =
                        node.results.iter().map(|&v| program.values[v].clone()).collect();
                    owned = crate::ffi::instantiate(call, &operand_shapes, &result_shapes, false)?;
                    owned.as_ref()
                }
            };
            let slices: Vec<&[u8]> = ins.iter().map(|b| &b[..]).collect();
            let out = instance.execute_host(
                peers.own() as i32,
                eval_ctx.run_id,
                &slices,
                &call.aliases,
                eval_ctx.context,
            )?;
            return Ok(Entered::Done(out.into_iter().map(Rc::new).collect()));
        }
        Op::Call { function } | Op::Composite(Composite { function, .. }) => {
            (program.functions[*function].body, ins, Then::Return)
        }
        Op::Case { bodies } => {
            let of = &program.values[node.operands[0]];
            let index = Number::read(of.element, &ins[0]).int();
            let last = bodies.len() - 1;
            let index = usize::try_from(index).map_or(last, |index| index.min(last));
            (bodies[index], Vec::new(), Then::Return)
        }
        Op::While { condition, body } => {
            (*condition, ins.clone(), Then::Test { state: ins, condition: *condition, body: *body })
        }
        _ => {
            let shapes = |values: &[Value]| values.iter().map(|value| &program.values[*value]).collect::<Vec<_>>();
            let ins: Vec<&[u8]> = ins.iter().map(|bytes| &bytes[..]).collect();
            let (of, to) = (shapes(&node.operands), shapes(&node.results));
            let results = match &node.op {
                Op::Exchange(what) => exchange(program, what, &of, &ins, &to, peers, &node.results)?,
                Op::PartitionId => vec![(peers.own() % program.partitions).to_le_bytes().to_vec()],
                Op::ReplicaId => vec![(peers.own() / program.partitions).to_le_bytes().to_vec()],
                Op::DynamicDim { slot, .. } => {
                    let extent = eval_ctx.dynamic_extents.get(*slot).copied().ok_or_else(|| {
                        Error::internal(format!("dynamic dimension slot {slot} missing at execution"))
                    })?;
                    vec![(extent as i32).to_le_bytes().to_vec()]
                }
                op => compute(program, op, &of, &ins, &to)?,
            };
            return Ok(Entered::Done(results.into_iter().map(Rc::new).collect()));
        }
    };
    Ok(Entered::Inside(Frame::new(program, body, args, then)))
}

/// What this device gets of each operand that it and its peers have.
fn exchange(
    program: &Program,
    Exchange { kind, groups }: &Exchange,
    of: &[&Shape],
    ins: &[&[u8]],
    to: &[&Shape],
    peers: &dyn Peers,
    results_at: &[Value],
) -> Result<Vec<Vec<u8>>, Error> {
    let own = peers.own();
    let group = groups.iter().find(|group| group.contains(&own));
    let group = group.ok_or_else(|| Error::internal("a device exchanges tensors in no group"))?;
    let place = group.iter().position(|device| *device == own).unwrap_or_default();
    if *kind == Kind::RaggedAllToAll {
        return Ok(vec![ragged(group, peers, of, ins, Some(results_at[0]))?]);
    }
    let mut results = Vec::with_capacity(to.len());
    for (((of, mine), to), &result) in of.iter().zip(ins).zip(to).zip(results_at) {
        let all = peers.gather_at(group, Some(result), mine.to_vec())?;
        let all: Vec<&[u8]> = all.iter().map(|bytes| &bytes[..]).collect();
        let one = |op: &Op, of: &[&Shape], ins: &[&[u8]], to: &Shape| -> Result<Vec<u8>, Error> {
            compute(program, op, of, ins, &[to]).map(|mut found| found.swap_remove(0))
        };
        // Part number `place` of `whole`, along `dim`.
        let part = |whole: &[u8], dim: usize, to: &Shape| {
            let (mut start, stride) = (vec![0; to.dims.len()], vec![1; to.dims.len()]);
            start[dim] = place as u64 * to.dims[dim];
            one(&Op::Slice { start, stride }, &[of], &[whole], to)
        };
        let reduced = |by: Binary| {
            let sum = |sum: Result<Vec<u8>, Error>, next: &&[u8]| one(&Op::Binary(by), &[of, of], &[&sum?, next], of);
            all[1..].iter().fold(Ok(all[0].to_vec()), sum)
        };
        results.push(match kind {
            Kind::AllReduce(by) => reduced(*by)?,
            Kind::AllGather { dim } => one(&Op::Concatenate { dim: *dim }, &vec![*of; all.len()], &all, to)?,
            Kind::ReduceScatter { by, dim } => part(&reduced(*by)?, *dim, to)?,
            Kind::AllToAll { split, concat } => {
                let mut each = (*of).clone();
                each.dims[*split] /= all.len() as u64;
                let parts: Vec<Vec<u8>> =
                    all.iter().map(|whole| part(whole, *split, &each)).collect::<Result<_, _>>()?;
                let parts: Vec<&[u8]> = parts.iter().map(|part| &part[..]).collect();
                one(&Op::Concatenate { dim: *concat }, &vec![&each; parts.len()], &parts, to)?
            }
            Kind::Permute(pairs) => {
                let from = pairs.iter().find(|(_, to)| *to == own).map(|(from, _)| from);
                let from = from.and_then(|from| group.iter().position(|device| device == from));
                from.map_or_else(|| zeroed(to.bytes()), |from| Ok(all[from].to_vec()))?
            }
            Kind::RaggedAllToAll => unreachable!("a ragged all-to-all has one result, returned above"),
        });
    }
    Ok(results)
}

/// What this device of `group` gets of a ragged all-to-all ([`Kind::RaggedAllToAll`]) of operands of the shapes `of`,
/// its own `ins`: its output, where the updates of the devices of the group that are for it land. An update that would
/// reach past the rows it is of or the output, or that has a negative number, moves nothing.
pub(crate) fn ragged(group: &[u32], peers: &dyn Peers, of: &[&Shape], ins: &[&[u8]], result: Option<Value>) -> Result<Vec<u8>, Error> {
    let ([_, _, offsets @ ..], [_, mine, ..]) = (of, ins) else {
        return Err(Error::internal("a ragged all-to-all of other operands"));
    };
    // What each device of the group gives: its rows, and where each of its updates starts in them, their rows, and where
    // each lands.
    let given = [0, 2, 3, 4].map(|nth| peers.gather_at(group, result, ins[nth].to_vec()));
    let [sent, starts, sizes, lands] = given;
    let (sent, starts, sizes, lands) = (sent?, starts?, sizes?, lands?);
    let own = group.iter().position(|device| *device == peers.own()).unwrap_or_default();
    let each = offsets[0].dims[0] as usize / group.len();
    let mut result = mine.to_vec();
    for from in 0..group.len() {
        let data = [&sent[from][..], &starts[from][..], &sizes[from][..], &lands[from][..]];
        land_rows(of, data, own * each..(own + 1) * each, &mut result);
    }
    Ok(result)
}

pub(crate) fn land_rows(
    of: &[&Shape], [sent, starts, sizes, lands]: [&[u8]; 4], updates: std::ops::Range<usize>, result: &mut [u8],
) {
    let (operand, output, offsets) = (of[0], of[1], &of[2..]);
    let row = operand.dims[1..].iter().product::<u64>() as usize * operand.element.bytes();
    let rows = |shape: &Shape| i128::from(shape.dims[0]);
    let integer = |shape: &Shape, bytes: &[u8], nth: usize| {
        let size = shape.element.bytes();
        Number::read(shape.element, &bytes[nth * size..][..size]).integer(shape.element)
    };
    for update in updates {
        let start = integer(offsets[0], starts, update);
        let size = integer(offsets[1], sizes, update);
        let land = integer(offsets[2], lands, update);
        if start < 0 || size <= 0 || land < 0 || start + size > rows(operand) || land + size > rows(output) {
            continue;
        }
        let (start, size, land) = (start as usize * row, size as usize * row, land as usize * row);
        result[land..land + size].copy_from_slice(&sent[start..start + size]);
    }
}

/// Computes an operation that has no bodies of its own but, perhaps, one to combine elements by.
pub(crate) fn compute(
    program: &Program,
    op: &Op,
    of: &[&Shape],
    ins: &[&[u8]],
    to: &[&Shape],
) -> Result<Vec<Vec<u8>>, Error> {
    if matches!(op, Op::Same | Op::Barrier | Op::Constrain(_) | Op::PropagationBarrier { .. } | Op::Place(_)) {
        return Ok(ins.iter().map(|bytes| bytes.to_vec()).collect());
    }
    // A token holds nothing.
    if matches!(op, Op::After) {
        return Ok(vec![Vec::new(); to.len()]);
    }
    if let Op::Reduce { dims, body } = op {
        return reduce(program, (dims, *body), of, ins, to);
    }
    if let Op::Sort { dim, body } = op {
        return sort(program, (*dim, *body), of, ins);
    }
    let [to] = to else {
        return Err(Error::internal("an operation has other results than it was read with"));
    };
    let mut out = zeroed(to.bytes())?;
    let size = to.element.bytes();
    let mut each = |val: &mut dyn FnMut(usize) -> Number| {
        for (i, element) in out.chunks_exact_mut(size).enumerate() {
            val(i).write(to.element, element);
        }
    };
    // Element `i` of operand `n`, or its only one.
    let get = |n: usize, i: usize| {
        let bytes = of[n].element.bytes();
        let i = if of[n].dims.is_empty() { 0 } else { i };
        Number::read(of[n].element, &ins[n][i * bytes..])
    };
    match op {
        Op::Constant(constant) => return Ok(vec![literal(constant, to)?]),
        Op::Iota { dim } => {
            let step: usize = to.dims[dim + 1..].iter().product::<u64>() as usize;
            let count = to.dims[*dim] as usize;
            each(&mut |i| Number::Int((i / step % count) as i64).convert(Element::S64, to.element));
        }
        Op::Unary(op) => each(&mut |i| unary(*op, of[0].element, get(0, i))),
        Op::Binary(op) => each(&mut |i| binary(*op, of[0].element, get(0, i), get(1, i))),
        Op::Compare(op) => {
            each(&mut |i| Number::Int(compare(*op, of[0].element, get(0, i), get(1, i)).into()));
        }
        Op::Order(op) => {
            let size = of[0].element.bytes();
            let place = |n: usize, i: usize| Number::Int(place(of[0].element, &ins[n][i * size..][..size]));
            each(&mut |i| Number::Int(compare(*op, Element::S64, place(0, i), place(1, i)).into()));
        }
        Op::Convert => each(&mut |i| get(0, i).convert(of[0].element, to.element)),
        Op::Clamp => each(&mut |i| {
            let least = binary(Binary::Maximum, to.element, get(1, i), get(0, i));
            binary(Binary::Minimum, to.element, least, get(2, i))
        }),
        Op::Fma => each(&mut |i| fused(to.element, [0, 1, 2].map(|n| get(n, i)))),
        Op::Select => {
            for (i, element) in out.chunks_exact_mut(size).enumerate() {
                let from = if get(0, i).int() != 0 { ins[1] } else { ins[2] };
                element.copy_from_slice(&from[i * size..][..size]);
            }
        }
        Op::Bitcast | Op::BitcastBytes | Op::Reshape => out.copy_from_slice(ins[0]),
        Op::Dot(dot) => dots(dot, of, ins, to, &mut out),
        Op::Grouped(kind) => grouped(*kind, of, ins, to, &mut out)?,
        Op::Concatenate { dim } => {
            let inner = size * to.dims[dim + 1..].iter().product::<u64>() as usize;
            let mut filled = 0;
            let whole = inner * to.dims[*dim] as usize;
            for (shape, bytes) in of.iter().zip(ins) {
                let part = inner * shape.dims[*dim] as usize;
                if part > 0 {
                    for (row, from) in out.chunks_exact_mut(whole).zip(bytes.chunks_exact(part)) {
                        row[filled..filled + part].copy_from_slice(from);
                    }
                }
                filled += part;
            }
        }
        _ => moves(op, of, ins, to, &mut out)?,
    }
    Ok(vec![out])
}

/// The place of a float, by its bits, among all there are of its type.
fn place(element: Element, bytes: &[u8]) -> i64 {
    let bits = bytes.iter().rev().fold(0u64, |bits, byte| bits << 8 | u64::from(*byte));
    if element == Element::F8E8M0FNU {
        // It is an exponent, and never below zero.
        return bits as i64;
    }
    let unused = 64 - element.width();
    let signed = ((bits << unused) as i64) >> unused;
    if signed < 0 { signed ^ (i64::MAX >> unused) } else { signed }
}

/// Bytes between neighbours along each dimension of `shape`.
fn strides(shape: &Shape) -> Vec<usize> {
    let mut stride = shape.element.bytes();
    let mut strides = vec![0; shape.dims.len()];
    for (dim, size) in shape.dims.iter().enumerate().rev() {
        strides[dim] = stride;
        stride *= *size as usize;
    }
    strides
}

/// Calls `visit` with every index of a tensor of extents `dims`, in row-major order.
pub(crate) fn indices(dims: &[u64], mut visit: impl FnMut(&[u64])) {
    if dims.contains(&0) {
        return;
    }
    let mut index = vec![0; dims.len()];
    loop {
        visit(&index);
        let Some(dim) = (0..dims.len()).rev().find(|dim| index[*dim] + 1 < dims[*dim]) else {
            return;
        };
        index[dim] += 1;
        index[dim + 1..].fill(0);
    }
}

fn offset(index: &[u64], strides: &[usize]) -> usize {
    index.iter().zip(strides).map(|(at, stride)| *at as usize * stride).sum()
}

/// The integer that `bytes` hold, moved to between 0 and `most`.
fn inside(element: Element, bytes: &[u8], most: u64) -> u64 {
    let at = Number::read(element, bytes).int();
    let at = if element.class() == Class::Signed { at.max(0) } else { at };
    (at as u64).min(most)
}

/// Operations that put elements elsewhere without changing them.
fn moves(op: &Op, of: &[&Shape], ins: &[&[u8]], to: &Shape, out: &mut [u8]) -> Result<(), Error> {
    let size = to.element.bytes();
    let (from, into) = (strides(of[0]), strides(to));
    // Where a slice of extents `dims` starts, moved so that all of it is inside.
    let start = |first: usize, dims: &[u64]| -> Vec<u64> {
        let starts = of[0].dims.iter().zip(dims).enumerate();
        starts.map(|(dim, (size, dims))| inside(of[first + dim].element, ins[first + dim], size - dims)).collect()
    };
    let mut copy = |from: usize, into: usize| out[into..into + size].copy_from_slice(&ins[0][from..from + size]);
    match op {
        Op::Broadcast { dims } => indices(&to.dims, |index| {
            let source = dims.iter().zip(&of[0].dims).zip(&from);
            let source = source.map(|((dim, size), stride)| if *size == 1 { 0 } else { index[*dim] as usize * stride });
            copy(source.sum(), offset(index, &into));
        }),
        Op::Transpose { dims } => indices(&to.dims, |index| {
            let source = dims.iter().zip(index).map(|(dim, at)| *at as usize * from[*dim]);
            copy(source.sum(), offset(index, &into));
        }),
        Op::Slice { start, stride } => indices(&to.dims, |index| {
            let source: Vec<u64> = index.iter().zip(start).zip(stride).map(|((at, start), by)| start + at * by).collect();
            copy(offset(&source, &from), offset(index, &into));
        }),
        Op::Reverse { dims } => indices(&to.dims, |index| {
            let mut source = index.to_vec();
            dims.iter().for_each(|dim| source[*dim] = to.dims[*dim] - 1 - index[*dim]);
            copy(offset(&source, &from), offset(index, &into));
        }),
        Op::DynamicSlice => {
            let start = start(1, &to.dims);
            indices(&to.dims, |index| {
                copy(offset(&start, &from) + offset(index, &from), offset(index, &into));
            });
        }
        Op::Gather(gather) => {
            let (element, at) = (of[1].element, strides(of[1]));
            // From one number of a start to the next.
            let next = gather.starts.iter().zip(&at).find_map(|(dim, stride)| dim.is_none().then_some(*stride)).unwrap_or(0);
            indices(&to.dims, |index| {
                let own = |dim: Option<usize>| dim.map_or(0, |dim| index[dim]);
                let first: usize = gather.starts.iter().zip(&at).map(|(dim, stride)| own(*dim) as usize * stride).sum();
                let source = gather.from.iter().zip(&of[0].dims).zip(&from).map(|((along, size), stride)| {
                    let start = along.start.map_or(0, |nth| {
                        inside(element, &ins[1][first + nth * next..][..element.bytes()], size - along.size)
                    });
                    (start + own(along.at)) as usize * stride
                });
                copy(source.sum(), offset(index, &into));
            });
        }
        Op::Scatter(scatter) => {
            out.copy_from_slice(ins[0]);
            let (element, at, update) = (of[1].element, strides(of[1]), strides(of[2]));
            let next = scatter.starts.iter().zip(&at).find_map(|(dim, stride)| dim.is_none().then_some(*stride)).unwrap_or(0);
            indices(&of[2].dims, |index| {
                let own = |dim: Option<usize>| dim.map_or(0, |dim| index[dim]);
                let first: usize = scatter.starts.iter().zip(&at).map(|(dim, stride)| own(*dim) as usize * stride).sum();
                let target = scatter.to.iter().zip(&to.dims).map(|(along, size)| {
                    let start = along.start.map_or(0, |nth| {
                        Number::read(element, &ins[1][first + nth * next..][..element.bytes()]).integer(element)
                    });
                    // Where the whole slice is inside: nowhere, along a dimension of fewer places than it has.
                    let last = size.checked_sub(along.size)?;
                    let start = u64::try_from(start).ok().filter(|start| *start <= last)?;
                    Some(start + own(along.at))
                });
                let Some(target) = target.collect::<Option<Vec<u64>>>() else {
                    return;
                };
                let (source, target) = (offset(index, &update), offset(&target, &into));
                let new = &ins[2][source..source + size];
                match scatter.by {
                    None => out[target..target + size].copy_from_slice(new),
                    Some(by) => {
                        let (old, new) = (Number::read(to.element, &out[target..]), Number::read(to.element, new));
                        binary(by, to.element, old, new).write(to.element, &mut out[target..target + size]);
                    }
                }
            });
        }
        Op::DynamicUpdateSlice => {
            let start = start(2, &of[1].dims);
            out.copy_from_slice(ins[0]);
            let update = strides(of[1]);
            indices(&of[1].dims, |index| {
                let (source, target) = (offset(index, &update), offset(&start, &into) + offset(index, &into));
                out[target..target + size].copy_from_slice(&ins[1][source..source + size]);
            });
        }
        Op::Pad { low, interior } => {
            out.chunks_exact_mut(size).for_each(|element| element.copy_from_slice(ins[1]));
            indices(&of[0].dims, |index| {
                let target = index.iter().zip(low).zip(interior).zip(&to.dims).map(|(((at, low), gap), size)| {
                    let at = i128::from(*at) * (i128::from(*gap) + 1) + i128::from(*low);
                    u64::try_from(at).ok().filter(|at| at < size)
                });
                if let Some(target) = target.collect::<Option<Vec<u64>>>() {
                    let (source, target) = (offset(index, &from), offset(&target, &into));
                    out[target..target + size].copy_from_slice(&ins[0][source..source + size]);
                }
            });
        }
        other => return Err(Error::internal(format!("{other:?} was to be computed as one operation"))),
    }
    Ok(())
}

/// Execute the dense product on each group's own rows. Empty experts'
/// gradients are zero, and no unused row participates in another expert.
fn grouped(kind: Grouped, of: &[&Shape], ins: &[&[u8]], to: &Shape, out: &mut [u8]) -> Result<(), Error> {
    let word = |bytes: &[u8]| Number::read(Element::S32, bytes).int() as u64;
    let offsets: Vec<_> = ins[2].as_chunks::<4>().0.iter().map(|bytes| word(bytes)).collect();
    let contract = match kind {
        Grouped::Forward => (1, 0),
        Grouped::Input => (1, 1),
        Grouped::Weight => (0, 0),
    };
    let dot = Dot { batch: Vec::new(), contract: vec![contract], ..Dot::default() };
    for (group, span) in offsets.windows(2).enumerate() {
        let (start, end) = (span[0], span[1]);
        if start > end || end > of[0].dims[0] {
            return Err(Error::invalid("group offsets are not a partition of the rows"));
        }
        let part = |of: &Shape| {
            let mut shape = of.clone();
            let row = of.bytes() / of.dims[0] as usize;
            let range = if of.dims.len() == 3 {
                shape.dims.remove(0);
                group * row..(group + 1) * row
            } else {
                shape.dims[0] = end - start;
                start as usize * row..end as usize * row
            };
            (shape, range)
        };
        let [(a, left), (b, right), (c, result)] = [of[0], of[1], to].map(part);
        dots(&dot, &[&a, &b], &[&ins[0][left], &ins[1][right]], &c, &mut out[result]);
    }
    Ok(())
}

fn dots(dot: &Dot, of: &[&Shape], ins: &[&[u8]], to: &Shape, out: &mut [u8]) {
    let (a, b) = (strides(of[0]), strides(of[1]));
    let (a_free, b_free) = dot.free(of[0].dims.len(), of[1].dims.len());
    let over: Vec<u64> = dot.contract.iter().map(|(dim, _)| of[0].dims[*dim]).collect();
    let mut at = 0;
    indices(&to.dims, |index| {
        let (batch, rest) = index.split_at(dot.batch.len());
        let (rows, columns) = rest.split_at(a_free.len());
        let paired = |side: fn(&(usize, usize)) -> usize, strides: &[usize]| -> usize {
            dot.batch.iter().zip(batch).map(|(pair, at)| *at as usize * strides[side(pair)]).sum()
        };
        let free = |dims: &[usize], index: &[u64], strides: &[usize]| -> usize {
            dims.iter().zip(index).map(|(dim, at)| *at as usize * strides[*dim]).sum()
        };
        let a_at = paired(|pair| pair.0, &a) + free(&a_free, rows, &a);
        let b_at = paired(|pair| pair.1, &b) + free(&b_free, columns, &b);
        let mut sum = Number::Int(0).convert(Element::S32, to.element);
        indices(&over, |index| {
            let steps = || dot.contract.iter().zip(index);
            let a_step: usize = steps().map(|((dim, _), at)| *at as usize * a[*dim]).sum();
            let b_step: usize = steps().map(|((_, dim), at)| *at as usize * b[*dim]).sum();
            let (x, y) = (&ins[0][a_at + a_step..], &ins[1][b_at + b_step..]);
            let (x, y) = (Number::read(of[0].element, x), Number::read(of[1].element, y));
            sum = match dot.accumulator {
                Some(Element::F32) => {
                    let next = (x.float() as f32).mul_add(y.float() as f32, sum.float() as f32);
                    Number::Float(f64::from(next))
                }
                Some(ty) => {
                    let mut bytes = [0; 8];
                    fused(ty, [x, y, sum]).write(ty, &mut bytes);
                    Number::read(ty, &bytes)
                }
                None => {
                    let product = binary(Binary::Multiply, to.element, x, y);
                    binary(Binary::Add, to.element, sum, product)
                }
            };
        });
        sum.write(to.element, &mut out[at..]);
        at += to.element.bytes();
    });
}

/// Computes `body`, all of whose values are scalars, for `count` of each of `args`.
fn each(program: &Program, body: usize, args: Vec<Vec<u8>>, count: usize) -> Result<Vec<Vec<u8>>, Error> {
    let body = &program.bodies[body];
    let shape = |value: &Value| Shape { element: program.values[*value].element, dims: vec![count as u64] };
    let mut values: HashMap<Value, Vec<u8>> = body.args.iter().copied().zip(args).collect();
    for node in &body.nodes {
        let (of, to): (Vec<Shape>, Vec<Shape>) =
            (node.operands.iter().map(shape).collect(), node.results.iter().map(shape).collect());
        let ins: Vec<&[u8]> = node.operands.iter().map(|value| &values[value][..]).collect();
        let op = match &node.op {
            Op::Constant(one) => &Op::Constant(Literal { bytes: one.bytes.clone(), splat: true }),
            op => op,
        };
        let results = compute(program, op, &of.iter().collect::<Vec<_>>(), &ins, &to.iter().collect::<Vec<_>>())?;
        values.extend(node.results.iter().copied().zip(results));
    }
    Ok(body.results.iter().map(|value| values[value].clone()).collect())
}

/// Sorts all operands along `dim` by what `body` says of their elements, those that are alike staying in their order.
fn sort(program: &Program, (dim, body): (usize, usize), of: &[&Shape], ins: &[&[u8]]) -> Result<Vec<Vec<u8>>, Error> {
    let mut lines = of[0].clone();
    let count = std::mem::replace(&mut lines.dims[dim], 1) as usize;
    let strides: Vec<Vec<usize>> = of.iter().map(|shape| strides(shape)).collect();
    let mut out: Vec<Vec<u8>> = ins.iter().map(|bytes| bytes.to_vec()).collect();
    let mut failed = None;
    indices(&lines.dims, |index| {
        let element = |nth: usize, at: usize| {
            let first = offset(index, &strides[nth]) + at * strides[nth][dim];
            first..first + of[nth].element.bytes()
        };
        let mut before = |a: usize, b: usize| -> bool {
            let pair = |nth: usize| [a, b].map(|at| ins[nth][element(nth, at)].to_vec());
            match each(program, body, (0..ins.len()).flat_map(pair).collect(), 1) {
                Ok(found) => found[0][0] != 0,
                Err(why) => {
                    failed.get_or_insert(why);
                    false
                }
            }
        };
        // Runs that are sorted become ones twice as long. What is before nothing, whatever it says, does no harm.
        let mut order: Vec<usize> = (0..count).collect();
        let mut run = 1;
        while run < count {
            let mut next = Vec::with_capacity(count);
            for pair in order.chunks(2 * run) {
                let (mut a, mut b) = pair.split_at(run.min(pair.len()));
                while let ([first, a_rest @ ..], [second, b_rest @ ..]) = (a, b) {
                    if before(*second, *first) {
                        next.push(*second);
                        b = b_rest;
                    } else {
                        next.push(*first);
                        a = a_rest;
                    }
                }
                next.extend(a.iter().chain(b));
            }
            order = next;
            run *= 2;
        }
        for (nth, out) in out.iter_mut().enumerate() {
            for (to, from) in order.iter().enumerate() {
                out[element(nth, to)].copy_from_slice(&ins[nth][element(nth, *from)]);
            }
        }
    });
    failed.map_or(Ok(out), Err)
}

/// Combines the elements along `dims` with `body`, for all results at once: its scalars stand for vectors with an
/// element for each.
fn reduce(
    program: &Program,
    (dims, body): (&[usize], usize),
    of: &[&Shape],
    ins: &[&[u8]],
    to: &[&Shape],
) -> Result<Vec<Vec<u8>>, Error> {
    let count = to[0].count();
    let mut held = Vec::with_capacity(to.len());
    for (to, start) in to.iter().zip(&ins[to.len()..]) {
        held.push(literal(&Literal { bytes: start.to_vec(), splat: true }, to)?);
    }
    let input = of[0];
    let kept: Vec<usize> = (0..input.dims.len()).filter(|dim| !dims.contains(dim)).collect();
    let extents = |dims: &[usize]| -> Vec<u64> { dims.iter().map(|dim| input.dims[*dim]).collect() };
    let mut failed = None;
    indices(&extents(dims), |over| {
        if failed.is_some() || count == 0 {
            return;
        }
        let mut step = || -> Result<Vec<Vec<u8>>, Error> {
            let mut args = std::mem::take(&mut held);
            for (of, bytes) in of.iter().zip(&ins[..to.len()]) {
                let (strides, size) = (strides(of), of.element.bytes());
                let first: usize = dims.iter().zip(over).map(|(dim, at)| *at as usize * strides[*dim]).sum();
                let mut elements = Vec::with_capacity(count * size);
                indices(&extents(&kept), |index| {
                    let at: usize = kept.iter().zip(index).map(|(dim, at)| *at as usize * strides[*dim]).sum();
                    elements.extend_from_slice(&bytes[first + at..][..size]);
                });
                args.push(elements);
            }
            each(program, body, args, count)
        };
        match step() {
            Ok(next) => held = next,
            Err(why) => failed = Some(why),
        }
    });
    failed.map_or(Ok(held), Err)
}

pub(crate) fn unary(op: Unary, of: Element, val: Number) -> Number {
    let float = |f: fn(f64) -> f64| Number::Float(f(val.float()));
    match (op, val) {
        (Unary::Abs, Number::Complex(re, im)) => Number::Float(re.hypot(im)),
        (Unary::Exp, Number::Complex(re, im)) => Number::Complex(re.exp() * im.cos(), re.exp() * im.sin()),
        (Unary::Log, Number::Complex(re, im)) => Number::Complex(re.hypot(im).ln(), im.atan2(re)),
        (Unary::Negate, Number::Complex(re, im)) => Number::Complex(-re, -im),
        (Unary::Imag, val) => Number::Float(val.complex().1),
        (Unary::Real, val) => Number::Float(val.complex().0),
        (Unary::Abs, Number::Int(val)) => Number::Int(val.wrapping_abs()),
        (Unary::Negate, Number::Int(val)) => Number::Int(val.wrapping_neg()),
        (Unary::Sign, Number::Int(val)) => Number::Int(val.signum()),
        (Unary::Not, val) => Number::Int(if of == Element::Pred { (val.int() == 0).into() } else { !val.int() }),
        (Unary::Popcnt | Unary::LeadingZeros, val) => {
            // As many bits as the type has: a negative number is held with more.
            let ones = u64::MAX >> (64 - of.width());
            let held = val.int() as u64 & ones;
            Number::Int(match op {
                Unary::Popcnt => held.count_ones(),
                _ => held.leading_zeros() - ones.leading_zeros(),
            }.into())
        }
        (Unary::IsFinite, val) => Number::Int(val.float().is_finite().into()),
        (Unary::Abs, _) => float(f64::abs),
        (Unary::Cbrt, _) => float(f64::cbrt),
        (Unary::Ceil, _) => float(f64::ceil),
        (Unary::Cosine, _) => float(f64::cos),
        (Unary::Exp, _) => float(f64::exp),
        (Unary::ExpMinusOne, _) => float(f64::exp_m1),
        (Unary::Exp2, _) => float(f64::exp2),
        (Unary::Log2, _) => float(f64::log2),
        (Unary::Floor, _) => float(f64::floor),
        (Unary::Log, _) => float(f64::ln),
        (Unary::LogPlusOne, _) => float(f64::ln_1p),
        (Unary::Logistic, _) => float(|val| 1.0 / (1.0 + (-val).exp())),
        (Unary::Negate, _) => float(|val| -val),
        (Unary::RoundAwayFromZero, _) => float(f64::round),
        (Unary::RoundEven, _) => float(f64::round_ties_even),
        (Unary::Rsqrt, _) => float(|val| 1.0 / val.sqrt()),
        (Unary::Sign, _) => float(|val| if val == 0.0 || val.is_nan() { val } else { val.signum() }),
        (Unary::Sine, _) => float(f64::sin),
        (Unary::Sqrt, _) => float(f64::sqrt),
        (Unary::Tan, _) => float(f64::tan),
        (Unary::Tanh, _) => float(f64::tanh),
    }
}

pub(crate) fn binary(op: Binary, of: Element, a: Number, b: Number) -> Number {
    match (a, b) {
        (Number::Int(a), Number::Int(b)) => Number::Int(match of.class() {
            Class::Pred => match op {
                Binary::Add | Binary::Or | Binary::Maximum => a | b,
                Binary::Multiply | Binary::And | Binary::Minimum => a & b,
                _ => a ^ b,
            },
            class => integers(op, class == Class::Unsigned, of, a, b),
        }),
        (Number::Complex(a, b), Number::Complex(c, d)) => match op {
            Binary::Add => Number::Complex(a + c, b + d),
            Binary::Subtract => Number::Complex(a - c, b - d),
            Binary::Multiply => Number::Complex(a * c - b * d, a * d + b * c),
            _ => {
                let square = c * c + d * d;
                Number::Complex((a * c + b * d) / square, (b * c - a * d) / square)
            }
        },
        (a, b) => {
            let (a, b) = (a.float(), b.float());
            // No number is neither more nor less than another, and zero is more than its negative.
            let larger = |a: f64, b: f64| if a > b || a == b && a.is_sign_positive() { a } else { b };
            Number::Float(match op {
                Binary::Add => a + b,
                Binary::Subtract => a - b,
                Binary::Multiply => a * b,
                Binary::Divide => a / b,
                Binary::Remainder => a % b,
                Binary::Power => a.powf(b),
                Binary::Atan2 => a.atan2(b),
                Binary::Complex => return Number::Complex(a, b),
                Binary::Maximum | Binary::Minimum if a.is_nan() || b.is_nan() => f64::NAN,
                Binary::Maximum => larger(a, b),
                _ => -larger(-a, -b),
            })
        }
    }
}

/// Arithmetic that wraps; what divides by zero is all ones, and leaves all there was.
fn integers(op: Binary, unsigned: bool, of: Element, a: i64, b: i64) -> i64 {
    let bits = u64::from(of.width());
    let shift = (b as u64) < bits;
    match op {
        Binary::Add => a.wrapping_add(b),
        Binary::Subtract => a.wrapping_sub(b),
        Binary::Multiply => a.wrapping_mul(b),
        Binary::Divide if b == 0 => -1,
        Binary::Remainder if b == 0 => a,
        Binary::Divide if unsigned => (a as u64 / b as u64) as i64,
        Binary::Remainder if unsigned => (a as u64 % b as u64) as i64,
        Binary::Divide => a.wrapping_div(b),
        Binary::Remainder => a.wrapping_rem(b),
        Binary::Maximum if unsigned => (a as u64).max(b as u64) as i64,
        Binary::Minimum if unsigned => (a as u64).min(b as u64) as i64,
        Binary::Maximum => a.max(b),
        Binary::Minimum => a.min(b),
        Binary::Power if !unsigned && b < 0 => match a {
            1 => 1,
            -1 => 1 - 2 * (b & 1),
            _ => 0,
        },
        Binary::Power => {
            let (mut result, mut base, mut left) = (1i64, a, b as u64);
            while left > 0 {
                if left & 1 == 1 {
                    result = result.wrapping_mul(base);
                }
                base = base.wrapping_mul(base);
                left >>= 1;
            }
            result
        }
        Binary::ShiftLeft => if shift { a << b } else { 0 },
        Binary::ShiftRightLogical => {
            // A negative number is held with more bits than its type has.
            let held = a as u64 & (u64::MAX >> (64 - bits));
            if shift { (held >> b) as i64 } else { 0 }
        }
        Binary::ShiftRightArithmetic => {
            let unused = 64 - bits;
            (a << unused >> unused) >> b.clamp(0, 63).max(if shift { 0 } else { 63 })
        }
        Binary::And => a & b,
        Binary::Or => a | b,
        Binary::Xor => a ^ b,
        // Only floats have these, which was checked when the program was read.
        Binary::Atan2 | Binary::Complex => 0,
    }
}

pub(crate) fn compare(op: Compare, of: Element, a: Number, b: Number) -> bool {
    use std::cmp::Ordering::{Equal, Greater, Less};
    let order = match (a, b) {
        (Number::Int(a), Number::Int(b)) if of.class() == Class::Unsigned => Some((a as u64).cmp(&(b as u64))),
        (Number::Int(a), Number::Int(b)) => Some(a.cmp(&b)),
        (Number::Complex(..), _) => (a == b).then_some(Equal),
        (a, b) => a.float().partial_cmp(&b.float()),
    };
    match op {
        Compare::Eq => order == Some(Equal),
        Compare::Ne => order != Some(Equal),
        Compare::Ge => matches!(order, Some(Greater | Equal)),
        Compare::Gt => order == Some(Greater),
        Compare::Le => matches!(order, Some(Less | Equal)),
        Compare::Lt => order == Some(Less),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Types of fewer bits than a byte wrap, shift and count as if they were bytes with the rest cut off.
    #[test]
    fn small_integers_have_only_their_own_bits() {
        for (of, bits, signed) in
            [(Element::S2, 2, true), (Element::U2, 2, false), (Element::S4, 4, true), (Element::U4, 4, false)]
        {
            let mask = (1i64 << bits) - 1;
            // The same bits as a number with a sign, and as this type has them.
            let sign = |val: i64| (val & mask) - if val >> (bits - 1) & 1 == 1 { mask + 1 } else { 0 };
            let own = |val: i64| if signed { sign(val) } else { val & mask };
            let stored = |val: Number| {
                let mut byte = [0];
                val.write(of, &mut byte);
                Number::read(of, &byte).int()
            };
            for a in 0..=mask {
                let one = |op| stored(unary(op, of, Number::Int(own(a))));
                assert_eq!(one(Unary::Popcnt), own(a.count_ones().into()), "{of} {a}");
                assert_eq!(one(Unary::LeadingZeros), own(i64::from(a.leading_zeros()) - 64 + bits), "{of} {a}");
                assert_eq!(one(Unary::Not), own(!a), "{of} {a}");
                assert_eq!(one(Unary::Negate), own(-a), "{of} {a}");
                for b in 0..=mask {
                    let two = |op| stored(binary(op, of, Number::Int(own(a)), Number::Int(own(b))));
                    // A shift by a negative number is one by all bits.
                    let by = if own(b) < 0 { bits } else { b.min(bits) };
                    assert_eq!(two(Binary::ShiftRightLogical), own(a >> by), "{of} {a} {b}");
                    assert_eq!(two(Binary::ShiftRightArithmetic), own(sign(a) >> by), "{of} {a} {b}");
                    assert_eq!(two(Binary::ShiftLeft), own(a << by), "{of} {a} {b}");
                    assert_eq!(two(Binary::Multiply), own(a * b), "{of} {a} {b}");
                    assert_eq!(two(Binary::Subtract), own(a - b), "{of} {a} {b}");
                    if b != 0 {
                        assert_eq!(two(Binary::Divide), own(own(a) / own(b)), "{of} {a} {b}");
                    }
                }
            }
        }
    }
}
