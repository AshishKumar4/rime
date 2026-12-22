//! Turns a program into operations in an order that need not be kept, with a place for everything they compute.
//!
//! What a caller runs is `main` with its calls written out ([`flatten`]). On a device that runs Rime's kernels,
//! composites Rime knows and plain matrix products stay whole and become kernels; the rest is their definition.
//! [`rime_graph`] then finds which operations need their order and packs what only they see, and its checker
//! accepts the plan before anything runs by it.

use std::collections::{BTreeSet, HashMap};

use rime_canon::framing::to_hex;
use rime_graph::{Access, AccessKind, Memory, Plan};
use rime_xla::wire::DeviceTarget;

use crate::Error;
use crate::eval::literal;
use crate::fingerprint::fingerprint;
use crate::kernel::{Found, Kernel};
use crate::options::Options;
use crate::program::{Composite, Node, Op, Program, Shape, Value};

/// What programs are compiled for.
#[derive(Clone, Debug, Default)]
pub struct Target {
    /// The device whose kernels to use, and the only thing to use; `None` where every operation is computed by its
    /// definition.
    pub device: Option<DeviceTarget>,
    /// Devices that programs can run on.
    pub devices: Vec<i64>,
}

/// A program ready to run.
#[derive(Debug)]
pub struct Compiled {
    pub program: Program,
    pub steps: Vec<Step>,
    /// What each step reads and writes, and where: `tensors` are numbered as in [`Step`].
    pub graph: rime_graph::Program,
    pub plan: Plan,
    pub tensors: Vec<Tensor>,
    /// The tensor of each argument and of each result.
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    /// The result that takes over each argument's memory, where one does.
    pub aliases: Vec<Option<usize>>,
    /// The same for the same program, options and target, whatever its values are called.
    pub fingerprint: String,
}

impl Compiled {
    /// The shapes of its results. One that takes over an argument's memory has as many bytes, and may be of another
    /// shape and type.
    pub fn results(&self) -> impl ExactSizeIterator<Item = &Shape> {
        self.program.body_of(self.program.main).results.iter().map(|value| &self.program.values[*value])
    }
}

/// Memory that steps work on.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Shape,
    /// What it holds before any step, unless that is up to the caller.
    pub constant: Option<crate::program::Literal>,
}

impl Tensor {
    /// Its elements in row-major order, where they are the same in every run.
    pub fn content(&self) -> Result<Option<Vec<u8>>, Error> {
        self.constant.as_ref().map(|constant| literal(constant, &self.shape)).transpose()
    }
}

/// One operation, or one kernel, and the tensors it works on.
#[derive(Debug)]
pub struct Step {
    pub action: Action,
    pub reads: Vec<usize>,
    pub writes: Vec<usize>,
}

#[derive(Debug)]
pub enum Action {
    /// Computed by its definition.
    Define(Node),
    Launch(Box<Kernel>),
    /// The one tensor it reads becomes the one it writes.
    Copy,
}

/// Compiles `program` for `target`.
pub fn compile(program: Program, options: &Options, target: &Target) -> Result<Compiled, Error> {
    let copies = u64::from(options.replicas) * u64::from(options.partitions);
    if copies != 1 || program.replicas != 1 || program.partitions != 1 {
        let (replicas, partitions) =
            (options.replicas.max(program.replicas), options.partitions.max(program.partitions));
        return Err(Error::unimplemented(format!("programs for {replicas} replicas of {partitions} partitions")));
    }
    if let Some(device) = options.devices.iter().find(|device| !target.devices.contains(device)) {
        return Err(Error::invalid(format!("the program is for device {device}, which there is none of")));
    }
    let unknown = program.unknown();
    if !unknown.is_empty() {
        return Err(Error::unimplemented(format!("these operations: {}", unknown.join(", "))));
    }
    let fingerprint = to_hex(&fingerprint(&program, options, target));
    let flat = flatten(program, target)?;
    let mut compiled = place(flat, fingerprint)?;
    compiled.plan = rime_graph::plan(&compiled.graph).map_err(|why| match why {
        rime_graph::PlanError::TooLarge => Error::exhausted(why.to_string()),
        _ => Error::internal(format!("the program has no plan: {why}")),
    })?;
    rime_graph::check(&compiled.graph, &compiled.plan)
        .map_err(|why| Error::internal(format!("the plan of the program is wrong: {why}")))?;
    Ok(compiled)
}

/// `main` without its calls.
struct Flat {
    program: Program,
    nodes: Vec<Placed>,
    results: Vec<Value>,
}

/// An operation of `main`.
struct Placed {
    node: Node,
    /// The values that its bodies know as `node.captures`, which are those of the function they were written in.
    captured: Vec<Value>,
    kernel: Option<Box<Kernel>>,
}

impl Placed {
    fn reads(&self) -> impl Iterator<Item = &Value> {
        self.node.operands.iter().chain(&self.captured)
    }
}

/// Writes out the calls of `main`, and the composites that no kernel computes, until none is left.
fn flatten(mut program: Program, target: &Target) -> Result<Flat, Error> {
    /// Operations of one function still to be written out, with what its values are called outside.
    struct Open {
        nodes: std::vec::IntoIter<Node>,
        names: HashMap<Value, Value>,
        /// The function's results, and the values they become.
        results: Vec<(Value, Value)>,
    }
    let main = program.body_of(program.main).clone();
    let mut results = main.results;
    let mut open = vec![Open { nodes: main.nodes.into_iter(), names: HashMap::new(), results: Vec::new() }];
    let mut nodes = Vec::new();
    // Values that are others by another name: what a call returns.
    let mut same: HashMap<Value, Value> = HashMap::new();
    let (mut refused, mut without) = (BTreeSet::new(), BTreeSet::new());
    while let Some(around) = open.last_mut() {
        let Some(mut node) = around.nodes.next() else {
            for (inside, outside) in std::mem::take(&mut around.results) {
                let named = around.names.get(&inside).copied().unwrap_or(inside);
                same.insert(outside, same.get(&named).copied().unwrap_or(named));
            }
            open.pop();
            continue;
        };
        let inside = open.len() > 1;
        let Some(around) = open.last_mut() else {
            break;
        };
        let outside = |value: &Value| {
            let named = around.names.get(value).copied().unwrap_or(*value);
            same.get(&named).copied().unwrap_or(named)
        };
        let captured = node.captures.iter().map(outside).collect();
        node.operands = node.operands.iter().map(outside).collect();
        // Each time a function is written out its values are new ones.
        for value in node.results.iter_mut().filter(|_| inside) {
            program.values.push(program.values[*value].clone());
            let new = program.values.len() - 1;
            around.names.insert(*value, new);
            *value = new;
        }
        if let Some(device) = &target.device {
            match Kernel::for_node(&program, &node, device)? {
                Found::Kernel(kernel) => {
                    nodes.push(Placed { node, captured, kernel: Some(kernel) });
                    continue;
                }
                // Its definition may do without, and is what is refused where it does not.
                Found::Nothing(why) => without.extend(why),
            }
        }
        match node.op {
            Op::Call { function } | Op::Composite(Composite { function, .. }) => {
                let body = program.body_of(function).clone();
                let names = body.args.iter().copied().zip(node.operands).collect();
                let results = body.results.into_iter().zip(node.results).collect();
                open.push(Open { nodes: body.nodes.into_iter(), names, results });
            }
            Op::Same => same.extend(node.results.into_iter().zip(node.operands)),
            _ => {
                if target.device.is_some() && !matches!(node.op, Op::Constant(_) | Op::Reshape | Op::Bitcast) {
                    refused.insert(name_of(&program, &node));
                }
                nodes.push(Placed { node, captured, kernel: None });
            }
        }
    }
    if !refused.is_empty() {
        let refused: Vec<String> = without.into_iter().chain(refused).collect();
        return Err(Error::unimplemented(format!("these operations on this device: {}", refused.join(", "))));
    }
    for value in &mut results {
        *value = same.get(value).copied().unwrap_or(*value);
    }
    Ok(Flat { program, nodes, results })
}

/// An operation and its shapes, for whoever has to do without it.
fn name_of(program: &Program, node: &Node) -> String {
    let shapes = |values: &[Value]| -> String {
        let shown = values.iter().map(|value| {
            let Shape { element, dims } = &program.values[*value];
            let dims: String = dims.iter().map(|size| format!("{size}x")).collect();
            format!("{dims}{element}")
        });
        shown.collect::<Vec<_>>().join(", ")
    };
    let op = format!("{:?}", node.op);
    let op = op.split([' ', '{', '(']).next().unwrap_or_default().to_lowercase();
    let op = match &node.op {
        Op::Unary(op) => format!("{op:?}").to_lowercase(),
        Op::Binary(op) => format!("{op:?}").to_lowercase(),
        _ => op,
    };
    format!("{op} of ({}) into ({})", shapes(&node.operands), shapes(&node.results))
}

/// Gives every value that is used a tensor, and says what each step does with them.
fn place(flat: Flat, fingerprint: String) -> Result<Compiled, Error> {
    let Flat { program, mut nodes, results } = flat;
    // What no result needs is not computed.
    let mut needed: BTreeSet<Value> = results.iter().copied().collect();
    let mut used = Vec::with_capacity(nodes.len());
    for placed in nodes.iter().rev() {
        let use_it = placed.node.results.iter().any(|value| needed.contains(value));
        if use_it {
            needed.extend(placed.reads());
        }
        used.push(use_it);
    }
    used.reverse();
    let mut used = used.into_iter();
    nodes.retain(|_| used.next().unwrap_or(false));

    let params = program.body_of(program.main).args.clone();
    let mut tensors: Vec<Tensor> = Vec::new();
    let mut memory = Vec::new();
    let mut of: HashMap<Value, usize> = HashMap::new();
    let mut add = |shape: &Shape, constant, place| {
        tensors.push(Tensor { shape: shape.clone(), constant });
        memory.push(place);
        tensors.len() - 1
    };
    for param in &params {
        of.insert(*param, add(&program.values[*param], None, Memory::Elsewhere));
    }
    let inputs: Vec<usize> = params.iter().map(|param| of[param]).collect();
    let computed: BTreeSet<Value> = nodes
        .iter()
        .filter(|placed| !matches!(placed.node.op, Op::Constant(_)))
        .flat_map(|placed| placed.node.results.iter().copied())
        .collect();
    // A result is computed where the caller wants it, unless it is also something else.
    let mut copies = Vec::new();
    let mut outputs = Vec::with_capacity(results.len());
    let mut aliases = vec![None; params.len()];
    for (nth, value) in results.iter().enumerate() {
        let alias = program.main().params.iter().position(|param| param.alias == Some(nth));
        let own = computed.contains(value) && !of.contains_key(value);
        let alias = alias.filter(|param| {
            own && !results.contains(&params[*param]) && only_read_before(&nodes, params[*param], *value)
        });
        let tensor = match alias {
            Some(param) => {
                aliases[param] = Some(nth);
                inputs[param]
            }
            None => add(&program.values[*value], None, Memory::Elsewhere),
        };
        if own {
            of.insert(*value, tensor);
        } else {
            copies.push((*value, tensor));
        }
        outputs.push(tensor);
    }
    let mut steps = Vec::with_capacity(nodes.len() + copies.len());
    let mut ops = Vec::with_capacity(nodes.len() + copies.len());
    let read = |tensor| Access { tensor, kind: AccessKind::Read };
    let write = |tensor| Access { tensor, kind: AccessKind::Write { reads: false, all: true } };
    for placed in nodes {
        let mut reads: Vec<usize> = placed.reads().map(|value| of[value]).collect();
        let Placed { node, kernel, .. } = placed;
        if let Op::Constant(literal) = node.op {
            let shape = &program.values[node.results[0]];
            of.insert(node.results[0], add(shape, Some(literal), Memory::Elsewhere));
            continue;
        }
        let mut writes = Vec::with_capacity(node.results.len());
        for value in &node.results {
            let tensor = *of.entry(*value).or_insert_with(|| {
                let shape = &program.values[*value];
                let bytes = shape.bytes() as u64;
                add(shape, None, Memory::Workspace { bytes, least: bytes })
            });
            writes.push(tensor);
        }
        let updates = kernel.as_ref().map_or(&[][..], |kernel| &kernel.updates);
        for (result, operand) in updates {
            // A kernel that adds into an operand is given a copy of it, where its result is wanted.
            let (from, to) = (reads[*operand], writes[*result]);
            steps.push(Step { action: Action::Copy, reads: vec![from], writes: vec![to] });
            ops.push(vec![read(from), write(to)]);
            reads[*operand] = to;
        }
        let only_read = reads.iter().copied().filter(|tensor| !writes.contains(tensor));
        let mut accesses: Vec<Access> = only_read.map(read).collect();
        accesses.extend(writes.iter().map(|tensor| Access {
            tensor: *tensor,
            kind: AccessKind::Write { reads: reads.contains(tensor), all: true },
        }));
        ops.push(accesses);
        let action = match (kernel, &node.op) {
            (Some(kernel), _) => Action::Launch(kernel),
            (None, Op::Reshape | Op::Bitcast) => Action::Copy,
            (None, _) => Action::Define(node),
        };
        steps.push(Step { action, reads, writes });
    }
    for (value, tensor) in copies {
        let from = of[&value];
        ops.push(vec![read(from), write(tensor)]);
        steps.push(Step { action: Action::Copy, reads: vec![from], writes: vec![tensor] });
    }
    let graph = rime_graph::Program { tensors: memory, ops };
    let bound = rime_graph::Bound { tensors: Vec::new(), bytes: 0 };
    let plan = Plan { waits: Vec::new(), offsets: Vec::new(), bytes: 0, bound };
    Ok(Compiled { program, steps, graph, plan, tensors, inputs, outputs, aliases, fingerprint })
}

/// Whether nothing reads `param` once the operation that computes `result` starts, so that the result can go where
/// the argument is.
fn only_read_before(nodes: &[Placed], param: Value, result: Value) -> bool {
    let writer = nodes.iter().position(|placed| placed.node.results.contains(&result));
    writer.is_some_and(|writer| !nodes[writer..].iter().any(|placed| placed.reads().any(|value| *value == param)))
}
