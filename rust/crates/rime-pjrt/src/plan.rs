//! What a compiled program holds of memory and when, as JSON for a planner to price what it would free: Dew's, which
//! reads it of the bytes an executable is serialized as.
//!
//! The steps are in the order they run, a loop's turn between its start and its end. Each tensor says its bytes, shape
//! and type, whose it is, the steps between which it holds something, and where what it holds was made: the name JAX
//! gave the place, the file and line of the source, and the names `checkpoint_name` gave it. Each loop says the tensors
//! of its state that each turn writes a row of, as a scan stacks what its turns make.

use std::collections::HashMap;

use crate::Error;
use crate::compile::{Action, Compiled, Step, Tensor};
use crate::number::Element;
use crate::program::{Origin, Space, Value};

/// Memory plan for PJRT bytes or the IFRT serialization returned by
/// `client.serialize_executable` on a loaded JAX executable.
pub fn plan(bytes: &[u8]) -> Result<String, Error> {
    let compiled = crate::serial::for_plan(bytes)?;
    Ok(json(&of(&compiled)))
}

/// What a program holds of memory and when.
#[derive(Debug)]
pub(crate) struct Plan {
    /// The bytes of the workspace that its plan packs its temporaries into, with the buffers of its exchanges apart on
    /// a device ([`Compiled::workspace`](crate::compile::Compiled)).
    pub(crate) temporary_bytes: u64,
    pub(crate) steps: Vec<Said>,
    pub(crate) tensors: Vec<Held>,
    pub(crate) loops: Vec<Looped>,
}

/// A step, its tensors by number.
#[derive(Debug, Default)]
pub(crate) struct Said {
    pub(crate) kind: &'static str,
    pub(crate) reads: Vec<usize>,
    pub(crate) writes: Vec<usize>,
    /// Values consumed by the computation, excluding scheduling edges
    /// and the destination pointer of an in-place fill.
    pub(crate) data_reads: Vec<usize>,
    pub(crate) fills: Vec<usize>,
    definitions: Vec<(usize, Value)>,
    write_names: Vec<Option<String>>,
}

/// A tensor: its bytes, shape and XLA's name of its type; whose it is (a parameter's or output's, by number, or the
/// program's own, a library kernel's scratch among those); the first and last steps that use it; and its origin.
#[derive(Debug)]
pub(crate) struct Held {
    pub(crate) storage: usize,
    pub(crate) memory_space: Space,
    pub(crate) in_workspace: bool,
    pub(crate) bytes: usize,
    pub(crate) shape: Vec<u64>,
    pub(crate) dtype: String,
    pub(crate) kind: &'static str,
    pub(crate) number: Option<usize>,
    pub(crate) used: Option<(usize, usize)>,
    pub(crate) origin: Origin,
    pub(crate) lifetimes: Vec<Lifetime>,
}

/// One logical occupant of a storage root, inclusive at both ends.
#[derive(Clone, Debug)]
pub(crate) struct Lifetime {
    pub(crate) storage: usize,
    pub(crate) first: usize,
    pub(crate) last: usize,
    pub(crate) origin: Origin,
    pub(crate) complete: bool,
}

/// A loop: the steps that start and end it, and the tensors of its state that each turn writes a row of.
#[derive(Debug)]
pub(crate) struct Looped {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) stacked: Vec<usize>,
    complete: Vec<bool>,
    pub(crate) stack_lifetimes: Vec<Lifetime>,
}

/// The plan of `compiled`.
pub(crate) fn of(compiled: &Compiled) -> Plan {
    let (mut steps, mut loops, mut scratch) = (Vec::new(), Vec::new(), Vec::new());
    flatten(compiled, &compiled.steps, &mut steps, &mut loops, &mut scratch);
    // The lifetime of a backing allocation includes every read of its
    // views. Record intervals in the same traversal for all tensors.
    let mut kinds = vec![("temporary", None); compiled.tensors.len()];
    for id in scratch { kinds[id] = ("workspace", None); }
    for (nth, &id) in compiled.outputs.iter().enumerate() { kinds[id] = ("output", Some(nth)); }
    for (nth, &id) in compiled.inputs.iter().enumerate() { kinds[id] = ("parameter", Some(nth)); }
    let mut uses = vec![None; kinds.len()];
    for (at, step) in steps.iter().enumerate() {
        for &id in step.reads.iter().chain(&step.writes) {
            uses[id].get_or_insert((at, at)).1 = at;
            if let Some((root, _)) = compiled.tensors[id].within {
                uses[root].get_or_insert((at, at)).1 = at;
            }
        }
    }
    let mut lifetimes = occupants(compiled, &steps, &loops);
    for scan in &mut loops {
        for (&root, &complete) in scan.stacked.iter().zip(&scan.complete) {
            let here = lifetimes[root].iter().find(|v| v.first <= scan.start && scan.end <= v.last);
            let mut lifetime = here.expect("the owning loop spans all of its stack writes").clone();
            lifetime.complete = complete;
            scan.stack_lifetimes.push(lifetime);
        }
    }
    let tensors = (compiled.tensors.iter().enumerate())
        .map(|(nth, tensor)| {
            let (kind, number) = kinds[nth];
            let lifetimes = std::mem::take(&mut lifetimes[nth]);
            let used = lifetimes.first().zip(lifetimes.last()).map(|(a, b)| (a.first, b.last)).or(uses[nth]);
            let storage = Tensor::root(&compiled.tensors, nth);
            let (bytes, shape) = (tensor.shape.bytes(), tensor.shape.dims.clone());
            let (dtype, origin) = (xla_name(tensor.shape.element), tensor.origin.clone().unwrap_or_default());
            let root = &compiled.tensors[storage];
            let (memory_space, in_workspace) = (root.space, root.in_workspace);
            Held { storage, memory_space, in_workspace, bytes, shape, dtype, kind, number, used, origin, lifetimes }
        })
        .collect();
    Plan { temporary_bytes: compiled.workspace, steps, tensors, loops }
}

/// Account for all external roots of a loop over its entire duration.
/// Its internal slots live only in their turn. A fresh whole write can
/// start a new lifetime after sharing or replay renames an allocation.
fn occupants(compiled: &Compiled, steps: &[Said], loops: &[Looped]) -> Vec<Vec<Lifetime>> {
    let mut lives = vec![Vec::<Lifetime>::new(); compiled.tensors.len()];
    let entered: HashMap<_, _> = loops.iter().map(|l| (l.start, l)).collect();
    let storage = |id| Tensor::root(&compiled.tensors, id);
    for (at, step) in steps.iter().enumerate() {
        let outer = entered.get(&at);
        let last = outer.map_or(at, |l| l.end);
        let producer = &steps[last];
        let mut roots = HashMap::<usize, (bool, Option<usize>)>::new();
        for &id in &step.reads { roots.entry(storage(id)).or_default().0 = true; }
        for (i, &id) in producer.writes.iter().enumerate() {
            let root = storage(id);
            let (read, write) = roots.entry(root).or_default();
            if id != root { *read = true; }
            *write = Some(i);
        }
        for (root, (read, output)) in roots {
            let versions = &mut lives[root];
            // The parent summary already covered this access, including
            // the structural marker at the end of the loop.
            if versions.last().is_some_and(|v| v.last >= at) { continue; }
            let stack = outer.and_then(|l| l.stacked.iter().position(|&s| s == root).map(|i| l.complete[i]));
            let origin = output.and_then(|i| producer.definitions.iter().find(|(pos, _)| *pos == i))
                .and_then(|(_, source)| compiled.program.origins.get(source));
            let tensor = &compiled.tensors[root];
            if versions.is_empty() || tensor.in_workspace && (!read || stack == Some(true)) {
                let initial = versions.is_empty().then_some(tensor.origin.as_ref()).flatten();
                let origin = origin.or(initial).cloned().unwrap_or_default();
                versions.push(Lifetime { storage: root, first: at, last, origin, complete: stack == Some(true) });
            } else if let Some(current) = versions.last_mut() {
                current.last = last;
                if stack == Some(false) { current.complete = false; }
            }
        }
    }
    lives
}

/// Adds `steps` to `said` in the order they run, a loop's turn between its start and its end: each loop to `loops`, and
/// the tensors that only a kernel's launches use to `scratch`.
fn flatten(compiled: &Compiled, steps: &[Step], said: &mut Vec<Said>, loops: &mut Vec<Looped>, scratch: &mut Vec<usize>) {
    let storage = |id| Tensor::root(&compiled.tensors, id);
    for step in steps {
        let (reads, writes) = (step.reads.clone(), step.writes.clone());
        let mut write_names = vec![None; writes.len()];
        for &(index, source) in &step.definitions {
            if let Some(dest) = write_names.get_mut(index) {
                *dest = compiled.program.origins.get(&source).and_then(|o| o.name.clone());
            }
        }
        let mut fills = Vec::new();
        let mut data_reads = reads.clone();
        let kind = match &step.action {
            Action::Launch(kernel) => {
                scratch.extend(&step.writes[step.writes.len() - kernel.scratch.len()..]);
                if !kernel.fill_inputs.is_empty() {
                    data_reads = reads.iter().enumerate().filter_map(|(i, &id)| {
                        if kernel.fill_inputs.contains(&i) {
                            fills.push(storage(id));
                            None
                        } else {
                            Some(id)
                        }
                    }).collect();
                }
                if matches!(kernel.name.as_str(), "loops" | "sort") { "kernel" } else { "library" }
            }
            Action::Define(_) => "kernel",
            Action::Copy => "copy",
            Action::Zero => {
                fills.extend(writes.iter().copied().map(storage));
                "copy"
            }
            Action::Exchange(..) | Action::Peer(..) | Action::Land { .. } => "exchange",
            Action::Transfer { .. } => "transfer",
            Action::Barrier => {
                data_reads.clear();
                "barrier"
            }
            Action::Loop { steps, stacks, .. } => {
                let start = said.len();
                said.push(Said { kind: "loop_start", reads, ..Said::default() });
                flatten(compiled, steps, said, loops, scratch);
                let (stacked, complete) = stacks.iter().map(|s| (storage(s.tensor), s.complete)).unzip();
                loops.push(Looped { start, end: said.len(), stacked, complete, stack_lifetimes: Vec::new() });
                said.push(Said { kind: "loop_end", writes, write_names, definitions: step.definitions.clone(), ..Said::default() });
                continue;
            }
        };
        let data = |&id: &usize| compiled.tensors[id].shape.bytes() != 0;
        data_reads.retain(data);
        fills.retain(data);
        said.push(Said { kind, reads, writes, write_names, data_reads, fills, definitions: step.definitions.clone() });
    }
}

/// `plan` as JSON, its steps and tensors by their numbers.
pub(crate) fn json(plan: &Plan) -> String {
    let list = |items: Vec<String>| items.join(", ");
    let steps = plan.steps.iter().map(|Said { kind, reads, writes, data_reads, fills, write_names, .. }| {
        let name = write_names.iter().flatten().next().map_or_else(|| "null".to_owned(), |name| quoted(name));
        let names = list(write_names.iter().map(|n| n.as_deref().map_or_else(|| "null".to_owned(), quoted)).collect());
        format!("{{\"kind\": \"{kind}\", \"reads\": {reads:?}, \"writes\": {writes:?}, \
                   \"data_reads\": {data_reads:?}, \"fills\": {fills:?}, \"name\": {name}, \"write_names\": [{names}]}}")
    });
    let lifetimes = |all: &[Lifetime]| list(all.iter().map(|v| {
        let Lifetime { storage, first, last, origin, complete } = v;
        format!("{{\"storage\": {storage}, \"first\": {first}, \"last\": {last}, \"complete\": {complete}, {}}}", provenance(origin))
    }).collect());
    let tensors = plan.tensors.iter().map(|held| {
        let Held { storage, memory_space, in_workspace, bytes, shape, dtype, kind, number, used, origin, lifetimes: spans } = held;
        let memory_space = memory_space.name();
        let (first, last) = (used.map(|(first, _)| first), used.map(|(_, last)| last));
        format!(
            "{{\"bytes\": {bytes}, \"shape\": {shape:?}, \"dtype\": \"{dtype}\", \"kind\": \"{kind}\", \"number\": {}, \
             \"first\": {}, \"last\": {}, {}, \"storage\": {storage}, \"memory_space\": \"{memory_space}\", \
             \"in_workspace\": {in_workspace}, \"lifetimes\": [{}]}}",
            or_null(*number), or_null(first), or_null(last), provenance(origin), lifetimes(spans),
        )
    });
    let loops = plan.loops.iter().map(|Looped { start, end, stacked, stack_lifetimes, .. }| {
        format!("{{\"start\": {start}, \"end\": {end}, \"stacked\": {stacked:?}, \"stack_lifetimes\": [{}]}}",
            lifetimes(stack_lifetimes))
    });
    format!(
        "{{\"format\": 1, \"temporary_bytes\": {}, \"steps\": [{}], \"tensors\": [{}], \"loops\": [{}]}}",
        plan.temporary_bytes,
        list(steps.collect()),
        list(tensors.collect()),
        list(loops.collect()),
    )
}

fn provenance(origin: &Origin) -> String {
    let Origin { name, source, names } = origin;
    let source = source.as_ref().map(|(file, line)| format!("{file}:{line}"));
    format!(
        "\"name\": {}, \"source\": {}, \"names\": [{}]",
        name.as_deref().map_or_else(|| "null".to_owned(), quoted),
        source.as_deref().map_or_else(|| "null".to_owned(), quoted),
        names.iter().map(|name| quoted(name)).collect::<Vec<_>>().join(", "),
    )
}

fn or_null(number: Option<usize>) -> String {
    number.map_or_else(|| "null".to_owned(), |number| number.to_string())
}

/// `text` as a JSON string.
fn quoted(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for each in text.chars() {
        match each {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            each if u32::from(each) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(each))),
            each => out.push(each),
        }
    }
    out.push('"');
    out
}

/// XLA's name of `element`, its `PrimitiveType` in lower case, as Dew names types.
fn xla_name(element: Element) -> String {
    let name = element.name();
    match element {
        Element::Pred => "pred".to_owned(),
        Element::C64 => "c64".to_owned(),
        Element::C128 => "c128".to_owned(),
        _ => match (name.strip_prefix("ui"), name.strip_prefix('i')) {
            (Some(bits), _) => format!("u{bits}"),
            (None, Some(bits)) => format!("s{bits}"),
            _ => name.to_lowercase(),
        },
    }
}
