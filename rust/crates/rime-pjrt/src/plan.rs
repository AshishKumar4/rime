//! What a compiled program holds of memory and when, as JSON for a planner to price what it would free: Dew's, which
//! reads it of the bytes an executable is serialized as.
//!
//! The steps are in the order they run, a loop's turn between its start and its end. Each tensor says its bytes, shape
//! and type, whose it is, the steps between which it holds something, and where what it holds was made: the name JAX
//! gave the place, the file and line of the source, and the names `checkpoint_name` gave it. Each loop says the tensors
//! of its state that each turn writes a row of, as a scan stacks what its turns make.

use crate::Error;
use crate::compile::{Action, Compiled, Step, Tensor};
use crate::number::Element;
use crate::program::Origin;

/// The JSON of what the executable serialized as `bytes` holds of memory.
pub fn plan(bytes: &[u8]) -> Result<String, Error> {
    let (compiled, _, _) = crate::serial::whole(bytes)?;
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
#[derive(Debug)]
pub(crate) struct Said {
    pub(crate) kind: &'static str,
    pub(crate) reads: Vec<usize>,
    pub(crate) writes: Vec<usize>,
}

/// A tensor: its bytes, shape and XLA's name of its type; whose it is (a parameter's or output's, by number, or the
/// program's own, a library kernel's scratch among those); the first and last steps that use it; and its origin.
#[derive(Debug)]
pub(crate) struct Held {
    pub(crate) storage: usize,
    pub(crate) bytes: usize,
    pub(crate) shape: Vec<u64>,
    pub(crate) dtype: String,
    pub(crate) kind: &'static str,
    pub(crate) number: Option<usize>,
    pub(crate) used: Option<(usize, usize)>,
    pub(crate) origin: Origin,
}

/// A loop: the steps that start and end it, and the tensors of its state that each turn writes a row of.
#[derive(Debug)]
pub(crate) struct Looped {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) stacked: Vec<usize>,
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
    let tensors = (compiled.tensors.iter().enumerate())
        .map(|(nth, tensor)| {
            let (kind, number) = kinds[nth];
            let used = uses[nth];
            let storage = Tensor::root(&compiled.tensors, nth);
            let (bytes, shape) = (tensor.shape.bytes(), tensor.shape.dims.clone());
            let (dtype, origin) = (xla_name(tensor.shape.element), tensor.origin.clone().unwrap_or_default());
            Held { storage, bytes, shape, dtype, kind, number, used, origin }
        })
        .collect();
    Plan { temporary_bytes: compiled.workspace, steps, tensors, loops }
}

/// Adds `steps` to `said` in the order they run, a loop's turn between its start and its end: each loop to `loops`, and
/// the tensors that only a kernel's launches use to `scratch`.
fn flatten(compiled: &Compiled, steps: &[Step], said: &mut Vec<Said>, loops: &mut Vec<Looped>, scratch: &mut Vec<usize>) {
    for step in steps {
        let (reads, writes) = (step.reads.clone(), step.writes.clone());
        let kind = match &step.action {
            Action::Launch(kernel) => {
                scratch.extend(&step.writes[step.writes.len() - kernel.scratch.len()..]);
                if matches!(kernel.name.as_str(), "loops" | "sort") { "kernel" } else { "library" }
            }
            Action::Define(_) => "kernel",
            Action::Copy | Action::Zero => "copy",
            Action::Exchange(..) | Action::Peer(..) => "exchange",
            Action::Transfer { .. } => "transfer",
            Action::Barrier => "barrier",
            Action::Loop { steps, .. } => {
                let start = said.len();
                said.push(Said { kind: "loop_start", reads, writes: Vec::new() });
                flatten(compiled, steps, said, loops, scratch);
                let stacked = writes.iter().copied().filter(|tensor| compiled.stacked.contains(tensor)).collect();
                loops.push(Looped { start, end: said.len(), stacked });
                said.push(Said { kind: "loop_end", reads: Vec::new(), writes });
                continue;
            }
        };
        said.push(Said { kind, reads, writes });
    }
}

/// `plan` as JSON, its steps and tensors by their numbers.
pub(crate) fn json(plan: &Plan) -> String {
    let list = |items: Vec<String>| items.join(", ");
    let steps = plan.steps.iter().map(|Said { kind, reads, writes }| {
        format!("{{\"kind\": \"{kind}\", \"reads\": {reads:?}, \"writes\": {writes:?}}}")
    });
    let tensors = plan.tensors.iter().map(|held| {
        let Held { storage, bytes, shape, dtype, kind, number, used, origin } = held;
        let Origin { name, source, names } = origin;
        let (first, last) = (used.map(|(first, _)| first), used.map(|(_, last)| last));
        let source = source.as_ref().map(|(file, line)| format!("{file}:{line}"));
        format!(
            "{{\"bytes\": {bytes}, \"shape\": {shape:?}, \"dtype\": \"{dtype}\", \"kind\": \"{kind}\", \"number\": {}, \
             \"first\": {}, \"last\": {}, \"name\": {}, \"source\": {}, \"names\": [{}], \"storage\": {storage}}}",
            or_null(*number),
            or_null(first),
            or_null(last),
            name.as_deref().map_or_else(|| "null".to_owned(), quoted),
            source.as_deref().map_or_else(|| "null".to_owned(), quoted),
            list(names.iter().map(|name| quoted(name)).collect()),
        )
    });
    let loops = (plan.loops.iter())
        .map(|Looped { start, end, stacked }| format!("{{\"start\": {start}, \"end\": {end}, \"stacked\": {stacked:?}}}"));
    format!(
        "{{\"format\": 1, \"temporary_bytes\": {}, \"steps\": [{}], \"tensors\": [{}], \"loops\": [{}]}}",
        plan.temporary_bytes,
        list(steps.collect()),
        list(tensors.collect()),
        list(loops.collect()),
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
