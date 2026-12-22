use std::fmt::Write;

use crate::{Memory, Plan, Program};

/// `program` and `plan` as JSON: all that [`check`](crate::check()) reads, for a checker elsewhere.
///
/// ```json
/// {"tensors": [{"start": 4096, "bytes": 64}, {"bytes": 512, "least": 512, "offset": 0}, {}],
///  "ops": [{"accesses": [[0, "r"], [1, "w"]], "waits": []}, {"accesses": [[1, "r"], [2, "rw"]], "waits": [0]}],
///  "bytes": 512, "bound": {"tensors": [1], "bytes": 512}}
/// ```
///
/// A tensor has a `start` where its address was given, an `offset` where the plan placed it, and neither
/// where it is elsewhere. An operation reads (`r`) a tensor, writes all of it (`w`), or may write part of
/// it (`p`).
pub fn certificate(program: &Program, plan: &Plan) -> String {
    let tensors = program
        .tensors
        .iter()
        .zip(&plan.offsets)
        .map(|(memory, offset)| match memory {
            Memory::At { start, bytes } => format!("{{\"start\": {start}, \"bytes\": {bytes}}}"),
            Memory::Elsewhere => "{}".into(),
            Memory::Workspace { bytes, least } => {
                format!("{{\"bytes\": {bytes}, \"least\": {least}, \"offset\": {offset}}}")
            }
        });
    let ops = program
        .ops
        .iter()
        .zip(&plan.waits)
        .map(|(accesses, waits)| {
            let accesses = accesses.iter().map(|access| {
                let reads = if access.reads() { "r" } else { "" };
                let writes = match (access.writes(), access.writes_all()) {
                    (false, _) => "",
                    (true, false) => "p",
                    (true, true) => "w",
                };
                format!("[{}, \"{reads}{writes}\"]", access.tensor)
            });
            let waits = waits.iter().map(usize::to_string);
            format!(
                "{{\"accesses\": {}, \"waits\": {}}}",
                list(accesses),
                list(waits)
            )
        });
    format!(
        "{{\"tensors\": {}, \"ops\": {}, \"bytes\": {}, \"bound\": {{\"tensors\": {}, \"bytes\": {}}}}}",
        list(tensors),
        list(ops),
        plan.bytes,
        list(plan.bound.tensors.iter().map(usize::to_string)),
        plan.bound.bytes,
    )
}

fn list(items: impl Iterator<Item = String>) -> String {
    let mut out = String::from("[");
    for (i, item) in items.enumerate() {
        let comma = if i == 0 { "" } else { ", " };
        write!(out, "{comma}{item}").expect("a String takes any write");
    }
    out.push(']');
    out
}
