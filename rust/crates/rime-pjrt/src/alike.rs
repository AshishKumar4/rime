//! Which devices certainly have the same of each value, and so go the same way where a loop or a branch asks for it.
//!
//! Devices that exchange tensors have to come to each exchange equally often, or some wait for ever. A device cannot
//! see from its own condition what another's is, and that a program is meant to be right does not say that each turn
//! is: counts may match although no single turn does. So a loop or a branch with exchanges in it is compiled only where
//! its condition is shown to be the same for all devices that meet in it, by what it is computed from.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::eval::{self, Alone, Bytes};
use crate::exchange::Kind;
use crate::frames::{Doing, Frame, Turns, Work};
use crate::number::Element;
use crate::program::{Node, Op, Program, Value};
use crate::sharding::Split;

/// For each device, the first of those that have the same as it.
type Groups = Vec<u32>;

/// The devices together that have the same of `keys`, which has one for each.
pub(crate) fn by<K: Ord>(keys: impl Iterator<Item = K>) -> Groups {
    let mut firsts = BTreeMap::new();
    (0..).zip(keys).map(|(device, key)| *firsts.entry(key).or_insert(device)).collect()
}

/// Those together that are in both.
pub(crate) fn both(a: Groups, b: &Groups) -> Groups {
    by(a.into_iter().zip(b))
}

/// Adds to `refused` the loops and branches of `main` in which devices meet that may not go the same way. `inputs` says
/// which part of each argument each device has.
pub(crate) fn check(
    program: &Program, main: &Frame, inputs: &[Option<Split>], local: &BTreeSet<usize>, refused: &mut BTreeSet<String>,
) {
    let mut wanted = HashSet::new();
    want(main, &mut wanted);
    if wanted.is_empty() {
        return;
    }
    let devices = program.devices();
    let partitions = program.partitions;
    let args = inputs.iter().enumerate().map(|(i, split)| match split {
        _ if local.contains(&i) => (0..devices).collect(),
        Some(split) => by((0..devices).map(|rank| {
            let p = (rank % partitions) as usize;
            (rank / partitions, &split.places[p], split.shares.get(p))
        })),
        None if program.replicas > 1 => by((0..devices).map(|rank| rank / partitions)),
        None => vec![0; devices as usize],
    });
    let args = args.collect();
    let mut alike = Alike { program, devices, wanted, groups: HashMap::new(), known: HashMap::new(), refused };
    alike.frame(main, args, true);
}

/// Adds the conditions that devices have to agree on in `frame`, and all they are computed from by single operations.
fn want(frame: &Frame, wanted: &mut HashSet<Value>) {
    for Work { reads, writes, doing, .. } in frame.work.iter().rev() {
        match doing {
            Doing::Agreed { shared, .. } if !shared => wanted.extend(reads),
            Doing::Node(_) if writes.iter().any(|value| wanted.contains(value)) => wanted.extend(reads),
            Doing::Loop { turns, body } => {
                want(body, wanted);
                if let Turns::While(condition) = turns {
                    want(condition, wanted);
                }
            }
            Doing::Choose { frames, .. } => frames.iter().for_each(|frame| want(frame, wanted)),
            _ => {}
        }
    }
}

struct Alike<'p> {
    program: &'p Program,
    devices: u32,
    wanted: HashSet<Value>,
    groups: HashMap<Value, Groups>,
    /// What each device has of those wanted integers that only the program and its own number decide.
    known: HashMap<Value, Vec<Bytes>>,
    refused: &'p mut BTreeSet<String>,
}


impl Alike<'_> {
    fn all(&self) -> Groups {
        vec![0; self.devices as usize]
    }

    /// Those that have the same of all of `values`.
    fn of(&self, values: &[Value]) -> Groups {
        values.iter().filter_map(|value| self.groups.get(value)).fold(self.all(), both)
    }

    /// The groups of `frame`'s results, where its arguments have those of `args`. Conditions are only checked `last`,
    /// when what is known of a loop's state no longer changes.
    fn frame(&mut self, frame: &Frame, args: Vec<Groups>, last: bool) -> Vec<Groups> {
        self.groups.extend(frame.args.iter().copied().zip(args));
        for Work { reads, writes, doing, .. } in &frame.work {
            let found = match doing {
                Doing::Node(node) => self.node(node, reads),
                Doing::Loops(_) | Doing::Phases(_) | Doing::Sort(_) | Doing::Zero => vec![self.of(reads); writes.len()],
                // The host may give each device something else.
                Doing::Transfer { .. } | Doing::CustomCall(_) => vec![(0..self.devices).collect(); writes.len()],
                // Threads of a kernel may add up floats in any order.
                Doing::Kernel(_) => vec![(0..self.devices).collect(); writes.len()],
                Doing::Exchange(what) => {
                    let met = received(what, self.devices);
                    vec![met; writes.len()]
                }
                Doing::Agreed { what, shared: true } => vec![by((0..self.devices).map(|device| what.group(device)))],
                Doing::Agreed { what, shared: false } => {
                    let own = self.of(reads);
                    let differs = |group: &&Vec<u32>| group.iter().any(|device| own[*device as usize] != own[group[0] as usize]);
                    if let Some(group) = what.groups.iter().find(differs).filter(|_| last) {
                        self.refused.insert(format!(
                            "exchanges among devices {group:?} in a loop or a branch whose condition may not be the same for \
                             all of them, which `lax.pmax` of it over their axes would make it"
                        ));
                    }
                    vec![own]
                }
                Doing::Loop { turns, body } => self.turns(turns, body, &reads[..writes.len()], last),
                Doing::Choose { kind, frames } => {
                    let cond = match kind {
                        crate::frames::ChooseKind::Select(sel) => self.of(&[*sel]),
                        crate::frames::ChooseKind::Flags(flags) => self.of(flags),
                    };
                    let mut found = vec![cond; writes.len()];
                    for frame in frames {
                        let results = self.frame(frame, Vec::new(), last);
                        found = found.into_iter().zip(&results).map(|(all, own)| both(all, own)).collect();
                    }
                    found
                }
            };
            self.groups.extend(writes.iter().copied().zip(found));
        }
        frame.results.iter().map(|value| self.of(&[*value])).collect()
    }

    /// The groups of a loop's state after it, from those of `inits`. Devices that take different turns end differently.
    fn turns(&mut self, turns: &Turns, body: &Frame, inits: &[Value], last: bool) -> Vec<Groups> {
        let mut state: Vec<Groups> = inits.iter().map(|init| self.of(&[*init])).collect();
        let turn = |alike: &mut Self, state: &[Groups], last: bool| -> Vec<Groups> {
            let going = match turns {
                Turns::While(condition) => alike.frame(condition, state.to_vec(), last).swap_remove(0),
                Turns::Count(_) => alike.all(),
                Turns::Extent(_) => by((0..alike.devices).map(|rank| rank / alike.program.partitions)),
            };
            let next = alike.frame(body, state.to_vec(), last);
            state.iter().cloned().zip(&next).map(|(own, next)| both(both(own, next), &going)).collect()
        };
        // Each round parts more devices or is the last.
        loop {
            let next = turn(self, &state, false);
            if next == state {
                break;
            }
            state = next;
        }
        if last {
            turn(self, &state, true);
        }
        state
    }

    /// Whether `node` computes the same bytes by its definition as on a device. Of integers it does, but for reductions:
    /// a device takes them in pieces, and what combines them need not be the same for any grouping.
    fn is_exact(&self, node: &Node, reads: &[Value]) -> bool {
        !matches!(node.op, Op::Reduce { .. } | Op::DynamicDim { .. } | Op::Work(_))
            && reads.iter().chain(&node.results).all(|value| {
                let element = self.program.values[*value].element;
                element == Element::Pred || element.is_integer()
            })
    }

    /// The groups of `node`'s results: by what each device computes, where that is known now, else by what from.
    fn node(&mut self, node: &Node, reads: &[Value]) -> Vec<Groups> {
        let own = if matches!(node.op, Op::PartitionId | Op::ReplicaId) {
            (0..self.devices).collect()
        } else {
            self.of(reads)
        };
        let groups = vec![own.clone(); node.results.len()];
        if !node.results.iter().any(|value| self.wanted.contains(value)) || !self.is_exact(node, reads) {
            return groups;
        }
        let mut found: Vec<Vec<Bytes>> = Vec::with_capacity(self.devices as usize);
        for device in 0..self.devices {
            let first = own[device as usize];
            if first < device {
                found.push(found[first as usize].clone());
                continue;
            }
            let ins = reads.iter().map(|value| Some(self.known.get(value)?[device as usize].clone()));
            let results = ins.collect::<Option<Vec<Bytes>>>().map(|ins| eval::node(self.program, node, ins, &Alone(device), None));
            let Some(Ok(results)) = results else {
                return groups;
            };
            found.push(results);
        }
        for (nth, value) in node.results.iter().enumerate() {
            self.known.insert(*value, found.iter().map(|results| results[nth].clone()).collect());
        }
        (0..node.results.len()).map(|nth| by(found.iter().map(|results| results[nth].clone()))).collect()
    }
}

/// An all-reduce or all-gather makes the resulting bytes identical
/// within each group. The other exchanges can deliver different tiles.
pub(crate) fn received(what: &crate::exchange::Exchange, devices: u32) -> Groups {
    match what.kind {
        Kind::AllReduce(_) | Kind::AllGather { .. } => by((0..devices).map(|device| what.group(device))),
        _ => (0..devices).collect(),
    }
}
