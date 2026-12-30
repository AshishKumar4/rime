//! Lower tensor uses to the launches the CUDA graph records. This runs before
//! admitting the program: no device, allocation, communicator, or PTX load.
//! Each disjoint arena's placement travels with the executable. The runtime
//! checks it again with the real launches, addresses and aliases.

use std::collections::{HashMap, HashSet};

use rime_graph::placement::{self, Placement, ScratchView, read, update, write};
use rime_graph::{Access, AccessKind, Memory, Plan, PlanError};

use crate::Error;
use crate::compile::{Action, Step, Tensor, Until};
use crate::exchange::{Exchange, Kind};
use crate::kernel::Kernel;

#[derive(Debug)]
pub enum Schedule {
    Host(Plan),
    /// Ranks with the same accesses share a plan for every loop and
    /// finally the outer frame, in the order they close.
    Device { classes: Vec<usize>, placements: Vec<Vec<Placement>> },
}

impl Schedule {
    pub(crate) fn workspace(&self) -> Result<u64, Error> {
        match self {
            Self::Host(plan) => Ok(plan.bytes),
            Self::Device { placements, .. } => placements.iter().try_fold(0, |most, rank| {
                let root = rank.last().expect("a rank has an outer frame");
                Ok(most.max(root.bytes().map_err(unplanned)?))
            }),
        }
    }

    pub fn for_rank(&self, rank: u32) -> Option<&[Placement]> {
        let Self::Device { classes, placements } = self else { return None };
        placements.get(*classes.get(rank as usize)?).map(Vec::as_slice)
    }
}

pub(super) fn unplanned(why: PlanError) -> Error {
    match why {
        PlanError::TooLarge => Error::exhausted(why.to_string()),
        _ => Error::internal(format!("the program has no plan: {why}")),
    }
}

pub(super) fn device(steps: &[Step], tensors: &[Tensor], memory: &[Memory], ranks: u32) -> Result<Schedule, Error> {
    // Only a permutation's source/destination roles and a singleton group
    // change a rank's recorded accesses. EP and FSDP usually need one plan.
    let mut roles = vec![Vec::new(); ranks as usize];
    fn groups(steps: &[Step], roles: &mut [Vec<(bool, bool, bool)>]) {
        for step in steps {
            match &step.action {
                Action::Loop { steps, .. } => groups(steps, roles),
                Action::Exchange(what, _) | Action::Peer(what, _) => {
                    for group in &what.groups {
                        let from = what.givers(group);
                        for (nth, &rank) in group.iter().enumerate() {
                            let sends = from.is_empty() || from.contains(&Some(nth));
                            let gets = from.is_empty() || from[nth].is_some();
                            roles[rank as usize].push((group.len() > 1, sends, gets));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    groups(steps, &mut roles);
    let mut unique = HashMap::new();
    let mut placements = Vec::new();
    let mut classes = Vec::new();
    for (rank, role) in roles.into_iter().enumerate() {
        let index = *unique.entry(role).or_insert(placements.len());
        classes.push(index);
        if index != placements.len() {
            continue;
        }
        let mut recording = Recording {
            tensors, rank: rank as u32, memory: memory.to_vec(),
            owners: vec![0; tensors.len()], exchanged: HashSet::new(),
            network: None, compute: None, plans: Vec::new(), frames: 0,
        };
        let mut frame = Frame::default();
        recording.add(&mut frame, steps)?;
        recording.close(frame)?;
        placements.push(recording.plans.into_iter().map(|(plan, _)| plan).collect());
    }
    Ok(Schedule::Device { classes, placements })
}

struct Recording<'a> {
    tensors: &'a [Tensor],
    rank: u32,
    memory: Vec<Memory>,
    owners: Vec<usize>,
    exchanged: HashSet<usize>,
    network: Option<usize>,
    /// Zero-byte compute-stream ordering token so independent compute launches share workspace
    /// linearly while collectives, host transfers, and barriers remain concurrent.
    compute: Option<usize>,
    plans: Vec<(Placement, u64)>,
    frames: usize,
}

#[derive(Default)]
struct Frame {
    id: usize,
    ops: Vec<Vec<Access>>,
    barriers: HashMap<usize, usize>,
    turns: Vec<(usize, usize)>,
    assembly: placement::Assembly,
}

impl Recording<'_> {
    fn root(&self, i: usize) -> usize {
        self.tensors.get(i).and_then(|t| t.within).map_or(i, |(root, _)| root)
    }

    fn bytes(&self, i: usize) -> u64 {
        self.tensors[i].shape.bytes() as u64
    }

    fn place(&mut self, owner: usize, bytes: u64) -> usize {
        let id = self.memory.len();
        self.memory.push(Memory::Workspace { bytes, least: bytes });
        self.owners.push(owner);
        id
    }

    fn network(&mut self) -> usize {
        if let Some(id) = self.network {
            return id;
        }
        let id = self.place(0, 0);
        self.network = Some(id);
        id
    }

    fn compute(&mut self) -> usize {
        if let Some(id) = self.compute {
            return id;
        }
        let id = self.place(0, 0);
        self.compute = Some(id);
        id
    }

    fn push_compute(&mut self, frame: &mut Frame, mut accesses: Vec<Access>) {
        accesses.push(write(self.compute()));
        self.push(frame, accesses);
    }

    fn push(&self, frame: &mut Frame, mut accesses: Vec<Access>) {
        if !frame.barriers.is_empty() {
            let mut waits: Vec<_> = accesses.iter().filter_map(|a| frame.barriers.get(&self.root(a.tensor)).copied()).collect();
            waits.sort_unstable();
            waits.dedup();
            accesses.extend(waits.into_iter().map(read));
        }
        let mut whole = placement::whole(&accesses, |id| self.root(id));
        frame.assembly.apply(&mut whole);
        frame.ops.push(whole);
    }

    fn close(&mut self, frame: Frame) -> Result<usize, Error> {
        let turns = frame.turns.iter().map(|&(op, i)| (op, &self.plans[i].0.local, &self.plans[i].0.exchanged));
        let children: Vec<_> = frame.turns.iter().map(|&(_, i)| self.plans[i].1).collect();
        let memory = |id| {
            let own = if self.owners[id] == frame.id { self.memory[id] } else { Memory::Elsewhere };
            (own, self.exchanged.contains(&id))
        };
        let (_, mut local, mut exchanged) = Placement::split(frame.ops, memory, turns);
        let (plan, before) = Placement::make(&local, &exchanged, &children).map_err(unplanned)?;
        plan.check(&mut local, &mut exchanged).map_err(|why| Error::internal(why.to_string()))?;
        let nth = self.plans.len();
        self.plans.push((plan, before));
        Ok(nth)
    }

    fn launch(&mut self, frame: &mut Frame, step: &Step, kernel: &Kernel) -> Result<(), Error> {
        let (results, scratch) = step.writes.split_at(step.writes.len() - kernel.scratch.len());
        for launch in &kernel.launches {
            let code = &launch.code;
            let abi = &code.abi;
            let args: Vec<_> = launch.operands.iter().map(|&i| step.reads[i as usize]).collect();
            let rets: Vec<_> = launch.results.iter().map(|&i| results[i as usize]).collect();
            for zero in &launch.zeroed_scratch {
                let tensor = scratch[zero.scratch_index as usize];
                let all = zero.offset_bytes == 0 && zero.size_bytes == self.bytes(tensor);
                self.push_compute(frame, vec![Access { tensor, kind: AccessKind::Write { reads: false, all } }]);
            }
            let zeroed: Vec<_> = launch.cleared_results().map(|i| results[i]).collect();
            for &id in &zeroed {
                self.push_compute(frame, vec![write(id)]);
            }
            let mut views = Vec::new();
            if !launch.scratch.is_empty() {
                let free = launch.free_scalar_bindings()?;
                let certified = abi.eval_launch(code.target, &launch.args, &launch.rets, &free, None)
                    .map_err(|why| Error::internal(why.to_string()))?;
                for (&(slot, first), spec) in launch.scratch.iter().zip(&abi.scratch_specs) {
                    let span = spec.eval_size_bytes(&launch.args, &launch.rets, certified.grid()).map_err(Error::internal)?;
                    let slot = scratch[slot as usize];
                    views.push((ScratchView { slot, first, span, writes: spec.writes_output }, spec.needs_initialized));
                }
            }
            let accesses = placement::launch(&args, &rets, &zeroed, &views, |id| self.bytes(id));
            self.push_compute(frame, accesses);
        }
        Ok(())
    }

    fn copy(&mut self, frame: &mut Frame, from: usize, to: usize) {
        if from != to && self.bytes(to) > 0 {
            self.push_compute(frame, vec![read(from), write(to)]);
        }
    }

    fn land(&mut self, frame: &mut Frame, step: &Step, joined: bool) {
        let [rows, output, start, size, land, ..] = step.reads[..] else { unreachable!() };
        let result = step.writes[0];
        self.copy(frame, output, result);
        if self.bytes(result) > 0 && self.bytes(rows) > 0 {
            let mut accesses = vec![read(rows), read(start), read(size), read(land), update(result)];
            if joined {
                accesses.push(write(self.network()));
                self.push(frame, accesses);
            } else {
                self.push_compute(frame, accesses);
            }
        }
    }

    fn exchange(&mut self, frame: &mut Frame, step: &Step, what: &Exchange) {
        let group = what.group(self.rank);
        let joined = group.len() > 1;
        if matches!(step.action, Action::Peer(..)) {
            let pairs = step.reads.iter().copied().zip(step.writes.iter().copied());
            if !joined {
                for (from, to) in pairs { self.copy(frame, from, to); }
            } else if matches!(what.kind, Kind::AllReduce(_)) {
                let network = self.network();
                let words = self.place(frame.id, size_of::<u32>() as u64 * group.len() as u64);
                self.push(frame, placement::word_maximum(step.reads[0], step.writes[0], words, network));
            } else if step.reads.iter().any(|&id| self.bytes(id) != 0) {
                let network = self.network();
                let nonempty = pairs.filter(|&(from, _)| self.bytes(from) > 0);
                self.push(frame, placement::distribution(nonempty, network));
            }
            return;
        }
        if what.kind == Kind::RaggedAllToAll {
            return self.land(frame, step, joined);
        }
        let from = what.givers(group);
        let own = group.iter().position(|i| *i == self.rank).expect("a rank belongs to a group");
        let gives = from.is_empty() || from.contains(&Some(own));
        let gets = from.is_empty() || from[own].is_some();
        let mut accesses = Vec::new();
        let mut zero = Vec::new();
        let mut any = false;
        for (&a, &b) in step.reads.iter().zip(&step.writes) {
            if self.bytes(a) == 0 || self.bytes(b) == 0 { continue; }
            if !gets { zero.push(b); }
            if !joined {
                if gets { self.copy(frame, a, b); }
                continue;
            }
            any = true;
            self.exchanged.insert(self.root(a));
            self.exchanged.insert(self.root(b));
            if a == b {
                accesses.push(update(a));
            } else {
                accesses.extend(gives.then(|| read(a)));
                accesses.extend(gets.then(|| write(b)));
            }
        }
        if any {
            accesses.push(write(self.network()));
            self.push(frame, accesses);
        }
        for id in zero {
            self.push_compute(frame, vec![write(id)]);
        }
    }

    fn turn(&mut self, parent: &mut Frame, owner: &[usize], steps: &[Step], until: Until) -> Result<Vec<Access>, Error> {
        self.frames += 1;
        let mut frame = Frame { id: self.frames, ..Frame::default() };
        for &id in owner { self.owners[id] = frame.id; }
        let condition = self.place(parent.id, 0);
        let decision = match until {
            Until::Count(_) => {
                let counter = self.place(parent.id, 4);
                self.push_compute(parent, vec![write(counter)]);
                vec![write(condition), update(counter)]
            }
            Until::Zero(flag) => vec![read(flag), write(condition)],
            Until::Choice => unreachable!("a choice has no loop of its own"),
        };
        self.push(parent, decision.clone());
        self.add(&mut frame, steps)?;
        self.push(&mut frame, decision);
        let external = |id: usize| self.owners[id] != frame.id;
        let definite = placement::outside(frame.ops.iter().map(Vec::as_slice), external, true);
        let mut accesses = definite.clone();
        if matches!(until, Until::Zero(_)) {
            for access in &mut accesses {
                if let AccessKind::Write { all, .. } = &mut access.kind { *all = false; }
            }
        }
        parent.turns.push((parent.ops.len(), self.close(frame)?));
        self.push(parent, accesses);
        Ok(definite)
    }

    fn add(&mut self, frame: &mut Frame, steps: &[Step]) -> Result<(), Error> {
        for step in steps {
            if !step.assembling.is_empty() && matches!(step.action, Action::Launch(_) | Action::Zero) {
                frame.assembly.begin(step.assembling.iter().copied());
            }
            match &step.action {
                Action::Launch(kernel) => self.launch(frame, step, kernel)?,
                Action::Land { .. } => self.land(frame, step, false),
                Action::Exchange(what, _) | Action::Peer(what, _) => self.exchange(frame, step, what),
                Action::Copy => {
                    for (&a, &b) in step.reads.iter().zip(&step.writes) { self.copy(frame, a, b); }
                }
                Action::Zero => {
                    for &id in &step.writes {
                        if self.bytes(id) > 0 { self.push_compute(frame, vec![write(id)]); }
                    }
                }
                Action::Barrier => {
                    let token = self.place(frame.id, 0);
                    let mut accesses = Vec::with_capacity(step.reads.len() + 1);
                    for &id in &step.reads {
                        if self.bytes(id) > 0 {
                            accesses.push(frame.assembly.dependency(id, self.root(id)));
                        } else if let Some(&prev) = frame.barriers.get(&self.root(id)) {
                            accesses.push(read(prev));
                        }
                    }
                    accesses.push(write(token));
                    self.push(frame, accesses);
                    for &id in &step.reads {
                        frame.barriers.insert(self.root(id), token);
                    }
                }
                Action::Transfer { to_host, .. } => {
                    let id = if *to_host { step.reads.first() } else { step.writes.first() };
                    let access = id.filter(|id| self.bytes(**id) > 0).map(|&id| if *to_host { read(id) } else { write(id) });
                    self.push(frame, access.into_iter().collect());
                }
                Action::CustomCall(_) => {
                    let accesses = step
                        .reads
                        .iter()
                        .copied()
                        .filter(|&id| self.bytes(id) > 0)
                        .map(read)
                        .chain(step.writes.iter().copied().filter(|&id| self.bytes(id) > 0).map(write))
                        .collect();
                    self.push(frame, accesses);
                }
                Action::Loop { until: Until::Choice, steps, .. } => {
                    let mut arms = Vec::new();
                    for arm in steps {
                        let Action::Loop { until, own, steps, .. } = &arm.action else { unreachable!() };
                        arms.push(self.turn(frame, own, steps, *until)?);
                    }
                    placement::alternatives(&arms, frame.ops.last_mut().expect("a choice has an arm"));
                }
                Action::Loop { until: Until::Count(0), .. } => {}
                Action::Loop { until, own, steps, stacks } => {
                    frame.assembly.begin(stacks.iter().filter_map(|s| Some((s.tensor, s.suffix?))));
                    self.turn(frame, own, steps, *until)?;
                }
                Action::Define(_) => unreachable!("all device operations have been lowered"),
            }
        }
        Ok(())
    }
}
