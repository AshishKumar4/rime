//! Lower tensor uses to the launches the CUDA graph records. This runs before
//! admitting the program: no device, allocation, communicator, or PTX load.
//! Each disjoint arena's placement travels with the executable. The runtime
//! checks it again with the real launches, addresses and aliases.

use std::collections::{BTreeSet, HashMap, HashSet};

use rime_graph::placement::{self, Placement, ScratchView, read, update, write};
use rime_graph::{Access, AccessKind, Memory, Plan, PlanError};

use crate::Error;
use crate::compile::{Action, Compiled, Constant, Step, Tensor, Until};
use crate::exchange::{Exchange, Kind};
use crate::kernel::Kernel;

#[derive(Clone, Debug)]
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

/// Ranks on which a tensor's backing must live in registered workspace.
/// Count uses through views and inside loops. Peer copies and the row
/// distribution kernel do not bind either endpoint to an NCCL address.
pub(super) fn registrations(steps: &[Step], tensors: &[Tensor]) -> HashMap<usize, BTreeSet<u32>> {
    let mut result = HashMap::<usize, BTreeSet<u32>>::new();
    let mut frames = vec![steps];
    while let Some(frame) = frames.pop() {
        for step in frame {
            match &step.action {
                Action::Loop { steps, .. } => frames.push(steps),
                Action::Exchange(what, _) if what.kind != Kind::RaggedAllToAll => {
                    for (a, b) in exchange_pairs(step, tensors) {
                        for group in what.groups.iter().filter(|g| g.len() > 1) {
                            for id in [a, b] {
                                result.entry(root_of(tensors, id)).or_default().extend(group);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    result
}

fn exchange_pairs<'a>(step: &'a Step, tensors: &'a [Tensor]) -> impl Iterator<Item = (usize, usize)> + 'a {
    step.reads.iter().copied().zip(step.writes.iter().copied())
        .filter(|&(a, b)| tensors[a].shape.bytes() != 0 && tensors[b].shape.bytes() != 0)
}

pub(super) fn device(steps: &[Step], tensors: &[Tensor], memory: &[Memory], ranks: u32) -> Result<Schedule, Error> {
    let registered = registrations(steps, tensors);
    // Only a permutation's source/destination roles and a group's size (singleton vs multi-rank,
    // and uneven multi-rank `Action::Peer` word buffers) change a rank's recorded accesses.
    let mut roles = vec![Vec::new(); ranks as usize];
    fn groups(steps: &[Step], roles: &mut [Vec<(usize, bool, bool)>]) {
        for step in steps {
            match &step.action {
                Action::Loop { steps, .. } => groups(steps, roles),
                Action::Exchange(what, _) | Action::Peer(what, _) => {
                    for group in &what.groups {
                        let from = what.givers(group);
                        for (nth, &rank) in group.iter().enumerate() {
                            let sends = from.is_empty() || from.contains(&Some(nth));
                            let gets = from.is_empty() || from[nth].is_some();
                            roles[rank as usize].push((group.len(), sends, gets));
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
            tensors,
            rank: rank as u32,
            mode: Mode::Plan(Box::new(PlanState {
                memory: memory.to_vec(),
                owners: vec![0; tensors.len()],
                exchanged: registered.iter().filter_map(|(&id, on)| on.contains(&(rank as u32)).then_some(id)).collect(),
                network: None,
                compute: None,
                plans: Vec::new(),
                frames: 0,
            })),
        };
        let mut frame = Frame::Plan(Box::default());
        recording.add(&mut frame, steps)?;
        let Frame::Plan(frame) = frame else { unreachable!() };
        let Mode::Plan(mut state) = recording.mode else { unreachable!() };
        state.close(*frame)?;
        placements.push(state.plans.into_iter().map(|(plan, _)| plan).collect());
    }
    Ok(Schedule::Device { classes, placements })
}

/// Counts every [`Step`] in `steps` and its nested loops in pre-order (matching `plan::flatten`).
fn count_steps(steps: &[Step]) -> usize {
    steps
        .iter()
        .map(|step| {
            1 + match &step.action {
                Action::Loop { steps, .. } => count_steps(steps),
                _ => 0,
            }
        })
        .sum()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpRole {
    /// Kernel launch, local ragged land, or a device-controlled loop containing a launch.
    Launch,
    /// Non-launch compute-stream work (copy, zero, scratch zero, loop counter).
    Compute,
    /// Asynchronous multi-rank collective on the network stream, carrying its pre-order step ID
    /// and whether the runtime may host-capture it (NCCL `Action::Collective` -> `true`; device
    /// `Peer` / `RaggedAllToAll` `Action::Send` -> `false`, matching `rime-runtime/src/graph.rs`).
    Network { step_id: usize, host_capturable: bool },
    /// Host-synchronized CUDA graph boundary (`Transfer`, `CustomCall`, or host-controlled loop).
    HostCut,
    /// Scheduling-only op (barrier, loop condition check, empty device loop).
    Other,
}

#[derive(Default)]
struct FrameSummary {
    has_launch: bool,
    has_network: bool,
    has_host_capturable_network: bool,
    has_host_cut: bool,
}

/// Marks in `overlaps` every `OpRole::Network` op in one frame that can execute concurrently with
/// at least one `OpRole::Launch` op in the same CUDA graph segment (between `OpRole::HostCut`
/// boundaries), derived directly from `Placement::local.waits`.
fn analyze_frame_overlaps(roles: &[OpRole], waits: &[Vec<usize>], overlaps: &mut [bool]) -> FrameSummary {
    debug_assert_eq!(roles.len(), waits.len());
    let mut summary = FrameSummary::default();
    for &role in roles {
        match role {
            OpRole::Launch => summary.has_launch = true,
            OpRole::Network { host_capturable, .. } => {
                summary.has_network = true;
                summary.has_host_capturable_network |= host_capturable;
            }
            OpRole::HostCut => summary.has_host_cut = true,
            OpRole::Compute | OpRole::Other => {}
        }
    }
    if roles.len() != waits.len() || !summary.has_launch || !summary.has_network {
        return summary;
    }
    let mut seg_start = 0usize;
    while seg_start < roles.len() {
        if roles[seg_start] == OpRole::HostCut {
            seg_start += 1;
            continue;
        }
        let mut seg_end = seg_start + 1;
        while seg_end < roles.len() && roles[seg_end] != OpRole::HostCut {
            seg_end += 1;
        }
        let seg = &roles[seg_start..seg_end];
        let n = seg.len();
        let has_net = seg.iter().any(|r| matches!(r, OpRole::Network { .. }));
        if has_net {
            let mut launch_ord: Vec<Option<usize>> = vec![None; n];
            let mut num_launches = 0usize;
            for (i, &role) in seg.iter().enumerate() {
                if role == OpRole::Launch {
                    launch_ord[i] = Some(num_launches);
                    num_launches += 1;
                }
            }
            if num_launches > 0 {
                // Every `OpRole::Launch` writes `compute()`, so launches in this segment form a
                // strict total order `0..num_launches` in `waits`; because `waits` is monotone
                // (`u < v`), every path between two segment ops stays inside `[seg_start, seg_end)`.
                let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
                let mut max_before: Vec<Option<usize>> = vec![None; n];
                for i in 0..n {
                    let mut best = None;
                    for &u in &waits[seg_start + i] {
                        if let Some(p) = u.checked_sub(seg_start) {
                            succs[p].push(i);
                            let cand = launch_ord[p].into_iter().chain(max_before[p]).max();
                            best = best.into_iter().chain(cand).max();
                        }
                    }
                    max_before[i] = best;
                }
                let mut min_after: Vec<Option<usize>> = vec![None; n];
                for i in (0..n).rev() {
                    let mut best = None;
                    for &s in &succs[i] {
                        let cand = launch_ord[s].into_iter().chain(min_after[s]).min();
                        best = best.into_iter().chain(cand).min();
                    }
                    min_after[i] = best;
                }
                for (i, &role) in seg.iter().enumerate() {
                    if let OpRole::Network { step_id, .. } = role {
                        let lo = max_before[i].map_or(0, |b| b + 1);
                        let hi = min_after[i].unwrap_or(num_launches);
                        if lo < hi {
                            overlaps[step_id] = true;
                        }
                    }
                }
            }
        }
        seg_start = seg_end;
    }
    summary
}

/// Computes per-step `overlaps_compute` flags (indexed by pre-order [`Step`] traversal matching
/// `plan::flatten`) directly from `schedule` (`Placement::local.waits`), sharing `Recording`'s
/// exact step-to-op lowering so placement and overlap reporting cannot drift.
fn exchange_overlaps_for(steps: &[Step], tensors: &[Tensor], schedule: &Schedule) -> Vec<bool> {
    let total = count_steps(steps);
    let mut overlaps = vec![false; total];
    let Schedule::Device { classes, placements } = schedule else {
        return overlaps;
    };
    for (class_idx, class_plans) in placements.iter().enumerate() {
        let Some(rank) = classes.iter().position(|&c| c == class_idx) else {
            continue;
        };
        let mut recording = Recording {
            tensors,
            rank: rank as u32,
            mode: Mode::Overlap { placements: class_plans.iter(), overlaps: &mut overlaps, step_id: 0 },
        };
        let mut frame = Frame::Overlap(Vec::new());
        let _ = recording.add(&mut frame, steps);
        let Frame::Overlap(roles) = frame else { unreachable!() };
        let Mode::Overlap { mut placements, overlaps, step_id } = recording.mode else { unreachable!() };
        debug_assert_eq!(step_id, total);
        if let Some(root) = placements.next() {
            analyze_frame_overlaps(&roles, &root.local.waits, overlaps);
        }
        debug_assert!(placements.next().is_none());
    }
    overlaps
}

/// Computes per-step `overlaps_compute` flags for `compiled`.
pub(crate) fn exchange_overlaps(compiled: &Compiled) -> Vec<bool> {
    exchange_overlaps_for(&compiled.steps, &compiled.tensors, &compiled.schedule)
}

struct PlanState {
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

impl PlanState {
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

    fn close(&mut self, frame: PlanFrame) -> Result<usize, Error> {
        let env_plan = |bytes: u64, least: u64| rime_graph::Plan {
            waits: Vec::new(),
            offsets: Vec::new(),
            bytes,
            bound: rime_graph::Bound { bytes: least, tensors: Vec::new() },
        };
        let mut owned_envs: Vec<(usize, rime_graph::Plan, rime_graph::Plan, u64)> = Vec::new();
        let mut children: Vec<u64> = Vec::with_capacity(frame.turns.len());
        enum TurnRef<'a> {
            Single(usize, &'a rime_graph::Plan, &'a rime_graph::Plan),
            Envelope(usize),
        }
        let mut refs: Vec<TurnRef<'_>> = Vec::with_capacity(frame.turns.len());
        for (op, indices) in &frame.turns {
            if let &[i] = indices.as_slice() {
                refs.push(TurnRef::Single(*op, &self.plans[i].0.local, &self.plans[i].0.exchanged));
                children.push(self.plans[i].1);
            } else {
                let mut max_before = 0u64;
                let (mut max_local, mut max_local_least) = (0u64, 0u64);
                let (mut max_coll, mut max_coll_least) = (0u64, 0u64);
                for &i in indices {
                    let (p, before) = &self.plans[i];
                    max_before = max_before.max(*before);
                    max_local = max_local.max(p.local.bytes);
                    max_local_least = max_local_least.max(p.local.bound.bytes);
                    max_coll = max_coll.max(p.exchanged.bytes);
                    max_coll_least = max_coll_least.max(p.exchanged.bound.bytes);
                }
                let env_idx = owned_envs.len();
                owned_envs.push((*op, env_plan(max_local, max_local_least), env_plan(max_coll, max_coll_least), max_before));
                refs.push(TurnRef::Envelope(env_idx));
                children.push(max_before);
            }
        }
        let turns = refs.iter().map(|r| match *r {
            TurnRef::Single(op, lp, cp) => (op, lp, cp),
            TurnRef::Envelope(idx) => {
                let (op, lp, cp, _) = &owned_envs[idx];
                (*op, lp, cp)
            }
        });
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
}

enum Mode<'a> {
    Plan(Box<PlanState>),
    Overlap {
        placements: std::slice::Iter<'a, Placement>,
        overlaps: &'a mut [bool],
        step_id: usize,
    },
}

struct Recording<'a> {
    tensors: &'a [Tensor],
    rank: u32,
    mode: Mode<'a>,
}

#[derive(Default)]
struct PlanFrame {
    id: usize,
    ops: Vec<Vec<Access>>,
    barriers: HashMap<usize, usize>,
    turns: Vec<(usize, Vec<usize>)>,
    assembly: placement::Assembly,
}

enum Frame {
    Plan(Box<PlanFrame>),
    Overlap(Vec<OpRole>),
}

fn root_of(tensors: &[Tensor], i: usize) -> usize {
    if let Some(t) = tensors.get(i) {
        let base = |tensor: &Tensor| match &tensor.constant {
            Some(Constant::DynamicDim(_) | Constant::StageTiles(_)
                | Constant::Work(crate::program::WorkField::Rows | crate::program::WorkField::Destinations(_))) => Some(false),
            Some(Constant::LoopPasses(_) | Constant::Work(_)) => Some(true),
            _ => None,
        };
        if let Some(header) = base(t) {
            return tensors.iter().position(|other| base(other) == Some(header)).unwrap_or(i);
        }
        if let Some((root, _)) = t.within {
            return root;
        }
    }
    i
}

fn push_plan(tensors: &[Tensor], frame: &mut PlanFrame, mut accesses: Vec<Access>) {
    if !frame.barriers.is_empty() {
        let mut waits: Vec<_> = accesses
            .iter()
            .filter_map(|a| frame.barriers.get(&root_of(tensors, a.tensor)).copied())
            .collect();
        waits.sort_unstable();
        waits.dedup();
        accesses.extend(waits.into_iter().map(read));
    }
    let mut whole = placement::whole(&accesses, |id| root_of(tensors, id));
    frame.assembly.apply(&mut whole);
    frame.ops.push(whole);
}

fn push_plan_compute(tensors: &[Tensor], state: &mut PlanState, frame: &mut PlanFrame, mut accesses: Vec<Access>) {
    accesses.push(write(state.compute()));
    push_plan(tensors, frame, accesses);
}

impl Recording<'_> {
    fn bytes(&self, i: usize) -> u64 {
        self.tensors[i].shape.bytes() as u64
    }

    fn next_step_id(&mut self) -> usize {
        match &mut self.mode {
            Mode::Plan(_) => 0,
            Mode::Overlap { step_id, .. } => {
                let id = *step_id;
                *step_id += 1;
                id
            }
        }
    }

    fn emit(
        &mut self,
        frame: &mut Frame,
        role: OpRole,
        compute: bool,
        make: impl FnOnce(&[Tensor], &mut PlanState, usize) -> Result<Vec<Access>, Error>,
    ) -> Result<(), Error> {
        match (&mut self.mode, frame) {
            (Mode::Plan(state), Frame::Plan(pf)) => {
                let accesses = make(self.tensors, state, pf.id)?;
                if compute {
                    push_plan_compute(self.tensors, state, pf, accesses);
                } else {
                    push_plan(self.tensors, pf, accesses);
                }
                Ok(())
            }
            (Mode::Overlap { .. }, Frame::Overlap(roles)) => {
                roles.push(role);
                Ok(())
            }
            _ => unreachable!(),
        }
    }

    fn push_compute(
        &mut self,
        frame: &mut Frame,
        role: OpRole,
        make: impl FnOnce(&[Tensor], &mut PlanState, usize) -> Result<Vec<Access>, Error>,
    ) -> Result<(), Error> {
        self.emit(frame, role, true, make)
    }

    fn push(
        &mut self,
        frame: &mut Frame,
        role: OpRole,
        make: impl FnOnce(&[Tensor], &mut PlanState, usize) -> Result<Vec<Access>, Error>,
    ) -> Result<(), Error> {
        self.emit(frame, role, false, make)
    }

    fn launch(&mut self, frame: &mut Frame, step: &Step, kernel: &Kernel) -> Result<(), Error> {
        let (results, scratch) = step.writes.split_at(step.writes.len() - kernel.scratch.len());
        for launch in &kernel.launches {
            for zero in &launch.zeroed_scratch {
                let tensor = scratch[zero.scratch_index as usize];
                let all = zero.offset_bytes == 0 && zero.size_bytes == self.bytes(tensor);
                self.push_compute(frame, OpRole::Compute, |_, _, _| {
                    Ok(vec![Access { tensor, kind: AccessKind::Write { reads: false, all } }])
                })?;
            }
            let code = &launch.code;
            let abi = &code.abi;
            let args: Vec<_> = launch.operands.iter().map(|&i| step.reads[i as usize]).collect();
            let rets: Vec<_> = launch.results.iter().map(|&i| results[i as usize]).collect();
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
            let clear = abi.zeroed_ret_indices.iter().copied().map(usize::from);
            let effects = placement::launch(&args, &rets, clear, &views, |id| self.bytes(id)).map_err(Error::internal)?;
            for edge in effects.initialize {
                self.push_compute(frame, OpRole::Compute, |_, _, _| Ok(vec![edge]))?;
            }
            self.push_compute(frame, OpRole::Launch, |_, _, _| Ok(effects.execute))?;
        }
        Ok(())
    }

    fn copy(&mut self, frame: &mut Frame, from: usize, to: usize) -> Result<(), Error> {
        if from != to && self.bytes(to) > 0 {
            self.push_compute(frame, OpRole::Compute, |_, _, _| Ok(vec![read(from), write(to)]))?;
        }
        Ok(())
    }

    fn land(&mut self, frame: &mut Frame, step: &Step, step_id: usize, joined: bool) -> Result<(), Error> {
        let [rows, output, start, size, land, ..] = step.reads[..] else { unreachable!() };
        let result = step.writes[0];
        self.copy(frame, output, result)?;
        if self.bytes(result) > 0 && self.bytes(rows) > 0 {
            let make = || vec![read(rows), read(start), read(size), read(land), update(result)];
            if joined {
                self.push(frame, OpRole::Network { step_id, host_capturable: false }, |_, state, _| {
                    let mut accesses = make();
                    accesses.push(write(state.network()));
                    Ok(accesses)
                })?;
            } else {
                self.push_compute(frame, OpRole::Launch, |_, _, _| Ok(make()))?;
            }
        }
        Ok(())
    }

    fn exchange(&mut self, frame: &mut Frame, step: &Step, step_id: usize, what: &Exchange) -> Result<(), Error> {
        let group = what.group(self.rank);
        let joined = group.len() > 1;
        if let Action::Peer(_, shapes) = &step.action {
            let pairs = step.reads.iter().copied().zip(step.writes.iter().copied());
            if !joined {
                let zeros = matches!(what.kind, Kind::Permute(_)) && what.givers(group) == [None];
                for (from, to) in pairs {
                    if zeros {
                        if self.bytes(to) > 0 {
                            self.push_compute(frame, OpRole::Compute, |_, _, _| Ok(vec![write(to)]))?;
                        }
                    } else {
                        self.copy(frame, from, to)?;
                    }
                }
            } else if crate::compile::is_peer_word_maximum(what, shapes) {
                self.push(frame, OpRole::Network { step_id, host_capturable: false }, |_, state, frame_id| {
                    let network = state.network();
                    let words = state.place(frame_id, size_of::<u32>() as u64 * group.len() as u64);
                    Ok(placement::word_maximum(step.reads[0], step.writes[0], words, network))
                })?;
            } else if matches!(what.kind, Kind::Permute(_)) {
                if step.reads.iter().any(|&id| self.bytes(id) != 0) {
                    self.push(frame, OpRole::Network { step_id, host_capturable: false }, |tensors, state, _| {
                        let network = state.network();
                        let nonempty = pairs.filter(|&(from, _)| tensors[from].shape.bytes() > 0);
                        Ok(placement::distribution(nonempty, network))
                    })?;
                    let givers = what.givers(group);
                    let own = group.iter().position(|i| *i == self.rank).expect("a rank belongs to a group");
                    if givers[own].is_none() {
                        for &to in &step.writes {
                            if self.bytes(to) > 0 {
                                self.push_compute(frame, OpRole::Compute, |_, _, _| Ok(vec![write(to)]))?;
                            }
                        }
                    }
                }
            } else if step.reads.iter().any(|&id| self.bytes(id) != 0) {
                self.push(frame, OpRole::Network { step_id, host_capturable: false }, |tensors, state, _| {
                    let network = state.network();
                    let nonempty = pairs.filter(|&(from, _)| tensors[from].shape.bytes() > 0);
                    Ok(placement::distribution(nonempty, network))
                })?;
            }
            return Ok(());
        }
        if what.kind == Kind::RaggedAllToAll {
            return self.land(frame, step, step_id, joined);
        }
        let from = what.givers(group);
        let own = group.iter().position(|i| *i == self.rank).expect("a rank belongs to a group");
        let gives = from.is_empty() || from.contains(&Some(own));
        let gets = from.is_empty() || from[own].is_some();
        let mut pairs = Vec::new();
        let mut zero = Vec::new();
        for (a, b) in exchange_pairs(step, self.tensors) {
            if !gets {
                zero.push(b);
            }
            if !joined {
                if gets {
                    self.copy(frame, a, b)?;
                }
                continue;
            }
            pairs.push((a, b));
        }
        if !pairs.is_empty() {
            self.push(frame, OpRole::Network { step_id, host_capturable: true }, |_, state, _| {
                let mut accesses = Vec::with_capacity(pairs.len() * 2 + 1);
                for &(a, b) in &pairs {
                    if a == b {
                        accesses.push(update(a));
                    } else {
                        accesses.extend(gives.then(|| read(a)));
                        accesses.extend(gets.then(|| write(b)));
                    }
                }
                accesses.push(write(state.network()));
                Ok(accesses)
            })?;
        }
        for id in zero {
            self.push_compute(frame, OpRole::Compute, |_, _, _| Ok(vec![write(id)]))?;
        }
        Ok(())
    }

    fn turn(&mut self, parent: &mut Frame, owner: &[usize], steps: &[Step], until: Until) -> Result<Vec<Access>, Error> {
        match (&mut self.mode, parent) {
            (Mode::Plan(state), Frame::Plan(pf)) => {
                state.frames += 1;
                let child = PlanFrame { id: state.frames, ..PlanFrame::default() };
                for &id in owner {
                    state.owners[id] = child.id;
                }
                let condition = state.place(pf.id, 0);
                let decision = match until {
                    Until::Count(_) | Until::Extent(_) => {
                        let counter = state.place(pf.id, 4);
                        push_plan_compute(self.tensors, state, pf, vec![write(counter)]);
                        let mut decision = vec![write(condition), update(counter)];
                        if let Until::Extent(limit) = until { decision.push(read(limit)); }
                        decision
                    }
                    Until::Zero(flag) => vec![read(flag), write(condition)],
                    Until::Choice | Until::Select(_) | Until::Arm => unreachable!("a choice has no loop of its own"),
                };
                push_plan(self.tensors, pf, decision.clone());
                let mut child_frame = Frame::Plan(Box::new(child));
                self.add(&mut child_frame, steps)?;
                let Frame::Plan(mut child) = child_frame else { unreachable!() };
                push_plan(self.tensors, &mut child, decision);
                let Mode::Plan(state) = &mut self.mode else { unreachable!() };
                let external = |id: usize| state.owners[id] != child.id;
                let definite = placement::outside(child.ops.iter().map(Vec::as_slice), external, true);
                let mut accesses = definite.clone();
                if matches!(until, Until::Zero(_) | Until::Extent(_)) {
                    for access in &mut accesses {
                        if let AccessKind::Write { all, .. } = &mut access.kind {
                            *all = false;
                        }
                    }
                }
                pf.turns.push((pf.ops.len(), vec![state.close(*child)?]));
                push_plan(self.tensors, pf, accesses);
                Ok(definite)
            }
            (Mode::Overlap { .. }, Frame::Overlap(parent_roles)) => {
                if matches!(until, Until::Count(_) | Until::Extent(_)) {
                    parent_roles.push(OpRole::Compute);
                }
                parent_roles.push(OpRole::Other);
                let mut child_frame = Frame::Overlap(Vec::new());
                self.add(&mut child_frame, steps)?;
                let Frame::Overlap(mut child_roles) = child_frame else { unreachable!() };
                child_roles.push(OpRole::Other);
                let Mode::Overlap { placements, overlaps, .. } = &mut self.mode else { unreachable!() };
                let summary = placements
                    .next()
                    .map(|p| analyze_frame_overlaps(&child_roles, &p.local.waits, overlaps))
                    .unwrap_or_default();
                let role = if summary.has_host_cut
                    || (matches!(until, Until::Zero(_) | Until::Extent(_)) && summary.has_host_capturable_network)
                {
                    OpRole::HostCut
                } else if summary.has_launch {
                    OpRole::Launch
                } else {
                    OpRole::Other
                };
                parent_roles.push(role);
                Ok(Vec::new())
            }
            _ => unreachable!(),
        }
    }

    fn add(&mut self, frame: &mut Frame, steps: &[Step]) -> Result<(), Error> {
        for step in steps {
            let step_id = self.next_step_id();
            if let Frame::Plan(pf) = frame
                && !step.assembling.is_empty()
                && matches!(step.action, Action::Launch(_) | Action::Zero)
            {
                pf.assembly.begin(step.assembling.iter().copied());
            }
            match &step.action {
                Action::Launch(kernel) => self.launch(frame, step, kernel)?,
                Action::Land { .. } => self.land(frame, step, step_id, false)?,
                Action::Exchange(what, _) | Action::Peer(what, _) => self.exchange(frame, step, step_id, what)?,
                Action::Copy => {
                    for (&a, &b) in step.reads.iter().zip(&step.writes) {
                        self.copy(frame, a, b)?;
                    }
                }
                Action::Zero => {
                    for &id in &step.writes {
                        if self.bytes(id) > 0 {
                            self.push_compute(frame, OpRole::Compute, |_, _, _| Ok(vec![write(id)]))?;
                        }
                    }
                }
                Action::Barrier => match (&mut self.mode, &mut *frame) {
                    (Mode::Plan(state), Frame::Plan(pf)) => {
                        let token = state.place(pf.id, 0);
                        let mut accesses = Vec::with_capacity(step.reads.len() + 1);
                        for &id in &step.reads {
                            let root = root_of(self.tensors, id);
                            if self.tensors[id].shape.bytes() > 0 {
                                accesses.push(pf.assembly.dependency(id, root));
                            } else if let Some(&prev) = pf.barriers.get(&root) {
                                accesses.push(read(prev));
                            }
                        }
                        accesses.push(write(token));
                        push_plan(self.tensors, pf, accesses);
                        for &id in &step.reads {
                            pf.barriers.insert(root_of(self.tensors, id), token);
                        }
                    }
                    (Mode::Overlap { .. }, Frame::Overlap(roles)) => roles.push(OpRole::Other),
                    _ => unreachable!(),
                },
                Action::Transfer { to_host, .. } => {
                    self.push(frame, OpRole::HostCut, |tensors, _, _| {
                        let id = if *to_host { step.reads.first() } else { step.writes.first() };
                        let access = id
                            .filter(|id| tensors[**id].shape.bytes() > 0)
                            .map(|&id| if *to_host { read(id) } else { write(id) });
                        Ok(access.into_iter().collect())
                    })?;
                }
                Action::CustomCall(call) => {
                    // Serialize on the zero-byte compute token so offline placement matches both
                    // host-dispatched (`Piece::External`) and stream-captured (`captured_external_call`)
                    // load-time FFI lowering; only registered stream-only `COMMAND_BUFFER_COMPATIBLE`
                    // pure GPU calls act as graph launches without a host overlap cut.
                    let role = if crate::ffi::is_capturable_gpu_custom_call(call) {
                        OpRole::Launch
                    } else {
                        OpRole::HostCut
                    };
                    self.push_compute(frame, role, |tensors, _, _| {
                        let reads: Vec<Option<usize>> =
                            step.reads.iter().map(|&id| (tensors[id].shape.bytes() > 0).then_some(id)).collect();
                        let writes: Vec<Option<usize>> =
                            step.writes.iter().map(|&id| (tensors[id].shape.bytes() > 0).then_some(id)).collect();
                        Ok(placement::external_call(&reads, &writes, &call.aliases))
                    })?;
                }
                Action::Loop { until: Until::Select(selector), steps: arms, .. } => {
                    // Both `Step::if_else(sel, arm0, arm1)` (`len == 2`) and
                    // `Step::switch_exhaustive(sel, arms)` (`len >= 3`) visit arms in `0..arms.len()`.
                    match (&mut self.mode, &mut *frame) {
                        (Mode::Plan(_), Frame::Plan(pf)) => {
                            let mut arm_plans = Vec::with_capacity(arms.len());
                            let mut accesses = Vec::new();
                            let mut definites = Vec::with_capacity(arms.len());
                            for arm in arms {
                                let Action::Loop { own, steps: arm_steps, .. } = &arm.action else {
                                    unreachable!("a select choice arm is a loop body");
                                };
                                let child_id = {
                                    let Mode::Plan(state) = &mut self.mode else { unreachable!() };
                                    state.frames += 1;
                                    let id = state.frames;
                                    for &t in own {
                                        state.owners[t] = id;
                                    }
                                    id
                                };
                                let mut child_frame = Frame::Plan(Box::new(PlanFrame { id: child_id, ..PlanFrame::default() }));
                                self.add(&mut child_frame, arm_steps)?;
                                let Frame::Plan(child) = child_frame else { unreachable!() };
                                let Mode::Plan(state) = &mut self.mode else { unreachable!() };
                                let external = |id: usize| state.owners[id] != child.id;
                                accesses.extend(placement::outside(child.ops.iter().map(Vec::as_slice), external, false));
                                definites.push(placement::outside(child.ops.iter().map(Vec::as_slice), external, true));
                                arm_plans.push(state.close(*child)?);
                            }
                            let Mode::Plan(state) = &mut self.mode else { unreachable!() };
                            placement::alternatives(&definites, &mut accesses);
                            let condition = state.place(pf.id, 0);
                            accesses.push(read(condition));
                            push_plan(self.tensors, pf, vec![read(*selector), write(condition)]);
                            pf.turns.push((pf.ops.len(), arm_plans));
                            push_plan(self.tensors, pf, accesses);
                        }
                        (Mode::Overlap { .. }, Frame::Overlap(parent_roles)) => {
                            parent_roles.push(OpRole::Other);
                            let mut any_host_cut = false;
                            let mut any_host_net = false;
                            let mut any_launch = false;
                            for arm in arms {
                                let _ = self.next_step_id();
                                let Action::Loop { steps: arm_steps, .. } = &arm.action else {
                                    unreachable!("a select choice arm is a loop body");
                                };
                                let mut child_frame = Frame::Overlap(Vec::new());
                                self.add(&mut child_frame, arm_steps)?;
                                let Frame::Overlap(child_roles) = child_frame else { unreachable!() };
                                let Mode::Overlap { placements, overlaps, .. } = &mut self.mode else { unreachable!() };
                                let summary = placements
                                    .next()
                                    .map(|p| analyze_frame_overlaps(&child_roles, &p.local.waits, overlaps))
                                    .unwrap_or_default();
                                any_host_cut |= summary.has_host_cut;
                                any_host_net |= summary.has_host_capturable_network;
                                any_launch |= summary.has_launch;
                            }
                            let role = if any_host_cut || any_host_net {
                                OpRole::HostCut
                            } else if any_launch {
                                OpRole::Launch
                            } else {
                                OpRole::Other
                            };
                            parent_roles.push(role);
                        }
                        _ => unreachable!(),
                    }
                }
                Action::Loop { until: Until::Choice, steps, .. } => {
                    let mut arms = Vec::new();
                    for arm in steps {
                        let _ = self.next_step_id();
                        let Action::Loop { until, own, steps, .. } = &arm.action else { unreachable!() };
                        arms.push(self.turn(frame, own, steps, *until)?);
                    }
                    if let Frame::Plan(pf) = frame {
                        placement::alternatives(&arms, pf.ops.last_mut().expect("a choice has an arm"));
                    }
                }
                Action::Loop { until: Until::Count(0), steps, .. } => {
                    if let Mode::Overlap { step_id, .. } = &mut self.mode {
                        *step_id += count_steps(steps);
                    }
                }
                Action::Loop { until, own, steps, stacks } => {
                    if let Frame::Plan(pf) = frame {
                        pf.assembly.begin(stacks.iter().filter_map(|s| Some((s.tensor, s.suffix?))));
                    }
                    self.turn(frame, own, steps, *until)?;
                }
                Action::Define(_) => unreachable!("all device operations have been lowered"),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::Tensor;
    use crate::number::Element;
    use crate::program::{Binary, Shape, Space};

    fn u32_shape(dims: &[u64]) -> Shape {
        Shape { element: Element::U32, dims: dims.to_vec() }
    }

    fn u32_tensor(dims: &[u64]) -> Tensor {
        Tensor {
            shape: u32_shape(dims),
            constant: None,
            space: Space::Device,
            in_workspace: false,
            origin: None,
            within: None,
        }
    }

    #[test]
    fn dynamic_loop_cuts_overlap_only_for_host_capturable_collectives() {
        // 0: x_in, 1: x_ag, 2: flag, 3: r_rows, 4: r_out, 5..8: ragged descriptors, 9: y_rows, 10: y_out.
        let tensors = vec![
            u32_tensor(&[4, 4]),
            u32_tensor(&[8, 4]),
            u32_tensor(&[1]),
            u32_tensor(&[4, 4]),
            u32_tensor(&[4, 4]),
            u32_tensor(&[2]),
            u32_tensor(&[2]),
            u32_tensor(&[2]),
            u32_tensor(&[2]),
            u32_tensor(&[4, 4]),
            u32_tensor(&[4, 4]),
        ];
        let memory = vec![Memory::Elsewhere; tensors.len()];
        let groups = vec![vec![0, 1]];
        let step = |action: Action, reads: Vec<usize>, writes: Vec<usize>| Step {
            action,
            reads,
            writes,
            definitions: Vec::new(),
            assembling: Vec::new(),
            recomputed: false,
        };
        let outer_ag = step(
            Action::Exchange(Exchange { kind: Kind::AllGather { dim: 0 }, groups: groups.clone() }, vec![u32_shape(&[4, 4])]),
            vec![0],
            vec![1],
        );
        // Independent local compute launch (`Action::Land`) after the dynamic loop.
        let outer_launch = step(
            Action::Land { sources: 2, shapes: vec![u32_shape(&[4, 4]); 5] },
            vec![9, 10, 5, 6, 7],
            vec![10],
        );

        let check_inner = |inner_step: Step| -> bool {
            let steps = vec![
                outer_ag.clone(),
                step(
                    Action::Loop {
                        until: Until::Zero(2),
                        own: Vec::new(),
                        steps: vec![inner_step],
                        stacks: Vec::new(),
                    },
                    vec![2],
                    Vec::new(),
                ),
                outer_launch.clone(),
            ];
            let schedule = device(&steps, &tensors, &memory, 2).expect("device schedule");
            exchange_overlaps_for(&steps, &tensors, &schedule)[0]
        };

        // Device-side Peer AllReduce (word_maximum) and RaggedAllToAll inside `Until::Zero` stay
        // device-side (`Action::Send`), so `outer_ag` can still overlap `outer_launch`.
        let peer_loop = step(
            Action::Peer(Exchange { kind: Kind::AllReduce(Binary::Maximum), groups: groups.clone() }, vec![u32_shape(&[1])]),
            vec![2],
            vec![2],
        );
        assert!(check_inner(peer_loop), "Peer dynamic loop must not be treated as a host cut");

        let ragged_loop = step(
            Action::Exchange(Exchange { kind: Kind::RaggedAllToAll, groups: groups.clone() }, vec![u32_shape(&[4, 4]); 6]),
            vec![3, 4, 5, 6, 7, 8],
            vec![4],
        );
        assert!(check_inner(ragged_loop), "RaggedAllToAll dynamic loop must not be treated as a host cut");

        // NCCL AllReduce inside `Until::Zero` may host-capture (`Control::Host`), cutting the graph.
        let nccl_loop = step(
            Action::Exchange(Exchange { kind: Kind::AllReduce(Binary::Add), groups }, vec![u32_shape(&[4, 4])]),
            vec![3],
            vec![4],
        );
        assert!(!check_inner(nccl_loop), "NCCL AllReduce dynamic loop must cut cross-loop overlap");
    }

    #[test]
    fn uneven_multi_rank_peer_groups_get_distinct_placement_classes() {
        let tensors = vec![u32_tensor(&[1]), u32_tensor(&[1])];
        let memory = vec![Memory::Elsewhere; tensors.len()];
        let steps = vec![Step {
            action: Action::Peer(
                Exchange {
                    kind: Kind::AllReduce(Binary::Maximum),
                    groups: vec![vec![0, 1, 2], vec![3, 4]],
                },
                vec![u32_shape(&[1])],
            ),
            reads: vec![0],
            writes: vec![1],
            definitions: Vec::new(),
            assembling: Vec::new(),
            recomputed: false,
        }];
        let Schedule::Device { classes, placements } =
            device(&steps, &tensors, &memory, 5).expect("uneven [3, 2] Peer device schedule")
        else {
            panic!("expected device schedule");
        };
        assert_eq!(classes, vec![0, 0, 0, 1, 1], "groups of sizes 3 and 2 must not share a Peer class");
        assert_eq!(placements.len(), 2);
    }
}
