//! Memory for what a program makes of its arguments long before it needs it, as weights that are gathered from other
//! devices or become another type.
//!
//! Such work waits for nothing, so all of it starts at once, and what it makes is held until it is used: every layer's
//! weights, where a model is written out layer by layer. All a program does is made of its arguments in the end. This is
//! what could as well begin much later, as the layers' own work, each of which waits for the last, could not.
//!
//! Here such work takes over the memory of tensors of as many bytes whose use is over by then. It then waits for all that
//! used what was there, as the plan sees by itself.
//!
//! What is used again long after, as weights are on the way back, is held until then, unless the program does not fit the
//! device's memory so. Then it is made again.
//!
//! To share is to cost no time. So the steps are gone through as if each took as long as the device's speeds say: work like
//! this beside all the other, one after the other, each as late as is early enough for whatever uses it. A tensor is used
//! again if nothing needs what it holds by then.

use std::collections::{BTreeSet, HashMap};

use rime_graph::Memory;

use crate::compile::{Action, Step, Tensor, Until};
use crate::partition::Speeds;

/// Has `steps` hold what they make ahead only as long as it takes. What they share is of the `memory` that the program
/// alone sees, and where they are the turn of a loop, of its `own`.
pub(crate) fn share(steps: &mut Vec<Step>, own: Option<&mut Vec<usize>>, tensors: &[Tensor], memory: &[Memory], speeds: &Speeds) {
    for step in steps.iter_mut() {
        if let Action::Loop { own, steps, .. } = &mut step.action {
            share(steps, Some(own), tensors, memory, speeds);
        }
    }
    let is_own = |tensor: &usize| match &own {
        Some(own) => own.contains(tensor),
        None => matches!(memory[*tensor], Memory::Workspace { .. }),
    };
    let times = Times::of(steps, &is_own, tensors, speeds);
    let mut order = times.order();
    let mut places = vec![0; order.len()];
    order.iter().enumerate().for_each(|(place, nth)| places[*nth] = place);
    let [mut written, mut read]: [HashMap<usize, Vec<usize>>; 2] = Default::default();
    for (nth, step) in steps.iter().enumerate() {
        step.writes.iter().for_each(|tensor| written.entry(*tensor).or_default().push(nth));
        step.reads.iter().for_each(|tensor| read.entry(*tensor).or_default().push(nth));
    }
    let readers = |tensor: usize| read.get(&tensor).into_iter().flatten().copied();
    // When nothing needs a tensor any more, and the last place where something does.
    let over = |tensor: usize, by: usize| {
        let users = || readers(tensor).chain([by]);
        let ends = users().map(|nth| times.ends[nth]).fold(0.0, f64::max);
        (ends, users().map(|nth| places[nth]).max().unwrap_or_default())
    };
    // Whether a tensor holds one thing from the step `by` on, and nothing before.
    let is_once = |tensor: usize, by: usize| {
        is_own(&tensor) && written[&tensor].len() == 1 && readers(tensor).all(|nth| places[nth] > places[by])
    };
    // The tensors so far that hold one thing, by their bytes, with when they are free.
    let mut held: HashMap<usize, Vec<(usize, End)>> = HashMap::new();
    let mut names: HashMap<usize, usize> = HashMap::new();
    for nth in order.iter().copied() {
        for tensor in steps[nth].writes.iter().filter(|tensor| tensors[**tensor].shape.bytes() > 0 && is_once(**tensor, nth)) {
            let all = held.entry(tensors[*tensor].shape.bytes()).or_default();
            // The one that has been free for the shortest time, so that others stay free for what starts sooner.
            let is_free = |over: f64, last: usize| times.early[nth] && over <= times.begins[nth] && last < places[nth];
            let free = all.iter_mut().filter(|(_, (over, last))| is_free(*over, *last));
            match free.max_by(|(_, (a, _)), (_, (b, _))| a.total_cmp(b)) {
                Some((known, until)) => {
                    names.insert(*tensor, *known);
                    *until = over(*tensor, nth);
                }
                None => all.push((*tensor, over(*tensor, nth))),
            }
        }
    }
    if names.is_empty() {
        return;
    }
    let mut old: Vec<Option<Step>> = std::mem::take(steps).into_iter().map(Some).collect();
    steps.extend(order.drain(..).filter_map(|nth| old[nth].take()));
    steps.iter_mut().for_each(|step| rename(step, &names));
    if let Some(own) = own {
        own.retain(|tensor| !names.contains_key(tensor));
    }
}

/// Has `steps` make again what they make ahead, where it would else be held for longer than it takes to make.
/// That takes less memory, and more exchanges. Whether there is any such thing.
pub(crate) fn remake(steps: &mut Vec<Step>, tensors: &mut Vec<Tensor>, memory: &mut Vec<Memory>, speeds: &Speeds) -> bool {
    let is_own = |tensor: &usize| matches!(memory[*tensor], Memory::Workspace { .. });
    let Times { early, begins, ends } = Times::of(steps, &is_own, tensors, speeds);
    let [mut writers, mut readers]: [HashMap<usize, Vec<usize>>; 2] = Default::default();
    for (nth, step) in steps.iter().enumerate() {
        step.writes.iter().for_each(|tensor| writers.entry(*tensor).or_default().push(nth));
        step.reads.iter().for_each(|tensor| readers.entry(*tensor).or_default().push(nth));
    }
    let wrote = |tensor: &usize| writers.get(tensor).map_or(&[][..], Vec::as_slice);
    // What goes before a step, and what that step reads instead.
    let mut more: HashMap<usize, (Vec<Step>, HashMap<usize, usize>)> = HashMap::new();
    for made in (0..steps.len()).filter(|nth| early[*nth]) {
        let used = steps[made].writes.iter().filter_map(|tensor| readers.get(tensor)).flatten();
        let used: BTreeSet<usize> = used.copied().filter(|nth| !early[*nth]).collect();
        // The steps it takes to make it.
        let mut from = BTreeSet::from([made]);
        let mut left = vec![made];
        while let Some(nth) = left.pop() {
            let before = steps[nth].reads.iter().flat_map(&wrote).filter(|by| **by < nth);
            left.extend(before.filter(|by| from.insert(**by)));
        }
        let takes: f64 = from.iter().map(|nth| ends[*nth] - begins[*nth]).sum();
        let (mut over, mut names) = (f64::INFINITY, HashMap::new());
        for user in used {
            // What it is made of has to be there still.
            let given = from.iter().flat_map(|nth| &steps[*nth].reads);
            let is_there = given.flat_map(wrote).all(|by| from.contains(by) || *by >= user);
            if begins[user] - over > takes && is_there {
                names.clear();
                let own = &mut more.entry(user).or_default().0;
                for nth in &from {
                    let mut again = steps[*nth].clone();
                    for tensor in &again.writes {
                        tensors.push(tensors[*tensor].clone());
                        memory.push(memory[*tensor]);
                        names.insert(*tensor, tensors.len() - 1);
                    }
                    rename(&mut again, &names);
                    own.push(again);
                }
            }
            if !names.is_empty() {
                more.entry(user).or_default().1.extend(steps[made].writes.iter().map(|tensor| (*tensor, names[tensor])));
            }
            over = if over.is_finite() { over.max(ends[user]) } else { ends[user] };
        }
    }
    let is_any = !more.is_empty();
    for (nth, mut step) in std::mem::take(steps).into_iter().enumerate() {
        if let Some((again, names)) = more.remove(&nth) {
            steps.extend(again);
            rename(&mut step, &names);
        }
        steps.push(step);
    }
    is_any
}

fn rename(step: &mut Step, names: &HashMap<usize, usize>) {
    let is = |tensor: &mut usize| *tensor = names.get(tensor).copied().unwrap_or(*tensor);
    step.reads.iter_mut().chain(&mut step.writes).for_each(is);
    if let Action::Loop { until, steps, .. } = &mut step.action {
        if let Until::Zero(flag) = until {
            is(flag);
        }
        steps.iter_mut().for_each(|step| rename(step, names));
    }
}

/// When the last step that needs a tensor is over, and its place among all.
type End = (f64, usize);

/// When steps are done, if each takes as long as it is thought to.
struct Times {
    /// Whether a step is of what was there before all steps alone, makes only what the program sees, and could wait.
    early: Vec<bool>,
    begins: Vec<f64>,
    ends: Vec<f64>,
}

impl Times {
    fn of(steps: &[Step], is_own: &dyn Fn(&usize) -> bool, tensors: &[Tensor], speeds: &Speeds) -> Self {
        // The steps that write each tensor, and those that read it.
        let [mut writers, mut readers]: [HashMap<usize, Vec<usize>>; 2] = Default::default();
        for (nth, step) in steps.iter().enumerate() {
            step.writes.iter().for_each(|tensor| writers.entry(*tensor).or_default().push(nth));
            step.reads.iter().for_each(|tensor| readers.entry(*tensor).or_default().push(nth));
        }
        let wrote = |tensor: &usize| writers.get(tensor).map_or(&[][..], Vec::as_slice);
        let read = |tensor: &usize| readers.get(tensor).map_or(&[][..], Vec::as_slice);
        let before = |nth: usize| move |by: &&usize| **by < nth;
        // What has to be over before a step: what made what it reads, and what needs or made what it puts something else for.
        let after = |nth: usize| {
            let made = steps[nth].reads.iter().chain(&steps[nth].writes).flat_map(wrote);
            made.chain(steps[nth].writes.iter().flat_map(read)).filter(before(nth))
        };
        // How much later each could begin than what it waits for lets it, if all that waits for nothing went on at once, and
        // still hold nothing up. Of the steps that take the longest one after the other, that is none.
        let takes: Vec<f64> = steps.iter().map(|step| seconds(step, tensors, speeds)).collect();
        let mut soonest = vec![0.0f64; steps.len()];
        for nth in 0..steps.len() {
            soonest[nth] = after(nth).map(|by| soonest[*by] + takes[*by]).fold(0.0, f64::max);
        }
        let all = soonest.iter().zip(&takes).map(|(begin, takes)| begin + takes).fold(0.0, f64::max);
        let mut latest: Vec<f64> = takes.iter().map(|takes| all - takes).collect();
        for nth in (0..steps.len()).rev() {
            after(nth).for_each(|by| latest[*by] = latest[*by].min(latest[nth] - takes[*by]));
        }
        let mut early = vec![false; steps.len()];
        for (nth, step) in steps.iter().enumerate() {
            let made = |tensor: &usize| is_own(tensor) && wrote(tensor).len() == 1 && !step.reads.contains(tensor);
            early[nth] = !matches!(step.action, Action::Loop { .. })
                && latest[nth] - soonest[nth] > 2.0 * takes[nth]
                && step.writes.iter().all(made)
                && step.reads.iter().all(|tensor| wrote(tensor).iter().filter(before(nth)).all(|by| early[*by]));
        }

        // Each as soon as it can be, both kinds one after the other.
        let (mut begins, mut ends) = (vec![0.0f64; steps.len()], vec![0.0f64; steps.len()]);
        let mut clocks = [0.0f64; 2];
        for nth in 0..steps.len() {
            let clock = &mut clocks[usize::from(early[nth])];
            begins[nth] = after(nth).fold(*clock, |ready, by| ready.max(ends[*by]));
            ends[nth] = begins[nth] + takes[nth];
            *clock = ends[nth];
        }
        // Then what is early as late as it can be: over before whatever has to wait for it, and before the next of its kind.
        // It may take twice as long as it is thought to, as an exchange seldom has all of a link.
        let (mut next, mut needed) = (f64::INFINITY, vec![f64::INFINITY; steps.len()]);
        for nth in (0..steps.len()).rev() {
            // What nothing waits for stays where it is.
            let last = next.min(needed[nth] - takes[nth]) - takes[nth];
            if early[nth] && last.is_finite() {
                next = last;
                begins[nth] = begins[nth].max(next);
                ends[nth] = begins[nth] + takes[nth];
            }
            after(nth).for_each(|by| needed[*by] = needed[*by].min(begins[nth]));
        }
        Self { early, begins, ends }
    }

    /// The steps in the order in which they begin, which is one that the program allows.
    fn order(&self) -> Vec<usize> {
        let of = |early: bool| (0..self.early.len()).filter(move |nth| self.early[*nth] == early);
        let (mut ahead, mut order) = (of(true).peekable(), Vec::with_capacity(self.early.len()));
        for nth in of(false) {
            while let Some(own) = ahead.next_if(|own| self.begins[*own] <= self.begins[nth]) {
                order.push(own);
            }
            order.push(nth);
        }
        order.extend(ahead);
        order
    }
}

/// How long `step` takes, or somewhat less: a kernel for its memory, or for its products where it multiplies matrices.
fn seconds(step: &Step, tensors: &[Tensor], speeds: &Speeds) -> f64 {
    let bytes = |of: &[usize]| of.iter().map(|tensor| tensors[*tensor].shape.bytes() as f64).sum::<f64>();
    let all = bytes(&step.reads) + bytes(&step.writes);
    match &step.action {
        Action::Exchange(..) => speeds.start + bytes(&step.reads).max(bytes(&step.writes)) / speeds.link,
        Action::Loop { until, steps, .. } => {
            let turn: f64 = steps.iter().map(|step| seconds(step, tensors, speeds)).sum();
            turn * if let Until::Count(count) = until { f64::from(*count) } else { crate::partition::SOME }
        }
        Action::Launch(kernel) if kernel.plain.is_none() && step.reads.len() > 1 => {
            // Rows by columns, columns by more, and rows by those.
            let sizes = [step.reads[0], step.reads[1], step.writes[0]].map(|tensor| tensors[tensor].shape.count() as f64);
            (all / speeds.memory).max(sizes.iter().product::<f64>().sqrt() / speeds.products)
        }
        _ => all / speeds.memory,
    }
}
