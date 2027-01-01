use rime_graph::{Collective, Event, Kind, Schedule, Turns, last_writer};

use crate::graph::StepPlan;
use crate::step::{Action, ConditionalKind, Frame, Node, Route, Slot, Until};
use crate::RuntimeError;

/// The collectives of a step in the order its plan keeps them in, and the loops they are in, for the ranks to
/// compare. `network` is what every collective writes, and so every loop that has one.
pub(crate) fn schedule(
    plan: &StepPlan,
    frame: &Frame,
    slots: &[Slot],
    network: Option<usize>,
) -> Result<Schedule, RuntimeError> {
    let mut writer = Writer {
        slots,
        network,
        schedule: Schedule::default(),
    };
    writer.write(plan, frame)?;
    Ok(writer.schedule)
}

struct Writer<'a> {
    slots: &'a [Slot],
    network: Option<usize>,
    schedule: Schedule,
}

impl Writer<'_> {
    /// Adds the events of `frame`, and returns the first event of each of its operations that is a collective.
    fn write(
        &mut self,
        plan: &StepPlan,
        frame: &Frame,
    ) -> Result<Vec<Option<usize>>, RuntimeError> {
        let mut firsts = vec![None; frame.nodes.len()];
        let mut loops = plan.loops.iter();
        let mut branches = plan.branches.iter();
        for (op, node) in frame.nodes.iter().enumerate() {
            match &node.action {
                Action::Collective {
                    among,
                    kind,
                    from,
                    pairs,
                } => {
                    firsts[op] = Some(self.schedule.events.len());
                    let group = add(&mut self.schedule.groups, among.group());
                    let kind = match kind {
                        Kind::Permute(_) => {
                            Kind::Permute(add(&mut self.schedule.permutations, from))
                        }
                        kind => *kind,
                    };
                    for (i, pair) in pairs.iter().enumerate() {
                        // As the step has them. What NCCL is asked for may be alike where these are not.
                        let from = pair.shape;
                        self.schedule.events.push(Event::Collective(Collective {
                            group,
                            kind,
                            element: from.dtype as u32,
                            count: from.checked_numel().expect("its bytes were counted"),
                            joined: i > 0,
                        }));
                    }
                }
                // Its devices meet as in a collective, in the order of the others.
                Action::Send { among: Some(among), pieces, from } => {
                    firsts[op] = Some(self.schedule.events.len());
                    let group = add(&mut self.schedule.groups, among.group());
                    for (index, piece) in pieces.iter().enumerate() {
                        let (raw_kind, count, element) = piece.route.description();
                        let kind = match raw_kind {
                            Kind::Permute(_) => {
                                Kind::Permute(add(&mut self.schedule.permutations, from))
                            }
                            other => other,
                        };
                        self.schedule.events.push(Event::Collective(Collective {
                            group, kind, element, count, joined: index != 0,
                        }));
                    }
                }
                Action::Loop { until, body, .. } => {
                    let (_, turn) = loops.next().expect("every loop has a plan");
                    if !node
                        .accesses
                        .iter()
                        .any(|access| Some(access.tensor) == self.network)
                    {
                        continue;
                    }
                    let begin = self.schedule.events.len();
                    // What it is turns out once its events are there.
                    self.schedule.events.push(Event::End);
                    let within = self.write(turn, body)?;
                    let turns = match *until {
                        Until::Turns(count) => Turns::Count(count),
                        Until::OnceIf(flag) => {
                            Turns::If(self.all_reduce(plan, frame, &firsts, op, flag)?)
                        }
                        Until::Zero(flag) => Turns::While {
                            first: self.all_reduce(plan, frame, &firsts, op, flag)?,
                            again: self.all_reduce(turn, body, &within, body.nodes.len(), flag)?,
                        },
                        Until::DynamicCount { limit, early_exit } => {
                            if body.nodes.iter().any(|n| self.writes_flag(n, limit)) {
                                return Err(RuntimeError::OwnWord);
                            }
                            let limit_ev = self.all_reduce(plan, frame, &firsts, op, limit)?;
                            match early_exit {
                                None => Turns::DynamicCount(limit_ev),
                                Some(early) => {
                                    let first = self.all_reduce(plan, frame, &firsts, op, early)?;
                                    let again = self.all_reduce(turn, body, &within, body.nodes.len(), early)?;
                                    Turns::DynamicWhile { limit: limit_ev, first, again }
                                }
                            }
                        }
                    };
                    self.schedule.events[begin] = Event::Begin(turns);
                    self.schedule.events.push(Event::End);
                }
                Action::Conditional { selector, kind, bodies, .. } => {
                    let (_, arm_plans) = branches.next().expect("every conditional has arm plans");
                    if !node
                        .accesses
                        .iter()
                        .any(|access| Some(access.tensor) == self.network)
                    {
                        continue;
                    }
                    let first = self.all_reduce(plan, frame, &firsts, op, *selector)?;
                    for (arm_idx, (arm_body, arm_plan)) in bodies.iter().zip(arm_plans).enumerate() {
                        let arm_has_net = arm_body
                            .nodes
                            .iter()
                            .any(|n| n.accesses.iter().any(|a| Some(a.tensor) == self.network));
                        if !arm_has_net {
                            continue;
                        }
                        // Map each collective-bearing arm to its exact execution predicate:
                        // `IfElse` arm 0 runs iff `word(first) != 0` (`Turns::If`), `IfElse` arm 1
                        // runs iff `word(first) == 0` (`Turns::Case { arm: 0 }`), and `Switch` arm
                        // `k` runs iff `word(first) == k` (`Turns::Case { arm: k }`).
                        let turns = match (kind, arm_idx) {
                            (ConditionalKind::IfElse, 0) => Turns::If(first),
                            (ConditionalKind::IfElse, _) => Turns::Case { first, arm: 0 },
                            (ConditionalKind::Switch, k) => Turns::Case { first, arm: k as u32 },
                        };
                        self.schedule.events.push(Event::Begin(turns));
                        let _ = self.write(arm_plan, arm_body)?;
                        self.schedule.events.push(Event::End);
                    }
                }
                _ => {}
            }
        }
        Ok(firsts)
    }

    fn writes_flag(&self, node: &Node, flag: usize) -> bool {
        let (owner, (first, length)) = Slot::range(self.slots, flag);
        let overlaps = |slot, sub: Option<(u64, u64)>| {
            let (base, (at, bytes)) = Slot::range(self.slots, slot);
            let (off, span) = sub.unwrap_or((0, bytes));
            base == owner && rime_graph::overlap(at + off, span, first, length)
        };
        match &node.action {
            Action::Launch { rets, scratch, .. } => {
                rets.iter().any(|ret| overlaps(ret.slot, None)) || scratch.iter().any(|view| {
                    view.writes && overlaps(view.slot, Some((view.first, view.span)))
                })
            }
            Action::Loop { body, .. } => body.nodes.iter().any(|node| self.writes_flag(node, flag)),
            Action::Conditional { bodies, .. } => {
                bodies.iter().any(|body| body.nodes.iter().any(|node| self.writes_flag(node, flag)))
            }
            Action::Fill { slot, span, .. } => overlaps(*slot, *span),
            Action::Barrier => false,
            _ => node.accesses.iter().any(|a| a.writes() && overlaps(a.tensor, None)),
        }
    }

    /// The event that wrote the word in `flag` last before operation `before`, if that is an all-reduce whose
    /// result is that word.
    fn all_reduce(
        &self,
        plan: &StepPlan,
        frame: &Frame,
        firsts: &[Option<usize>],
        before: usize,
        flag: usize,
    ) -> Result<usize, RuntimeError> {
        // Placement orders roots. Agreement is about an exact word:
        // independently constructed views can denote the same word,
        // but another offset in the same allocation never suffices.
        let word = Slot::range(self.slots, flag);
        let is_flag = |slot| Slot::range(self.slots, slot) == word;
        let root = Slot::root(self.slots, flag);
        let tensor = plan.slots.iter().position(|&slot| slot == root);
        // A later store to another view of the same root does not
        // change this word. Use the checked order to visit possible
        // writers and their original accesses to distinguish slices.
        let op = tensor.and_then(|tensor| {
            let mut end = before;
            while let Some(i) = last_writer(&plan.program, end, tensor) {
                if self.writes_flag(&frame.nodes[i], flag) {
                    return Some(i);
                }
                end = i;
            }
            None
        });
        let event = op.and_then(|op| match &frame.nodes[op].action {
            Action::Collective {
                kind: Kind::AllReduce(_),
                pairs,
                ..
            } => {
                let pair = pairs.iter().position(|pair| is_flag(pair.to))?;
                Some(firsts[op]? + pair)
            }
            Action::Send { pieces, among: Some(_), .. } => {
                let pair = pieces.iter().position(|p| match p.route {
                    Route::Maximum { result, .. } => is_flag(result),
                    Route::Reduce { desc, output, .. } if !desc.scatter => is_flag(output),
                    _ => false,
                })?;
                Some(firsts[op]? + pair)
            }
            _ => None,
        });
        event.ok_or(RuntimeError::OwnWord)
    }
}

/// The place of `item` in `known`, at whose end it is put where it is not there yet.
fn add<T: Clone + PartialEq>(known: &mut Vec<T>, item: &T) -> usize {
    let found = known.iter().position(|known| known == item);
    found.unwrap_or_else(|| {
        known.push(item.clone());
        known.len() - 1
    })
}
