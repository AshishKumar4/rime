//! Whether ranks can run their schedules together, against running them: in any order the ranks may come, and
//! with loops that go on for as long as the words they look at say.

mod common;

use common::Random;
use rime_graph::Disagreement::{self, Malformed, Stuck};
use rime_graph::{
    Access, AccessKind, Collective, Event, Group, Kind, Memory, Program, Reduction, Schedule,
    Turns, agree, last_writer,
};

/// What a step does, seen from outside: each part among some of the ranks.
enum Part {
    /// The number tells it from all others.
    Collective(usize, usize, Collective),
    Loop(usize, Turns, Vec<Part>),
}

/// A random step of ranks that agree.
struct Step {
    groups: Vec<Group>,
    permutations: Vec<Vec<usize>>,
    parts: Vec<Part>,
    ranks: usize,
}

/// Whom each of `ranks` ranks gets from, some of them from none.
fn permutation(random: &mut Random, ranks: usize) -> Vec<usize> {
    let mut from: Vec<usize> = (0..ranks).collect();
    for i in 0..ranks {
        from.swap(i, random.below(ranks));
    }
    for from in &mut from {
        if random.below(4) == 0 {
            *from = ranks;
        }
    }
    from
}

impl Step {
    fn new(random: &mut Random) -> Self {
        let ranks = 1 + random.below(5);
        // Every rank, some pairs under several names, and a few more.
        let mut groups = vec![Group {
            name: 0,
            ranks: (0..ranks).collect(),
        }];
        for name in 1..2 + random.below(5) {
            let mut among: Vec<usize> = (0..ranks).filter(|_| random.below(2) == 0).collect();
            if random.below(2) == 0 {
                among.reverse();
            }
            if !among.is_empty() {
                groups.push(Group {
                    name: name as u64,
                    ranks: among,
                });
            }
        }
        // Two for each group.
        let two = groups.iter().chain(&groups);
        let permutations = two
            .map(|group| permutation(random, group.ranks.len()))
            .collect();
        let mut step = Self {
            groups,
            permutations,
            parts: Vec::new(),
            ranks,
        };
        let mut made = 0;
        step.parts = step.some(random, 0, 0, &mut made);
        step
    }

    fn some(
        &self,
        random: &mut Random,
        within: usize,
        depth: usize,
        made: &mut usize,
    ) -> Vec<Part> {
        let inside = |group: &Group| {
            group
                .ranks
                .iter()
                .all(|rank| self.groups[within].ranks.contains(rank))
        };
        let groups: Vec<usize> = (0..self.groups.len())
            .filter(|&i| inside(&self.groups[i]))
            .collect();
        let mut parts = Vec::new();
        let all_reduce = |random: &mut Random, group, parts: &mut Vec<Part>, made: &mut usize| {
            *made += 1;
            let kind = Kind::AllReduce([Reduction::Sum, Reduction::Max][random.below(2)]);
            let what = Collective {
                group,
                kind,
                element: 3,
                count: 1,
                joined: false,
            };
            parts.push(Part::Collective(*made, group, what));
            *made
        };
        for _ in 0..random.below(5) {
            let group = groups[random.below(groups.len())];
            if depth < 2 && random.below(4) == 0 {
                let kind = random.below(4);
                let first = if kind <= 1 {
                    all_reduce(random, group, &mut parts, made)
                } else {
                    0
                };
                let mut body = self.some(random, group, depth + 1, made);
                let turns = match kind {
                    0 => {
                        let again = all_reduce(random, group, &mut body, made);
                        Turns::While { first, again }
                    }
                    1 => Turns::If(first),
                    n => Turns::Count((n - 1) as u32),
                };
                parts.push(Part::Loop(group, turns, body));
                continue;
            }
            for joined in 0..1 + random.below(2) {
                *made += 1;
                let reduction = Reduction::Sum;
                let kinds = [
                    Kind::AllReduce(reduction),
                    Kind::AllGather,
                    Kind::ReduceScatter(reduction),
                    Kind::AllToAll,
                    Kind::Permute(group + random.below(2) * self.groups.len()),
                ];
                let kind = kinds[random.below(5)];
                let (element, count) = (random.below(2) as u32, 1 + random.below(2) as u64);
                let what = Collective {
                    group,
                    kind,
                    element,
                    count,
                    joined: joined > 0,
                };
                parts.push(Part::Collective(*made, group, what));
            }
        }
        parts
    }

    /// Each rank's own part of it.
    fn schedules(&self) -> Vec<Schedule> {
        let of = |rank| {
            let mine = |group: &&Group| group.ranks.contains(&rank);
            let groups: Vec<Group> = self.groups.iter().filter(mine).cloned().collect();
            let mut schedule = Schedule {
                groups,
                ..Schedule::default()
            };
            self.project(&self.parts, &mut Vec::new(), &mut schedule);
            schedule
        };
        (0..self.ranks).map(of).collect()
    }

    /// `numbers` are those of the collectives so far that are in the schedule, with their places.
    fn project(&self, parts: &[Part], numbers: &mut Vec<(usize, usize)>, to: &mut Schedule) {
        let place = |numbers: &[(usize, usize)], number| {
            numbers
                .iter()
                .find(|(known, _)| *known == number)
                .unwrap()
                .1
        };
        for part in parts {
            let group = match part {
                Part::Collective(_, group, _) | Part::Loop(group, ..) => &self.groups[*group],
            };
            let Some(group) = to.groups.iter().position(|mine| mine == group) else {
                continue;
            };
            match part {
                Part::Collective(number, _, what) => {
                    numbers.push((*number, to.events.len()));
                    let kind = match what.kind {
                        // Each rank has numbers of its own for them.
                        Kind::Permute(from) => {
                            to.permutations.push(self.permutations[from].clone());
                            Kind::Permute(to.permutations.len() - 1)
                        }
                        kind => kind,
                    };
                    to.events.push(Event::Collective(Collective {
                        group,
                        kind,
                        ..*what
                    }));
                }
                Part::Loop(_, turns, body) => {
                    let begin = to.events.len();
                    to.events.push(Event::End);
                    self.project(body, numbers, to);
                    // A loop a rank has no collective in is its own affair.
                    if to.events.len() == begin + 1 {
                        to.events.pop();
                        continue;
                    }
                    let turns = match *turns {
                        Turns::If(first) => Turns::If(place(numbers, first)),
                        Turns::Case { first, arm } => Turns::Case {
                            first: place(numbers, first),
                            arm,
                        },
                        Turns::DynamicCount(limit) => Turns::DynamicCount(place(numbers, limit)),
                        Turns::DynamicWhile { limit, first, again } => Turns::DynamicWhile {
                            limit: place(numbers, limit),
                            first: place(numbers, first),
                            again: place(numbers, again),
                        },
                        Turns::While { first, again } => Turns::While {
                            first: place(numbers, first),
                            again: place(numbers, again),
                        },
                        count => count,
                    };
                    to.events[begin] = Event::Begin(turns);
                    to.events.push(Event::End);
                }
            }
        }
    }
}

/// Runs the ranks, and says whether all of them get to the end. Which goes next is up to chance. An all-reduce
/// leaves the same word on its ranks, by chance zero; any other collective leaves each a word of its own.
fn run(schedules: &[Schedule], random: &mut Random) -> bool {
    struct Rank {
        at: usize,
        /// The loops it is in: where each starts, and the turns it has left where it counts them.
        loops: Vec<(usize, u32)>,
        words: Vec<usize>,
    }
    // Until something is written there, a word is whatever it is.
    let mut ranks: Vec<Rank> = (schedules.iter())
        .map(|schedule| Rank {
            at: 0,
            loops: Vec::new(),
            words: (schedule.events.iter()).map(|_| random.below(2)).collect(),
        })
        .collect();
    // Up to the next collective, which is all a rank ever waits at.
    let go_on = |rank: &mut Rank, events: &[Event]| {
        while let Some(event) = events.get(rank.at) {
            match *event {
                Event::Collective(_) => return,
                Event::Begin(turns) => {
                    let turns = match turns {
                        Turns::Count(count) => count,
                        Turns::If(first) => u32::from(rank.words[first] != 0),
                        Turns::Case { first, arm } => u32::from(rank.words[first] as u32 == arm),
                        Turns::DynamicCount(limit) => rank.words[limit] as u32,
                        Turns::DynamicWhile { limit, first, .. } => {
                            if rank.words[first] == 0 {
                                rank.words[limit] as u32
                            } else {
                                0
                            }
                        }
                        Turns::While { first, .. } => rank.words[first] as u32,
                    };
                    if turns > 0 {
                        rank.loops.push((rank.at, turns));
                        rank.at += 1;
                        continue;
                    }
                    let mut open = 0;
                    loop {
                        match events[rank.at] {
                            Event::Begin(_) => open += 1,
                            Event::End => open -= 1,
                            Event::Collective(_) => {}
                        }
                        rank.at += 1;
                        if open == 0 {
                            break;
                        }
                    }
                }
                Event::End => {
                    let (begin, left) = rank.loops.pop().unwrap();
                    let left = match events[begin] {
                        Event::Begin(Turns::While { again, .. }) => rank.words[again] as u32,
                        Event::Begin(Turns::DynamicWhile { again, .. }) => {
                            if rank.words[again] == 0 {
                                left - 1
                            } else {
                                0
                            }
                        }
                        _ => left - 1,
                    };
                    if left > 0 {
                        rank.loops.push((begin, left));
                        rank.at = begin + 1;
                    } else {
                        rank.at += 1;
                    }
                }
            }
        }
    };
    for (rank, schedule) in ranks.iter_mut().zip(schedules) {
        go_on(rank, &schedule.events);
    }
    // Loops that go on by chance end by chance, long before this many collectives.
    for _ in 0..100_000 {
        let at = |rank: usize| match schedules[rank].events.get(ranks[rank].at) {
            Some(&Event::Collective(what)) => {
                let group = &schedules[rank].groups[what.group];
                let (kind, from) = match what.kind {
                    Kind::Permute(from) => {
                        (Kind::Permute(0), &schedules[rank].permutations[from][..])
                    }
                    kind => (kind, &[][..]),
                };
                let what = Collective {
                    group: 0,
                    kind,
                    ..what
                };
                Some((group, from, what))
            }
            _ => None,
        };
        let ready: Vec<usize> = (0..schedules.len())
            .filter(|&rank| {
                at(rank)
                    .is_some_and(|mine| mine.0.ranks.iter().all(|&other| at(other) == Some(mine)))
            })
            .collect();
        if ready.is_empty() {
            return (0..schedules.len()).all(|rank| at(rank).is_none());
        }
        let (group, _, what) = at(ready[random.below(ready.len())]).unwrap();
        let word = random.below(2);
        for &rank in &group.ranks {
            let same = matches!(what.kind, Kind::AllReduce(_));
            let event = ranks[rank].at;
            ranks[rank].words[event] = if same { word } else { random.below(2) };
            ranks[rank].at += 1;
            go_on(&mut ranks[rank], &schedules[rank].events);
        }
    }
    panic!("the loops never end");
}

/// One change to one rank's schedule.
fn change(schedules: &mut [Schedule], random: &mut Random) {
    let rank = random.below(schedules.len());
    let Schedule {
        groups,
        permutations,
        events,
    } = &mut schedules[rank];
    let (count, last) = (events.len(), groups.len());
    if count == 0 {
        let what = Collective {
            group: 0,
            kind: Kind::AllGather,
            element: 0,
            count: 1,
            joined: false,
        };
        events.push(Event::Collective(what));
        return;
    }
    let event = random.below(count);
    match (random.below(7), &mut events[event]) {
        (6, _) if !permutations.is_empty() => {
            let count_of = permutations.len();
            let from = &mut permutations[random.below(count_of)];
            let (one, other) = (random.below(from.len()), random.below(from.len()));
            match random.below(2) {
                0 => from.swap(one, other),
                _ => from[one] = other,
            }
        }
        (0, _) if event + 1 < count => events.swap(event, event + 1),
        (1, _) => drop(events.remove(event)),
        (2, &mut copied) => events.insert(event, copied),
        (3, _) => match &mut groups[random.below(last)] {
            group if random.below(2) == 0 => group.ranks.reverse(),
            group => group.name += 100,
        },
        (4, Event::Collective(what)) => what.group = random.below(last),
        (_, Event::Collective(what)) => match random.below(4) {
            0 => what.count += 1,
            1 => what.element += 1,
            2 => what.joined = !what.joined,
            _ => what.kind = [Kind::AllGather, Kind::AllReduce(Reduction::Max)][random.below(2)],
        },
        (_, Event::Begin(Turns::If(first))) => {
            *first = random.below(count);
        }
        (_, Event::Begin(Turns::Case { first, arm })) => {
            if random.below(2) == 0 {
                *first = random.below(count);
            } else {
                *arm = random.below(3) as u32;
            }
        }
        (_, Event::Begin(Turns::DynamicCount(limit))) => {
            *limit = random.below(count);
        }
        (_, Event::Begin(Turns::DynamicWhile { limit, first, again })) => {
            *[limit, first, again][random.below(3)] = random.below(count);
        }
        (_, Event::Begin(Turns::While { first, again })) => {
            *[first, again][random.below(2)] = random.below(count);
        }
        (_, Event::Begin(turns)) => *turns = Turns::Count(1 + random.below(3) as u32),
        (_, Event::End) => events.push(Event::End),
    }
}

#[test]
fn ranks_that_agree_get_to_the_end_and_others_do_not() {
    let mut random = Random(7);
    let (mut refused, mut accepted, mut looped) = (0, 0, 0);
    for _ in 0..20_000 {
        let mut schedules = Step::new(&mut random).schedules();
        assert_eq!(agree(&schedules), Ok(()), "{schedules:#?}");
        assert!(run(&schedules, &mut random), "{schedules:#?}");
        for _ in 0..1 + random.below(2) {
            change(&mut schedules, &mut random);
        }
        let mut events = schedules.iter().flat_map(|schedule| &schedule.events);
        let loops = events.any(|event| !matches!(event, Event::Collective(_)));
        match agree(&schedules) {
            Ok(()) => {
                accepted += 1;
                looped += usize::from(loops);
                for _ in 0..4 {
                    assert!(run(&schedules, &mut random), "{schedules:#?}");
                }
            }
            Err(Malformed { .. }) => {}
            // With loops this may be too careful: ranks may take the same turns by other means.
            Err(Stuck { .. }) => {
                refused += 1;
                assert!(loops || !run(&schedules, &mut random), "{schedules:#?}");
            }
        }
    }
    assert!(
        refused > 5_000 && accepted > 1_000 && looped > 300,
        "{refused} {accepted} {looped}"
    );
}

fn group(name: u64, ranks: &[usize]) -> Group {
    Group {
        name,
        ranks: ranks.to_vec(),
    }
}

fn all_reduce(group: usize) -> Event {
    let kind = Kind::AllReduce(Reduction::Max);
    Event::Collective(Collective {
        group,
        kind,
        element: 3,
        count: 1,
        joined: false,
    })
}

/// The ways ranks come to wait forever, and which of them the answer names.
#[test]
fn the_answer_says_who_waits_for_whom() {
    let pair = |events: &[Event]| Schedule {
        groups: vec![group(1, &[0, 1]), group(2, &[0, 1])],
        permutations: Vec::new(),
        events: events.to_vec(),
    };
    // One goes first here and the other there. Each rank waits for the other.
    let crossed = [
        pair(&[all_reduce(0), all_reduce(1)]),
        pair(&[all_reduce(1), all_reduce(0)]),
    ];
    assert_eq!(
        agree(&crossed),
        Err(Stuck {
            rank: 0,
            event: 0,
            other: 1,
            at: 0
        })
    );
    // A rank that has one fewer.
    let missing = [
        pair(&[all_reduce(0), all_reduce(0)]),
        pair(&[all_reduce(0)]),
    ];
    assert_eq!(
        agree(&missing),
        Err(Stuck {
            rank: 0,
            event: 1,
            other: 1,
            at: 1
        })
    );

    // Three ranks, each pair with a communicator of its own, each starting with its next neighbour: all
    // wait in a ring, though no two disagree on the order of what they share.
    let ring = |rank: usize| {
        let next = [[0, 1], [1, 2], [2, 0]];
        let (with_next, with_last) = (next[rank], next[(rank + 2) % 3]);
        Schedule {
            groups: vec![
                group(rank as u64, &with_next),
                group((rank as u64 + 2) % 3, &with_last),
            ],
            permutations: Vec::new(),
            events: vec![all_reduce(0), all_reduce(1)],
        }
    };
    let mut ring = [ring(0), ring(1), ring(2)];
    assert_eq!(
        agree(&ring),
        Err(Stuck {
            rank: 0,
            event: 0,
            other: 1,
            at: 0
        })
    );
    ring[2].events.swap(0, 1);
    assert_eq!(agree(&ring), Ok(()));

    // A loop that goes on while a word is not zero, and what each rank takes that word from.
    let turns = |first, again| Event::Begin(Turns::While { first, again });
    let looped = |first| {
        pair(&[
            all_reduce(0),
            all_reduce(0),
            turns(first, 3),
            all_reduce(0),
            Event::End,
        ])
    };
    assert_eq!(agree(&[looped(1), looped(1)]), Ok(()));
    assert_eq!(
        agree(&[looped(1), looped(0)]),
        Err(Stuck {
            rank: 0,
            event: 2,
            other: 1,
            at: 2
        })
    );
    // One-shot conditional (`Turns::If`): requires no selector rewrite in the body, agrees on
    // matching entry all-reduce, and rejects mismatched `If` vs `While` even with identical body.
    let one_shot = |first| {
        pair(&[
            all_reduce(0),
            all_reduce(0),
            Event::Begin(Turns::If(first)),
            all_reduce(0),
            Event::End,
        ])
    };
    assert_eq!(agree(&[one_shot(1), one_shot(1)]), Ok(()));
    assert_eq!(
        agree(&[one_shot(1), one_shot(0)]),
        Err(Stuck { rank: 0, event: 2, other: 1, at: 2 })
    );
    assert_eq!(
        agree(&[one_shot(1), looped(1)]),
        Err(Stuck { rank: 0, event: 2, other: 1, at: 2 })
    );
    assert_eq!(
        Schedule::from_bytes(&one_shot(1).to_bytes()).as_ref(),
        Some(&one_shot(1))
    );
    // Exact arm-match (`Turns::Case`), dynamic count (`Turns::DynamicCount`), and early-exit
    // dynamic count (`Turns::DynamicWhile`) are each distinct and reject cross-kind mismatches.
    let switch_arm = |first, arm| {
        pair(&[
            all_reduce(0),
            all_reduce(0),
            Event::Begin(Turns::Case { first, arm }),
            all_reduce(0),
            Event::End,
        ])
    };
    let dyn_cnt = |limit| {
        pair(&[
            all_reduce(0),
            all_reduce(0),
            Event::Begin(Turns::DynamicCount(limit)),
            all_reduce(0),
            Event::End,
        ])
    };
    let dyn_while = |limit, first, again| {
        pair(&[
            all_reduce(0),
            all_reduce(0),
            Event::Begin(Turns::DynamicWhile { limit, first, again }),
            all_reduce(0),
            Event::End,
        ])
    };
    assert_eq!(agree(&[switch_arm(1, 0), switch_arm(1, 0)]), Ok(()));
    assert_eq!(agree(&[switch_arm(1, 0), switch_arm(1, 1)]), Err(Stuck { rank: 0, event: 2, other: 1, at: 2 }));
    assert_eq!(agree(&[switch_arm(1, 0), one_shot(1)]), Err(Stuck { rank: 0, event: 2, other: 1, at: 2 }));
    assert_eq!(agree(&[dyn_cnt(1), dyn_cnt(1)]), Ok(()));
    assert_eq!(agree(&[dyn_cnt(1), one_shot(1)]), Err(Stuck { rank: 0, event: 2, other: 1, at: 2 }));
    assert_eq!(agree(&[dyn_while(0, 1, 3), dyn_while(0, 1, 3)]), Ok(()));
    assert_eq!(agree(&[dyn_while(0, 1, 3), dyn_while(1, 1, 3)]), Err(Stuck { rank: 0, event: 2, other: 1, at: 2 }));
    assert_eq!(agree(&[dyn_while(0, 1, 3), looped(1)]), Err(Stuck { rank: 0, event: 2, other: 1, at: 2 }));
    for sched in [switch_arm(1, 2), dyn_cnt(1), dyn_while(0, 1, 3)] {
        assert_eq!(Schedule::from_bytes(&sched.to_bytes()).as_ref(), Some(&sched));
    }
    let gathered = |event| match event {
        Event::Collective(what) => Event::Collective(Collective {
            kind: Kind::AllToAll,
            ..what
        }),
        other => other,
    };
    let mut own_word = looped(1);
    own_word.events[1] = gathered(own_word.events[1]);
    let malformed: Result<(), Disagreement> = Err(Malformed { rank: 0, event: 2 });
    assert_eq!(agree(&[own_word.clone(), own_word]), malformed);
    // Two all-reduces in each turn, and ranks that go on by one or the other.
    let either = |again| {
        pair(&[
            all_reduce(0),
            Event::Begin(Turns::While { first: 0, again }),
            all_reduce(0),
            all_reduce(0),
            Event::End,
        ])
    };
    assert_eq!(agree(&[either(3), either(3)]), Ok(()));
    assert_eq!(
        agree(&[either(3), either(2)]),
        Err(Stuck {
            rank: 0,
            event: 4,
            other: 1,
            at: 4
        })
    );
    // A word from a loop before, which may have taken no turns.
    let before = pair(&[
        all_reduce(0),
        turns(0, 2),
        all_reduce(0),
        Event::End,
        turns(2, 5),
        all_reduce(0),
        Event::End,
    ]);
    assert_eq!(
        agree(&[before.clone(), before]),
        Err(Malformed { rank: 0, event: 4 })
    );
    // A word that only some turns write, those of a loop within, is not known to be the same.
    let within = pair(&[
        all_reduce(0),
        turns(0, 3),
        Event::Begin(Turns::Count(1)),
        all_reduce(0),
        Event::End,
        Event::End,
    ]);
    assert_eq!(
        agree(&[within.clone(), within]),
        Err(Malformed { rank: 0, event: 5 })
    );

    // Groups that no communicator can be, and a rank in one it is not of.
    let alone = |ranks: &[usize]| Schedule {
        groups: vec![group(1, ranks)],
        permutations: Vec::new(),
        events: vec![all_reduce(0)],
    };
    for ranks in [&[0, 0][..], &[0, 2], &[1], &[]] {
        assert_eq!(
            agree(&[alone(ranks), alone(&[1])]),
            Err(Malformed { rank: 0, event: 0 }),
            "{ranks:?}"
        );
    }
    // One started together with nothing, or with another group's, and a loop that never ends.
    let joined = |group| match all_reduce(group) {
        Event::Collective(what) => Event::Collective(Collective {
            joined: true,
            ..what
        }),
        other => other,
    };
    for (events, event) in [
        (&[joined(0)][..], 0),
        (&[all_reduce(0), joined(1)], 1),
        (&[all_reduce(2)], 0),
        (&[Event::Begin(Turns::Count(1)), joined(0), Event::End], 1),
        (&[Event::Begin(Turns::Count(1)), all_reduce(0)], 0),
        (&[Event::End], 0),
    ] {
        let both = [pair(events), pair(events)];
        assert_eq!(
            agree(&both),
            Err(Malformed { rank: 0, event }),
            "{events:?}"
        );
    }

    // Four ranks in a loop, in rows and columns. No rank has a collective with the one across from it, but
    // all are in the loop, and all must take as many turns.
    let grid = |turns: [u32; 4]| -> Vec<Schedule> {
        let of = |rank: usize| Schedule {
            groups: vec![
                group(rank as u64 / 2, &[rank / 2 * 2, rank / 2 * 2 + 1]),
                group(2 + rank as u64 % 2, &[rank % 2, rank % 2 + 2]),
            ],
            permutations: Vec::new(),
            events: vec![
                Event::Begin(Turns::Count(turns[rank])),
                all_reduce(0),
                all_reduce(1),
                Event::End,
            ],
        };
        (0..4).map(of).collect()
    };
    assert_eq!(agree(&grid([2; 4])), Ok(()));
    assert_eq!(
        agree(&grid([2, 2, 2, 3])),
        Err(Stuck {
            rank: 0,
            event: 0,
            other: 3,
            at: 0
        })
    );

    // A rank with a loop of its own before the one it shares, though the two start alike.
    let turn = [Event::Begin(Turns::Count(2)), all_reduce(0), Event::End];
    let own = [Event::Begin(Turns::Count(2)), all_reduce(1), Event::End];
    let shared = Schedule {
        groups: vec![group(1, &[0, 1])],
        permutations: Vec::new(),
        events: turn.to_vec(),
    };
    let more = Schedule {
        groups: vec![group(1, &[0, 1]), group(2, &[1])],
        permutations: Vec::new(),
        events: [own, turn].concat(),
    };
    assert_eq!(agree(&[shared, more]), Ok(()));
}

/// Ranks have to mean the same givers and takers, and what they mean has to be a permutation, or part of one.
#[test]
fn ranks_agree_on_who_gets_from_whom() {
    let permute = |permutations: &[&[usize]], number: usize| Schedule {
        groups: vec![group(1, &[0, 1, 2])],
        permutations: permutations.iter().map(|from| from.to_vec()).collect(),
        events: vec![Event::Collective(Collective {
            group: 0,
            kind: Kind::Permute(number),
            element: 3,
            count: 1,
            joined: false,
        })],
    };
    let ranks = |one: Schedule, last: Schedule| agree(&[one.clone(), one, last]);
    // A ring; one that gives and gets nothing beside one that gives itself; each by another number.
    for from in [[2, 0, 1], [3, 0, 2], [3, 3, 3]] {
        assert_eq!(
            ranks(permute(&[&from], 0), permute(&[&[0, 1, 2], &from], 1)),
            Ok(())
        );
    }
    let stuck = Err(Stuck {
        rank: 0,
        event: 0,
        other: 2,
        at: 0,
    });
    for other in [[1, 2, 0], [3, 0, 1], [2, 0, 3]] {
        assert_eq!(
            ranks(permute(&[&[2, 0, 1]], 0), permute(&[&other], 0)),
            stuck
        );
    }
    let mut gather = permute(&[&[2, 0, 1]], 0);
    gather.events = vec![Event::Collective(Collective {
        group: 0,
        kind: Kind::AllGather,
        element: 3,
        count: 1,
        joined: false,
    })];
    assert_eq!(ranks(permute(&[&[2, 0, 1]], 0), gather), stuck);
    // Too few or too many, one that gives twice, a rank there is none of, and a number there is none of.
    let wrong: [(&[usize], usize); 5] = [
        (&[1, 0], 0),
        (&[1, 0, 2, 3], 0),
        (&[1, 1, 2], 0),
        (&[4, 0, 1], 0),
        (&[2, 0, 1], 1),
    ];
    for (from, number) in wrong {
        let malformed = Err(Malformed { rank: 0, event: 0 });
        assert_eq!(
            ranks(permute(&[from], number), permute(&[from], number)),
            malformed,
            "{from:?}"
        );
    }
}

#[test]
fn a_schedule_survives_as_bytes_and_other_bytes_are_refused() {
    let mut random = Random(11);
    for _ in 0..2_000 {
        let mut schedules = Step::new(&mut random).schedules();
        change(&mut schedules, &mut random);
        for schedule in &schedules {
            let mut bytes = schedule.to_bytes();
            assert_eq!(Schedule::from_bytes(&bytes).as_ref(), Some(schedule));
            assert_eq!(
                Schedule::from_bytes(&bytes[..random.below(bytes.len())]),
                None
            );
            let at = random.below(bytes.len());
            bytes[at] ^= 1 << random.below(8);
            // Whatever it is now, it is no longer what it was.
            assert_ne!(Schedule::from_bytes(&bytes).as_ref(), Some(schedule));
        }
    }
}

#[test]
fn the_last_writer_is_found_by_the_bytes_it_writes() {
    let write = |tensor| Access {
        tensor,
        kind: AccessKind::Write {
            reads: false,
            all: false,
        },
    };
    let read = |tensor| Access {
        tensor,
        kind: AccessKind::Read,
    };
    let program = Program {
        tensors: vec![
            Memory::At { start: 0, bytes: 8 },
            Memory::At { start: 4, bytes: 4 },
            Memory::At { start: 8, bytes: 4 },
        ],
        ops: vec![
            vec![write(1)],
            vec![write(0)],
            vec![read(1), write(2)],
            vec![write(1)],
        ],
    };
    assert_eq!(last_writer(&program, 3, 1), Some(1));
    assert_eq!(last_writer(&program, 4, 0), Some(3));
    assert_eq!(last_writer(&program, 1, 1), Some(0));
    assert_eq!(last_writer(&program, 2, 2), None);
    // Of more operations than there are, and of no tensor.
    assert_eq!(last_writer(&program, 9, 1), Some(3));
    assert_eq!(last_writer(&program, 4, 3), None);
}
