use crate::Program;
use crate::check::same_bytes;

/// The collectives of one rank's step in the order its device runs them, and the loops they are in.
///
/// A device must run all its collectives in one order, whichever ranks they are among: NCCL can hang where two
/// devices start two of them the other way round. So a step has each of them write one same tensor, which
/// leaves [`plan`](crate::plan()) no choice but to keep their order, and [`agree`] asks whether the orders of
/// all ranks fit together.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Schedule {
    pub groups: Vec<Group>,
    /// Who gets from whom in each [`Kind::Permute`]: for each place in its group, the place of the rank that the one
    /// there gets from, or the number of ranks where it gets nothing.
    pub permutations: Vec<Vec<usize>>,
    pub events: Vec<Event>,
}

/// The ranks of a communicator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    /// What tells it from another of the same ranks. Each of them must know it by this name.
    pub name: u64,
    /// Each once, in its own order.
    pub ranks: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Collective(Collective),
    /// A loop starts that has a collective in it.
    Begin(Turns),
    /// The innermost loop's turn is over: it takes another, or ends.
    End,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Collective {
    pub group: usize,
    pub kind: Kind,
    /// The type of its elements, as a number that means the same to every rank.
    pub element: u32,
    pub count: u64,
    /// Whether it is started together with the event before it, a collective of the same group.
    pub joined: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Every rank gets the reduction of what all of them have.
    AllReduce(Reduction),
    /// Every rank gets what each of them has, one after another.
    AllGather,
    /// Each rank gets its part of the reduction of what all of them have.
    ReduceScatter(Reduction),
    /// Each rank gets the part meant for it of what each of them has.
    AllToAll,
    /// Each rank gets what one of them has, or nothing, as this one of the schedule's permutations says. Every rank of
    /// the group comes to it, those too that neither give nor get.
    Permute(usize),
    /// Each rank writes rows of what it has into the results of the others, where it says: its devices wait for the
    /// others' before and after, as in a collective, though not in NCCL.
    RaggedAllToAll,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    Sum,
    Product,
    Max,
    Min,
    Average,
}

/// How many turns a loop takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turns {
    Count(u32),
    /// At most one turn, entered if the word left by `first` right around it is not zero, with no
    /// re-test inside the body (`CU_GRAPH_COND_TYPE_IF` one-shot conditional / `IfElse` arm 0).
    If(usize),
    /// At most one turn, entered if the word left by `first` right around it equals `arm`
    /// (`CU_GRAPH_COND_TYPE_SWITCH` arm `arm`, or `IfElse` arm 1 with `arm = 0`).
    Case {
        first: usize,
        arm: u32,
    },
    /// As many turns as the word left by `limit` right around it (invariant across turns).
    DynamicCount(usize),
    /// Up to the word left by `limit` right around it turns while the early-exit flag stays zero:
    /// `first` right around the loop before turn 0, `again` right inside the body after each turn.
    DynamicWhile {
        limit: usize,
        first: usize,
        again: usize,
    },
    /// As many as it takes for a word to be zero, looking before each. That the ranks look at the same word is
    /// known where an all-reduce wrote it: it leaves the same bytes on all of them.
    While {
        /// The event, right in what is around the loop, that wrote the word the first turn waits for.
        first: usize,
        /// The event, right in the loop, that writes the word the next turn waits for.
        again: usize,
    },
}

/// Why the ranks of a step cannot run it together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Disagreement {
    /// `event` of `rank` makes no sense, whatever the other ranks do.
    Malformed { rank: usize, event: usize },
    /// `rank` cannot go on from `event`. It needs `other` there, which does not come to the same one: it is at
    /// its own event `at`, or past its last.
    Stuck {
        rank: usize,
        event: usize,
        other: usize,
        at: usize,
    },
}

impl std::error::Error for Disagreement {}

impl std::fmt::Display for Disagreement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Malformed { rank, event } => {
                write!(f, "event {event} of rank {rank} makes no sense")
            }
            Self::Stuck {
                rank,
                event,
                other,
                at,
            } => write!(
                f,
                "rank {rank} cannot go on from its event {event}: rank {other} does not come to the same one, but is at its event {at}"
            ),
        }
    }
}

/// Whether the ranks' schedules fit together, the `i`th being rank `i`'s: whether none would wait forever for another.
///
/// A collective happens once every rank of its group has come to it: to the same one, of the same elements,
/// in the same loop. A loop starts once every rank in it has come to one of as many turns, and each turn ends
/// likewise. In a loop with a rank are its partners, the ranks its collectives there are among, and theirs.
///
/// Ranks wait for nothing else that this can see. So where all events happen, no rank waits forever for
/// another, however long anything takes, as long as what each does by itself ends, its loops too. Where one
/// cannot happen, it is because of an order that differs, a rank that is not there, or ranks that each wait
/// for the next.
///
/// Loops are gone through once. Their ranks take the same turns, and a turn is the same each time. Ranks whose
/// loops are written differently are refused, though they may come to the same in the end.
pub fn agree(schedules: &[Schedule]) -> Result<(), Disagreement> {
    let mut loops = Vec::new();
    let mut rank = 0usize;
    while rank < schedules.len() {
        loops.push(loops_of(schedules, rank)?);
        rank += 1;
    }
    let groups = numbered(schedules);
    let mut state = State {
        at: vec![0; schedules.len()],
        met: Vec::new(),
        meetings: Vec::new(),
    };
    let mut rank = 0usize;
    while rank < schedules.len() {
        state.met.push(vec![0; schedules[rank].events.len()]);
        rank += 1;
    }
    let ranks = Ranks { loops, groups };
    while pass(schedules, &ranks, &mut state) {}
    finished(schedules, &ranks, &state)
}

/// What is worked out of the schedules before the ranks set off.
struct Ranks {
    /// By rank and event, what [`loops_of`] says.
    loops: Vec<Vec<usize>>,
    /// By rank and its group, a number that only the same group of another rank has too.
    groups: Vec<Vec<usize>>,
}

/// How far the ranks have come.
struct State {
    /// The event each rank is at.
    at: Vec<usize>,
    /// By rank and event, which meeting it was, from 1.
    met: Vec<Vec<usize>>,
    /// The ranks of each meeting.
    meetings: Vec<Vec<usize>>,
}

/// A number for each group of each rank, the same for the same group.
fn numbered(schedules: &[Schedule]) -> Vec<Vec<usize>> {
    let mut known = Vec::new();
    let mut numbers = Vec::new();
    let mut rank = 0usize;
    while rank < schedules.len() {
        numbers.push(numbers_of(schedules, rank, &mut known));
        rank += 1;
    }
    numbers
}

/// Where a group is first given: by which rank, and its place there.
#[derive(Clone, Copy)]
struct Place {
    rank: usize,
    group: usize,
}

/// The numbers of the groups of `rank`, those not `known` yet added.
fn numbers_of(schedules: &[Schedule], rank: usize, known: &mut Vec<Place>) -> Vec<usize> {
    let mut numbers = Vec::new();
    let mut group = 0usize;
    while group < schedules[rank].groups.len() {
        numbers.push(number_in(schedules, Place { rank, group }, known));
        group += 1;
    }
    numbers
}

/// The number of the group at `place`, which is added to the `known` where it is not among them.
fn number_in(schedules: &[Schedule], place: Place, known: &mut Vec<Place>) -> usize {
    let number = number_of(schedules, &schedules[place.rank].groups[place.group], known);
    if number < known.len() {
        return number;
    }
    known.push(place);
    number
}

/// The place of `group` in `known`, or past its end.
fn number_of(schedules: &[Schedule], group: &Group, known: &[Place]) -> usize {
    let mut i = 0usize;
    while i < known.len() {
        if same_group(&schedules[known[i].rank].groups[known[i].group], group) {
            return i;
        }
        i += 1;
    }
    i
}

fn same_group(a: &Group, b: &Group) -> bool {
    a.name == b.name && same_list(&a.ranks, &b.ranks)
}

/// For each event of `rank`, one more than the start of the innermost loop it is in, or 0. A loop's start is
/// not in it, and its end is.
fn loops_of(schedules: &[Schedule], rank: usize) -> Result<Vec<usize>, Disagreement> {
    let schedule = &schedules[rank];
    if !groups_make_sense(schedules.len(), rank, &schedule.groups) {
        return Err(Disagreement::Malformed { rank, event: 0 });
    }
    let mut inside: Vec<usize> = Vec::new();
    let mut open = 0usize;
    let mut event = 0usize;
    while event < schedule.events.len() {
        inside.push(open);
        if !makes_sense(schedule, &inside, event) {
            return Err(Disagreement::Malformed { rank, event });
        }
        match schedule.events[event] {
            Event::Collective(_) => {}
            Event::Begin(_) => open = event + 1,
            // What is around the loop is what its start is in.
            Event::End => open = inside[open - 1],
        }
        event += 1;
    }
    if open == 0 {
        Ok(inside)
    } else {
        Err(Disagreement::Malformed {
            rank,
            event: open - 1,
        })
    }
}

fn groups_make_sense(ranks: usize, rank: usize, groups: &[Group]) -> bool {
    let mut i = 0usize;
    while i < groups.len() {
        if !group_makes_sense(ranks, rank, &groups[i].ranks) {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether `group` has `rank` in it, and only ranks there are, each once.
fn group_makes_sense(ranks: usize, rank: usize, group: &[usize]) -> bool {
    let mut listed = vec![false; ranks];
    let mut i = 0usize;
    while i < group.len() {
        if group[i] >= ranks || listed[group[i]] {
            return false;
        }
        listed[group[i]] = true;
        i += 1;
    }
    rank < ranks && listed[rank]
}

/// Whether `event` can be where it is, given the loops the events up to it are in.
fn makes_sense(schedule: &Schedule, inside: &[usize], event: usize) -> bool {
    match schedule.events[event] {
        Event::Collective(collective) => {
            collective.group < schedule.groups.len()
                && (!collective.joined || joins(schedule, collective, event))
                && kind_makes_sense(schedule, collective)
        }
        Event::Begin(Turns::Count(_)) => true,
        Event::Begin(Turns::If(first)) => {
            first < event && inside[first] == inside[event] && all_reduces(schedule, first)
        }
        Event::Begin(Turns::Case { first, .. }) => {
            first < event && inside[first] == inside[event] && all_reduces(schedule, first)
        }
        Event::Begin(Turns::DynamicCount(limit)) => {
            limit < event && inside[limit] == inside[event] && all_reduces(schedule, limit)
        }
        Event::Begin(Turns::DynamicWhile { limit, first, .. }) => {
            limit < event
                && inside[limit] == inside[event]
                && all_reduces(schedule, limit)
                && first < event
                && inside[first] == inside[event]
                && all_reduces(schedule, first)
        }
        Event::Begin(Turns::While { first, .. }) => {
            first < event && inside[first] == inside[event] && all_reduces(schedule, first)
        }
        Event::End => {
            if inside[event] == 0 {
                return false;
            }
            match schedule.events[inside[event] - 1] {
                Event::Begin(Turns::While { again, .. }) => {
                    again < event && inside[again] == inside[event] && all_reduces(schedule, again)
                }
                Event::Begin(Turns::DynamicWhile { again, .. }) => {
                    again < event && inside[again] == inside[event] && all_reduces(schedule, again)
                }
                _ => true,
            }
        }
    }
}

/// Whether the kind of `collective`, whose group there is, is one for as many ranks as that has.
fn kind_makes_sense(schedule: &Schedule, collective: Collective) -> bool {
    match collective.kind {
        Kind::Permute(permutation) => {
            permutation < schedule.permutations.len()
                && permutes(
                    &schedule.permutations[permutation],
                    schedule.groups[collective.group].ranks.len(),
                )
        }
        _ => true,
    }
}

/// Whether `from` says for each of `ranks` places whom the rank there gets from, and no rank gives twice.
fn permutes(from: &[usize], ranks: usize) -> bool {
    if from.len() != ranks {
        return false;
    }
    let mut gives = vec![false; ranks];
    let mut i = 0usize;
    while i < from.len() {
        if from[i] > ranks || (from[i] < ranks && gives[from[i]]) {
            return false;
        }
        if from[i] < ranks {
            gives[from[i]] = true;
        }
        i += 1;
    }
    true
}

/// Whether the event before `event` is a collective of the same group.
fn joins(schedule: &Schedule, collective: Collective, event: usize) -> bool {
    if event == 0 {
        return false;
    }
    match schedule.events[event - 1] {
        Event::Collective(before) => before.group == collective.group,
        _ => false,
    }
}

fn all_reduces(schedule: &Schedule, event: usize) -> bool {
    match schedule.events[event] {
        Event::Collective(collective) => matches!(collective.kind, Kind::AllReduce(_)),
        _ => false,
    }
}

/// Has each rank whose event can happen go on from it, and says whether any could.
fn pass(schedules: &[Schedule], ranks: &Ranks, state: &mut State) -> bool {
    let mut moved = false;
    let mut rank = 0usize;
    while rank < schedules.len() {
        moved = goes_on(schedules, ranks, state, rank) || moved;
        rank += 1;
    }
    moved
}

/// Has the event that `rank` is at happen, if it can.
fn goes_on(schedules: &[Schedule], ranks: &Ranks, state: &mut State, rank: usize) -> bool {
    if state.at[rank] >= schedules[rank].events.len() {
        return false;
    }
    let needed = needed(schedules, ranks, state, rank);
    if missing(schedules, ranks, state, rank, &needed).is_some() {
        return false;
    }
    go_on(state, needed);
    true
}

/// Every one of `ranks` meets at the event it is at, and goes on to its next.
fn go_on(state: &mut State, ranks: Vec<usize>) {
    let meeting = state.meetings.len() + 1;
    let mut i = 0usize;
    while i < ranks.len() {
        let rank = ranks[i];
        let event = state.at[rank];
        state.met[rank][event] = meeting;
        state.at[rank] = event + 1;
        i += 1;
    }
    state.meetings.push(ranks);
}

/// The ranks that have to come to the event `rank` is at.
fn needed(schedules: &[Schedule], ranks: &Ranks, state: &State, rank: usize) -> Vec<usize> {
    let schedule = &schedules[rank];
    let event = state.at[rank];
    match schedule.events[event] {
        Event::Collective(collective) => schedule.groups[collective.group].ranks.clone(),
        Event::Begin(_) => in_loop(schedules, state, rank),
        // Those that started it.
        Event::End => {
            let begin = ranks.loops[rank][event] - 1;
            state.meetings[state.met[rank][begin] - 1].clone()
        }
    }
}

/// The ranks in the loop that `rank` is at the start of: its partners there, theirs, and so on, as far as they
/// have come to the start of one.
fn in_loop(schedules: &[Schedule], state: &State, rank: usize) -> Vec<usize> {
    let mut known = vec![false; schedules.len()];
    known[rank] = true;
    let mut found = vec![rank; 1];
    let mut i = 0usize;
    while i < found.len() {
        let partners = partners(schedules, state, found[i]);
        add(&partners, &mut known, &mut found);
        i += 1;
    }
    found
}

/// Which ranks the collectives of the loop that `rank` is at the start of, if it is, are among.
fn partners(schedules: &[Schedule], state: &State, rank: usize) -> Vec<bool> {
    let schedule = &schedules[rank];
    let mut partners = vec![false; schedules.len()];
    let mut open = 0usize;
    let mut event = state.at[rank];
    while event < schedule.events.len() {
        open = open_after(schedule.events[event], open);
        if open == 0 {
            return partners;
        }
        mark_group(schedule, event, &mut partners);
        event += 1;
    }
    partners
}

/// How many loops are open after `event`, where `open` were before it.
fn open_after(event: Event, open: usize) -> usize {
    match event {
        Event::Begin(_) => open + 1,
        Event::End if open > 0 => open - 1,
        _ => open,
    }
}

/// Marks the ranks that `event`, if it is a collective, is among.
fn mark_group(schedule: &Schedule, event: usize, marked: &mut [bool]) {
    if let Event::Collective(collective) = schedule.events[event] {
        mark(&schedule.groups[collective.group].ranks, marked);
    }
}

fn mark(ranks: &[usize], marked: &mut [bool]) {
    let mut i = 0usize;
    while i < ranks.len() {
        marked[ranks[i]] = true;
        i += 1;
    }
}

/// Adds to `found` the marked ranks not yet `known`.
fn add(marked: &[bool], known: &mut [bool], found: &mut Vec<usize>) {
    let mut rank = 0usize;
    while rank < marked.len() {
        if marked[rank] && !known[rank] {
            known[rank] = true;
            found.push(rank);
        }
        rank += 1;
    }
}

/// The first of the ranks `needed` where `rank` is that is not at the same event.
fn missing(
    schedules: &[Schedule],
    ranks: &Ranks,
    state: &State,
    rank: usize,
    needed: &[usize],
) -> Option<usize> {
    let mut i = 0usize;
    while i < needed.len() {
        if !same_event(schedules, ranks, state, rank, needed[i]) {
            return Some(needed[i]);
        }
        i += 1;
    }
    match schedules[rank].events[state.at[rank]] {
        Event::Begin(_) => elsewhere(schedules, state, needed),
        _ => None,
    }
}

/// The first of `found`, all at the start of a loop, that is at another than the rest: a partner of one of
/// them that does not have that one for a partner. It may come to theirs later.
fn elsewhere(schedules: &[Schedule], state: &State, found: &[usize]) -> Option<usize> {
    let mut of = Vec::new();
    let mut i = 0usize;
    while i < found.len() {
        of.push(partners(schedules, state, found[i]));
        i += 1;
    }
    let mut i = 0usize;
    while i < found.len() {
        let one_sided = one_sided(found, &of, i);
        if one_sided.is_some() {
            return one_sided;
        }
        i += 1;
    }
    None
}

/// The first partner of the `i`th of `found` that it is not a partner of.
fn one_sided(found: &[usize], partners: &[Vec<bool>], i: usize) -> Option<usize> {
    let mut j = 0usize;
    while j < found.len() {
        if partners[i][found[j]] && !partners[j][found[i]] {
            return Some(found[j]);
        }
        j += 1;
    }
    None
}

/// Whether ranks `a` and `b` are at one same event.
fn same_event(schedules: &[Schedule], ranks: &Ranks, state: &State, a: usize, b: usize) -> bool {
    let (at_a, at_b) = (state.at[a], state.at[b]);
    let (events_a, events_b) = (&schedules[a].events, &schedules[b].events);
    if at_b >= events_b.len() {
        return false;
    }
    // In one same loop, or both in none.
    let (loop_a, loop_b) = (ranks.loops[a][at_a], ranks.loops[b][at_b]);
    if !same_meeting(state, a, loop_a, b, loop_b) {
        return false;
    }
    match (events_a[at_a], events_b[at_b]) {
        (Event::Collective(of_a), Event::Collective(of_b)) => {
            ranks.groups[a][of_a.group] == ranks.groups[b][of_b.group]
                && same_kind(&schedules[a], of_a.kind, &schedules[b], of_b.kind)
                && of_a.element == of_b.element
                && of_a.count == of_b.count
                && of_a.joined == of_b.joined
        }
        (Event::Begin(turns_a), Event::Begin(turns_b)) => match (turns_a, turns_b) {
            (Turns::Count(count_a), Turns::Count(count_b)) => count_a == count_b,
            (Turns::If(first_a), Turns::If(first_b)) => {
                same_meeting(state, a, first_a + 1, b, first_b + 1)
            }
            (
                Turns::Case { first: first_a, arm: arm_a },
                Turns::Case { first: first_b, arm: arm_b },
            ) => arm_a == arm_b && same_meeting(state, a, first_a + 1, b, first_b + 1),
            (Turns::DynamicCount(limit_a), Turns::DynamicCount(limit_b)) => {
                same_meeting(state, a, limit_a + 1, b, limit_b + 1)
            }
            (
                Turns::DynamicWhile { limit: limit_a, first: first_a, .. },
                Turns::DynamicWhile { limit: limit_b, first: first_b, .. },
            ) => {
                same_meeting(state, a, limit_a + 1, b, limit_b + 1)
                    && same_meeting(state, a, first_a + 1, b, first_b + 1)
            }
            (Turns::While { first: first_a, .. }, Turns::While { first: first_b, .. }) => {
                same_meeting(state, a, first_a + 1, b, first_b + 1)
            }
            _ => false,
        },
        (Event::End, Event::End) => match (events_a[loop_a - 1], events_b[loop_b - 1]) {
            (
                Event::Begin(Turns::While { again: again_a, .. }),
                Event::Begin(Turns::While { again: again_b, .. }),
            ) => same_meeting(state, a, again_a + 1, b, again_b + 1),
            (
                Event::Begin(Turns::DynamicWhile { again: again_a, .. }),
                Event::Begin(Turns::DynamicWhile { again: again_b, .. }),
            ) => same_meeting(state, a, again_a + 1, b, again_b + 1),
            _ => true,
        },
        _ => false,
    }
}

/// Whether a kind of one schedule is that of another, both of which make sense.
fn same_kind(a: &Schedule, kind_a: Kind, b: &Schedule, kind_b: Kind) -> bool {
    match (kind_a, kind_b) {
        (Kind::Permute(from_a), Kind::Permute(from_b)) => {
            same_list(&a.permutations[from_a], &b.permutations[from_b])
        }
        _ => kind_a == kind_b,
    }
}

/// Whether two ranks met at two events, each given as one more than its place, or 0 for none.
fn same_meeting(state: &State, a: usize, event_a: usize, b: usize, event_b: usize) -> bool {
    if event_a == 0 || event_b == 0 {
        return event_a == event_b;
    }
    state.met[a][event_a - 1] == state.met[b][event_b - 1]
}

fn same_list(a: &[usize], b: &[usize]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0usize;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether every rank is past its last event.
fn finished(schedules: &[Schedule], ranks: &Ranks, state: &State) -> Result<(), Disagreement> {
    let mut rank = 0usize;
    while rank < schedules.len() {
        if state.at[rank] < schedules[rank].events.len() {
            // No event can happen any more, so some rank is missing at this one.
            let needed = needed(schedules, ranks, state, rank);
            let other = missing(schedules, ranks, state, rank, &needed).unwrap_or(rank);
            return Err(Disagreement::Stuck {
                rank,
                event: state.at[rank],
                other,
                at: state.at[other],
            });
        }
        rank += 1;
    }
    Ok(())
}

/// The last operation of `program` before operation `before` that may write a byte of `tensor`, if there is
/// such a tensor and such an operation.
pub fn last_writer(program: &Program, before: usize, tensor: usize) -> Option<usize> {
    let mut op = before.min(program.ops.len());
    while op > 0 {
        op -= 1;
        if writes(program, op, tensor) {
            return Some(op);
        }
    }
    None
}

fn writes(program: &Program, op: usize, tensor: usize) -> bool {
    let tensors = &program.tensors;
    program.ops[op].iter().any(|access| {
        let known = tensor < tensors.len() && access.tensor < tensors.len();
        known && access.writes() && same_bytes(tensors, access.tensor, tensor)
    })
}

impl Schedule {
    /// The schedule as bytes, for ranks to give each other. [`from_bytes`](Self::from_bytes) reads them.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut words = vec![LAYOUT, self.groups.len() as u64];
        for group in &self.groups {
            words.extend([group.name, group.ranks.len() as u64]);
            words.extend(group.ranks.iter().map(|&rank| rank as u64));
        }
        words.push(self.permutations.len() as u64);
        for from in &self.permutations {
            words.push(from.len() as u64);
            words.extend(from.iter().map(|&rank| rank as u64));
        }
        words.push(self.events.len() as u64);
        for event in &self.events {
            words.extend(match *event {
                Event::Collective(Collective {
                    group,
                    kind,
                    element,
                    count,
                    joined,
                }) => {
                    let (kind, reduction, permutation) = match kind {
                        Kind::AllReduce(reduction) => (0, reduction as u64, 0),
                        Kind::AllGather => (1, 0, 0),
                        Kind::ReduceScatter(reduction) => (2, reduction as u64, 0),
                        Kind::AllToAll => (3, 0, 0),
                        Kind::Permute(permutation) => (7, 0, permutation as u64),
                        Kind::RaggedAllToAll => (8, 0, 0),
                    };
                    let what =
                        kind | reduction << 8 | u64::from(joined) << 16 | u64::from(element) << 32;
                    [group as u64 | permutation << 32, what, count]
                }
                Event::Begin(Turns::Count(count)) => [0, 4, count.into()],
                Event::Begin(Turns::While { first, again }) => [first as u64, 5, again as u64],
                Event::End => [0, 6, 0],
                Event::Begin(Turns::If(first)) => [first as u64, 9, 0],
                Event::Begin(Turns::Case { first, arm }) => [first as u64, 10, arm.into()],
                Event::Begin(Turns::DynamicCount(limit)) => [limit as u64, 11, 0],
                Event::Begin(Turns::DynamicWhile { limit, first, again }) => {
                    [first as u64, 12 | ((limit as u64) << 8), again as u64]
                }
            });
        }
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    /// `None` where `bytes` are not a schedule's.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut words = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| u64::from_le_bytes(*word));
        if words.next()? != LAYOUT {
            return None;
        }
        let mut schedule = Self::default();
        let list = |words: &mut dyn Iterator<Item = u64>| -> Option<Vec<usize>> {
            let count = words.next()?;
            (0..count).map(|_| words.next()?.try_into().ok()).collect()
        };
        for _ in 0..words.next()? {
            let name = words.next()?;
            let ranks = list(&mut words)?;
            schedule.groups.push(Group { name, ranks });
        }
        for _ in 0..words.next()? {
            schedule.permutations.push(list(&mut words)?);
        }
        for _ in 0..words.next()? {
            let first = usize::try_from(words.next()?).ok()?;
            let (what, last) = (words.next()?, words.next()?);
            schedule.events.push(match what as u8 {
                4 => Event::Begin(Turns::Count(last.try_into().ok()?)),
                5 => Event::Begin(Turns::While {
                    first,
                    again: last.try_into().ok()?,
                }),
                6 => Event::End,
                9 => Event::Begin(Turns::If(first)),
                10 => Event::Begin(Turns::Case {
                    first,
                    arm: last.try_into().ok()?,
                }),
                11 => Event::Begin(Turns::DynamicCount(first)),
                12 => Event::Begin(Turns::DynamicWhile {
                    limit: usize::try_from(what >> 8).ok()?,
                    first,
                    again: last.try_into().ok()?,
                }),
                kind => {
                    let reduction = match (what >> 8) as u8 {
                        0 => Reduction::Sum,
                        1 => Reduction::Product,
                        2 => Reduction::Max,
                        3 => Reduction::Min,
                        4 => Reduction::Average,
                        _ => return None,
                    };
                    let (group, permutation) = (first & 0xffff_ffff, first >> 32);
                    Event::Collective(Collective {
                        group,
                        kind: match kind {
                            0 => Kind::AllReduce(reduction),
                            1 => Kind::AllGather,
                            2 => Kind::ReduceScatter(reduction),
                            3 => Kind::AllToAll,
                            7 => Kind::Permute(permutation),
                            8 => Kind::RaggedAllToAll,
                            _ => return None,
                        },
                        element: (what >> 32) as u32,
                        count: last,
                        joined: what >> 16 & 1 == 1,
                    })
                }
            });
        }
        // There is one way to write each, so that ranks that read the same have been given the same.
        (schedule.to_bytes() == bytes).then_some(schedule)
    }
}

/// The first word of a schedule's bytes, another for each way of writing them.
const LAYOUT: u64 = u64::from_le_bytes(*b"rimeranN");
