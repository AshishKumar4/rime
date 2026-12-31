//! What the devices of one program do together.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, PoisonError, mpsc};

use crate::cluster::Session;

use crate::Error;
use crate::number::Element;
use crate::program::{Binary, Shape};

/// Typed direct peer-to-peer collective lowering route, shared as a single source of truth
/// between Stage 6 placement (`rime-pjrt/src/{compile,placement}.rs`) and CUDA runtime launch
/// (`rime-pjrt-cuda/src/device.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerRoute {
    AllGather,
    AllToAll,
    Permute,
    /// 1-word scalar `S32`/`U32` `AllReduce(Maximum)` lowered to `rime_word_maximum`.
    WordMaximum(Element),
    /// Pull-based tensor `AllReduce` (`scatter == false`) or `ReduceScatter` (`scatter == true`)
    /// lowered to `rime_peer_reduce`.
    Reduce { by: Binary, scatter: bool },
}

/// Tensors that devices give each other.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Exchange {
    pub kind: Kind,
    /// Which devices do it among each other. Each is in one group, and some may be alone. Groups wait only for their own.
    pub groups: Vec<Vec<u32>>,
}

/// What each device of a group gets, in the order that the group lists them.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// What all of theirs come to by this operation. Every operand by itself.
    AllReduce(Binary),
    /// All of theirs, one after another along a dimension.
    AllGather { dim: usize },
    /// Its part, along a dimension, of what all of theirs come to by an operation.
    ReduceScatter { by: Binary, dim: usize },
    /// Its part, along the first dimension, of each of theirs, one after another along the second.
    AllToAll { split: usize, concat: usize },
    /// That of the device that is named with it, first the one that gives, or zeros where it is not.
    Permute(Vec<(u32, u32)>),
    /// Rows that each device sends to others, of the first operand, into the second, which is what each gets where no
    /// rows land: StableHLO's `ragged_all_to_all`. The other operands say of each update of a device where its rows
    /// start, how many there are, and where they land in the output of the device it is for: of `n` updates for each
    /// device of a group, update `i` is for the one at place `i / n`. Not each operand by itself, but one result.
    RaggedAllToAll,
}

impl Exchange {
    /// Classifies how a direct peer collective lowers on device, sharing the exact scalar
    /// `WordMaximum` vs tensor `Reduce` distinction across placement and runtime launch.
    pub fn peer_route(&self, shapes: &[Shape]) -> Option<PeerRoute> {
        match self.kind {
            Kind::AllGather { .. } => Some(PeerRoute::AllGather),
            Kind::AllToAll { .. } => Some(PeerRoute::AllToAll),
            Kind::Permute(_) => Some(PeerRoute::Permute),
            Kind::AllReduce(Binary::Maximum)
                if matches!(shapes, [s] if s.count() == 1 && matches!(s.element, Element::S32 | Element::U32)) =>
            {
                Some(PeerRoute::WordMaximum(shapes[0].element))
            }
            Kind::AllReduce(by) => Some(PeerRoute::Reduce { by, scatter: false }),
            Kind::ReduceScatter { by, .. } => Some(PeerRoute::Reduce { by, scatter: true }),
            Kind::RaggedAllToAll => None,
        }
    }

    /// No bytes move and no result changes hands in a one-rank group.
    /// A permutation may still fill zeros, and a scatter can reorder rows.
    pub(crate) fn identity(&self) -> bool {
        !matches!(self.kind, Kind::Permute(_) | Kind::RaggedAllToAll)
            && self.groups.iter().all(|group| group.len() == 1)
    }

    /// The group that `device` is in.
    pub fn group(&self, device: u32) -> &[u32] {
        self.groups.iter().find(|group| group.contains(&device)).map_or(&[], |group| group)
    }

    /// Whom each device of `group` gets from, by their places in it, for a permutation.
    pub fn givers(&self, group: &[u32]) -> Vec<Option<usize>> {
        let Kind::Permute(pairs) = &self.kind else {
            return Vec::new();
        };
        let giver = |device: &u32| {
            let (from, _) = pairs.iter().find(|(_, to)| to == device)?;
            group.iter().position(|device| device == from)
        };
        group.iter().map(giver).collect()
    }

    /// Whether every communication group stays strictly within one partition (`d % partitions`)
    /// and applies the identical replica-level pattern on every partition `0..partitions`.
    /// Such a pure cross-replica exchange is partition-invariant during Shardy partitioning.
    pub(crate) fn is_uniform_cross_replica(&self, partitions: u32) -> bool {
        if partitions <= 1 {
            return true;
        }
        let mut by_part: Vec<Vec<Vec<u32>>> = vec![Vec::new(); partitions as usize];
        for group in &self.groups {
            let Some(&first) = group.first() else { continue };
            let part = first % partitions;
            if group.iter().any(|&d| d % partitions != part) {
                return false;
            }
            by_part[part as usize].push(group.iter().map(|&d| d / partitions).collect());
        }
        for groups in &mut by_part {
            groups.sort_unstable();
        }
        if by_part.windows(2).any(|w| w[0] != w[1]) {
            return false;
        }
        if let Kind::Permute(pairs) = &self.kind {
            let mut pairs_by_part: Vec<Vec<(u32, u32)>> = vec![Vec::new(); partitions as usize];
            for &(from, to) in pairs {
                let part = from % partitions;
                if to % partitions != part {
                    return false;
                }
                pairs_by_part[part as usize].push((from / partitions, to / partitions));
            }
            for ps in &mut pairs_by_part {
                ps.sort_unstable();
            }
            if pairs_by_part.windows(2).any(|w| w[0] != w[1]) {
                return false;
            }
        }
        true
    }
}

/// Replicates per-partition groups (`0..partitions`) across all `replicas` replicas into flat
/// global device IDs `r * partitions + p`.
pub(crate) fn replicate_groups(parts: Vec<Vec<u32>>, replicas: u32, partitions: u32) -> Vec<Vec<u32>> {
    if replicas <= 1 {
        return parts;
    }
    let mut out = Vec::with_capacity(parts.len() * replicas as usize);
    for r in 0..replicas {
        for group in &parts {
            out.push(group.iter().map(|&p| r * partitions + p).collect());
        }
    }
    out
}

/// All of `devices` devices in groups: together are those that are in one of `some`, and those that are with either.
pub(crate) fn together<'a>(devices: u32, some: impl IntoIterator<Item = &'a [u32]>) -> Vec<Vec<u32>> {
    // The first of its group, by device.
    let mut firsts: Vec<u32> = (0..devices).collect();
    for group in some {
        let joined: Vec<u32> = group.iter().map(|device| firsts[*device as usize]).collect();
        let first = joined.iter().min().copied().unwrap_or_default();
        firsts.iter_mut().filter(|own| joined.contains(own)).for_each(|own| *own = first);
    }
    let mut groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    (0..).zip(firsts).for_each(|(device, first)| groups.entry(first).or_default().push(device));
    groups.into_values().collect()
}

/// A device's way to the others that run the same program.
pub trait Peers: Send + Sync {
    /// Its own number.
    fn own(&self) -> u32;

    /// What each device of `group` gave, its own included, once all of them have called this as often. An error where
    /// one of them never will.
    fn gather(&self, group: &[u32], mine: Vec<u8>) -> Result<Vec<Arc<Vec<u8>>>, Error> {
        self.gather_at(group, None, mine)
    }

    /// An interpreted exchange is identified by its result in the
    /// program. Different branches can otherwise rendezvous at the
    /// same ordinal and silently combine unrelated tensors.
    fn gather_at(&self, group: &[u32], result: Option<usize>, mine: Vec<u8>) -> Result<Vec<Arc<Vec<u8>>>, Error>;
}

/// Where threads, each for one device of a program, give each other bytes.
pub struct Room {
    meetings: Mutex<Meetings>,
    session: Option<Session>,
}

pub(crate) type Gathered = Result<Vec<Arc<Vec<u8>>>, Error>;
type Reply = Box<dyn FnOnce(Gathered) + Send>;

/// A single rank can have at most one blocking exchange in flight.
/// Consequently the last incomplete arrival, including departures,
/// detects cycles without a deadline. A completed group becomes busy
/// again before any of its participants is awakened.
pub(crate) struct Meetings {
    waiting: HashMap<Vec<u32>, Meeting>,
    active: usize,
    remaining: usize,
    over: Option<Error>,
}

struct Meeting {
    result: Option<usize>,
    given: Vec<Option<Arc<Vec<u8>>>>,
    replies: Vec<Reply>,
}

pub(crate) enum Message {
    Gather { group: Vec<u32>, result: Option<usize>, mine: Vec<u8> },
    Cancel,
    Lost(i32),
    Goodbye,
    Leave { failed: bool },
}

/// One device in a [`Room`].
pub struct Peer<'r> {
    room: &'r Room,
    own: u32,
    serial: Mutex<()>,
}

impl Room {
    /// Runs `each` for every one of `devices` on a thread of its own, since they may wait for each other. The first
    /// error there is, once all are over; where one fails, the others wait for it no longer.
    pub fn run<T: Send, R: Send>(
        devices: Vec<T>,
        each: impl Fn(Peer<'_>, T) -> Result<R, Error> + Sync,
    ) -> Result<Vec<R>, Error> {
        let ranks: Vec<u32> = (0..devices.len() as u32).collect();
        Self::among(&ranks, None, devices, each)
    }

    pub(crate) fn among<T: Send, R: Send>(
        ranks: &[u32], session: Option<Session>, devices: Vec<T>,
        each: impl Fn(Peer<'_>, T) -> Result<R, Error> + Sync,
    ) -> Result<Vec<R>, Error> {
        if devices.len() != ranks.len() {
            return Err(Error::invalid("a run must supply every addressable rank once"));
        }
        let room = Self { meetings: Mutex::new(Meetings::new(ranks.len())), session };
        let run = |own: u32, device: T| {
            // One that panics is not to be waited for either.
            let mut end = Leaving(&room, own, true);
            let outcome = each(Peer { room: &room, own, serial: Mutex::default() }, device);
            end.2 = outcome.is_err();
            outcome
        };
        if devices.len() == 1 {
            return devices.into_iter().map(|device| run(ranks[0], device)).collect();
        }
        std::thread::scope(|scope| {
            let mut threads = Vec::with_capacity(devices.len());
            for (index, (&own, device)) in ranks.iter().zip(devices).enumerate() {
                let run = &run;
                let started = std::thread::Builder::new().spawn_scoped(scope, move || run(own, device));
                threads.push(started.map_err(|why| {
                    for &missing in &ranks[index..] { room.leave(missing, true); }
                    Error::unavailable(format!("no thread for a device: {why}"))
                })?);
            }
            let ended = threads.into_iter().map(|thread| match thread.join() {
                Ok(outcome) => outcome,
                Err(panic) => std::panic::resume_unwind(panic),
            });
            // The one that failed says why, and the others only that one did.
            let (ended, failed): (Vec<_>, Vec<_>) = ended.partition(Result::is_ok);
            let own = failed.iter().position(|outcome| outcome.as_ref().err() != Some(&left_alone()));
            match failed.into_iter().nth(own.unwrap_or_default()) {
                Some(Err(why)) => Err(why),
                _ => ended.into_iter().collect(),
            }
        })
    }

    fn leave(&self, rank: u32, failed: bool) {
        let message = Message::Leave { failed };
        if let Some(session) = &self.session {
            session.notify(rank, message);
        } else {
            let mut state = self.meetings.lock().unwrap_or_else(PoisonError::into_inner);
            state.accept(rank, message, Box::new(|_| {}));
        }
    }
}

impl Meetings {
    pub(crate) fn new(count: usize) -> Self {
        Self { waiting: HashMap::new(), active: count, remaining: count, over: None }
    }

    pub(crate) fn done(&self) -> bool { self.remaining == 0 }

    /// Replies post to a local channel or a process's writer queue.
    /// Never wait for a rank here, including an earlier caller.
    pub(crate) fn accept(&mut self, rank: u32, message: Message, reply: Reply) {
        match message {
            Message::Cancel | Message::Lost(_) | Message::Goodbye => self.fail(left_alone()),
            Message::Leave { failed } => {
                self.remaining -= 1;
                self.active -= 1;
                if failed { self.fail(left_alone()); }
            }
            Message::Gather { group, result, mine } => {
                if let Some(why) = &self.over {
                    return reply(Err(why.clone()));
                }
                let Some(place) = group.iter().position(|id| *id == rank) else {
                    let why = Error::internal("a device meets a group that it is not in");
                    self.fail(why.clone());
                    return reply(Err(why));
                };
                let meeting = self.waiting.entry(group.clone()).or_insert_with(|| Meeting {
                    result, given: vec![None; group.len()], replies: Vec::with_capacity(group.len()),
                });
                if meeting.result != result || meeting.given[place].is_some() {
                    let why = Error::invalid(format!("ranks in {group:?} reached different exchanges in the same round"));
                    self.fail(why.clone());
                    return reply(Err(why));
                }
                self.active -= 1;
                meeting.given[place] = Some(Arc::new(mine));
                meeting.replies.push(reply);
                if meeting.replies.len() == group.len() {
                    self.active += group.len();
                    let complete = self.waiting.remove(&group).expect("just filled");
                    let all: Vec<_> = complete.given.into_iter().flatten().collect();
                    for receive in complete.replies { receive(Ok(all.clone())); }
                }
            }
        }
        if self.active == 0 && !self.waiting.is_empty() {
            self.fail(Error::invalid("devices of the program wait for others that never come to the same exchange"));
        }
    }

    pub(crate) fn fail(&mut self, why: Error) {
        for (_, meeting) in self.waiting.drain() {
            self.active += meeting.replies.len();
            for receive in meeting.replies { receive(Err(why.clone())); }
        }
        self.over.get_or_insert(why);
    }
}

/// A rank which fails or panics releases all its peers.
struct Leaving<'r>(&'r Room, u32, bool);

impl Drop for Leaving<'_> {
    fn drop(&mut self) {
        self.0.leave(self.1, self.2);
    }
}

/// What a device that another's failure left alone fails with, which [`Room::run`] passes over for the other's own.
pub fn left_alone() -> Error {
    Error::internal("another device of the program failed")
}

impl Peers for Peer<'_> {
    fn own(&self) -> u32 {
        self.own
    }

    fn gather_at(&self, group: &[u32], result: Option<usize>, mine: Vec<u8>) -> Result<Vec<Arc<Vec<u8>>>, Error> {
        let _turn = self.serial.lock().unwrap_or_else(PoisonError::into_inner);
        let message = Message::Gather { group: group.to_vec(), result, mine };
        if let Some(session) = &self.room.session {
            return session.gather(self.own, message);
        }
        let (send, receive) = mpsc::channel();
        let reply = Box::new(move |all| { let _ = send.send(all); });
        self.room.meetings.lock().unwrap_or_else(PoisonError::into_inner).accept(self.own, message, reply);
        receive.recv().map_err(|_| left_alone())?
    }
}

/// The type that a device adds up or compares elements of `element` in, and by what, where there is one: networks know
/// neither truth values nor all integers.
pub(crate) const fn reduced_as(element: Element, by: Binary) -> Option<(Element, Binary)> {
    let element_as = match element {
        Element::S8 | Element::S16 => Element::S32,
        Element::U16 => Element::U32,
        Element::Pred => {
            return match by {
                Binary::And | Binary::Multiply | Binary::Minimum => Some((Element::U8, Binary::Minimum)),
                Binary::Or | Binary::Add | Binary::Maximum => Some((Element::U8, Binary::Maximum)),
                _ => None,
            };
        }
        Element::C64 | Element::C128 if matches!(by, Binary::Add) => element,
        Element::U8
        | Element::S32
        | Element::U32
        | Element::S64
        | Element::U64
        | Element::F16
        | Element::Bf16
        | Element::F32
        | Element::F64 => element,
        _ => return None,
    };
    match by {
        Binary::Add | Binary::Multiply | Binary::Maximum | Binary::Minimum => Some((element_as, by)),
        _ => None,
    }
}
