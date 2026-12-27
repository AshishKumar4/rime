//! What the devices of one program do together.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use crate::Error;
use crate::number::Element;
use crate::program::Binary;

/// Tensors that devices give each other.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exchange {
    pub kind: Kind,
    /// Which devices do it among each other. Each is in one group, and some may be alone. Groups wait only for their own.
    pub groups: Vec<Vec<u32>>,
}

/// What each device of a group gets, in the order that the group lists them.
#[derive(Clone, Debug, PartialEq, Eq)]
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
    state: Mutex<Meetings>,
    changed: Condvar,
}

struct Meetings {
    /// By group, and by how often it met before.
    meetings: HashMap<(Vec<u32>, usize), Meeting>,
    /// How many devices are neither over nor at a meeting that others have still to come to.
    busy: usize,
    /// Why nobody is to wait any longer: a device has failed, or none that is left can go on.
    over: Option<Error>,
}

struct Meeting {
    result: Option<usize>,
    /// What each has given so far, by its place in the group.
    given: Vec<Option<Arc<Vec<u8>>>>,
    /// How many are still to take what all have given.
    left: usize,
}

/// One device in a [`Room`].
pub struct Peer<'r> {
    room: &'r Room,
    own: u32,
    /// How often it has met each group.
    met: Mutex<HashMap<Vec<u32>, usize>>,
}

impl Room {
    /// Runs `each` for every one of `devices` on a thread of its own, since they may wait for each other. The first
    /// error there is, once all are over; where one fails, the others wait for it no longer.
    pub fn run<T: Send, R: Send>(
        devices: Vec<T>,
        each: impl Fn(Peer<'_>, T) -> Result<R, Error> + Sync,
    ) -> Result<Vec<R>, Error> {
        let state = Meetings { meetings: HashMap::new(), busy: devices.len(), over: None };
        let room = Self { state: Mutex::new(state), changed: Condvar::new() };
        let run = |own: u32, device: T| {
            // One that panics is not to be waited for either.
            let mut end = Leaving(&room, true);
            let outcome = each(Peer { room: &room, own, met: Mutex::default() }, device);
            end.1 = outcome.is_err();
            outcome
        };
        if devices.len() == 1 {
            return devices.into_iter().map(|device| run(0, device)).collect();
        }
        std::thread::scope(|scope| {
            let mut threads = Vec::with_capacity(devices.len());
            for (own, device) in (0..).zip(devices) {
                let run = &run;
                let started = std::thread::Builder::new().spawn_scoped(scope, move || run(own, device));
                threads.push(started.map_err(|why| {
                    room.leave(true);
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

    /// One device is over, before its time where it has `failed`.
    fn leave(&self, failed: bool) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if failed {
            state.over.get_or_insert_with(left_alone);
        }
        state.rest();
        self.changed.notify_all();
    }
}

impl Meetings {
    /// One device less goes on. With the last of them nobody comes to a meeting that others wait at.
    fn rest(&mut self) {
        self.busy -= 1;
        if self.busy == 0 && self.meetings.values().any(|meeting| meeting.given.contains(&None)) {
            let why = "devices of the program wait for others that never come to the same exchange";
            self.over.get_or_insert_with(|| Error::invalid(why));
        }
    }
}

/// Tells the others in a room when a device leaves it, and whether that is before its time.
struct Leaving<'r>(&'r Room, bool);

impl Drop for Leaving<'_> {
    fn drop(&mut self) {
        self.0.leave(self.1);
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
        let mut met = self.met.lock().unwrap_or_else(PoisonError::into_inner);
        let times = met.entry(group.to_vec()).or_default();
        let key = (group.to_vec(), *times);
        *times += 1;
        drop(met);
        let place = group.iter().position(|device| *device == self.own);
        let place = place.ok_or_else(|| Error::internal("a device meets a group that it is not in"))?;
        let mut state = self.room.state.lock().unwrap_or_else(PoisonError::into_inner);
        let new = || Meeting { result, given: vec![None; group.len()], left: group.len() };
        let meeting = state.meetings.entry(key.clone()).or_insert_with(new);
        if meeting.result != result {
            return Err(Error::invalid(format!("ranks in {group:?} reached different exchanges in the same round")));
        }
        meeting.given[place] = Some(Arc::new(mine));
        if meeting.given.contains(&None) {
            state.rest();
        } else {
            // All that waited for it go on.
            state.busy += group.len() - 1;
        }
        self.room.changed.notify_all();
        loop {
            // It is there until the last has taken all.
            if let Some(meeting) = state.meetings.get_mut(&key)
                && let Some(all) = meeting.given.iter().cloned().collect()
            {
                meeting.left -= 1;
                if meeting.left == 0 {
                    state.meetings.remove(&key);
                }
                return Ok(all);
            }
            if let Some(why) = state.over.clone() {
                state.busy += 1;
                return Err(why);
            }
            state = self.room.changed.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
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
