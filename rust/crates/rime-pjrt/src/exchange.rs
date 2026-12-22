//! What the devices of one program do together.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use crate::Error;
use crate::number::Element;
use crate::program::Binary;

/// Tensors that devices give each other.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exchange {
    pub kind: Kind,
    /// Which devices do it among each other. Each is in one group, and all groups are as large.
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
    /// That of the device that is named with it, first the one that gives, or zeros where it is not. The one group has
    /// all devices.
    Permute(Vec<(u32, u32)>),
}

impl Exchange {
    /// The group that `device` is in.
    pub fn group(&self, device: u32) -> &[u32] {
        self.groups.iter().find(|group| group.contains(&device)).map_or(&[], |group| group)
    }

    /// Whom each device of a group gets from, by their places in it, for a permutation.
    pub fn givers(&self) -> Vec<Option<usize>> {
        let (Kind::Permute(pairs), [group]) = (&self.kind, &self.groups[..]) else {
            return Vec::new();
        };
        let giver = |device: &u32| {
            let (from, _) = pairs.iter().find(|(_, to)| to == device)?;
            group.iter().position(|device| device == from)
        };
        group.iter().map(giver).collect()
    }
}

/// A device's way to the others that run the same program.
pub trait Peers: Send + Sync {
    /// Its own number.
    fn own(&self) -> u32;

    /// What each device of `group` gave, its own included, once all of them have called this as often.
    fn gather(&self, group: &[u32], mine: Vec<u8>) -> Result<Vec<Arc<Vec<u8>>>, Error>;
}

/// Where threads, each for one device of a program, give each other bytes.
#[derive(Default)]
pub struct Room {
    state: Mutex<Meetings>,
    changed: Condvar,
}

#[derive(Default)]
struct Meetings {
    /// By group, and by how often it met before.
    meetings: HashMap<(Vec<u32>, usize), Meeting>,
    /// Whether a device has failed, which the others would wait for.
    failed: bool,
}

struct Meeting {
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
        let room = Self::default();
        let run = |own: u32, device: T| {
            // One that panics is not to be waited for either.
            let end = Leaving(&room, true);
            let outcome = each(Peer { room: &room, own, met: Mutex::default() }, device);
            Leaving::leave(end, outcome.is_err());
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
                    room.fail();
                    Error::exhausted(format!("no thread for a device: {why}"))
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

    fn fail(&self) {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).failed = true;
        self.changed.notify_all();
    }
}

/// Tells the others in a room when a device leaves it before its time.
struct Leaving<'r>(&'r Room, bool);

impl Leaving<'_> {
    fn leave(mut self, early: bool) {
        self.1 = early;
    }
}

impl Drop for Leaving<'_> {
    fn drop(&mut self) {
        if self.1 {
            self.0.fail();
        }
    }
}

fn left_alone() -> Error {
    Error::internal("another device of the program failed")
}

impl Peers for Peer<'_> {
    fn own(&self) -> u32 {
        self.own
    }

    fn gather(&self, group: &[u32], mine: Vec<u8>) -> Result<Vec<Arc<Vec<u8>>>, Error> {
        let mut met = self.met.lock().unwrap_or_else(PoisonError::into_inner);
        let times = met.entry(group.to_vec()).or_default();
        let key = (group.to_vec(), *times);
        *times += 1;
        drop(met);
        let place = group.iter().position(|device| *device == self.own);
        let place = place.ok_or_else(|| Error::internal("a device meets a group that it is not in"))?;
        let mut state = self.room.state.lock().unwrap_or_else(PoisonError::into_inner);
        let new = || Meeting { given: vec![None; group.len()], left: group.len() };
        state.meetings.entry(key.clone()).or_insert_with(new).given[place] = Some(Arc::new(mine));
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
            if state.failed {
                return Err(left_alone());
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
