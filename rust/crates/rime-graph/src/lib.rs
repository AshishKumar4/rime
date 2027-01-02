#![forbid(unsafe_code)]
//! Orders the operations of a step and packs its workspace, adding no wait the operations do not need.
//!
//! A [`Program`] is operations in an order that is correct run one at a time, each saying which
//! tensors it reads and writes. Two operations need their order where they touch the same bytes and
//! one of them writes. [`plan()`] keeps those orders and no others:
//!
//! * **Waits.** Each operation waits for the fewest others that keep every needed order. A wait the
//!   others imply is left out, and none is there that no need implies. So starting each operation once
//!   its waits are over starts it as early as any correct order allows, whatever the operations take.
//! * **Workspace.** Tensors only the program sees share memory where every use of one is already
//!   before the first use of the other. Sharing therefore adds no wait. The least size such sharing can
//!   reach is hard to compute, so a plan reports its size beside a [`Bound`] no plan goes below: where
//!   the two are equal, the plan is the smallest there is.
//!
//! [`check()`] decides whether a plan is right from the program alone, using nothing the planner worked
//! out. It is what a caller should trust: run it on every plan before using it.
//! `rust/lean/Rime/Graph` proves in Lean 4 that it accepts exactly the right plans, and what one guarantees.
//!
//! Where a step runs on several devices, [`agree()`] checks that the [`Schedule`]s of collectives of all fit together.
//! Lean 4 proves there that ranks it accepts never get stuck: whatever order they go in, all are done or some rank can
//! go on. It takes for granted that loops end, and refuses some ranks that would not get stuck.

mod bound;
mod certificate;
mod check;
mod order;
mod plan;
pub mod placement;
mod ranks;

pub use certificate::certificate;
pub use check::{Violation, check, check_in, overlap};
pub use plan::{PlanError, plan, plan_in};
pub use ranks::{
    Collective, Disagreement, Event, Group, Kind, Reduction, Schedule, Turns, agree, last_writer,
};

/// Allocation alignment of the default CUDA arena.
pub const ALIGN: u64 = 256;

/// Backends name the address space independently of the byte alignment.
/// Placements can lend space only between mutually addressable arenas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arena {
    pub space: u32,
    pub alignment: std::num::NonZeroU64,
}

impl Default for Arena {
    fn default() -> Self {
        Self { space: 0, alignment: std::num::NonZeroU64::new(ALIGN).unwrap() }
    }
}

/// Operations, each a list of what it touches, in an order that is correct one at a time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub tensors: Vec<Memory>,
    pub ops: Vec<Vec<Access>>,
}

/// Where a tensor's bytes are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Memory {
    /// `bytes` bytes from `start`, which other such tensors may overlap.
    At { start: u64, bytes: u64 },
    /// Outside the program and apart from all its other tensors.
    Elsewhere,
    /// Wherever the plan puts it. Its contents matter only between its first write and last use.
    /// `least`, no more than `bytes`, is what a better plan could shrink it to: `bytes`, unless it is
    /// itself a workspace.
    Workspace { bytes: u64, least: u64 },
}

/// What one operation does with one tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    pub tensor: usize,
    pub kind: AccessKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessKind {
    Read,
    Write {
        /// Whether it uses what the tensor held before.
        reads: bool,
        /// Whether it surely writes the whole tensor. Where not, any of what it held may still be there.
        all: bool,
    },
}

impl Access {
    pub fn reads(&self) -> bool {
        match self.kind {
            AccessKind::Read => true,
            AccessKind::Write { reads, .. } => reads,
        }
    }

    pub fn writes(&self) -> bool {
        match self.kind {
            AccessKind::Read => false,
            AccessKind::Write { .. } => true,
        }
    }

    pub fn writes_all(&self) -> bool {
        match self.kind {
            AccessKind::Read => false,
            AccessKind::Write { all, .. } => all,
        }
    }
}

/// An order for a [`Program`]'s operations and a place for its workspace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The earlier operations each operation waits for, in order.
    pub waits: Vec<Vec<usize>>,
    /// Where each workspace tensor starts in the workspace; 0 for other tensors.
    pub offsets: Vec<u64>,
    /// The size of the workspace, a multiple of [`ALIGN`].
    pub bytes: u64,
    pub bound: Bound,
}

/// A size no plan that adds no wait can go below: that of `tensors`, no two of which can share memory
/// because neither is always over before the other starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bound {
    pub tensors: Vec<usize>,
    pub bytes: u64,
}

/// Round to the next allocation boundary, without wrapping.
fn aligned(bytes: u64, alignment: u64) -> Option<u64> {
    let over = bytes % alignment;
    if over == 0 {
        Some(bytes)
    } else {
        bytes.checked_add(alignment - over)
    }
}
