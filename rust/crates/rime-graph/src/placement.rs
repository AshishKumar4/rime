//! The same lifetime graph is packed into two disjoint address spaces.
//! A loop occupies one contiguous subregion in each, for exactly one turn.

use crate::{Access, AccessKind, Arena, Memory, Plan, PlanError, Program, Violation, check_in};

#[derive(Clone, Copy, Default)]
pub struct Arenas {
    pub local: Arena,
    pub exchanged: Arena,
}

impl Arenas {
    fn can_lend(self) -> bool {
        self.local.space == self.exchanged.space
            && self.exchanged.alignment.get().is_multiple_of(self.local.alignment.get())
    }
}

/// One placement per turn, independent of the addresses bound at replay.
/// The two plans use the same tensor numbers and ordering. Each child adds
/// one private tensor in each arena, touched only by its parent loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    pub local: Plan,
    pub exchanged: Plan,
    /// Ordinary tensors placed in gaps in the registered allocation.
    /// Checked against the projections before either plan can be used.
    pub borrowed: Vec<usize>,
}

impl Placement {
    pub fn bytes(&self) -> Result<u64, PlanError> {
        self.local.bytes.checked_add(self.exchanged.bytes).ok_or(PlanError::TooLarge)
    }

    /// Tensor numbers local to this frame, and both projections of its
    /// operations. Each turn is a single operation in both projections.
    pub fn split<'a>(
        ops: Vec<Vec<Access>>,
        mut memory: impl FnMut(usize) -> (Memory, bool),
        turns: impl IntoIterator<Item = (usize, &'a Plan, &'a Plan)>,
    ) -> (Vec<usize>, Program, Program) {
        let mut slots = Vec::new();
        let mut numbers = std::collections::HashMap::new();
        let mut local = Program { tensors: Vec::new(), ops };
        let mut exchanged = Vec::new();
        for access in local.ops.iter_mut().flatten() {
            let slot = access.tensor;
            access.tensor = *numbers.entry(slot).or_insert_with(|| {
                let (place, separate) = memory(slot);
                let (a, b) = match place {
                    Memory::Workspace { .. } if separate => (Memory::Elsewhere, place),
                    Memory::Workspace { .. } => (place, Memory::Elsewhere),
                    _ => (place, place),
                };
                local.tensors.push(a);
                exchanged.push(b);
                slots.push(slot);
                slots.len() - 1
            });
        }
        for (op, child, buffers) in turns {
            let region = |p: &Plan| Memory::Workspace { bytes: p.bytes, least: p.bound.bytes };
            let tensor = local.tensors.len();
            local.tensors.push(region(child));
            exchanged.push(region(buffers));
            local.ops[op].push(write(tensor));
        }
        let exchanged = Program { tensors: exchanged, ops: local.ops.clone() };
        (slots, local, exchanged)
    }

    /// For each arena the checker runs against the actual operations.
    /// The second packing shares the first's waits: changing the arena of
    /// private storage changes neither overlap nor access order. The last
    /// argument gives each child arena's size without lending, in split
    /// order. Return the corresponding size for this frame as well.
    pub fn make(local: &Program, exchanged: &Program, children: &[u64]) -> Result<(Self, u64), PlanError> {
        Self::make_in(local, exchanged, children, Arenas::default())
    }

    pub fn make_in(local: &Program, exchanged: &Program, children: &[u64], arenas: Arenas) -> Result<(Self, u64), PlanError> {
        let mut plan = crate::plan_in(local, arenas.local)?;
        let mut fixed = crate::plan::with_waits(exchanged, plan.waits.clone(), arenas.exchanged)?;
        // Smaller children can change the packing order and make a parent
        // bigger. The original offsets remain feasible for every shrunken
        // interval. Keep them as a candidate up to and including the root.
        let mut original = None;
        let slots = local.tensors.iter().enumerate().rev().zip(children.iter().rev());
        for ((slot, &memory), &before) in slots {
            if let Memory::Workspace { bytes, least } = memory && before > bytes {
                let original = original.get_or_insert_with(|| local.clone());
                original.tensors[slot] = Memory::Workspace { bytes: before, least };
            }
        }
        let before = match original {
            Some(wide) => {
                let (base_offsets, base_bytes) = crate::plan::pack_with_waits(&wide, &plan.waits, arenas.local)?;
                if base_bytes < plan.bytes {
                    plan.offsets = base_offsets;
                    plan.bytes = base_bytes;
                }
                base_bytes
            }
            None => plan.bytes,
        };
        let mut borrowed = if plan.bytes > 0 && arenas.can_lend() {
            crate::plan::lend(local, exchanged, &mut fixed, arenas.exchanged)?
        } else {
            Vec::new()
        };
        if !borrowed.is_empty() {
            let mut remaining = local.clone();
            for &slot in &borrowed { remaining.tensors[slot] = Memory::Elsewhere; }
            let smaller = crate::plan::with_waits(&remaining, plan.waits.clone(), arenas.local)?;
            if smaller.bytes < plan.bytes {
                plan = smaller;
            } else {
                for slot in borrowed.drain(..) { fixed.offsets[slot] = 0; }
            }
        }
        Ok((Self { local: plan, exchanged: fixed, borrowed }, before))
    }

    /// Install the proposed assignment, then verify both placements against
    /// their actual accesses. Only private ordinary workspace can move.
    pub fn check(&self, local: &mut Program, exchanged: &mut Program) -> Result<(), Violation> {
        self.check_in(local, exchanged, Arenas::default())
    }

    pub fn check_in(&self, local: &mut Program, exchanged: &mut Program, arenas: Arenas) -> Result<(), Violation> {
        if !self.borrowed.is_empty() && !arenas.can_lend() { return Err(Violation::Shape); }
        for &slot in &self.borrowed {
            let a = local.tensors.get_mut(slot).ok_or(Violation::Shape)?;
            let b = exchanged.tensors.get_mut(slot).ok_or(Violation::Shape)?;
            if !matches!((*a, *b), (Memory::Workspace { .. }, Memory::Elsewhere)) {
                return Err(Violation::Shape);
            }
            std::mem::swap(a, b);
        }
        check_in(local, &self.local, arenas.local)?;
        check_in(exchanged, &self.exchanged, arenas.exchanged)?;
        if self.local.waits != self.exchanged.waits {
            return Err(Violation::Shape);
        }
        Ok(())
    }
}

pub fn read(tensor: usize) -> Access {
    Access { tensor, kind: AccessKind::Read }
}

pub fn write(tensor: usize) -> Access {
    Access { tensor, kind: AccessKind::Write { reads: false, all: true } }
}

pub fn update(tensor: usize) -> Access {
    Access { tensor, kind: AccessKind::Write { reads: true, all: true } }
}

/// A counted scan can assemble an output in its turns and in a peeled
/// suffix. Each launch remains an in-place kernel, but no prior contents
/// enter the computation. Only the last writer finishes the entire slot.
#[derive(Clone, Default)]
pub struct Assembly(std::collections::HashMap<usize, usize>);

impl Assembly {
    /// Whether any stack is currently being assembled in this frame.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Record the loop and how many subsequent in-place writes complete
    /// each of its stacks. The compiler proves coverage before any read.
    pub fn begin(&mut self, stacks: impl IntoIterator<Item = (usize, usize)>) {
        self.0.extend(stacks);
    }

    /// A replay barrier can wait on the writer of a partial stack.
    /// It neither inspects bytes nor advances coverage. Use an exclusive
    /// fence on that slot, so earlier and later writers remain ordered.
    pub fn dependency(&self, slot: usize, root: usize) -> Access {
        if self.0.contains_key(&root) {
            Access { tensor: root, kind: AccessKind::Write { reads: false, all: false } }
        } else {
            read(slot)
        }
    }

    /// Summarize cumulative initialization for placement. The final all-bit
    /// certifies the contributing sequence, never a physical overwrite by the last writer.
    /// `Assembly::dependency` barriers carry `Write { reads: false, all: false }` and never
    /// advance coverage. All writers still conflict, so they stay ordered before full coverage.
    pub fn apply(&mut self, accesses: &mut [Access]) {
        if self.0.is_empty() { return; }
        for access in accesses {
            if !(access.writes() && (access.writes_all() || access.reads())) { continue; }
            if let Some(left) = self.0.get_mut(&access.tensor) {
                let all = *left == 0;
                access.kind = AccessKind::Write { reads: false, all };
                if all { self.0.remove(&access.tensor); } else { *left -= 1; }
            }
        }
    }
}

/// Every participant contributes one disjoint slice of each destination.
/// One exit rendezvous completes every write before a local reader.
pub fn distribution(pairs: impl IntoIterator<Item = (usize, usize)>, network: usize) -> Vec<Access> {
    pairs.into_iter().flat_map(|(from, to)| [read(from), write(to)]).chain([write(network)]).collect()
}

/// Each rank gathers a word from every sender in private storage.
/// Its own output is written only after every sender has arrived.
pub fn word_maximum(from: usize, to: usize, words: usize, network: usize) -> Vec<Access> {
    let mut accesses = distribution([(from, words)], network);
    if from == to {
        accesses[0] = update(from);
    } else {
        accesses.push(write(to));
    }
    accesses
}

/// A write through a view preserves the rest of its root. Resolve all
/// views before computing lifetimes, including those in nested loops.
pub fn whole(accesses: &[Access], root: impl Fn(usize) -> usize) -> Vec<Access> {
    let mut found: Vec<Access> = Vec::with_capacity(accesses.len());
    let mut position = std::collections::HashMap::new();
    for &Access { tensor, kind } in accesses {
        let slot = root(tensor);
        let kind = match kind {
            AccessKind::Write { .. } if tensor != slot => AccessKind::Write { reads: true, all: false },
            _ => kind,
        };
        let at = *position.entry(slot).or_insert_with(|| {
            found.push(Access { tensor: slot, kind });
            found.len() - 1
        });
        let other = &mut found[at];
        let access = Access { tensor: slot, kind };
        if other.writes() || access.writes() {
            other.kind = AccessKind::Write {
                reads: other.reads() || access.reads(),
                all: other.writes_all() || access.writes_all(),
            };
        }
    }
    found
}

/// A loop reads an incoming value only if a turn needs it before a complete
/// write. A loop which can take no turns definitely initializes nothing.
pub fn outside<'a>(
    ops: impl IntoIterator<Item = &'a [Access]>,
    external: impl Fn(usize) -> bool,
    runs: bool,
) -> Vec<Access> {
    let mut found: Vec<Access> = Vec::new();
    let mut position = std::collections::HashMap::new();
    for &access in ops.into_iter().flatten() {
        if !external(access.tensor) {
            continue;
        }
        match position.entry(access.tensor) {
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(found.len());
                found.push(access);
            }
            std::collections::hash_map::Entry::Occupied(entry) => {
                let other = &mut found[*entry.get()];
                if other.writes() || access.writes() {
                    other.kind = AccessKind::Write {
                        reads: other.reads() || (access.reads() && !other.writes_all()),
                        all: other.writes_all() || access.writes_all(),
                    };
                }
            }
        }
    }
    if !runs {
        for access in &mut found {
            if let AccessKind::Write { all, .. } = &mut access.kind {
                *all = false;
            }
        }
    }
    found
}

/// The memory a launch's scratch parameter is: `span` bytes of a slot from byte `first`, which it writes or only reads.
#[derive(Clone, Copy, Debug)]
pub struct ScratchView {
    pub slot: usize,
    pub first: u64,
    pub span: u64,
    pub writes: bool,
}

impl ScratchView {
    /// Whether it shares bytes with `other`'s, where either writes them.
    pub fn collides(&self, other: &Self) -> bool {
        (self.writes || other.writes) && self.slot == other.slot
            && self.first < other.first + other.span && other.first < self.first + self.span
    }
}

/// What a launch does with the memory of its scratch `views`, each with whether it needs what is there: reads a slot
/// where a view does, and writes all of it where the views it writes from nothing cover it, which the views of a
/// composite's launches in turn do.
fn scratch_accesses(views: &[(ScratchView, bool)], bytes: impl Fn(usize) -> u64) -> Vec<Access> {
    let mut held: Vec<usize> = views.iter().map(|(view, _)| view.slot).collect();
    held.sort_unstable();
    held.dedup();
    let mut accesses = Vec::with_capacity(held.len());
    for slot in held {
        let of = || views.iter().filter(move |(view, _)| view.slot == slot);
        let reads = of().any(|(_, needs)| *needs);
        if !of().any(|(view, _)| view.writes) {
            accesses.extend(reads.then(|| read(slot)));
            continue;
        }
        let written = of().filter(|(view, needs)| view.writes && !needs);
        let mut whole: Vec<(u64, u64)> = written.map(|(view, _)| (view.first, view.first + view.span)).collect();
        whole.sort_unstable();
        let reached = whole.iter().try_fold(0, |end, &(first, last)| (first <= end).then_some(end.max(last)));
        let all = reached.is_some_and(|end| end >= bytes(slot));
        accesses.push(Access { tensor: slot, kind: AccessKind::Write { reads, all } });
    }
    accesses
}

/// Which bytes a result owns before its kernel runs. A reduction adds
/// into its own zeroed destination. An update reads and overwrites the
/// exact operand allocation. The two contracts are mutually exclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Destination {
    Fresh,
    Accumulate,
    Update { operand: usize },
}

/// Physical writes introduced by a launch, including the edges from
/// every initializing fill. Both offline and live graph construction
/// consume the same ordered effects.
pub struct LaunchEffects {
    pub initialize: Vec<Access>,
    pub execute: Vec<Access>,
}

pub fn launch(
    args: &[usize],
    rets: &[usize],
    clear: impl IntoIterator<Item = usize>,
    scratch: &[(ScratchView, bool)],
    bytes: impl Fn(usize) -> u64,
) -> Result<LaunchEffects, &'static str> {
    let mut destinations: Vec<_> = rets.iter().map(|slot| {
        args.iter().position(|a| a == slot)
            .map_or(Destination::Fresh, |operand| Destination::Update { operand })
    }).collect();
    for index in clear {
        let mode = destinations.get_mut(index).ok_or("an initializer has no destination")?;
        if *mode != Destination::Fresh { return Err("an accumulator must own an exclusive destination"); }
        *mode = Destination::Accumulate;
    }
    let mut initialize = Vec::new();
    let mut execute = Vec::with_capacity(args.len() + rets.len() + scratch.len());
    execute.extend(args.iter().filter(|id| !rets.contains(id)).map(|&slot| read(slot)));
    for (&slot, mode) in rets.iter().zip(destinations) {
        execute.push(match mode {
            Destination::Fresh => write(slot),
            Destination::Accumulate => {
                initialize.push(write(slot));
                update(slot)
            }
            Destination::Update { operand } => update(args[operand]),
        });
    }
    execute.extend(scratch_accesses(scratch, bytes));
    Ok(LaunchEffects { initialize, execute })
}

/// The destination of one batch of exclusive cache writes. Each live
/// descriptor names the number of keys read, its logical start and the
/// physical page of the next key. Rings dedicate one row to each stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CacheRows {
    Ring { streams: u32, length: u32 },
    Paged { pages: u32, size: u32 },
}

impl CacheRows {
    pub const fn dimensions(self) -> (u32, u32) {
        match self {
            Self::Ring { streams, length } => (streams, length),
            Self::Paged { pages, size } => (pages, size),
        }
    }

    /// These are addresses in the cache, independent of how many rows
    /// are being written this turn. Disjointness is checked before launch.
    pub fn destinations(self, rows: &[[u32; 3]], into: &mut [u32]) -> Result<(), &'static str> {
        let (pages, width) = self.dimensions();
        let count = pages.checked_mul(width).filter(|&n| n != 0).ok_or("invalid cache shape")?;
        if rows.len() > into.len() { return Err("more cache writes than update rows"); }
        // Stream index is already injective. Only pages need a collision check.
        let mut used = matches!(self, Self::Paged { .. }).then(|| std::collections::HashSet::with_capacity(rows.len()));
        for (i, &[reads, start, physical]) in rows.iter().enumerate() {
            let page = match self {
                Self::Ring { .. } => u32::try_from(i).map_err(|_| "stream index overflow")?,
                Self::Paged { .. } => physical,
            };
            if page >= pages { return Err("cache write outside the page allocation"); }
            let offset = (u64::from(start) + u64::from(reads)) % u64::from(width);
            let row = page * width + offset as u32;
            if used.as_mut().is_some_and(|set| !set.insert(row)) { return Err("two live writes to one cache row"); }
            into[i] = row;
        }
        // Scatter excludes every out-of-domain start, including padding.
        into[rows.len()..].fill(count);
        Ok(())
    }
}

/// An external call reads its non-aliased inputs, updates its aliased outputs in place, and writes
/// its remaining outputs. Callers validate that every `(res, op)` pair in `aliases` maps to the
/// exact same storage range.
pub fn external_call(reads: &[Option<usize>], writes: &[Option<usize>], aliases: &[(usize, usize)]) -> Vec<Access> {
    let mut aliased_read = vec![false; reads.len()];
    let mut aliased_write = vec![false; writes.len()];
    for &(res, op) in aliases {
        if res < aliased_write.len() && op < aliased_read.len() {
            aliased_write[res] = true;
            aliased_read[op] = true;
        }
    }
    let mut accesses = Vec::with_capacity(reads.len() + writes.len());
    for (op, slot) in reads.iter().enumerate() {
        if let Some(slot) = *slot
            && !aliased_read[op]
        {
            accesses.push(read(slot));
        }
    }
    for (res, slot) in writes.iter().enumerate() {
        if let Some(slot) = *slot {
            accesses.push(if aliased_write[res] { update(slot) } else { write(slot) });
        }
    }
    accesses
}

/// For one-hot conditional loops, the last arm completes every slot
/// unconditionally written by each alternative before its first read.
pub fn alternatives(arms: &[Vec<Access>], last: &mut [Access]) {
    let mut assigned = std::collections::HashMap::new();
    for arm in arms {
        for access in arm {
            if access.writes_all() && !access.reads() {
                *assigned.entry(access.tensor).or_insert(0) += 1;
            }
        }
    }
    for access in last {
        if assigned.get(&access.tensor) == Some(&arms.len()) {
            *access = write(access.tensor);
        }
    }
}

#[test]
fn initialization_uses_the_destination_and_cache_rows_are_exclusive() {
    let effects = launch(&[0, 1], &[2], [0], &[], |_| 0).unwrap();
    let output = Memory::Workspace { bytes: 48, least: 48 };
    let p = Program {
        tensors: vec![Memory::Elsewhere, Memory::Elsewhere, output],
        ops: vec![effects.initialize, effects.execute, vec![read(2)]],
    };
    let planned = crate::plan(&p).unwrap();
    assert_eq!(planned.waits, [vec![], vec![0], vec![1]]);
    assert!(launch(&[1], &[1], [0], &[], |_| 0).is_err());
    let pages = CacheRows::Paged { pages: 4, size: 3 };
    let mut dest = [0; 3];
    pages.destinations(&[[3, 2, 1], [1, 4, 3]], &mut dest).unwrap();
    assert_eq!(dest, [5, 11, 12]);
    assert!(pages.destinations(&[[3, 2, 0], [1, 4, 0]], &mut dest).is_err());
    assert!(pages.destinations(&[[0, 0, 4]], &mut dest).is_err());
    let rings = CacheRows::Ring { streams: 3, length: 3 };
    rings.destinations(&[[3, 2, 0], [1, 4, 0]], &mut dest).unwrap();
    assert_eq!(dest, [2, 5, 9]);
}
