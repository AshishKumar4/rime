use crate::bound::heaviest_together;
use crate::order::Order;
use crate::{Arena, Bound, Memory, Plan, Program, aligned};

/// Why a program has no plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    /// `op` names a tensor the program does not have.
    NoTensor { op: usize, tensor: usize },
    /// `op` reads a workspace tensor that not all of has surely been written.
    ReadBeforeWrite { op: usize, tensor: usize },
    /// A workspace tensor could shrink to more than its size.
    Least { tensor: usize },
    /// The workspace takes more bytes than an address can count.
    TooLarge,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoTensor { op, tensor } => write!(
                f,
                "operation {op} names tensor {tensor}, which does not exist"
            ),
            Self::ReadBeforeWrite { op, tensor } => {
                write!(
                    f,
                    "operation {op} reads workspace tensor {tensor} before all of it is sure to be written"
                )
            }
            Self::Least { tensor } => {
                write!(
                    f,
                    "workspace tensor {tensor} could shrink to more than its size"
                )
            }
            Self::TooLarge => write!(f, "the workspace is larger than an address can count"),
        }
    }
}

impl std::error::Error for PlanError {}

/// The plan of `program`. See the crate's documentation for what it guarantees.
pub fn plan(program: &Program) -> Result<Plan, PlanError> {
    plan_in(program, Arena::default())
}

pub fn plan_in(program: &Program, arena: Arena) -> Result<Plan, PlanError> {
    let users = users(program)?;
    let waits = waits(program);
    place_users(program, users, waits, arena)
}

pub(super) fn with_waits(program: &Program, waits: Vec<Vec<usize>>, arena: Arena) -> Result<Plan, PlanError> {
    place_users(program, users(program)?, waits, arena)
}

struct WorkspaceTensor {
    tensor: usize,
    bytes: u64,
    least: u64,
}

/// Packs workspace offsets with precomputed `waits` without solving Dinic's lower bound, for
/// candidate comparison where only `(offsets, bytes)` are used.
pub(super) fn pack_with_waits(program: &Program, waits: &[Vec<usize>], arena: Arena) -> Result<(Vec<u64>, u64), PlanError> {
    let users = users(program)?;
    let tensors = workspace_tensors(program, &users, arena)?;
    let sizes: Vec<(usize, u64)> = tensors.iter().map(|t| (t.tensor, t.bytes)).collect();
    let after = lifetimes(waits, &users, &sizes);
    pack(program.tensors.len(), sizes, &after)
}

fn workspace_tensors(program: &Program, users: &[Vec<usize>], arena: Arena) -> Result<Vec<WorkspaceTensor>, PlanError> {
    let mut tensors = Vec::new();
    for (tensor, memory) in program.tensors.iter().enumerate() {
        let Memory::Workspace { bytes, least } = *memory else {
            continue;
        };
        if least > bytes {
            return Err(PlanError::Least { tensor });
        }
        if bytes > 0 && !users[tensor].is_empty() {
            let (bytes, least) = aligned(bytes, arena.alignment.get())
                .zip(aligned(least, arena.alignment.get()))
                .ok_or(PlanError::TooLarge)?;
            tensors.push(WorkspaceTensor { tensor, bytes, least });
        }
    }
    // As they come into use.
    tensors.sort_by_key(|t| users[t.tensor][0]);
    Ok(tensors)
}

fn place_users(program: &Program, users: Vec<Vec<usize>>, waits: Vec<Vec<usize>>, arena: Arena) -> Result<Plan, PlanError> {
    let tensors = workspace_tensors(program, &users, arena)?;
    let least: Vec<(usize, u64)> = tensors.iter().map(|t| (t.tensor, t.least)).collect();
    let sizes: Vec<(usize, u64)> = tensors.iter().map(|t| (t.tensor, t.bytes)).collect();
    let after = lifetimes(&waits, &users, &sizes);
    let (offsets, bytes) = pack(program.tensors.len(), sizes, &after)?;
    let mut held = heaviest_together(&least, &after);
    held.sort_unstable();
    let bound = Bound {
        bytes: held.iter().map(|&(_, bytes)| bytes).sum(),
        tensors: held.into_iter().map(|(tensor, _)| tensor).collect(),
    };
    Ok(Plan {
        waits,
        offsets,
        bytes,
        bound,
    })
}

/// The operations that touch each tensor, once each and in order.
fn users(program: &Program) -> Result<Vec<Vec<usize>>, PlanError> {
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); program.tensors.len()];
    let mut written = vec![false; program.tensors.len()];
    for (op, accesses) in program.ops.iter().enumerate() {
        for access in accesses {
            let tensor = access.tensor;
            let Some(memory) = program.tensors.get(tensor) else {
                return Err(PlanError::NoTensor { op, tensor });
            };
            if access.reads() && !written[tensor] && matches!(memory, Memory::Workspace { .. }) {
                return Err(PlanError::ReadBeforeWrite { op, tensor });
            }
            if users[tensor].last() != Some(&op) {
                users[tensor].push(op);
            }
        }
        for access in accesses {
            written[access.tensor] |= access.writes_all();
        }
    }
    Ok(users)
}

/// For each tensor, those with a byte in common with it, itself included.
fn overlapping(tensors: &[Memory]) -> Vec<Vec<usize>> {
    let mut found: Vec<Vec<usize>> = (0..tensors.len()).map(|tensor| vec![tensor]).collect();
    let mut placed: Vec<(u64, u64, usize)> = Vec::new();
    for (tensor, memory) in tensors.iter().enumerate() {
        if let Memory::At { start, bytes } = *memory
            && bytes > 0
        {
            // The last byte, not the one after it, which may not be an address.
            placed.push((start, start.saturating_add(bytes - 1), tensor));
        }
    }
    placed.sort_unstable();
    for (i, &(_, last, a)) in placed.iter().enumerate() {
        for &(_, _, b) in placed[i + 1..]
            .iter()
            .take_while(|&&(start, _, _)| start <= last)
        {
            found[a].push(b);
            found[b].push(a);
        }
    }
    found
}

/// The fewest waits that keep every needed order, and that order.
fn waits(program: &Program) -> Vec<Vec<usize>> {
    let overlapping = overlapping(&program.tensors);
    // Who last wrote each tensor, and who has read it since. An earlier writer or reader is before that
    // last writer already.
    let mut writer: Vec<Option<usize>> = vec![None; program.tensors.len()];
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); program.tensors.len()];
    let mut order = Order::new(program.ops.len());
    let mut all_waits = Vec::with_capacity(program.ops.len());
    for (op, accesses) in program.ops.iter().enumerate() {
        let mut needed = Vec::new();
        for access in accesses {
            for &tensor in &overlapping[access.tensor] {
                needed.extend(writer[tensor]);
                if access.writes() {
                    needed.extend_from_slice(&readers[tensor]);
                }
            }
        }
        // Latest first, so one that another implies comes after the one that implies it.
        needed.sort_unstable();
        let mut waits = Vec::new();
        for &first in needed.iter().rev() {
            if !order.has(first, op) {
                order.put(first, op);
                waits.push(first);
            }
        }
        waits.reverse();
        all_waits.push(waits);
        for access in accesses {
            if access.writes() {
                writer[access.tensor] = Some(op);
                readers[access.tensor].clear();
            }
        }
        for access in accesses {
            if !access.writes() && writer[access.tensor] != Some(op) {
                readers[access.tensor].push(op);
            }
        }
    }
    all_waits
}

/// Which tensor lifetimes end before each of the others starts.
fn lifetimes(waits: &[Vec<usize>], users: &[Vec<usize>], tensors: &[(usize, u64)]) -> Vec<Vec<u64>> {
    // The first use of workspace is a write, ordered before every later use.
    // Going backwards over just the required waits, collect the tensors whose
    // first use is strictly later than each operation. Intersecting those sets
    // at a tensor's uses gives all its possible successors, one bit each.
    let words = tensors.len().div_ceil(64);
    if words == 0 {
        return Vec::new();
    }
    let mut later = vec![vec![0u64; words]; waits.len()];
    let mut first = tensors.len();
    for (op, predecessors) in waits.iter().enumerate().rev() {
        let end = first;
        while first != 0 && users[tensors[first - 1].0][0] == op {
            first -= 1;
        }
        let (earlier, rest) = later.split_at_mut(op);
        let start_word = end / 64;
        for &prior in predecessors {
            let row = &mut earlier[prior];
            for nth in first..end {
                row[nth / 64] |= 1 << (nth % 64);
            }
            for (into, &from) in row[start_word..].iter_mut().zip(&rest[0][start_word..]) {
                *into |= from;
            }
        }
    }
    tensors
        .iter()
        .enumerate()
        .map(|(idx, &(tensor, _))| {
            let at = &users[tensor];
            let start_word = idx / 64;
            let mut all = vec![0u64; words];
            all[start_word..].copy_from_slice(&later[at[0]][start_word..]);
            for &op in &at[1..] {
                for (into, &from) in all[start_word..].iter_mut().zip(&later[op][start_word..]) {
                    *into &= from;
                }
            }
            all
        })
        .collect()
}

/// Next set bit in a row of the lifetime relation or its complement.
pub(super) fn next_bit(row: &[u64], from: usize, invert: bool) -> Option<usize> {
    let mut i = from / 64;
    let mut keep = u64::MAX << (from % 64);
    while i < row.len() {
        let bits = keep & if invert { !row[i] } else { row[i] };
        if bits != 0 {
            return Some(i * 64 + bits.trailing_zeros() as usize);
        }
        i += 1;
        keep = u64::MAX;
    }
    None
}

/// A place for each of `tensors`, listed with their sizes as they come into use, and the size of the
/// workspace. `count` is the number of tensors of any kind.
fn pack(
    count: usize,
    mut tensors: Vec<(usize, u64)>,
    after: &[Vec<u64>],
) -> Result<(Vec<u64>, u64), PlanError> {
    let together = simultaneous(count, &tensors, after);
    // Neither order is always better: the largest first, or as they come into use.
    let in_order = place(count, &tensors, &together)?;
    tensors.sort_by_key(|&(_, bytes)| std::cmp::Reverse(bytes));
    let largest_first = place(count, &tensors, &together)?;
    Ok(if in_order.1 < largest_first.1 { in_order } else { largest_first })
}

fn simultaneous(count: usize, tensors: &[(usize, u64)], after: &[Vec<u64>]) -> Vec<Vec<usize>> {
    let mut together = vec![Vec::new(); count];
    for (i, &(a, _)) in tensors.iter().enumerate() {
        // A later birth cannot precede an earlier one. Only enumerate
        // simultaneous lifetimes, not every ordered pair in a long scan.
        let mut next = i + 1;
        while let Some(j) = next_bit(&after[i], next, true).filter(|j| *j < tensors.len()) {
            let b = tensors[j].0;
            together[a].push(b);
            together[b].push(a);
            next = j + 1;
        }
    }
    together
}

/// Places `tensors` one after another, each in the tightest gap left between those already placed that
/// it is in use `together` with.
fn place(
    count: usize,
    tensors: &[(usize, u64)],
    together: &[Vec<usize>],
) -> Result<(Vec<u64>, u64), PlanError> {
    let mut offsets = vec![0u64; count];
    let mut sizes: Vec<Option<u64>> = vec![None; count];
    let mut total = 0u64;
    for &(tensor, bytes) in tensors {
        let offset = gap(bytes, &together[tensor], &sizes, &offsets);
        total = total.max(offset.checked_add(bytes).ok_or(PlanError::TooLarge)?);
        offsets[tensor] = offset;
        sizes[tensor] = Some(bytes);
    }
    Ok((offsets, total))
}

fn gap(bytes: u64, together: &[usize], sizes: &[Option<u64>], offsets: &[u64]) -> u64 {
    let mut taken: Vec<_> = together.iter()
        .filter_map(|&other| sizes[other].map(|size| (offsets[other], offsets[other] + size)))
        .collect();
    taken.sort_unstable();
    let mut free = 0;
    let mut best = None;
    for (start, end) in taken {
        if start > free && start - free >= bytes && best.is_none_or(|(gap, _)| start - free < gap) {
            best = Some((start - free, free));
        }
        free = free.max(end);
    }
    best.map_or(free, |(_, offset)| offset)
}

/// Registered NCCL storage has fixed offsets. Ordinary tensors whose
/// lifetimes miss those intervals can use the holes at no additional
/// registration cost. A child arena reserves a region on both sides
/// and its local half must keep its own base.
pub(super) fn lend(local: &Program, network: &Program, fixed: &mut Plan, arena: Arena) -> Result<Vec<usize>, PlanError> {
    if fixed.bytes == 0 { return Ok(Vec::new()); }
    let mut sizes = vec![None; local.tensors.len()];
    let users = users(local)?;
    let mut tensors = Vec::new();
    let mut movable = Vec::new();
    for (id, (&ordinary, &registered)) in local.tensors.iter().zip(&network.tensors).enumerate() {
        if users[id].is_empty() { continue; }
        let size = match (ordinary, registered) {
            (_, Memory::Workspace { bytes, .. }) if bytes > 0 => {
                let size = aligned(bytes, arena.alignment.get()).ok_or(PlanError::TooLarge)?;
                sizes[id] = Some(size);
                size
            }
            (Memory::Workspace { bytes, .. }, Memory::Elsewhere) if bytes > 0 && bytes <= fixed.bytes => {
                let size = aligned(bytes, arena.alignment.get()).ok_or(PlanError::TooLarge)?;
                movable.push((id, size));
                size
            }
            _ => continue,
        };
        tensors.push((id, size));
    }
    if movable.is_empty() { return Ok(Vec::new()); }
    tensors.sort_by_key(|&(id, _)| users[id][0]);
    let after = lifetimes(&fixed.waits, &users, &tensors);
    let together = simultaneous(sizes.len(), &tensors, &after);
    movable.sort_by_key(|&(_, bytes)| std::cmp::Reverse(bytes));
    let mut moved = Vec::new();
    for (id, bytes) in movable {
        let at = gap(bytes, &together[id], &sizes, &fixed.offsets);
        if at <= fixed.bytes - bytes {
            fixed.offsets[id] = at;
            sizes[id] = Some(bytes);
            moved.push(id);
        }
    }
    Ok(moved)
}

#[cfg(test)]
mod tests {
    use crate::placement::{read, write};
    use crate::{ALIGN, Memory, Program, check, plan};

    #[test]
    fn arenas_check_alignment_and_address_space_before_lending() {
        use crate::Arena;
        use crate::placement::{Arenas, Placement};

        let arenas = Arenas {
            local: Arena { space: 1, alignment: 32u64.try_into().unwrap() },
            exchanged: Arena { space: 2, alignment: 128u64.try_into().unwrap() },
        };
        let ops = vec![vec![write(0)], vec![read(0), write(2)], vec![read(2), write(1)]];
        let memory = |slot| {
            let bytes = [41, 100, 0][slot];
            (Memory::Workspace { bytes, least: bytes }, slot == 1)
        };
        let (_, mut local, mut net) = Placement::split(ops, memory, []);
        let (plan, _) = Placement::make_in(&local, &net, &[], arenas).unwrap();
        assert!(plan.borrowed.is_empty());
        assert_eq!((plan.local.bytes, plan.exchanged.bytes), (64, 128));
        plan.check_in(&mut local, &mut net, arenas).unwrap();
        assert!(check(&local, &plan.local).is_err());
    }

    #[test]
    fn multi_word_shared_births_and_star_sink_match_exact_bound() {
        let ws = |units: u64| Memory::Workspace { bytes: units * ALIGN, least: units * ALIGN };
        // 193 workspace tensors (>3 64-bit words) + 1 zero-byte ordering token (193).
        // Shared births: 0..64 + 192 at op 0, 64..128 at op 2, 128..192 at op 4.
        // Live peaks: op 0..1 = 106, op 2..3 = 202 (32..128 + 192 across words 0..=3), op 4..5 = 170.
        let mut tensors = Vec::with_capacity(194);
        tensors.extend((0..32).map(|_| ws(1)));
        tensors.extend((32..64).map(|_| ws(2)));
        tensors.extend((64..96).map(|_| ws(3)));
        tensors.extend((96..128).map(|_| ws(1)));
        tensors.extend((128..192).map(|_| ws(2)));
        tensors.push(ws(10)); // 192: spans all 3 waves
        let tok = 193usize;
        tensors.push(Memory::Elsewhere);
        let ops = vec![
            (0..64).chain([192, tok]).map(write).collect(),
            (0..32).map(read).chain([write(tok)]).collect(),
            (64..128).chain([tok]).map(write).collect(),
            (32..96).map(read).chain([write(tok)]).collect(),
            (128..192).chain([tok]).map(write).collect(),
            (96..193).map(read).chain([write(tok)]).collect(),
        ];
        let prog = Program { tensors, ops };
        let built = plan(&prog).expect("multi-word plan succeeds");
        check(&prog, &built).expect("multi-word plan passes verified checker");
        assert_eq!(built.bound.bytes, 202 * ALIGN);
        assert!(built.bytes >= built.bound.bytes);
        assert!(built.bound.tensors.contains(&32) && built.bound.tensors.contains(&96) && built.bound.tensors.contains(&192));

        // 160 unit tensors preceding a single 160-unit sink (high fan-in reverse edges across 3 words).
        let mut star_tensors: Vec<Memory> = (0..160).map(|_| ws(1)).collect();
        star_tensors.push(ws(160));
        let star_tok = 161usize;
        star_tensors.push(Memory::Elsewhere);
        let star_ops = vec![
            (0..160).chain([star_tok]).map(write).collect(),
            (0..160).map(read).chain([write(star_tok)]).collect(),
            vec![write(160), write(star_tok)],
            vec![read(160), write(star_tok)],
        ];
        let star_prog = Program { tensors: star_tensors, ops: star_ops };
        let star_plan = plan(&star_prog).expect("star plan succeeds");
        check(&star_prog, &star_plan).expect("star plan passes verified checker");
        assert_eq!(star_plan.bound.bytes, 160 * ALIGN);
        assert_eq!(star_plan.bytes, 160 * ALIGN);
    }
}
