use crate::bound::heaviest_together;
use crate::order::Order;
use crate::{Bound, Memory, Plan, Program, Writes, aligned};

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
    let users = users(program)?;
    let (waits, order) = waits(program);
    let mut tensors = Vec::new();
    for (tensor, memory) in program.tensors.iter().enumerate() {
        let Memory::Workspace { bytes, least } = *memory else {
            continue;
        };
        if least > bytes {
            return Err(PlanError::Least { tensor });
        }
        if bytes > 0 && !users[tensor].is_empty() {
            let sizes = aligned(bytes)
                .zip(aligned(least))
                .ok_or(PlanError::TooLarge)?;
            tensors.push((tensor, sizes));
        }
    }
    // As they come into use.
    tensors.sort_by_key(|&(tensor, _)| users[tensor][0]);
    let over = |a: usize, b: usize| over_before(&order, &users[a], &users[b]);
    let least: Vec<(usize, u64)> = tensors.iter().map(|&(t, (_, least))| (t, least)).collect();
    let sizes: Vec<(usize, u64)> = tensors.iter().map(|&(t, (bytes, _))| (t, bytes)).collect();
    let (offsets, bytes) = pack(program.tensors.len(), sizes, over)?;
    let mut held = heaviest_together(&least, over);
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
            if access.reads && !written[tensor] && matches!(memory, Memory::Workspace { .. }) {
                return Err(PlanError::ReadBeforeWrite { op, tensor });
            }
            let touches = access.reads || access.writes != Writes::Nothing;
            if touches && users[tensor].last() != Some(&op) {
                users[tensor].push(op);
            }
        }
        for access in accesses {
            written[access.tensor] |= access.writes == Writes::All;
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
fn waits(program: &Program) -> (Vec<Vec<usize>>, Order) {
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
                if access.writes != Writes::Nothing {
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
            if access.writes != Writes::Nothing {
                writer[access.tensor] = Some(op);
                readers[access.tensor].clear();
            }
        }
        for access in accesses {
            if access.writes == Writes::Nothing && writer[access.tensor] != Some(op) {
                readers[access.tensor].push(op);
            }
        }
    }
    (all_waits, order)
}

/// Whether every use of the tensor used by `first` is over before the one used by `next` is written.
fn over_before(order: &Order, first: &[usize], next: &[usize]) -> bool {
    // All other uses of a workspace tensor come after its first.
    first.iter().all(|&op| order.has(op, next[0]))
}

/// A place for each of `tensors`, listed with their sizes as they come into use, and the size of the
/// workspace. `count` is the number of tensors of any kind.
fn pack(
    count: usize,
    mut tensors: Vec<(usize, u64)>,
    over: impl Fn(usize, usize) -> bool,
) -> Result<(Vec<u64>, u64), PlanError> {
    let mut together: Vec<Vec<usize>> = vec![Vec::new(); count];
    for (i, &(a, _)) in tensors.iter().enumerate() {
        for &(b, _) in &tensors[..i] {
            if !over(a, b) && !over(b, a) {
                together[a].push(b);
                together[b].push(a);
            }
        }
    }
    // Neither order is always better: the largest first, or as they come into use.
    let in_order = place(count, &tensors, &together)?;
    tensors.sort_by_key(|&(_, bytes)| std::cmp::Reverse(bytes));
    let largest_first = place(count, &tensors, &together)?;
    Ok(if in_order.1 < largest_first.1 {
        in_order
    } else {
        largest_first
    })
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
        let mut taken: Vec<(u64, u64)> = together[tensor]
            .iter()
            .filter_map(|&other| sizes[other].map(|size| (offsets[other], offsets[other] + size)))
            .collect();
        taken.sort_unstable();
        let mut free = 0u64;
        let mut best: Option<(u64, u64)> = None;
        for (start, end) in taken {
            if start > free
                && start - free >= bytes
                && best.is_none_or(|(gap, _)| start - free < gap)
            {
                best = Some((start - free, free));
            }
            free = free.max(end);
        }
        let offset = best.map_or(free, |(_, offset)| offset);
        total = total.max(offset.checked_add(bytes).ok_or(PlanError::TooLarge)?);
        offsets[tensor] = offset;
        sizes[tensor] = Some(bytes);
    }
    Ok((offsets, total))
}
