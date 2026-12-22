use crate::order::Order;
use crate::{Access, Memory, Plan, Program, Writes, aligned};

/// What is wrong with a plan. Operations and tensors are named by their place in the program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Violation {
    /// The plan is not of this program: it lists other numbers of operations or tensors, or an
    /// operation names a tensor there is none of.
    Shape,
    /// `op` waits for an operation that is not before it in the program, or lists its waits out of order.
    WaitOrder { op: usize },
    /// `next` needs `first` to be over and does not wait for it.
    MissingWait { first: usize, next: usize },
    /// `next` waits for `first`, which it does not need.
    ExtraWait { first: usize, next: usize },
    /// `next` waits for `first`, which another of its waits implies.
    RedundantWait { first: usize, next: usize },
    /// A workspace tensor could shrink to more than its size.
    Least { tensor: usize },
    /// `op` reads a workspace tensor that not all of has surely been written.
    ReadBeforeWrite { op: usize, tensor: usize },
    /// A workspace tensor is not aligned, or not inside the workspace.
    Misplaced { tensor: usize },
    /// Two workspace tensors share bytes while both may be in use.
    Overlap { first: usize, second: usize },
    /// The bound names tensors that could share memory, is not their size, or is above the plan's.
    Bound,
}

impl std::fmt::Display for Violation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the plan does not fit its program: {self:?}")
    }
}

impl std::error::Error for Violation {}

/// Whether `plan` keeps every order `program` needs, adds none, waits for nothing twice, and never lets
/// two tensors in use at once share memory.
pub fn check(program: &Program, plan: &Plan) -> Result<(), Violation> {
    check_shape(program, plan)?;
    let kept = kept_order(plan)?;
    check_waits(program, plan, &kept)?;
    check_first_uses(program)?;
    let users = users(program);
    check_places(program, plan, &users)?;
    check_sharing(program, plan, &kept, &users)?;
    check_bound(program, plan, &kept, &users)
}

fn check_shape(program: &Program, plan: &Plan) -> Result<(), Violation> {
    let same_ops = plan.waits.len() == program.ops.len();
    if !same_ops || plan.offsets.len() != program.tensors.len() {
        return Err(Violation::Shape);
    }
    let mut op = 0usize;
    while op < program.ops.len() {
        let mut i = 0usize;
        while i < program.ops[op].len() {
            if program.ops[op][i].tensor >= program.tensors.len() {
                return Err(Violation::Shape);
            }
            i += 1;
        }
        op += 1;
    }
    Ok(())
}

/// The order the plan's waits keep.
fn kept_order(plan: &Plan) -> Result<Order, Violation> {
    let mut kept = Order::new(plan.waits.len());
    let mut op = 0usize;
    while op < plan.waits.len() {
        let waits = &plan.waits[op];
        let mut i = 0usize;
        while i < waits.len() {
            if waits[i] >= op || (i > 0 && waits[i - 1] >= waits[i]) {
                return Err(Violation::WaitOrder { op });
            }
            kept.put(waits[i], op);
            i += 1;
        }
        op += 1;
    }
    Ok(kept)
}

/// Whether two tensors have a byte in common, wherever a plan puts the workspace: a tensor and itself,
/// or two whose given addresses overlap.
fn same_bytes(tensors: &[Memory], a: usize, b: usize) -> bool {
    if a == b {
        return true;
    }
    match (tensors[a], tensors[b]) {
        (
            Memory::At {
                start: a,
                bytes: a_bytes,
            },
            Memory::At {
                start: b,
                bytes: b_bytes,
            },
        ) => {
            if a <= b {
                b_bytes > 0 && b - a < a_bytes
            } else {
                a_bytes > 0 && a - b < b_bytes
            }
        }
        _ => false,
    }
}

fn changes(access: Access) -> bool {
    !matches!(access.writes, Writes::Nothing)
}

/// Whether two operations must keep their order: they touch the same bytes and one of them writes.
fn conflict(tensors: &[Memory], first: &[Access], next: &[Access]) -> bool {
    let mut i = 0usize;
    while i < first.len() {
        let mut j = 0usize;
        while j < next.len() {
            let writes = changes(first[i]) || changes(next[j]);
            if writes && same_bytes(tensors, first[i].tensor, next[j].tensor) {
                return true;
            }
            j += 1;
        }
        i += 1;
    }
    false
}

/// The waits keep exactly the needed order, and each is needed for that.
fn check_waits(program: &Program, plan: &Plan, kept: &Order) -> Result<(), Violation> {
    let mut needed = Order::new(program.ops.len());
    let mut next = 0usize;
    while next < program.ops.len() {
        // Latest first: an operation already found to be before `next` needs no second look.
        let mut first = next;
        while first > 0 {
            first -= 1;
            if !needed.has(first, next)
                && conflict(&program.tensors, &program.ops[first], &program.ops[next])
            {
                needed.put(first, next);
            }
        }
        let mut first = 0usize;
        while first < next {
            if needed.has(first, next) && !kept.has(first, next) {
                return Err(Violation::MissingWait { first, next });
            }
            if kept.has(first, next) && !needed.has(first, next) {
                return Err(Violation::ExtraWait { first, next });
            }
            first += 1;
        }
        let waits = &plan.waits[next];
        let mut i = 0usize;
        while i < waits.len() {
            let mut j = i + 1;
            while j < waits.len() {
                if kept.has(waits[i], waits[j]) {
                    return Err(Violation::RedundantWait {
                        first: waits[i],
                        next,
                    });
                }
                j += 1;
            }
            i += 1;
        }
        next += 1;
    }
    Ok(())
}

/// The operations that touch each tensor, in program order.
fn users(program: &Program) -> Vec<Vec<usize>> {
    let mut found = vec![Vec::new(); program.tensors.len()];
    let mut op = 0usize;
    while op < program.ops.len() {
        let mut i = 0usize;
        while i < program.ops[op].len() {
            let access = program.ops[op][i];
            if access.reads || changes(access) {
                found[access.tensor].push(op);
            }
            i += 1;
        }
        op += 1;
    }
    found
}

/// All of a workspace tensor is written by the time an operation reads it.
fn check_first_uses(program: &Program) -> Result<(), Violation> {
    let mut written = vec![false; program.tensors.len()];
    let mut op = 0usize;
    while op < program.ops.len() {
        let mut i = 0usize;
        while i < program.ops[op].len() {
            let access = program.ops[op][i];
            let workspace = matches!(program.tensors[access.tensor], Memory::Workspace { .. });
            if workspace && access.reads && !written[access.tensor] {
                return Err(Violation::ReadBeforeWrite {
                    op,
                    tensor: access.tensor,
                });
            }
            i += 1;
        }
        let mut i = 0usize;
        while i < program.ops[op].len() {
            let access = program.ops[op][i];
            if matches!(access.writes, Writes::All) {
                written[access.tensor] = true;
            }
            i += 1;
        }
        op += 1;
    }
    Ok(())
}

/// Every workspace tensor in use is aligned and, rounded up to whole blocks, inside the workspace.
fn check_places(program: &Program, plan: &Plan, users: &[Vec<usize>]) -> Result<(), Violation> {
    let mut tensor = 0usize;
    while tensor < program.tensors.len() {
        if let Memory::Workspace { bytes, least } = program.tensors[tensor] {
            if least > bytes {
                return Err(Violation::Least { tensor });
            }
            let offset = plan.offsets[tensor];
            let end = match aligned(bytes) {
                Some(bytes) => offset.checked_add(bytes),
                None => None,
            };
            let inside = match end {
                Some(end) => end <= plan.bytes,
                None => false,
            };
            if !users[tensor].is_empty() && (!inside || aligned(offset) != Some(offset)) {
                return Err(Violation::Misplaced { tensor });
            }
        }
        tensor += 1;
    }
    Ok(())
}

/// Whether every one of `first` is before every one of `next`.
fn all_before(kept: &Order, first: &[usize], next: &[usize]) -> bool {
    let mut i = 0usize;
    while i < first.len() {
        let mut j = 0usize;
        while j < next.len() {
            if !kept.has(first[i], next[j]) {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

/// Workspace tensors that share a byte are never in use together: all uses of one are over before any
/// of the other starts.
fn check_sharing(
    program: &Program,
    plan: &Plan,
    kept: &Order,
    users: &[Vec<usize>],
) -> Result<(), Violation> {
    let mut second = 0usize;
    while second < program.tensors.len() {
        if let Memory::Workspace {
            bytes: second_bytes,
            ..
        } = program.tensors[second]
            && !users[second].is_empty()
        {
            let mut first = 0usize;
            while first < second {
                if let Memory::Workspace {
                    bytes: first_bytes, ..
                } = program.tensors[first]
                    && !users[first].is_empty()
                {
                    // `check_places` has shown that neither sum overflows.
                    let share = first_bytes > 0
                        && second_bytes > 0
                        && plan.offsets[first] < plan.offsets[second] + second_bytes
                        && plan.offsets[second] < plan.offsets[first] + first_bytes;
                    if share
                        && !all_before(kept, &users[first], &users[second])
                        && !all_before(kept, &users[second], &users[first])
                    {
                        return Err(Violation::Overlap { first, second });
                    }
                }
                first += 1;
            }
        }
        second += 1;
    }
    Ok(())
}

/// No two of the bound's tensors can share memory, it is the size of them all, and the plan is no smaller.
fn check_bound(
    program: &Program,
    plan: &Plan,
    kept: &Order,
    users: &[Vec<usize>],
) -> Result<(), Violation> {
    let tensors = &plan.bound.tensors;
    let mut bytes = 0u64;
    let mut i = 0usize;
    while i < tensors.len() {
        let tensor = tensors[i];
        // Each is listed once, and is in use.
        if tensor >= program.tensors.len()
            || users[tensor].is_empty()
            || (i > 0 && tensors[i - 1] >= tensor)
        {
            return Err(Violation::Bound);
        }
        let mut j = 0usize;
        while j < i {
            if all_before(kept, &users[tensors[j]], &users[tensor])
                || all_before(kept, &users[tensor], &users[tensors[j]])
            {
                return Err(Violation::Bound);
            }
            j += 1;
        }
        let least = match program.tensors[tensor] {
            Memory::Workspace { least, .. } => aligned(least),
            _ => None,
        };
        bytes = match least {
            Some(least) => match bytes.checked_add(least) {
                Some(sum) => sum,
                None => return Err(Violation::Bound),
            },
            None => return Err(Violation::Bound),
        };
        i += 1;
    }
    if plan.bound.bytes == bytes && bytes <= plan.bytes {
        Ok(())
    } else {
        Err(Violation::Bound)
    }
}
