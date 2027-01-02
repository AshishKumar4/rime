use crate::order::Order;
use crate::{ALIGN, Access, Memory, Plan, Program, aligned};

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
    /// The workspace is not a whole number of blocks.
    Size,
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
pub fn check_in(program: &Program, plan: &Plan, arena: crate::Arena) -> Result<(), Violation> {
    check_aligned(program, plan, arena.alignment.get())
}

pub fn check(program: &Program, plan: &Plan) -> Result<(), Violation> {
    check_aligned(program, plan, ALIGN)
}

fn check_aligned(program: &Program, plan: &Plan, alignment: u64) -> Result<(), Violation> {
    check_shape(program, plan)?;
    let kept = kept_order(plan)?;
    check_waits(program, plan, &kept)?;
    check_first_uses(program)?;
    let users = users(program);
    check_places(program, plan, &users, alignment)?;
    check_sharing(program, plan, &kept, &users)?;
    check_bound(program, plan, &kept, &users, alignment)
}

fn check_shape(program: &Program, plan: &Plan) -> Result<(), Violation> {
    let same_ops = plan.waits.len() == program.ops.len();
    if !same_ops || plan.offsets.len() != program.tensors.len() {
        return Err(Violation::Shape);
    }
    let mut op = 0usize;
    while op < program.ops.len() {
        if !names_tensors(&program.ops[op], program.tensors.len()) {
            return Err(Violation::Shape);
        }
        op += 1;
    }
    Ok(())
}

/// Whether every access is to one of `tensors` tensors.
fn names_tensors(accesses: &[Access], tensors: usize) -> bool {
    let mut i = 0usize;
    while i < accesses.len() {
        if accesses[i].tensor >= tensors {
            return false;
        }
        i += 1;
    }
    true
}

/// The order the plan's waits keep.
fn kept_order(plan: &Plan) -> Result<Order, Violation> {
    let mut kept = Order::new(plan.waits.len());
    let mut op = 0usize;
    while op < plan.waits.len() {
        if !keep(&mut kept, &plan.waits[op], op) {
            return Err(Violation::WaitOrder { op });
        }
        op += 1;
    }
    Ok(kept)
}

/// Puts what `op` waits for before it, or returns false: the waits are out of order or not before `op`.
fn keep(kept: &mut Order, waits: &[usize], op: usize) -> bool {
    let mut i = 0usize;
    while i < waits.len() {
        if waits[i] >= op || !rising(waits, i) {
            return false;
        }
        kept.put(waits[i], op);
        i += 1;
    }
    true
}

/// Whether the `i`th of `list` is above the one before it.
fn rising(list: &[usize], i: usize) -> bool {
    i == 0 || list[i - 1] < list[i]
}

/// Whether two intervals share a byte. No end address needs to be representable, and an
/// empty interval shares nothing, including when its start falls inside the other.
pub fn overlap(a: u64, a_bytes: u64, b: u64, b_bytes: u64) -> bool {
    if a <= b {
        b_bytes > 0 && b - a < a_bytes
    } else {
        a_bytes > 0 && a - b < b_bytes
    }
}

/// Whether two tensors have a byte in common, wherever a plan puts the workspace: a tensor and itself,
/// or two whose given addresses overlap.
pub(crate) fn same_bytes(tensors: &[Memory], a: usize, b: usize) -> bool {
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
        ) => overlap(a, a_bytes, b, b_bytes),
        _ => false,
    }
}

/// Whether two operations must keep their order: they touch the same bytes and one of them writes.
fn conflict(tensors: &[Memory], first: &[Access], next: &[Access]) -> bool {
    let mut i = 0usize;
    while i < first.len() {
        if conflicts_with(tensors, first[i], next) {
            return true;
        }
        i += 1;
    }
    false
}

/// Whether `access` touches the same bytes as one of `others`, and one of the two writes.
fn conflicts_with(tensors: &[Memory], access: Access, others: &[Access]) -> bool {
    let mut j = 0usize;
    while j < others.len() {
        let writes = access.writes() || others[j].writes();
        if writes && same_bytes(tensors, access.tensor, others[j].tensor) {
            return true;
        }
        j += 1;
    }
    false
}

/// The waits keep exactly the needed order, and each is needed for that.
fn check_waits(program: &Program, plan: &Plan, kept: &Order) -> Result<(), Violation> {
    let mut needed = Order::new(program.ops.len());
    let mut next = 0usize;
    while next < program.ops.len() {
        need(&mut needed, program, next);
        same_before(&needed, kept, next)?;
        each_needed(kept, &plan.waits[next], next)?;
        next += 1;
    }
    Ok(())
}

/// Puts before `next` what must be, the orders of the operations before it being there already.
fn need(needed: &mut Order, program: &Program, next: usize) {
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
}

/// The waits put before `next` what must be there and nothing else.
fn same_before(needed: &Order, kept: &Order, next: usize) -> Result<(), Violation> {
    let mut first = 0usize;
    while first < next {
        match (needed.has(first, next), kept.has(first, next)) {
            (true, false) => return Err(Violation::MissingWait { first, next }),
            (false, true) => return Err(Violation::ExtraWait { first, next }),
            _ => {}
        }
        first += 1;
    }
    Ok(())
}

/// None of `next`'s waits is before another of them.
fn each_needed(kept: &Order, waits: &[usize], next: usize) -> Result<(), Violation> {
    let mut i = 0usize;
    while i < waits.len() {
        if before_later(kept, waits, i) {
            return Err(Violation::RedundantWait {
                first: waits[i],
                next,
            });
        }
        i += 1;
    }
    Ok(())
}

/// Whether the wait at `i` is before a later one in the list, as it would be to be before any other.
fn before_later(kept: &Order, waits: &[usize], i: usize) -> bool {
    let mut j = i + 1;
    while j < waits.len() {
        if kept.has(waits[i], waits[j]) {
            return true;
        }
        j += 1;
    }
    false
}

/// The operations that touch each tensor, in program order.
fn users(program: &Program) -> Vec<Vec<usize>> {
    let mut found = vec![Vec::new(); program.tensors.len()];
    let mut op = 0usize;
    while op < program.ops.len() {
        let mut i = 0usize;
        while i < program.ops[op].len() {
            found[program.ops[op][i].tensor].push(op);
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
        reads_written(program, &written, op)?;
        write(&mut written, &program.ops[op]);
        op += 1;
    }
    Ok(())
}

/// `op` reads no workspace tensor that is not among the `written`.
fn reads_written(program: &Program, written: &[bool], op: usize) -> Result<(), Violation> {
    let accesses = &program.ops[op];
    let mut i = 0usize;
    while i < accesses.len() {
        let access = accesses[i];
        let workspace = matches!(program.tensors[access.tensor], Memory::Workspace { .. });
        if workspace && access.reads() && !written[access.tensor] {
            return Err(Violation::ReadBeforeWrite {
                op,
                tensor: access.tensor,
            });
        }
        i += 1;
    }
    Ok(())
}

/// Adds the tensors `accesses` write all of to the `written`.
fn write(written: &mut [bool], accesses: &[Access]) {
    let mut i = 0usize;
    while i < accesses.len() {
        if accesses[i].writes_all() {
            written[accesses[i].tensor] = true;
        }
        i += 1;
    }
}

/// The workspace is whole blocks, and each workspace tensor in use starts at one and ends inside it.
fn check_places(program: &Program, plan: &Plan, users: &[Vec<usize>], alignment: u64) -> Result<(), Violation> {
    if !plan.bytes.is_multiple_of(alignment) {
        return Err(Violation::Size);
    }
    let mut tensor = 0usize;
    while tensor < program.tensors.len() {
        if let Memory::Workspace { bytes, least } = program.tensors[tensor] {
            if least > bytes {
                return Err(Violation::Least { tensor });
            }
            let offset = plan.offsets[tensor];
            let inside = match offset.checked_add(bytes) {
                Some(end) => end <= plan.bytes,
                None => false,
            };
            if !users[tensor].is_empty() && (!inside || !offset.is_multiple_of(alignment)) {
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
        if !before_all(kept, first[i], next) {
            return false;
        }
        i += 1;
    }
    true
}

fn before_all(kept: &Order, first: usize, next: &[usize]) -> bool {
    let mut j = 0usize;
    while j < next.len() {
        if !kept.has(first, next[j]) {
            return false;
        }
        j += 1;
    }
    true
}

/// Whether all uses of one tensor are over before any of the other starts, either way round.
fn apart_in_time(kept: &Order, first: &[usize], second: &[usize]) -> bool {
    all_before(kept, first, second) || all_before(kept, second, first)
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
        shares_apart(program, plan, kept, users, second)?;
        second += 1;
    }
    Ok(())
}

/// Whether `tensor` is workspace that some operation uses.
fn in_workspace(program: &Program, users: &[Vec<usize>], tensor: usize) -> bool {
    !users[tensor].is_empty() && matches!(program.tensors[tensor], Memory::Workspace { .. })
}

/// `second` and each workspace tensor before it that it shares a byte with are apart in time.
fn shares_apart(
    program: &Program,
    plan: &Plan,
    kept: &Order,
    users: &[Vec<usize>],
    second: usize,
) -> Result<(), Violation> {
    // A step can touch many tensors and have little workspace: the others are not compared.
    if !in_workspace(program, users, second) {
        return Ok(());
    }
    let mut first = 0usize;
    while first < second {
        if share(program, plan, users, first, second)
            && !apart_in_time(kept, &users[first], &users[second])
        {
            return Err(Violation::Overlap { first, second });
        }
        first += 1;
    }
    Ok(())
}

/// Whether two tensors are workspace in use with a byte in common.
fn share(program: &Program, plan: &Plan, users: &[Vec<usize>], a: usize, b: usize) -> bool {
    if users[a].is_empty() || users[b].is_empty() {
        return false;
    }
    match (program.tensors[a], program.tensors[b]) {
        (
            Memory::Workspace { bytes: a_bytes, .. },
            Memory::Workspace { bytes: b_bytes, .. },
        ) => overlap(plan.offsets[a], a_bytes, plan.offsets[b], b_bytes),
        _ => false,
    }
}

/// No two of the bound's tensors can share memory, it is the size of them all, and the plan is no smaller.
fn check_bound(
    program: &Program,
    plan: &Plan,
    kept: &Order,
    users: &[Vec<usize>],
    alignment: u64,
) -> Result<(), Violation> {
    let tensors = &plan.bound.tensors;
    let mut bytes = 0u64;
    let mut i = 0usize;
    while i < tensors.len() {
        if !held_together(kept, users, tensors, i) {
            return Err(Violation::Bound);
        }
        let least = match program.tensors[tensors[i]] {
            Memory::Workspace { least, .. } => aligned(least, alignment),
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

/// Whether the `i`th of `tensors` is in use, listed after those before it, and apart in time from none.
fn held_together(kept: &Order, users: &[Vec<usize>], tensors: &[usize], i: usize) -> bool {
    let tensor = tensors[i];
    if tensor >= users.len() || users[tensor].is_empty() || !rising(tensors, i) {
        return false;
    }
    let mut j = 0usize;
    while j < i {
        if apart_in_time(kept, &users[tensors[j]], &users[tensor]) {
            return false;
        }
        j += 1;
    }
    true
}
