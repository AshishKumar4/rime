//! Plans of small random programs, against every order the plan allows and every byte it touches.

use std::collections::BTreeSet;

use rime_graph::{ALIGN, Access, Memory, Plan, PlanError, Program, Violation, Writes, check, plan};

/// SplitMix64.
struct Random(u64);

impl Random {
    fn below(&mut self, limit: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % limit as u64) as usize
    }
}

/// Up to six operations over up to seven tensors: given addresses that may overlap, outside tensors,
/// and workspace of up to three blocks. No operation reads workspace before one has written all of it.
fn program(random: &mut Random) -> Program {
    let tensors: Vec<Memory> = (0..1 + random.below(7))
        .map(|_| match random.below(6) {
            0 => {
                let (start, bytes) = (random.below(6) as u64, random.below(4) as u64);
                Memory::At { start, bytes }
            }
            1 => Memory::Elsewhere,
            _ => {
                let bytes = (random.below(4) as u64 * ALIGN).saturating_sub(random.below(3) as u64);
                Memory::Workspace {
                    bytes,
                    least: bytes,
                }
            }
        })
        .collect();
    let mut written = vec![false; tensors.len()];
    let ops = (0..1 + random.below(6))
        .map(|_| {
            let mut touched = BTreeSet::new();
            for _ in 0..1 + random.below(3) {
                touched.insert(random.below(tensors.len()));
            }
            let accesses: Vec<Access> = touched
                .into_iter()
                .map(|tensor| {
                    let readable =
                        written[tensor] || !matches!(tensors[tensor], Memory::Workspace { .. });
                    let writes = match random.below(4) {
                        0 | 1 if readable => Writes::Nothing,
                        2 => Writes::Some,
                        _ => Writes::All,
                    };
                    let reads = readable && (writes == Writes::Nothing || random.below(2) == 0);
                    Access {
                        tensor,
                        reads,
                        writes,
                    }
                })
                .collect();
            for access in &accesses {
                written[access.tensor] |= access.writes == Writes::All;
            }
            accesses
        })
        .collect();
    Program { tensors, ops }
}

/// A piece of memory: a byte of the given addresses, an outside tensor, or a block of the workspace,
/// which is shared in whole blocks only.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Piece {
    At(u64),
    Outside(usize),
    Workspace(u64),
}

fn pieces_of(program: &Program, plan: &Plan, tensor: usize) -> Vec<Piece> {
    match program.tensors[tensor] {
        Memory::At { start, bytes } => (start..start + bytes).map(Piece::At).collect(),
        Memory::Elsewhere => vec![Piece::Outside(tensor)],
        Memory::Workspace { bytes, .. } => {
            let start = plan.offsets[tensor] / ALIGN;
            (start..start + bytes.div_ceil(ALIGN))
                .map(Piece::Workspace)
                .collect()
        }
    }
}

/// `before[i][j]`: operation `i` must come before `j`, by the bytes they name and by transitivity.
fn needed(program: &Program) -> Vec<Vec<bool>> {
    let ops = program.ops.len();
    // Tensors keep apart here unless their given addresses meet, whatever the plan does.
    let named = |tensor: usize| -> BTreeSet<(usize, u64)> {
        match program.tensors[tensor] {
            Memory::At { start, bytes } => {
                (start..start + bytes).map(|b| (usize::MAX, b)).collect()
            }
            _ => BTreeSet::from([(tensor, 0)]),
        }
    };
    let meet = |a: &Access, b: &Access| {
        // A tensor of no bytes still conflicts with itself: it can stand for something else.
        (a.writes != Writes::Nothing || b.writes != Writes::Nothing)
            && (a.tensor == b.tensor || !named(a.tensor).is_disjoint(&named(b.tensor)))
    };
    let mut before = vec![vec![false; ops]; ops];
    for j in 0..ops {
        for i in 0..j {
            before[i][j] = program.ops[i]
                .iter()
                .any(|a| program.ops[j].iter().any(|b| meet(a, b)));
        }
    }
    for k in 0..ops {
        for i in 0..ops {
            for j in 0..ops {
                before[i][j] |= before[i][k] && before[k][j];
            }
        }
    }
    before
}

/// Runs `program` in `order` and returns what each read saw: which operation last wrote each byte.
fn seen(
    program: &Program,
    plan: &Plan,
    order: &[usize],
) -> Vec<(usize, usize, Vec<Option<usize>>)> {
    let mut memory = std::collections::BTreeMap::new();
    let mut reads = Vec::new();
    for &op in order {
        for access in program.ops[op].iter().filter(|access| access.reads) {
            let pieces = pieces_of(program, plan, access.tensor);
            let found = pieces
                .iter()
                .map(|piece| memory.get(piece).copied())
                .collect();
            reads.push((op, access.tensor, found));
        }
        for access in &program.ops[op] {
            for (i, piece) in pieces_of(program, plan, access.tensor)
                .into_iter()
                .enumerate()
            {
                let writes = match access.writes {
                    Writes::Nothing => false,
                    // Now all, now every other piece, now none.
                    Writes::Some => match (op + access.tensor) % 3 {
                        0 => true,
                        1 => i % 2 == 0,
                        _ => false,
                    },
                    Writes::All => true,
                };
                if writes {
                    memory.insert(piece, op);
                }
            }
        }
    }
    reads.sort();
    reads
}

/// Calls `visit` with every order of the operations that respects the plan's waits.
fn every_order(plan: &Plan, order: &mut Vec<usize>, visit: &mut impl FnMut(&[usize])) {
    if order.len() == plan.waits.len() {
        return visit(order);
    }
    for op in 0..plan.waits.len() {
        if !order.contains(&op) && plan.waits[op].iter().all(|first| order.contains(first)) {
            order.push(op);
            every_order(plan, order, visit);
            order.pop();
        }
    }
}

/// What each read would see if every tensor had memory of its own and the operations ran one at a time.
fn intended(program: &Program) -> Vec<(usize, usize, Vec<Option<usize>>)> {
    let mut end = 0u64;
    let mut offsets = Vec::new();
    for memory in &program.tensors {
        offsets.push(end);
        if let Memory::Workspace { bytes, .. } = memory {
            end += bytes.next_multiple_of(ALIGN);
        }
    }
    let apart = Plan {
        offsets,
        ..plan(program).unwrap()
    };
    seen(program, &apart, &(0..program.ops.len()).collect::<Vec<_>>())
}

#[test]
fn every_order_a_plan_allows_reads_what_the_program_means() {
    let mut random = Random(1);
    let (mut concurrent, mut shared) = (0, 0);
    for case in 0..4000 {
        let program = program(&mut random);
        let plan = plan(&program).unwrap();
        assert_eq!(
            check(&program, &plan),
            Ok(()),
            "case {case}: {program:?} {plan:?}"
        );

        let expected = intended(&program);
        let mut orders = 0;
        every_order(&plan, &mut Vec::new(), &mut |order| {
            orders += 1;
            assert_eq!(
                seen(&program, &plan, order),
                expected,
                "case {case}: {order:?} {program:?} {plan:?}"
            );
        });
        concurrent += usize::from(orders > 1);
        let apart: u64 = (program.tensors.iter().enumerate())
            .filter(|(tensor, _)| {
                program
                    .ops
                    .iter()
                    .flatten()
                    .any(|access| access.tensor == *tensor)
            })
            .map(|(_, memory)| match memory {
                Memory::Workspace { bytes, .. } => bytes.next_multiple_of(ALIGN),
                _ => 0,
            })
            .sum();
        shared += usize::from(plan.bytes < apart);
    }
    // The programs are ones where it matters.
    assert!(concurrent > 1000 && shared > 100, "{concurrent} {shared}");
}

#[test]
fn a_plan_waits_for_exactly_what_the_bytes_need_and_nothing_twice() {
    let mut random = Random(2);
    for case in 0..4000 {
        let program = program(&mut random);
        let plan = plan(&program).unwrap();
        let before = needed(&program);
        for next in 0..program.ops.len() {
            // The needed operations with no other needed one between.
            let fewest: Vec<usize> = (0..next)
                .filter(|&first| before[first][next])
                .filter(|&first| !(first..next).any(|k| before[first][k] && before[k][next]))
                .collect();
            assert_eq!(
                plan.waits[next], fewest,
                "case {case}: operation {next} of {program:?}"
            );
        }
    }
}

/// The least workspace of any placement that adds no wait, found by trying them all. Some placement of
/// the least size has every tensor at 0 or where another ends, so those are the only places to try.
fn least_workspace(program: &Program) -> u64 {
    let before = needed(program);
    let blocks: Vec<(u64, Vec<usize>)> = (program.tensors.iter().enumerate())
        .filter_map(|(tensor, memory)| {
            let uses = |op: &usize| {
                program.ops[*op]
                    .iter()
                    .any(|access| access.tensor == tensor)
            };
            let users: Vec<usize> = (0..program.ops.len()).filter(uses).collect();
            match memory {
                Memory::Workspace { bytes, .. } if *bytes > 0 && !users.is_empty() => {
                    Some((bytes.next_multiple_of(ALIGN), users))
                }
                _ => None,
            }
        })
        .collect();
    let over = |a: &[usize], b: &[usize]| a.iter().all(|&i| b.iter().all(|&j| before[i][j]));
    fn place(
        blocks: &[(u64, Vec<usize>)],
        over: &dyn Fn(&[usize], &[usize]) -> bool,
        placed: &mut Vec<(u64, usize)>,
        best: &mut u64,
    ) {
        let size = placed
            .iter()
            .map(|&(start, i)| start + blocks[i].0)
            .max()
            .unwrap_or(0);
        if size >= *best {
            return;
        }
        if placed.len() == blocks.len() {
            *best = size;
            return;
        }
        for next in 0..blocks.len() {
            if placed.iter().any(|&(_, i)| i == next) {
                continue;
            }
            let ends = placed.iter().map(|&(start, i)| start + blocks[i].0);
            for start in std::iter::once(0).chain(ends).collect::<BTreeSet<_>>() {
                let end = start + blocks[next].0;
                let clear = placed.iter().all(|&(other, i)| {
                    let apart = end <= other || other + blocks[i].0 <= start;
                    apart
                        || over(&blocks[i].1, &blocks[next].1)
                        || over(&blocks[next].1, &blocks[i].1)
                });
                if clear {
                    placed.push((start, next));
                    place(blocks, over, placed, best);
                    placed.pop();
                }
            }
        }
    }
    let mut best = 1 + blocks.iter().map(|(bytes, _)| bytes).sum::<u64>();
    place(&blocks, &over, &mut Vec::new(), &mut best);
    best
}

/// The size of the largest set of workspace tensors no two of which are used one after the other, by
/// trying every set.
fn heaviest_together(program: &Program) -> u64 {
    let before = needed(program);
    let users: Vec<Vec<usize>> = (0..program.tensors.len())
        .map(|tensor| {
            let uses = |op: &usize| {
                program.ops[*op]
                    .iter()
                    .any(|access| access.tensor == tensor)
            };
            (0..program.ops.len()).filter(uses).collect()
        })
        .collect();
    let over = |a: usize, b: usize| {
        users[a]
            .iter()
            .all(|&i| users[b].iter().all(|&j| before[i][j]))
    };
    (0u32..1 << program.tensors.len())
        .map(|set| {
            (0..program.tensors.len())
                .filter(|t| (set >> t) & 1 == 1)
                .collect::<Vec<_>>()
        })
        .filter(|set| {
            set.iter()
                .all(|&a| set.iter().all(|&b| a == b || !over(a, b)))
        })
        .map(|set| {
            let size = |&t: &usize| match program.tensors[t] {
                Memory::Workspace { bytes, .. } if !users[t].is_empty() => {
                    bytes.next_multiple_of(ALIGN)
                }
                _ => 0,
            };
            set.iter().map(size).sum()
        })
        .max()
        .unwrap()
}

#[test]
fn no_workspace_is_below_the_bound() {
    let mut random = Random(3);
    let (mut at_bound, mut cases) = (0, 0);
    while cases < 400 {
        let program = program(&mut random);
        let plan = plan(&program).unwrap();
        if plan.bytes == 0 {
            continue;
        }
        cases += 1;
        let least = least_workspace(&program);
        assert!(
            plan.bound.bytes <= least && least <= plan.bytes,
            "{least} {program:?} {plan:?}"
        );
        assert_eq!(
            plan.bound.bytes,
            heaviest_together(&program),
            "{program:?} {plan:?}"
        );
        at_bound += usize::from(plan.bytes == plan.bound.bytes);
    }
    // A plan at its bound is known to be the smallest. Most are.
    assert!(at_bound > 350, "{at_bound} of {cases}");
}

#[test]
fn the_checker_finds_each_way_a_plan_can_be_wrong() {
    let workspace = |bytes| Memory::Workspace {
        bytes,
        least: bytes,
    };
    let access = |tensor, reads, writes: bool| Access {
        tensor,
        reads,
        writes: if writes { Writes::All } else { Writes::Nothing },
    };
    // x -> a -> {b, c} -> y, with an operation apart from them all.
    let program = Program {
        tensors: vec![
            Memory::At {
                start: 0,
                bytes: 64,
            },
            workspace(512),
            workspace(256),
            workspace(256),
            Memory::At {
                start: 64,
                bytes: 64,
            },
            Memory::Elsewhere,
        ],
        ops: vec![
            vec![access(0, true, false), access(1, false, true)],
            vec![access(1, true, false), access(2, false, true)],
            vec![access(1, true, false), access(3, false, true)],
            vec![
                access(2, true, false),
                access(3, true, false),
                access(4, false, true),
            ],
            vec![access(5, true, true)],
        ],
    };
    let good = plan(&program).unwrap();
    assert_eq!(good.waits, [vec![], vec![0], vec![0], vec![1, 2], vec![]]);
    assert_eq!((good.bytes, good.bound.bytes), (1024, 1024));
    assert_eq!(check(&program, &good), Ok(()));

    let wrong = |change: &dyn Fn(&mut Plan)| {
        let mut plan = good.clone();
        change(&mut plan);
        check(&program, &plan).unwrap_err()
    };
    use Violation::*;
    assert_eq!(
        wrong(&|plan| plan.waits[2].clear()),
        MissingWait { first: 0, next: 2 }
    );
    assert_eq!(
        wrong(&|plan| plan.waits[2] = vec![0, 1]),
        ExtraWait { first: 1, next: 2 }
    );
    assert_eq!(
        wrong(&|plan| plan.waits[4] = vec![3]),
        ExtraWait { first: 0, next: 4 }
    );
    assert_eq!(
        wrong(&|plan| plan.waits[3] = vec![0, 1, 2]),
        RedundantWait { first: 0, next: 3 }
    );
    assert_eq!(
        wrong(&|plan| plan.waits[3] = vec![2, 1]),
        WaitOrder { op: 3 }
    );
    assert_eq!(wrong(&|plan| plan.waits[0] = vec![0]), WaitOrder { op: 0 });
    assert_eq!(
        wrong(&|plan| plan.offsets[3] = plan.offsets[2]),
        Overlap {
            first: 2,
            second: 3
        }
    );
    assert_eq!(wrong(&|plan| plan.offsets[2] += 1), Misplaced { tensor: 2 });
    assert_eq!(
        wrong(&|plan| plan.offsets[2] = plan.bytes),
        Misplaced { tensor: 2 }
    );
    assert_eq!(good.bound.tensors, [1, 2, 3]);
    assert_eq!(wrong(&|plan| plan.bound.bytes = 512), Bound);
    assert_eq!(wrong(&|plan| plan.bound.tensors = vec![1, 2]), Bound);
    assert_eq!(wrong(&|plan| plan.bound.tensors = vec![1, 1, 1]), Bound);
    // Two tensors one after the other do not add up.
    let chain = Program {
        tensors: vec![workspace(256), workspace(256), workspace(256)],
        ops: vec![
            vec![access(0, false, true)],
            vec![access(0, true, false), access(1, false, true)],
            vec![access(1, true, false), access(2, false, true)],
        ],
    };
    let mut plan_of_chain = plan(&chain).unwrap();
    assert_eq!((plan_of_chain.bytes, plan_of_chain.bound.bytes), (512, 512));
    plan_of_chain.bound = rime_graph::Bound {
        tensors: vec![0, 2],
        bytes: 512,
    };
    assert_eq!(check(&chain, &plan_of_chain), Err(Bound));
    assert_eq!(wrong(&|plan| plan.waits.truncate(4)), Shape);

    let mut unwritten = program.clone();
    unwritten.ops[0][1].reads = true;
    assert_eq!(
        check(&unwritten, &good),
        Err(ReadBeforeWrite { op: 0, tensor: 1 })
    );
    assert_eq!(
        plan(&unwritten),
        Err(PlanError::ReadBeforeWrite { op: 0, tensor: 1 })
    );
    // Some of it is not enough to read it all.
    let mut partly = program.clone();
    partly.ops[0][1].writes = Writes::Some;
    assert_eq!(
        check(&partly, &good),
        Err(ReadBeforeWrite { op: 1, tensor: 1 })
    );
    assert_eq!(
        plan(&partly),
        Err(PlanError::ReadBeforeWrite { op: 1, tensor: 1 })
    );

    // Four bytes take a whole block, and cannot shrink to more.
    let mut small = Program {
        tensors: vec![workspace(4)],
        ops: vec![vec![access(0, false, true)]],
    };
    let mut plan_of_small = plan(&small).unwrap();
    assert_eq!(
        (plan_of_small.bytes, plan_of_small.bound.bytes),
        (ALIGN, ALIGN)
    );
    small.tensors[0] = Memory::Workspace {
        bytes: 4,
        least: 512,
    };
    assert_eq!(check(&small, &plan_of_small), Err(Least { tensor: 0 }));
    assert_eq!(plan(&small), Err(PlanError::Least { tensor: 0 }));
    small.tensors[0] = workspace(4);
    plan_of_small.bytes = 4;
    plan_of_small.bound = rime_graph::Bound {
        tensors: Vec::new(),
        bytes: 0,
    };
    assert_eq!(check(&small, &plan_of_small), Err(Misplaced { tensor: 0 }));
}

/// A program the size of a large step: blocks of a few branches that join, each reading weights.
#[test]
fn a_large_step_is_planned_and_checked() {
    const BLOCKS: usize = 400;
    let mut program = Program {
        tensors: vec![Memory::At {
            start: 0,
            bytes: 4096,
        }],
        ops: Vec::new(),
    };
    let mut last = 0;
    for block in 0..BLOCKS {
        let mut joined = Vec::new();
        for branch in 0..4 {
            let weight = program.tensors.len();
            program.tensors.push(Memory::At {
                start: (1 + weight as u64) << 20,
                bytes: 1 << 20,
            });
            let bytes = (1 + (block * 7 + branch * 5) % 11) as u64 * 4096;
            program.tensors.push(Memory::Workspace {
                bytes,
                least: bytes,
            });
            let read = |tensor| Access {
                tensor,
                reads: true,
                writes: Writes::Nothing,
            };
            let write = |tensor| Access {
                tensor,
                reads: false,
                writes: Writes::All,
            };
            program
                .ops
                .push(vec![read(last), read(weight), write(weight + 1)]);
            joined.push(read(weight + 1));
        }
        last = program.tensors.len();
        program.tensors.push(Memory::Workspace {
            bytes: 8192,
            least: 8192,
        });
        joined.push(Access {
            tensor: last,
            reads: false,
            writes: Writes::All,
        });
        program.ops.push(joined);
    }
    let plan = plan(&program).unwrap();
    assert_eq!(check(&program, &plan), Ok(()));
    assert_eq!(
        plan.waits.iter().map(Vec::len).sum::<usize>(),
        4 * (2 * BLOCKS - 1)
    );
    assert_eq!(plan.bytes, plan.bound.bytes);
}
