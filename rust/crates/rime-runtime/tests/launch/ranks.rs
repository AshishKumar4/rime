//! Steps that ranks run together. Each rank is a thread with a device of its own, and NCCL is the stand-in's
//! (`stand_in_nccl.h`), which moves and reduces the bytes but only once every rank has come.

use rime_graph::Disagreement::Stuck;
use rime_runtime::{Collective, Communicator, CommunicatorId, Index, Ragged, Reduction};

use super::*;
use crate::common::ranks::{Rank, on_ranks};

const SUM: Collective = Collective::AllReduce(Reduction::Sum);
const MAX: Collective = Collective::AllReduce(Reduction::Max);

/// What the real NCCL could hang on or crash of.
fn assert_sound(driver: &mut Driver) {
    driver.assert_no_misuse();
    let faults = [
        "overlapping-collectives",
        "mismatched-collective",
        "communicator-destroyed-early",
        "window-leaked",
        "stuck",
        "out-of-bounds",
        "wrong-post",
        "used-after-error",
        "put-off",
        "destroy-moved-graph",
    ];
    for fault in faults {
        assert_eq!(driver.position(fault), None, "{:#?}", driver.seen);
    }
}

/// The communicators made since the test began, by their handles. Those of other tests may go at any time.
fn communicators(driver: &mut Driver) -> Vec<String> {
    let made = |line: &String| line.strip_prefix("create-communicator ").map(str::to_owned);
    driver.journal().iter().filter_map(made).collect()
}

/// NCCL is given what it reduces once, so each argument goes there and back.
#[test]
fn ranks_reduce_other_arguments_each_time() {
    let mut driver = Driver::take();
    on_ranks(2, |mut rank| {
        let own = rank.number as u32;
        let world = rank.world();
        let mut step = Step::new();
        let [given, sum] = [(); 2].map(|()| step.argument(BufferDType::U32, &[2]).unwrap());
        let refused = step.collective(&world, SUM, &[(given, sum)]);
        assert!(matches!(refused, Err(RuntimeError::ArgumentIn(_))));
        let within = step.workspace(BufferDType::U32, &[2]).unwrap();
        step.copy(given, within).unwrap();
        step.collective(&world, SUM, &[(within, within)]).unwrap();
        step.copy(within, sum).unwrap();
        let mut graph = rank.compile(step).unwrap();
        for turn in 1..4 {
            let given = rank.words(&[turn, 10 * own]);
            let sum = rank.words(&[0; 2]);
            rank.stream
                .replay_with(&mut graph, &[&given, &sum], None)
                .unwrap();
            assert_eq!(rank.read(&sum), [2 * turn, 10]);
        }
    });
    assert_sound(&mut driver);
}

/// A graph using unequal offsets must not register. The next graph
/// registers once per rank. Retaining it on only one rank must not
/// send just its peer into the collective registration call.
#[test]
fn symmetric_windows_follow_collective_offsets_across_graphs() {
    let mut driver = Driver::take();
    on_ranks(2, |mut rank| {
        rank.gpu.share_workspace().unwrap();
        let world = rank.world();
        let mut graphs = Vec::new();
        for offset in [rank.number, 1, 0] {
            let mut step = Step::new();
            let given = step.argument(BufferDType::U32, &[2]).unwrap();
            let got = step.argument(BufferDType::U32, &[2]).unwrap();
            let buffer = step.workspace(BufferDType::U32, &[rime_graph::ALIGN / 4 + 2]).unwrap();
            let slice = step.within(buffer, offset as u64 * rime_graph::ALIGN, BufferDType::U32, &[2]).unwrap();
            step.zero(buffer).unwrap();
            step.copy(given, slice).unwrap();
            step.collective(&world, SUM, &[(slice, slice)]).unwrap();
            step.collective(&world, MAX, &[(slice, slice)]).unwrap();
            step.copy(slice, got).unwrap();
            graphs.push(rank.compile(step).unwrap());
        }
        for turn in 1..=6 {
            let given = rank.words(&[turn, rank.number as u32]);
            let got = rank.words(&[0, 0]);
            let graph = &mut graphs[turn as usize % 3];
            rank.stream.replay_with(graph, &[&given, &got], None).unwrap();
            assert_eq!(rank.read(&got), [2 * turn, 1]);
        }
        rank.stream.release_finished().unwrap();
        if rank.number == 1 { graphs.clear(); }
        rank.meet();
        let mut step = Step::new();
        let kept = rank.words(&[1]);
        let output = step.tensor(&kept);
        let buffer = step.workspace(BufferDType::U32, &[1]).unwrap();
        step.copy(output, buffer).unwrap();
        step.collective(&world, SUM, &[(buffer, buffer)]).unwrap();
        step.copy(buffer, output).unwrap();
        let mut last = rank.compile(step).unwrap();
        rank.replay(&mut last);
        assert_eq!(rank.read(&kept), [2]);
    });
    let journal = driver.journal();
    let windows = |prefix: &str| journal.iter().filter(|line| line.starts_with(prefix)).count();
    assert_eq!(windows("register-window "), 2);
    assert_eq!(windows("deregister-window "), 2);
    assert_sound(&mut driver);
}

/// Rank 2 can reach the second sum before rank 0 reaches the first.
/// Rank 1 takes part in both. Neither transfer can wait for an unrelated
/// rank, and the two arrivals of rank 1 must never substitute for each other.
#[test]
fn callbacks_between_overlapping_collectives() {
    use rime_runtime::Rendezvous;
    use std::sync::Barrier;

    struct Delay<'a>(usize, &'a Barrier);
    impl Host for Delay<'_> {
        fn send(&self, channel: i64, _: &[u8]) -> Result<(), String> {
            if matches!((self.0, channel), (0, 1) | (2, 2)) { self.1.wait(); }
            Ok(())
        }
        fn receive(&self, _: i64, _: &mut [u8]) -> Result<(), String> { unreachable!() }
    }

    let mut driver = Driver::take();
    let mut ranks = on_ranks(3, |mut rank| {
        let groups = rank.join(&[&[0, 1], &[1, 2]]);
        let value = rank.words(&[rank.number as u32 + 1]);
        let mut step = Step::new();
        let slot = step.tensor(&value);
        for (channel, group) in (1..).zip(groups) {
            step.transfer(channel, None, true).unwrap();
            if let Some(group) = group { step.collective(&group, SUM, &[(slot, slot)]).unwrap(); }
        }
        let graph = rank.compile(step).unwrap();
        (graph, value, Arc::new(Mutex::new(rank.stream)))
    });
    Graph::coordinate(&mut ranks.iter_mut().map(|(graph, _, _)| graph).collect::<Vec<_>>()).unwrap();
    let queues = ranks.iter().map(|(_, _, queue)| queue.clone()).collect();
    let batch = Rendezvous::new(Arc::default(), queues, || panic!("group failed"));
    let gate = Barrier::new(2);
    std::thread::scope(|scope| {
        for (rank, (graph, value, queue)) in ranks.iter_mut().enumerate() {
            let (gate, batch) = (&gate, &batch);
            scope.spawn(move || {
                let host = Delay(rank, gate);
                // SAFETY: each rank has its own data and stream. All three
                // run the coordinated graphs with the same rendezvous.
                let mut stream = unsafe { Stream::replay_hosted(queue, graph, &[], Some(&host), Some((batch, rank))) }.unwrap();
                assert_eq!(value.to_host::<u32>(&mut stream).unwrap(), [if rank == 0 { 3 } else { 6 }]);
            });
        }
    });
    drop(ranks);
    assert_sound(&mut driver);
}

#[test]
fn collective_reservations_follow_all_live_graphs() {
    let mut driver = Driver::take();
    on_ranks(2, |mut rank| {
        rank.gpu.share_workspace().unwrap();
        let world = rank.world();
        let gpu = rank.gpu.clone();
        let mapped = || gpu.workspace_bytes().unwrap();
        let mut bucket = |words| {
            let mut step = Step::new();
            let buffer = step.workspace(BufferDType::U32, &[words]).unwrap();
            step.zero(buffer).unwrap();
            step.collective(&world, SUM, &[(buffer, buffer)]).unwrap();
            rank.compile(step).unwrap()
        };
        let small = bucket(1);
        let page = mapped();
        assert!(page > 0);
        let large = bucket(page / 4 + 1);
        assert_eq!(mapped(), 3 * page);
        let alias = bucket(1);
        drop(large);
        assert_eq!(mapped(), page);
        drop(small);
        assert_eq!(mapped(), page);
        drop(alias);
        assert_eq!(mapped(), 0);
        let large = bucket(page / 4 + 1);
        let alias = bucket(1);
        assert_eq!(mapped(), 2 * page);
        drop(alias);
        assert_eq!(mapped(), 2 * page);
        drop(large);
        assert_eq!(mapped(), 0);
    });
    assert_sound(&mut driver);
}

#[test]
fn collectives_leave_each_rank_what_it_should_have() {
    let mut driver = Driver::take();
    // NCCL can be set to return at once and go on by itself, as it is here for some.
    for (ranks, delays) in [(2, true), (3, false), (8, true)] {
        driver.refuse(b"stand_in_delay", delays);
        on_ranks(ranks, |mut rank| {
            let (n, own) = (ranks as u32, rank.number as u32);
            let world = rank.world();
            // Word `i` of rank `r`, in this turn.
            let word = |turn: u32, r: u32, i: u32| 1000 * turn + 100 * r + i;
            let words = |turn| (0..2 * n).map(|i| word(turn, own, i)).collect::<Vec<_>>();
            let [mine, in_place] = [(); 2].map(|()| rank.words(&words(0)));
            let [sum, swapped] = [(); 2].map(|()| rank.words(&vec![0; 2 * ranks]));
            let part = rank.words(&[0; 2]);
            let all = rank.words(&vec![0; 2 * ranks * ranks]);
            // A type NCCL does not have.
            let halves: Vec<u16> = (0..n).map(|i| word(0, own, i) as u16).collect();
            let dims = [u64::from(n)];
            let halves = rank
                .gpu
                .from_host(&mut rank.stream, BufferDType::U16, &dims, &halves);
            let halves = halves.unwrap();
            let halves_swapped = rank
                .gpu
                .zeros(&mut rank.stream, BufferDType::U16, &dims)
                .unwrap();

            // Two elements in each byte.
            let packed = |step: &mut Step, rank: &mut Rank, parts: u64, bytes: &[u8]| {
                let dtype = BufferDType::F4E2M1Fn;
                let tensor = rank
                    .gpu
                    .from_host(&mut rank.stream, dtype, &[parts, 2], bytes)
                    .unwrap();
                (step.tensor(&tensor), tensor)
            };
            let mut step = Step::new();
            let tensors = [
                &mine,
                &in_place,
                &sum,
                &swapped,
                &part,
                &all,
                &halves,
                &halves_swapped,
            ];
            let [
                mine_,
                in_place_,
                sum_,
                swapped_,
                part_,
                all_,
                halves_,
                halves_swapped_,
            ] = tensors.map(|tensor| step.tensor(tensor));
            let copy = step
                .workspace(BufferDType::U32, &[2 * u64::from(n)])
                .unwrap();
            step.copy(mine_, copy).unwrap();
            // Two at once, one of them in place, and then one of what they left.
            step.collective(&world, SUM, &[(copy, sum_), (in_place_, in_place_)])
                .unwrap();
            step.collective(&world, Collective::AllGather, &[(in_place_, all_)])
                .unwrap();
            let max = Collective::ReduceScatter(Reduction::Max);
            step.collective(&world, max, &[(mine_, part_)]).unwrap();
            step.collective(&world, Collective::AllToAll, &[(mine_, swapped_)])
                .unwrap();
            step.collective(&world, Collective::AllToAll, &[(halves_, halves_swapped_)])
                .unwrap();
            let (nibbles_, _) = packed(&mut step, &mut rank, 1, &[own as u8]);
            let (gathered_, gathered) = packed(&mut step, &mut rank, n.into(), &vec![0; ranks]);
            step.collective(&world, Collective::AllGather, &[(nibbles_, gathered_)])
                .unwrap();
            let mut graph = rank.compile(step).unwrap();
            drop(world);

            for turn in 0..2 {
                mine.write(&mut rank.stream, &words(turn)).unwrap();
                in_place.write(&mut rank.stream, &words(turn + 1)).unwrap();
                rank.replay(&mut graph);
                let total = |turn, i| (0..n).map(|r| word(turn, r, i)).sum::<u32>();
                let expected: Vec<u32> = (0..2 * n).map(|i| total(turn, i)).collect();
                assert_eq!(rank.read(&sum), expected);
                let expected: Vec<u32> = (0..2 * n).map(|i| total(turn + 1, i)).collect();
                assert_eq!(rank.read(&in_place), expected);
                assert_eq!(rank.read(&all), expected.repeat(ranks));
                assert_eq!(
                    rank.read(&part),
                    [0, 1].map(|i| word(turn, n - 1, 2 * own + i))
                );
                let swapped_to: Vec<u32> = (0..n)
                    .flat_map(|r| [0, 1].map(|i| word(turn, r, 2 * own + i)))
                    .collect();
                assert_eq!(rank.read(&swapped), swapped_to);
                let gathered = gathered.to_host::<u8>(&mut rank.stream).unwrap();
                assert_eq!(gathered, (0..n as u8).collect::<Vec<_>>());
                let halves = halves_swapped.to_host::<u16>(&mut rank.stream).unwrap();
                assert_eq!(
                    halves,
                    (0..n).map(|r| word(0, r, own) as u16).collect::<Vec<_>>()
                );
            }
        });
    }
    assert_sound(&mut driver);
}

/// Every rank of a permutation takes its turn, though it neither gives nor gets, and one that gets nothing is left
/// with zeros.
#[test]
fn ranks_get_from_whom_a_permutation_says() {
    let mut driver = Driver::take();
    let permutations: [[Option<usize>; 4]; 5] = [
        [Some(3), Some(0), Some(1), Some(2)],
        [Some(0), Some(2), Some(1), Some(3)],
        [None, Some(0), None, None],
        [Some(1), None, Some(2), None],
        [None; 4],
    ];
    for delays in [false, true] {
        driver.refuse(b"stand_in_delay", delays);
        on_ranks(4, |mut rank| {
            let own = rank.number;
            let world = rank.world();
            let mine = rank.words(&[10 + own as u32, 20 + own as u32]);
            // A type NCCL does not have.
            let halves = [30 + own as u16; 3];
            let halves = (rank.gpu)
                .from_host(&mut rank.stream, BufferDType::U16, &[3], &halves)
                .unwrap();
            let results: Vec<[Tensor; 3]> = permutations
                .iter()
                .map(|_| {
                    let got = rank.words(&[9; 2]);
                    let half = rank.gpu.zeros(&mut rank.stream, BufferDType::U16, &[3]);
                    [got, half.unwrap(), rank.words(&[0; 2])]
                })
                .collect();
            let mut step = Step::new();
            let [mine_, halves_] = [&mine, &halves].map(|tensor| step.tensor(tensor));
            for (from, results) in permutations.iter().zip(&results) {
                let [got, half, sum] = results.each_ref().map(|tensor| step.tensor(tensor));
                step.permute(&world, from, &[(mine_, got), (halves_, half)])
                    .unwrap();
                // What comes after is kept in its place.
                step.collective(&world, SUM, &[(got, sum)]).unwrap();
            }
            // Around the ring in a loop, back to where it was.
            let [around, next] = [(); 2].map(|()| step.workspace(BufferDType::U32, &[2]).unwrap());
            step.copy(mine_, around).unwrap();
            step.repeat(4, |step| {
                step.permute(&world, &permutations[0], &[(around, next)])?;
                step.copy(next, around)
            })
            .unwrap();
            let back = rank.words(&[0; 2]);
            let back_ = step.tensor(&back);
            step.copy(around, back_).unwrap();
            let mut graph = rank.compile(step).unwrap();
            for _ in 0..2 {
                rank.replay(&mut graph);
                for (from, [got, half, sum]) in permutations.iter().zip(&results) {
                    let of = |rank: usize| {
                        from[rank].map_or([0, 0], |giver| [10, 20].map(|word| word + giver as u32))
                    };
                    assert_eq!(rank.read(got), of(own), "{from:?}");
                    let half = half.to_host::<u16>(&mut rank.stream).unwrap();
                    assert_eq!(half, [from[own].map_or(0, |giver| 30 + giver as u16); 3]);
                    let total = |i: usize| (0..4).map(|rank| of(rank)[i]).sum::<u32>();
                    assert_eq!(rank.read(sum), [total(0), total(1)]);
                }
                assert_eq!(rank.read(&back), [10 + own as u32, 20 + own as u32]);
            }
        });
    }
    assert_sound(&mut driver);
}

/// Compute that needs nothing of a collective runs while other ranks are still to come to it. Collectives of
/// one device wait for each other, though they are among other ranks and share no memory.
#[test]
fn compute_overlaps_collectives_and_they_take_turns() {
    let mut driver = Driver::take();
    on_ranks(4, |mut rank| {
        // A grid of two by two.
        let (row, column) = (rank.number / 2, rank.number % 2);
        let groups: [&[usize]; 4] = [&[0, 1], &[2, 3], &[0, 2], &[1, 3]];
        let mut joined = rank.join(&groups);
        let rows = joined[row].take().unwrap();
        let columns = joined[2 + column].take().unwrap();
        let mine = rank.words(&[1 << (8 * rank.number)]);
        let [by_row, by_column] = [(); 2].map(|()| rank.words(&[0]));
        let kernel = load(&rank.gpu, &norm());
        let buffers = norm_buffers(&rank.gpu, &mut rank.stream);

        let mut step = Step::new();
        let [mine, by_row_, by_column_] =
            [&mine, &by_row, &by_column].map(|tensor| step.tensor(tensor));
        let values = buffers.each_ref().map(|tensor| step.tensor(tensor));
        step.collective(&rows, SUM, &[(mine, by_row_)]).unwrap();
        step.collective(&columns, SUM, &[(mine, by_column_)])
            .unwrap();
        step.launch(&kernel, &values[..1], &values[1..], &[EPS])
            .unwrap();
        let mut graph = rank.compile(step).unwrap();
        assert_eq!(graph.plan().plan.waits, [vec![], vec![0], vec![]]);

        if rank.number == 0 {
            rank.stream.replay(&mut graph).unwrap();
        }
        rank.meet();
        if rank.number != 0 {
            rank.stream.replay(&mut graph).unwrap();
        }
        rank.stream.synchronize().unwrap();
        let bits = |ranks: &[usize]| ranks.iter().map(|&rank| 1 << (8 * rank)).sum::<u32>();
        assert_eq!(rank.read(&by_row), [bits(rows.ranks())]);
        assert_eq!(rank.read(&by_column), [bits(columns.ranks())]);
    });
    let (launch, end) = (
        driver.position("launch "),
        driver.position("collective-ends "),
    );
    assert!(launch.is_some() && launch < end, "{:#?}", driver.seen);
    assert_sound(&mut driver);
}

/// Adds what a rank does to its step, given its number, the communicator of all and three words of its own.
type Add<'a> = &'a (dyn Fn(usize, &mut Step, &Communicator, [Value; 3]) + Sync);

/// Devices that joined others before, as other ranks and not all as often, still know a new communicator as the same.
#[test]
fn a_communicator_is_known_by_its_id_whatever_was_joined_before() {
    let mut driver = Driver::take();
    let devices = on_ranks(3, |rank| rank.gpu);
    let ids = [(); 2].map(|()| CommunicatorId::new().unwrap());
    // The first two together, then the last two, each time as ranks 0 and 1.
    for (id, first) in ids.iter().zip([0, 1]) {
        on_ranks(2, |mut rank| {
            rank.gpu = devices[first + rank.number].clone();
            rank.stream = rank.gpu.stream().unwrap();
            let world = rank.gpu.join(id, &[0, 1], rank.number).unwrap();
            let sum = rank.words(&[3]);
            let mut step = Step::new();
            let word = step.tensor(&sum);
            step.collective(&world, SUM, &[(word, word)]).unwrap();
            let mut graph = rank.compile(step).unwrap();
            rank.replay(&mut graph);
            assert_eq!(rank.read(&sum), [6]);
        });
    }
    assert_sound(&mut driver);
}

/// Whatever is wrong on one rank, all of them learn it, and before NCCL is asked for anything.
#[test]
fn ranks_that_do_not_fit_together_all_get_an_error() {
    let mut driver = Driver::take();
    let refused = |add: Add| {
        on_ranks(3, |mut rank| {
            let world = rank.world();
            let tensors = [(); 3].map(|()| rank.words(&[1]));
            let mut step = Step::new();
            let values = tensors.each_ref().map(|tensor| step.tensor(tensor));
            add(rank.number, &mut step, &world, values);
            rank.compile(step).map(drop).unwrap_err()
        })
    };
    let stuck = |errors: Vec<RuntimeError>, expected| {
        for error in errors {
            assert!(
                matches!(error, RuntimeError::Disagreement(why) if why == expected),
                "{error}"
            );
        }
    };
    // Two all-reduces the other way round on one rank, which differ in what they do.
    let errors = refused(&|rank, step, world, [a, b, c]| {
        let mut kinds = [SUM, MAX];
        if rank == 1 {
            kinds.reverse();
        }
        step.collective(world, kinds[0], &[(a, b)]).unwrap();
        step.collective(world, kinds[1], &[(a, c)]).unwrap();
    });
    stuck(
        errors,
        Stuck {
            rank: 0,
            event: 0,
            other: 1,
            at: 0,
        },
    );
    // One rank has one fewer.
    let errors = refused(&|rank, step, world, [a, b, c]| {
        step.collective(world, SUM, &[(a, b)]).unwrap();
        if rank != 2 {
            step.collective(world, SUM, &[(a, c)]).unwrap();
        }
    });
    stuck(
        errors,
        Stuck {
            rank: 0,
            event: 1,
            other: 2,
            at: 1,
        },
    );
    // One rank runs two at once that the others run one after another.
    let errors = refused(&|rank, step, world, [a, b, c]| {
        if rank == 0 {
            step.collective(world, SUM, &[(a, b), (c, c)]).unwrap();
        } else {
            step.collective(world, SUM, &[(a, b)]).unwrap();
            step.collective(world, SUM, &[(c, c)]).unwrap();
        }
    });
    stuck(
        errors,
        Stuck {
            rank: 0,
            event: 1,
            other: 1,
            at: 1,
        },
    );
    // One rank that means to get from another than the rest have it do.
    let errors = refused(&|rank, step, world, [a, b, _]| {
        let from = [Some(2), Some(0), if rank == 2 { None } else { Some(1) }];
        step.permute(world, &from, &[(a, b)]).unwrap();
    });
    stuck(
        errors,
        Stuck {
            rank: 0,
            event: 0,
            other: 2,
            at: 0,
        },
    );
    // Two communicators of the same ranks, used the other way round on one.
    let errors = on_ranks(2, |mut rank| {
        // Of one id of NCCL's, as NCCL_COMM_ID has it.
        let join = |nth| {
            let mut id = [7; CommunicatorId::BYTES];
            id[128] = nth;
            let id = CommunicatorId::from_bytes(&id);
            rank.gpu.join(&id, &[0, 1], rank.number).unwrap()
        };
        let mut joined = [join(0), join(1)];
        if rank.number == 1 {
            joined.reverse();
        }
        let word = rank.words(&[1]);
        let mut step = Step::new();
        let word = step.tensor(&word);
        for among in &joined {
            step.collective(among, SUM, &[(word, word)]).unwrap();
        }
        rank.compile(step).map(drop).unwrap_err()
    });
    stuck(
        errors,
        Stuck {
            rank: 0,
            event: 0,
            other: 1,
            at: 0,
        },
    );
    // One rank has a step it cannot plan. It gets its own error.
    let errors = refused(&|rank, step, world, [a, b, _]| {
        step.collective(world, SUM, &[(a, b)]).unwrap();
        if rank == 1 {
            let unwritten = step.workspace(BufferDType::U32, &[1]).unwrap();
            step.copy(unwritten, a).unwrap();
        }
    });
    assert!(
        matches!(errors[0], RuntimeError::Peer { rank: 1 }),
        "{}",
        errors[0]
    );
    assert!(matches!(errors[1], RuntimeError::Plan(_)), "{}", errors[1]);
    assert!(
        matches!(errors[2], RuntimeError::Peer { rank: 1 }),
        "{}",
        errors[2]
    );
    // One cannot even have an empty graph.
    let errors = on_ranks(3, |mut rank| {
        let world = rank.world();
        let word = rank.words(&[1]);
        let mut step = Step::new();
        let word = step.tensor(&word);
        step.collective(&world, SUM, &[(word, word)]).unwrap();
        driver.refuse(b"stand_in_refuse_graphs", rank.number == 1);
        rank.compile(step).map(drop).unwrap_err()
    });
    let full = sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY;
    assert!(
        matches!(errors[0], RuntimeError::Peer { rank: 1 }),
        "{}",
        errors[0]
    );
    assert!(matches!(errors[1], RuntimeError::Driver(DriverError(code)) if code == full));
    assert!(
        matches!(errors[2], RuntimeError::Peer { rank: 1 }),
        "{}",
        errors[2]
    );
    // As many bytes, of other types.
    let errors = on_ranks(2, |mut rank| {
        let world = rank.world();
        let (dtype, count) = [(BufferDType::U16, 2), (BufferDType::U8, 4)][rank.number];
        let mut step = Step::new();
        let [from, to] = [count, 2 * count].map(|count| {
            let zeros = rank.gpu.zeros(&mut rank.stream, dtype, &[count]).unwrap();
            step.tensor(&zeros)
        });
        step.collective(&world, Collective::AllGather, &[(from, to)])
            .unwrap();
        rank.compile(step).map(drop).unwrap_err()
    });
    stuck(
        errors,
        Stuck {
            rank: 0,
            event: 0,
            other: 1,
            at: 0,
        },
    );
    // NCCL was asked for nothing in any of these.
    assert_eq!(driver.position("capture"), None);

    // One whose graph could not be built, after all others have theirs.
    let errors = on_ranks(3, |mut rank| {
        let world = rank.world();
        let word = rank.words(&[1]);
        let mut step = Step::new();
        let word = step.tensor(&word);
        step.collective(&world, SUM, &[(word, word)]).unwrap();
        let (gpu, mut stream) = (rank.gpu.clone(), rank.gpu.stream().unwrap());
        let graph = gpu.compile_among(&mut stream, step, |mine| {
            let failed = rank.number == 2 && mine == b"built";
            rank.exchange(if failed { b"" } else { mine })
        });
        graph.map(drop).unwrap_err()
    });
    assert!(
        matches!(errors[0], RuntimeError::Peer { rank: 2 }),
        "{}",
        errors[0]
    );
    assert!(
        matches!(errors[1], RuntimeError::Peer { rank: 2 }),
        "{}",
        errors[1]
    );
    assert_sound(&mut driver);
}

/// Loops with collectives in them, of a fixed number of turns and until all ranks are done.
#[test]
fn ranks_loop_together() {
    let mut driver = Driver::take();
    on_ranks(2, |mut rank| {
        let world = rank.world();
        let sum = rank.words(&[1]);
        // The turns each rank has work for: one, and three.
        let left = [[1, 0, 0], [1, 1, 1]][rank.number];
        let [a, b, c] = left.map(|word| rank.words(&[word]));
        let [flag, zero, turns] = [7, 0, 1].map(|word| rank.words(&[word]));

        let mut step = Step::new();
        let tensors = [&sum, &a, &b, &c, &flag, &zero, &turns];
        let [sum_, a, b, c, flag_, zero, turns_] = tensors.map(|tensor| step.tensor(tensor));
        step.repeat(3, |step| {
            step.repeat(2, |step| step.collective(&world, SUM, &[(sum_, sum_)]))
        })
        .unwrap();
        // Whether any rank has work left.
        step.collective(&world, MAX, &[(a, flag_)]).unwrap();
        step.repeat_while(flag_, |step| {
            step.collective(&world, SUM, &[(turns_, turns_)])?;
            step.copy(b, a)?;
            step.copy(c, b)?;
            step.copy(zero, c)?;
            step.collective(&world, MAX, &[(a, flag_)])
        })
        .unwrap();
        let mut graph = rank.compile(step).unwrap();
        rank.replay(&mut graph);
        assert_eq!(rank.read(&sum), [1 << 6]);
        assert_eq!(rank.read(&turns), [1 << 3]);
        assert_eq!(rank.read(&flag), [0]);
    });
    // In rows and columns, where no rank has a communicator with all that are in the loop with it.
    on_ranks(4, |mut rank| {
        let joined = rank.join(&[&[0, 1], &[2, 3], &[0, 2], &[1, 3]]);
        let word = rank.words(&[1]);
        let mut step = Step::new();
        let word_ = step.tensor(&word);
        step.repeat(2, |step| {
            for among in joined.iter().flatten() {
                step.collective(among, SUM, &[(word_, word_)])?;
            }
            Ok(())
        })
        .unwrap();
        let mut graph = rank.compile(step).unwrap();
        rank.replay(&mut graph);
        assert_eq!(rank.read(&word), [4 * 4]);
    });
    assert_sound(&mut driver);
}

/// A loop goes on by a word all ranks have the same, or is refused. One whose collectives need the host, which a graph
/// calls in no loop, is written out where its turns are counted, and turned by the host where its data decides them.
#[test]
fn loops_that_ranks_could_leave_apart_are_refused() {
    let mut driver = Driver::take();
    // What the loop looks at was last written by a copy: before the loop, or in it.
    for in_loop in [false, true] {
        on_ranks(2, |mut rank| {
            let world = rank.world();
            let [flag, own] = [(); 2].map(|()| rank.words(&[1]));
            let mut step = Step::new();
            let [flag, own] = [&flag, &own].map(|tensor| step.tensor(tensor));
            step.collective(&world, MAX, &[(own, flag)]).unwrap();
            if !in_loop {
                step.copy(own, flag).unwrap();
            }
            step.repeat_while(flag, |step| {
                step.collective(&world, MAX, &[(own, flag)])?;
                if in_loop {
                    step.copy(own, flag)
                } else {
                    Ok(())
                }
            })
            .unwrap();
            let refused = rank.compile(step).map(drop);
            assert!(matches!(refused, Err(RuntimeError::OwnWord)), "{refused:?}");
        });
    }
    // The word is only a part of what an all-reduce leaves.
    on_ranks(2, |mut rank| {
        let world = rank.world();
        let both = rank.words(&[1, 1]);
        let second = both.storage().slice_bytes(4, 4).unwrap();
        // SAFETY: this test's work is all on one stream, and any bytes are words.
        let second = unsafe { Tensor::from_storage(BufferDType::U32, &[1], second) }.unwrap();
        let mut step = Step::new();
        let [both, second] = [&both, &second].map(|tensor| step.tensor(tensor));
        step.collective(&world, MAX, &[(both, both)]).unwrap();
        step.repeat_while(second, |step| step.collective(&world, MAX, &[(both, both)]))
            .unwrap();
        let refused = rank.compile(step).map(drop);
        assert!(matches!(refused, Err(RuntimeError::OwnWord)), "{refused:?}");
    });
    // Both devices have the host called, for collectives that differ, which must come in their order.
    driver.set(b"stand_in_reach_out", 0b11);
    on_ranks(2, |mut rank| {
        let world = rank.world();
        let [one, two] = [&[1][..], &[1, 2]].map(|words| rank.words(words));
        let mut step = Step::new();
        let [one_, two_] = [&one, &two].map(|tensor| step.tensor(tensor));
        for (kind, word) in [(SUM, one_), (SUM, two_), (MAX, one_)] {
            step.collective(&world, kind, &[(word, word)]).unwrap();
        }
        let mut graph = rank.compile(step).unwrap();
        rank.replay(&mut graph);
        assert_eq!([rank.read(&one), rank.read(&two)], [vec![2], vec![2, 4]]);
    });
    // Only one does. It writes out the loop of a fixed number of turns, which the other runs as a loop of its graph:
    // their collectives come in one order all the same.
    driver.set(b"stand_in_reach_out", 0b01);
    let found = on_ranks(2, |mut rank| {
        let joined = rank.join(&[&[0, 1], &[0, 1]]);
        let word = rank.words(&[1]);
        let mut step = Step::new();
        let word_ = step.tensor(&word);
        let mut joined = joined.iter().flatten();
        let (looped, after) = (joined.next().unwrap(), joined.next().unwrap());
        step.repeat(3, |step| step.collective(looped, SUM, &[(word_, word_)]))
            .unwrap();
        step.collective(after, SUM, &[(word_, word_)]).unwrap();
        let mut graph = rank.compile(step).unwrap();
        rank.replay(&mut graph);
        rank.replay(&mut graph);
        rank.read(&word)
    });
    assert_eq!(found, [vec![1 << 8], vec![1 << 8]]);
    // One whose turns its data decides the told one turns from the host, and the other in its graph: their collectives
    // come in one order all the same, as many turns of them.
    let found = on_ranks(2, |mut rank| {
        let world = rank.world();
        // The turns each rank has work for: one, and three.
        let left = [[1, 0, 0], [1, 1, 1]][rank.number];
        let [a, b, c] = left.map(|word| rank.words(&[word]));
        let [flag, zero, turns] = [7, 0, 1].map(|word| rank.words(&[word]));
        let mut step = Step::new();
        let tensors = [&a, &b, &c, &flag, &zero, &turns];
        let [a, b, c, flag_, zero, turns_] = tensors.map(|tensor| step.tensor(tensor));
        step.collective(&world, MAX, &[(a, flag_)]).unwrap();
        step.repeat_while(flag_, |step| {
            step.collective(&world, SUM, &[(turns_, turns_)])?;
            step.copy(b, a)?;
            step.copy(c, b)?;
            step.copy(zero, c)?;
            step.collective(&world, MAX, &[(a, flag_)])
        })
        .unwrap();
        let mut graph = rank.compile(step).unwrap();
        rank.replay(&mut graph);
        [rank.read(&turns), rank.read(&flag)]
    });
    assert_eq!(found, [[vec![1 << 3], vec![0]], [vec![1 << 3], vec![0]]]);

    // Collective `if_nonzero` (one-shot `Turns::If`):
    // 1. Ordinary one-shot collective inside `if_nonzero` needs NO selector rewrite inside its body
    //    and runs cleanly on both nonzero (body runs once) and zero (body skipped) flags.
    driver.set(b"stand_in_reach_out", 0);
    for (flag_init, want_out) in [(1u32, 2u32), (0u32, 1u32)] {
        let res = on_ranks(2, |mut rank| {
            let world = rank.world();
            let [src, flag, val] = [flag_init, 0, 1].map(|w| rank.words(&[w]));
            let mut step = Step::new();
            let [src_, flag_, val_] = [&src, &flag, &val].map(|t| step.tensor(t));
            step.collective(&world, MAX, &[(src_, flag_)]).unwrap();
            step.if_nonzero(flag_, |s| s.collective(&world, SUM, &[(val_, val_)]))
                .unwrap();
            let mut graph = rank.compile(step).unwrap();
            rank.replay(&mut graph);
            rank.read(&val)
        });
        assert_eq!(res, [vec![want_out], vec![want_out]], "flag_init={flag_init}");
    }
    // 2. Mixed control kinds: rank 0 uses `if_nonzero` (`Turns::If`) and rank 1 uses `repeat_while`
    //    (`Turns::While`) over the same body (even with a body selector rewrite!) MUST disagree at
    //    compile time instead of passing agreement and hanging on a second turn.
    on_ranks(2, |mut rank| {
        let world = rank.world();
        let [src, flag, val] = [1, 0, 1].map(|w| rank.words(&[w]));
        let mut step = Step::new();
        let [src_, flag_, val_] = [&src, &flag, &val].map(|t| step.tensor(t));
        step.collective(&world, MAX, &[(src_, flag_)]).unwrap();
        let body = |s: &mut Step| {
            s.collective(&world, SUM, &[(val_, val_)])?;
            s.collective(&world, MAX, &[(src_, flag_)])
        };
        if rank.number == 0 {
            step.if_nonzero(flag_, body).unwrap();
        } else {
            step.repeat_while(flag_, body).unwrap();
        }
        let refused = rank.compile(step).map(drop);
        assert!(
            matches!(refused, Err(RuntimeError::Disagreement(Stuck { .. }))),
            "mixed if_nonzero/repeat_while ranks must be rejected: {refused:?}"
        );
    });
    // 3. One-shot `if_nonzero` with a private (non-all-reduced) flag containing a collective must
    //    still be rejected with `OwnWord`.
    on_ranks(2, |mut rank| {
        let world = rank.world();
        let [flag, val] = [1, 1].map(|w| rank.words(&[w]));
        let mut step = Step::new();
        let [flag_, val_] = [&flag, &val].map(|t| step.tensor(t));
        step.if_nonzero(flag_, |s| s.collective(&world, SUM, &[(val_, val_)]))
            .unwrap();
        let refused = rank.compile(step).map(drop);
        assert!(matches!(refused, Err(RuntimeError::OwnWord)), "{refused:?}");
    });
    assert_sound(&mut driver);
}

/// A ragged all-to-all among ranks is a collective of their schedule: a step with one needs the others to compile it
/// with, and ranks that come to it and to an all-reduce in other orders are all refused, before any waits for another.
#[test]
fn a_ragged_all_to_all_comes_in_the_ranks_order() {
    let mut driver = Driver::take();
    // The ranks agree on their schedule but both claim slot zero.
    // A replay would overwrite the same slice and wait forever for slot one.
    on_ranks(2, |mut rank| {
        let duplicate = Communicator::direct(&rank.gpu, &[0, 1], 0).unwrap();
        let mut views = Step::new();
        let width = rime_graph::ALIGN;
        let source = views.argument(BufferDType::U8, &[width]).unwrap();
        let whole = views.argument(BufferDType::U8, &[width * 4]).unwrap();
        let [start, middle, end] = [0, width, 2 * width]
            .map(|at| views.within(whole, at, BufferDType::U8, &[2 * width]).unwrap());
        let mut pair = |other| views.distribute(&duplicate, Collective::AllGather, [(source, start), (source, other)]);
        assert!(matches!(pair(middle), Err(RuntimeError::Buffers(_))));
        pair(end).unwrap();
        let mut step = Step::new();
        let send = step.argument(BufferDType::U32, &[1]).unwrap();
        let receive = step.workspace(BufferDType::U32, &[2]).unwrap();
        step.distribute(&duplicate, Collective::AllGather, [(send, receive)]).unwrap();
        assert!(matches!(rank.compile(step), Err(RuntimeError::Collective(_))));
    });
    let errors = on_ranks(2, |mut rank| {
        let world = rank.world();
        let [operand, output, result] = [(); 3].map(|()| rank.words(&[0; 4]));
        let offsets = [(); 3].map(|()| rank.words(&[0; 2]));
        let sum = rank.words(&[1]);
        let ragged = |step: &mut Step| Ragged {
            operand: step.tensor(&operand),
            output: step.tensor(&output),
            offsets: [0, 1, 2].map(|nth| step.tensor(&offsets[nth])),
            indices: [Index { bytes: 4, signed: true }; 3],
            result: step.tensor(&result),
            row_bytes: 4,
        };
        let mut alone = Step::new();
        let made = ragged(&mut alone);
        alone.ragged_all_to_all(Some(&world), made).unwrap();
        let (gpu, mut stream) = (rank.gpu.clone(), rank.gpu.stream().unwrap());
        assert!(matches!(gpu.compile(&mut stream, alone), Err(RuntimeError::Alone)));
        let mut step = Step::new();
        let sum_ = step.tensor(&sum);
        let made = ragged(&mut step);
        if rank.number == 0 {
            step.ragged_all_to_all(Some(&world), made).unwrap();
            step.collective(&world, SUM, &[(sum_, sum_)]).unwrap();
        } else {
            step.collective(&world, SUM, &[(sum_, sum_)]).unwrap();
            step.ragged_all_to_all(Some(&world), made).unwrap();
        }
        rank.compile(step).map(drop).unwrap_err()
    });
    assert!(errors.iter().all(|error| matches!(error, RuntimeError::Disagreement(_))), "{errors:?}");
    assert_sound(&mut driver);
}

/// A device has one collective under way at a time, whatever streams and communicators there are.
#[test]
fn two_streams_cannot_have_collectives_at_once() {
    let mut driver = Driver::take();
    on_ranks(2, |mut rank| {
        let joined = rank.join(&[&[0, 1], &[1, 0]]);
        let words = [1, 2].map(|word| rank.words(&[word]));
        let mut graphs: Vec<Graph> = (joined.iter().zip(&words))
            .map(|(among, word)| {
                let mut step = Step::new();
                let word = step.tensor(word);
                step.collective(among.as_ref().unwrap(), SUM, &[(word, word)])
                    .unwrap();
                rank.compile(step).unwrap()
            })
            .collect();
        let mut other = rank.gpu.stream().unwrap();
        if rank.number == 0 {
            rank.stream.replay(&mut graphs[0]).unwrap();
            let busy = other.replay(&mut graphs[1]);
            assert_driver_error(busy, sys::cudaError_enum_CUDA_ERROR_NOT_READY);
        }
        rank.meet();
        if rank.number == 1 {
            rank.stream.replay(&mut graphs[0]).unwrap();
        }
        rank.stream.synchronize().unwrap();
        other.replay(&mut graphs[1]).unwrap();
        other.synchronize().unwrap();
        assert_eq!(words.each_ref().map(|word| rank.read(word)), [[2], [4]]);
    });
    assert_sound(&mut driver);
}

/// A graph keeps its communicator, which is destroyed after it. Destroying one waits for the other ranks, and
/// nothing else of the device waits for that: what the graph had is another tensor's while the other rank still has
/// its own.
#[test]
fn a_communicator_goes_after_its_graphs_and_holds_nothing_up() {
    let mut driver = Driver::take();
    on_ranks(2, |mut rank| {
        let world = rank.world();
        let word = rank.words(&[3]);
        let mut step = Step::new();
        let value = step.tensor(&word);
        step.collective(&world, SUM, &[(value, value)]).unwrap();
        let mut graph = rank.compile(step).unwrap();
        world.status().unwrap();
        drop(world);
        rank.replay(&mut graph);
        assert_eq!(rank.read(&word), [6]);
        let (at, bytes) = (address(&word), word.storage().len_bytes());
        if rank.number == 0 {
            drop((graph, word));
            had_again(&rank.gpu, &mut rank.stream, bytes, at);
            rank.meet();
            rank.meet();
        } else {
            rank.meet();
            // The other rank's is waiting for this one, and has been for a while.
            std::thread::sleep(Duration::from_millis(50));
            rank.meet();
            drop((graph, word));
        }
    });
    for communicator in communicators(&mut driver) {
        driver.wait_for(&format!("destroy-communicator {communicator}"));
    }
    assert_sound(&mut driver);
}

/// Another runtime's communicator, here of one rank, for which NCCL adds nothing to the graph. What comes
/// before the collective still comes before what comes after.
#[test]
fn a_borrowed_communicator_of_one_rank_keeps_the_order() {
    let mut driver = Driver::take();
    let (owner, gone) = Owner::new(false);
    let owner = Arc::new(owner);
    on_ranks(1, |mut rank| {
        rank.gpu.context().bind_to_thread().unwrap();
        let handle = driver.handle(b"stand_in_host_communicator");
        // SAFETY: the stand-in never destroys it.
        let borrow = |ranks: &[usize]| unsafe {
            rank.gpu
                .borrow_communicator(handle, 1, ranks, owner.clone())
        };
        let refused = borrow(&[0, 1]).map(drop);
        assert!(
            matches!(refused, Err(RuntimeError::Ranks(_))),
            "{refused:?}"
        );
        let alone = borrow(&[0]).unwrap();
        let [from, between, to] = [5, 0, 0].map(|word| rank.words(&[word]));
        let mut step = Step::new();
        let values = [&from, &between, &to].map(|tensor| step.tensor(tensor));
        step.copy(values[0], values[1]).unwrap();
        step.collective(&alone, SUM, &[(values[1], values[1])])
            .unwrap();
        step.copy(values[1], values[2]).unwrap();
        let mut graph = rank.compile(step).unwrap();
        rank.replay(&mut graph);
        assert_eq!(rank.read(&to), [5]);

        type Break = unsafe extern "C" fn(*mut c_void);
        // SAFETY: the stand-in defines this function, for a communicator of its own.
        unsafe { driver.library.get::<Break>(b"stand_in_break").unwrap()(handle) };
        let met = alone.status();
        assert!(
            matches!(met, Err(RuntimeError::Nccl { code: 6, .. })),
            "{met:?}"
        );
    });
    drop(owner);
    wait_until("the communicator's owner is leaked", || {
        gone.load(Ordering::SeqCst)
    });
    assert_sound(&mut driver);
}

/// A communicator that has failed is used no more and aborted, whether NCCL says so at once or later. Another's
/// collectives are still captured, as other ranks may be waiting there.
#[test]
fn a_communicator_that_fails_is_aborted_and_others_go_on() {
    let mut driver = Driver::take();
    for delays in [false, true] {
        driver.refuse(b"stand_in_delay", delays);
        on_ranks(2, |mut rank| {
            let joined = rank.join(&[&[0, 1], &[0, 1]]);
            let word = rank.words(&[1]);
            let [failing, sound] = [&joined[0], &joined[1]].map(|among| among.as_ref().unwrap());
            let step = |collectives: &[(&Communicator, Collective)]| {
                let mut step = Step::new();
                let word = step.tensor(&word);
                for &(among, kind) in collectives {
                    step.collective(among, kind, &[(word, word)]).unwrap();
                }
                step
            };
            let mut earlier = rank.compile(step(&[(failing, SUM)])).unwrap();
            rank.replay(&mut earlier);

            let failed = |outcome| matches!(outcome, Err(RuntimeError::Nccl { code: 2, .. }));
            // The stand-in has no products.
            let product = Collective::AllReduce(Reduction::Product);
            let fails = step(&[(failing, product), (sound, SUM), (failing, SUM)]);
            assert!(failed(rank.compile(fails).map(drop)));
            assert!(failed(failing.status()));
            sound.status().unwrap();

            // Nothing more is done with it: not by a graph from before, nor by a new one, of which the ranks hear
            // before any of them is in NCCL.
            assert!(failed(rank.stream.replay(&mut earlier)));
            assert_eq!(rank.read(&word), [2]);
            let (gpu, mut stream) = (rank.gpu.clone(), rank.gpu.stream().unwrap());
            let mut said = Vec::new();
            let again =
                gpu.compile_among(&mut stream, step(&[(sound, SUM), (failing, SUM)]), |mine| {
                    said.push(mine.to_vec());
                    rank.exchange(mine)
                });
            assert!(failed(again.map(drop)));
            assert_eq!(said, [b""]);
        });
    }
    let made = communicators(&mut driver);
    let ends = ["abort", "destroy"].map(|end| {
        made.iter()
            .map(move |made| format!("{end}-communicator {made}"))
            .collect::<Vec<_>>()
    });
    wait_until("a communicator is leaked", || {
        ends.iter()
            .map(|ends| {
                ends.iter()
                    .filter(|end| driver.position(end).is_some())
                    .count()
            })
            .eq([4, 4])
    });
    assert_sound(&mut driver);
}

/// NCCL puts off what a thread asks of it within a group. The caller's thread may be in one.
#[test]
fn a_caller_in_a_group_of_its_own_gets_its_collectives() {
    let mut driver = Driver::take();
    on_ranks(2, |mut rank| {
        type Group = unsafe extern "C" fn() -> c_int;
        // SAFETY: the stand-in defines this function with this signature.
        let group = |name: &[u8]| unsafe { driver.library.get::<Group>(name).unwrap()() };
        assert_eq!(group(b"ncclGroupStart"), 0);
        let world = rank.world();
        let word = rank.words(&[3]);
        let mut step = Step::new();
        let value = step.tensor(&word);
        step.collective(&world, SUM, &[(value, value)]).unwrap();
        let mut graph = rank.compile(step).unwrap();
        assert_eq!(group(b"ncclGroupEnd"), 0);
        rank.replay(&mut graph);
        assert_eq!(rank.read(&word), [6]);
    });
    assert_sound(&mut driver);
}

/// Ranks that cannot join get an error, and what NCCL had made by then is given back.
#[test]
fn a_communicator_no_one_can_join_is_aborted() {
    let mut driver = Driver::take();
    driver.refuse(b"stand_in_refuse_joining", true);
    for delays in [false, true] {
        driver.refuse(b"stand_in_delay", delays);
        on_ranks(2, |rank| {
            let refused = rank
                .gpu
                .join(&CommunicatorId::from_bytes(&[1; _]), &[0, 1], rank.number)
                .map(drop);
            assert!(
                matches!(refused, Err(RuntimeError::Nccl { code: 2, .. })),
                "{refused:?}"
            );
        });
    }
    let made = communicators(&mut driver);
    assert_eq!(made.len(), 4);
    for made in made {
        assert!(
            driver
                .position(&format!("abort-communicator {made}"))
                .is_some()
        );
    }
}

/// Where one rank cannot start, the others are let go of, and find that nothing of theirs is of use.
#[test]
fn ranks_do_not_wait_for_one_that_was_given_up() {
    let mut driver = Driver::take();
    for exchanges in [false, true] {
        let ready = std::sync::Barrier::new(2);
        on_ranks(2, |mut rank| {
            let world = rank.world();
            let (mine, sum) = (rank.words(&[1]), rank.words(&[0]));
            let mut step = Step::new();
            let [mine, sum] = [&mine, &sum].map(|tensor| step.tensor(tensor));
            if exchanges {
                step.permute(&world, &[Some(1), Some(0)], &[(mine, sum)])
                    .unwrap();
            } else {
                step.collective(&world, SUM, &[(mine, sum)]).unwrap();
            }
            let mut graph = rank.compile(step).unwrap();
            graph.ready(&[]).unwrap();
            if rank.number == 0 {
                rank.stream.replay(&mut graph).unwrap();
            }
            ready.wait();
            world.abort();
            rank.stream.synchronize().unwrap();
            let gone = |outcome| matches!(outcome, Err(RuntimeError::Nccl { code: 6, .. }));
            assert!(gone(world.status()));
            assert!(gone(graph.ready(&[])) && gone(rank.stream.replay(&mut graph)));
        });
    }
    assert_sound(&mut driver);
}

#[test]
fn collectives_that_make_no_sense_are_refused() {
    let driver = Driver::take();
    on_ranks(2, |mut rank| {
        let world = rank.world();
        let two = rank.words(&[1, 2]);
        let four = rank.words(&[1, 2, 3, 4]);
        let [three, too] = [(); 2].map(|()| rank.words(&[1, 2, 3]));
        let halves = rank
            .gpu
            .zeros(&mut rank.stream, BufferDType::U16, &[2])
            .unwrap();
        let more = rank
            .gpu
            .zeros(&mut rank.stream, BufferDType::U16, &[2])
            .unwrap();
        let mut step = Step::new();
        let [two_, four_, halves, more] =
            [&two, &four, &halves, &more].map(|tensor| step.tensor(tensor));
        let [three, too, unlike] =
            [&three, &too, &rank.words(&[7; 3])].map(|tensor| step.tensor(tensor));
        let [odd, odds] = [3, 6].map(|count| {
            let zeros = rank
                .gpu
                .zeros(&mut rank.stream, BufferDType::F4E2M1Fn, &[count]);
            step.tensor(&zeros.unwrap())
        });
        let scatter = Collective::ReduceScatter(Reduction::Sum);
        for (kind, pairs) in [
            (SUM, &[(two_, four_)][..]),
            (Collective::AllGather, &[(four_, two_)]),
            (scatter, &[(two_, four_)]),
            (Collective::AllToAll, &[(two_, two_)]),
            (Collective::AllToAll, &[(three, too)]),
            // Three elements of half a byte.
            (Collective::AllGather, &[(odd, odds)]),
            (SUM, &[(halves, more)]),
            (SUM, &[(two_, halves)]),
            (SUM, &[(two_, two_), (two_, two_)]),
        ] {
            let refused = step.collective(&world, kind, pairs);
            assert!(
                matches!(refused, Err(RuntimeError::Collective(_))),
                "{kind:?}: {refused:?}"
            );
        }
        // One that gives twice, a rank there is none of, one too few, and tensors that are not alike.
        for (from, pair) in [
            (&[Some(0), Some(0)][..], (two_, halves)),
            (&[Some(2), None], (two_, two_)),
            (&[Some(0)], (two_, two_)),
            (&[Some(1), Some(0)], (two_, four_)),
            (&[Some(1), Some(0)], (two_, two_)),
        ] {
            let refused = step.permute(&world, from, &[pair]);
            assert!(
                matches!(refused, Err(RuntimeError::Collective(_))),
                "{from:?}: {refused:?}"
            );
        }
        // What the first pair writes is read by the second, on whichever rank does either.
        let chained = [(three, too), (too, unlike)];
        let refused = step.permute(&world, &[None, Some(0)], &chained);
        assert!(
            matches!(refused, Err(RuntimeError::Collective(_))),
            "{refused:?}"
        );
        let refused = step.collective(&world, Collective::Permute(0), &[(two_, three)]);
        assert!(matches!(refused, Err(RuntimeError::Collective(_))));
        // A step that goes on after what was refused has nothing of it.
        let mut others = Step::new();
        let kept = rank.words(&[5, 6]);
        let kept_ = others.tensor(&kept);
        let four_too = others.tensor(&four);
        let refused = others.permute(&world, &[None, Some(0)], &[(four_too, kept_)]);
        assert!(
            matches!(refused, Err(RuntimeError::Collective(_))),
            "{refused:?}"
        );
        let copy = others.tensor(&rank.words(&[0; 2]));
        others.copy(kept_, copy).unwrap();
        let mut graph = rank.compile(others).unwrap();
        rank.replay(&mut graph);
        assert_eq!(rank.read(&kept), [5, 6]);

        step.collective(&world, scatter, &[(four_, two_)]).unwrap();
        // Alone, no rank can know what the others do.
        let alone = rank.gpu.compile(&mut rank.stream, step).map(drop);
        assert!(matches!(alone, Err(RuntimeError::Alone)), "{alone:?}");

        // In place, it reads what nothing has written.
        let mut unwritten = Step::new();
        let word = unwritten.workspace(BufferDType::U32, &[1]).unwrap();
        unwritten.collective(&world, SUM, &[(word, word)]).unwrap();
        let refused = rank.compile(unwritten).map(drop);
        let expected = PlanError::ReadBeforeWrite { op: 0, tensor: 0 };
        assert!(
            matches!(refused, Err(RuntimeError::Plan(error)) if error == expected),
            "{refused:?}"
        );

        // Two tensors that share a word, which no one kind can write and read at once.
        let bytes = four.storage().slice_bytes(4, 8).unwrap();
        // SAFETY: this test's work is all on one stream, and any bytes are words.
        let part = unsafe { Tensor::from_storage(BufferDType::U32, &[2], bytes) }.unwrap();
        let mut shared = Step::new();
        let [four_, part] = [&four, &part].map(|tensor| shared.tensor(tensor));
        shared
            .collective(&world, scatter, &[(four_, part)])
            .unwrap();
        let refused = rank.compile(shared).map(drop);
        assert!(
            matches!(refused, Err(RuntimeError::Buffers(_))),
            "{refused:?}"
        );

        // The communicator of another `Gpu`, which would not know of this one's collectives.
        let again = Gpu::open(rank.number).unwrap();
        let mut elsewhere = Step::new();
        let word = elsewhere.tensor(&two);
        elsewhere.collective(&world, SUM, &[(word, word)]).unwrap();
        let mut stream = again.stream().unwrap();
        let refused = again.compile_among(&mut stream, elsewhere, |mine| rank.exchange(mine));
        assert_driver_error(
            refused.map(drop),
            sys::cudaError_enum_CUDA_ERROR_INVALID_CONTEXT,
        );
        // Ranks without this one, and with one twice.
        for ranks in [[5, 6], [0, 0], [1, 1]] {
            let refused = rank
                .gpu
                .join(&CommunicatorId::from_bytes(&[0; _]), &ranks, rank.number)
                .map(drop);
            assert!(
                matches!(refused, Err(RuntimeError::Ranks(_))),
                "{refused:?}"
            );
        }
    });
    drop(driver);
}

/// When `cuGraphLaunch` blocks on GPFIFO backpressure until an in-graph collective/barrier meets
/// its peer GPU (modeled by `stand_in_blocking_graph_launch`), `Rendezvous::submit` must enqueue
/// every local rank concurrently on its own thread instead of serializing `cuGraphLaunch`.
#[test]
fn rendezvous_enqueues_ranks_concurrently_under_blocking_graph_launch() {
    let mut driver = Driver::take();
    let order = Arc::new(Mutex::new(()));
    let mut gpus = Vec::new();
    let mut streams = Vec::new();
    for dev in 0..2 {
        let gpu = Gpu::open(dev).unwrap();
        let stream = Arc::new(Mutex::new(gpu.stream().unwrap()));
        gpus.push(gpu);
        streams.push(stream);
    }
    let id = CommunicatorId::new().unwrap();
    let comms: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = gpus
            .iter()
            .enumerate()
            .map(|(r, gpu)| s.spawn(move || gpu.join(&id, &[0, 1], r).unwrap()))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    struct ResetBlocking<'a> {
        driver: &'a Driver,
        id: CommunicatorId,
    }
    impl Drop for ResetBlocking<'_> {
        fn drop(&mut self) {
            self.driver.set_blocking_launch_world(&self.id, false);
        }
    }
    driver.set_blocking_launch_world(&id, true);
    let blocking_guard = ResetBlocking { driver: &driver, id };
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for (r, (gpu, stream)) in gpus.iter().zip(&streams).enumerate() {
        let mut guard = stream.lock().unwrap();
        inputs.push(gpu.from_host(&mut guard, BufferDType::U32, &[2], &[r as u32 + 1, 10]).unwrap());
        outputs.push(gpu.zeros(&mut guard, BufferDType::U32, &[2]).unwrap());
    }
    let mut graphs: Vec<Graph> = {
        let (tx0, rx0) = std::sync::mpsc::channel::<Vec<u8>>();
        let (tx1, rx1) = std::sync::mpsc::channel::<Vec<u8>>();
        let channels = [(tx0, rx1), (tx1, rx0)];
        std::thread::scope(|s| {
            let handles: Vec<_> = channels
                .into_iter()
                .enumerate()
                .map(|(r, (tx, rx))| {
                    let gpu = &gpus[r];
                    let comm = &comms[r];
                    let inp = &inputs[r];
                    let out = &outputs[r];
                    let stream = &streams[r];
                    s.spawn(move || {
                        let mut step = Step::new();
                        let (vi, vo) = (step.tensor(inp), step.tensor(out));
                        // One rank has an empty graph before its callback,
                        // the other after it. Both reach the same collective.
                        if r == 1 { step.transfer(1, None, true).unwrap(); }
                        step.collective(comm, SUM, &[(vi, vo)]).unwrap();
                        if r == 0 { step.transfer(1, None, true).unwrap(); }
                        let mut st = stream.lock().unwrap();
                        gpu.compile_among(&mut st, step, |mine| {
                            tx.send(mine.to_vec()).unwrap();
                            let other = rx.recv().unwrap();
                            Ok(if r == 0 { vec![mine.to_vec(), other] } else { vec![other, mine.to_vec()] })
                        })
                        .unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };
    {
        let mut refs: Vec<&mut Graph> = graphs.iter_mut().collect();
        Graph::coordinate(&mut refs).unwrap();
    }
    struct NoopHost;
    impl Host for NoopHost {
        fn send(&self, _: i64, _: &[u8]) -> Result<(), String> { Ok(()) }
        fn receive(&self, _: i64, _: &mut [u8]) -> Result<(), String> { unreachable!() }
    }
    let host = NoopHost;
    let rendezvous = Arc::new(rime_runtime::Rendezvous::new(order, streams.clone(), || {}));
    std::thread::scope(|s| {
        for (r, ((graph, out), stream)) in graphs.iter_mut().zip(&outputs).zip(&streams).enumerate() {
            let rendezvous = &rendezvous;
            let host = &host;
            s.spawn(move || {
                // SAFETY: exclusive graph, output, and stream access for this test replay.
                let mut guard = unsafe {
                    Stream::replay_hosted(stream, graph, &[], Some(host), Some((rendezvous, r)))
                }
                .unwrap();
                assert_eq!(out.to_host::<u32>(&mut guard).unwrap(), [3, 20], "rank {r}");
            });
        }
    });
    drop(blocking_guard);
    drop((rendezvous, graphs, outputs, inputs, comms, streams, gpus));
    assert_sound(&mut driver);
}

/// Uneven SPMD groups inside `repeat_while` (ranks 0..1 running a subgroup collective while
/// singleton rank 2 lowers to a local copy) must pre-agree `may_host` before workspace allocation
/// and cut synchronization, avoiding unequal `BUILT` packet lengths and sharing hazards.
#[test]
fn uneven_subgroup_repeat_while_agrees_on_potential_host_cuts() {
    let mut driver = Driver::take();
    for reach_out in [0, 0b01] {
        driver.set(b"stand_in_reach_out", reach_out);
        on_ranks(3, |mut rank| {
            rank.gpu.share_workspace().unwrap();
            let pair = rank.join(&[&[0, 1]]).remove(0);
            let [own, flag] = [(); 2].map(|()| rank.words(&[0]));
            let mut step = Step::new();
            let [v_own, v_flag] = [&own, &flag].map(|t| step.tensor(t));
            let ws = step.workspace(BufferDType::U32, &[1]).unwrap();
            step.copy(v_own, ws).unwrap();
            if let Some(comm) = &pair {
                step.collective(comm, MAX, &[(ws, v_flag)]).unwrap();
            } else {
                step.copy(ws, v_flag).unwrap();
            }
            step.repeat_while(v_flag, |body| {
                if let Some(comm) = &pair {
                    body.collective(comm, MAX, &[(ws, v_flag)])
                } else {
                    body.copy(ws, v_flag)
                }
            })
            .unwrap();
            let mut graph = rank.compile(step).unwrap();
            assert_eq!(graph.waits_for_host(), reach_out != 0, "rank {} reach_out={reach_out}", rank.number);
            rank.replay(&mut graph);
            assert_eq!(rank.read(&flag), [0]);
        });
    }
    driver.set(b"stand_in_reach_out", 0);
    assert_sound(&mut driver);
}

/// Stand-alone `Step::peer_permute` must intern its full `from[]` permutation in the collective
/// schedule so matching ranks compile cleanly (even without a preceding NCCL `permute`) and
/// ranks with mismatched `from[]` permutations are rejected by schedule agreement.
#[test]
fn peer_permute_interns_permutation_and_rejects_rank_mismatch() {
    let mut driver = Driver::take();
    // 1. Matching stand-alone `peer_permute` compiles cleanly with no preceding NCCL permute.
    on_ranks(2, |mut rank| {
        let world = rank.world();
        let src = rank.words(&[10 + rank.number as u32, 20 + rank.number as u32]);
        let dst = rank.words(&[0, 0]);
        let mut step = Step::new();
        let (vs, vd) = (step.tensor(&src), step.tensor(&dst));
        step.peer_permute(&world, &[Some(1), Some(0)], &[(vs, vd)]).unwrap();
        let graph = rank.compile(step).unwrap();
        assert!(!graph.waits_for_host());
    });
    // 2. Mismatched `from[]` across ranks must fail schedule verification (`RuntimeError::Ranks`).
    on_ranks(2, |mut rank| {
        let world = rank.world();
        let src = rank.words(&[1, 2]);
        let dst = rank.words(&[0, 0]);
        let mut step = Step::new();
        let (vs, vd) = (step.tensor(&src), step.tensor(&dst));
        let from = if rank.number == 0 {
            [Some(1), Some(0)]
        } else {
            [Some(0), Some(1)]
        };
        step.peer_permute(&world, &from, &[(vs, vd)]).unwrap();
        let res = rank.compile(step).map(drop);
        assert!(matches!(res, Err(RuntimeError::Disagreement(_))), "rank {} expected Disagreement mismatch, got {res:?}", rank.number);
    });
    assert_sound(&mut driver);
}

/// Multi-rank `if_else` conditional and `repeat_dynamic_count` loops containing collectives agree
/// when controlled by a shared `AllReduce` word, execute both `then` (SUM) and `else` (MAX) arms
/// accurately, and reject arm-index mismatches across ranks.
#[test]
fn multi_rank_conditional_and_dynamic_count_collectives_verify_agreement() {
    let mut driver = Driver::take();
    // 1. Matched AllReduce-governed `if_else` (SUM vs MAX) + `repeat_dynamic_count` across 2 ranks.
    on_ranks(2, |mut rank| {
        let own = rank.number as u32;
        let world = rank.world();
        let mut step = Step::new();
        let flag_arg = step.argument(BufferDType::U32, &[1]).unwrap();
        let data_arg = step.argument(BufferDType::U32, &[2]).unwrap();
        let out_arg = step.argument(BufferDType::U32, &[2]).unwrap();
        let flag_ws = step.workspace(BufferDType::U32, &[1]).unwrap();
        let data_ws = step.workspace(BufferDType::U32, &[2]).unwrap();
        let out_ws = step.workspace(BufferDType::U32, &[2]).unwrap();
        let lim_ws = step.workspace(BufferDType::U32, &[1]).unwrap();
        step.copy(flag_arg, flag_ws).unwrap();
        step.copy(data_arg, data_ws).unwrap();
        step.collective(&world, SUM, &[(flag_ws, flag_ws)]).unwrap();
        step.if_else(
            flag_ws,
            |then_s| then_s.collective(&world, SUM, &[(data_ws, out_ws)]),
            |else_s| else_s.collective(&world, MAX, &[(data_ws, out_ws)]),
        )
        .unwrap();
        step.collective(&world, SUM, &[(flag_ws, lim_ws)]).unwrap();
        step.repeat_dynamic_count(lim_ws, None, |body| {
            body.collective(&world, SUM, &[(out_ws, out_ws)])
        })
        .unwrap();
        step.copy(out_ws, out_arg).unwrap();
        let mut graph = rank.compile(step).unwrap();

        // When flag=0 on both ranks: `AllReduce(Sum) = 0` -> else arm (`MAX([10,20], [30,5]) = [30, 20]`),
        // and dynamic loop `lim=0` runs 0 turns -> output `[30, 20]`.
        let f0 = rank.words(&[0]);
        let d = rank.words(if own == 0 { &[10, 20] } else { &[30, 5] });
        let out0 = rank.words(&[0, 0]);
        rank.stream.replay_with(&mut graph, &[&f0, &d, &out0], None).unwrap();
        assert_eq!(rank.read(&out0), [30, 20]);

        // When flag=1 on rank 0, 0 on rank 1: `AllReduce(Sum) = 1` -> then arm (`SUM = [40, 25]`),
        // then `lim = AllReduce(Sum, [1, 1]) = 2` turns of doubling (`* 2 * 2 = * 4`) -> `[160, 100]`.
        let f1 = rank.words(&[u32::from(own == 0)]);
        let out1 = rank.words(&[0, 0]);
        rank.stream.replay_with(&mut graph, &[&f1, &d, &out1], None).unwrap();
        assert_eq!(rank.read(&out1), [160, 100]);
    });
    // 2. Arm-index and cross-kind mismatches (`then` vs `else`, `if_else` vs `switch`,
    //    `repeat_dynamic_count` vs `if_nonzero`) must all be rejected with `Disagreement`.
    let check_disagrees = |label: &str, build: &(dyn Fn(usize, &mut Step, &Communicator, Value, Value) + Sync)| {
        on_ranks(2, |mut rank| {
            let world = rank.world();
            let (flag_t, data_t) = (rank.words(&[1]), rank.words(&[1, 2]));
            let mut step = Step::new();
            let (flag_ws, data_ws) = (step.tensor(&flag_t), step.tensor(&data_t));
            step.collective(&world, SUM, &[(flag_ws, flag_ws)]).unwrap();
            build(rank.number, &mut step, &world, flag_ws, data_ws);
            let res = rank.compile(step).map(drop);
            assert!(
                matches!(res, Err(RuntimeError::Disagreement(_))),
                "rank {} expected Disagreement on {label}, got {res:?}",
                rank.number
            );
        });
    };
    check_disagrees("mismatched conditional arm indices", &|r, step, world, flag, data| {
        if r == 0 {
            step.if_else(flag, |s| s.collective(world, SUM, &[(data, data)]), |_| Ok(())).unwrap();
        } else {
            step.if_else(flag, |_| Ok(()), |s| s.collective(world, SUM, &[(data, data)])).unwrap();
        }
    });
    check_disagrees("IfElse vs Switch arm 0", &|r, step, world, flag, data| {
        if r == 0 {
            step.if_else(flag, |s| s.collective(world, SUM, &[(data, data)]), |_| Ok(())).unwrap();
        } else {
            let mut a0 = |s: &mut Step| s.collective(world, SUM, &[(data, data)]);
            let mut a1 = |_s: &mut Step| Ok(());
            step.switch(flag, &mut [&mut a0, &mut a1]).unwrap();
        }
    });
    check_disagrees("DynamicCount vs OnceIf", &|r, step, world, flag, data| {
        if r == 0 {
            step.repeat_dynamic_count(flag, None, |b| b.collective(world, SUM, &[(data, data)])).unwrap();
        } else {
            step.if_nonzero(flag, |b| b.collective(world, SUM, &[(data, data)])).unwrap();
        }
    });
    // 3. `repeat_dynamic_count` with unagreed pre-loop `early_exit` or body-mutated `limit` -> `OwnWord`.
    on_ranks(2, |mut rank| {
        let world = rank.world();
        let (lim_t, early_t, data_t) = (rank.words(&[2]), rank.words(&[0]), rank.words(&[1, 2]));
        let mut step = Step::new();
        let (lim_ws, early_ws, data_ws) = (step.tensor(&lim_t), step.tensor(&early_t), step.tensor(&data_t));
        step.collective(&world, SUM, &[(lim_ws, lim_ws)]).unwrap();
        step.repeat_dynamic_count(lim_ws, Some(early_ws), |b| {
            b.collective(&world, SUM, &[(data_ws, data_ws)])?;
            b.collective(&world, SUM, &[(early_ws, early_ws)])
        })
        .unwrap();
        assert!(matches!(rank.compile(step), Err(RuntimeError::OwnWord)));
        let mut step2 = Step::new();
        let (lim_ws2, data_ws2) = (step2.tensor(&lim_t), step2.tensor(&data_t));
        step2.collective(&world, SUM, &[(lim_ws2, lim_ws2)]).unwrap();
        step2
            .repeat_dynamic_count(lim_ws2, None, |b| {
                b.zero(lim_ws2)?;
                b.collective(&world, SUM, &[(data_ws2, data_ws2)])
            })
            .unwrap();
        assert!(matches!(rank.compile(step2), Err(RuntimeError::OwnWord)));
    });
    assert_sound(&mut driver);
}
