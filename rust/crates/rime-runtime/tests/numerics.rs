//! Runs kernels `rime-ptx` emits on the CUDA device the process sees, and checks the numbers they
//! compute. The device may be a GPU or an emulated one; `sh test.sh` runs the tests that need neither.

mod common;
#[path = "numerics/attention.rs"]
mod attention;
#[path = "numerics/products.rs"]
mod products;
#[path = "numerics/recurrence.rs"]
mod recurrence;
#[path = "numerics/rows.rs"]
mod rows;
#[path = "numerics/sorting.rs"]
mod sorting;

use std::time::{Duration, Instant};

use common::ranks::{Rank, on_ranks};
use common::{CLUSTERED, SPLIT_K, epilogue, gemm, image, load, rmsnorm};
use rime_facts::TargetSm;
use rime_ptx::codegen::loops::{self, Binary, Buffer, Index, Loops, Node, Part, Store, Ty};
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_runtime::cuda_core::{DriverError, sys};
use rime_runtime::{BufferDType, Gpu, Kernel, Ragged, RuntimeError, Scalar, Step, Stream, Tensor};

/// A GEMM whose rows start an odd number of elements apart, so that threads load them and not TMA.
const STAGED: [u64; 3] = [256, 128, 129];

/// Rows of `k` integers from -3 to 3, other ones for each seed.
fn matrix(rows: u64, k: usize, seed: usize) -> Vec<i32> {
    (0..rows as usize * k)
        .map(|i| ((i * 31 + i / k * 17 + seed) % 7) as i32 - 3)
        .collect()
}

/// `a @ b.T`, of rows of `k`.
fn product(a: &[i32], b: &[i32], k: usize) -> Vec<f32> {
    let dot = |a: &[i32], b: &[i32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<i32>() as f32;
    let row = |a| b.chunks(k).map(move |b| dot(a, b));
    a.chunks(k).flat_map(row).collect()
}

fn device() -> (Gpu, Stream, TargetSm) {
    let gpu = Gpu::open(0).unwrap();
    let stream = gpu.stream().unwrap();
    let target = match gpu.context().compute_capability().unwrap() {
        (8, _) => TargetSm::Sm80,
        (9, 0) => TargetSm::Sm90a,
        (10, 0) => TargetSm::Sm100a,
        (10, 3) => TargetSm::Sm103a,
        (12, 0) => TargetSm::Sm120a,
        other => panic!("no Rime target for compute capability {other:?}"),
    };
    (gpu, stream, target)
}

/// `values` on the device, in BF16.
fn upload(gpu: &Gpu, stream: &mut Stream, dims: &[u64], values: &[f32]) -> Tensor {
    let bf16: Vec<u16> = values.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
    gpu.from_host(stream, BufferDType::Bf16, dims, &bf16).unwrap()
}

fn sizes(dims: &[usize]) -> Vec<u64> {
    dims.iter().map(|dim| *dim as u64).collect()
}

/// What a tensor of BF16 or F32 holds, in F32.
fn values(stream: &mut Stream, tensor: &Tensor) -> Vec<f32> {
    match tensor.contract().dtype {
        BufferDType::Bf16 => {
            let bf16 = tensor.to_host::<u16>(stream).unwrap();
            bf16.iter().map(|x| f32::from_bits(u32::from(*x) << 16)).collect()
        }
        _ => tensor.to_host(stream).unwrap(),
    }
}

/// Whether `got` is within `share` of the largest element of `want`, everywhere.
fn assert_near(what: &str, got: &[f32], want: &[f64], share: f64) {
    assert_eq!(got.len(), want.len(), "{what}");
    let largest = want.iter().fold(0.0f64, |most, x| most.max(x.abs()));
    for (at, (got, want)) in got.iter().zip(want).enumerate() {
        let off = (f64::from(*got) - want).abs();
        assert!(off <= share * largest, "{what}: element {at} is {got}, not {want}, of at most {largest}");
    }
}

/// Each rank's updates of its rows land in the result of the rank each is for, where the update says, written into the
/// others' memory between two collectives, their devices waiting for each other: one rank alone, its own only peer,
/// then as many as there are devices, from two up to four.
/// Rows of sixteen bytes are moved sixteen at a time, of twelve four, and of five one; their offsets and sizes are
/// integers of four bytes with a sign, two without, and eight.
#[test]
fn a_ragged_all_to_all_lands_each_ranks_rows_where_they_say() {
    const EACH: usize = 2;
    let devices = rime_runtime::cuda_core::Context::device_count().unwrap();
    let start = |d: usize, i: usize| ((d + 2 * i) % 3) as i32;
    let size = |d: usize, i: usize| ((d + i) % 3) as i32;
    let land = |d: usize, i: usize| ((d * EACH + i % EACH) * 2) as i32;
    // Once, and in a loop of three turns run twice, where its devices meet each turn of each run.
    let kinds = [(16_usize, 4, true, None), (12, 2, false, None), (5, 8, true, Some(3))];
    let all = usize::try_from(devices).unwrap().clamp(2, 4);
    let runs = [1, all].into_iter().flat_map(|ranks| kinds.map(|kind| (ranks, kind)));
    for (ranks, (row_bytes, index_bytes, signed, turns)) in runs {
        let (rows, landing, updates) = (4, 16, ranks * EACH);
        let index = rime_runtime::Index { bytes: index_bytes, signed };
        let byte = |d: usize, at: usize| (d * 64 + at % 61) as u8;
        let mut want = vec![vec![0xee_u8; landing * row_bytes]; ranks];
        for (to, want) in want.iter_mut().enumerate() {
            for from in 0..ranks {
                for i in to * EACH..(to + 1) * EACH {
                    let (first, into) = (start(from, i) as usize * row_bytes, land(from, i) as usize * row_bytes);
                    for at in 0..size(from, i) as usize * row_bytes {
                        want[into + at] = byte(from, first + at);
                    }
                }
            }
        }
        let found = on_ranks(ranks, |mut rank| {
            let d = rank.number;
            let among = (ranks > 1).then(|| rank.world());
            let bytes = |rank: &mut Rank, data: &[u8]| {
                rank.gpu.from_host(&mut rank.stream, BufferDType::U8, &[data.len() as u64], data).unwrap()
            };
            let operand = bytes(&mut rank, &(0..rows * row_bytes).map(|at| byte(d, at)).collect::<Vec<u8>>());
            let output = bytes(&mut rank, &vec![0xee; landing * row_bytes]);
            let result = bytes(&mut rank, &vec![0; landing * row_bytes]);
            let indices = |rank: &mut Rank, of: &dyn Fn(usize, usize) -> i32| {
                let numbers: Vec<u8> = (0..updates)
                    .flat_map(|i| i64::from(of(d, i)).to_le_bytes()[..usize::from(index_bytes)].to_vec())
                    .collect();
                bytes(rank, &numbers)
            };
            let offsets = [indices(&mut rank, &start), indices(&mut rank, &size), indices(&mut rank, &land)];
            let mut step = Step::new();
            let ragged = Ragged {
                operand: step.tensor(&operand),
                output: step.tensor(&output),
                offsets: [step.tensor(&offsets[0]), step.tensor(&offsets[1]), step.tensor(&offsets[2])],
                indices: [index; 3],
                result: step.tensor(&result),
                row_bytes: row_bytes as u64,
            };
            match turns {
                None => step.ragged_all_to_all(among.as_ref(), ragged).unwrap(),
                Some(turns) => step.repeat(turns, |step| step.ragged_all_to_all(among.as_ref(), ragged)).unwrap(),
            }
            let mut graph = rank.compile(step).unwrap();
            for _ in 0..turns.map_or(1, |_| 2) {
                rank.replay(&mut graph);
            }
            result.to_host::<u8>(&mut rank.stream).unwrap()
        });
        assert_eq!(found, want, "rows of {row_bytes} bytes among {ranks} ranks, in {turns:?} turns");
    }

    // Multi-stripe (`stripes = 2`) + 4x-unrolled (`VECTORS4`) + odd tail (`VECTORS_TAIL`) +
    // empty-update (`EARLY_EXIT`) parity across 2 ranks for BOTH `Route::Indexed` (`ragged_all_to_all`)
    // and `Route::Uniform` (`Step::distribute` `AllGather` + `AllToAll`) at 34,048 B (`2 * 16 KiB + 1,280 B`).
    let (row_bytes, total_rows, send_rows, tail_rows) = (64usize, 532usize, 532usize, 0usize);
    let part_bytes = total_rows * row_bytes; // 34,048 B
    let ranks = 2usize;
    let byte = |d: usize, at: usize| ((d * 73 + at * 13 + (at >> 8)) & 0xff) as u8;
    let a2a_byte = |from: usize, to: usize, at: usize| ((from * 97 + to * 41 + at * 7 + (at >> 8)) & 0xff) as u8;
    let want_ragged: Vec<Vec<u8>> = (0..ranks)
        .map(|to| (0..part_bytes).map(|at| byte(1 - to, at)).collect())
        .collect();
    let want_ag: Vec<Vec<u8>> = (0..ranks)
        .map(|_| (0..ranks).flat_map(|src_r| (0..part_bytes).map(move |at| byte(src_r, at))).collect())
        .collect();
    let want_a2a: Vec<Vec<u8>> = (0..ranks)
        .map(|to| (0..ranks).flat_map(|src_r| (0..part_bytes).map(move |at| a2a_byte(src_r, to, at))).collect())
        .collect();
    let found = on_ranks(ranks, |mut rank| {
        let d = rank.number;
        let among = rank.world();
        let make_bytes = |rank: &mut Rank, data: &[u8]| {
            rank.gpu.from_host(&mut rank.stream, BufferDType::U8, &[data.len() as u64], data).unwrap()
        };
        let operand = make_bytes(&mut rank, &(0..part_bytes).map(|at| byte(d, at)).collect::<Vec<u8>>());
        let output = make_bytes(&mut rank, &vec![0xee; part_bytes]);
        let result = make_bytes(&mut rank, &vec![0; part_bytes]);
        let ag_out = make_bytes(&mut rank, &vec![0; ranks * part_bytes]);
        let a2a_in_bytes: Vec<u8> = (0..ranks)
            .flat_map(|to| (0..part_bytes).map(move |at| a2a_byte(d, to, at)))
            .collect();
        let a2a_in = make_bytes(&mut rank, &a2a_in_bytes);
        let a2a_out = make_bytes(&mut rank, &vec![0; ranks * part_bytes]);
        let i32_buf = |rank: &mut Rank, vals: &[i32]| {
            let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            make_bytes(rank, &raw)
        };
        // Rank `d` sends 0 rows to itself (`EARLY_EXIT`) and `send_rows` (`34,048 B`) to `1 - d`.
        let sizes = if d == 0 { [tail_rows as i32, send_rows as i32] } else { [send_rows as i32, tail_rows as i32] };
        let offsets = [i32_buf(&mut rank, &[0, 0]), i32_buf(&mut rank, &sizes), i32_buf(&mut rank, &[0, 0])];
        let mut step = Step::new();
        let v_op = step.tensor(&operand);
        let ragged = Ragged {
            operand: v_op,
            output: step.tensor(&output),
            offsets: [step.tensor(&offsets[0]), step.tensor(&offsets[1]), step.tensor(&offsets[2])],
            indices: [rime_runtime::Index { bytes: 4, signed: true }; 3],
            result: step.tensor(&result),
            row_bytes: row_bytes as u64,
        };
        step.ragged_all_to_all(Some(&among), ragged).unwrap();
        let (v_ag_out, v_a2a_in, v_a2a_out) = (step.tensor(&ag_out), step.tensor(&a2a_in), step.tensor(&a2a_out));
        step.distribute(&among, rime_runtime::Collective::AllGather, [(v_op, v_ag_out)]).unwrap();
        step.distribute(&among, rime_runtime::Collective::AllToAll, [(v_a2a_in, v_a2a_out)]).unwrap();
        let mut graph = rank.compile(step).unwrap();
        rank.replay(&mut graph);
        (
            result.to_host::<u8>(&mut rank.stream).unwrap(),
            ag_out.to_host::<u8>(&mut rank.stream).unwrap(),
            a2a_out.to_host::<u8>(&mut rank.stream).unwrap(),
        )
    });
    for r in 0..ranks {
        assert_eq!(found[r].0, want_ragged[r], "rank {r} multi-stripe 4x-unrolled ragged_all_to_all + tail");
        assert_eq!(found[r].1, want_ag[r], "rank {r} multi-stripe 4x-unrolled distribute AllGather + tail");
        assert_eq!(found[r].2, want_a2a[r], "rank {r} multi-stripe 4x-unrolled distribute AllToAll + tail");
    }
}

/// Direct NVLink `peer_reduce` (`ReduceScatter` & `AllReduce` across `F32`, `Bf16`, `F16`, `S32`,
/// `U32` and `Sum`/`Max`/`Min`, with both 16B vectorized body and odd scalar tail plus in-place
/// `AllReduce` staging) and `peer_permute` (including `None` zero-fill) match exact references.
#[test]
fn peer_reduce_and_permute_match_exact_references_on_device() {
    use rime_runtime::{Collective, Reduction};

    let f32_to_bf16 = |x: f32| -> u16 {
        let bits = x.to_bits();
        if (bits & 0x7fff_ffff) > 0x7f80_0000 {
            return ((bits >> 16) | 0x0040) as u16;
        }
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    };
    let bf16_to_f32 = |h: u16| f32::from_bits(u32::from(h) << 16);

    let ranks = 2usize;
    let slice_n = 13usize; // 13 = 3 * 4 + 1 (exercises 16B vector + odd scalar tail for 32-bit)
    let half_n = 21usize; // 21 = 2 * 8 + 5 (exercises 16B vector + 5-elem scalar tail for 16-bit)

    let f32_inputs: Vec<Vec<f32>> = (0..ranks)
        .map(|r| (0..ranks * slice_n).map(|i| ((r as i32 * 5 + i as i32 * 3) % 19 - 9) as f32 * 0.25).collect())
        .collect();
    let bf16_inputs: Vec<Vec<u16>> = (0..ranks)
        .map(|r| {
            (0..ranks * half_n)
                .map(|i| f32_to_bf16(((r as i32 * 7 + i as i32 * 2) % 17 - 8) as f32 * 0.5))
                .collect()
        })
        .collect();
    // Exact IEEE-754 binary16 values (small half-integers representable identically in f16 and f32).
    let f32_to_f16 = |x: f32| -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x7fffff;
        if exp == 0 {
            sign
        } else {
            let h_exp = (exp - 127 + 15) as u16;
            sign | (h_exp << 10) | ((frac >> 13) as u16)
        }
    };
    let f16_to_f32 = |h: u16| -> f32 {
        let sign = (u32::from(h & 0x8000)) << 16;
        let exp = u32::from((h >> 10) & 0x1f);
        let frac = u32::from(h & 0x03ff);
        if exp == 0 && frac == 0 {
            f32::from_bits(sign)
        } else {
            f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
        }
    };
    let f16_inputs: Vec<Vec<u16>> = (0..ranks)
        .map(|r| {
            (0..ranks * half_n)
                .map(|i| f32_to_f16(((r as i32 * 5 + i as i32 * 3) % 13 - 6) as f32 * 0.5))
                .collect()
        })
        .collect();
    let s32_inputs: Vec<Vec<i32>> = (0..ranks)
        .map(|r| (0..slice_n).map(|i| (r as i32 * 11 - i as i32 * 7) * if i % 2 == 0 { 1 } else { -1 }).collect())
        .collect();
    let u32_inputs: Vec<Vec<u32>> = (0..ranks)
        .map(|r| (0..slice_n).map(|i| r as u32 * 100 + i as u32 * 17 + 3).collect())
        .collect();
    let perm_inputs: Vec<Vec<u8>> = (0..ranks)
        .map(|r| (0..100).map(|i| ((r * 53 + i * 11 + 7) & 0xff) as u8).collect())
        .collect();

    let got = on_ranks(ranks, |mut rank| {
        let r = rank.number;
        let among = rank.world();

        let f32_in = rank.gpu.from_host(&mut rank.stream, BufferDType::F32, &[(ranks * slice_n) as u64], &f32_inputs[r]).unwrap();
        let f32_rs = rank.gpu.zeros(&mut rank.stream, BufferDType::F32, &[slice_n as u64]).unwrap();
        let f32_ar_ip = rank.gpu.from_host(&mut rank.stream, BufferDType::F32, &[slice_n as u64], &f32_inputs[r][..slice_n]).unwrap();

        let bf16_in = rank.gpu.from_host(&mut rank.stream, BufferDType::Bf16, &[(ranks * half_n) as u64], &bf16_inputs[r]).unwrap();
        let bf16_rs = rank.gpu.zeros(&mut rank.stream, BufferDType::Bf16, &[half_n as u64]).unwrap();
        let f16_in = rank.gpu.from_host(&mut rank.stream, BufferDType::F16, &[(ranks * half_n) as u64], &f16_inputs[r]).unwrap();
        let f16_rs = rank.gpu.zeros(&mut rank.stream, BufferDType::F16, &[half_n as u64]).unwrap();

        let s32_in = rank.gpu.from_host(&mut rank.stream, BufferDType::S32, &[slice_n as u64], &s32_inputs[r]).unwrap();
        let s32_ar_max = rank.gpu.zeros(&mut rank.stream, BufferDType::S32, &[slice_n as u64]).unwrap();
        let u32_in = rank.gpu.from_host(&mut rank.stream, BufferDType::U32, &[slice_n as u64], &u32_inputs[r]).unwrap();
        let u32_ar_min = rank.gpu.zeros(&mut rank.stream, BufferDType::U32, &[slice_n as u64]).unwrap();

        let perm_in = rank.gpu.from_host(&mut rank.stream, BufferDType::U8, &[100], &perm_inputs[r]).unwrap();
        let perm_swap = rank.gpu.zeros(&mut rank.stream, BufferDType::U8, &[100]).unwrap();
        let perm_one = rank.gpu.from_host(&mut rank.stream, BufferDType::U8, &[100], &[0xaau8; 100]).unwrap();

        // U32 peer_reduce(AllReduce(Sum)) driving `repeat_while`: verifies `schedule.rs`
        // recognizes `Route::Reduce { kind: AllReduce(_), output, .. }` as a shared loop flag.
        let loop_seed = rank.gpu.from_host(&mut rank.stream, BufferDType::U32, &[1], &[if r == 0 { 1u32 } else { 0u32 }]).unwrap();
        let loop_flag = rank.gpu.zeros(&mut rank.stream, BufferDType::U32, &[1]).unwrap();
        let loop_zero = rank.gpu.zeros(&mut rank.stream, BufferDType::U32, &[1]).unwrap();

        let mut step = Step::new();
        let (v_f32_in, v_f32_rs, v_f32_ar) = (step.tensor(&f32_in), step.tensor(&f32_rs), step.tensor(&f32_ar_ip));
        let (v_bf16_in, v_bf16_rs) = (step.tensor(&bf16_in), step.tensor(&bf16_rs));
        let (v_f16_in, v_f16_rs) = (step.tensor(&f16_in), step.tensor(&f16_rs));
        let (v_s32_in, v_s32_max) = (step.tensor(&s32_in), step.tensor(&s32_ar_max));
        let (v_u32_in, v_u32_min) = (step.tensor(&u32_in), step.tensor(&u32_ar_min));
        let (v_pin, v_pswap, v_pone) = (step.tensor(&perm_in), step.tensor(&perm_swap), step.tensor(&perm_one));
        let (v_lseed, v_lflag, v_lzero) = (step.tensor(&loop_seed), step.tensor(&loop_flag), step.tensor(&loop_zero));

        step.peer_reduce(&among, Collective::ReduceScatter(Reduction::Sum), [(v_f32_in, v_f32_rs)]).unwrap();
        step.peer_reduce(&among, Collective::AllReduce(Reduction::Sum), [(v_f32_ar, v_f32_ar)]).unwrap();
        step.peer_reduce(&among, Collective::ReduceScatter(Reduction::Sum), [(v_bf16_in, v_bf16_rs)]).unwrap();
        step.peer_reduce(&among, Collective::ReduceScatter(Reduction::Sum), [(v_f16_in, v_f16_rs)]).unwrap();
        step.peer_reduce(&among, Collective::AllReduce(Reduction::Max), [(v_s32_in, v_s32_max)]).unwrap();
        step.peer_reduce(&among, Collective::AllReduce(Reduction::Min), [(v_u32_in, v_u32_min)]).unwrap();
        // Full swap: rank 0 gets rank 1, rank 1 gets rank 0.
        step.peer_permute(&among, &[Some(1), Some(0)], &[(v_pin, v_pswap)]).unwrap();
        // Partial permute: rank 0 gets None (must zero), rank 1 gets rank 0.
        step.peer_permute(&among, &[None, Some(0)], &[(v_pin, v_pone)]).unwrap();
        // Shared `peer_reduce(AllReduce(Sum))` driving a 1-turn `repeat_while`.
        step.peer_reduce(&among, Collective::AllReduce(Reduction::Sum), [(v_lseed, v_lflag)]).unwrap();
        step.repeat_while(v_lflag, |s| {
            s.peer_reduce(&among, Collective::AllReduce(Reduction::Sum), [(v_lzero, v_lflag)])
        }).unwrap();

        let mut graph = rank.compile(step).unwrap();
        assert!(!graph.waits_for_host(), "peer_reduce + peer_permute must stay Control::Device");
        rank.replay(&mut graph);

        (
            f32_rs.to_host::<f32>(&mut rank.stream).unwrap(),
            f32_ar_ip.to_host::<f32>(&mut rank.stream).unwrap(),
            bf16_rs.to_host::<u16>(&mut rank.stream).unwrap(),
            f16_rs.to_host::<u16>(&mut rank.stream).unwrap(),
            s32_ar_max.to_host::<i32>(&mut rank.stream).unwrap(),
            u32_ar_min.to_host::<u32>(&mut rank.stream).unwrap(),
            perm_swap.to_host::<u8>(&mut rank.stream).unwrap(),
            perm_one.to_host::<u8>(&mut rank.stream).unwrap(),
            loop_flag.to_host::<u32>(&mut rank.stream).unwrap(),
        )
    });

    for r in 0..ranks {
        let want_f32_rs: Vec<f32> = (0..slice_n)
            .map(|i| f32_inputs[0][r * slice_n + i] + f32_inputs[1][r * slice_n + i])
            .collect();
        assert_eq!(got[r].0, want_f32_rs, "rank {r} F32 ReduceScatter Sum");

        let want_f32_ar: Vec<f32> = (0..slice_n).map(|i| f32_inputs[0][i] + f32_inputs[1][i]).collect();
        assert_eq!(got[r].1, want_f32_ar, "rank {r} F32 in-place AllReduce Sum");

        let want_bf16_rs: Vec<u16> = (0..half_n)
            .map(|i| {
                let sum = bf16_to_f32(bf16_inputs[0][r * half_n + i]) + bf16_to_f32(bf16_inputs[1][r * half_n + i]);
                f32_to_bf16(sum)
            })
            .collect();
        assert_eq!(got[r].2, want_bf16_rs, "rank {r} BF16 ReduceScatter Sum");

        let want_f16_rs: Vec<u16> = (0..half_n)
            .map(|i| {
                let sum = f16_to_f32(f16_inputs[0][r * half_n + i]) + f16_to_f32(f16_inputs[1][r * half_n + i]);
                f32_to_f16(sum)
            })
            .collect();
        assert_eq!(got[r].3, want_f16_rs, "rank {r} F16 ReduceScatter Sum");

        let want_s32_max: Vec<i32> = (0..slice_n).map(|i| s32_inputs[0][i].max(s32_inputs[1][i])).collect();
        assert_eq!(got[r].4, want_s32_max, "rank {r} S32 AllReduce Max");

        let want_u32_min: Vec<u32> = (0..slice_n).map(|i| u32_inputs[0][i].min(u32_inputs[1][i])).collect();
        assert_eq!(got[r].5, want_u32_min, "rank {r} U32 AllReduce Min");

        assert_eq!(got[r].6, perm_inputs[1 - r], "rank {r} peer_permute swap");
        let want_partial = if r == 0 { vec![0u8; 100] } else { perm_inputs[0].clone() };
        assert_eq!(got[r].7, want_partial, "rank {r} peer_permute partial zero-fill");
        assert_eq!(got[r].8, vec![0u32], "rank {r} repeat_while driven by peer_reduce must exit at 0");
    }
}

/// The two ranks disagree on entry. Both take the body, see the
/// signed maximum and jointly exit in the same graph on every replay.
#[test]
fn peer_decisions_keep_dynamic_loops_in_the_graph() {
    let found = on_ranks(2, |mut rank| {
        let group = rank.world();
        let first = rank.words(&[rank.number as u32]);
        let value = rank.words(&[if rank.number == 0 { (-5i32) as u32 } else { 7 }]);
        let result = rank.gpu.zeros(&mut rank.stream, BufferDType::U8, &[4]).unwrap();
        let backing = rank.words(&[0, 0]);
        let sub = backing.storage().slice_bytes(1, 4).unwrap();
        // SAFETY: an initialized byte range held by the test.
        let odd = unsafe { Tensor::from_storage(BufferDType::U8, &[4], sub) }.unwrap();
        let mut step = Step::new();
        let [initial, mine] = [&first, &value].map(|v| step.tensor(v));
        let out = step.argument(BufferDType::U8, &[4]).unwrap();
        let flags = step.workspace(BufferDType::U8, &[rime_graph::ALIGN + 4]).unwrap();
        step.zero(flags).unwrap();
        let view = |step: &mut Step| step.within(flags, rime_graph::ALIGN, BufferDType::U32, &[1]).unwrap();
        let (flag, test, next) = (view(&mut step), view(&mut step), view(&mut step));
        let other = step.within(flags, 0, BufferDType::U32, &[1]).unwrap();
        let mine = step.view(mine, BufferDType::S32, &[1]).unwrap();
        let out = step.view(out, BufferDType::S32, &[1]).unwrap();
        step.zero(out).unwrap();
        step.word_maximum(&group, initial, flag).unwrap();
        step.zero(other).unwrap();
        step.repeat_while(test, |step| {
            step.word_maximum(&group, mine, out)?;
            step.zero(next)?;
            step.word_maximum(&group, flag, next)?;
            step.zero(other)
        }).unwrap();
        let mut graph = rank.compile(step).unwrap();
        assert!(!graph.waits_for_host());
        for _ in 0..3 {
            assert!(matches!(graph.ready(&[&odd]), Err(RuntimeError::Misaligned { .. })));
            rank.stream.replay_with(&mut graph, &[&result], None).unwrap();
            rank.stream.synchronize().unwrap();
        }
        let word = result.to_host::<u8>(&mut rank.stream).unwrap();
        u32::from_le_bytes(word.try_into().unwrap())
    });
    assert_eq!(found, [7, 7]);
}

/// Rank zero reaches the entry barrier alone. Stop publication pauses
/// between ranks until rank one has submitted its graph, exercising an
/// in-flight peer operation during the first cancellation phase.
#[test]
fn a_stopped_maximum_cannot_consume_a_missing_peers_word() {
    use std::sync::{Barrier, OnceLock};
    let stops = [OnceLock::new(), OnceLock::new()];
    let gate = Barrier::new(2);
    let outputs = on_ranks(2, |mut rank| {
        let world = rank.world();
        let input = rank.words(&[7]);
        let output = rank.words(&[11]);
        let mut step = Step::new();
        let (from, to) = (step.tensor(&input), step.tensor(&output));
        step.word_maximum(&world, from, to).unwrap();
        let mut graph = rank.compile(step).unwrap();
        stops[rank.number].set(graph.cancellation().unwrap()).ok().unwrap();
        rank.meet();
        if rank.number == 0 {
            rank.stream.replay(&mut graph).unwrap();
            let ordered = stops.iter().enumerate().map(|(i, cell)| {
                if i == 1 && !cell.get().unwrap().stopped() {
                    gate.wait();
                    gate.wait();
                }
                cell.get().unwrap()
            });
            rime_runtime::Cancellation::stop_all(ordered);
        } else {
            gate.wait();
            rank.stream.replay(&mut graph).unwrap();
            gate.wait();
        }
        rank.stream.synchronize().unwrap();
        rank.read(&output)
    });
    assert_eq!(outputs, [vec![0], vec![0]]);
}

/// All-reduces in a loop of a fixed number of turns, as a model's layers run them, on as many devices as there are,
/// with the NCCL there is: where it calls the host, as an emulator's does or one reaching another machine, the loop
/// is written out.
#[test]
fn ranks_add_up_their_words_in_each_turn_of_a_loop() {
    let devices = rime_runtime::cuda_core::Context::device_count().unwrap();
    let ranks = usize::try_from(devices).unwrap().clamp(2, 4);
    let found = on_ranks(ranks, |mut rank| {
        let world = rank.world();
        let sum = rank.words(&[u32::try_from(rank.number).unwrap() + 1]);
        let mut step = Step::new();
        let sum_ = step.tensor(&sum);
        let add = rime_runtime::Collective::AllReduce(rime_runtime::Reduction::Sum);
        step.repeat(3, |step| step.collective(&world, add, &[(sum_, sum_)])).unwrap();
        let mut graph = rank.compile(step).unwrap();
        rank.replay(&mut graph);
        rank.read(&sum)
    });
    // Each turn adds every rank's, which are alike after the first.
    let ranks_ = u32::try_from(ranks).unwrap();
    let all = (1..=ranks_).sum::<u32>() * ranks_.pow(2);
    assert_eq!(found, vec![vec![all]; ranks]);
}

/// Graphs of one device that run one at a time share one workspace, as large as the largest needs: each computes as by
/// itself, before, beside and after a larger one, which the workspace grows for and shrinks after.
#[test]
fn graphs_that_share_a_workspace_compute_as_by_themselves() {
    let (gpu, mut stream, _) = device();
    gpu.share_workspace().unwrap();
    let through = |stream: &mut Stream, count: u32, first: u32| {
        let words: Vec<u32> = (first..first + count).collect();
        let from = gpu.from_host(stream, BufferDType::U32, &[u64::from(count)], &words).unwrap();
        let to = gpu.zeros(stream, BufferDType::U32, &[u64::from(count)]).unwrap();
        let mut step = Step::new();
        let (from_, to_) = (step.tensor(&from), step.tensor(&to));
        let between = step.workspace(BufferDType::U32, &[u64::from(count)]).unwrap();
        step.copy(from_, between).unwrap();
        step.copy(between, to_).unwrap();
        (gpu.compile(stream, step).unwrap(), to, words)
    };
    let (mut small, small_to, small_words) = through(&mut stream, 1024, 7);
    {
        let (mut large, large_to, large_words) = through(&mut stream, 3 << 20, 11);
        stream.replay(&mut small).unwrap();
        stream.replay(&mut large).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(large_to.to_host::<u32>(&mut stream).unwrap(), large_words);
    }
    stream.replay(&mut small).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(small_to.to_host::<u32>(&mut stream).unwrap(), small_words);

    // Idle executables keep no pinned physical workspace once trimmed, and re-map cleanly at
    // the same fixed VMM address on subsequent replay.
    let (mut big, big_to, big_words) = through(&mut stream, 3 << 20, 42);
    assert!(gpu.trim_workspace().unwrap());
    assert_eq!(gpu.workspace_bytes(), Some(0));
    stream.replay(&mut big).unwrap();
    stream.synchronize().unwrap();
    assert!(gpu.workspace_bytes().unwrap() >= (3 << 20) * 4);
    assert_eq!(big_to.to_host::<u32>(&mut stream).unwrap(), big_words);
    assert!(gpu.trim_workspace().unwrap());
    assert_eq!(gpu.workspace_bytes(), Some(0));
    stream.replay(&mut big).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(big_to.to_host::<u32>(&mut stream).unwrap(), big_words);

    // Argumented graphs built via `Graph::ready` after a trim must lease the shared workspace
    // during graph construction without pinning physical memory while idle at compile time.
    assert!(gpu.trim_workspace().unwrap());
    assert_eq!(gpu.workspace_bytes(), Some(0));
    let count: u32 = 3 << 20;
    let words: Vec<u32> = (99..99 + count).collect();
    let src = gpu.from_host(&mut stream, BufferDType::U32, &[u64::from(count)], &words).unwrap();
    let dst = gpu.zeros(&mut stream, BufferDType::U32, &[u64::from(count)]).unwrap();
    let mut step = Step::new();
    let a = step.argument(BufferDType::U32, &[u64::from(count)]).unwrap();
    let b = step.argument(BufferDType::U32, &[u64::from(count)]).unwrap();
    let tmp = step.workspace(BufferDType::U32, &[u64::from(count)]).unwrap();
    step.copy(a, tmp).unwrap();
    step.copy(tmp, b).unwrap();
    let mut ready_graph = gpu.compile(&mut stream, step).unwrap();
    assert_eq!(gpu.workspace_bytes(), Some(0), "argumented compile must not map workspace while idle");
    ready_graph.ready(&[&src, &dst]).unwrap();
    assert!(gpu.workspace_bytes().unwrap() >= u64::from(count) * 4);
    assert!(gpu.trim_workspace().unwrap());
    assert_eq!(gpu.workspace_bytes(), Some(0));
    let ws_mem = gpu.workspace_memory();
    assert!(ws_mem.peak_mapped >= u64::from(count) * 4);
    assert!(ws_mem.peak_total >= ws_mem.peak_mapped + u64::from(count) * 8);
    stream.replay_with(&mut ready_graph, &[&src, &dst], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(dst.to_host::<u32>(&mut stream).unwrap(), words);
}

/// Where a graph of one rank left the shared workspace mapped in a piece too small for the buffer of a later collective,
/// that buffer is in memory of its own, in one piece: NCCL hangs registering one that spans two, where its ranks are of
/// one process. The rest of the later graph's workspace is from the workspace's first address all the same, as large as
/// the other rank's, and the earlier graph, still held, computes as by itself.
#[test]
fn ranks_sum_through_a_workspace_that_a_graph_of_one_rank_left_in_pieces() {
    let count: u32 = 3 << 18;
    let found = on_ranks(2, |mut rank| {
        rank.gpu.share_workspace().unwrap();
        let mut stream = rank.gpu.stream().unwrap();
        let small = (rank.number == 0).then(|| {
            let words: Vec<u32> = (7..7 + 1024).collect();
            let from = rank.gpu.from_host(&mut stream, BufferDType::U32, &[1024], &words).unwrap();
            let to = rank.gpu.zeros(&mut stream, BufferDType::U32, &[1024]).unwrap();
            let mut step = Step::new();
            let (from_, to_) = (step.tensor(&from), step.tensor(&to));
            let between = step.workspace(BufferDType::U32, &[1024]).unwrap();
            step.copy(from_, between).unwrap();
            step.copy(between, to_).unwrap();
            let graph = rank.gpu.compile(&mut stream, step).unwrap();
            stream.synchronize().unwrap();
            (graph, to, words)
        });
        let world = rank.world();
        let offset = u32::try_from(rank.number).unwrap();
        let from = rank.words(&(0..count).map(|at| at % 1000 + offset).collect::<Vec<u32>>());
        let to = rank.words(&vec![0; count as usize]);
        let (head, tail) = (rank.words(&(0..1024).collect::<Vec<u32>>()), rank.words(&[0; 1024]));
        let mut step = Step::new();
        let (from_, to_, head_, tail_) = (step.tensor(&from), step.tensor(&to), step.tensor(&head), step.tensor(&tail));
        // Scratch held while the buffer of the sum is written, which a plan of both has the buffer start past, across
        // the end of the piece mapped for the graph of one rank.
        let scratch = step.workspace(BufferDType::U32, &[1024]).unwrap();
        let between = step.workspace(BufferDType::U32, &[u64::from(count)]).unwrap();
        step.copy(head_, scratch).unwrap();
        step.copy(from_, between).unwrap();
        let add = rime_runtime::Collective::AllReduce(rime_runtime::Reduction::Sum);
        step.collective(&world, add, &[(between, between)]).unwrap();
        step.copy(scratch, tail_).unwrap();
        step.copy(between, to_).unwrap();
        let mut graph = rank.compile(step).unwrap();
        rank.replay(&mut graph);
        let mapped = rank.gpu.workspace_bytes().unwrap();
        let small = small.map(|(mut small, to, words)| {
            rank.replay(&mut small);
            rank.read(&to) == words
        });
        (rank.read(&to), mapped, small, rank.read(&tail) == rank.read(&head))
    });
    let sums: Vec<u32> = (0..count).map(|at| 2 * (at % 1000) + 1).collect();
    for (number, (sum, _, _, kept)) in found.iter().enumerate() {
        assert!(*sum == sums, "rank {number}'s sum");
        assert!(*kept, "rank {number}'s scratch");
    }
    assert_eq!(found[0].2, Some(true), "the graph of one rank, after the sum");
    // Rank 0 maps what rank 1 does, though it had mapped a piece for the graph of one rank first.
    assert_eq!(found[0].1, found[1].1);
}

#[test]
fn a_row_norm_computes_each_row() {
    let (gpu, mut stream, target) = device();
    const ROWS: usize = 3;
    const COLS: usize = 500;
    const EPS: f32 = 1e-3;
    let norm = image(&rmsnorm(target, ReductionIoDType::F32, COLS as u32));
    // SAFETY: rime-ptx emitted the PTX and its ABI together, and ptxas compiled that PTX.
    let norm = unsafe { Kernel::load(&gpu, &norm) }.unwrap();
    let values: Vec<f32> = (0..ROWS * COLS)
        .map(|i| (i * 37 % 101) as f32 / 16.0 - 3.0 + (i / COLS) as f32)
        .collect();
    let shape = [ROWS as u64, COLS as u64];
    let x = gpu
        .from_host(&mut stream, BufferDType::F32, &shape, &values)
        .unwrap();
    let y = gpu.zeros(&mut stream, BufferDType::F32, &shape).unwrap();
    let mean_square = gpu
        .zeros(&mut stream, BufferDType::F32, &shape[..1])
        .unwrap();
    let launch = norm.launch(&[&x], &[&y, &mean_square], &[Scalar::F32(EPS)]);
    stream.run(launch.unwrap()).unwrap();

    let (y, mean_square) = (
        y.to_host::<f32>(&mut stream).unwrap(),
        mean_square.to_host::<f32>(&mut stream).unwrap(),
    );
    for (row, x) in values.chunks(COLS).enumerate() {
        let sum: f64 = x.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let expected = sum / COLS as f64 + f64::from(EPS);
        let close =
            |got: f32, want: f64| (f64::from(got) - want).abs() <= 2e-6 * want.abs().max(1.0);
        assert!(
            close(mean_square[row], expected),
            "row {row}: {} {expected}",
            mean_square[row]
        );
        for (col, &x) in x.iter().enumerate() {
            let (got, want) = (y[row * COLS + col], f64::from(x) / expected.sqrt());
            assert!(close(got, want), "[{row}, {col}]: {got} {want}");
        }
    }
}

/// A product's right matrix that is the second of two in one tensor is read where it is, a view of the tensor there as
/// a stack's layer is: from a graph given the stack each run, the product is of that matrix. A matrix copied over the
/// view first, as a cache's layer is updated in place, is the one the product then reads, and is in the stack after the
/// run. A view past the stack's end, or from a byte that no tensor may start at, is none.
#[test]
fn a_matrix_product_reads_a_matrix_where_it_is_in_a_stack() {
    let (gpu, mut stream, target) = device();
    let shape @ [m, n, k] = CLUSTERED;
    let bf16 = |values: &[i32]| -> Vec<u16> {
        values.iter().map(|&value| ((value as f32).to_bits() >> 16) as u16).collect()
    };
    let matrices = [(m, 1), (n, 2), (n, 3), (n, 4)].map(|(rows, seed)| matrix(rows, k as usize, seed));
    let [left, first, second, third] = &matrices;
    let a = gpu.from_host(&mut stream, BufferDType::Bf16, &[m, k], &bf16(left)).unwrap();
    let y = gpu.zeros(&mut stream, BufferDType::F32, &[m, n]).unwrap();
    let kernel = load(&gpu, &gemm(target, shape));
    let layer_bytes = n * k * 2;
    for updated in [false, true] {
        let both = bf16(&[&first[..], second].concat());
        let stack = gpu.from_host(&mut stream, BufferDType::Bf16, &[2 * n, k], &both).unwrap();
        let fresh = gpu.from_host(&mut stream, BufferDType::Bf16, &[n, k], &bf16(third)).unwrap();
        let mut step = Step::new();
        let whole = step.argument(BufferDType::Bf16, &[2 * n, k]).unwrap();
        let layer = step.within(whole, layer_bytes, BufferDType::Bf16, &[n, k]).unwrap();
        let [from, to, new] = [&a, &y, &fresh].map(|tensor| step.tensor(tensor));
        if updated {
            step.copy(new, layer).unwrap();
        }
        step.launch(&kernel, &[from, layer], &[to], &[]).unwrap();
        let mut graph = gpu.compile(&mut stream, step).unwrap();
        stream.replay_with(&mut graph, &[&stack], None).unwrap();
        let read = if updated { third } else { second };
        assert!(y.to_host::<f32>(&mut stream).unwrap() == product(left, read, k as usize), "updated {updated}");
        let held = stack.to_host::<u16>(&mut stream).unwrap();
        assert!(held == bf16(&[&first[..], read].concat()), "updated {updated}: the stack after the run");
    }
    let mut step = Step::new();
    let whole = step.argument(BufferDType::Bf16, &[2 * n, k]).unwrap();
    assert!(step.within(whole, layer_bytes + 256, BufferDType::Bf16, &[n, k]).is_err(), "past its end");
    assert!(step.within(whole, 2, BufferDType::Bf16, &[n - 1, k]).is_err(), "from a byte no tensor starts at");
}

/// `a @ b.T` over small integers, which BF16 holds and F32 sums exactly: launched, then replayed
/// from a graph after its input changes, then from a graph that is given other tensors each time.
#[test]
fn a_matrix_product_is_exact_launched_and_replayed() {
    let (gpu, mut stream, target) = device();
    for shape @ [m, n, k] in [SPLIT_K, CLUSTERED, STAGED] {
        let matrix = |rows, seed| matrix(rows, k as usize, seed);
        let product = |a: &[i32], b: &[i32]| product(a, b, k as usize);
        // Integers this small have no bits below the upper half of an F32.
        let bf16 = |values: &[i32]| -> Vec<u16> {
            let upper = |&value: &i32| ((value as f32).to_bits() >> 16) as u16;
            values.iter().map(upper).collect()
        };

        let (first, second, right) = (matrix(m, 1), matrix(m, 4), matrix(n, 2));
        let mut upload = |rows, values: &[i32]| {
            gpu.from_host(&mut stream, BufferDType::Bf16, &[rows, k], &bf16(values))
                .unwrap()
        };
        let (a, b) = (upload(m, &first), upload(n, &right));
        let y = gpu.zeros(&mut stream, BufferDType::F32, &[m, n]).unwrap();
        let kernel = load(&gpu, &gemm(target, shape));

        stream
            .run(kernel.launch(&[&a, &b], &[&y], &[]).unwrap())
            .unwrap();
        assert!(
            y.to_host::<f32>(&mut stream).unwrap() == product(&first, &right),
            "{shape:?}"
        );

        let mut step = Step::new();
        let [from, by, to] = [&a, &b, &y].map(|tensor| step.tensor(tensor));
        step.launch(&kernel, &[from, by], &[to], &[]).unwrap();
        let mut graph = gpu.compile(&mut stream, step).unwrap();
        for left in [&second, &first] {
            a.write(&mut stream, &bf16(left)).unwrap();
            stream.replay(&mut graph).unwrap();
            assert!(
                y.to_host::<f32>(&mut stream).unwrap() == product(left, &right),
                "{shape:?}"
            );
        }

        // And from one graph of whatever matrices it is given.
        let mut step = Step::new();
        let [from, by] = [m, n].map(|rows| step.argument(BufferDType::Bf16, &[rows, k]).unwrap());
        let to = step.argument(BufferDType::F32, &[m, n]).unwrap();
        step.launch(&kernel, &[from, by], &[to], &[]).unwrap();
        let mut graph = gpu.compile(&mut stream, step).unwrap();
        let mut made = Vec::new();
        for left in [&first, &second, &first] {
            let a = gpu
                .from_host(&mut stream, BufferDType::Bf16, &[m, k], &bf16(left))
                .unwrap();
            let y = gpu.zeros(&mut stream, BufferDType::F32, &[m, n]).unwrap();
            stream.replay_with(&mut graph, &[&a, &b, &y], None).unwrap();
            made.push((left, y));
        }
        for (left, y) in made {
            assert!(
                y.to_host::<f32>(&mut stream).unwrap() == product(left, &right),
                "{shape:?}"
            );
        }
    }
}

/// Two branches of `norm -> product -> x / 2 + 1`, in one graph and one launch at a time: every bit the
/// same, with the graph's branches free to run at once and its workspace shared.
#[test]
fn a_whole_step_in_one_graph_computes_what_its_launches_do() {
    let (gpu, mut stream, target) = device();
    let [m, n, k] = SPLIT_K;
    let normalize = load(&gpu, &rmsnorm(target, ReductionIoDType::Bf16, k as u32));
    let multiply = load(&gpu, &gemm(target, SPLIT_K));
    let finish = load(&gpu, &epilogue(target, n as u32));
    // A row of X has one magnitude and either sign, which its norm turns into ones. Times BF16 values
    // from 1 to 4 they add up exactly, in whatever order the blocks of a split K add their parts.
    // Mix the row index and distinct `(x_seed, w_seed)` phase offsets so `K = 8192` (a multiple of the
    // 4096-element LCG period) still produces distinct row sums across rows and branches.
    let bits = |i: u64, seed: u64| ((i * 40503 + (i / k) * 131 + seed * 977) >> 4) as u16;
    let mut matrix = |rows: u64, value: &dyn Fn(u64) -> u16| {
        let values: Vec<u16> = (0..rows * k).map(value).collect();
        gpu.from_host(&mut stream, BufferDType::Bf16, &[rows, k], &values)
            .unwrap()
    };
    let inputs = [(1, 2), (3, 5)].map(|(xs, ws)| {
        let x = matrix(m, &|i| 0x4000 | ((bits(i, xs) % 2) << 15));
        (x, matrix(n, &|i| 0x3f80 + bits(i, ws) % 256))
    });
    let eps = [Scalar::F32(1e-6)];

    let mut expected = Vec::new();
    for (x, w) in &inputs {
        let normed = gpu.zeros(&mut stream, BufferDType::Bf16, &[m, k]).unwrap();
        let scale = gpu.zeros(&mut stream, BufferDType::F32, &[m]).unwrap();
        let multiplied = gpu.zeros(&mut stream, BufferDType::F32, &[m, n]).unwrap();
        let y = gpu.zeros(&mut stream, BufferDType::F32, &[m, n]).unwrap();
        stream
            .run(normalize.launch(&[x], &[&normed, &scale], &eps).unwrap())
            .unwrap();
        stream
            .run(multiply.launch(&[&normed, w], &[&multiplied], &[]).unwrap())
            .unwrap();
        stream
            .run(finish.launch(&[&multiplied], &[&y], &[]).unwrap())
            .unwrap();
        expected.push(y.to_host::<u32>(&mut stream).unwrap());
    }
    assert!(expected[0] != expected[1] && expected[0].iter().any(|&bits| bits != 0));

    let outputs = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &[m, n]).unwrap());
    let mut step = Step::new();
    for ((x, w), y) in inputs.iter().zip(&outputs) {
        let [x, w, y] = [x, w, y].map(|tensor| step.tensor(tensor));
        let normed = step.workspace(BufferDType::Bf16, &[m, k]).unwrap();
        let scale = step.workspace(BufferDType::F32, &[m]).unwrap();
        let multiplied = step.workspace(BufferDType::F32, &[m, n]).unwrap();
        step.launch(&normalize, &[x], &[normed, scale], &eps)
            .unwrap();
        step.launch(&multiply, &[normed, w], &[multiplied], &[])
            .unwrap();
        step.launch(&finish, &[multiplied], &[y], &[]).unwrap();
    }
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    println!("{}", graph.plan().certificate());
    for _ in 0..2 {
        stream.replay(&mut graph).unwrap();
        let computed = outputs
            .each_ref()
            .map(|y| y.to_host::<u32>(&mut stream).unwrap());
        assert!(computed[..] == expected[..]);
    }
}

/// `x = x / 2 + 1` in a loop: a fixed number of turns, then as many as flags on the device say.
#[test]
fn a_loop_in_a_graph_takes_the_right_number_of_turns() {
    let (gpu, mut stream, target) = device();
    let halve = load(&gpu, &epilogue(target, 64));
    let start: Vec<f32> = (0..128).map(|i| i as f32).collect();
    let after = |turns: usize| -> Vec<f32> {
        start
            .iter()
            .map(|&x| (0..turns).fold(x, |x, _| x / 2.0 + 1.0))
            .collect()
    };
    let x = gpu.zeros(&mut stream, BufferDType::F32, &[2, 64]).unwrap();
    let turn = |step: &mut Step, x| {
        let next = step.workspace(BufferDType::F32, &[2, 64])?;
        step.launch(&halve, &[x], &[next], &[])?;
        step.copy(next, x)
    };

    let mut fixed = Step::new();
    let value = fixed.tensor(&x);
    fixed
        .repeat(3, |step| step.repeat(2, |step| turn(step, value)))
        .unwrap();
    let mut fixed = gpu.compile(&mut stream, fixed).unwrap();
    for _ in 0..2 {
        x.write(&mut stream, &start).unwrap();
        stream.replay(&mut fixed).unwrap();
        assert_eq!(x.to_host::<f32>(&mut stream).unwrap(), after(6));
    }

    // A kernel, a copy and a fill in a loop, or in a loop in one, on tensors that are others in every run: `state` goes
    // on, `made` is what a turn makes of `given`, and `cleared` is zero.
    for nested in [false, true] {
        let mut step = Step::new();
        let [state, given, made, cleared] =
            [(); 4].map(|()| step.argument(BufferDType::F32, &[2, 64]).unwrap());
        let body = |step: &mut Step| {
            turn(step, state)?;
            step.launch(&halve, &[given], &[made], &[])?;
            step.zero(cleared)
        };
        match nested {
            false => step.repeat(6, body).unwrap(),
            true => step
                .repeat(3, |step| step.repeat(2, |step| body(step)))
                .unwrap(),
        }
        let mut graph = gpu.compile(&mut stream, step).unwrap();
        let mut runs = Vec::new();
        for run in 0..3 {
            let from =
                |shift: usize| -> Vec<f32> { (0..128).map(|i| (i + shift + run) as f32).collect() };
            let values = [start.clone(), from(5), from(9), from(11)];
            let tensors = values.each_ref().map(|values| {
                gpu.from_host(&mut stream, BufferDType::F32, &[2, 64], values)
                    .unwrap()
            });
            stream.replay_with(&mut graph, &tensors.each_ref(), None).unwrap();
            runs.push((from(5), tensors));
        }
        // No run touches what another was given.
        for (from, tensors) in &runs {
            let [state, given, made, cleared] = tensors
                .each_ref()
                .map(|tensor| tensor.to_host::<f32>(&mut stream).unwrap());
            assert_eq!(state, after(6), "nested: {nested}");
            assert_eq!(&given, from);
            let half: Vec<f32> = from.iter().map(|x| x / 2.0 + 1.0).collect();
            assert_eq!(made, half);
            assert_eq!(cleared, vec![0.0; 128]);
        }
    }

    // Each turn moves the flags down by one, so there is one for each set before the first that is not.
    let flags = [(); 4].map(|()| gpu.zeros(&mut stream, BufferDType::U32, &[1]).unwrap());
    let mut until = Step::new();
    let value = until.tensor(&x);
    let shift = flags.each_ref().map(|flag| until.tensor(flag));
    until
        .repeat_while(shift[0], |step| {
            turn(step, value)?;
            shift
                .windows(2)
                .try_for_each(|pair| step.copy(pair[1], pair[0]))
        })
        .unwrap();
    let mut until = gpu.compile(&mut stream, until).unwrap();
    for (set, turns) in [([0, 1, 1], 0), ([1, 0, 1], 1), ([1, 1, 1], 3)] {
        for (flag, value) in flags.iter().zip(set) {
            flag.write(&mut stream, &[value as u32]).unwrap();
        }
        x.write(&mut stream, &start).unwrap();
        stream.replay(&mut until).unwrap();
        assert_eq!(
            x.to_host::<f32>(&mut stream).unwrap(),
            after(turns),
            "{set:?}"
        );
    }
}

/// A loop that still turns keeps what it was given when the next run is given something else. Of nodes outside loops
/// cuda.h promises that, and of those in them nobody does. Each turn adds one, so a run that went over to the tensors of
/// another would leave its own behind, and the other's ahead.
#[test]
fn a_run_keeps_its_arguments_while_the_next_is_given_others() {
    let (gpu, mut stream, target) = device();
    let mut other = gpu.stream().unwrap();
    const COUNT: u64 = 64;
    let buffer = Buffer {
        ty: Ty::F32,
        count: COUNT,
    };
    let nodes = vec![
        Node::Load {
            input: 0,
            at: Index::dim(0),
        },
        Node::Const(Ty::F32, 1f32.to_bits().into()),
        Node::Binary(Binary::Add, 0, 1),
    ];
    let part = Part {
        dims: vec![COUNT],
        nodes,
        fold: None,
        stores: vec![Store::new(0, Index::dim(0), 2)],
    };
    let add_one = Loops {
        inputs: vec![buffer],
        outputs: vec![buffer],
        parts: vec![part],
        in_place: vec![(0, 0)],
        scalars: Vec::new(),
    };
    let add_one = load(&gpu, &loops::emit(&add_one, target).unwrap());
    let counts = |stream: &mut Stream, starts: &[f32]| -> Vec<Tensor> {
        let upload = |start: &f32| {
            let values = [*start; COUNT as usize];
            gpu.from_host(stream, BufferDType::F32, &[COUNT], &values)
                .unwrap()
        };
        let tensors = starts.iter().map(upload).collect();
        stream.synchronize().unwrap();
        tensors
    };
    let compile = |stream: &mut Stream, outer: u32, inner: u32| {
        let mut step = Step::new();
        let count = step.argument(BufferDType::F32, &[COUNT]).unwrap();
        let turn = |step: &mut Step| step.launch(&add_one, &[count], &[count], &[]);
        match outer {
            1 => step.repeat(inner, turn).unwrap(),
            _ => step.repeat(outer, |step| step.repeat(inner, turn)).unwrap(),
        }
        gpu.compile(stream, step).unwrap()
    };

    // As many turns as take the device about a second, and no more than an F32 counts.
    const TRIAL: u32 = 200;
    let mut trial = compile(&mut stream, 1, TRIAL);
    let given = counts(&mut stream, &[0.0, 0.0]);
    let mut taken = Duration::ZERO;
    for tensor in &given {
        // The first builds the graph.
        let start = Instant::now();
        stream.replay_with(&mut trial, &[tensor], None).unwrap();
        stream.synchronize().unwrap();
        taken = start.elapsed();
    }
    let turns = (f64::from(TRIAL) / taken.as_secs_f64()).clamp(f64::from(TRIAL), 8e6) as u32;

    for outer in [1, 8] {
        let mut graph = compile(&mut stream, outer, turns / outer);
        let starts = [0.0, 1000.0, 2000.0];
        let given = counts(&mut stream, &starts);
        let mut replay = |tensor: &Tensor| stream.replay_with(&mut graph, &[tensor], None).unwrap();
        replay(&given[0]);
        replay(&given[1]);
        // It is no test unless the first run was under way while the second changed the graph.
        let first = given[0].to_host::<f32>(&mut other);
        let not_ready = DriverError(sys::cudaError_enum_CUDA_ERROR_NOT_READY);
        assert!(
            matches!(first, Err(RuntimeError::Driver(why)) if why == not_ready),
            "the first of the runs, of {turns} turns, was over"
        );
        replay(&given[2]);
        for (tensor, start) in given.iter().zip(starts) {
            let want = start + (turns / outer * outer) as f32;
            let found = tensor.to_host::<f32>(&mut stream).unwrap();
            assert_eq!(
                found,
                vec![want; COUNT as usize],
                "{outer} by {}",
                turns / outer
            );
        }
    }
}
