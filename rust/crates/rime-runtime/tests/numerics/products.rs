//! Products of small integers, which every type holds and F32 sums exactly, by each kind of kernel that multiplies.

use rime_facts::TargetSm;
use rime_ptx::codegen::gemm::{
    BatchedGemmSpec, ChainedGemmSpec, GemmEpilogue, GemmEpilogueScales, GemmGatherMode, GemmKernelKind,
    GemmOutputDType, GemmPlanRequest, GemmScaleMode, GroupedGemmSpec, Hooks, LinearCeSpec, SplitKGemvSpec,
    Stage4GemmSpec, SyrkSpec, emit_batched_gemm_ptx, emit_chained_gemm_ptx, emit_grouped_gmm_ptx,
    emit_grouped_tgmm_ptx, emit_linear_ce_fwd_ptx, emit_linear_ce_merge_ptx, emit_splitk_gemv_merge_ptx,
    emit_splitk_gemv_ptx, emit_stage4_gemm_pair, emit_syrk_ptx,
};
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType};
use rime_ptx::codegen::legalize::{NvidiaTargetFacts, dtype_supported_on};
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_runtime::{BufferDType, Gpu, Step, Stream, Tensor};

use crate::common::{dense, gemm_of, image, load};
use crate::{STAGED, device, matrix, product};

/// The products of every type but BF16, whose are launched and replayed elsewhere, on rows that threads load and not TMA:
/// of small integers, which every type the target multiplies holds.
#[test]
fn a_product_of_any_type_is_exact_where_threads_load_its_rows() {
    let (gpu, mut stream, target) = device();
    let [m, n, k] = STAGED;
    let (left, right) = (matrix(m, k as usize, 1), matrix(n, k as usize, 2));
    // How each type writes 0, 1, 2 and 3.
    let types = [
        (MmaDType::F16, BufferDType::F16, [0, 0x3C00, 0x4000, 0x4200]),
        (MmaDType::Tf32, BufferDType::F32, [0, 0x3F80_0000, 0x4000_0000, 0x4040_0000]),
        (MmaDType::F8E4M3, BufferDType::F8E4M3Fn, [0, 0x38, 0x40, 0x44]),
        (MmaDType::F8E5M2, BufferDType::F8E5M2, [0, 0x3C, 0x40, 0x42]),
    ];
    let multiplied = types.into_iter().filter(|(dtype, ..)| dtype_supported_on(target, *dtype));
    for (dtype, stored, magnitudes) in multiplied {
        let mut upload = |rows, values: &[i32]| {
            let sign = 1u32 << (8 * stored.element_bytes() - 1);
            let code = |value: &i32| magnitudes[value.unsigned_abs() as usize] | if *value < 0 { sign } else { 0 };
            let (codes, dims) = (values.iter().map(code), [rows, k]);
            match stored.element_bytes() {
                1 => gpu.from_host(&mut stream, stored, &dims, &codes.map(|code| code as u8).collect::<Vec<_>>()),
                2 => gpu.from_host(&mut stream, stored, &dims, &codes.map(|code| code as u16).collect::<Vec<_>>()),
                _ => gpu.from_host(&mut stream, stored, &dims, &codes.collect::<Vec<_>>()),
            }
            .unwrap()
        };
        let (a, b) = (upload(m, &left), upload(n, &right));
        let y = gpu.zeros(&mut stream, BufferDType::F32, &[m, n]).unwrap();
        let kernel = load(&gpu, &gemm_of(target, dense(dtype, STAGED)));
        stream
            .run(kernel.launch(&[&a, &b], &[&y], &[]).unwrap())
            .unwrap();
        assert!(
            y.to_host::<f32>(&mut stream).unwrap() == product(&left, &right, k as usize),
            "{dtype:?}"
        );
    }
}

/// Products of codes with a power of two for each block of a row, by the units that multiply such codes.
#[test]
fn products_of_scaled_blocks_are_exact() {
    let (gpu, mut stream, target) = device();
    if !dtype_supported_on(target, MmaDType::NvFp4) {
        return;
    }
    // From which integer power of two a block's scale is, up to eight times that.
    const LEAST: i32 = -1;
    for [m, n, k] in [[256u64, 128, 512], [200, 100, 192]] {
        for (dtype, scale_mode, block) in [
            (MmaDType::F8E4M3, GemmScaleMode::BlockScaledMxFp8, 32),
            (MmaDType::NvFp4, GemmScaleMode::BlockScaledNvFp4, 16),
        ] {
            let fp4 = dtype == MmaDType::NvFp4;
            // The power of block `at` of a row of operand `salt`: no run of four blocks along K, nor of four rows, repeats
            // the one before, so a scale read for the wrong block of keys or rows shows.
            let power = |salt: usize, row: usize, at: usize| ((row * 5 + row / 4 + at * 3 + at / 4 + salt) % 4) as i32;
            let mut upload = |salt: usize, rows: u64, values: &[i32]| {
                // How FP4 and FP8 write 0, 1, 2 and 3.
                let code = |value: &i32| {
                    let (magnitudes, sign) = if fp4 { ([0, 2, 4, 5], 8) } else { ([0, 0x38, 0x40, 0x44], 0x80) };
                    magnitudes[value.unsigned_abs() as usize] | if *value < 0 { sign } else { 0u8 }
                };
                let codes: Vec<u8> = values.iter().map(code).collect();
                let (stored, codes) = if fp4 {
                    (BufferDType::U8, codes.chunks(2).map(|pair| pair[0] | pair[1] << 4).collect())
                } else {
                    (BufferDType::F8E4M3Fn, codes)
                };
                let columns = codes.len() as u64 / rows;
                let codes = gpu.from_host(&mut stream, stored, &[rows, columns], &codes).unwrap();
                let blocks = k as usize / block;
                // FP4's scales are of E4M3, and FP8's only an exponent.
                let scale = |at| {
                    let exponent = LEAST + power(salt, at / blocks, at % blocks);
                    if fp4 { (exponent + 7) << 3 } else { exponent + 127 }
                };
                let scales: Vec<u8> = (0..rows as usize * blocks).map(|at| scale(at) as u8).collect();
                let scales = gpu.from_host(&mut stream, BufferDType::U8, &[rows, blocks as u64], &scales).unwrap();
                [codes, scales]
            };
            let (left, right) = (matrix(m, k as usize, 1), matrix(n, k as usize, 2));
            let ([a, of_a], [b, of_b]) = (upload(1, m, &left), upload(2, n, &right));
            let kernel = gemm_of(target, GemmPlanRequest { scale_mode, ..dense(dtype, [m, n, k]) });
            let [y] = run(&gpu, &mut stream, &kernel, &[&a, &b, &of_a, &of_b], [&[m, n]]);
            let scaled = |salt: usize, values: &[i32]| -> Vec<i32> {
                let scaled = |(at, value): (usize, &i32)| value << power(salt, at / k as usize, at % k as usize / block);
                values.iter().enumerate().map(scaled).collect()
            };
            let mut expected = product(&scaled(1, &left), &scaled(2, &right), k as usize);
            expected.iter_mut().for_each(|sum| *sum *= 2f32.powi(2 * LEAST));
            assert!(y.to_host::<f32>(&mut stream).unwrap() == expected, "{dtype:?}, {m} x {n} x {k}");
        }
    }
}

/// `values` on the device, in BF16.
fn upload(gpu: &Gpu, stream: &mut Stream, dims: &[u64], values: &[i32]) -> Tensor {
    let values: Vec<f32> = values.iter().map(|x| *x as f32).collect();
    crate::upload(gpu, stream, dims, &values)
}

/// What `kernel` makes of `args`: results of F32, of these sizes.
fn run<const RESULTS: usize>(
    gpu: &Gpu,
    stream: &mut Stream,
    kernel: &GeneratedKernel,
    args: &[&Tensor],
    dims: [&[u64]; RESULTS],
) -> [Tensor; RESULTS] {
    let results = dims.map(|dims| gpu.zeros(stream, BufferDType::F32, dims).unwrap());
    let kernel = load(gpu, kernel);
    let launch = kernel.launch(args, &results.each_ref(), &[]);
    stream.run(launch.unwrap()).unwrap();
    results
}

/// Columns of the products below: a step and a half.
const K: usize = 96;

#[test]
fn a_batch_of_products_is_exact() {
    let (gpu, mut stream, target_sm) = device();
    let [batch, m, n] = [3u64, 150, 200];
    let (a, b) = (matrix(batch * m, K, 1), matrix(batch * n, K, 2));
    let kernel = emit_batched_gemm_ptx(BatchedGemmSpec {
        target_sm,
        dtype: MmaDType::Bf16,
        output_dtype: GemmOutputDType::F32,
        epilogue: GemmEpilogue::Plain,
        batch: batch as u32,
        m: m as u32,
        n: n as u32,
        k: K as u32,
        a_km: false,
        b_kn: false,
        accumulate: false,
        uses_pdl: false,
        accurate: false,
    });
    let operands = [(m, &a), (n, &b)].map(|(rows, values)| upload(&gpu, &mut stream, &[batch, rows, K as u64], values));
    let [y] = run(&gpu, &mut stream, &kernel.unwrap(), &operands.each_ref(), [&[batch, m, n]]);
    let expected: Vec<f32> = (a.chunks(m as usize * K).zip(b.chunks(n as usize * K)))
        .flat_map(|(a, b)| product(a, b, K))
        .collect();
    assert!(y.to_host::<f32>(&mut stream).unwrap() == expected);
}

#[test]
fn products_that_share_an_operand_are_exact() {
    let (gpu, mut stream, target_sm) = device();
    let (m, widths) = (150u64, [200u64, 130, 64]);
    let kernel = emit_chained_gemm_ptx(ChainedGemmSpec {
        target_sm,
        dtype: MmaDType::Bf16,
        output_dtype: GemmOutputDType::F32,
        num_outputs: 3,
        m: m as u32,
        k: K as u32,
        n_dims: widths.iter().map(|&width| width as u32).collect(),
        has_bias: false,
        uses_pdl: false,
    });
    let x = matrix(m, K, 1);
    let weights = [0, 1, 2].map(|i| matrix(widths[i], K, 2 + i));
    let on_device = upload(&gpu, &mut stream, &[m, K as u64], &x);
    let [a, b, c] = [0, 1, 2].map(|i| upload(&gpu, &mut stream, &[widths[i], K as u64], &weights[i]));
    let dims = widths.map(|width| [m, width]);
    let results = run(&gpu, &mut stream, &kernel.unwrap(), &[&on_device, &a, &b, &c], dims.each_ref().map(|dims| &dims[..]));
    for (i, y) in results.iter().enumerate() {
        assert!(y.to_host::<f32>(&mut stream).unwrap() == product(&x, &weights[i], K), "output {i}");
    }
}

#[test]
fn a_product_with_itself_is_exact() {
    let (gpu, mut stream, target_sm) = device();
    let m = 300u64;
    let kernel = emit_syrk_ptx(SyrkSpec {
        target_sm,
        dtype: MmaDType::Bf16,
        output_dtype: GemmOutputDType::F32,
        batch: None,
        m: m as u32,
        k: K as u32,
        a_km: false,
        accumulate: false,
        uses_pdl: false,
        requested_tile: 0,
    });
    let a = matrix(m, K, 1);
    let on_device = upload(&gpu, &mut stream, &[m, K as u64], &a);
    let [y] = run(&gpu, &mut stream, &kernel.unwrap(), &[&on_device], [&[m, m]]);
    assert!(y.to_host::<f32>(&mut stream).unwrap() == product(&a, &a, K));
}

/// Each group's rows times its own weights, the rows in order or gathered, and the gradients of those weights: groups of
/// 37, 0, 163 and 100 rows.
#[test]
fn products_of_groups_are_exact() {
    let (gpu, mut stream, target_sm) = device();
    let ends = [0usize, 37, 37, 200, 300];
    let [groups, m, n, k] = [4u64, 300, 200, K as u64];
    let (rows, weights) = (matrix(m, K, 1), matrix(groups * n, K, 2));
    let offsets = gpu.from_host(&mut stream, BufferDType::S32, &[5], &ends.map(|end| end as i32)).unwrap();
    let request = |kind| GemmPlanRequest {
        kind,
        groups: groups as u32,
        ..dense(MmaDType::Bf16, [m, n, k])
    };
    let spec = |req| GroupedGemmSpec {
        target_sm,
        req,
        b_kn: false,
        b_parts: 1,
        epilogue_scales: GemmEpilogueScales::default(),
        input_tiled_scales: false,
        round_pre_act: false,
    };
    let of_group = |g: usize, row: usize, of: &[i32]| -> Vec<i32> { of[ends[g] * row..ends[g + 1] * row].to_vec() };

    let on_device = upload(&gpu, &mut stream, &[m, k], &rows);
    let w = upload(&gpu, &mut stream, &[groups, n, k], &weights);
    let expected: Vec<f32> = (0..groups as usize)
        .flat_map(|g| product(&of_group(g, K, &rows), &weights[g * n as usize * K..][..n as usize * K], K))
        .collect();
    let kernel = emit_grouped_gmm_ptx(spec(request(GemmKernelKind::GroupedGmm))).unwrap();
    let [y] = run(&gpu, &mut stream, &kernel, &[&on_device, &w, &offsets], [&[m, n]]);
    assert!(y.to_host::<f32>(&mut stream).unwrap() == expected, "in order");

    // Row `i` of the operand is row `7 * i % 300` of the groups.
    let place = |i: usize| i * 7 % m as usize;
    let mut scattered = vec![0; rows.len()];
    let mut from = vec![0i32; m as usize];
    for i in 0..m as usize {
        scattered[i * K..][..K].copy_from_slice(&rows[place(i) * K..][..K]);
        from[place(i)] = i as i32;
    }
    let scattered = upload(&gpu, &mut stream, &[m, k], &scattered);
    let from = gpu.from_host(&mut stream, BufferDType::S32, &[m], &from).unwrap();
    let gathered = GemmPlanRequest {
        gather_mode: GemmGatherMode::GatheredRows,
        ..request(GemmKernelKind::GroupedGmm)
    };
    let kernel = emit_grouped_gmm_ptx(spec(gathered)).unwrap();
    let [y] = run(&gpu, &mut stream, &kernel, &[&scattered, &w, &offsets, &from], [&[m, n]]);
    assert!(y.to_host::<f32>(&mut stream).unwrap() == expected, "gathered");

    let cotangent = matrix(m, n as usize, 3);
    let across = |of: Vec<i32>, width: usize| -> Vec<i32> {
        (0..width).flat_map(|col| of.iter().skip(col).step_by(width).copied().collect::<Vec<_>>()).collect()
    };
    let expected: Vec<f32> = (0..groups as usize)
        .flat_map(|g| {
            let rows_of_group = ends[g + 1] - ends[g];
            if rows_of_group == 0 {
                return vec![0.0; n as usize * K];
            }
            let cotangent = across(of_group(g, n as usize, &cotangent), n as usize);
            product(&cotangent, &across(of_group(g, K, &rows), K), rows_of_group)
        })
        .collect();
    let dy = upload(&gpu, &mut stream, &[m, n], &cotangent);
    for requested_splits in [0, 1] {
        let request = GemmPlanRequest { requested_splits, ..request(GemmKernelKind::GroupedTgmm) };
        let kernel = emit_grouped_tgmm_ptx(spec(request)).unwrap();
        let [dw] = run(&gpu, &mut stream, &kernel, &[&dy, &on_device, &offsets], [&[groups, n, k]]);
        assert!(dw.to_host::<f32>(&mut stream).unwrap() == expected, "gradients, {requested_splits} splits");
    }
}

#[test]
fn a_product_of_few_rows_is_exact_whole_and_in_parts() {
    let (gpu, mut stream, target_sm) = device();
    let [m, n, k] = [2u64, 100, 4096];
    let (x, w) = (matrix(m, k as usize, 1), matrix(n, k as usize, 2));
    let expected = product(&x, &w, k as usize);
    let operands = [(m, &x), (n, &w)].map(|(rows, values)| upload(&gpu, &mut stream, &[rows, k], values));
    let spec = |requested_splits| SplitKGemvSpec {
        target_sm,
        io_dtype: ReductionIoDType::Bf16,
        req: GemmPlanRequest {
            kind: GemmKernelKind::SplitKGemv,
            requested_splits,
            ..dense(MmaDType::Bf16, [m, n, k])
        },
        round_pre_act: false,
    };
    let whole = emit_splitk_gemv_ptx(spec(1)).unwrap();
    let [y] = run(&gpu, &mut stream, &whole, &operands.each_ref(), [&[m, n]]);
    assert!(y.to_host::<f32>(&mut stream).unwrap() == expected, "whole");
    let (parts, merge) = (emit_splitk_gemv_ptx(spec(4)).unwrap(), emit_splitk_gemv_merge_ptx(spec(4)).unwrap());
    let [partial] = run(&gpu, &mut stream, &parts, &operands.each_ref(), [&[m, 4, n]]);
    let [y] = run(&gpu, &mut stream, &merge, &[&partial], [&[m, n]]);
    assert!(y.to_host::<f32>(&mut stream).unwrap() == expected, "in parts");

    if matches!(target_sm, TargetSm::Sm100a | TargetSm::Sm103a) {
        // Dense BF16 with `M < tile_m` (`64 < 128`) and multi-atom `tile_k = 128` (2 B128 swizzle atoms)
        // exercises tail-only `L_ZERO_A` zeroing across unloaded rows `[64, 128)` on Blackwell TMA.
        let [dm, dn, dk] = [64u64, 128, 256];
        let (da, db) = (matrix(dm, dk as usize, 3), matrix(dn, dk as usize, 4));
        let dexpected = product(&da, &db, dk as usize);
        let dops = [(dm, &da), (dn, &db)].map(|(rows, vals)| upload(&gpu, &mut stream, &[rows, dk], vals));
        let dkernel = gemm_of(
            target_sm,
            GemmPlanRequest {
                requested_tile_m: 128,
                requested_tile_n: 128,
                requested_tile_k: 128,
                ..dense(MmaDType::Bf16, [dm, dn, dk])
            },
        );
        let _ = image(&dkernel);
        let [dy] = run(&gpu, &mut stream, &dkernel, &dops.each_ref(), [&[dm, dn]]);
        assert!(dy.to_host::<f32>(&mut stream).unwrap() == dexpected, "dense short-M multi-atom K=128");

        // Short-M Blackwell SplitPair (`128x200x64`) with `{-1, 0, 1}` entries over `K = 256`
        // (exact in BF16) executes both `sums` (tail-only `L_ZERO_A` + `SmemCoalesced(32)`) and `finish`.
        let [pm, pn, pk] = [64u64, 200, 256];
        let pa: Vec<i32> = matrix(pm, pk as usize, 5).into_iter().map(|v| v.clamp(-1, 1)).collect();
        let pb: Vec<i32> = matrix(pn, pk as usize, 6).into_iter().map(|v| v.clamp(-1, 1)).collect();
        let pexpected = product(&pa, &pb, pk as usize);
        let pops = [(pm, &pa), (pn, &pb)].map(|(rows, vals)| upload(&gpu, &mut stream, &[rows, pk], vals));
        let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
        let pair_spec = |req| Stage4GemmSpec {
            target_sm,
            req,
            b_kn: false,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let pair = emit_stage4_gemm_pair(
            pair_spec(GemmPlanRequest {
                output_dtype: GemmOutputDType::Bf16,
                requested_tile_m: 128,
                requested_tile_n: 200,
                requested_tile_k: 64,
                requested_splits: 2,
                ..dense(MmaDType::Bf16, [pm, pn, pk])
            }),
            facts,
            Hooks::default(),
        )
        .unwrap()
        .expect("short-M Blackwell SplitPair");
        let _ = image(&pair.sums);
        let _ = image(&pair.finish);
        let sums_k = load(&gpu, &pair.sums);
        let finish_k = load(&gpu, &pair.finish);
        let out = gpu.zeros(&mut stream, BufferDType::Bf16, &[pm, pn]).unwrap();
        let mut step = Step::new();
        let args = [step.tensor(&pops[0]), step.tensor(&pops[1])];
        let out_v = step.tensor(&out);
        let scratch = if !pair.zero_scratch {
            let planes = (pair.scratch_bytes / (pm * pn * 4)) as u32;
            step.workspace(BufferDType::F32, &[u64::from(planes), pm, pn]).unwrap()
        } else {
            let s = step.workspace(BufferDType::F32, &[pm, pn]).unwrap();
            step.zero(s).unwrap();
            s
        };
        step.launch_with_scratch(&sums_k, &args, &[], &[(scratch, 0)], &[]).unwrap();
        step.launch_with_scratch(&finish_k, &args, &[out_v], &[(scratch, 0)], &[]).unwrap();
        let mut graph = gpu.compile(&mut stream, step).unwrap();
        stream.replay(&mut graph).unwrap();
        stream.synchronize().unwrap();
        assert!(crate::values(&mut stream, &out) == pexpected, "short-M Blackwell SplitPair");

        // Assemble the full production `64x12288x4096 nk` selected SplitPair (`128x200x64 s5 sp7`)
        // through `ptxas` on the target Blackwell architecture.
        let prod_pair = emit_stage4_gemm_pair(
            pair_spec(GemmPlanRequest {
                output_dtype: GemmOutputDType::Bf16,
                ..dense(MmaDType::Bf16, [64, 4096, 12288])
            }),
            facts,
            Hooks::default(),
        )
        .unwrap()
        .expect("production 64x12288x4096 nk SplitPair");
        let _ = image(&prod_pair.sums);
        let _ = image(&prod_pair.finish);
    }
}

/// The decode products a server's steps run, for their cycles (`NVGPU_LEAN_TIMED=rime_gemv NVGPU_LEAN_VERBOSE=1`
/// prints each launch's): 1 to 32 rows by bf16 matrices of 1024 to 151936 columns and 4096 depths, split as the planner
/// derives, on the tensor cores, and for the measure of what they replace a row a block on the FMA lanes at the
/// widths a decode step's projections have. The timing job runs it (`--ignored`).
#[test]
#[ignore]
fn decode_products_for_their_cycles() {
    let (gpu, mut stream, target_sm) = device();
    let facts = rime_ptx::codegen::legalize::NvidiaTargetFacts::for_sm(target_sm).unwrap();
    let k = 4096u64;
    for n in [1024u64, 2048, 4096, 151936] {
        let w = upload(&gpu, &mut stream, &[n, k], &vec![1; (n * k) as usize]);
        for m in [1u64, 4, 16, 32] {
            let x = upload(&gpu, &mut stream, &[m, k], &vec![1; (m * k) as usize]);
            let lanes: &[u32] = if n <= 4096 && m <= 16 { &[0, 1] } else { &[0] };
            for &rows in lanes {
                let req = GemmPlanRequest {
                    kind: GemmKernelKind::SplitKGemv,
                    requested_tile_m: rows,
                    persistent: false,
                    ..dense(MmaDType::Bf16, [m, n, k])
                };
                let splits = rime_ptx::codegen::gemm::derive_gemm_plan(req, facts).unwrap().splits;
                let spec = |kind| SplitKGemvSpec {
                    target_sm,
                    io_dtype: ReductionIoDType::Bf16,
                    req: GemmPlanRequest { kind, requested_splits: splits, ..req },
                    round_pre_act: false,
                };
                let product = emit_splitk_gemv_ptx(spec(GemmKernelKind::SplitKGemv)).unwrap();
                eprintln!("decode product {m}x{n}x{k}: {} in {splits}", product.symbol);
                if splits == 1 {
                    run(&gpu, &mut stream, &product, &[&x, &w], [&[m, n]]);
                } else {
                    let [parts] = run(&gpu, &mut stream, &product, &[&x, &w], [&[m, u64::from(splits), n]]);
                    let merge = emit_splitk_gemv_merge_ptx(spec(GemmKernelKind::SplitKGemvMerge)).unwrap();
                    run(&gpu, &mut stream, &merge, &[&parts], [&[m, n]]);
                }
            }
        }
    }
}

/// Cross-entropy of the products as logits, by tiles of them and then of the tiles.
#[test]
fn cross_entropy_is_that_of_the_products() {
    let (gpu, mut stream, target_sm) = device();
    let [m, vocabulary, k] = [150u64, 1000, K as u64];
    const TILE: u32 = 128;
    // A sixteenth of small integers, so that more than one logit counts.
    let (x, w) = (matrix(m, K, 1), matrix(vocabulary, K, 2));
    let sixteenths: Vec<f32> = x.iter().map(|x| *x as f32 / 16.0).collect();
    let on_device = crate::upload(&gpu, &mut stream, &[m, k], &sixteenths);
    let weights = upload(&gpu, &mut stream, &[vocabulary, k], &w);
    let target = |row: usize| row * 97 % vocabulary as usize;
    let targets: Vec<i32> = (0..m as usize).map(|row| target(row) as i32).collect();
    let targets = gpu.from_host(&mut stream, BufferDType::S32, &[m], &targets).unwrap();
    let spec = |kind| LinearCeSpec {
        target_sm,
        req: GemmPlanRequest {
            kind,
            persistent: false,
            requested_tile_n: TILE,
            ..dense(MmaDType::Bf16, [m, vocabulary, k])
        },
        round_logits: false,
        emit_best: false,
        keep_oob_logsumexp: false,
        store_logits: false,
    };
    let tiles = [vocabulary.div_ceil(u64::from(TILE)), m];
    let forward = emit_linear_ce_fwd_ptx(spec(GemmKernelKind::LinearCe)).unwrap();
    let [peak, mass, label, rest] = run(&gpu, &mut stream, &forward, &[&on_device, &weights, &targets], [&tiles; 4]);
    let merge = emit_linear_ce_merge_ptx(spec(GemmKernelKind::LinearCeMerge)).unwrap();
    let [loss, ..] = run(&gpu, &mut stream, &merge, &[&peak, &mass, &label, &rest, &targets], [&[m]; 4]);
    let losses = loss.to_host::<f32>(&mut stream).unwrap();
    for (row, logits) in product(&x, &w, K).chunks(vocabulary as usize).enumerate() {
        let logit = |at: usize| f64::from(logits[at]) / 16.0;
        let sum: f64 = (0..logits.len()).map(|at| logit(at).exp()).sum();
        let want = sum.ln() - logit(target(row));
        let got = f64::from(losses[row]);
        assert!((got - want).abs() < 1e-4 * want.max(1.0), "row {row}: {got}, not {want}");
    }
}
