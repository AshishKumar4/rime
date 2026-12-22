//! Runs kernels `rime-ptx` emits on the CUDA device the process sees, and checks the numbers they
//! compute. The device may be a GPU or an emulated one; `sh test.sh` runs the tests that need neither.

mod common;

use std::sync::Arc;

use common::{CLUSTERED, SPLIT_K, gemm, image, load, rmsnorm};
use cuda_async::cuda_graph::CudaGraph;
use cuda_async::device_operation::DeviceOp;
use cuda_core::Stream;
use rime_facts::TargetSm;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_runtime::{BufferDType, Gpu, Kernel, Scalar};

fn device() -> (Gpu, Arc<Stream>, TargetSm) {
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

#[test]
fn a_row_norm_computes_each_row() {
    let (gpu, stream, target) = device();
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
        .from_host(&stream, BufferDType::F32, &shape, &values)
        .unwrap();
    let y = gpu.zeros(&stream, BufferDType::F32, &shape).unwrap();
    let mean_square = gpu.zeros(&stream, BufferDType::F32, &shape[..1]).unwrap();
    let launch = norm.launch(&[&x], &[&y, &mean_square], &[Scalar::F32(EPS)]);
    launch.unwrap().sync_on(&stream).unwrap();

    let (y, mean_square) = (
        y.to_host::<f32>(&stream).unwrap(),
        mean_square.to_host::<f32>(&stream).unwrap(),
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

/// `a @ b.T` over small integers, which BF16 holds and F32 sums exactly: launched, then replayed
/// from a graph after its input changes.
#[test]
fn a_matrix_product_is_exact_launched_and_replayed() {
    let (gpu, stream, target) = device();
    for shape @ [m, n, k] in [SPLIT_K, CLUSTERED] {
        let k_len = k as usize;
        // Integers from -3 to 3, a different matrix for each seed.
        let matrix = |rows: u64, seed: usize| -> Vec<i32> {
            (0..rows as usize * k_len)
                .map(|i| ((i * 31 + i / k_len * 17 + seed) % 7) as i32 - 3)
                .collect()
        };
        // Integers this small have no bits below the upper half of an F32.
        let bf16 = |values: &[i32]| -> Vec<u16> {
            let upper = |&value: &i32| ((value as f32).to_bits() >> 16) as u16;
            values.iter().map(upper).collect()
        };
        let product = |a: &[i32], b: &[i32]| -> Vec<f32> {
            let dot =
                |a: &[i32], b: &[i32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<i32>() as f32;
            let row = |a| b.chunks(k_len).map(move |b| dot(a, b));
            a.chunks(k_len).flat_map(row).collect()
        };

        let (first, second, right) = (matrix(m, 1), matrix(m, 4), matrix(n, 2));
        let upload = |rows, values: &[i32]| {
            gpu.from_host(&stream, BufferDType::Bf16, &[rows, k], &bf16(values))
                .unwrap()
        };
        let (a, b) = (upload(m, &first), upload(n, &right));
        let y = gpu.zeros(&stream, BufferDType::F32, &[m, n]).unwrap();
        let kernel = load(&gpu, &gemm(target, shape));

        kernel
            .launch(&[&a, &b], &[&y], &[])
            .unwrap()
            .sync_on(&stream)
            .unwrap();
        assert!(
            y.to_host::<f32>(&stream).unwrap() == product(&first, &right),
            "{shape:?}"
        );

        let launch = kernel.launch(&[&a, &b], &[&y], &[]).unwrap();
        let graph = CudaGraph::scope(&stream, |scope| scope.record(launch)).unwrap();
        for left in [&second, &first] {
            a.write(&stream, &bf16(left)).unwrap();
            graph.launch().sync_on(&stream).unwrap();
            assert!(
                y.to_host::<f32>(&stream).unwrap() == product(left, &right),
                "{shape:?}"
            );
        }
    }
}
