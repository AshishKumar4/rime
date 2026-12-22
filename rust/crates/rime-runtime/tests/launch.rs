//! Launches kernels `rime-ptx` emits through the stand-in driver (`stand_in_driver.cpp`), and reads
//! back what the driver was asked to do. Run it with `sh test.sh`.

mod common;

use std::ffi::{c_int, c_void};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use common::{CLUSTERED, SPLIT_K, gemm, image, load, rmsnorm};
use cuda_async::cuda_graph::CudaGraph;
use cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cuda_async::error::DeviceError;
use cuda_core::{Context, DeviceAllocation, DriverError, RawDeviceBuffer, Stream, sys};
use libloading::Library;
use rime_facts::TargetSm;
use rime_ffi::FfiError;
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_runtime::{BufferDType, Gpu, Kernel, RuntimeError, Scalar, Tensor};

const TARGET: TargetSm = TargetSm::Sm103a;
const EPS: Scalar = Scalar::F32(1e-6);

/// The stand-in driver, held by one test at a time.
struct Driver {
    library: Library,
    seen: Vec<String>,
    _turn: MutexGuard<'static, ()>,
}

/// One journalled kernel launch.
struct Launched {
    symbol: String,
    grid: [u32; 3],
    block: [u32; 3],
    cluster: [u32; 3],
    smem: u32,
    stream: u64,
    params: Vec<Vec<u8>>,
}

impl Driver {
    fn take() -> Self {
        static TURN: Mutex<()> = Mutex::new(());
        let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: loading the stand-in runs no code of its own; cuda-core has it loaded already.
        let library = unsafe { Library::new("libcuda.so.1") }.unwrap();
        let mut driver = Self {
            library,
            seen: Vec::new(),
            _turn: turn,
        };
        driver.set_capability(10, 3);
        driver.journal();
        driver.seen.clear();
        driver
    }

    /// Everything journalled since this test began.
    fn journal(&mut self) -> &[String] {
        type Journal = unsafe extern "C" fn(*mut u8, usize) -> usize;
        // SAFETY: the stand-in defines this function with this signature.
        let read = unsafe { self.library.get::<Journal>(b"stand_in_journal") }.unwrap();
        let mut text = vec![0u8; 1 << 16];
        loop {
            // SAFETY: it writes at most the capacity it is given.
            let bytes = unsafe { read(text.as_mut_ptr(), text.len()) };
            if bytes <= text.len() {
                text.truncate(bytes);
                break;
            }
            text.resize(bytes, 0);
        }
        let text = String::from_utf8(text).unwrap();
        self.seen.extend(text.lines().map(str::to_owned));
        &self.seen
    }

    fn launches(&mut self) -> Vec<Launched> {
        let shape = |word: &str| -> [u32; 3] {
            let sides: Vec<u32> = word.split(',').map(|side| side.parse().unwrap()).collect();
            sides.try_into().unwrap()
        };
        let bytes = |word: &str| -> Vec<u8> {
            (0..word.len())
                .step_by(2)
                .map(|at| u8::from_str_radix(&word[at..at + 2], 16).unwrap())
                .collect()
        };
        self.journal()
            .iter()
            .filter_map(|line| line.strip_prefix("launch "))
            .map(|line| {
                let words: Vec<&str> = line.split(' ').collect();
                Launched {
                    symbol: words[0].to_owned(),
                    grid: shape(words[1]),
                    block: shape(words[2]),
                    cluster: shape(words[3]),
                    smem: words[4].parse().unwrap(),
                    stream: words[5].parse().unwrap(),
                    params: words[6..].iter().copied().map(bytes).collect(),
                }
            })
            .collect()
    }

    fn position(&mut self, wanted: &str) -> Option<usize> {
        self.journal()
            .iter()
            .position(|line| line.starts_with(wanted))
    }

    /// Waits for cuda-core's retirement thread to have the driver do `wanted`.
    fn wait_for(&mut self, wanted: &str) {
        let start = Instant::now();
        while self.position(wanted).is_none() {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "no {wanted:?} in {:#?}",
                self.seen
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn assert_no_misuse(&mut self) {
        for fault in ["use-after-free", "double-free", "misaligned"] {
            assert_eq!(self.position(fault), None, "{:#?}", self.seen);
        }
    }

    fn set_capability(&self, major: c_int, minor: c_int) {
        type Set = unsafe extern "C" fn(c_int, c_int);
        // SAFETY: the stand-in defines this function with this signature.
        unsafe { self.library.get::<Set>(b"stand_in_set_capability").unwrap()(major, minor) }
    }

    fn on_stream(&self, function: &[u8], stream: &Stream) {
        type OnStream = unsafe extern "C" fn(*mut c_void);
        // SAFETY: `function` is one of the stand-in's own that take a live stream.
        unsafe { self.library.get::<OnStream>(function).unwrap()(stream.cu_stream().cast()) }
    }

    fn handle(&self, function: &[u8]) -> *mut c_void {
        type Handle = unsafe extern "C" fn() -> *mut c_void;
        // SAFETY: `function` is one of the stand-in's own that return a handle.
        unsafe { self.library.get::<Handle>(function).unwrap()() }
    }
}

fn norm() -> GeneratedKernel {
    rmsnorm(TARGET, ReductionIoDType::Bf16, 2560)
}

/// `a` and `b` for a [`gemm`] of this shape.
fn gemm_inputs(gpu: &Gpu, stream: &Arc<Stream>, [m, n, k]: [u64; 3]) -> [Tensor; 2] {
    [[m, k], [n, k]].map(|dims| gpu.zeros(stream, BufferDType::Bf16, &dims).unwrap())
}

/// `x`, `y` and `sum` for [`norm`] over 3 rows of 2560.
fn norm_buffers(gpu: &Gpu, stream: &Arc<Stream>) -> [Tensor; 3] {
    let zeros = |dtype, dims: &[u64]| gpu.zeros(stream, dtype, dims).unwrap();
    [
        zeros(BufferDType::Bf16, &[3, 2560]),
        zeros(BufferDType::Bf16, &[3, 2560]),
        zeros(BufferDType::F32, &[3]),
    ]
}

fn address(tensor: &Tensor) -> u64 {
    tensor.storage().cu_deviceptr()
}

#[test]
fn a_launch_passes_the_grid_and_parameters_its_buffers_imply() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let stream = gpu.stream().unwrap();
    let emitted = norm();
    let [x, y, sum] = norm_buffers(&gpu, &stream);
    let launch = load(&gpu, &emitted)
        .launch(&[&x], &[&y, &sum], &[EPS])
        .unwrap();
    launch.sync_on(&stream).unwrap();

    let [launched] = <[Launched; 1]>::try_from(driver.launches()).ok().unwrap();
    assert_eq!(launched.symbol, emitted.symbol);
    assert_eq!(launched.grid, [3, 1, 1]);
    assert_eq!(launched.block, [emitted.threads_per_block, 1, 1]);
    assert_eq!(launched.cluster, [1, 1, 1]);
    assert_eq!(launched.smem, emitted.smem_bytes);
    assert_eq!(launched.stream, stream.cu_stream() as u64);
    let expected: [Vec<u8>; 6] = [
        address(&x).to_le_bytes().into(),
        address(&y).to_le_bytes().into(),
        address(&sum).to_le_bytes().into(),
        3u32.to_le_bytes().into(),
        2560u32.to_le_bytes().into(),
        1e-6f32.to_le_bytes().into(),
    ];
    assert_eq!(launched.params, expected);
    driver.assert_no_misuse();
}

#[test]
fn a_split_k_gemm_starts_from_zeros_and_reads_through_tensor_maps() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let stream = gpu.stream().unwrap();
    let emitted = gemm(TARGET, SPLIT_K);
    let [a, b] = gemm_inputs(&gpu, &stream, SPLIT_K);
    let ones = vec![1.0f32; 128 * 128];
    let y = gpu
        .from_host(&stream, BufferDType::F32, &[128, 128], &ones)
        .unwrap();
    assert_eq!(y.to_host::<f32>(&stream).unwrap(), ones);
    driver.journal();
    driver.seen.clear();

    load(&gpu, &emitted)
        .launch(&[&a, &b], &[&y], &[])
        .unwrap()
        .sync_on(&stream)
        .unwrap();

    let zeroed = driver.position(&format!("memset {} 0 {} ", address(&y), 128 * 128 * 4));
    assert!(zeroed.is_some() && zeroed < driver.position("launch "));
    assert_eq!(y.to_host::<f32>(&stream).unwrap(), vec![0.0; 128 * 128]);

    let [launched] = <[Launched; 1]>::try_from(driver.launches()).ok().unwrap();
    assert_eq!(launched.smem, emitted.smem_bytes);
    let word = |bytes: &[u8], at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    let maps: Vec<(u64, [u64; 2])> = launched
        .params
        .iter()
        .filter(|param| param.len() == 128)
        .map(|map| (word(map, 0), [word(map, 16), word(map, 24)]))
        .collect();
    // Innermost dimension first.
    assert_eq!(
        maps,
        [(address(&a), [1024, 128]), (address(&b), [1024, 128])]
    );
    driver.assert_no_misuse();
}

#[test]
fn a_graph_replays_the_launch_and_keeps_its_buffers() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let stream = gpu.stream().unwrap();
    let kernel = load(&gpu, &gemm(TARGET, SPLIT_K));
    let [a, b] = gemm_inputs(&gpu, &stream, SPLIT_K);
    let y = gpu.zeros(&stream, BufferDType::F32, &[128, 128]).unwrap();
    stream.synchronize().unwrap();
    let (a_freed, zeroed) = (
        format!("free {}", address(&a)),
        format!("memset {} 0 ", address(&y)),
    );
    let launch = kernel.launch(&[&a, &b], &[&y], &[]).unwrap();
    let graph = CudaGraph::scope(&stream, |scope| scope.record(launch)).unwrap();
    drop((kernel, a, b, y));
    driver.journal();
    driver.seen.clear();

    for _ in 0..2 {
        graph.launch().sync_on(&stream).unwrap();
    }
    let order: Vec<&str> = driver
        .journal()
        .iter()
        .filter_map(|line| match line {
            line if line.starts_with(&zeroed) => Some("zero"),
            line if line.starts_with("launch ") => Some("launch"),
            _ => None,
        })
        .collect();
    assert_eq!(order, ["zero", "launch", "zero", "launch"]);

    drop(graph);
    driver.wait_for(&a_freed);
    driver.assert_no_misuse();
}

#[test]
fn an_unfinished_launch_keeps_its_buffers_and_keeps_other_streams_off_them() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (stream, other) = (gpu.stream().unwrap(), gpu.stream().unwrap());
    let kernel = load(&gpu, &norm());
    let [x, y, sum] = norm_buffers(&gpu, &stream);
    stream.synchronize().unwrap();

    driver.on_stream(b"stand_in_hold", &stream);
    let context = ExecutionContext::new(stream.clone());
    let launch = kernel.launch(&[&x], &[&y, &sum], &[EPS]).unwrap();
    // SAFETY: the launch retains its buffers in `context`, which is dropped with work unfinished.
    unsafe { launch.execute(&context) }.unwrap();
    drop(context);

    // Another stream may read what this one reads, but not touch what it writes.
    let [_, other_y, other_sum] = norm_buffers(&gpu, &other);
    let reading = kernel
        .launch(&[&x], &[&other_y, &other_sum], &[EPS])
        .unwrap();
    reading.sync_on(&other).unwrap();
    let busy = kernel
        .launch(&[&y], &[&x, &sum], &[EPS])
        .unwrap()
        .sync_on(&other);
    let not_ready = DriverError(sys::cudaError_enum_CUDA_ERROR_NOT_READY);
    assert!(
        matches!(busy, Err(DeviceError::Driver(error)) if error == not_ready),
        "{busy:?}"
    );

    let fresh = gpu.zeros(&stream, BufferDType::F32, &[1]).unwrap();
    let early = fresh.to_host::<f32>(&other);
    assert!(matches!(
        early,
        Err(RuntimeError::Device(DeviceError::Driver(error))) if error == not_ready
    ));

    let freed = format!("free {}", address(&x));
    drop((x, y, sum));
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(driver.position(&freed), None);
    driver.on_stream(b"stand_in_finish", &stream);
    driver.wait_for(&freed);
    driver.assert_no_misuse();
}

/// Another runtime's array, whose owner this holds.
struct HostArray {
    memory: RawDeviceBuffer,
    _owner: Arc<()>,
}

// SAFETY: it holds the storage these describe.
unsafe impl DeviceAllocation for HostArray {
    fn device_ptr(&self) -> sys::CUdeviceptr {
        self.memory.cu_deviceptr()
    }
    fn len_bytes(&self) -> usize {
        self.memory.len_bytes()
    }
    fn context(&self) -> Arc<Context> {
        self.memory.context().clone()
    }
}

#[test]
fn a_host_runtimes_context_stream_and_memory_are_used_in_place_and_left_alive() {
    let mut driver = Driver::take();
    let owners = [(); 3].map(Arc::new);
    let [context_owner, stream_owner, memory_owner] = &owners;
    let host_stream = driver.handle(b"stand_in_host_stream");
    let x_address = {
        let context = driver.handle(b"stand_in_host_context");
        // SAFETY: the stand-in never destroys its host context.
        let gpu = unsafe { Gpu::borrow(context, 0, 0, context_owner.clone()) }.unwrap();
        // SAFETY: nor this stream, which it made for that context.
        let stream = unsafe { gpu.borrow_stream(host_stream, stream_owner.clone()) };
        let [x, y, sum] = norm_buffers(&gpu, &stream);
        let array = Arc::new(HostArray {
            memory: x.storage().clone(),
            _owner: memory_owner.clone(),
        });
        let storage = RawDeviceBuffer::foreign(array, x.storage().len_bytes());
        // SAFETY: nothing else uses the array.
        let x = unsafe { Tensor::from_storage(BufferDType::Bf16, &[3, 2560], storage) }.unwrap();
        let launch = load(&gpu, &norm()).launch(&[&x], &[&y, &sum], &[EPS]);
        launch.unwrap().sync_on(&stream).unwrap();

        let elsewhere = Gpu::open(0).unwrap().stream().unwrap();
        let refused = gpu.zeros(&elsewhere, BufferDType::F32, &[1]);
        let invalid = DriverError(sys::cudaError_enum_CUDA_ERROR_INVALID_CONTEXT);
        assert!(matches!(
            refused,
            Err(RuntimeError::Device(DeviceError::Driver(error))) if error == invalid
        ));
        assert!(owners.iter().all(|owner| Arc::strong_count(owner) > 1));
        address(&x)
    };
    let [launched] = <[Launched; 1]>::try_from(driver.launches()).ok().unwrap();
    assert_eq!(launched.stream, host_stream as u64);
    assert_eq!(launched.params[0], x_address.to_le_bytes());
    let start = Instant::now();
    while owners.iter().any(|owner| Arc::strong_count(owner) > 1) {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "a host owner is still held"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        driver.position(&format!("destroy-stream {}", host_stream as u64)),
        None
    );
    driver.assert_no_misuse();
}

#[test]
fn a_clustered_kernel_launches_in_its_clusters() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let stream = gpu.stream().unwrap();
    let emitted = gemm(TARGET, CLUSTERED);
    let [a, b] = gemm_inputs(&gpu, &stream, CLUSTERED);
    let y = gpu
        .zeros(&stream, BufferDType::F32, &CLUSTERED[..2])
        .unwrap();
    let launch = load(&gpu, &emitted).launch(&[&a, &b], &[&y], &[]).unwrap();
    launch.sync_on(&stream).unwrap();
    assert_eq!(driver.launches()[0].cluster, [2, 1, 1]);
    driver.assert_no_misuse();
}

#[test]
fn a_verified_cubin_launches_and_a_damaged_one_does_not_load() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let stream = gpu.stream().unwrap();
    let emitted = norm();
    let image = image(&emitted);
    // SAFETY: rime-ptx emitted the PTX and its ABI together, and ptxas compiled that PTX.
    let kernel = unsafe { Kernel::load(&gpu, &image) }.unwrap();
    let [x, y, sum] = norm_buffers(&gpu, &stream);
    kernel
        .launch(&[&x], &[&y, &sum], &[EPS])
        .unwrap()
        .sync_on(&stream)
        .unwrap();
    assert_eq!(driver.launches()[0].symbol, emitted.symbol);

    let mut damaged = image.clone();
    let mut bytes = image.cubin.to_vec();
    *bytes.last_mut().unwrap() ^= 1;
    damaged.cubin = bytes.into();
    // SAFETY: it does not get as far as loading any code.
    let refused = unsafe { Kernel::load(&gpu, &damaged) };
    assert!(matches!(
        refused,
        Err(RuntimeError::Image(FfiError::DigestMismatch { .. }))
    ));
}

#[test]
fn a_launch_its_abi_forbids_is_refused_before_the_driver_sees_it() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let stream = gpu.stream().unwrap();
    let emitted = norm();
    let kernel = load(&gpu, &emitted);
    let [x, y, sum] = norm_buffers(&gpu, &stream);
    let short = gpu.zeros(&stream, BufferDType::Bf16, &[2, 2560]).unwrap();

    let refused = |args: &[&Tensor], rets: &[&Tensor], scalars: &[Scalar]| {
        kernel.launch(args, rets, scalars).unwrap_err()
    };
    // In place, which this kernel's ABI does not allow; then a result of the wrong shape, the
    // epsilon missing, and the epsilon as an integer.
    assert!(matches!(
        refused(&[&x], &[&x, &sum], &[EPS]),
        RuntimeError::Aliasing(_)
    ));
    for error in [
        refused(&[&x], &[&short, &sum], &[EPS]),
        refused(&[&x], &[&y, &sum], &[]),
        refused(&[&x], &[&y, &sum], &[Scalar::U32(1)]),
    ] {
        assert!(matches!(error, RuntimeError::Launch(_)), "{error:?}");
    }
    assert_eq!(driver.launches().len(), 0);

    driver.set_capability(10, 0);
    // SAFETY: rime-ptx emitted the PTX and its ABI together.
    let elsewhere = unsafe { Kernel::load_ptx(&gpu, &emitted) };
    assert!(matches!(
        elsewhere,
        Err(RuntimeError::Target {
            target: TARGET,
            device: (10, 0)
        })
    ));
}

#[test]
fn a_tensor_is_exactly_its_shape() {
    let _driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let stream = gpu.stream().unwrap();
    let data: Vec<u16> = (0..12).collect();
    let tensor = gpu
        .from_host(&stream, BufferDType::Bf16, &[3, 4], &data)
        .unwrap();
    assert_eq!(tensor.to_host::<u16>(&stream).unwrap(), data);

    let row = tensor.storage().slice_bytes(8, 8).unwrap();
    // SAFETY: nothing else uses the memory, here or below.
    let row = unsafe { Tensor::from_storage(BufferDType::Bf16, &[4], row) }.unwrap();
    assert_eq!(row.to_host::<u16>(&stream).unwrap(), data[4..8]);

    let half_element = tensor.storage().slice_bytes(1, 8).unwrap();
    assert!(matches!(
        // SAFETY: as above.
        unsafe { Tensor::from_storage(BufferDType::Bf16, &[4], half_element) },
        Err(RuntimeError::Misaligned { .. })
    ));
    assert!(matches!(
        // SAFETY: as above.
        unsafe { Tensor::from_storage(BufferDType::Bf16, &[5], tensor.storage().clone()) },
        Err(RuntimeError::Bytes {
            expected: 10,
            got: 24,
            ..
        })
    ));
    assert!(matches!(
        gpu.from_host(&stream, BufferDType::Bf16, &[3, 4], &data[..11]),
        Err(RuntimeError::Bytes {
            expected: 24,
            got: 22,
            ..
        })
    ));
    assert!(matches!(
        tensor.to_host::<f32>(&stream),
        Err(RuntimeError::HostType {
            expected: 2,
            got: 4,
            ..
        })
    ));
    for dims in [&[] as &[u64], &[3, 0], &[1; 5], &[u64::MAX, 2]] {
        assert!(matches!(
            gpu.zeros(&stream, BufferDType::F32, dims),
            Err(RuntimeError::Shape { .. })
        ));
    }
}
