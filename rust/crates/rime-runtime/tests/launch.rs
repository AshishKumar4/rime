//! Launches kernels `rime-ptx` emits through the stand-in driver (`stand_in_driver.cpp`), and reads
//! back what the driver was asked to do. Run it with `sh test.sh`.

mod common;

use std::ffi::{c_int, c_void};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use common::{CLUSTERED, SPLIT_K, gemm, image, load, rmsnorm};
use cuda_core::{Context, DeviceAllocation, DriverError, RawDeviceBuffer, sys};
use libloading::Library;
use rime_facts::TargetSm;
use rime_ffi::FfiError;
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::tma::{decode_buffer_contracts, encode_buffer_contracts};
use rime_runtime::{
    BufferDType, DeviceError, Gpu, Graph, Kernel, Launch, RuntimeError, Scalar, Stream, Tensor,
};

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
        driver.refuse_launches(false);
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
        for fault in [
            "use-after-free",
            "double-free",
            "misaligned",
            "wrong-context",
        ] {
            assert_eq!(self.position(fault), None, "{:#?}", self.seen);
        }
    }

    fn refuse_launches(&self, refuse: bool) {
        type Refuse = unsafe extern "C" fn(c_int);
        // SAFETY: the stand-in defines this function with this signature.
        unsafe {
            self.library
                .get::<Refuse>(b"stand_in_refuse_launches")
                .unwrap()(refuse.into())
        }
    }

    fn set_capability(&self, major: c_int, minor: c_int) {
        type Set = unsafe extern "C" fn(c_int, c_int);
        // SAFETY: the stand-in defines this function with this signature.
        unsafe { self.library.get::<Set>(b"stand_in_set_capability").unwrap()(major, minor) }
    }

    /// Leaves work put on `stream` undone, until it is waited for or let [`finish`](Self::finish).
    fn hold(&self, stream: *mut c_void) {
        self.on_stream(b"stand_in_hold", stream);
    }

    /// Does the first piece of work a held `stream` has left undone.
    fn step(&self, stream: *mut c_void) {
        self.on_stream(b"stand_in_step", stream);
    }

    fn finish(&self, stream: *mut c_void) {
        self.on_stream(b"stand_in_finish", stream);
    }

    fn on_stream(&self, function: &[u8], stream: *mut c_void) {
        type OnStream = unsafe extern "C" fn(*mut c_void);
        // SAFETY: `function` is one of the stand-in's own that take a stream it made.
        unsafe { self.library.get::<OnStream>(function).unwrap()(stream) }
    }

    /// A stream of `gpu` whose handle the test knows.
    fn stream(&self, gpu: &Gpu) -> (Stream, *mut c_void) {
        let handle = self.handle(b"stand_in_host_stream");
        // SAFETY: the stand-in never destroys it, and its streams belong to any context.
        (unsafe { gpu.borrow_stream(handle, Arc::new(())) }, handle)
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
fn gemm_inputs(gpu: &Gpu, stream: &mut Stream, [m, n, k]: [u64; 3]) -> [Tensor; 2] {
    [[m, k], [n, k]].map(|dims| gpu.zeros(stream, BufferDType::Bf16, &dims).unwrap())
}

/// Everything here can move to the thread that uses it.
const _: fn() = || {
    fn sendable<T: Send>() {}
    sendable::<(Gpu, Kernel, Launch, Tensor, Stream, Graph)>();
};

/// `x`, `y` and `sum` for [`norm`] over 3 rows of 2560.
fn norm_buffers(gpu: &Gpu, stream: &mut Stream) -> [Tensor; 3] {
    [
        gpu.zeros(stream, BufferDType::Bf16, &[3, 2560]).unwrap(),
        gpu.zeros(stream, BufferDType::Bf16, &[3, 2560]).unwrap(),
        gpu.zeros(stream, BufferDType::F32, &[3]).unwrap(),
    ]
}

fn address(tensor: &Tensor) -> u64 {
    tensor.storage().cu_deviceptr()
}

fn assert_driver_error<T: std::fmt::Debug>(result: Result<T, RuntimeError>, code: sys::CUresult) {
    match result {
        Err(RuntimeError::Device(DeviceError::Driver(error))) if error == DriverError(code) => {}
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_launch_passes_the_grid_and_parameters_its_buffers_imply() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut stream, handle) = driver.stream(&gpu);
    let emitted = norm();
    let [x, y, sum] = norm_buffers(&gpu, &mut stream);
    let launch = load(&gpu, &emitted).launch(&[&x], &[&y, &sum], &[EPS]);
    stream.run(launch.unwrap()).unwrap();

    let [launched] = <[Launched; 1]>::try_from(driver.launches()).ok().unwrap();
    assert_eq!(launched.symbol, emitted.symbol);
    assert_eq!(launched.grid, [3, 1, 1]);
    assert_eq!(launched.block, [emitted.threads_per_block, 1, 1]);
    assert_eq!(launched.cluster, [1, 1, 1]);
    assert_eq!(launched.smem, emitted.smem_bytes);
    assert_eq!(launched.stream, handle as u64);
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
    let mut stream = gpu.stream().unwrap();
    let emitted = gemm(TARGET, SPLIT_K);
    let [a, b] = gemm_inputs(&gpu, &mut stream, SPLIT_K);
    let ones = vec![1.0f32; 128 * 128];
    let y = gpu
        .from_host(&mut stream, BufferDType::F32, &[128, 128], &ones)
        .unwrap();
    assert_eq!(y.to_host::<f32>(&mut stream).unwrap(), ones);
    driver.journal();
    driver.seen.clear();

    let launch = load(&gpu, &emitted).launch(&[&a, &b], &[&y], &[]).unwrap();
    stream.run(launch).unwrap();

    let zeroed = driver.position(&format!("memset {} 0 {} ", address(&y), 128 * 128 * 4));
    assert!(zeroed.is_some() && zeroed < driver.position("launch "));
    assert_eq!(y.to_host::<f32>(&mut stream).unwrap(), vec![0.0; 128 * 128]);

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

/// The kernel adds into `y`, so the launch zeroes it first: a refusal must come before that.
#[test]
fn a_refused_launch_has_not_zeroed_its_results() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut busy, handle) = driver.stream(&gpu);
    let mut stream = gpu.stream().unwrap();
    let kernel = load(&gpu, &gemm(TARGET, SPLIT_K));
    let [a, b] = gemm_inputs(&gpu, &mut stream, SPLIT_K);
    let ones = vec![1.0f32; 128 * 128];
    let y = gpu
        .from_host(&mut stream, BufferDType::F32, &[128, 128], &ones)
        .unwrap();

    stream.synchronize().unwrap();
    driver.hold(handle);
    a.write(&mut busy, &vec![0u16; 128 * 1024]).unwrap();
    let launch = kernel.launch(&[&a, &b], &[&y], &[]).unwrap();
    assert_driver_error(stream.run(launch), sys::cudaError_enum_CUDA_ERROR_NOT_READY);
    driver.finish(handle);

    // SAFETY: the stand-in never destroys its host context.
    let host = unsafe { Gpu::borrow(driver.handle(b"stand_in_host_context"), 0, 0, Arc::new(())) };
    let host = host.unwrap();
    let launch = || kernel.launch(&[&a, &b], &[&y], &[]).unwrap();
    let invalid_context = sys::cudaError_enum_CUDA_ERROR_INVALID_CONTEXT;
    let mut host_stream = host.stream().unwrap();
    assert_driver_error(host_stream.run(launch()), invalid_context);
    assert_driver_error(host.record(vec![launch()]).map(drop), invalid_context);
    let host_kernel = load(&host, &gemm(TARGET, SPLIT_K));
    assert_driver_error(host_kernel.launch(&[&a, &b], &[&y], &[]), invalid_context);

    assert_eq!(driver.launches().len(), 0);
    assert_eq!(y.to_host::<f32>(&mut stream).unwrap(), ones);
    driver.assert_no_misuse();
}

/// Once a stream is synchronized, others can use what it wrote at once, not when some worker has
/// caught up.
#[test]
fn a_synchronized_stream_has_let_go_of_its_buffers() {
    let driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut stream, handle) = driver.stream(&gpu);
    let mut other = gpu.stream().unwrap();
    let kernel = load(&gpu, &norm());
    let [x, y, sum] = norm_buffers(&gpu, &mut stream);
    let launch = || kernel.launch(&[&x], &[&y, &sum], &[EPS]).unwrap();
    let mut graph = gpu.record(vec![launch()]).unwrap();
    driver.hold(handle);
    for _ in 0..20 {
        stream.run(launch()).unwrap();
        stream.synchronize().unwrap();
        sum.to_host::<f32>(&mut other).unwrap();
        stream.replay(&mut graph).unwrap();
        stream.synchronize().unwrap();
        sum.to_host::<f32>(&mut other).unwrap();
        x.write(&mut stream, &[0u16; 3 * 2560]).unwrap();
        y.to_host::<u16>(&mut stream).unwrap();
        x.to_host::<u16>(&mut other).unwrap();
    }
}

#[test]
fn a_graph_replays_its_launches_and_keeps_their_buffers() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut stream, handle) = driver.stream(&gpu);
    let product = load(&gpu, &gemm(TARGET, SPLIT_K));
    let normalize = load(&gpu, &norm());
    let [a, b] = gemm_inputs(&gpu, &mut stream, SPLIT_K);
    let y = gpu
        .zeros(&mut stream, BufferDType::F32, &[128, 128])
        .unwrap();
    let [x, rows, sum] = norm_buffers(&gpu, &mut stream);
    let (a_freed, zeroed) = (
        format!("free {}", address(&a)),
        format!("memset {} 0 ", address(&y)),
    );
    driver.journal();
    driver.seen.clear();
    let launches = vec![
        product.launch(&[&a, &b], &[&y], &[]).unwrap(),
        normalize.launch(&[&x], &[&rows, &sum], &[EPS]).unwrap(),
    ];
    let mut graph = gpu.record(launches).unwrap();
    drop((product, normalize, a, b, y, x, rows, sum));
    assert_eq!(driver.launches().len(), 0);

    for _ in 0..2 {
        stream.replay(&mut graph).unwrap();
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
    let once = ["zero", "launch", "launch"];
    assert_eq!(order, [once, once].concat());

    // An unfinished replay keeps what the graph held.
    driver.hold(handle);
    stream.replay(&mut graph).unwrap();
    drop(graph);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(driver.position(&a_freed), None);
    driver.finish(handle);
    stream.synchronize().unwrap();
    driver.wait_for(&a_freed);
    driver.assert_no_misuse();
}

#[test]
fn an_unfinished_launch_keeps_its_buffers_and_keeps_other_streams_off_them() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut stream, handle) = driver.stream(&gpu);
    let mut other = gpu.stream().unwrap();
    let kernel = load(&gpu, &norm());
    let [x, y, sum] = norm_buffers(&gpu, &mut stream);
    stream.synchronize().unwrap();
    driver.hold(handle);
    stream
        .run(kernel.launch(&[&x], &[&y, &sum], &[EPS]).unwrap())
        .unwrap();

    // Another stream may read what this one reads, but not touch what it writes.
    let not_ready = sys::cudaError_enum_CUDA_ERROR_NOT_READY;
    let [_, other_y, other_sum] = norm_buffers(&gpu, &mut other);
    let reading = kernel.launch(&[&x], &[&other_y, &other_sum], &[EPS]);
    other.run(reading.unwrap()).unwrap();
    let writing = kernel.launch(&[&other_y], &[&x, &other_sum], &[EPS]);
    assert_driver_error(other.run(writing.unwrap()), not_ready);
    assert_driver_error(sum.to_host::<f32>(&mut other), not_ready);
    let fresh = gpu.zeros(&mut stream, BufferDType::F32, &[1]).unwrap();
    assert_driver_error(fresh.to_host::<f32>(&mut other), not_ready);

    let freed = format!("free {}", address(&y));
    drop((x, y, sum, stream));
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(driver.position(&freed), None);
    driver.finish(handle);
    driver.wait_for(&freed);
    driver.assert_no_misuse();
}

/// Another runtime's array. `released` is called where it is let go.
struct HostArray<F: Fn() + Send + Sync + 'static> {
    memory: RawDeviceBuffer,
    released: F,
}

// SAFETY: it holds the storage these describe.
unsafe impl<F: Fn() + Send + Sync + 'static> DeviceAllocation for HostArray<F> {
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

impl<F: Fn() + Send + Sync + 'static> Drop for HostArray<F> {
    fn drop(&mut self) {
        (self.released)();
    }
}

/// `tensor`'s memory, brought back in as another runtime's array.
fn from_host_array(tensor: &Tensor, released: impl Fn() + Send + Sync + 'static) -> Tensor {
    let memory = tensor.storage().clone();
    let (contract, bytes) = (tensor.contract(), memory.len_bytes());
    let storage = RawDeviceBuffer::foreign(Arc::new(HostArray { memory, released }), bytes);
    let dims = &contract.dims[..contract.rank as usize];
    // SAFETY: the tests that call this use the memory only through the tensor it returns.
    unsafe { Tensor::from_storage(contract.dtype, dims, storage) }.unwrap()
}

/// Dropping a stream must not run a buffer's owner while later work is unfinished: were it to panic,
/// the buffers of that work would go with it.
#[test]
fn a_dropped_stream_keeps_unfinished_buffers_whatever_their_owners_do() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut stream, handle) = driver.stream(&gpu);
    let mut other = gpu.stream().unwrap();
    let [first, second] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &[4]).unwrap());
    stream.synchronize().unwrap();
    let here = std::thread::current().id();
    let first = from_host_array(&first, move || {
        assert_ne!(std::thread::current().id(), here)
    });

    driver.hold(handle);
    first.write(&mut stream, &[1.0f32; 4]).unwrap();
    second.write(&mut stream, &[2.0f32; 4]).unwrap();
    driver.step(handle);
    drop(first);
    let dropped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(stream)));
    assert_driver_error(
        second.to_host::<f32>(&mut other),
        sys::cudaError_enum_CUDA_ERROR_NOT_READY,
    );
    assert!(dropped.is_ok());
    driver.finish(handle);
    driver.assert_no_misuse();
}

#[test]
fn a_launch_the_driver_refuses_is_an_error_run_or_recorded() {
    let driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let kernel = load(&gpu, &norm());
    let [x, y, sum] = norm_buffers(&gpu, &mut stream);
    let launch = || kernel.launch(&[&x], &[&y, &sum], &[EPS]).unwrap();
    driver.refuse_launches(true);
    let failed = sys::cudaError_enum_CUDA_ERROR_LAUNCH_FAILED;
    assert_driver_error(stream.run(launch()), failed);
    assert_driver_error(gpu.record(vec![launch()]).map(drop), failed);
    driver.refuse_launches(false);
    stream.run(launch()).unwrap();
}

#[test]
fn an_earlier_failure_is_reported_before_more_work_goes_on() {
    let driver = Driver::take();
    // `Gpu::open` shares its context, whose errors cuda-core's worker thread may take first.
    let context = driver.handle(b"stand_in_host_context");
    // SAFETY: the stand-in never destroys its host context.
    let gpu = unsafe { Gpu::borrow(context, 0, 0, Arc::new(())) }.unwrap();
    let mut stream = gpu.stream().unwrap();
    let tensor = gpu.zeros(&mut stream, BufferDType::F32, &[4]).unwrap();
    let lost = sys::cudaError_enum_CUDA_ERROR_ECC_UNCORRECTABLE;
    gpu.context().record_err(Err::<(), _>(DriverError(lost)));
    assert_driver_error(tensor.write(&mut stream, &[1.0f32; 4]), lost);
    assert_eq!(tensor.to_host::<f32>(&mut stream).unwrap(), [0.0; 4]);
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
        // SAFETY: nor this stream, which nothing else uses.
        let mut stream = unsafe { gpu.borrow_stream(host_stream, stream_owner.clone()) };
        let [x, y, sum] = norm_buffers(&gpu, &mut stream);
        let held = memory_owner.clone();
        let x = from_host_array(&x, move || assert!(Arc::strong_count(&held) > 1));
        let launch = load(&gpu, &norm()).launch(&[&x], &[&y, &sum], &[EPS]);
        stream.run(launch.unwrap()).unwrap();

        let mut elsewhere = Gpu::open(0).unwrap().stream().unwrap();
        let refused = gpu.zeros(&mut elsewhere, BufferDType::F32, &[1]);
        assert_driver_error(refused, sys::cudaError_enum_CUDA_ERROR_INVALID_CONTEXT);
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
    let mut stream = gpu.stream().unwrap();
    let emitted = gemm(TARGET, CLUSTERED);
    let [a, b] = gemm_inputs(&gpu, &mut stream, CLUSTERED);
    let y = gpu
        .zeros(&mut stream, BufferDType::F32, &CLUSTERED[..2])
        .unwrap();
    let launch = load(&gpu, &emitted).launch(&[&a, &b], &[&y], &[]).unwrap();
    stream.run(launch).unwrap();
    assert_eq!(driver.launches()[0].cluster, [2, 1, 1]);
    driver.assert_no_misuse();
}

#[test]
fn a_verified_cubin_launches_and_a_damaged_one_does_not_load() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let emitted = norm();
    let image = image(&emitted);
    // SAFETY: rime-ptx emitted the PTX and its ABI together, and ptxas compiled that PTX.
    let kernel = unsafe { Kernel::load(&gpu, &image) }.unwrap();
    let [x, y, sum] = norm_buffers(&gpu, &mut stream);
    stream
        .run(kernel.launch(&[&x], &[&y, &sum], &[EPS]).unwrap())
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
    let mut stream = gpu.stream().unwrap();
    let emitted = norm();
    let kernel = load(&gpu, &emitted);
    let [x, y, sum] = norm_buffers(&gpu, &mut stream);
    let short = gpu
        .zeros(&mut stream, BufferDType::Bf16, &[2, 2560])
        .unwrap();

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
fn a_write_reads_its_source_only_during_the_call() {
    let driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut stream, handle) = driver.stream(&gpu);
    let tensor = gpu.zeros(&mut stream, BufferDType::F32, &[4]).unwrap();
    let mut data = [1.0f32; 4];
    driver.hold(handle);
    tensor.write(&mut stream, &data).unwrap();
    data.fill(2.0);
    driver.finish(handle);
    assert_eq!(tensor.to_host::<f32>(&mut stream).unwrap(), [1.0; 4]);
}

#[test]
fn a_tensor_is_exactly_its_shape() {
    let _driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let data: Vec<u16> = (0..12).collect();
    let tensor = gpu
        .from_host(&mut stream, BufferDType::Bf16, &[3, 4], &data)
        .unwrap();
    assert_eq!(tensor.to_host::<u16>(&mut stream).unwrap(), data);
    let wire = encode_buffer_contracts(&[tensor.contract()], &[]).unwrap();
    assert_eq!(
        decode_buffer_contracts(&wire).unwrap().0,
        [tensor.contract()]
    );

    let row = tensor.storage().slice_bytes(8, 8).unwrap();
    // SAFETY: nothing else uses the memory, here or below.
    let row = unsafe { Tensor::from_storage(BufferDType::Bf16, &[4], row) }.unwrap();
    assert_eq!(row.to_host::<u16>(&mut stream).unwrap(), data[4..8]);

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
        gpu.from_host(&mut stream, BufferDType::Bf16, &[3, 4], &data[..11]),
        Err(RuntimeError::Bytes {
            expected: 24,
            got: 22,
            ..
        })
    ));
    assert!(matches!(
        tensor.to_host::<f32>(&mut stream),
        Err(RuntimeError::HostType {
            expected: 2,
            got: 4,
            ..
        })
    ));
    for dims in [&[] as &[u64], &[3, 0], &[1; 5], &[u64::MAX, 2]] {
        assert!(matches!(
            gpu.zeros(&mut stream, BufferDType::F32, dims),
            Err(RuntimeError::Shape { .. })
        ));
    }
}
