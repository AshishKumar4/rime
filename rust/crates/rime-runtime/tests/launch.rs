//! Launches kernels `rime-ptx` emits through the stand-in driver (`stand_in_driver.cpp`), and reads
//! back what the driver was asked to do. Run it with `sh test.sh`.

mod common;
#[path = "launch/ranks.rs"]
mod ranks;

use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use common::{CLUSTERED, SPLIT_K, dense, gemm, gemm_of, image, load, rmsnorm};
use cuda_core::{Context, DeviceAllocation, DriverError, RawDeviceBuffer, sys};
use libloading::Library;
use rime_facts::TargetSm;
use rime_ffi::FfiError;
use rime_graph::PlanError;
use rime_ptx::codegen::gemm::GemmPlanRequest;
use rime_ptx::codegen::ir::{GeneratedKernel, MmaDType};
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::tma::{decode_buffer_contracts, encode_buffer_contracts};
use rime_runtime::{
    BufferDType, Gpu, Graph, Host, Kernel, Launch, RuntimeError, Scalar, Step, Stream, Tensor, Value,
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
        driver.refuse_events(false);
        driver.set(b"stand_in_refuse_allocs", 0);
        for setting in [
            &b"stand_in_reach_out"[..],
            b"stand_in_delay",
            b"stand_in_refuse_joining",
            b"stand_in_refuse_node_updates",
            b"stand_in_refuse_child_updates",
            b"stand_in_refuse_child_updates_invalid",
        ] {
            driver.refuse(setting, false);
        }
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

    /// The handle in the journal's last line that starts with `made`, such as "create-graph ".
    fn last(&mut self, made: &str) -> String {
        let handle = |line: &String| line.strip_prefix(made).map(str::to_owned);
        self.journal().iter().rev().find_map(handle).unwrap()
    }

    fn assert_no_misuse(&mut self) {
        for fault in [
            "use-after-free",
            "double-free",
            "misaligned",
            "wrong-context",
            "unset-condition",
        ] {
            assert_eq!(self.position(fault), None, "{:#?}", self.seen);
        }
    }

    fn refuse_launches(&self, refuse: bool) {
        self.refuse(b"stand_in_refuse_launches", refuse);
    }

    fn refuse_events(&self, refuse: bool) {
        self.refuse(b"stand_in_refuse_events", refuse);
    }

    /// Has each node added to a graph journalled, numbered, with the nodes it waits for.
    fn journal_edges(&self, journal_them: bool) {
        self.set(b"stand_in_journal_edges", journal_them.into());
    }

    fn refuse(&self, function: &[u8], refuse: bool) {
        self.set(function, refuse.into());
    }

    fn set(&self, function: &[u8], value: c_int) {
        type Set = unsafe extern "C" fn(c_int);
        // SAFETY: `function` is one of the stand-in's own with this signature.
        unsafe { self.library.get::<Set>(function).unwrap()(value) }
    }

    fn set_capability(&self, major: c_int, minor: c_int) {
        type Set = unsafe extern "C" fn(c_int, c_int);
        // SAFETY: the stand-in defines this function with this signature.
        unsafe { self.library.get::<Set>(b"stand_in_set_capability").unwrap()(major, minor) }
    }

    fn set_blocking_launch_world(&self, id: &rime_runtime::CommunicatorId, block: bool) {
        type SetWorld = unsafe extern "C" fn(*const std::ffi::c_char, c_int) -> c_int;
        let bytes = id.to_bytes();
        // SAFETY: the stand-in defines this function taking a 128-byte `ncclUniqueId` prefix.
        let found = unsafe {
            self.library
                .get::<SetWorld>(b"stand_in_blocking_graph_launch_world")
                .unwrap()(bytes.as_ptr().cast(), block.into())
        };
        assert_eq!(found, 1, "communicator world must exist before toggling blocking launch");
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
        Err(RuntimeError::Driver(error)) if error == DriverError(code) => {}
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
    // Innermost dimension first: input maps A, B plus Blackwell TMA reduce-add output map Y when emitted.
    let mut want = vec![
        (address(&a), [SPLIT_K[2], 128]),
        (address(&b), [SPLIT_K[2], 128]),
    ];
    if emitted.formal_abi.tma_expectations.len() == 3 {
        want.push((address(&y), [SPLIT_K[1], SPLIT_K[0]]));
    }
    assert_eq!(maps, want);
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
    a.write(&mut busy, &vec![0u16; (SPLIT_K[0] * SPLIT_K[2]) as usize]).unwrap();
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
    // A step of this device's tensors alone, on the other.
    let mut copy = Step::new();
    let [from, to] = [&a, &b].map(|tensor| copy.tensor(tensor));
    copy.copy(from, to).unwrap();
    let elsewhere = host.compile(&mut host_stream, copy);
    assert_driver_error(elsewhere.map(drop), invalid_context);
    let mut empty = gpu.compile(&mut stream, Step::new()).unwrap();
    assert_driver_error(host_stream.replay(&mut empty), invalid_context);
    let host_kernel = load(&host, &gemm(TARGET, SPLIT_K));
    assert_driver_error(host_kernel.launch(&[&a, &b], &[&y], &[]), invalid_context);
    // The other device's kernel, on this one's tensors.
    let theirs = gpu.compile(&mut stream, product(&host_kernel, &a, &b, &y));
    assert_driver_error(theirs.map(drop), invalid_context);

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
    let mut step = Step::new();
    let values = [&x, &y, &sum].map(|tensor| step.tensor(tensor));
    step.launch(&kernel, &values[..1], &values[1..], &[EPS])
        .unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    driver.hold(handle);
    for _ in 0..20 {
        stream
            .run(kernel.launch(&[&x], &[&y, &sum], &[EPS]).unwrap())
            .unwrap();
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

/// Copies to the host's pinned memory go on the stream in its order and wait for nothing: one put on a stream that is
/// held is there once the stream goes on, as is a copy of one tensor into another of the device's.
#[test]
fn copies_to_the_host_go_on_the_stream_and_wait_for_nothing() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut stream, handle) = driver.stream(&gpu);
    let values: Vec<f32> = (0..16).map(|nth| nth as f32).collect();
    let staging = gpu.staging(16).unwrap();
    driver.journal();
    driver.seen.clear();
    let tensor = gpu.from_host(&mut stream, BufferDType::F32, &[16], &values).unwrap();
    let copy = gpu.uninitialized(&mut stream, BufferDType::F32, &[16]).unwrap();
    driver.hold(handle);
    tensor.copy_into(&mut stream, &copy).unwrap();
    let consumer = gpu.context().new_stream().unwrap();
    let ready = stream.mark().unwrap();
    // SAFETY: the consumer belongs to this context and outlives the wait.
    unsafe { ready.wait_on(consumer.cu_stream()) }.unwrap();
    drop(ready);
    // SAFETY: the stream is live. Waiting must leave its producer pending.
    assert_eq!(unsafe { sys::cuStreamQuery(consumer.cu_stream()) }, sys::cudaError_enum_CUDA_ERROR_NOT_READY);
    staging.copy_from(&mut stream, &copy, 8, 16).unwrap();
    driver.finish(handle);
    consumer.synchronize().unwrap();
    stream.synchronize().unwrap();
    // SAFETY: the stream is past the copy.
    let bytes = unsafe { staging.bytes(16) };
    let want: Vec<u8> = values[2..6].iter().flat_map(|value| value.to_le_bytes()).collect();
    assert_eq!(bytes, want);
    assert!(staging.copy_from(&mut stream, &copy, 60, 8).is_err());
    // Increasing payloads that fit the same pinned allocation must not
    // accumulate a new buffer for every slightly larger set of weights.
    let expected: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    for bytes in 33..=64 {
        let staging = gpu.transfer_staging(bytes).unwrap();
        staging.copy_from(&mut stream, &copy, 0, bytes).unwrap();
        stream.synchronize().unwrap();
        // SAFETY: the DMA initialized precisely these bytes and is over.
        let found = unsafe { staging.bytes(bytes) };
        assert_eq!(found, &expected[..bytes]);
    }
    assert_eq!(driver.journal().iter().filter(|line| line.starts_with("pin ")).count(), 1);
    // A portable host source is visible even to an unlinked GPU. No
    // intermediate staging is necessary, and the source may be reused
    // immediately on its stream without racing the transfer.
    let remote = Gpu::open(2).unwrap();
    let mut dest = remote.stream().unwrap();
    let source = gpu.pinned(BufferDType::F32, &[16]).unwrap();
    driver.journal();
    driver.seen.clear();
    // The mapped allocation starts at zero. With the source held, a
    // premature read sees those zeros and a late one sees the overwrite.
    driver.hold(handle);
    source.write(&mut stream, &values).unwrap();
    let pulled = remote.from_peer(&mut dest, &mut stream, &source, false).unwrap();
    // Both held small uploads pack into the reused 64 KiB pinned slab with zero new pins,
    // and the direct peer handoff needs no further staging even while that slab is busy.
    assert!(!driver.journal().iter().any(|line| line.starts_with("pin ")));
    source.write(&mut stream, &[-1.0f32; 16]).unwrap();
    driver.finish(handle);
    stream.synchronize().unwrap();
    assert_eq!(pulled.to_host::<f32>(&mut dest).unwrap(), values);
    assert!(!driver.journal().iter().any(|line| line.starts_with("pin ")));
    driver.assert_no_misuse();
}

/// What a test's host was sent, by channel, and what it gives back.
struct Recorder {
    sent: Mutex<Vec<(i64, Vec<u8>)>>,
    gives: Vec<u8>,
}

impl Host for Recorder {
    fn send(&self, channel: i64, bytes: &[u8]) -> Result<(), String> {
        self.sent.lock().unwrap_or_else(PoisonError::into_inner).push((channel, bytes.to_vec()));
        Ok(())
    }

    fn receive(&self, _: i64, into: &mut [u8]) -> Result<(), String> {
        into.copy_from_slice(&self.gives[..into.len()]);
        Ok(())
    }
}

/// A step sends to the host and receives from it where it says, each once all before it is done, and in a loop at every
/// turn; one that has no host for that says so.
#[test]
fn transfers_call_the_host_where_the_step_has_them() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let mut step = Step::new();
    let given = step.argument(BufferDType::F32, &[4]).unwrap();
    let got = step.argument(BufferDType::F32, &[4]).unwrap();
    step.transfer(1, Some(given), true).unwrap();
    step.repeat(2, |step| step.transfer(2, Some(given), true)).unwrap();
    step.transfer(3, Some(got), false).unwrap();
    step.transfer(4, None, true).unwrap();
    step.transfer(5, Some(got), true).unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    let (values, back) = ([1f32, 2.0, 3.0, 4.0], [5f32, 6.0, 7.0, 8.0]);
    let a = gpu.from_host(&mut stream, BufferDType::F32, &[4], &values).unwrap();
    let b = gpu.uninitialized(&mut stream, BufferDType::F32, &[4]).unwrap();
    let bytes = |of: &[f32]| -> Vec<u8> { of.iter().flat_map(|value| value.to_le_bytes()).collect() };
    let host = Recorder { sent: Mutex::new(Vec::new()), gives: bytes(&back) };
    stream.synchronize().unwrap();
    for (from, to, values) in [(&a, &b, values), (&b, &a, back)] {
        stream.replay_with(&mut graph, &[from, to], Some(&host)).unwrap();
        let sent = std::mem::take(&mut *host.sent.lock().unwrap_or_else(PoisonError::into_inner));
        assert_eq!(sent, [(1, bytes(&values)), (2, bytes(&values)), (2, bytes(&values)), (4, vec![]), (5, bytes(&back))]);
    }
    assert_eq!(b.to_host::<f32>(&mut stream).unwrap(), back);
    let refused = stream.replay_with(&mut graph, &[&a, &b], None);
    assert!(matches!(refused, Err(RuntimeError::Transfer { channel: 1, .. })), "{refused:?}");
    driver.assert_no_misuse();
}

/// A change to a base rebinds its nested views in a conditional graph. An alias failure must leave
/// the previous bindings intact, including an overlap with memory fixed at graph construction.
#[test]
fn a_loop_rebinds_views_after_a_rejected_replay() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let mut step = Step::new();
    let stride = rime_graph::ALIGN / 4;
    let dims = [3 * stride];
    let from = step.argument(BufferDType::U32, &dims).unwrap();
    let span = step.within(from, rime_graph::ALIGN, BufferDType::U32, &[2 * stride]).unwrap();
    let last = step.within(span, rime_graph::ALIGN, BufferDType::U32, &[stride]).unwrap();
    let to = step.argument(BufferDType::U32, &[stride]).unwrap();
    let fixed = gpu.zeros(&mut stream, BufferDType::U32, &[stride]).unwrap();
    let kept = step.tensor(&fixed);
    step.repeat(2, |step| {
        step.copy(last, to)?;
        step.copy(to, kept)
    }).unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    let to = gpu.zeros(&mut stream, BufferDType::U32, &[stride]).unwrap();
    let runs = [2u32, 7].map(|value| {
        let mut words = vec![0; dims[0] as usize];
        words[2 * stride as usize..].fill(value);
        gpu.from_host(&mut stream, BufferDType::U32, &dims, &words).unwrap()
    });
    // Sibling views are one dependency in the plan but remain separate ranges for CUDA.
    for offset in [1, 2] {
        let mut copy = Step::new();
        let root = copy.argument(BufferDType::U32, &[4 * stride]).unwrap();
        let mut view = |start| copy.within(root, start, BufferDType::U32, &[2 * stride]).unwrap();
        let (left, right) = (view(0), view(offset * rime_graph::ALIGN));
        copy.copy(left, right).unwrap();
        let mut copied = gpu.compile(&mut stream, copy).unwrap();
        let words: Vec<_> = (0..4 * stride as u32).collect();
        let root = gpu.from_host(&mut stream, BufferDType::U32, &[4 * stride], &words).unwrap();
        let result = stream.replay_with(&mut copied, &[&root], None);
        if offset == 1 {
            assert!(matches!(result, Err(RuntimeError::Buffers(_))));
        } else {
            result.unwrap();
            let after = root.to_host::<u32>(&mut stream).unwrap();
            assert_eq!(after, words[..2 * stride as usize].repeat(2));
        }
    }
    for (nth, &value) in [2u32, 2, 7].iter().enumerate() {
        let from = &runs[usize::from(nth == 2)];
        stream.replay_with(&mut graph, &[from, &to], None).unwrap();
        assert_eq!(fixed.to_host::<u32>(&mut stream).unwrap(), vec![value; stride as usize]);
        assert!(matches!(graph.ready(&[from, &fixed]), Err(RuntimeError::Buffers(_))));
    }
    driver.assert_no_misuse();
}

/// `y = a @ b.T` as a step of its own.
fn product(kernel: &Kernel, a: &Tensor, b: &Tensor, y: &Tensor) -> Step {
    let mut step = Step::new();
    let [a, b, y] = [a, b, y].map(|tensor| step.tensor(tensor));
    step.launch(kernel, &[a, b], &[y], &[]).unwrap();
    step
}

/// The addresses a journalled launch was given: its pointers, and those in its tensor maps.
fn pointers(launched: &Launched) -> Vec<u64> {
    let first = |param: &Vec<u8>| u64::from_le_bytes(param[..8].try_into().unwrap());
    launched
        .params
        .iter()
        .filter(|param| param.len() >= 8)
        .map(first)
        .collect()
}

/// Two branches that meet: `h1 = norm(x)`, `h2 = norm(x)`, `y = h1 @ h2.T`. The stand-in runs what may
/// run at once in the opposite order, so a missing wait would show.
#[test]
fn a_step_runs_in_one_graph_with_only_the_waits_it_needs() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let normalize = load(&gpu, &rmsnorm(TARGET, ReductionIoDType::Bf16, SPLIT_K[2] as u32));
    let matmul = load(&gpu, &gemm(TARGET, SPLIT_K));
    let x = gpu
        .zeros(&mut stream, BufferDType::Bf16, &[128, SPLIT_K[2]])
        .unwrap();
    let y = gpu
        .zeros(&mut stream, BufferDType::F32, &[128, 128])
        .unwrap();
    let build = |mut step: Step, x: &Tensor, y: &Tensor, normalize: &Kernel, matmul: &Kernel, with_transfer: bool| {
        let [from, to] = [x, y].map(|tensor| step.tensor(tensor));
        let mut normed = || {
            let rows = step.workspace(BufferDType::Bf16, &[128, SPLIT_K[2]]).unwrap();
            let scale = step.workspace(BufferDType::F32, &[128]).unwrap();
            step.launch(normalize, &[from], &[rows, scale], &[EPS]).unwrap();
            rows
        };
        let (left, right) = (normed(), normed());
        step.launch(matmul, &[left, right], &[to], &[]).unwrap();
        if with_transfer {
            step.transfer(1, Some(from), true).unwrap();
        }
        step
    };
    let step = build(Step::new(), &x, &y, &normalize, &matmul, false);
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    let handle = driver.last("create-graph ");
    let bytes = graph.plan().plan.bytes;
    let size = format!(" {bytes}");
    let allocated = |line: &&String| line.starts_with("allocate ") && line.ends_with(&size);
    let workspace = driver.journal().iter().rev().find(allocated).unwrap();
    let workspace = workspace.split(' ').nth(1).unwrap().to_owned();
    let input = address(&x);
    driver.seen.clear();

    // The norms wait for nothing, nor does zeroing `y`. The product waits for all three.
    let plan = &graph.plan().plan;
    assert_eq!(plan.waits, [vec![], vec![], vec![], vec![0, 1, 2]]);
    // Both results are held for the product. So is each norm's scale, while the other norm may run.
    let rows = 128 * SPLIT_K[2] * 2;
    assert_eq!(
        (plan.bytes, plan.bound.bytes),
        (2 * rows + 2 * 512, 2 * rows + 2 * 512)
    );

    drop((normalize, matmul, x));
    for _ in 0..2 {
        stream.replay(&mut graph).unwrap();
    }
    let launches = driver.launches();
    let [second, first, last] =
        <[&Launched; 3]>::try_from(launches[..3].iter().collect::<Vec<_>>())
            .ok()
            .unwrap();
    // Each norm writes where the product reads, and they write apart.
    let (left, right) = (pointers(first)[1], pointers(second)[1]);
    assert_eq!(pointers(last)[..2], [left, right]);
    assert!(left.abs_diff(right) >= rows);
    assert_eq!(launches.len(), 6);
    let zeroed = driver.position(&format!("memset {} 0 ", address(&y)));
    assert!(zeroed.is_some() && zeroed < driver.position(&format!("launch {}", last.symbol)));

    // It holds `x` and its workspace, both let go of by all others some time ago.
    std::thread::sleep(Duration::from_millis(50));
    for held in [&input.to_string(), &workspace] {
        assert_eq!(driver.position(&format!("free {held}")), None);
    }
    drop((stream, graph));
    driver.wait_for(&format!("destroy-graph {handle}"));
    let mut stream = gpu.stream().unwrap();
    had_again(&gpu, &mut stream, bytes as usize, workspace.parse().unwrap());

    // With `serial_compute()`, independent compute launches share a zero-byte compute token so
    // the second norm reuses the first norm's scale buffer, while an independent host transfer
    // carries no compute-token wait in the graph dependency plan (`waits == []`) and still
    // delivers its payload to the host on replay.
    let normalize = load(&gpu, &rmsnorm(TARGET, ReductionIoDType::Bf16, SPLIT_K[2] as u32));
    let matmul = load(&gpu, &gemm(TARGET, SPLIT_K));
    let x_vals: Vec<u16> = (0..128 * SPLIT_K[2]).map(|i| (i & 0x3fff) as u16).collect();
    let x_bytes: Vec<u8> = x_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x = gpu.from_host(&mut stream, BufferDType::Bf16, &[128, SPLIT_K[2]], &x_vals).unwrap();
    let serial = build(Step::new().serial_compute(), &x, &y, &normalize, &matmul, true);
    let mut serial_graph = gpu.compile(&mut stream, serial).unwrap();
    let serial_plan = &serial_graph.plan().plan;
    assert_eq!(serial_plan.waits, [vec![], vec![0], vec![1], vec![2], vec![]]);
    assert_eq!((serial_plan.bytes, serial_plan.bound.bytes), (2 * rows + 512, 2 * rows + 512));
    driver.seen.clear();
    let host = Recorder { sent: Mutex::new(Vec::new()), gives: Vec::new() };
    stream.replay_with(&mut serial_graph, &[], Some(&host)).unwrap();
    assert_eq!(driver.launches().len(), 3);
    let sent = std::mem::take(&mut *host.sent.lock().unwrap_or_else(PoisonError::into_inner));
    assert_eq!(sent, [(1, x_bytes)]);
    drop((serial_graph, normalize, matmul, x, y, stream));
    driver.assert_no_misuse();
}

#[test]
fn a_replayed_graph_holds_its_buffers_until_it_is_done() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut stream, handle) = driver.stream(&gpu);
    let kernel = load(&gpu, &gemm(TARGET, SPLIT_K));
    let [a, b] = gemm_inputs(&gpu, &mut stream, SPLIT_K);
    let y = gpu
        .zeros(&mut stream, BufferDType::F32, &[128, 128])
        .unwrap();
    let mut graph = gpu
        .compile(&mut stream, product(&kernel, &a, &b, &y))
        .unwrap();
    let (at, bytes) = (address(&a), a.storage().len_bytes());
    let destroyed = format!("destroy-graph {}", driver.last("create-graph "));
    drop(kernel);
    driver.hold(handle);
    stream.replay(&mut graph).unwrap();
    let mut other = gpu.stream().unwrap();
    assert_driver_error(
        y.to_host::<f32>(&mut other),
        sys::cudaError_enum_CUDA_ERROR_NOT_READY,
    );
    a.to_host::<u16>(&mut other).unwrap();
    drop((graph, a, b, y));
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(driver.position(&destroyed), None);
    assert!(other_than(&gpu, &mut other, bytes, at));
    driver.finish(handle);
    stream.synchronize().unwrap();
    had_again(&gpu, &mut other, bytes, at);
    driver.assert_no_misuse();
}

/// The operations of a step's plan, by what each waits for, and those of its one loop.
fn waits(graph: &Graph) -> (&[Vec<usize>], &[Vec<usize>]) {
    let plan = graph.plan();
    let [(_, turn)] = &plan.loops[..] else {
        panic!("one loop")
    };
    (&plan.plan.waits, &turn.plan.waits)
}

#[test]
fn a_loop_takes_its_turns_without_the_host_and_each_reuses_the_same_workspace() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let kernel = load(&gpu, &norm());
    let [x, after, _] = norm_buffers(&gpu, &mut stream);
    let mut step = Step::new();
    let (x, after) = (step.tensor(&x), step.tensor(&after));
    // x = norm(x), five times over, then a copy of it.
    let mut inner = None;
    step.repeat(5, |step| {
        let y = step.workspace(BufferDType::Bf16, &[3, 2560])?;
        let scale = step.workspace(BufferDType::F32, &[3])?;
        inner = Some(y);
        step.launch(&kernel, &[x], &[y, scale], &[EPS])?;
        step.copy(y, x)
    })
    .unwrap();
    step.copy(x, after).unwrap();
    let ended = step.copy(inner.unwrap(), x);
    assert!(matches!(ended, Err(RuntimeError::OutOfScope)));
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    // The counter is set, then the condition, then the loop runs, then its result is copied. In a turn,
    // counting waits for nothing.
    let (around, turn) = waits(&graph);
    assert_eq!(around, [vec![], vec![0], vec![1], vec![2]]);
    assert_eq!(turn, [vec![], vec![0], vec![]]);
    driver.journal();
    driver.seen.clear();

    for replay in 1..=2 {
        stream.replay(&mut graph).unwrap();
        let turns = driver
            .journal()
            .iter()
            .filter(|line| *line == "turn")
            .count();
        assert_eq!(turns, 5 * replay);
    }
    let norms: Vec<Vec<u64>> = (driver.launches().iter())
        .filter(|launched| launched.symbol != "rime_count")
        .map(pointers)
        .collect();
    assert_eq!(norms.len(), 10);
    assert!(norms.iter().all(|used| *used == norms[0]));
    driver.assert_no_misuse();
}

/// CUDA sets no condition again for a loop's second turn, so a loop in it has to.
#[test]
fn a_loop_in_a_loop_takes_all_its_turns_every_time() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let [from, to] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &[4]).unwrap());
    let mut step = Step::new();
    let [from, to] = [&from, &to].map(|tensor| step.tensor(tensor));
    step.repeat(3, |step| step.repeat(2, |step| step.copy(from, to)))
        .unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    for replay in 1..=2 {
        stream.replay(&mut graph).unwrap();
        let copies = driver
            .journal()
            .iter()
            .filter(|line| line.starts_with("copy "))
            .count();
        assert_eq!(copies, 6 * replay);
    }
    driver.assert_no_misuse();
}

/// `while flags[0] != 0 { flags[0] = flags[1]; flags[1] = flags[2]; flags[2] = 0 }`, so one turn for
/// each flag set before the first that is not.
#[test]
fn a_loop_on_a_flag_looks_before_every_turn() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let mut word = || gpu.zeros(&mut stream, BufferDType::U32, &[1]).unwrap();
    let flags = [word(), word(), word(), word()];
    let mut step = Step::new();
    let shift: [Value; 4] = [0, 1, 2, 3].map(|i| step.tensor(&flags[i]));
    step.repeat_while(shift[0], |step| {
        step.copy(shift[1], shift[0])?;
        step.copy(shift[2], shift[1])?;
        step.copy(shift[3], shift[2])
    })
    .unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    // In a turn the copies follow one another, and looking at the flag waits only for the first.
    assert_eq!(
        waits(&graph),
        (
            &[vec![], vec![0]][..],
            &[vec![], vec![0], vec![1], vec![0]][..]
        )
    );
    for (set, turns) in [
        ([0, 1, 1], 0),
        ([1, 0, 1], 1),
        ([1, 1, 0], 2),
        ([1, 1, 1], 3),
    ] {
        for (flag, value) in flags.iter().zip(set) {
            flag.write(&mut stream, &[value as u32]).unwrap();
        }
        driver.journal();
        driver.seen.clear();
        stream.replay(&mut graph).unwrap();
        assert_eq!(
            driver
                .journal()
                .iter()
                .filter(|line| *line == "turn")
                .count(),
            turns,
            "{set:?}"
        );
    }
    driver.assert_no_misuse();
}

/// What a panic in a loop's body does to the step is what an error does: the loop is not there, and all
/// that is added before and after it is.
#[test]
fn a_panic_in_a_loop_takes_only_that_loop_with_it() {
    let _driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let [from, to] = [(); 2].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &[4]).unwrap());
    let mut step = Step::new();
    let [from, to] = [&from, &to].map(|tensor| step.tensor(tensor));
    step.repeat(3, |step| {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            step.repeat(2, |step| {
                step.copy(to, from).unwrap();
                panic!("as a body may")
            })
        }));
        assert!(caught.is_err());
        step.copy(from, to)
    })
    .unwrap();
    let graph = gpu.compile(&mut stream, step).unwrap();
    // The copy and the count, and no loop.
    let [(_, turn)] = &graph.plan().loops[..] else {
        panic!("one loop")
    };
    assert_eq!((turn.program.ops.len(), turn.loops.len()), (2, 0));
}

/// A tensor a loop writes before reading is its own affair, though the loop may take no turns. Reading it
/// after the loop is not, unless something surely writes it in between.
#[test]
fn a_loop_that_may_not_run_can_still_use_workspace_around_it() {
    let _driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let mut word = || gpu.zeros(&mut stream, BufferDType::U32, &[1]).unwrap();
    let [flag, zero, x, y] = [word(), word(), word(), word()];
    let mut build = |written_after: bool| {
        let mut step = Step::new();
        let [flag, zero, x, y] = [&flag, &zero, &x, &y].map(|tensor| step.tensor(tensor));
        let between = step.workspace(BufferDType::U32, &[1])?;
        step.repeat_while(flag, |step| {
            step.copy(x, between)?;
            step.copy(between, y)?;
            step.copy(zero, flag)
        })?;
        if written_after {
            step.copy(zero, between)?;
        }
        step.copy(between, x)?;
        gpu.compile(&mut stream, step)
    };
    build(true).unwrap();
    let refused = build(false).map(drop);
    let unwritten = matches!(
        refused,
        Err(RuntimeError::Plan(PlanError::ReadBeforeWrite { op: 2, .. }))
    );
    assert!(unwritten, "{refused:?}");

    // A turn that may write it and then surely does has written it.
    let mut step = Step::new();
    let [flag, zero, x, y] = [&flag, &zero, &x, &y].map(|tensor| step.tensor(tensor));
    let between = step.workspace(BufferDType::U32, &[1]).unwrap();
    step.repeat(2, |step| {
        step.repeat_while(flag, |step| {
            step.copy(x, between)?;
            step.copy(zero, flag)
        })?;
        step.copy(zero, between)
    })
    .unwrap();
    step.copy(between, y).unwrap();
    gpu.compile(&mut stream, step).unwrap();
}

/// Letting a graph go destroys it whatever error its context has yet to report, and leaves that error to
/// be reported, though the last use of a kernel's module goes with it.
#[test]
fn a_dropped_graph_is_destroyed_and_hides_no_error() {
    let mut driver = Driver::take();
    let context = driver.handle(b"stand_in_host_context");
    // SAFETY: the stand-in never destroys its host context.
    let gpu = unsafe { Gpu::borrow(context, 0, 0, Arc::new(())) }.unwrap();
    let mut stream = gpu.stream().unwrap();
    let kernel = load(&gpu, &norm());
    let unloaded = format!("unload {}", driver.last("load "));
    let tensors = norm_buffers(&gpu, &mut stream);
    let mut step = Step::new();
    let values = tensors.each_ref().map(|tensor| step.tensor(tensor));
    step.launch(&kernel, &values[..1], &values[1..], &[EPS])
        .unwrap();
    let graph = gpu.compile(&mut stream, step).unwrap();
    let handle = driver.last("create-graph ");
    drop(kernel);
    assert_eq!(driver.position(&unloaded), None);
    gpu.context().record_err(Err::<(), _>(DriverError(LOST)));
    drop(graph);
    for destroyed in ["destroy-exec", "destroy-graph"] {
        assert!(driver.position(&format!("{destroyed} {handle}")).is_some());
    }
    assert!(driver.position(&unloaded).is_some());
    assert_driver_error(stream.synchronize(), LOST);

    // So too for the device's pool, whose streams may outlive it.
    gpu.context().record_err(Err::<(), _>(DriverError(LOST)));
    drop(gpu);
    assert_driver_error(stream.synchronize(), LOST);
}

/// Work that nothing could show to be done is not started, and its buffers are not held for it.
#[test]
fn work_is_not_started_without_an_event() {
    let driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut stream, handle) = driver.stream(&gpu);
    driver.hold(handle);
    let tensor = gpu.zeros(&mut stream, BufferDType::F32, &[4]).unwrap();
    driver.refuse_events(true);
    let refused = tensor.write(&mut stream, &[1.0f32; 4]);
    driver.refuse_events(false);
    driver.finish(handle);
    assert_driver_error(refused, sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY);
    assert_eq!(tensor.to_host::<f32>(&mut stream).unwrap(), [0.0; 4]);
    let (at, bytes) = (address(&tensor), tensor.storage().len_bytes());
    drop(tensor);
    had_again(&gpu, &mut stream, bytes, at);
}

/// Memory a tensor lets go of, once the device is done with it, is the next tensor's of its size, on any stream, and the
/// driver neither frees nor allocates it again; a device that is let go of frees it.
#[test]
fn memory_let_go_of_is_another_tensors_without_the_driver() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut stream, handle) = driver.stream(&gpu);
    let mut other = gpu.stream().unwrap();
    let first = gpu.zeros(&mut stream, BufferDType::F32, &[64]).unwrap();
    stream.synchronize().unwrap();
    let (at, bytes) = (address(&first), first.storage().len_bytes());
    driver.hold(handle);
    first.write(&mut stream, &[1.0f32; 64]).unwrap();
    drop(first);
    std::thread::sleep(Duration::from_millis(50));
    stream.release_finished().unwrap();
    assert!(other_than(&gpu, &mut other, bytes, at));
    driver.finish(handle);
    stream.synchronize().unwrap();
    had_again(&gpu, &mut other, bytes, at);
    let allocated = |driver: &mut Driver| driver.journal().iter().filter(|line| line.starts_with("allocate ")).count();
    let before = allocated(&mut driver);
    for _ in 0..8 {
        let again = gpu.uninitialized(&mut stream, BufferDType::F32, &[64]).unwrap();
        assert_eq!(address(&again), at);
    }
    assert_eq!((allocated(&mut driver), driver.position(&format!("free {at}"))), (before, None));
    drop((stream, other, gpu));
    driver.wait_for(&format!("free {at}"));
    driver.assert_no_misuse();
}

/// Set once this is dropped, which may then panic.
struct Owner {
    gone: Arc<AtomicBool>,
    panics: bool,
}

impl Owner {
    fn new(panics: bool) -> (Self, Arc<AtomicBool>) {
        let gone = Arc::new(AtomicBool::new(false));
        (
            Self {
                gone: gone.clone(),
                panics,
            },
            gone,
        )
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        self.gone.store(true, Ordering::SeqCst);
        assert!(!self.panics, "as an owner may");
    }
}

/// Wait for retirement without recycling the same probes. If retirement
/// happens between a batch's last allocation and its drop, a LIFO pool
/// would otherwise put that entire batch back above the wanted address.
fn had_again(gpu: &Gpu, stream: &mut Stream, bytes: usize, at: u64) {
    let mut held = Vec::new();
    wait_until("its memory is another tensor's", || {
        let tensor = gpu.uninitialized(stream, BufferDType::U8, &[bytes as u64]).unwrap();
        if address(&tensor) == at {
            // Return the wanted address last, for the next allocation.
            held.clear();
            true
        } else {
            held.push(tensor);
            false
        }
    });
}

/// Whether a tensor of `bytes` on `stream` now has other memory than that at `at`.
fn other_than(gpu: &Gpu, stream: &mut Stream, bytes: usize, at: u64) -> bool {
    address(&gpu.uninitialized(stream, BufferDType::U8, &[bytes as u64]).unwrap()) != at
}

/// Waits for what a test expects of another thread. `what` is how it failed.
fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < Duration::from_secs(10), "{what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

const LOST: sys::CUresult = sys::cudaError_enum_CUDA_ERROR_ECC_UNCORRECTABLE;

/// The error `gpu` was left to report is still there for `stream` to report. A drop on another thread may
/// have it put aside for a moment.
fn assert_reported(stream: &mut Stream) {
    let mut reported = Ok(());
    wait_until("the error is lost", || {
        reported = stream.synchronize();
        reported.is_err()
    });
    assert_driver_error(reported, LOST);
}

/// A stream let go of while its context has an error to report still holds what its work uses until that is
/// done. Then all of it goes, the stream last, and the error is still there.
#[test]
fn a_dropped_stream_leaks_nothing_and_hides_no_error() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut other = gpu.stream().unwrap();
    let handle = driver.handle(b"stand_in_host_stream");
    let (owner, stream_gone) = Owner::new(false);
    // SAFETY: the stand-in never destroys the stream, and it belongs to any context.
    let mut stream = unsafe { gpu.borrow_stream(handle, Arc::new(owner)) };
    let ours = gpu.zeros(&mut stream, BufferDType::F32, &[4]).unwrap();
    let memory = gpu.zeros(&mut other, BufferDType::F32, &[4]).unwrap();
    let (owner, theirs_gone) = Owner::new(false);
    let theirs = from_host_array(&memory, move || {
        let _ = &owner;
    });
    stream.synchronize().unwrap();
    other.synchronize().unwrap();
    let (at, bytes) = (address(&ours), ours.storage().len_bytes());

    driver.hold(handle);
    ours.write(&mut stream, &[1.0f32; 4]).unwrap();
    theirs.write(&mut stream, &[1.0f32; 4]).unwrap();
    drop((ours, theirs));
    gpu.context().record_err(Err::<(), _>(DriverError(LOST)));
    drop(stream);
    // Whatever waits for the work has had time to look, more than once.
    std::thread::sleep(Duration::from_millis(50));
    assert!(!theirs_gone.load(Ordering::SeqCst));
    assert!(!stream_gone.load(Ordering::SeqCst));

    driver.finish(handle);
    wait_until("another's buffer is leaked", || {
        theirs_gone.load(Ordering::SeqCst)
    });
    wait_until("the stream is leaked", || {
        stream_gone.load(Ordering::SeqCst)
    });
    assert_reported(&mut other);
    had_again(&gpu, &mut other, bytes, at);
    driver.assert_no_misuse();
}

/// A borrowed stream may be busy with its owner's work when it is let go of.
#[test]
fn a_dropped_stream_its_owner_still_uses_hides_no_error() {
    let driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut other = gpu.stream().unwrap();
    let (mut owners, handle) = driver.stream(&gpu);
    let tensor = gpu.zeros(&mut owners, BufferDType::F32, &[4]).unwrap();
    let (owner, gone) = Owner::new(false);
    // SAFETY: the stand-in never destroys the stream, and it belongs to any context.
    let stream = unsafe { gpu.borrow_stream(handle, Arc::new(owner)) };
    driver.hold(handle);
    tensor.write(&mut owners, &[1.0f32; 4]).unwrap();
    gpu.context().record_err(Err::<(), _>(DriverError(LOST)));
    drop(stream);
    std::thread::sleep(Duration::from_millis(50));
    driver.finish(handle);
    wait_until("the stream is leaked", || gone.load(Ordering::SeqCst));
    assert_reported(&mut other);
}

/// An owner that panics when it is let go of takes neither the error nor anyone else's buffers with it.
#[test]
fn an_owner_that_panics_ends_only_itself() {
    let driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut other = gpu.stream().unwrap();
    let drop_stream = |panics| {
        let handle = driver.handle(b"stand_in_host_stream");
        let (owner, gone) = Owner::new(panics);
        // SAFETY: the stand-in never destroys the stream, and it belongs to any context.
        drop(unsafe { gpu.borrow_stream(handle, Arc::new(owner)) });
        wait_until("the stream is leaked", || gone.load(Ordering::SeqCst));
    };
    gpu.context().record_err(Err::<(), _>(DriverError(LOST)));
    drop_stream(true);
    drop_stream(false);
    assert_reported(&mut other);
}

/// `y = a @ b` in halves along `K`, from arguments, and `kept = y`.
fn product_of_arguments(kernel: &Kernel) -> Step {
    let mut step = Step::new();
    let [m, n, k] = SPLIT_K;
    let [a, b] = [[m, k], [n, k]].map(|dims| step.argument(BufferDType::Bf16, &dims).unwrap());
    let [y, kept] = [(); 2].map(|()| step.argument(BufferDType::F32, &[m, n]).unwrap());
    step.launch(kernel, &[a, b], &[y], &[]).unwrap();
    step.copy(y, kept).unwrap();
    step
}

#[test]
fn a_step_runs_on_other_arguments_each_time() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let (mut held, handle) = driver.stream(&gpu);
    let kernel = load(&gpu, &gemm(TARGET, SPLIT_K));
    let [a, b] = gemm_inputs(&gpu, &mut stream, SPLIT_K);
    let ones = vec![1.0f32; 128 * 128];
    let mut results = || {
        [(); 2].map(|()| {
            let made = gpu.from_host(&mut stream, BufferDType::F32, &[128, 128], &ones);
            made.unwrap()
        })
    };
    let (first, second) = (results(), results());
    let mut graph = gpu
        .compile(&mut stream, product_of_arguments(&kernel))
        .unwrap();
    stream.synchronize().unwrap();
    assert_eq!(driver.position("launch "), None);

    // The second replay changes the graph while the first has yet to run.
    driver.hold(handle);
    let [y, kept] = &first;
    held.replay_with(&mut graph, &[&a, &b, y, kept], None).unwrap();
    let [y, kept] = &second;
    held.replay_with(&mut graph, &[&b, &a, y, kept], None).unwrap();
    assert_eq!(driver.position("launch "), None);
    driver.finish(handle);
    held.synchronize().unwrap();

    let word = |bytes: &[u8]| u64::from_le_bytes(bytes[..8].try_into().unwrap());
    let launched: Vec<Vec<u64>> = (driver.launches().iter())
        .map(|launch| {
            let maps = launch.params.iter().filter(|param| param.len() == 128);
            maps.map(|map| word(map)).collect()
        })
        .collect();
    assert_eq!(launched.len(), 2);
    for (maps, order) in launched.iter().zip([[&a, &b], [&b, &a]]) {
        for tensor in order {
            assert!(maps.contains(&address(tensor)));
        }
    }
    assert_ne!(launched[0], launched[1]);
    // Each run zeroed its own result, and copied that.
    for tensor in first.iter().chain(&second) {
        assert_eq!(
            tensor.to_host::<f32>(&mut stream).unwrap(),
            vec![0.0; 128 * 128]
        );
    }

    // The nodes are left alone where nothing has moved.
    let changed = |driver: &mut Driver| {
        let lines = driver.journal().iter();
        lines.filter(|line| line.starts_with("set-node ")).count()
    };
    assert_eq!(changed(&mut driver), 3);
    held.replay_with(&mut graph, &[&b, &a, y, kept], None).unwrap();
    assert_eq!(changed(&mut driver), 3);
    // Only those that use what moved: the copy into another tensor kept.
    let moved = gpu.from_host(&mut stream, BufferDType::F32, &[128, 128], &ones).unwrap();
    stream.synchronize().unwrap();
    held.replay_with(&mut graph, &[&b, &a, y, &moved], None).unwrap();
    assert_eq!(changed(&mut driver), 4);
    held.synchronize().unwrap();
    driver.assert_no_misuse();
}

/// Loops in loops use what each run gives them, and a loop after them has a plan of its own.
#[test]
fn loops_run_on_other_arguments_each_time() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let floats = |stream: &mut Stream, value: f32| {
        gpu.from_host(stream, BufferDType::F32, &[4], &[value; 4])
            .unwrap()
    };
    let (kept, last) = (floats(&mut stream, 7.0), floats(&mut stream, 0.0));
    let mut step = Step::new();
    let [from, to] = [(); 2].map(|()| step.argument(BufferDType::F32, &[4]).unwrap());
    let [own, end] = [&kept, &last].map(|tensor| step.tensor(tensor));
    let through = |step: &mut Step, from, to, count: usize| {
        let mut at = from;
        for _ in 0..count {
            let next = step.workspace(BufferDType::F32, &[4])?;
            step.copy(at, next)?;
            at = next;
        }
        step.copy(at, to)
    };
    step.repeat(3, |step| step.repeat(2, |step| through(step, from, to, 1)))
        .unwrap();
    step.repeat(2, |step| through(step, own, end, 3)).unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();

    let mut runs = Vec::new();
    for value in [1.0, 2.0, 3.0] {
        let (from, to) = (floats(&mut stream, value), floats(&mut stream, 0.0));
        stream.replay_with(&mut graph, &[&from, &to], None).unwrap();
        runs.push((value, from, to));
    }
    for (value, from, to) in &runs {
        for tensor in [from, to] {
            assert_eq!(tensor.to_host::<f32>(&mut stream).unwrap(), [*value; 4]);
        }
    }
    assert_eq!(last.to_host::<f32>(&mut stream).unwrap(), [7.0; 4]);
    // The two copies in the innermost loop that use them, for each run that moved them.
    let lines = driver.journal().iter();
    assert_eq!(
        lines.filter(|line| line.starts_with("set-node ")).count(),
        4
    );

    // What a loop in a loop writes is written by the step.
    let (_, from, _) = &runs[0];
    let refused = stream.replay_with(&mut graph, &[from, from], None);
    assert!(matches!(refused, Err(RuntimeError::Buffers(_))));
    driver.assert_no_misuse();
}

#[test]
fn a_replay_refuses_arguments_that_do_not_fit() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let kernel = load(&gpu, &gemm(TARGET, SPLIT_K));
    let [a, b] = gemm_inputs(&gpu, &mut stream, SPLIT_K);
    let [y, kept, other] = [(); 3].map(|()| {
        gpu.zeros(&mut stream, BufferDType::F32, &[128, 128])
            .unwrap()
    });
    let mut graph = gpu
        .compile(&mut stream, product_of_arguments(&kernel))
        .unwrap();

    // Before CUDA has the graph, and after.
    for _ in 0..2 {
        assert!(matches!(
            stream.replay(&mut graph),
            Err(RuntimeError::Arguments {
                expected: 4,
                got: 0
            })
        ));
        assert!(matches!(
            stream.replay_with(&mut graph, &[&a, &y, &y, &kept], None),
            Err(RuntimeError::Argument { index: 1, .. })
        ));
        assert!(matches!(
            stream.replay_with(&mut graph, &[&a, &b, &y, &y], None),
            Err(RuntimeError::Buffers(_))
        ));
        // Two that are only read may be one.
        stream
            .replay_with(&mut graph, &[&a, &a, &y, &kept], None)
            .unwrap();
        stream.synchronize().unwrap();
    }

    // Where CUDA refuses to change a node, the next replay changes them all.
    driver.refuse_launches(true);
    let refused = stream.replay_with(&mut graph, &[&a, &b, &y, &other], None);
    assert_driver_error(refused, sys::cudaError_enum_CUDA_ERROR_LAUNCH_FAILED);
    driver.refuse_launches(false);
    other.write(&mut stream, &[1.0f32; 128 * 128]).unwrap();
    stream
        .replay_with(&mut graph, &[&a, &b, &y, &other], None)
        .unwrap();
    assert_eq!(
        other.to_host::<f32>(&mut stream).unwrap(),
        vec![0.0; 128 * 128]
    );
    driver.assert_no_misuse();
}

#[test]
fn a_replay_holds_its_arguments() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let (mut held, handle) = driver.stream(&gpu);
    let mut step = Step::new();
    let [from, to] = [(); 2].map(|()| step.argument(BufferDType::F32, &[4]).unwrap());
    step.copy(from, to).unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    let from = gpu
        .from_host(&mut stream, BufferDType::F32, &[4], &[1.0f32; 4])
        .unwrap();
    let to = gpu.zeros(&mut stream, BufferDType::F32, &[4]).unwrap();
    stream.synchronize().unwrap();

    driver.hold(handle);
    held.replay_with(&mut graph, &[&from, &to], None).unwrap();
    // Another stream may read what it reads, but neither write that nor touch what it writes.
    assert_eq!(from.to_host::<f32>(&mut stream).unwrap(), [1.0; 4]);
    let not_ready = sys::cudaError_enum_CUDA_ERROR_NOT_READY;
    assert_driver_error(from.write(&mut stream, &[2.0f32; 4]), not_ready);
    assert_driver_error(to.to_host::<f32>(&mut stream), not_ready);
    // Dropping them leaves them to the replay.
    drop((from, graph));
    driver.finish(handle);
    held.synchronize().unwrap();
    assert_eq!(to.to_host::<f32>(&mut stream).unwrap(), [1.0; 4]);
    driver.assert_no_misuse();
}

#[test]
fn arguments_and_views_are_refused_where_they_cannot_be() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let mut step = Step::new();
    let given = step.argument(BufferDType::U32, &[1]).unwrap();
    let refused = step.repeat(2, |step| step.argument(BufferDType::U32, &[1]).map(drop));
    assert!(matches!(refused, Err(RuntimeError::ArgumentOfLoop)));
    step.repeat_while(given, |step| step.zero(given)).unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    let one = gpu
        .from_host(&mut stream, BufferDType::U32, &[1], &[1u32])
        .unwrap();
    stream.replay_with(&mut graph, &[&one], None).unwrap();
    assert_eq!(one.to_host::<u32>(&mut stream).unwrap(), [0]);
    let moved = gpu.from_host(&mut stream, BufferDType::U32, &[1], &[2u32]).unwrap();
    stream.replay_with(&mut graph, &[&moved], None).unwrap();
    assert_eq!(moved.to_host::<u32>(&mut stream).unwrap(), [0]);

    // A view is the same memory in another shape, for a copy of that shape or a kernel.
    let bytes = gpu
        .from_host(&mut stream, BufferDType::U8, &[8], &[7u8; 8])
        .unwrap();
    let words = gpu.zeros(&mut stream, BufferDType::U32, &[2]).unwrap();
    let mut step = Step::new();
    let [from, to] = [&bytes, &words].map(|tensor| step.tensor(tensor));
    assert!(matches!(
        step.view(from, BufferDType::U32, &[3]),
        Err(RuntimeError::Bytes {
            expected: 12,
            got: 8,
            ..
        })
    ));
    assert!(matches!(
        step.copy(from, to),
        Err(RuntimeError::Copy { .. })
    ));
    let from = step.view(from, BufferDType::U32, &[2]).unwrap();
    step.copy(from, to).unwrap();
    // Bytes may be where words cannot.
    let odd = bytes.storage().slice_bytes(1, 4).unwrap();
    // SAFETY: only this test uses the memory, and it is initialized.
    let odd = unsafe { Tensor::from_storage(BufferDType::U8, &[4], odd) }.unwrap();
    let mut flags = Step::new();
    let bytes_in = flags.argument(BufferDType::U8, &[4]).unwrap();
    let flag = flags.view(bytes_in, BufferDType::U32, &[1]).unwrap();
    flags.repeat_while(flag, |step| step.zero(flag)).unwrap();
    let mut flags = gpu.compile(&mut stream, flags).unwrap();
    let aligned = gpu.from_host(&mut stream, BufferDType::U8, &[4], &[1u8; 4]).unwrap();
    assert!(matches!(flags.ready(&[&odd]), Err(RuntimeError::Misaligned { .. })));
    flags.ready(&[&aligned]).unwrap();
    assert!(matches!(flags.ready(&[&odd]), Err(RuntimeError::Misaligned { .. })));
    stream.replay_with(&mut flags, &[&aligned], None).unwrap();
    assert_eq!(aligned.to_host::<u8>(&mut stream).unwrap(), [0; 4]);
    let mut send = Step::new();
    let index = send.argument(BufferDType::U8, &[4]).unwrap();
    let result = send.workspace(BufferDType::U8, &[4]).unwrap();
    let rows = send.tensor(&bytes);
    let ragged = rime_runtime::Ragged {
        operand: rows, output: index, result, row_bytes: 1, offsets: [index; 3],
        indices: [rime_runtime::Index { bytes: 4, signed: false }; 3],
    };
    send.ragged_all_to_all(None, ragged).unwrap();
    let mut send = gpu.compile(&mut stream, send).unwrap();
    assert!(matches!(send.ready(&[&odd]), Err(RuntimeError::Misaligned { .. })));
    send.ready(&[&aligned]).unwrap();
    assert!(matches!(send.ready(&[&odd]), Err(RuntimeError::Misaligned { .. })));
    send.ready(&[&aligned]).unwrap();
    let odd = step.tensor(&odd);
    assert!(matches!(
        step.view(odd, BufferDType::U32, &[1]),
        Err(RuntimeError::Misaligned { .. })
    ));
    // The planner knows both for one tensor.
    let same = step.view(to, BufferDType::U8, &[8]).unwrap();
    let back = step.tensor(&bytes);
    step.copy(same, back).unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    assert_eq!(graph.plan().plan.waits, [vec![], vec![0]]);
    stream.replay(&mut graph).unwrap();
    assert_eq!(words.to_host::<u32>(&mut stream).unwrap(), [0x0707_0707; 2]);
    driver.assert_no_misuse();
}

/// Local `land_rows` (and single-rank `ragged_all_to_all`) writes straight into caller-supplied
/// `argument` destinations with zero workspace staging, rebinds the destination parameter on every
/// relocation, and rejects overlapping operand/destination bindings.
#[test]
fn local_ragged_sends_write_directly_into_relocating_arguments() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let row_bytes = 16u64;
    let index = rime_runtime::Index { bytes: 4, signed: true };

    let mut step = Step::new();
    let rows = step.argument(BufferDType::U8, &[8 * row_bytes]).unwrap();
    let starts = step.argument(BufferDType::S32, &[4]).unwrap();
    let sizes = step.argument(BufferDType::S32, &[4]).unwrap();
    let lands = step.argument(BufferDType::S32, &[4]).unwrap();
    let dst = step.argument(BufferDType::U8, &[4 * row_bytes]).unwrap();
    let ragged = rime_runtime::Ragged {
        operand: rows,
        output: dst,
        offsets: [starts, sizes, lands],
        indices: [index; 3],
        result: dst,
        row_bytes,
    };
    step.land_rows(2, ragged).unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    assert_eq!(graph.plan().plan.bytes, 0, "local land_rows must allocate zero workspace staging");

    let rows_buf = gpu.zeros(&mut stream, BufferDType::U8, &[8 * row_bytes]).unwrap();
    let starts_buf = gpu.zeros(&mut stream, BufferDType::S32, &[4]).unwrap();
    let sizes_buf = gpu.zeros(&mut stream, BufferDType::S32, &[4]).unwrap();
    let lands_buf = gpu.zeros(&mut stream, BufferDType::S32, &[4]).unwrap();
    let dst_a = gpu.zeros(&mut stream, BufferDType::U8, &[4 * row_bytes]).unwrap();
    let dst_b = gpu.zeros(&mut stream, BufferDType::U8, &[4 * row_bytes]).unwrap();
    let dst_overlap = rows_buf.storage().slice_bytes(0, (4 * row_bytes) as usize).unwrap();
    // SAFETY: disjoint sub-test view strictly owned by this test for overlap rejection check.
    let dst_overlap = unsafe { Tensor::from_storage(BufferDType::U8, &[4 * row_bytes], dst_overlap) }.unwrap();

    for expected_dst in [&dst_a, &dst_b] {
        driver.seen.clear();
        stream
            .replay_with(&mut graph, &[&rows_buf, &starts_buf, &sizes_buf, &lands_buf, expected_dst], None)
            .unwrap();
        let launches = driver.launches();
        assert_eq!(launches.len(), 1);
        let ptrs = pointers(&launches[0]);
        assert_eq!(ptrs[4], address(expected_dst), "params[4] must carry relocated destination directly");
        assert_eq!(ptrs[5], 0, "local land_rows must pass skip == 0");
        assert!(
            driver.journal().iter().all(|line| !line.starts_with("copy ")),
            "in-place local land_rows must issue zero staging copies"
        );
    }

    assert!(matches!(
        stream.replay_with(&mut graph, &[&rows_buf, &starts_buf, &sizes_buf, &lands_buf, &dst_overlap], None),
        Err(RuntimeError::Buffers(_))
    ));

    // Large indexed send (`2` updates over `128 KiB`) stripes across `grid.y > 1` CTAs per update
    // (derived from SM count, 16 KiB per stripe) instead of launching only 2 blocks.
    let big_row_bytes = 64u64;
    let big_rows = 2048u64; // 128 KiB -> 8 stripes per update
    let mut big_step = Step::new();
    let b_rows = big_step.argument(BufferDType::U8, &[big_rows * big_row_bytes]).unwrap();
    let b_starts = big_step.argument(BufferDType::S32, &[2]).unwrap();
    let b_sizes = big_step.argument(BufferDType::S32, &[2]).unwrap();
    let b_lands = big_step.argument(BufferDType::S32, &[2]).unwrap();
    let b_dst = big_step.argument(BufferDType::U8, &[big_rows * big_row_bytes]).unwrap();
    big_step
        .land_rows(
            1,
            rime_runtime::Ragged {
                operand: b_rows,
                output: b_dst,
                offsets: [b_starts, b_sizes, b_lands],
                indices: [index; 3],
                result: b_dst,
                row_bytes: big_row_bytes,
            },
        )
        .unwrap();
    let mut big_graph = gpu.compile(&mut stream, big_step).unwrap();
    let b_rows_buf = gpu.zeros(&mut stream, BufferDType::U8, &[big_rows * big_row_bytes]).unwrap();
    let b_idx_buf = gpu.zeros(&mut stream, BufferDType::S32, &[2]).unwrap();
    let b_dst_buf = gpu.zeros(&mut stream, BufferDType::U8, &[big_rows * big_row_bytes]).unwrap();
    driver.seen.clear();
    stream
        .replay_with(&mut big_graph, &[&b_rows_buf, &b_idx_buf, &b_idx_buf, &b_idx_buf, &b_dst_buf], None)
        .unwrap();
    let big_launches = driver.launches();
    assert_eq!(big_launches.len(), 1);
    assert_eq!(
        big_launches[0].grid, [2, 8, 1],
        "128 KiB 2-update indexed ragged send must stripe across 8 CTAs/update along grid.y"
    );
    stream.synchronize().unwrap();
    drop((big_graph, b_rows_buf, b_idx_buf, b_dst_buf));

    // Separate `output` seed and `result` destination: zero workspace staging, 1 seed copy,
    // direct launch into `dst_b`, zero post-copy.
    let mut seeded = Step::new();
    let s_rows = seeded.argument(BufferDType::U8, &[8 * row_bytes]).unwrap();
    let s_seed = seeded.argument(BufferDType::U8, &[4 * row_bytes]).unwrap();
    let s_starts = seeded.argument(BufferDType::S32, &[4]).unwrap();
    let s_sizes = seeded.argument(BufferDType::S32, &[4]).unwrap();
    let s_lands = seeded.argument(BufferDType::S32, &[4]).unwrap();
    let s_dst = seeded.argument(BufferDType::U8, &[4 * row_bytes]).unwrap();
    seeded
        .land_rows(
            2,
            rime_runtime::Ragged {
                operand: s_rows,
                output: s_seed,
                offsets: [s_starts, s_sizes, s_lands],
                indices: [index; 3],
                result: s_dst,
                row_bytes,
            },
        )
        .unwrap();
    let mut seeded_graph = gpu.compile(&mut stream, seeded).unwrap();
    assert_eq!(seeded_graph.plan().plan.bytes, 0, "seeded local land_rows must allocate zero workspace");
    driver.seen.clear();
    stream
        .replay_with(&mut seeded_graph, &[&rows_buf, &dst_a, &starts_buf, &sizes_buf, &lands_buf, &dst_b], None)
        .unwrap();
    let launches = driver.launches();
    assert_eq!(launches.len(), 1);
    assert_eq!(pointers(&launches[0])[4], address(&dst_b));
    let copies = driver.journal().iter().filter(|line| line.starts_with("copy ")).count();
    assert_eq!(copies, 1, "expected only the seed copy output -> result with zero post-copy");
    drop((seeded_graph, graph, dst_overlap, dst_a, dst_b, rows_buf, starts_buf, sizes_buf, lands_buf, stream));
    driver.assert_no_misuse();
}

#[test]
fn a_step_refuses_what_could_not_run() {
    let driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let kernel = load(&gpu, &norm());
    let [x, y, sum] = norm_buffers(&gpu, &mut stream);

    // Workspace nothing has written, and a loop that may leave it so.
    let mut unwritten = Step::new();
    let to = unwritten.tensor(&x);
    let from = unwritten.workspace(BufferDType::Bf16, &[3, 2560]).unwrap();
    unwritten.copy(from, to).unwrap();
    let refused = gpu.compile(&mut stream, unwritten).map(drop);
    assert!(matches!(
        refused,
        Err(RuntimeError::Plan(PlanError::ReadBeforeWrite {
            op: 0,
            tensor: 0
        }))
    ));
    // Zeroing it is writing it, whatever the turn before left there.
    let ones = gpu.from_host(
        &mut stream,
        BufferDType::Bf16,
        &[3, 2560],
        &[1u16; 3 * 2560],
    );
    let ones = ones.unwrap();
    let mut zeroed = Step::new();
    let [to, ones] = [&x, &ones].map(|tensor| zeroed.tensor(tensor));
    let from = zeroed.workspace(BufferDType::Bf16, &[3, 2560]).unwrap();
    zeroed.zero(from).unwrap();
    zeroed.copy(from, to).unwrap();
    zeroed.copy(ones, from).unwrap();
    let mut zeroed = gpu.compile(&mut stream, zeroed).unwrap();
    for _ in 0..2 {
        x.write(&mut stream, &[2u16; 3 * 2560]).unwrap();
        stream.replay(&mut zeroed).unwrap();
        assert_eq!(x.to_host::<u16>(&mut stream).unwrap(), [0; 3 * 2560]);
    }
    let mut perhaps = Step::new();
    let word = gpu.zeros(&mut stream, BufferDType::U32, &[1]).unwrap();
    let word_pair = gpu.zeros(&mut stream, BufferDType::U32, &[2]).unwrap();
    let (flag, to) = (perhaps.tensor(&word), perhaps.tensor(&x));
    let from = perhaps.workspace(BufferDType::Bf16, &[3, 2560]).unwrap();
    perhaps
        .repeat_while(flag, |step| step.copy(to, from))
        .unwrap();
    perhaps.copy(from, to).unwrap();
    let refused = gpu.compile(&mut stream, perhaps).map(drop);
    assert!(matches!(
        refused,
        Err(RuntimeError::Plan(PlanError::ReadBeforeWrite { op: 2, .. }))
    ));

    // A loop that fails leaves nothing of itself behind, not even another device's tensor.
    // SAFETY: the stand-in never destroys its host context.
    let host = unsafe { Gpu::borrow(driver.handle(b"stand_in_host_context"), 0, 0, Arc::new(())) };
    let host = host.unwrap();
    let theirs = host
        .zeros(&mut host.stream().unwrap(), BufferDType::F32, &[1])
        .unwrap();
    let mut failed = Step::new();
    let refused = failed.repeat(2, |step| {
        let theirs = step.tensor(&theirs);
        let ours = step.workspace(BufferDType::F32, &[1])?;
        step.copy(theirs, ours)?;
        step.workspace(BufferDType::F32, &[0]).map(drop)
    });
    assert!(matches!(refused, Err(RuntimeError::Shape { .. })));
    let failed = gpu.compile(&mut stream, failed).unwrap();
    assert!(failed.plan().program.ops.is_empty());

    // A copy onto part of itself.
    let halves = [0, 2].map(|offset| {
        let half = word_pair.storage().slice_bytes(offset, 4).unwrap();
        // SAFETY: nothing else uses the memory.
        unsafe { Tensor::from_storage(BufferDType::U16, &[2], half) }.unwrap()
    });
    let mut overlapping = Step::new();
    let [low, high] = halves.each_ref().map(|half| overlapping.tensor(half));
    overlapping.copy(low, high).unwrap();
    let refused = gpu.compile(&mut stream, overlapping).map(drop);
    assert!(matches!(refused, Err(RuntimeError::Buffers(_))));

    // A loop that puts another step in its own step's place, whose tensors are not the same.
    let mut swapped = Step::new();
    let refused = swapped.repeat(2, |step| {
        *step = Step::new();
        step.tensor(&word);
        step.tensor(&word);
        Ok(())
    });
    assert!(matches!(refused, Err(RuntimeError::OutOfScope)));

    // One that takes its own step away from inside a loop, and puts it back a loop further out.
    let mut swapped = Step::new();
    let [from, to] = [(); 2].map(|()| swapped.tensor(&word));
    let refused = swapped.repeat(1, |step| {
        let between = step.workspace(BufferDType::U32, &[1])?;
        step.copy(from, between)?;
        let mut taken = Step::new();
        let inner = step.repeat(1, |step| {
            step.copy(between, to)?;
            std::mem::swap(step, &mut taken);
            Ok(())
        });
        assert!(matches!(inner, Err(RuntimeError::OutOfScope)));
        std::mem::swap(step, &mut taken);
        Ok(())
    });
    assert!(matches!(refused, Err(RuntimeError::OutOfScope)));
    swapped.zero(to).unwrap();
    let swapped = gpu.compile(&mut stream, swapped).unwrap();
    assert_eq!(swapped.plan().program.ops.len(), 1);

    // Another step's value, shapes that differ, and results that overlap.
    let mut step = Step::new();
    let [x, y, sum] = [&x, &y, &sum].map(|tensor| step.tensor(tensor));
    let mut other = Step::new();
    let theirs = [(); 3].map(|()| other.tensor(&word));
    assert!(matches!(
        step.copy(theirs[0], theirs[1]),
        Err(RuntimeError::OutOfScope)
    ));
    assert!(matches!(step.copy(x, sum), Err(RuntimeError::Copy { .. })));
    assert!(matches!(
        step.repeat_while(x, |_| Ok(())),
        Err(RuntimeError::Copy { .. })
    ));
    let refused = step.launch(&kernel, &[x], &[sum, y], &[EPS]);
    assert!(matches!(refused, Err(RuntimeError::Launch(_))));
    step.launch(&kernel, &[x], &[x, sum], &[EPS]).unwrap();
    let refused = gpu.compile(&mut stream, step).map(drop);
    assert!(matches!(refused, Err(RuntimeError::Buffers(_))));
    drop(driver);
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

    let (at, bytes) = (address(&y), y.storage().len_bytes());
    drop((x, y, sum, stream));
    std::thread::sleep(Duration::from_millis(50));
    assert!(other_than(&gpu, &mut other, bytes, at));
    driver.finish(handle);
    had_again(&gpu, &mut other, bytes, at);
    driver.assert_no_misuse();
}

/// Whoever waits at a mark waits for the work before it, and leaves the stream to others meanwhile.
#[test]
fn a_mark_is_waited_for_on_another_thread() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut stream, handle) = driver.stream(&gpu);
    let mut other = gpu.stream().unwrap();
    let kernel = load(&gpu, &norm());
    let [x, y, sum] = norm_buffers(&gpu, &mut stream);
    stream.synchronize().unwrap();
    driver.hold(handle);
    let launch = || kernel.launch(&[&x], &[&y, &sum], &[EPS]).unwrap();
    stream.run(launch()).unwrap();
    let mark = stream.mark().unwrap();
    // What is not finished is not let go of.
    stream.release_finished().unwrap();
    let not_ready = sys::cudaError_enum_CUDA_ERROR_NOT_READY;
    assert_driver_error(sum.to_host::<f32>(&mut other), not_ready);

    std::thread::spawn(move || mark.wait())
        .join()
        .unwrap()
        .unwrap();
    stream.release_finished().unwrap();
    sum.to_host::<f32>(&mut other).unwrap();
    // Without an event (fresh GPU with an empty event pool) there is nothing to wait at.
    let fresh_gpu = Gpu::open(0).unwrap();
    let mut fresh_stream = fresh_gpu.stream().unwrap();
    driver.refuse_events(true);
    let refused = sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY;
    assert_driver_error(fresh_stream.mark().map(drop), refused);
    driver.refuse_events(false);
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
    // Whatever waits for the work has had time to see that the first is done.
    std::thread::sleep(Duration::from_millis(50));
    assert_driver_error(
        second.to_host::<f32>(&mut other),
        sys::cudaError_enum_CUDA_ERROR_NOT_READY,
    );
    assert!(dropped.is_ok());
    driver.finish(handle);
    driver.assert_no_misuse();
}

#[test]
fn a_launch_the_driver_refuses_is_an_error_run_or_compiled() {
    let driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let kernel = load(&gpu, &norm());
    let [x, y, sum] = norm_buffers(&gpu, &mut stream);
    let launch = || kernel.launch(&[&x], &[&y, &sum], &[EPS]).unwrap();
    driver.refuse_launches(true);
    let failed = sys::cudaError_enum_CUDA_ERROR_LAUNCH_FAILED;
    assert_driver_error(stream.run(launch()), failed);
    let mut step = Step::new();
    let values = [&x, &y, &sum].map(|tensor| step.tensor(tensor));
    step.launch(&kernel, &values[..1], &values[1..], &[EPS])
        .unwrap();
    assert_driver_error(gpu.compile(&mut stream, step).map(drop), failed);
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
    // The paired tile, asked for: the planner may find another cheaper.
    let paired = GemmPlanRequest { requested_tile_m: 256, requested_tile_n: 128, requested_tile_k: 64, ..dense(MmaDType::Bf16, CLUSTERED) };
    let emitted = gemm_of(TARGET, paired);
    let [a, b] = gemm_inputs(&gpu, &mut stream, CLUSTERED);
    let y = gpu
        .zeros(&mut stream, BufferDType::F32, &CLUSTERED[..2])
        .unwrap();
    let kernel = load(&gpu, &emitted);
    stream
        .run(kernel.launch(&[&a, &b], &[&y], &[]).unwrap())
        .unwrap();
    let mut graph = gpu
        .compile(&mut stream, product(&kernel, &a, &b, &y))
        .unwrap();
    stream.replay(&mut graph).unwrap();
    let clusters: Vec<[u32; 3]> = driver
        .launches()
        .iter()
        .map(|launched| launched.cluster)
        .collect();
    assert_eq!(clusters, [[2, 1, 1]; 2]);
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
        RuntimeError::Buffers(_)
    ));
    for error in [
        refused(&[&x], &[&short, &sum], &[EPS]),
        refused(&[&x], &[&y, &sum], &[]),
        refused(&[&x], &[&y, &sum], &[Scalar::U32(1)]),
    ] {
        assert!(matches!(error, RuntimeError::Launch(_)), "{error:?}");
    }

    // An operand for TMA that starts in the middle of 16 bytes.
    let product = load(&gpu, &gemm(TARGET, CLUSTERED));
    let [m, n, k] = CLUSTERED;
    let more = gpu.zeros(&mut stream, BufferDType::Bf16, &[m * k + 1]).unwrap();
    let odd = more.storage().slice_bytes(2, (2 * m * k) as usize).unwrap();
    // SAFETY: nothing else uses the memory.
    let odd = unsafe { Tensor::from_storage(BufferDType::Bf16, &[m, k], odd) }.unwrap();
    let other = gpu.zeros(&mut stream, BufferDType::Bf16, &[n, k]).unwrap();
    let result = gpu.zeros(&mut stream, BufferDType::F32, &[m, n]).unwrap();
    let refused = product.launch(&[&odd, &other], &[&result], &[]).map(drop);
    assert!(matches!(refused, Err(RuntimeError::Buffers(_))));
    assert_eq!(driver.launches().len(), 0);

    driver.set_capability(10, 0);
    // SAFETY: rime-ptx emitted the PTX and its ABI together.
    let elsewhere = unsafe {
        Kernel::load_ptx(&gpu, &emitted.ptx_text, &emitted.symbol, &emitted.formal_abi, emitted.module.target_sm)
    };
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
    for dims in [&[] as &[u64], &[3, 0], &[1; 6], &[u64::MAX, 2]] {
        assert!(matches!(
            gpu.zeros(&mut stream, BufferDType::F32, dims),
            Err(RuntimeError::Shape { .. })
        ));
    }
}

/// Shared VMM workspace high-water marks must record both workspace-only peak and simultaneous
/// `(pool tensors + workspace)` peak, surviving `trim_workspace()` so device peak HBM stats match
/// true memory usage even after idle pages are reclaimed.
fn copy_through_workspace(gpu: &Gpu, stream: &mut Stream, count: u64) -> (Tensor, Tensor, Graph) {
    let src = gpu.zeros(stream, BufferDType::F32, &[count]).unwrap();
    let dst = gpu.zeros(stream, BufferDType::F32, &[count]).unwrap();
    let mut step = Step::new();
    let a = step.argument(BufferDType::F32, &[count]).unwrap();
    let b = step.argument(BufferDType::F32, &[count]).unwrap();
    let tmp = step.workspace(BufferDType::F32, &[count]).unwrap();
    step.copy(a, tmp).unwrap();
    step.copy(tmp, b).unwrap();
    let graph = gpu.compile(stream, step).unwrap();
    (src, dst, graph)
}

#[test]
fn shared_workspace_tracks_workspace_and_simultaneous_total_peak_across_trim() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    gpu.share_workspace().unwrap();
    let mut stream = gpu.stream().unwrap();
    let count = 1u64 << 18; // 1 MiB f32 tensor
    let tensor_bytes = count * 4;
    let (src, dst, mut graph) = copy_through_workspace(&gpu, &mut stream, count);
    assert_eq!(gpu.workspace_bytes(), Some(0));

    stream.replay_with(&mut graph, &[&src, &dst], None).unwrap();
    stream.synchronize().unwrap();
    let during = gpu.workspace_memory();
    let pool = gpu.pool_held().unwrap();
    assert!(during.mapped >= tensor_bytes);
    assert_eq!(during.peak_mapped, during.mapped);
    assert_eq!(during.peak_pool, 2 * tensor_bytes);
    assert_eq!(during.peak_total, 2 * tensor_bytes + during.mapped);
    assert_eq!(pool.used, 2 * tensor_bytes);

    // Allocate an additional 8 MiB while the workspace stays mapped (without querying in between),
    // then trim the workspace and drop the extra tensor into `Kept`: peak must retain the exact
    // simultaneous `(10 MiB + W)` high-water mark, never regressing after trim.
    let extra_count = 2u64 << 20; // 8 MiB f32 tensor
    let extra_bytes = extra_count * 4;
    let extra = gpu.zeros(&mut stream, BufferDType::F32, &[extra_count]).unwrap();
    assert!(gpu.trim_workspace().unwrap());
    stream.synchronize().unwrap();
    let after_trim = gpu.workspace_memory();
    assert_eq!(after_trim.mapped, 0);
    assert_eq!(after_trim.peak_mapped, during.mapped);
    assert_eq!(after_trim.peak_pool, 2 * tensor_bytes + extra_bytes);
    assert_eq!(after_trim.peak_total, 2 * tensor_bytes + extra_bytes + during.mapped);
    drop(extra);
    // Allocating a different size (4 MiB) while the 8 MiB block sits unused in `Kept` must not
    // count unused `Kept` blocks toward peaks. Keeping `other` (4 MiB) alive while re-taking the
    // 8 MiB block after trim pushes `peak_pool` to 14 MiB while the workspace is unmapped (`0`),
    // separating pool peak (14 MiB) from workspace peak (`W`): `peak_total` must equal
    // `max(10 MiB + W, 14 MiB)` rather than `peak_pool + peak_mapped = 14 MiB + W`.
    let other_count = 1u64 << 20; // 4 MiB f32 tensor
    let other_bytes = other_count * 4;
    let other = gpu.zeros(&mut stream, BufferDType::F32, &[other_count]).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(gpu.pool_held().unwrap().used_most, after_trim.peak_pool);
    assert_eq!(gpu.workspace_memory().peak_pool, after_trim.peak_pool);
    assert_eq!(gpu.workspace_memory().peak_total, after_trim.peak_total);
    let reused = gpu.zeros(&mut stream, BufferDType::F32, &[extra_count]).unwrap();
    stream.synchronize().unwrap();
    let pool_max = 2 * tensor_bytes + other_bytes + extra_bytes;
    let expected_total = after_trim.peak_total.max(pool_max);
    let after_reuse = gpu.workspace_memory();
    assert_eq!(after_reuse.peak_pool, pool_max);
    assert_eq!(after_reuse.peak_mapped, during.mapped);
    assert_eq!(after_reuse.peak_total, expected_total);
    assert!(after_reuse.peak_total < after_reuse.peak_pool + after_reuse.peak_mapped);
    assert_eq!(gpu.pool_held().unwrap().used_most, pool_max);
    drop(reused);
    drop(other);
    driver.assert_no_misuse();
}

#[test]
fn stand_in_allocation_ooms_preserve_host_device_and_vmm_rollback() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(1).unwrap();
    gpu.share_workspace().unwrap();
    let mut stream = gpu.stream().unwrap();

    // 1. Device pool allocation OOM preserves device ordinal, requested bytes, and host=false.
    driver.set(b"stand_in_refuse_allocs", 1);
    let pool_err = gpu.uninitialized(&mut stream, BufferDType::U8, &[4096]).unwrap_err();
    driver.set(b"stand_in_refuse_allocs", 0);
    assert!(
        matches!(pool_err, RuntimeError::OutOfMemory { device: 1, bytes: 4096, host: false }),
        "unexpected pool OOM error: {pool_err:?}"
    );

    // 2. Pinned host allocation (`cuMemHostAlloc`) OOM preserves host=true, ordinal, and bytes.
    driver.set(b"stand_in_refuse_allocs", 2);
    let host_err = gpu.pinned(BufferDType::U8, &[8192]).unwrap_err();
    driver.set(b"stand_in_refuse_allocs", 0);
    assert!(
        matches!(host_err, RuntimeError::OutOfMemory { device: 1, bytes: 8192, host: true }),
        "unexpected pinned host OOM error: {host_err:?}"
    );

    // 3. Shared workspace VMM `cuMemMap` and `cuMemSetAccess` failures preserve OOM context
    //    and roll back without publishing inaccessible pieces, so a subsequent lease succeeds.
    let (src, dst, mut graph) = copy_through_workspace(&gpu, &mut stream, 1u64 << 18);
    assert_eq!(gpu.workspace_memory().mapped, 0);

    for mask in [8, 4] {
        driver.set(b"stand_in_refuse_allocs", mask);
        let err = stream.replay_with(&mut graph, &[&src, &dst], None).unwrap_err();
        driver.set(b"stand_in_refuse_allocs", 0);
        assert!(
            matches!(err, RuntimeError::OutOfMemory { device: 1, bytes: 2_097_152, host: false }),
            "mask={mask}: unexpected workspace VMM error: {err:?}"
        );
        assert_eq!(gpu.workspace_memory().mapped, 0, "mask={mask}: failed map/grant must not publish piece");
    }

    // Subsequent replay after clearing the fault maps cleanly and completes.
    stream.replay_with(&mut graph, &[&src, &dst], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(gpu.workspace_memory().mapped, 2_097_152);
    drop((graph, src, dst));
    driver.assert_no_misuse();
}

#[test]
fn graph_fill_nodes_support_4_2_and_1_byte_aligned_spans() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();

    // Pre-fill a 32-byte buffer with 0xA5 sentinel bytes, then zero three disjoint sub-spans
    // exercising 4-byte (`offset=4, len=8`), 2-byte (`offset=14, len=6`), and 1-byte
    // (`offset=21, len=5`) graph memset widths without disturbing neighboring bytes.
    let buf = gpu.from_host(&mut stream, BufferDType::U8, &[32], &[0xA5u8; 32]).unwrap();
    let mut step = Step::new();
    let slot = step.tensor(&buf);
    step.zero_part(slot, 4, 8).unwrap();
    step.zero_part(slot, 14, 6).unwrap();
    step.zero_part(slot, 21, 5).unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    stream.replay(&mut graph).unwrap();
    let got: Vec<u8> = buf.to_host(&mut stream).unwrap();
    let mut want = vec![0xA5u8; 32];
    want[4..12].fill(0);
    want[14..20].fill(0);
    want[21..26].fill(0);
    assert_eq!(got, want, "4-, 2-, and 1-byte graph memsets must zero exact spans");
    drop((graph, buf));
    driver.assert_no_misuse();
}

#[test]
fn stream_mark_reuses_tail_submission_event_and_invalidates_on_enqueue() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut stream, handle) = driver.stream(&gpu);
    let (mut other, other_handle) = driver.stream(&gpu);
    let buf = gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
    stream.synchronize().unwrap();

    // Drain any pooled completed events onto a held stream so `refuse_events(true)` probes
    // strictly whether `mark()` reused the in-flight tail event versus taking a new event.
    let drain_pool = |driver: &Driver, s: &mut Stream| -> Vec<rime_runtime::Marker> {
        driver.refuse_events(true);
        let mut held = Vec::new();
        while let Ok(m) = s.mark() {
            held.push(m);
        }
        driver.refuse_events(false);
        held
    };

    // Immediately after a submission, `stream.mark()` reuses the submission's tail event without
    // allocating a second CUDA event, even while event creation is refused and the pool is empty.
    driver.hold(other_handle);
    let drained = drain_pool(&driver, &mut other);
    driver.hold(handle);
    buf.write(&mut stream, &[7u8; 16]).unwrap();
    driver.refuse_events(true);
    let reused = stream.mark().expect("mark right after submission must reuse tail event");
    driver.refuse_events(false);

    // Enqueueing a stream wait (`after`) invalidates tail reuse so `mark()` needs a fresh event.
    let other_mark = other.mark().unwrap();
    stream.after(&other_mark).unwrap();
    let refused = sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY;
    driver.refuse_events(true);
    assert_driver_error(stream.mark().map(drop), refused);
    driver.refuse_events(false);

    reused.wait().unwrap();
    driver.finish(other_handle);
    drop((other_mark, drained));
    let got: Vec<u8> = buf.to_host(&mut stream).unwrap();
    assert_eq!(got, [7u8; 16]);

    // Allocation is a submission in its own right, with its own tail marker.
    driver.hold(other_handle);
    let drained = drain_pool(&driver, &mut other);
    driver.hold(handle);
    buf.write(&mut stream, &[9u8; 16]).unwrap();
    let fresh = gpu.uninitialized(&mut stream, BufferDType::U8, &[256]).unwrap();
    driver.refuse_events(true);
    let allocated = stream.mark().expect("the allocation owns a completion marker");
    driver.refuse_events(false);
    let dropped = gpu.uninitialized(&mut stream, BufferDType::U8, &[512]).unwrap();
    let address = dropped.storage().cu_deviceptr();
    drop(dropped);
    let next = gpu.uninitialized(&mut other, BufferDType::U8, &[512]).unwrap();
    assert_ne!(next.storage().cu_deviceptr(), address);
    drop((next, allocated));
    driver.finish(handle);
    driver.finish(other_handle);
    // End the allocation submission before draining the event pool.
    // While it remains at the tail mark() returns the very same event.
    other.synchronize().unwrap();
    drop(drained);
    stream.synchronize().unwrap();
    let got2: Vec<u8> = buf.to_host(&mut stream).unwrap();
    assert_eq!(got2, [9u8; 16]);

    // Reentrant callback submission during `replay_hosted` sets `tail_marked = true`; the
    // following hosted graph piece / transfer arrival must invalidate it via `Hosted::lock`.
    let target = gpu.from_host(&mut stream, BufferDType::U8, &[16], &[0x5Au8; 16]).unwrap();
    let side = gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
    let mut step = Step::new();
    let target_slot = step.tensor(&target);
    step.transfer(1, None, true).unwrap();
    step.zero(target_slot).unwrap();
    step.transfer(2, Some(target_slot), true).unwrap();
    let mut hosted_graph = gpu.compile(&mut stream, step).unwrap();
    stream.synchronize().unwrap();
    driver.hold(other_handle);
    let drained = drain_pool(&driver, &mut other);
    let queue = Mutex::new(stream);
    struct Reentrant<'a> {
        driver: &'a Driver,
        queue: &'a Mutex<Stream>,
        side: &'a Tensor,
        saw_second: AtomicBool,
    }
    impl Host for Reentrant<'_> {
        fn send(&self, channel: i64, bytes: &[u8]) -> Result<(), String> {
            let mut s = self.queue.lock().unwrap();
            if channel == 1 {
                self.side.write(&mut s, &[3u8; 16]).map_err(|e| e.to_string())?;
                self.driver.refuse_events(true);
                let reused = s.mark();
                self.driver.refuse_events(false);
                reused.map_err(|e| e.to_string())?;
            } else {
                assert_eq!(bytes, [0u8; 16]);
                self.driver.refuse_events(true);
                let stale_check = s.mark().map(drop);
                self.driver.refuse_events(false);
                assert_driver_error(stale_check, sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY);
                self.saw_second.store(true, Ordering::SeqCst);
            }
            Ok(())
        }
        fn receive(&self, _: i64, _: &mut [u8]) -> Result<(), String> {
            unreachable!()
        }
    }
    let host = Reentrant {
        driver: &driver,
        queue: &queue,
        side: &side,
        saw_second: AtomicBool::new(false),
    };
    {
        // SAFETY: exclusive ownership of `hosted_graph` and its buffers across this replay.
        let mut s = unsafe { Stream::replay_hosted(&queue, &mut hosted_graph, &[], Some(&host), None) }.unwrap();
        driver.refuse_events(true);
        let _end_mark = s.mark().expect("mark right after replay_hosted must reuse completion event");
        driver.refuse_events(false);
    }
    assert!(host.saw_second.load(Ordering::SeqCst));
    driver.finish(other_handle);
    drop(drained);
    let mut stream = queue.into_inner().unwrap();
    assert_eq!(side.to_host::<u8>(&mut stream).unwrap(), [3u8; 16]);
    assert_eq!(target.to_host::<u8>(&mut stream).unwrap(), [0u8; 16]);

    drop((hosted_graph, target, side, fresh, buf));
    driver.assert_no_misuse();
}

#[test]
fn event_pool_recycles_completed_events_skips_inflight_and_pinned_from_host_skips_dma() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let buf = gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
    stream.synchronize().unwrap();

    // 1. After 1 warmup submission completes, `EventPool` recycles completed events across
    //    repeated writes, marks, and synchronizations with zero new `cuEventCreate` calls.
    driver.refuse_events(true);
    for step_i in 0u8..12 {
        let payload = [step_i; 16];
        buf.write(&mut stream, &payload).unwrap();
        let mark = stream.mark().unwrap();
        stream.synchronize().unwrap();
        mark.wait().unwrap();
    }
    driver.refuse_events(false);
    assert_eq!(buf.to_host::<u8>(&mut stream).unwrap(), [11u8; 16]);

    // 2. `Gpu::pinned_from_host` allocates once and copies directly on CPU (no staging pin or DMA),
    //    contrasted against `buf.write` whose `cuMemcpyHtoDAsync` does record an `upload ` entry.
    let before_write = driver.journal().len();
    buf.write(&mut stream, &[13u8; 16]).unwrap();
    stream.synchronize().unwrap();
    assert!(
        driver.journal()[before_write..].iter().any(|line| line.starts_with("upload ")),
        "expected cuMemcpyHtoDAsync to log an upload entry"
    );
    let before = driver.journal().len();
    let want: Vec<u32> = (0..16).map(|i| i * 3 + 7).collect();
    let pinned = gpu.pinned_from_host(BufferDType::U32, &[16], &want).unwrap();
    let delta = &driver.journal()[before..];
    assert_eq!(
        delta,
        ["pin 64"],
        "pinned_from_host must do only one cuMemHostAlloc with zero staging alloc or DMA copy"
    );
    // 2b. `Tensor::to_host` on a pinned host tensor reads directly from host RAM (zero `pin` and
    //     zero `cuMemcpyDtoHAsync` `download `), contrasted with device `buf.to_host` which does
    //     log a `download ` entry, and still orders properly after a cross-stream writer.
    let before_dev_d2h = driver.journal().len();
    assert_eq!(buf.to_host::<u8>(&mut stream).unwrap(), [13u8; 16]);
    assert!(
        driver.journal()[before_dev_d2h..].iter().any(|line| line.starts_with("download ")),
        "expected device Tensor::to_host to log a download entry"
    );
    let before_pin_d2h = driver.journal().len();
    driver.set(b"stand_in_refuse_allocs", 2);
    driver.refuse_events(true);
    assert_eq!(pinned.to_host::<u32>(&mut stream).unwrap(), want);
    let mut sub_bytes = [0u8; 16];
    assert!(pinned.copy_pinned_to_host(&mut stream, 8, &mut sub_bytes).unwrap());
    assert_eq!(sub_bytes, want[2..6].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>().as_slice());
    assert!(!buf.copy_pinned_to_host(&mut stream, 0, &mut sub_bytes).unwrap());
    assert!(matches!(
        pinned.copy_pinned_to_host(&mut stream, 60, &mut sub_bytes),
        Err(RuntimeError::Outside { .. })
    ));
    driver.refuse_events(false);
    driver.set(b"stand_in_refuse_allocs", 0);
    let pin_d2h_delta = &driver.journal()[before_pin_d2h..];
    assert!(
        !pin_d2h_delta.iter().any(|line| line.starts_with("download ") || line.starts_with("pin ")),
        "pinned Tensor::to_host must not pin or issue cuMemcpyDtoHAsync, got {pin_d2h_delta:?}"
    );
    // Cross-stream lease check: while a second stream holds an unfinished write to `pinned`,
    // `pinned.to_host` on `stream` refuses with `CUDA_ERROR_NOT_READY` instead of reading stale
    // host bytes; once the writer finishes, `pinned.to_host` reads the updated values with zero DMA.
    let (mut writer_stream, writer_handle) = driver.stream(&gpu);
    let updated: Vec<u32> = (0..16).map(|i| i * 5 + 99).collect();
    driver.hold(writer_handle);
    pinned.write(&mut writer_stream, &updated).unwrap();
    assert_driver_error(
        pinned.to_host::<u32>(&mut stream),
        sys::cudaError_enum_CUDA_ERROR_NOT_READY,
    );
    driver.finish(writer_handle);
    writer_stream.synchronize().unwrap();
    let before_xstream = driver.journal().len();
    assert_eq!(pinned.to_host::<u32>(&mut stream).unwrap(), updated);
    assert!(
        !driver.journal()[before_xstream..].iter().any(|line| line.starts_with("download ")),
        "cross-stream pinned Tensor::to_host must read directly without DMA download"
    );
    drop(writer_stream);

    // 3. Dropping a standalone uncompleted marker while its stream is held must NOT recycle the
    //    event back into `EventPool` (preventing any in-flight handle hijack), while synchronizing
    //    later returns the completed submission's event to the pool.
    let fresh_gpu = Gpu::open(0).unwrap();
    let (mut fs, fh) = driver.stream(&fresh_gpu);
    let mut fresh_other = fresh_gpu.stream().unwrap();
    let fbuf = fresh_gpu.uninitialized(&mut fs, BufferDType::U8, &[16]).unwrap();
    driver.hold(fh);
    fbuf.write(&mut fs, &[42u8; 16]).unwrap();
    // Pool allocation invalidates `tail_marked` without creating an event so `fs.mark()` creates
    // a standalone refcount-1 `PooledEvent` that stays NOT_READY while `fh` is held.
    let _invalidate = fresh_gpu.uninitialized(&mut fs, BufferDType::U8, &[32]).unwrap();
    let inflight = fs.mark().unwrap();
    drop(inflight);
    driver.refuse_events(true);
    assert_driver_error(
        fresh_other.mark().map(drop),
        sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY,
    );
    driver.refuse_events(false);
    driver.finish(fh);
    fs.synchronize().unwrap();
    driver.refuse_events(true);
    fresh_other.mark().expect("completed submission event must recycle into EventPool");
    driver.refuse_events(false);
    assert_eq!(fbuf.to_host::<u8>(&mut fs).unwrap(), [42u8; 16]);
    drop((_invalidate, fbuf, fresh_other, fs, fresh_gpu, pinned, buf, stream));
    driver.assert_no_misuse();
}

#[test]
fn small_inflight_uploads_pack_into_one_pinned_slab_and_recycle() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut stream, handle) = driver.stream(&gpu);

    // 1. 96 concurrent in-flight small uploads (8..32 B) held on one stream must share ONE
    //    64 KiB pinned slab (`pin 65536`) instead of issuing 96 `cuMemHostAlloc` driver calls,
    //    with zero cross-slice aliasing across adjacent 64-byte-aligned slots.
    let small_bufs: Vec<Tensor> = (0..96)
        .map(|i| {
            let len = 8 * (1 + (i % 4)) as u64;
            gpu.uninitialized(&mut stream, BufferDType::U8, &[len]).unwrap()
        })
        .collect();
    stream.synchronize().unwrap();

    let run_wave = |driver: &mut Driver,
                    stream: &mut Stream,
                    bufs: &[Tensor],
                    seed: u8,
                    step_mul: usize,
                    want_pins: &[&str]| {
        let before = driver.journal().len();
        driver.hold(handle);
        for (i, dst) in bufs.iter().enumerate() {
            let len = dst.storage().len_bytes();
            let payload: Vec<u8> = (0..len).map(|b| seed.wrapping_add((i * step_mul + b * 3) as u8)).collect();
            dst.write(stream, &payload).unwrap();
        }
        driver.finish(handle);
        stream.synchronize().unwrap();
        let delta = &driver.journal()[before..];
        let pins: Vec<&str> = delta.iter().filter(|l| l.starts_with("pin ")).map(String::as_str).collect();
        assert_eq!(pins, want_pins, "unexpected cuMemHostAlloc sequence for upload wave");
        assert_eq!(delta.iter().filter(|l| l.starts_with("upload ")).count(), bufs.len());
        for (i, dst) in bufs.iter().enumerate() {
            let len = dst.storage().len_bytes();
            let want: Vec<u8> = (0..len).map(|b| seed.wrapping_add((i * step_mul + b * 3) as u8)).collect();
            assert_eq!(dst.to_host::<u8>(stream).unwrap(), want, "upload slot {i} corrupted");
        }
    };
    run_wave(&mut driver, &mut stream, &small_bufs, 17, 7, &["pin 65536"]);
    // 2. Once retired, `ActiveSlab` rewinds to offset 0 in place with zero new `cuMemHostAlloc`.
    run_wave(&mut driver, &mut stream, &small_bufs, 91, 7, &[]);

    // 3. Overflowing one 64 KiB slab with 130 concurrent 512 B uploads allocates at most one
    //    second 64 KiB slab, then recycles both slabs with zero allocations on the next wave.
    let med_bufs: Vec<Tensor> = (0..130)
        .map(|_| gpu.uninitialized(&mut stream, BufferDType::U8, &[512]).unwrap())
        .collect();
    stream.synchronize().unwrap();
    run_wave(&mut driver, &mut stream, &med_bufs, 5, 13, &["pin 65536"]);
    run_wave(&mut driver, &mut stream, &med_bufs, 43, 13, &[]);

    // 4. Large upload (`> 32 KiB`) takes its own power-of-two bucket (`128 KiB`) without evicting
    //    the hot 64 KiB small-upload slab.
    let big = gpu.uninitialized(&mut stream, BufferDType::U8, &[70 * 1024]).unwrap();
    stream.synchronize().unwrap();
    let before_big = driver.journal().len();
    let big_data: Vec<u8> = (0..70 * 1024).map(|i| ((i * 5 + 11) & 0xff) as u8).collect();
    big.write(&mut stream, &big_data).unwrap();
    stream.synchronize().unwrap();
    let big_pins: Vec<&str> = driver.journal()[before_big..]
        .iter()
        .filter(|l| l.starts_with("pin "))
        .map(String::as_str)
        .collect();
    assert_eq!(big_pins, ["pin 131072"]);
    assert_eq!(big.to_host::<u8>(&mut stream).unwrap(), big_data);
    run_wave(&mut driver, &mut stream, &small_bufs, 123, 7, &[]);

    // 5. Bidirectional reuse: an idle upload slab lends itself to D2H `transfer_staging` even
    //    when new `cuMemHostAlloc` calls are refused, and an exact-size D2H buffer on a fresh
    //    GPU is reused by the first small H2D upload without pinning a second buffer.
    let fresh_d2h = Gpu::open(1).unwrap();
    let mut s_d2h = fresh_d2h.stream().unwrap();
    let t_d2h = fresh_d2h.uninitialized(&mut s_d2h, BufferDType::U8, &[64]).unwrap();
    t_d2h.write(&mut s_d2h, &[7u8; 64]).unwrap();
    s_d2h.synchronize().unwrap();
    // Idle 64 KiB upload slab lends cleanly to D2H under `cuMemHostAlloc` OOM (mask 2).
    driver.set(b"stand_in_refuse_allocs", 2);
    let lent = fresh_d2h.transfer_staging(64).expect("idle upload slab must lend to D2H under OOM");
    lent.copy_from(&mut s_d2h, &t_d2h, 0, 64).unwrap();
    s_d2h.synchronize().unwrap();
    // SAFETY: stream has finished the 64-byte D2H copy into `lent`.
    assert_eq!(unsafe { lent.bytes(64) }, &[7u8; 64]);
    drop(lent);
    // Exact-size D2H -> H2D reuse on a brand-new GPU with no prior upload slab.
    driver.set(b"stand_in_refuse_allocs", 0);
    let fresh_pair = Gpu::open(1).unwrap();
    let mut s_pair = fresh_pair.stream().unwrap();
    let t_pair = fresh_pair.zeros(&mut s_pair, BufferDType::U8, &[64]).unwrap();
    s_pair.synchronize().unwrap();
    let before_pair = driver.journal().len();
    let st_pair = fresh_pair.transfer_staging(64).unwrap();
    st_pair.copy_from(&mut s_pair, &t_pair, 0, 64).unwrap();
    s_pair.synchronize().unwrap();
    drop(st_pair);
    driver.set(b"stand_in_refuse_allocs", 2);
    t_pair.write(&mut s_pair, &[9u8; 64]).expect("first H2D upload must reuse exact-size D2H buffer");
    driver.set(b"stand_in_refuse_allocs", 0);
    s_pair.synchronize().unwrap();
    let pair_pins: Vec<&str> = driver.journal()[before_pair..]
        .iter()
        .filter(|l| l.starts_with("pin "))
        .map(String::as_str)
        .collect();
    assert_eq!(pair_pins, ["pin 64"]);
    assert_eq!(t_pair.to_host::<u8>(&mut s_pair).unwrap(), [9u8; 64]);

    drop((t_pair, s_pair, fresh_pair, t_d2h, s_d2h, fresh_d2h, big, med_bufs, small_bufs, stream, gpu));
    driver.assert_no_misuse();
}

#[test]
fn graph_builder_elides_unnecessary_empty_nodes_and_keeps_mxn_join() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(1).unwrap();
    let mut stream = gpu.stream().unwrap();
    let empty_count = |driver: &mut Driver, since: usize| -> usize {
        driver.journal()[since..]
            .iter()
            .filter(|line| line.as_str() == "empty-node")
            .count()
    };

    // 1. Linear barrier chain, 1-to-N fan-out barrier, N-to-1 fan-in barrier, and pure-barrier
    //    step emit ZERO `CU_GRAPH_NODE_TYPE_EMPTY` nodes while preserving exact execution order.
    let src_a = gpu.uninitialized(&mut stream, BufferDType::U8, &[16]).unwrap();
    let src_b = gpu.uninitialized(&mut stream, BufferDType::U8, &[16]).unwrap();
    let dst_a = gpu.uninitialized(&mut stream, BufferDType::U8, &[16]).unwrap();
    let dst_b = gpu.uninitialized(&mut stream, BufferDType::U8, &[16]).unwrap();
    src_a.write(&mut stream, &[11u8; 16]).unwrap();
    src_b.write(&mut stream, &[22u8; 16]).unwrap();
    stream.synchronize().unwrap();

    let make_step = || {
        let mut step = Step::new();
        let sa = step.tensor(&src_a);
        let sb = step.tensor(&src_b);
        let da = step.tensor(&dst_a);
        let db = step.tensor(&dst_b);
        let w1 = step.workspace(BufferDType::U8, &[16]).unwrap();
        let w2 = step.workspace(BufferDType::U8, &[16]).unwrap();
        (step, sa, sb, da, db, w1, w2)
    };

    let (mut linear, sa, sb, da, db, mid_a, mid_b) = make_step();
    let mid_c = linear.workspace(BufferDType::U8, &[16]).unwrap();
    // 1-to-2 fan-out through a barrier (`mid_a` -> `da` and `mid_c`): zero empty nodes.
    linear.copy(sa, mid_a).unwrap();
    linear.barrier(&[mid_a]).unwrap();
    linear.copy(mid_a, da).unwrap();
    linear.copy(mid_a, mid_c).unwrap();
    linear.copy(sb, mid_b).unwrap();
    // 2-to-1 fan-in through a barrier (`da`, `mid_b` -> `db`): zero empty nodes.
    linear.barrier(&[da, mid_b]).unwrap();
    linear.copy(mid_b, db).unwrap();
    let before_linear = driver.journal().len();
    let mut g_linear = gpu.compile(&mut stream, linear).unwrap();
    stream.replay(&mut g_linear).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(empty_count(&mut driver, before_linear), 0, "1-to-N and N-to-1 barriers must emit 0 empty nodes");
    assert_eq!(dst_a.to_host::<u8>(&mut stream).unwrap(), [11u8; 16]);
    assert_eq!(dst_b.to_host::<u8>(&mut stream).unwrap(), [22u8; 16]);

    // Pure barrier-only step (0 real nodes) builds and replays cleanly with 0 empty nodes.
    let mut bare = Step::new();
    let bare_a = bare.tensor(&src_a);
    bare.barrier(&[bare_a]).unwrap();
    let before_bare = driver.journal().len();
    let mut g_bare = gpu.compile(&mut stream, bare).unwrap();
    stream.replay(&mut g_bare).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(empty_count(&mut driver, before_bare), 0, "barrier-only step must emit 0 empty nodes");

    // 2. True M x N (`M = 2, N = 2`) barrier inserts exactly ONE join empty node (both directly
    //    and across consecutive `Barrier1(2->1) -> Barrier2(1->2)`), avoiding `M * N` edges.
    //    Overwrite sources with distinct bytes so dst_a/dst_b prove this replay actually ran.
    src_a.write(&mut stream, &[33u8; 16]).unwrap();
    src_b.write(&mut stream, &[44u8; 16]).unwrap();
    stream.synchronize().unwrap();
    let (mut mxn, sa, sb, da, db, w1, w2) = make_step();
    mxn.copy(sa, w1).unwrap();
    mxn.copy(sb, w2).unwrap();
    mxn.barrier(&[w1, w2]).unwrap();
    mxn.barrier(&[w1, w2]).unwrap();
    mxn.copy(w1, da).unwrap();
    mxn.copy(w2, db).unwrap();
    let before_mxn = driver.journal().len();
    let mut g_mxn = gpu.compile(&mut stream, mxn).unwrap();
    stream.replay(&mut g_mxn).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(
        empty_count(&mut driver, before_mxn),
        1,
        "chained 2-to-2 barriers must collapse to exactly 1 empty join node"
    );
    assert_eq!(dst_a.to_host::<u8>(&mut stream).unwrap(), [33u8; 16]);
    assert_eq!(dst_b.to_host::<u8>(&mut stream).unwrap(), [44u8; 16]);

    drop((g_mxn, g_bare, g_linear, dst_b, dst_a, src_b, src_a, stream, gpu));
    driver.assert_no_misuse();
}

#[test]
fn graph_incremental_bind_reuses_fixed_launches_across_retry_and_single_arg_relocation() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(1).unwrap();
    let mut stream = gpu.stream().unwrap();
    let kernel = load(&gpu, &norm());

    let [fixed_x, fixed_y, fixed_sum] = norm_buffers(&gpu, &mut stream);
    let [arg_x_a, arg_y_a, arg_sum_a] = norm_buffers(&gpu, &mut stream);
    let [arg_x_b, arg_y_b, arg_sum_b] = norm_buffers(&gpu, &mut stream);
    let wrong_shape = gpu.zeros(&mut stream, BufferDType::Bf16, &[4, 2560]).unwrap();
    stream.synchronize().unwrap();

    // Mix a static non-argument launch (bound once during `prepare`) with an argument launch
    // (bound on first replay), then verify rejected first replay, successful retry, single-arg
    // relocation (fast path skipping dirty sort/dedup), and multi-arg relocation.
    let mut step = Step::new();
    let [fx, fy, fsum] = [&fixed_x, &fixed_y, &fixed_sum].map(|t| step.tensor(t));
    let ws_y = step.workspace(BufferDType::Bf16, &[3, 2560]).unwrap();
    let ax = step.argument(BufferDType::Bf16, &[3, 2560]).unwrap();
    let ay = step.argument(BufferDType::Bf16, &[3, 2560]).unwrap();
    let asum = step.argument(BufferDType::F32, &[3]).unwrap();
    step.launch(&kernel, &[fx], &[ws_y, fsum], &[EPS]).unwrap();
    step.copy(ws_y, fy).unwrap();
    step.launch(&kernel, &[ax], &[ay, asum], &[EPS]).unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();

    // First attempt fails validation (wrong argument shape) before building.
    assert!(stream.replay_with(&mut graph, &[&wrong_shape, &arg_y_a, &arg_sum_a], None).is_err());

    let assert_replay = |driver: &mut Driver, stream: &mut Stream, graph: &mut Graph, args: [&Tensor; 3]| {
        let before = driver.launches().len();
        stream.replay_with(graph, &args, None).unwrap();
        stream.synchronize().unwrap();
        let all = driver.launches();
        let recent = &all[before..];
        assert_eq!(recent.len(), 2);
        let has_fixed = recent.iter().any(|l| {
            let p = pointers(l);
            p[0] == address(&fixed_x) && p[2] == address(&fixed_sum)
        });
        let has_arg = recent.iter().any(|l| {
            let p = pointers(l);
            p[..3] == [address(args[0]), address(args[1]), address(args[2])]
        });
        assert!(has_fixed, "static fixed launch must keep its pre-bound pointers");
        assert!(has_arg, "argument launch must carry relocated argument pointers");
    };

    // Retry builds and executes both fixed and argument launches; then single-arg and multi-arg relocations.
    assert_replay(&mut driver, &mut stream, &mut graph, [&arg_x_a, &arg_y_a, &arg_sum_a]);
    assert_replay(&mut driver, &mut stream, &mut graph, [&arg_x_b, &arg_y_a, &arg_sum_a]);
    assert_replay(&mut driver, &mut stream, &mut graph, [&arg_x_a, &arg_y_b, &arg_sum_b]);

    drop((graph, wrong_shape, arg_sum_b, arg_y_b, arg_x_b, arg_sum_a, arg_y_a, arg_x_a, fixed_sum, fixed_y, fixed_x, kernel, stream, gpu));
    driver.assert_no_misuse();
}

#[test]
fn graph_workspace_remap_failure_preserves_bindings_and_pinned_read_lease_excludes_writers() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(1).unwrap();
    gpu.share_workspace().unwrap();
    let mut stream = gpu.stream().unwrap();

    // 1. Build -> replay on (src_a, dst_a) -> trim workspace -> fail VMM remap on (src_b, dst_b) ->
    //    clear fault -> replay on the SAME (src_b, dst_b): `dst_b` must receive `src_b`'s bytes
    //    and `dst_a` must stay completely untouched (no stale-address launch corruption).
    const COUNT: u64 = 1 << 16; // 256 KiB of F32 -> 2 MiB workspace granule
    let (src_a, dst_a, mut graph) = copy_through_workspace(&gpu, &mut stream, COUNT);
    let src_b = gpu.uninitialized(&mut stream, BufferDType::F32, &[COUNT]).unwrap();
    let dst_b = gpu.uninitialized(&mut stream, BufferDType::F32, &[COUNT]).unwrap();
    let vals_a = vec![11.0f32; COUNT as usize];
    let vals_b = vec![22.0f32; COUNT as usize];
    let sentinel_a = vec![77.0f32; COUNT as usize];
    let sentinel_b = vec![88.0f32; COUNT as usize];
    src_a.write(&mut stream, &vals_a).unwrap();
    src_b.write(&mut stream, &vals_b).unwrap();
    stream.replay_with(&mut graph, &[&src_a, &dst_a], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(dst_a.to_host::<f32>(&mut stream).unwrap(), vals_a);

    assert!(gpu.trim_workspace().unwrap(), "idle workspace must trim back to 0 mapped bytes");
    assert_eq!(gpu.workspace_memory().mapped, 0);
    dst_a.write(&mut stream, &sentinel_a).unwrap();
    dst_b.write(&mut stream, &sentinel_b).unwrap();
    stream.synchronize().unwrap();

    driver.set(b"stand_in_refuse_allocs", 8);
    let err = stream.replay_with(&mut graph, &[&src_b, &dst_b], None).unwrap_err();
    driver.set(b"stand_in_refuse_allocs", 0);
    assert!(matches!(err, RuntimeError::OutOfMemory { host: false, .. }), "unexpected remap err: {err:?}");

    // Replaying with the exact same new tensors after remap recovers must rebind CUDA graph nodes
    // to (src_b, dst_b) and leave old `dst_a` untouched.
    stream.replay_with(&mut graph, &[&src_b, &dst_b], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(dst_b.to_host::<f32>(&mut stream).unwrap(), vals_b, "new dst_b must receive src_b");
    assert_eq!(dst_a.to_host::<f32>(&mut stream).unwrap(), sentinel_a, "old dst_a must remain untouched");

    // 2. `Tensor::try_lease_pinned_read` holds a non-blocking dedicated-identity host read lease
    //    without syncing or allocating, rejecting unwaited writes on *any* stream and excluding
    //    subsequent writes on both the same stream and other streams while allowing concurrent reads.
    let mut other = gpu.stream().unwrap();
    let pinned = gpu.pinned(BufferDType::U8, &[64]).unwrap();
    pinned.write(&mut stream, &[42u8; 64]).unwrap();
    assert!(
        matches!(
            pinned.try_lease_pinned_read(8, 16),
            Err(RuntimeError::Driver(DriverError(sys::cudaError_enum_CUDA_ERROR_NOT_READY)))
        ),
        "unwaited write on same stream must block try_lease_pinned_read"
    );
    stream.synchronize().unwrap();
    let before_pins = driver.journal().len();
    let lease = pinned.try_lease_pinned_read(8, 16).unwrap().expect("pinned read lease");
    let lease2 = pinned.try_lease_pinned_read(24, 16).unwrap().expect("concurrent read lease");
    assert_eq!(lease.as_slice(), &[42u8; 16]);
    assert_eq!(lease2.as_slice(), &[42u8; 16]);
    assert!(
        !driver.journal()[before_pins..].iter().any(|l| l.starts_with("pin ") || l.contains("Sync")),
        "try_lease_pinned_read must not allocate staging or synchronize"
    );
    for writer in [&mut stream, &mut other] {
        assert!(
            matches!(
                pinned.write(writer, &[99u8; 64]),
                Err(RuntimeError::Driver(DriverError(sys::cudaError_enum_CUDA_ERROR_NOT_READY)))
            ),
            "active pinned read lease must exclude every GPU writer (same and cross stream)"
        );
    }
    drop(lease);
    assert!(
        matches!(
            pinned.write(&mut stream, &[99u8; 64]),
            Err(RuntimeError::Driver(DriverError(sys::cudaError_enum_CUDA_ERROR_NOT_READY)))
        ),
        "remaining concurrent read lease must keep excluding writers"
    );
    drop(lease2);
    pinned.write(&mut stream, &[99u8; 64]).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(pinned.to_host::<u8>(&mut other).unwrap(), [99u8; 64]);
    assert!(matches!(pinned.try_lease_pinned_read(60, 8), Err(RuntimeError::Outside { .. })));
    assert!(src_a.try_lease_pinned_read(0, 16).unwrap().is_none());

    drop((pinned, other, graph, dst_b, src_b, dst_a, src_a, stream, gpu));
    driver.assert_no_misuse();
}

#[test]
fn clear_memory_stats_resets_peaks_and_external_call_runs_between_rebound_graphs() {
    use std::sync::{Arc, Mutex};

    let mut driver = Driver::take();
    let gpu = Gpu::open(1).unwrap();
    let mut stream = gpu.stream().unwrap();

    // 1. `Gpu::clear_memory_stats` resets peak pool/total counters to current live occupancy.
    let base = gpu.zeros(&mut stream, BufferDType::U8, &[1024]).unwrap();
    let spike = gpu.zeros(&mut stream, BufferDType::U8, &[8192]).unwrap();
    stream.synchronize().unwrap();
    drop(spike);
    let before = gpu.workspace_memory();
    assert!(before.peak_pool >= 9216 && before.pool_live == 1024);
    gpu.clear_memory_stats().unwrap();
    let after = gpu.workspace_memory();
    assert_eq!((after.pool_live, after.peak_pool, after.peak_total), (1024, 1024, 1024));
    let held = gpu.pool_held().unwrap();
    assert_eq!(held.reserved_most, held.reserved);
    drop(base);

    // 2. `Step::external_call` sandwiched between two CUDA graph segments receives live stream,
    //    pool, device ordinal, user_context, and relocated buffers across `Graph::rebind`.
    struct CtxHost(i32);
    impl rime_runtime::Host for CtxHost {
        fn send(&self, _: i64, _: &[u8]) -> Result<(), String> { Ok(()) }
        fn receive(&self, _: i64, _: &mut [u8]) -> Result<(), String> { Ok(()) }
        fn user_context(&self) -> Option<&(dyn std::any::Any + Send + Sync)> { Some(&self.0) }
    }

    let seen = Arc::new(Mutex::new(Vec::<(i32, bool, bool, i32)>::new()));
    let seen_cb = Arc::clone(&seen);
    let mut step = Step::new();
    let arg_in = step.argument(BufferDType::U8, &[64]).unwrap();
    let mid_in = step.workspace(BufferDType::U8, &[64]).unwrap();
    let mid_out = step.workspace(BufferDType::U8, &[64]).unwrap();
    let arg_out = step.argument(BufferDType::U8, &[64]).unwrap();
    step.copy(arg_in, mid_in).unwrap();
    step.external_call(
        &[Some(mid_in)],
        &[Some(mid_out)],
        &[],
        Arc::new(move |ctx| {
            let tag = ctx.user_context.and_then(|u| u.downcast_ref::<i32>()).copied().unwrap_or(-1);
            seen_cb.lock().unwrap().push((ctx.device, !ctx.stream.is_null(), !ctx.pool.is_null(), tag));
            let status =
                // SAFETY: stand-in driver copies device memory on `ctx.stream` between valid buffers.
                unsafe {
                    sys::cuMemcpyDtoDAsync_v2(
                        ctx.outputs[0].unwrap(),
                        ctx.inputs[0].unwrap(),
                        64,
                        ctx.stream,
                    )
                };
            assert_eq!(status, sys::cudaError_enum_CUDA_SUCCESS);
            Ok(())
        }),
    )
    .unwrap();
    step.copy(mid_out, arg_out).unwrap();
    assert!(step.has_host_work());

    let mut graph = gpu.compile(&mut stream, step).unwrap();
    let in_a = gpu.from_host(&mut stream, BufferDType::U8, &[64], &[3u8; 64]).unwrap();
    let out_a = gpu.zeros(&mut stream, BufferDType::U8, &[64]).unwrap();
    let in_b = gpu.from_host(&mut stream, BufferDType::U8, &[64], &[9u8; 64]).unwrap();
    let out_b = gpu.zeros(&mut stream, BufferDType::U8, &[64]).unwrap();

    let host_a = CtxHost(11);
    let host_b = CtxHost(22);
    stream.replay_with(&mut graph, &[&in_a, &out_a], Some(&host_a)).unwrap();
    stream.replay_with(&mut graph, &[&in_b, &out_b], Some(&host_b)).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(out_a.to_host::<u8>(&mut stream).unwrap(), [3u8; 64]);
    assert_eq!(out_b.to_host::<u8>(&mut stream).unwrap(), [9u8; 64]);
    assert_eq!(*seen.lock().unwrap(), vec![(1, true, true, 11), (1, true, true, 22)]);

    // 3. `external_call` alias validation rejects distinct slices of one root and half-missing pairs,
    //    and zero-buffer multi-rank external calls stay unbuilt for `Graph::coordinate`.
    let mut bad = Step::new();
    let root = bad.workspace(BufferDType::U8, &[512]).unwrap();
    let lo = bad.within(root, 0, BufferDType::U8, &[256]).unwrap();
    let hi = bad.within(root, 256, BufferDType::U8, &[256]).unwrap();
    let noop: rime_runtime::ExternalCall = Arc::new(|_| Ok(()));
    assert!(bad.external_call(&[Some(lo)], &[Some(hi)], &[(0, 0)], Arc::clone(&noop)).is_err());
    assert!(bad.external_call(&[Some(lo)], &[None], &[(0, 0)], Arc::clone(&noop)).is_err());
    bad.external_call(&[Some(lo), Some(hi)], &[Some(lo)], &[(0, 0)], Arc::clone(&noop)).unwrap();

    let mut zb0 = Step::new();
    zb0.external_call(&[], &[], &[], Arc::clone(&noop)).unwrap();
    let mut zb1 = Step::new();
    zb1.external_call(&[], &[], &[], Arc::clone(&noop)).unwrap();
    let mut g0 = gpu.compile(&mut stream, zb0).unwrap();
    let mut g1 = gpu.compile(&mut stream, zb1).unwrap();
    rime_runtime::Graph::coordinate(&mut [&mut g0, &mut g1]).unwrap();

    drop((g1, g0, graph, out_b, in_b, out_a, in_a, stream, gpu));
    driver.assert_no_misuse();
}

#[test]
fn replay_bindings_reject_write_conflicts_and_allow_aliased_reads() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();

    // Two read arguments, two write arguments, plus one fixed read buffer and one fixed write
    // buffer: exercise merged fixed-buffer binary search and simultaneous swap sweep end to end.
    let fixed_src = gpu.from_host(&mut stream, BufferDType::U8, &[64], &[1u8; 64]).unwrap();
    let fixed_dst = gpu.zeros(&mut stream, BufferDType::U8, &[64]).unwrap();
    let mut step = Step::new();
    let f_src = step.tensor(&fixed_src);
    let f_dst = step.tensor(&fixed_dst);
    let r0 = step.argument(BufferDType::U8, &[64]).unwrap();
    let r1 = step.argument(BufferDType::U8, &[64]).unwrap();
    let w0 = step.argument(BufferDType::U8, &[64]).unwrap();
    let w1 = step.argument(BufferDType::U8, &[64]).unwrap();
    step.copy(f_src, f_dst).unwrap();
    step.copy(r0, w0).unwrap();
    step.copy(r1, w1).unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();

    let a = gpu.from_host(&mut stream, BufferDType::U8, &[64], &[7u8; 64]).unwrap();
    let b = gpu.from_host(&mut stream, BufferDType::U8, &[64], &[9u8; 64]).unwrap();
    let c = gpu.zeros(&mut stream, BufferDType::U8, &[64]).unwrap();
    let d = gpu.zeros(&mut stream, BufferDType::U8, &[64]).unwrap();

    // Aliased reads (`r0 == r1 == a`) with disjoint writes succeed.
    stream.replay_with(&mut graph, &[&a, &a, &c, &d], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(c.to_host::<u8>(&mut stream).unwrap(), [7u8; 64]);
    assert_eq!(d.to_host::<u8>(&mut stream).unwrap(), [7u8; 64]);

    // Write-write conflict (`w0 == w1 == c`) and read-write conflict (`r0 == w0 == a`) fail.
    assert!(matches!(
        stream.replay_with(&mut graph, &[&a, &b, &c, &c], None),
        Err(RuntimeError::Buffers(_))
    ));
    assert!(matches!(
        stream.replay_with(&mut graph, &[&a, &b, &a, &d], None),
        Err(RuntimeError::Buffers(_))
    ));

    // Fixed-buffer conflicts: read argument aliasing fixed writer (`f_dst`) or write argument
    // aliasing fixed reader (`f_src`) both fail; read argument aliasing fixed reader (`f_src`)
    // succeeds cleanly.
    assert!(matches!(
        stream.replay_with(&mut graph, &[&fixed_dst, &b, &c, &d], None),
        Err(RuntimeError::Buffers(_))
    ));
    assert!(matches!(
        stream.replay_with(&mut graph, &[&a, &b, &fixed_src, &d], None),
        Err(RuntimeError::Buffers(_))
    ));
    stream.replay_with(&mut graph, &[&fixed_src, &b, &c, &d], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(c.to_host::<u8>(&mut stream).unwrap(), [1u8; 64]);
    assert_eq!(d.to_host::<u8>(&mut stream).unwrap(), [9u8; 64]);

    drop((graph, d, c, b, a, fixed_dst, fixed_src, stream, gpu));
    driver.assert_no_misuse();
}

#[test]
fn pdl_programmatic_edges_emit_on_sm90_plus_and_stay_default_on_sm80_or_non_pdl() {
    // 1. On sm_103 (Hopper/Blackwell), a real PDL-enabled `rmsnorm` producer -> PDL `rmsnorm`
    //    consumer emits a `CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC` edge, while non-PDL consumer
    //    and memset -> PDL edges remain ordinary default edges.
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();
    let pdl_gen = common::rmsnorm_with_pdl(TARGET, ReductionIoDType::F32, 64, true);
    assert!(pdl_gen.ptx_text.contains("griddepcontrol.launch_dependents"));
    assert!(pdl_gen.ptx_text.contains("griddepcontrol.wait"));
    let plain_gen = rmsnorm(TARGET, ReductionIoDType::F32, 64);
    let pdl_k = load(&gpu, &pdl_gen);
    let plain_k = load(&gpu, &plain_gen);

    let x = gpu.zeros(&mut stream, BufferDType::F32, &[2, 64]).unwrap();
    let y = gpu.zeros(&mut stream, BufferDType::F32, &[2, 64]).unwrap();
    let z = gpu.zeros(&mut stream, BufferDType::F32, &[2, 64]).unwrap();
    let stats: [_; 4] = std::array::from_fn(|_| gpu.zeros(&mut stream, BufferDType::F32, &[2]).unwrap());
    let mut step = Step::new();
    let (vx, vy, vz) = (step.tensor(&x), step.tensor(&y), step.tensor(&z));
    let vs = stats.each_ref().map(|s| step.tensor(s));
    let mid = step.workspace(BufferDType::F32, &[2, 64]).unwrap();
    step.zero(vx).unwrap();
    step.launch(&pdl_k, &[vx], &[mid, vs[0]], &[EPS]).unwrap();
    step.launch(&pdl_k, &[mid], &[vy, vs[1]], &[EPS]).unwrap();
    step.launch(&plain_k, &[mid], &[vz, vs[2]], &[EPS]).unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    stream.replay(&mut graph).unwrap();
    stream.synchronize().unwrap();
    let want_edge = format!("pdl-edge {} -> {}", pdl_gen.symbol, pdl_gen.symbol);
    let pdl_edges: Vec<&str> = driver
        .journal()
        .iter()
        .filter(|line| line.starts_with("pdl-edge "))
        .map(String::as_str)
        .collect();
    assert_eq!(pdl_edges, vec![want_edge.as_str()]);

    // 1b. Verified CUBIN `ImageEntry` (`Kernel::load`) preserves separate producer/consumer PDL
    //     roles identically to `Kernel::load_ptx`, verified in isolated steps with independent
    //     outputs so no WAW edges conflate direction:
    //     - both-role -> both-role (+ plain branch) emits exactly 1 `pdl-edge`,
    //     - producer-only -> consumer-only emits exactly 1 `pdl-edge`,
    //     - consumer-only -> producer-only emits 0 `pdl-edge`s,
    //     - producer-only -> producer-only emits 0 `pdl-edge`s.
    let pdl_img = image(&pdl_gen);
    let plain_img = image(&plain_gen);
    assert_eq!(pdl_img.record.pdl_roles, rime_ptx::codegen::abi::PdlRoles::BOTH);
    assert_eq!(plain_img.record.pdl_roles, rime_ptx::codegen::abi::PdlRoles::NONE);
    let with_roles = |tag: u8, roles: rime_ptx::codegen::abi::PdlRoles| {
        rime_ffi::bundle::ImageEntry::new_with_abi(
            pdl_img.cubin.clone(),
            [tag; 32],
            pdl_img.record.target_sm,
            pdl_img.record.entry_symbol.clone(),
            pdl_img.record.smem_bytes,
            roles,
            0,
            pdl_img.record.reg_count,
            pdl_img.record.frame_bytes,
            pdl_img.record.abi_spec.clone(),
        )
    };
    let prod_only_img = with_roles(1, rime_ptx::codegen::abi::PdlRoles { producer: true, consumer: false });
    let cons_only_img = with_roles(2, rime_ptx::codegen::abi::PdlRoles { producer: false, consumer: true });
    // SAFETY: `pdl_img` and `plain_img` were compiled by `ptxas` from verified `rime-ptx` output.
    let [pdl_kc, plain_kc, prod_kc, cons_kc] = [&pdl_img, &plain_img, &prod_only_img, &cons_only_img]
        .map(|img| unsafe { Kernel::load(&gpu, img) }.unwrap());
    let mut run_pair_pdl_edges = |first: &Kernel, second: &Kernel, extra_plain: Option<&Kernel>, driver: &mut Driver| {
        let mark = driver.journal().len();
        let mut s = Step::new();
        let (ix, iy, iz) = (s.tensor(&x), s.tensor(&y), s.tensor(&z));
        let is = stats.each_ref().map(|t| s.tensor(t));
        let m = s.workspace(BufferDType::F32, &[2, 64]).unwrap();
        s.launch(first, &[ix], &[m, is[0]], &[EPS]).unwrap();
        s.launch(second, &[m], &[iy, is[1]], &[EPS]).unwrap();
        if let Some(plain) = extra_plain {
            s.launch(plain, &[m], &[iz, is[2]], &[EPS]).unwrap();
        }
        let mut g = gpu.compile(&mut stream, s).unwrap();
        stream.replay(&mut g).unwrap();
        stream.synchronize().unwrap();
        driver.journal()[mark..]
            .iter()
            .filter(|line| line.starts_with("pdl-edge "))
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(run_pair_pdl_edges(&pdl_kc, &pdl_kc, Some(&plain_kc), &mut driver), vec![want_edge.clone()]);
    assert_eq!(run_pair_pdl_edges(&prod_kc, &cons_kc, None, &mut driver), vec![want_edge]);
    assert!(run_pair_pdl_edges(&cons_kc, &prod_kc, None, &mut driver).is_empty());
    assert!(run_pair_pdl_edges(&prod_kc, &prod_kc, None, &mut driver).is_empty());
    drop((graph, stats, z, y, x, cons_kc, prod_kc, plain_kc, pdl_kc, plain_k, pdl_k, stream, gpu));
    driver.assert_no_misuse();

    // 2. On sm_80 (Ampere, capability < 9.0), legal Sm80 kernels emit zero programmatic edges.
    driver.set_capability(8, 0);
    let sm80_start = driver.journal().len();
    let gpu80 = Gpu::open(0).unwrap();
    let mut stream80 = gpu80.stream().unwrap();
    let k80 = load(&gpu80, &rmsnorm(TargetSm::Sm80, ReductionIoDType::F32, 64));
    let a = gpu80.zeros(&mut stream80, BufferDType::F32, &[2, 64]).unwrap();
    let b = gpu80.zeros(&mut stream80, BufferDType::F32, &[2, 64]).unwrap();
    let sa = gpu80.zeros(&mut stream80, BufferDType::F32, &[2]).unwrap();
    let sb = gpu80.zeros(&mut stream80, BufferDType::F32, &[2]).unwrap();
    let mut step80 = Step::new();
    let (va, vb, vsa, vsb) = (step80.tensor(&a), step80.tensor(&b), step80.tensor(&sa), step80.tensor(&sb));
    let m80 = step80.workspace(BufferDType::F32, &[2, 64]).unwrap();
    step80.launch(&k80, &[va], &[m80, vsa], &[EPS]).unwrap();
    step80.launch(&k80, &[m80], &[vb, vsb], &[EPS]).unwrap();
    let mut g80 = gpu80.compile(&mut stream80, step80).unwrap();
    stream80.replay(&mut g80).unwrap();
    stream80.synchronize().unwrap();
    assert!(
        !driver.journal()[sm80_start..]
            .iter()
            .any(|line| line.starts_with("pdl-edge ")),
        "sm_80 must not emit PDL programmatic graph edges"
    );
    drop((g80, sb, sa, b, a, k80, stream80, gpu80));
    driver.assert_no_misuse();
}

#[test]
fn device_conditionals_if_else_switch_and_alternatives_avoid_while_retest() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();

    let src_a = gpu.from_host(&mut stream, BufferDType::U32, &[2], &[11u32, 12]).unwrap();
    let src_b = gpu.from_host(&mut stream, BufferDType::U32, &[2], &[21u32, 22]).unwrap();
    let src_c = gpu.from_host(&mut stream, BufferDType::U32, &[2], &[31u32, 32]).unwrap();
    let zero_u32 = gpu.from_host(&mut stream, BufferDType::U32, &[1], &[0u32]).unwrap();
    let one_u32 = gpu.from_host(&mut stream, BufferDType::U32, &[1], &[1u32]).unwrap();
    let two_u32 = gpu.from_host(&mut stream, BufferDType::U32, &[1], &[2u32]).unwrap();
    let oob_u32 = gpu.from_host(&mut stream, BufferDType::U32, &[1], &[99u32]).unwrap();
    let out = gpu.zeros(&mut stream, BufferDType::U32, &[2]).unwrap();

    // 1. `Step::if_nonzero`: native `CU_GRAPH_COND_TYPE_IF` (size 1) executes once when flag != 0,
    //    skips when flag == 0, emits zero `turn` lines, and launches exactly 1 `rime_test`.
    {
        let mut step = Step::new();
        let flag = step.argument(BufferDType::U32, &[1]).unwrap();
        let (va, vo) = (step.tensor(&src_a), step.tensor(&out));
        step.if_nonzero(flag, |s| s.copy(va, vo)).unwrap();
        let mut graph = gpu.compile(&mut stream, step).unwrap();
        assert_eq!(graph.plan().plan.waits, vec![vec![], vec![0]], "if_nonzero must wait on Action::Test");
        stream.replay_with(&mut graph, &[&zero_u32], None).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(out.to_host::<u32>(&mut stream).unwrap(), [0, 0]);
        let before_lines = driver.journal().len();
        let before = driver.launches().len();
        stream.replay_with(&mut graph, &[&one_u32], None).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(out.to_host::<u32>(&mut stream).unwrap(), [11, 12]);
        let lines = driver.journal()[before_lines..].to_vec();
        assert!(lines.iter().any(|l| l == "if-then"));
        assert!(!lines.iter().any(|l| l == "turn"));
        let tests_run = driver.launches()[before..]
            .iter()
            .filter(|l| l.symbol == "rime_test")
            .count();
        assert_eq!(tests_run, 1, "if_nonzero must run exactly 1 rime_test with no trailing re-test");
    }

    // 2. `Step::if_else`: native `CU_GRAPH_COND_TYPE_IF` (size 2) initializes workspace across both
    //    arms with zero pre-zeroing and dispatches `then` vs `else` across argument rebindings.
    {
        let mut step = Step::new();
        let flag = step.argument(BufferDType::U32, &[1]).unwrap();
        let (va, vb, vo) = (step.tensor(&src_a), step.tensor(&src_b), step.tensor(&out));
        let ws = step.workspace(BufferDType::U32, &[2]).unwrap();
        step.if_else(flag, |s| s.copy(va, ws), |s| s.copy(vb, ws)).unwrap();
        step.copy(ws, vo).unwrap();
        let mut graph = gpu.compile(&mut stream, step).unwrap();
        assert_eq!(graph.plan().plan.waits[1], vec![0], "if_else must wait on Action::Test");
        stream.replay_with(&mut graph, &[&one_u32], None).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(out.to_host::<u32>(&mut stream).unwrap(), [11, 12]);
        stream.replay_with(&mut graph, &[&zero_u32], None).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(out.to_host::<u32>(&mut stream).unwrap(), [21, 22]);
        assert!(driver.journal().iter().any(|l| l == "if-else"));
    }

    // 3. `Step::switch`: native `CU_GRAPH_COND_TYPE_SWITCH` dispatches `0/1/2` and skips OOB `99`.
    {
        let mut step = Step::new();
        let sel = step.argument(BufferDType::U32, &[1]).unwrap();
        let (va, vb, vc, vo) = (
            step.tensor(&src_a),
            step.tensor(&src_b),
            step.tensor(&src_c),
            step.tensor(&out),
        );
        let mut arm0 = |s: &mut Step| s.copy(va, vo);
        let mut arm1 = |s: &mut Step| s.copy(vb, vo);
        let mut arm2 = |s: &mut Step| s.copy(vc, vo);
        step.switch(sel, &mut [&mut arm0, &mut arm1, &mut arm2]).unwrap();
        let mut graph = gpu.compile(&mut stream, step).unwrap();
        assert_eq!(graph.plan().plan.waits, vec![vec![], vec![0]], "switch must wait on Action::Test");
        for (idx_buf, expected) in [
            (&zero_u32, [11u32, 12]),
            (&one_u32, [21, 22]),
            (&two_u32, [31, 32]),
            (&oob_u32, [31, 32]),
        ] {
            stream.replay_with(&mut graph, &[idx_buf], None).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(out.to_host::<u32>(&mut stream).unwrap(), expected);
        }
        let lines = driver.journal().to_vec();
        assert!(lines.iter().any(|l| l == "switch 0"));
        assert!(lines.iter().any(|l| l == "switch 2"));
    }

    // 4. `Step::alternatives` wrapping legacy `repeat_while` arms (matching `rime-pjrt-cuda`)
    //    upgrades automatically to `CU_GRAPH_COND_TYPE_IF` and prunes the redundant in-body
    //    trailing `rime_test` kernel (`2` tests total for 2 arms, NOT `3`).
    {
        let mut step = Step::new();
        let f0 = step.argument(BufferDType::U32, &[1]).unwrap();
        let f1 = step.argument(BufferDType::U32, &[1]).unwrap();
        let (va, vb, vo) = (step.tensor(&src_a), step.tensor(&src_b), step.tensor(&out));
        let ws = step.workspace(BufferDType::U32, &[2]).unwrap();
        // SAFETY: exactly one of `f0`, `f1` is 1 on each replay.
        unsafe {
            step.alternatives(|s| {
                s.repeat_while(f0, |arm| arm.copy(va, ws))?;
                s.repeat_while(f1, |arm| arm.copy(vb, ws))
            })
        }
        .unwrap();
        step.copy(ws, vo).unwrap();
        let mut graph = gpu.compile(&mut stream, step).unwrap();
        driver.journal();
        let before = driver.launches().len();
        stream.replay_with(&mut graph, &[&one_u32, &zero_u32], None).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(out.to_host::<u32>(&mut stream).unwrap(), [11, 12]);
        let tests_run = driver.launches()[before..]
            .iter()
            .filter(|l| l.symbol == "rime_test")
            .count();
        assert_eq!(tests_run, 2, "2-arm alternatives must run exactly 2 rime_test kernels (no trailing re-test)");
        stream.replay_with(&mut graph, &[&zero_u32, &one_u32], None).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(out.to_host::<u32>(&mut stream).unwrap(), [21, 22]);
    }

    drop((out, oob_u32, two_u32, one_u32, zero_u32, src_c, src_b, src_a, stream, gpu));
    driver.assert_no_misuse();
}

#[test]
fn post_placement_graph_pruning_eliminates_redundant_fills_identity_copies_and_dead_writes() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();

    let src = gpu.from_host(&mut stream, BufferDType::U8, &[64], &[0x5au8; 64]).unwrap();
    let dst = gpu.from_host(&mut stream, BufferDType::U8, &[64], &[0x11u8; 64]).unwrap();
    let zero_out = gpu.from_host(&mut stream, BufferDType::U8, &[64], &[0x22u8; 64]).unwrap();

    let mut step = Step::new();
    let (vs, vd, vz) = (step.tensor(&src), step.tensor(&dst), step.tensor(&zero_out));
    let dead_ws = step.workspace(BufferDType::U8, &[64]).unwrap();
    // 1. Dead overwritten private workspace fill before full copy overwrite -> pruned (0 memsets).
    step.zero(dead_ws).unwrap();
    step.copy(vs, dead_ws).unwrap();
    step.copy(dead_ws, vd).unwrap();
    // 2. Identity copy (`vd -> vd` via equal-offset view) -> pruned (0 copies).
    let vd_alias = step.within(vd, 0, BufferDType::U8, &[64]).unwrap();
    step.copy(vd, vd_alias).unwrap();
    // 3. Consecutive identical fills on `vz` -> second pruned (1 memset total, not 2).
    step.zero(vz).unwrap();
    step.zero(vz).unwrap();

    let mut graph = gpu.compile(&mut stream, step).unwrap();
    driver.journal();
    let start_idx = driver.journal().len();
    stream.replay(&mut graph).unwrap();
    stream.synchronize().unwrap();

    assert_eq!(dst.to_host::<u8>(&mut stream).unwrap(), [0x5au8; 64]);
    assert_eq!(zero_out.to_host::<u8>(&mut stream).unwrap(), [0u8; 64]);
    let replay_lines = &driver.journal()[start_idx..];
    let memset_count = replay_lines.iter().filter(|l| l.starts_with("memset ")).count();
    let copy_count = replay_lines.iter().filter(|l| l.starts_with("copy ")).count();
    assert_eq!(memset_count, 1, "expected 1 memset after pruning dead + duplicate fills, got {replay_lines:?}");
    assert_eq!(copy_count, 2, "expected 2 copies after pruning identity copy, got {replay_lines:?}");

    // 4. Negative safety check: when an intervening copy writes `vz` between two `zero(vz)` calls,
    //    the second `zero(vz)` MUST NOT be pruned!
    let mut step2 = Step::new();
    let (vs2, vz2) = (step2.tensor(&src), step2.tensor(&zero_out));
    step2.zero(vz2).unwrap();
    step2.copy(vs2, vz2).unwrap();
    step2.zero(vz2).unwrap();
    let mut graph2 = gpu.compile(&mut stream, step2).unwrap();
    let start2 = driver.journal().len();
    stream.replay(&mut graph2).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(zero_out.to_host::<u8>(&mut stream).unwrap(), [0u8; 64]);
    let memsets2 = driver.journal()[start2..].iter().filter(|l| l.starts_with("memset ")).count();
    assert_eq!(memsets2, 2, "intervening write must prevent pruning second zero");

    // Assembly is initialized by both views together. The kernel on the
    // upper half must leave the lower half's zero fill in the graph.
    let norm = load(&gpu, &rmsnorm(TARGET, ReductionIoDType::F32, 64));
    let x = gpu.zeros(&mut stream, BufferDType::F32, &[2, 64]).unwrap();
    let out = gpu.zeros(&mut stream, BufferDType::F32, &[4, 64]).unwrap();
    let mut assemble = Step::new();
    let (x_slot, result) = (assemble.tensor(&x), assemble.tensor(&out));
    let bank = assemble.workspace(BufferDType::F32, &[4, 64]).unwrap();
    let low = assemble.within(bank, 0, BufferDType::F32, &[2, 64]).unwrap();
    let high = assemble.within(bank, 512, BufferDType::F32, &[2, 64]).unwrap();
    let stats = assemble.workspace(BufferDType::F32, &[2]).unwrap();
    // SAFETY: two disjoint complete writes cover bank before the copy.
    unsafe { assemble.begin_assembling(&[(bank, 1)]) }.unwrap();
    assemble.zero(low).unwrap();
    assemble.launch(&norm, &[x_slot], &[high, stats], &[EPS]).unwrap();
    assemble.copy(bank, result).unwrap();
    let mut g = gpu.compile(&mut stream, assemble).unwrap();
    let start = driver.journal().len();
    stream.replay(&mut g).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(out.to_host::<f32>(&mut stream).unwrap()[..128], [0.; 128]);
    assert_eq!(driver.journal()[start..].iter().filter(|l| l.starts_with("memset ")).count(), 1);
    drop((g, norm, x, out));

    // 5. Partial overlapping copy (`[0..2*ALIGN] -> [ALIGN..3*ALIGN]`) is NOT an identity copy
    //    and MUST still be refused at compile/bind time.
    let align = rime_graph::ALIGN;
    let overlap_buf = gpu.zeros(&mut stream, BufferDType::U8, &[3 * align]).unwrap();
    let mut bad_overlap = Step::new();
    let v_bad = bad_overlap.tensor(&overlap_buf);
    let lo = bad_overlap.within(v_bad, 0, BufferDType::U8, &[2 * align]).unwrap();
    let hi = bad_overlap.within(v_bad, align, BufferDType::U8, &[2 * align]).unwrap();
    bad_overlap.copy(lo, hi).unwrap();
    assert!(matches!(gpu.compile(&mut stream, bad_overlap), Err(RuntimeError::Buffers(_))));

    drop((overlap_buf, graph2, graph, zero_out, dst, src, stream, gpu));
    driver.assert_no_misuse();
}

/// `Step::switch_exhaustive` treats a workspace tensor definitely written by every arm as
/// initialized after the switch node (`rime_graph::check` passes without a pre-zero fill),
/// shares one workspace envelope across mutually exclusive arms, and runs the selected arm.
#[test]
fn switch_exhaustive_initializes_workspace_output_across_arms() {
    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let mut stream = gpu.stream().unwrap();

    let sel = gpu.zeros(&mut stream, BufferDType::U32, &[1]).unwrap();
    let a0 = gpu.from_host(&mut stream, BufferDType::U32, &[2], &[11u32, 12]).unwrap();
    let a1 = gpu.from_host(&mut stream, BufferDType::U32, &[2], &[21u32, 22]).unwrap();
    let a2 = gpu.from_host(&mut stream, BufferDType::U32, &[2], &[31u32, 32]).unwrap();
    let out = gpu.zeros(&mut stream, BufferDType::U32, &[2]).unwrap();

    let mut step = Step::new();
    let [vs, v0, v1, v2, vo] = [&sel, &a0, &a1, &a2, &out].map(|t| step.tensor(t));
    // Uninitialized workspace tensor: only valid to copy to `vo` after `switch_exhaustive`
    // because all three arms definitely write all of `ws_res`.
    let ws_res = step.workspace(BufferDType::U32, &[2]).unwrap();
    let mut arm0 = |s: &mut Step| {
        let tmp = s.workspace(BufferDType::U32, &[2])?;
        s.copy(v0, tmp)?;
        s.copy(tmp, ws_res)
    };
    let mut arm1 = |s: &mut Step| {
        let tmp = s.workspace(BufferDType::U32, &[2])?;
        s.copy(v1, tmp)?;
        s.copy(tmp, ws_res)
    };
    let mut arm2 = |s: &mut Step| {
        let tmp = s.workspace(BufferDType::U32, &[2])?;
        s.copy(v2, tmp)?;
        s.copy(tmp, ws_res)
    };
    // SAFETY: test only replays `sel` with values in `0..3`.
    unsafe { step.switch_exhaustive(vs, &mut [&mut arm0, &mut arm1, &mut arm2]).unwrap() };
    step.copy(ws_res, vo).unwrap();
    let mut graph = gpu.compile(&mut stream, step).unwrap();

    for (idx, want) in [(0u32, [11u32, 12]), (1, [21, 22]), (2, [31, 32])] {
        let src_sel = gpu.from_host(&mut stream, BufferDType::U32, &[1], &[idx]).unwrap();
        let mut set = Step::new();
        let (vf, vt) = (set.tensor(&src_sel), set.tensor(&sel));
        set.copy(vf, vt).unwrap();
        let mut set_graph = gpu.compile(&mut stream, set).unwrap();
        stream.replay(&mut set_graph).unwrap();
        stream.replay(&mut graph).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(out.to_host::<u32>(&mut stream).unwrap(), want, "switch_exhaustive idx={idx}");
    }
    drop((graph, out, a2, a1, a0, sel, stream, gpu));
    driver.assert_no_misuse();
}

#[test]
fn captured_external_call_embeds_into_monolithic_graph_and_conditional() {
    use cuda_core::{IntoResult, sys};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct OwnedResource(Arc<AtomicBool>);
    impl Drop for OwnedResource {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    gpu.share_workspace().unwrap();
    let mut stream = gpu.stream().unwrap();

    // 1. Standalone pure-GPU `captured_external_call` captures once into a non-empty child graph
    //    inside a single monolithic `CUgraphExec` (`has_host_work() == false`), retains callback-
    //    owned resources through graph destruction, and replays on varying inputs purely on GPU.
    let src = gpu.from_host(&mut stream, BufferDType::U8, &[16], &[0x33u8; 16]).unwrap();
    let dst = gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
    let capture_calls = Arc::new(AtomicUsize::new(0));
    let resource_dropped = Arc::new(AtomicBool::new(false));
    let calls_cb = Arc::clone(&capture_calls);
    let owned = OwnedResource(Arc::clone(&resource_dropped));
    let mut step = Step::new();
    let v_src = step.tensor(&src);
    let v_mid = step.workspace(BufferDType::U8, &[16]).unwrap();
    let v_dst = step.tensor(&dst);
    step.captured_external_call(
        &[Some(v_src)],
        &[Some(v_mid)],
        &[],
        Arc::new(move |ctx| {
            let _keep = &owned;
            calls_cb.fetch_add(1, Ordering::SeqCst);
            let s = ctx.inputs[0].expect("src ptr");
            let m = ctx.outputs[0].expect("mid ptr");
            // SAFETY: pointers are live 16-byte device allocations bound to `ctx.stream`.
            unsafe { sys::cuMemcpyDtoDAsync_v2(m, s, 16, ctx.stream) }.result()?;
            Ok(())
        }),
    )
    .unwrap();
    step.copy(v_mid, v_dst).unwrap();
    assert!(!step.has_host_work(), "captured external call must keep step monolithic without host work");
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    assert_eq!(capture_calls.load(Ordering::SeqCst), 1, "callback runs once during graph capture");
    assert!(
        !resource_dropped.load(Ordering::SeqCst),
        "captured callback resources must stay alive while Graph is live"
    );
    assert_eq!(
        dst.to_host::<u8>(&mut stream).unwrap(),
        [0u8; 16],
        "compile-time stream capture must record, not execute, the copy"
    );

    for byte in [0x33u8, 0x77u8] {
        let next_src = gpu.from_host(&mut stream, BufferDType::U8, &[16], &[byte; 16]).unwrap();
        let mut load = Step::new();
        let (vf, vt, vd) = (load.tensor(&next_src), load.tensor(&src), load.tensor(&dst));
        load.copy(vf, vt).unwrap();
        load.zero(vd).unwrap();
        let mut load_graph = gpu.compile(&mut stream, load).unwrap();
        stream.replay(&mut load_graph).unwrap();
        stream.replay(&mut graph).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(dst.to_host::<u8>(&mut stream).unwrap(), [byte; 16]);
    }
    assert_eq!(capture_calls.load(Ordering::SeqCst), 1, "replays execute child graph on GPU without calling host");
    assert!(
        !resource_dropped.load(Ordering::SeqCst),
        "captured callback resources must remain live through all replays"
    );

    // 2. `captured_external_call` inside both arms of native `Step::if_else` remains `Control::Device`
    //    (single monolithic `CUgraphExec` with `CU_GRAPH_COND_TYPE_IF`, zero host callback on replay).
    let flag = gpu.zeros(&mut stream, BufferDType::U32, &[1]).unwrap();
    let cond_out = gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
    let arm0_calls = Arc::new(AtomicUsize::new(0));
    let arm1_calls = Arc::new(AtomicUsize::new(0));
    let mut cstep = Step::new();
    let v_flag = cstep.tensor(&flag);
    let v_out = cstep.tensor(&cond_out);
    let mk_fill = |byte: u8, counter: Arc<AtomicUsize>| -> rime_runtime::ExternalCall {
        Arc::new(move |ctx| {
            counter.fetch_add(1, Ordering::SeqCst);
            let ptr = ctx.outputs[0].expect("out ptr");
            // SAFETY: `ptr` is a live 16-byte device allocation on `ctx.stream`.
            unsafe { sys::cuMemsetD8Async(ptr, byte, 16, ctx.stream) }.result()?;
            Ok(())
        })
    };
    let cb0 = mk_fill(0x5A, Arc::clone(&arm0_calls));
    let cb1 = mk_fill(0xA5, Arc::clone(&arm1_calls));
    cstep
        .if_else(
            v_flag,
            |s| s.captured_external_call(&[], &[Some(v_out)], &[], cb0),
            |s| s.captured_external_call(&[], &[Some(v_out)], &[], cb1),
        )
        .unwrap();
    assert!(!cstep.has_host_work(), "if_else with captured externals must have no host work");
    let mut cgraph = gpu.compile(&mut stream, cstep).unwrap();
    assert_eq!((arm0_calls.load(Ordering::SeqCst), arm1_calls.load(Ordering::SeqCst)), (1, 1));
    assert_eq!(
        cond_out.to_host::<u8>(&mut stream).unwrap(),
        [0u8; 16],
        "compile-time capture of if_else arms must not execute either arm"
    );
    for (sel_word, want) in [(1u32, [0x5Au8; 16]), (0u32, [0xA5u8; 16]), (1u32, [0x5Au8; 16])] {
        let src_flag = gpu.from_host(&mut stream, BufferDType::U32, &[1], &[sel_word]).unwrap();
        let mut set = Step::new();
        let (vf, vt) = (set.tensor(&src_flag), set.tensor(&flag));
        set.copy(vf, vt).unwrap();
        let mut set_graph = gpu.compile(&mut stream, set).unwrap();
        stream.replay(&mut set_graph).unwrap();
        stream.replay(&mut cgraph).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(cond_out.to_host::<u8>(&mut stream).unwrap(), want);
    }
    assert_eq!(
        (arm0_calls.load(Ordering::SeqCst), arm1_calls.load(Ordering::SeqCst)),
        (1, 1),
        "conditional replays must dispatch captured child graphs on device without re-invoking callbacks"
    );

    // 3. Argument-bound `captured_external_call` inside dynamic control (`if_nonzero`): defers
    //    capture until first replay, resolves pure-GPU captures to `Control::Device`
    //    (`!waits_for_host()`), updates in place on argument relocation, and rebuilds cleanly to
    //    `Control::Host` (`waits_for_host() == true`) if a relocated capture begins recording an
    //    external CUDA event (`calls_host: false -> true`).
    {
        let ev_flip = gpu.context().new_event_with_flags(None).unwrap();
        let dyn_calls = Arc::new(AtomicUsize::new(0));
        let emit_host_event = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let dyn_calls_cb = Arc::clone(&dyn_calls);
        let emit_host_cb = Arc::clone(&emit_host_event);
        let mut dyn_step = Step::new();
        let flag_arg = dyn_step.argument(BufferDType::U32, &[1]).unwrap();
        let in_arg = dyn_step.argument(BufferDType::U8, &[16]).unwrap();
        let out_arg = dyn_step.argument(BufferDType::U8, &[16]).unwrap();
        let cb: rime_runtime::ExternalCall = Arc::new(move |ctx| {
            dyn_calls_cb.fetch_add(1, Ordering::SeqCst);
            let src = ctx.inputs[0].expect("in arg ptr");
            let dst = ctx.outputs[0].expect("out arg ptr");
            if emit_host_cb.load(Ordering::SeqCst) {
                // SAFETY: `ev_flip` outlives the graph and `ctx.stream` is capturing.
                let err = unsafe {
                    sys::cuEventRecordWithFlags(
                        ev_flip.cu_event(),
                        ctx.stream,
                        sys::CUevent_record_flags_enum_CU_EVENT_RECORD_EXTERNAL,
                    )
                };
                assert_eq!(err, sys::cudaError_enum_CUDA_SUCCESS);
            }
            // SAFETY: valid 16-byte device buffers on `ctx.stream`.
            let err = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, 16, ctx.stream) };
            assert_eq!(err, sys::cudaError_enum_CUDA_SUCCESS);
            Ok(())
        });
        dyn_step
            .if_nonzero(flag_arg, |s| s.captured_external_call(&[Some(in_arg)], &[Some(out_arg)], &[], cb))
            .unwrap();
        let mut dyn_graph = gpu.compile(&mut stream, dyn_step).unwrap();
        assert_eq!(dyn_calls.load(Ordering::SeqCst), 0, "argument-bound dynamic capture must defer until replay");
        let f1 = gpu.from_host(&mut stream, BufferDType::U32, &[1], &[1u32]).unwrap();
        let b1 = gpu.from_host(&mut stream, BufferDType::U8, &[16], &[0x31u8; 16]).unwrap();
        let b2 = gpu.from_host(&mut stream, BufferDType::U8, &[16], &[0x42u8; 16]).unwrap();
        let b3 = gpu.from_host(&mut stream, BufferDType::U8, &[16], &[0x53u8; 16]).unwrap();
        let out_t = gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
        stream.replay_with(&mut dyn_graph, &[&f1, &b1, &out_t], None).unwrap();
        stream.synchronize().unwrap();
        assert!(!dyn_graph.waits_for_host(), "pure-GPU argument-bound capture inside if_nonzero resolves to Control::Device");
        assert_eq!(out_t.to_host::<u8>(&mut stream).unwrap(), [0x31u8; 16]);
        assert_eq!(dyn_calls.load(Ordering::SeqCst), 1);
        stream.replay_with(&mut dyn_graph, &[&f1, &b1, &out_t], None).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(dyn_calls.load(Ordering::SeqCst), 1, "unchanged argument pointers must not re-capture");
        stream.replay_with(&mut dyn_graph, &[&f1, &b2, &out_t], None).unwrap();
        stream.synchronize().unwrap();
        assert!(!dyn_graph.waits_for_host(), "in-place child graph update keeps Control::Device");
        assert_eq!(out_t.to_host::<u8>(&mut stream).unwrap(), [0x42u8; 16]);
        assert_eq!(dyn_calls.load(Ordering::SeqCst), 2);
        emit_host_event.store(true, Ordering::SeqCst);
        stream.replay_with(&mut dyn_graph, &[&f1, &b3, &out_t], None).unwrap();
        stream.synchronize().unwrap();
        assert!(dyn_graph.waits_for_host(), "calls_host flip on relocation must rebuild conditional to Control::Host");
        assert_eq!(out_t.to_host::<u8>(&mut stream).unwrap(), [0x53u8; 16]);
        assert_eq!(dyn_calls.load(Ordering::SeqCst), 3);
    }

    // 4. Captured external call recording an external CUDA event inside `if_else` promotes to
    //    `Control::Host` (`waits_for_host() == true`) and must own exclusive private workspace
    //    even with `gpu.share_workspace()` enabled, so concurrent `Stream::replay_hosted`
    //    invocations on the same GPU never overwrite each other's intermediates (while straight-line
    //    captured externals still share the GPU VMM workspace).
    let mut make_straight = |ws_addr: Arc<std::sync::atomic::AtomicU64>| {
        let mut s = Step::new();
        let a_in = s.argument(BufferDType::U8, &[16]).unwrap();
        let ws = s.workspace(BufferDType::U8, &[16]).unwrap();
        s.copy(a_in, ws).unwrap();
        let cb: rime_runtime::ExternalCall = Arc::new(move |ctx| {
            ws_addr.store(ctx.inputs[0].expect("ws ptr"), Ordering::SeqCst);
            Ok(())
        });
        s.captured_external_call(&[Some(ws)], &[], &[], cb).unwrap();
        gpu.compile(&mut stream, s).unwrap()
    };
    let ws_s1 = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let ws_s2 = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let straight_1 = make_straight(Arc::clone(&ws_s1));
    let straight_2 = make_straight(Arc::clone(&ws_s2));
    assert!(!straight_1.waits_for_host() && !straight_2.waits_for_host());
    assert_eq!(
        ws_s1.load(Ordering::SeqCst),
        ws_s2.load(Ordering::SeqCst),
        "straight-line captured externals must continue sharing the GPU VMM workspace"
    );

    let mut make_hosted_cond = |ws_addr: Arc<std::sync::atomic::AtomicU64>| {
        let mut s = Step::new();
        let a_flag = s.argument(BufferDType::U32, &[1]).unwrap();
        let a_in = s.argument(BufferDType::U8, &[16]).unwrap();
        let a_out = s.argument(BufferDType::U8, &[16]).unwrap();
        let ws = s.workspace(BufferDType::U8, &[16]).unwrap();
        let ws_out = s.workspace(BufferDType::U8, &[16]).unwrap();
        s.copy(a_in, ws).unwrap();
        let ev = gpu.context().new_event_with_flags(None).unwrap();
        let cb: rime_runtime::ExternalCall = Arc::new(move |ctx| {
            let in_ptr = ctx.inputs[0].expect("ws in ptr");
            let out_ptr = ctx.outputs[0].expect("ws out ptr");
            ws_addr.store(in_ptr, Ordering::SeqCst);
            // SAFETY: `ev` is a live CUDA event retained inside this closure through graph drop,
            // and `ctx.stream` is the active capture stream with `CU_EVENT_RECORD_EXTERNAL`.
            let err = unsafe {
                sys::cuEventRecordWithFlags(
                    ev.cu_event(),
                    ctx.stream,
                    sys::CUevent_record_flags_enum_CU_EVENT_RECORD_EXTERNAL,
                )
            };
            assert_eq!(err, sys::cudaError_enum_CUDA_SUCCESS);
            // SAFETY: `in_ptr` and `out_ptr` are valid 16-byte device workspace pointers for `ctx.stream`.
            let err = unsafe { sys::cuMemcpyDtoDAsync_v2(out_ptr, in_ptr, 16, ctx.stream) };
            assert_eq!(err, sys::cudaError_enum_CUDA_SUCCESS);
            Ok(())
        });
        s.if_else(
            a_flag,
            |arm| arm.captured_external_call(&[Some(ws)], &[Some(ws_out)], &[], cb),
            |arm| arm.copy(ws, ws_out),
        )
        .unwrap();
        s.copy(ws_out, a_out).unwrap();
        gpu.compile(&mut stream, s).unwrap()
    };
    let ws_a = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let ws_b = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let mut hosted_a = make_hosted_cond(Arc::clone(&ws_a));
    let mut hosted_b = make_hosted_cond(Arc::clone(&ws_b));
    assert!(hosted_a.waits_for_host() && hosted_b.waits_for_host());
    assert_ne!(
        ws_a.load(Ordering::SeqCst),
        ws_b.load(Ordering::SeqCst),
        "potential-cut conditional graphs must own disjoint private workspaces"
    );
    let queue_a = std::sync::Mutex::new(gpu.stream().unwrap());
    let queue_b = std::sync::Mutex::new(gpu.stream().unwrap());
    let flag_one = gpu.from_host(&mut stream, BufferDType::U32, &[1], &[1u32]).unwrap();
    let in_a = gpu.from_host(&mut stream, BufferDType::U8, &[16], &[0xAAu8; 16]).unwrap();
    let in_b = gpu.from_host(&mut stream, BufferDType::U8, &[16], &[0x55u8; 16]).unwrap();
    let out_a = gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
    let out_b = gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
    stream.synchronize().unwrap();
    std::thread::scope(|scope| {
        let ha = scope.spawn(|| {
            // SAFETY: `hosted_a`, `in_a`, and `out_a` are exclusively owned by this thread and
            // `flag_one` is read-only across both concurrent replays.
            let mut s = unsafe {
                rime_runtime::Stream::replay_hosted(&queue_a, &mut hosted_a, &[&flag_one, &in_a, &out_a], None, None)
                    .unwrap()
            };
            s.synchronize().unwrap();
        });
        let hb = scope.spawn(|| {
            // SAFETY: `hosted_b`, `in_b`, and `out_b` are exclusively owned by this thread and
            // `flag_one` is read-only across both concurrent replays.
            let mut s = unsafe {
                rime_runtime::Stream::replay_hosted(&queue_b, &mut hosted_b, &[&flag_one, &in_b, &out_b], None, None)
                    .unwrap()
            };
            s.synchronize().unwrap();
        });
        ha.join().unwrap();
        hb.join().unwrap();
    });
    assert_eq!(out_a.to_host::<u8>(&mut stream).unwrap(), [0xAAu8; 16]);
    assert_eq!(out_b.to_host::<u8>(&mut stream).unwrap(), [0x55u8; 16]);

    drop(graph);
    assert!(
        resource_dropped.load(Ordering::SeqCst),
        "captured callback resources must drop once Graph is destroyed"
    );
    drop((straight_1, straight_2, hosted_a, hosted_b, queue_a, queue_b, flag_one, in_a, in_b, out_a, out_b));
    drop((cgraph, cond_out, flag, dst, src, stream, gpu));
    driver.assert_no_misuse();
}

/// Argument-bound `captured_external_call` defers initial capture until first replay, preserves a
/// rebindable slot across empty->non-empty child-graph topology transitions (rebuilding cleanly on
/// `CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE` while propagating genuine driver errors), retains sibling
/// in-place updates across subsequent rebuilds, guards against cross-stream scratch overlap, and
/// deduplicates unrolled counted-loop turns to one callback capture per relocation.
#[test]
fn argument_bound_captured_external_rebinds_rebuilds_and_deduplicates_counted_loops() {
    use cuda_core::IntoResult;
    use std::sync::atomic::AtomicUsize;

    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut stream, stream_handle) = driver.stream(&gpu);
    let mut other_stream = gpu.stream().unwrap();

    // 1. Empty initial capture (equal read-only arguments, zero workspace) -> non-empty relocated
    //    capture triggers `CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE` topology rebuild, executes the
    //    relocated copy, and still enforces the fixed writable guard lease against cross-stream
    //    overlap while a prior launch is in flight.
    let a1 = gpu.from_host(&mut stream, BufferDType::U8, &[16], &[0x11u8; 16]).unwrap();
    let a2 = gpu.from_host(&mut stream, BufferDType::U8, &[16], &[0x22u8; 16]).unwrap();
    let sink = gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
    let sink_ptr = address(&sink);
    let empty_calls = Arc::new(AtomicUsize::new(0));
    let empty_calls_cb = Arc::clone(&empty_calls);
    let mut step = Step::new();
    let arg0 = step.argument(BufferDType::U8, &[16]).unwrap();
    let arg1 = step.argument(BufferDType::U8, &[16]).unwrap();
    step.captured_external_call(
        &[Some(arg0), Some(arg1)],
        &[],
        &[],
        Arc::new(move |ctx| {
            empty_calls_cb.fetch_add(1, Ordering::SeqCst);
            let p0 = ctx.inputs[0].expect("arg0");
            let p1 = ctx.inputs[1].expect("arg1");
            if p0 != p1 {
                // SAFETY: `p1` and `sink_ptr` are live 16-byte device buffers on `ctx.stream`.
                unsafe { sys::cuMemcpyDtoDAsync_v2(sink_ptr, p1, 16, ctx.stream) }.result()?;
            }
            Ok(())
        }),
    )
    .unwrap();
    let before_compile_allocs = driver.journal().len();
    let mut graph = gpu.compile(&mut stream, step).unwrap();
    assert!(
        !driver.journal()[before_compile_allocs..]
            .iter()
            .any(|line| line.starts_with("allocate ")),
        "read-only captured external graph must use zero-allocation Network turn lock, not dummy GPU memory"
    );
    assert_eq!(empty_calls.load(Ordering::SeqCst), 0, "argument-bound capture must defer until replay");

    // First replay: `a1 == a1` captures an empty child graph and retains a rebindable slot.
    stream.replay_with(&mut graph, &[&a1, &a1], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(empty_calls.load(Ordering::SeqCst), 1);
    assert_eq!(sink.to_host::<u8>(&mut stream).unwrap(), [0u8; 16]);

    // Second replay: `a1 != a2` changes topology from 0 nodes to 1 copy node -> safe rebuild.
    stream.replay_with(&mut graph, &[&a1, &a2], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(empty_calls.load(Ordering::SeqCst), 2);
    assert_eq!(sink.to_host::<u8>(&mut stream).unwrap(), [0x22u8; 16]);

    // Cross-stream overlap check while a launch on `stream` is held: even though both arguments
    // are read-only and workspace is 0, the fixed guard buffer rejects concurrent overlap on
    // `other_stream` so callback-owned scratch cannot race across streams.
    driver.hold(stream_handle);
    stream.replay_with(&mut graph, &[&a1, &a2], None).unwrap();
    assert_driver_error(
        other_stream.replay_with(&mut graph, &[&a1, &a2], None),
        sys::cudaError_enum_CUDA_ERROR_NOT_READY,
    );
    driver.finish(stream_handle);
    stream.synchronize().unwrap();
    assert_eq!(empty_calls.load(Ordering::SeqCst), 2, "unchanged addresses must not recapture");

    // 2. Two argument-bound captured externals with a trailing non-child `Patch::Memory` node:
    //    (a) failing a non-child update (`stand_in_refuse_node_updates`) after `ext0` is dirty
    //        must NOT leave `ext0` stale across a same-bind retry + sibling topology rebuild;
    //    (b) genuine non-topology child update failure (`stand_in_refuse_child_updates`) must
    //        propagate directly without rebuilding.
    let x1 = gpu.from_host(&mut stream, BufferDType::U8, &[16], &[0x31u8; 16]).unwrap();
    let x2 = gpu.from_host(&mut stream, BufferDType::U8, &[16], &[0x32u8; 16]).unwrap();
    let y1 = gpu.from_host(&mut stream, BufferDType::U8, &[16], &[0x41u8; 16]).unwrap();
    let y2 = gpu.from_host(&mut stream, BufferDType::U8, &[16], &[0x42u8; 16]).unwrap();
    let out_x = gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
    let copy_x = gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
    let out_y = gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
    let y2_addr = address(&y2);
    let mut step2 = Step::new();
    let vx = step2.argument(BufferDType::U8, &[16]).unwrap();
    let vy = step2.argument(BufferDType::U8, &[16]).unwrap();
    let vox = step2.tensor(&out_x);
    let vcx = step2.tensor(&copy_x);
    let voy = step2.tensor(&out_y);
    step2
        .captured_external_call(
            &[Some(vx)],
            &[Some(vox)],
            &[],
            Arc::new(|ctx| {
                let src = ctx.inputs[0].expect("x");
                let dst = ctx.outputs[0].expect("ox");
                // SAFETY: live 16-byte device buffers on `ctx.stream`.
                unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, 16, ctx.stream) }.result()?;
                Ok(())
            }),
        )
        .unwrap();
    // Non-child `Patch::Memory` node after `ext0` using the same moved argument `vx`.
    step2.copy(vx, vcx).unwrap();
    step2
        .captured_external_call(
            &[Some(vy)],
            &[Some(voy)],
            &[],
            Arc::new(move |ctx| {
                let src = ctx.inputs[0].expect("y");
                let dst = ctx.outputs[0].expect("oy");
                // SAFETY: live 16-byte device buffers on `ctx.stream`.
                unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, 16, ctx.stream) }.result()?;
                if src == y2_addr {
                    // Add a second copy node to trigger topology rebuild.
                    // SAFETY: live 16-byte device buffers on `ctx.stream`.
                    unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, 16, ctx.stream) }.result()?;
                }
                Ok(())
            }),
        )
        .unwrap();
    let mut graph2 = gpu.compile(&mut stream, step2).unwrap();
    stream.replay_with(&mut graph2, &[&x1, &y1], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(out_x.to_host::<u8>(&mut stream).unwrap(), [0x31u8; 16]);
    assert_eq!(copy_x.to_host::<u8>(&mut stream).unwrap(), [0x31u8; 16]);
    assert_eq!(out_y.to_host::<u8>(&mut stream).unwrap(), [0x41u8; 16]);

    // (a) Mixed patch error: `ext0` moved (`x1 -> x2`), non-child `Patch::Memory` fails with OOM,
    //     followed by same-bind retry `(x2, y1)` and then sibling topology change `(x2, y2)`.
    driver.refuse(b"stand_in_refuse_node_updates", true);
    let mixed_oom = stream.replay_with(&mut graph2, &[&x2, &y1], None);
    driver.refuse(b"stand_in_refuse_node_updates", false);
    assert_driver_error(mixed_oom, sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY);

    // (b) Genuine non-topology child update failure also propagates directly.
    driver.refuse(b"stand_in_refuse_child_updates", true);
    let child_oom = stream.replay_with(&mut graph2, &[&x2, &y1], None);
    driver.refuse(b"stand_in_refuse_child_updates", false);
    assert_driver_error(child_oom, sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY);

    // Same-bind retry `(x2, y1)` must update both `ext0` and `Prepared::captured_externals[0]`,
    // then sibling topology change `(x2, y2)` rebuilds and MUST preserve `ext0`'s `x2` capture.
    stream.replay_with(&mut graph2, &[&x2, &y1], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(out_x.to_host::<u8>(&mut stream).unwrap(), [0x32u8; 16]);
    assert_eq!(copy_x.to_host::<u8>(&mut stream).unwrap(), [0x32u8; 16]);
    stream.replay_with(&mut graph2, &[&x2, &y2], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(
        out_x.to_host::<u8>(&mut stream).unwrap(),
        [0x32u8; 16],
        "ext0 capture must not revert to stale x1 after mixed patch error + same-bind retry + sibling rebuild"
    );
    assert_eq!(copy_x.to_host::<u8>(&mut stream).unwrap(), [0x32u8; 16]);
    assert_eq!(out_y.to_host::<u8>(&mut stream).unwrap(), [0x42u8; 16]);

    // (c) Unchanged 2-node child topology receiving `CUDA_ERROR_INVALID_VALUE` for an unrelated
    //     reason must NOT guess topology mismatch or rebuild — it must propagate directly.
    let y3 = gpu.from_host(&mut stream, BufferDType::U8, &[16], &[0x43u8; 16]).unwrap();
    let mut step_two = Step::new();
    let v_in2 = step_two.argument(BufferDType::U8, &[16]).unwrap();
    let v_out2 = step_two.tensor(&out_y);
    step_two
        .captured_external_call(
            &[Some(v_in2)],
            &[Some(v_out2)],
            &[],
            Arc::new(|ctx| {
                let src = ctx.inputs[0].expect("in2");
                let dst = ctx.outputs[0].expect("out2");
                // SAFETY: live 16-byte device buffers on `ctx.stream`.
                unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, 16, ctx.stream) }.result()?;
                // SAFETY: live 16-byte device buffers on `ctx.stream`.
                unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, 16, ctx.stream) }.result()?;
                Ok(())
            }),
        )
        .unwrap();
    let mut graph_two = gpu.compile(&mut stream, step_two).unwrap();
    stream.replay_with(&mut graph_two, &[&y2], None).unwrap();
    stream.synchronize().unwrap();
    driver.refuse(b"stand_in_refuse_child_updates_invalid", true);
    let unrelated_invalid = stream.replay_with(&mut graph_two, &[&y3], None);
    driver.refuse(b"stand_in_refuse_child_updates_invalid", false);
    assert_driver_error(unrelated_invalid, sys::cudaError_enum_CUDA_ERROR_INVALID_VALUE);
    stream.replay_with(&mut graph_two, &[&y3], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(out_y.to_host::<u8>(&mut stream).unwrap(), [0x43u8; 16]);
    drop((graph_two, y3));

    // Shared two-function PTX module for counted-loop relocation and CUfunction-mismatch tests.
    const TWO_FUNCS_PTX: &str = "\
        .version 8.0\n\
        .target sm_80\n\
        .address_size 64\n\
        .visible .entry rime_test_fn_a(.param .u64 p) { ret; }\n\
        .visible .entry rime_test_fn_b(.param .u64 p) { ret; }\n";
    struct OwnedFunc {
        _module: Arc<cuda_core::Module>,
        func: cuda_core::Function,
    }
    impl OwnedFunc {
        fn raw(&self) -> sys::CUfunction {
            // SAFETY: `_module` keeps the underlying `CUmodule` alive for `&self`.
            unsafe { self.func.cu_function() }
        }
    }
    // SAFETY: `CUmodule` and its immutable `CUfunction` handles are thread-safe to retain and
    // launch under `Graph`'s serialized execution.
    unsafe impl Send for OwnedFunc {}
    // SAFETY: `OwnedFunc` exposes only read-only immutable `CUfunction` access.
    unsafe impl Sync for OwnedFunc {}
    let two_mod = Arc::new(gpu.context().load_module_from_ptx_src(TWO_FUNCS_PTX).unwrap());
    let fn_a_loop = OwnedFunc { _module: Arc::clone(&two_mod), func: two_mod.load_function("rime_test_fn_a").unwrap() };

    // 3. Counted loop (`repeat(3, ...)`) unrolled via `CU_EVENT_RECORD_EXTERNAL` must share ONE
    //    callback capture per relocation across all 3 unrolled child-graph nodes.
    let loop_calls = Arc::new(AtomicUsize::new(0));
    let loop_calls_cb = Arc::clone(&loop_calls);
    let ev = gpu.context().new_event_with_flags(None).unwrap();
    let loop_out = gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
    let mut step3 = Step::new();
    let v_in = step3.argument(BufferDType::U8, &[16]).unwrap();
    let v_out = step3.tensor(&loop_out);
    step3
        .repeat(3, |body| {
            body.captured_external_call(
                &[Some(v_in)],
                &[Some(v_out)],
                &[],
                Arc::new(move |ctx| {
                    loop_calls_cb.fetch_add(1, Ordering::SeqCst);
                    let mut src = ctx.inputs[0].expect("loop in");
                    let dst = ctx.outputs[0].expect("loop out");
                    // SAFETY: `ev` is retained inside this closure and `ctx.stream` is capturing.
                    let err = unsafe {
                        sys::cuEventRecordWithFlags(
                            ev.cu_event(),
                            ctx.stream,
                            sys::CUevent_record_flags_enum_CU_EVENT_RECORD_EXTERNAL,
                        )
                    };
                    assert_eq!(err, sys::cudaError_enum_CUDA_SUCCESS);
                    let mut params: [*mut c_void; 1] = [(&raw mut src).cast()];
                    // SAFETY: `fn_a_loop` stays live in this closure and `ctx.stream` is capturing.
                    unsafe {
                        sys::cuLaunchKernel(
                            fn_a_loop.raw(), 1, 1, 1, 1, 1, 1, 0, ctx.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                        )
                    }
                    .result()?;
                    // SAFETY: live 16-byte device buffers on `ctx.stream`.
                    unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, 16, ctx.stream) }.result()?;
                    Ok(())
                }),
            )
        })
        .unwrap();
    let mut graph3 = gpu.compile(&mut stream, step3).unwrap();
    stream.replay_with(&mut graph3, &[&x1], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(loop_calls.load(Ordering::SeqCst), 1, "initial bind must capture counted-loop external once");
    assert_eq!(loop_out.to_host::<u8>(&mut stream).unwrap(), [0x31u8; 16]);

    let before_loop_k = driver.launches().len();
    stream.replay_with(&mut graph3, &[&x2], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(
        loop_calls.load(Ordering::SeqCst),
        2,
        "relocation across 3 unrolled loop turns must recapture once, not once per turn"
    );
    assert_eq!(loop_out.to_host::<u8>(&mut stream).unwrap(), [0x32u8; 16]);
    let relocated_ptrs: Vec<Vec<u64>> = driver.launches()[before_loop_k..]
        .iter()
        .filter(|l| l.symbol == "rime_test_fn_a")
        .map(pointers)
        .collect();
    assert_eq!(
        relocated_ptrs,
        vec![vec![address(&x2)]; 3],
        "all 3 unrolled child-graph nodes must execute with the relocated address"
    );

    // 4. Same node count & node type (`KERNEL` -> `KERNEL`) with different `CUfunction` is
    //    detected via `cuGraphKernelNodeGetParams_v2` in `ChildTopology` (with zero eager
    //    launches during stream capture), rebuilds cleanly to launch `rime_test_fn_b`, and
    //    launches `rime_test_fn_b` again on an unchanged third replay with zero recapture.
    let fn_a = OwnedFunc { _module: Arc::clone(&two_mod), func: two_mod.load_function("rime_test_fn_a").unwrap() };
    let fn_b = OwnedFunc { _module: Arc::clone(&two_mod), func: two_mod.load_function("rime_test_fn_b").unwrap() };
    let x2_addr = address(&x2);
    let k_calls = Arc::new(AtomicUsize::new(0));
    let k_calls_cb = Arc::clone(&k_calls);
    let mut step4 = Step::new();
    let v_karg = step4.argument(BufferDType::U8, &[16]).unwrap();
    step4
        .captured_external_call(
            &[Some(v_karg)],
            &[],
            &[],
            Arc::new(move |ctx| {
                k_calls_cb.fetch_add(1, Ordering::SeqCst);
                let mut ptr = ctx.inputs[0].expect("karg");
                let mut params: [*mut c_void; 1] = [(&raw mut ptr).cast()];
                let func = if ptr == x2_addr { fn_b.raw() } else { fn_a.raw() };
                // SAFETY: `func` is kept live by `OwnedFunc` inside this closure and `ctx.stream` is capturing.
                unsafe {
                    sys::cuLaunchKernel(
                        func, 1, 1, 1, 1, 1, 1, 0, ctx.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                    )
                }
                .result()?;
                Ok(())
            }),
        )
        .unwrap();
    let mut graph4 = gpu.compile(&mut stream, step4).unwrap();
    let before_k1 = driver.launches().len();
    stream.replay_with(&mut graph4, &[&x1], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(k_calls.load(Ordering::SeqCst), 1);
    let k1_syms: Vec<String> = driver.launches()[before_k1..].iter().map(|l| l.symbol.clone()).collect();
    assert_eq!(k1_syms, vec!["rime_test_fn_a"], "first replay must capture and launch only rime_test_fn_a");

    let before_k2 = driver.launches().len();
    stream.replay_with(&mut graph4, &[&x2], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(k_calls.load(Ordering::SeqCst), 2);
    let k2_syms: Vec<String> = driver.launches()[before_k2..].iter().map(|l| l.symbol.clone()).collect();
    assert_eq!(k2_syms, vec!["rime_test_fn_b"], "CUfunction mismatch must rebuild and launch only rime_test_fn_b");

    // Third replay with unchanged `&x2` must launch `rime_test_fn_b` from the rebuilt graph with
    // zero callback re-invocation (proving capture recorded a real KERNEL node, not eager launch).
    let before_k3 = driver.launches().len();
    stream.replay_with(&mut graph4, &[&x2], None).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(k_calls.load(Ordering::SeqCst), 2, "unchanged third replay must not recapture");
    let k3_syms: Vec<String> = driver.launches()[before_k3..].iter().map(|l| l.symbol.clone()).collect();
    assert_eq!(k3_syms, vec!["rime_test_fn_b"], "unchanged third replay must launch rebuilt rime_test_fn_b");

    drop(graph4);
    drop((two_mod, graph3, loop_out, graph2, out_y, copy_x, out_x, y2, y1, x2, x1, graph, sink, a2, a1, other_stream, stream, gpu));
    driver.assert_no_misuse();
}

/// The graph `journal` holds nodes of (`Driver::journal_edges`): each node's number and name, in order, and whether
/// one waits, by any path, for another.
struct Journalled {
    nodes: Vec<(u64, String)>,
    edges: Vec<(u64, u64)>,
}

impl Journalled {
    fn of(journal: &[String]) -> Self {
        let (mut nodes, mut edges) = (Vec::new(), Vec::new());
        for line in journal {
            let words: Vec<&str> = line.split(' ').collect();
            match words[..] {
                ["node", number, name] => nodes.push((number.parse().unwrap(), name.to_owned())),
                ["edge", first, then] => edges.push((first.parse().unwrap(), then.parse().unwrap())),
                _ => {}
            }
        }
        Self { nodes, edges }
    }

    /// The numbers of the nodes named `name`, in order.
    fn named(&self, name: &str) -> Vec<u64> {
        self.nodes.iter().filter(|(_, named)| named == name).map(|(number, _)| *number).collect()
    }

    /// Whether `then` waits, by any path, for `first`.
    fn after(&self, first: u64, then: u64) -> bool {
        let mut open = vec![then];
        let mut seen = Vec::new();
        while let Some(node) = open.pop() {
            for &(before, after) in &self.edges {
                if after == node && !seen.contains(&before) {
                    if before == first {
                        return true;
                    }
                    seen.push(before);
                    open.push(before);
                }
            }
        }
        false
    }

    /// Whether the nodes numbered `a` and `b` are ordered either way.
    fn ordered(&self, a: u64, b: u64) -> bool {
        self.after(a, b) || self.after(b, a)
    }
}

/// One graph for a whole step, whatever shape each replay has:
/// 1. Under [`Step::serial_placement`] operations wait only for those whose bytes they touch, views', partial fills'
///    and all: disjoint views of one tensor are unordered, overlapping ones ordered, and [`Step::serial_compute`]
///    still orders every one after the last.
/// 2. [`Step::flatten_counted_loops`] writes a counted loop's turns out into the graph: no conditional turns, no
///    `rime_count` launches, and the counter's fill, which nothing reads then, pruned.
/// 3. A [`DynamicWorkHeader`](rime_runtime::DynamicWorkHeader)'s trip count, early exit and branch are patched in place
///    before each replay through [`Stream::replay_with_dynamic_work`]: no node is set again and, while no replay reads
///    the header, nothing is uploaded; one still in flight has the next patch ordered after it on the stream.
/// 4. A kernel whose CTAs the header gates writes only the tiles it is given, so its result is zeroed before every
///    launch, even where it is workspace that a copy reads whole and nothing else writes.
#[test]
fn one_graph_serves_every_shape_and_launches_only_wait_for_the_bytes_they_touch() {
    use rime_ptx::codegen::cute::{TiledLaunch, lower_tiled_schedule_with};
    use rime_ptx::codegen::loops::{Binary, Buffer as LoopBuffer, Index as LoopIndex, Loops, Node as LoopNode};
    use rime_ptx::codegen::loops::{Part as LoopPart, Store as LoopStore, Ty as LoopTy};
    use rime_runtime::dynamic_work::{DynamicWorkBinding, OFF_BRANCH_SELECTOR, OFF_DECODE_STEPS, OFF_EARLY_EXIT_FLAG};
    use rime_schedule::ir::{KernelFamily, KernelSchedule, LaunchVariant, MemorySpace, ScalarDType, ScheduleOp};
    use rime_schedule::ir::TensorView;
    use rime_schedule::tile_graph::{GridAxis, GridRemap, TileDimMap, TileIndexSource, TiledProgram, ViewTileMap};

    let mut driver = Driver::take();
    let gpu = Gpu::open(0).unwrap();
    let (mut stream, stream_handle) = driver.stream(&gpu);
    let norm = rmsnorm(TARGET, ReductionIoDType::F32, 64);
    let norm_k = load(&gpu, &norm);

    // 1. Two launches writing halves of one tensor, or overlapping quarters, and two fills of its halves.
    let x = gpu.zeros(&mut stream, BufferDType::F32, &[2, 64]).unwrap();
    let whole = gpu.zeros(&mut stream, BufferDType::F32, &[2, 128]).unwrap();
    let s1 = gpu.zeros(&mut stream, BufferDType::F32, &[2]).unwrap();
    let s2 = gpu.zeros(&mut stream, BufferDType::F32, &[2]).unwrap();
    driver.journal_edges(true);
    let ordering = |step: Step, starts: [u64; 2], stream: &mut Stream, driver: &mut Driver| {
        let mut step = step;
        let [vx, vwhole, vs1, vs2] = [&x, &whole, &s1, &s2].map(|t| step.tensor(t));
        let [first, second] = starts.map(|at| step.within(vwhole, at, BufferDType::F32, &[2, 64]).unwrap());
        step.launch(&norm_k, &[vx], &[first, vs1], &[EPS]).unwrap();
        step.launch(&norm_k, &[vx], &[second, vs2], &[EPS]).unwrap();
        step.zero_part(vwhole, 0, 512).unwrap();
        step.zero_part(vwhole, 512, 512).unwrap();
        let mark = driver.journal().len();
        let mut graph = gpu.compile(stream, step).unwrap();
        stream.replay(&mut graph).unwrap();
        stream.synchronize().unwrap();
        let journalled = Journalled::of(&driver.journal()[mark..]);
        let launches = journalled.named(&norm.symbol);
        // `CU_GRAPH_NODE_TYPE_MEMSET`.
        let fills = journalled.named("type-2");
        assert_eq!((launches.len(), fills.len()), (2, 2), "{:?}", journalled.nodes);
        (journalled.ordered(launches[0], launches[1]), journalled.ordered(fills[0], fills[1]), graph)
    };
    // Halves: unordered launches, unordered fills; overlapping quarters: ordered launches.
    let (launches, fills, halves) = ordering(Step::new().serial_placement(), [0, 512], &mut stream, &mut driver);
    assert_eq!((launches, fills), (false, false));
    let (launches, _, overlapping) = ordering(Step::new().serial_placement(), [0, 256], &mut stream, &mut driver);
    assert!(launches);
    let (launches, fills, serial) = ordering(Step::new().serial_compute(), [0, 512], &mut stream, &mut driver);
    assert_eq!((launches, fills), (true, true));
    // The last of the two asked holds.
    let step = Step::new().serial_placement().serial_compute();
    let (launches, fills, reserialized) = ordering(step, [0, 512], &mut stream, &mut driver);
    assert_eq!((launches, fills), (true, true));
    // A fill of no bytes between two copies through `b` touches nothing: the second copy still waits for the first.
    let [a, b, c] = [(); 3].map(|()| gpu.zeros(&mut stream, BufferDType::F32, &[64]).unwrap());
    let mut step = Step::new().serial_placement();
    let [va, vb, vc] = [&a, &b, &c].map(|t| step.tensor(t));
    step.copy(va, vb).unwrap();
    step.zero_part(vb, 0, 0).unwrap();
    step.copy(vb, vc).unwrap();
    let mark = driver.journal().len();
    let mut copies = gpu.compile(&mut stream, step).unwrap();
    stream.replay(&mut copies).unwrap();
    stream.synchronize().unwrap();
    let journalled = Journalled::of(&driver.journal()[mark..]);
    // `CU_GRAPH_NODE_TYPE_MEMCPY`.
    let &[first, second] = &journalled.named("type-1")[..] else { panic!("two copies: {:?}", journalled.nodes) };
    assert!(journalled.after(first, second), "{:?} {:?}", journalled.nodes, journalled.edges);
    driver.journal_edges(false);

    // 2. Four turns written out.
    let y = gpu.zeros(&mut stream, BufferDType::F32, &[2, 64]).unwrap();
    let mark = driver.journal().len();
    let mut step = Step::new().serial_placement().flatten_counted_loops();
    let [vx, vy, vs1] = [&x, &y, &s1].map(|t| step.tensor(t));
    step.copy(vx, vy).unwrap();
    step.repeat(4, |body| {
        let tmp = body.workspace(BufferDType::F32, &[2, 64])?;
        body.launch(&norm_k, &[vy], &[tmp, vs1], &[EPS])?;
        body.copy(tmp, vy)
    })
    .unwrap();
    let mut flat = gpu.compile(&mut stream, step).unwrap();
    assert!(!flat.waits_for_host());
    stream.replay(&mut flat).unwrap();
    stream.synchronize().unwrap();
    let journal = &driver.journal()[mark..];
    assert!(!journal.iter().any(|line| line == "turn"), "{journal:?}");
    assert!(!journal.iter().any(|line| line.contains("rime_count")), "{journal:?}");
    assert!(!journal.iter().any(|line| line.starts_with("memset ")), "{journal:?}");
    let launched = journal.iter().filter(|line| line.starts_with(&format!("launch {} ", norm.symbol))).count();
    assert_eq!(launched, 4);

    // 3. A loop of as many turns as the header says, unless it says to stop, then one of two `loops` kernels.
    let adding = |constant: f32| {
        let part = LoopPart {
            dims: vec![64],
            nodes: vec![
                LoopNode::Load { input: 0, at: LoopIndex::dim(0) },
                LoopNode::Const(LoopTy::F32, u64::from(constant.to_bits())),
                LoopNode::Binary(Binary::Add, 0, 1),
            ],
            fold: None,
            stores: vec![LoopStore::new(0, LoopIndex::dim(0), 2)],
        };
        let loops = Loops {
            inputs: vec![LoopBuffer { ty: LoopTy::F32, count: 64 }],
            outputs: vec![LoopBuffer { ty: LoopTy::F32, count: 64 }],
            parts: vec![part],
            in_place: Vec::new(),
            scalars: Vec::new(),
        };
        rime_ptx::codegen::loops::emit(&loops, TARGET).unwrap()
    };
    let (one, two) = (adding(1.0), adding(2.0));
    assert_ne!(one.symbol, two.symbol);
    let (one_k, two_k) = (load(&gpu, &one), load(&gpu, &two));
    let lx = gpu.zeros(&mut stream, BufferDType::F32, &[64]).unwrap();
    let ly = gpu.zeros(&mut stream, BufferDType::F32, &[64]).unwrap();
    let mut step = Step::new();
    let header = step.dynamic_work_header().unwrap();
    let [limit, early, selector] = [OFF_DECODE_STEPS, OFF_EARLY_EXIT_FLAG, OFF_BRANCH_SELECTOR]
        .map(|offset| step.dynamic_work_field(header, u64::from(offset)).unwrap());
    let [vx, vy, vs1, vlx, vly] = [&x, &y, &s1, &lx, &ly].map(|t| step.tensor(t));
    step.repeat_dynamic_count(limit, Some(early), |body| body.launch(&norm_k, &[vx], &[vy, vs1], &[EPS]))
        .unwrap();
    let mut first = |arm: &mut Step| arm.launch(&one_k, &[vlx], &[vly], &[]);
    let mut second = |arm: &mut Step| arm.launch(&two_k, &[vlx], &[vly], &[]);
    step.switch(selector, &mut [&mut first, &mut second]).unwrap();
    let mut dynamic = gpu.compile(&mut stream, step).unwrap();
    assert!(!dynamic.waits_for_host());
    let patched = |header: &mut rime_runtime::DynamicWorkHeader, (turns, stop, branch): (u32, u32, u32)| {
        header.decode_steps = turns;
        header.early_exit_flag = stop;
        header.branch_selector = branch;
    };
    // Turns taken and whether the second branch ran, for each header.
    for (shape, want) in [((1, 0, 0), (1, false)), ((4, 0, 1), (4, true)), ((5, 1, 0), (0, false)), ((2, 0, 1), (2, true))] {
        let mark = driver.journal().len();
        stream.replay_with_dynamic_work(&mut dynamic, &[], None, |work| patched(work.header, shape)).unwrap();
        stream.synchronize().unwrap();
        let journal = &driver.journal()[mark..];
        assert!(!journal.iter().any(|line| line.starts_with("set-node ") || line.starts_with("upload ")), "{journal:?}");
        let turns = journal.iter().filter(|line| *line == "turn").count();
        let second_ran = journal.iter().any(|line| line.starts_with(&format!("launch {} ", two.symbol)));
        assert_eq!((turns, second_ran), want, "{shape:?}");
    }
    // A replay held in flight reads its own header: the next one's patch is an upload ordered after it.
    let mark = driver.journal().len();
    driver.hold(stream_handle);
    stream.replay_with_dynamic_work(&mut dynamic, &[], None, |work| patched(work.header, (3, 0, 0))).unwrap();
    stream.replay_with_dynamic_work(&mut dynamic, &[], None, |work| patched(work.header, (1, 0, 1))).unwrap();
    driver.finish(stream_handle);
    stream.synchronize().unwrap();
    let journal = &driver.journal()[mark..];
    assert!(!journal.iter().any(|line| line.starts_with("set-node ")), "{journal:?}");
    assert_eq!(journal.iter().filter(|line| line.starts_with("upload ")).count(), 1, "{journal:?}");
    assert_eq!(journal.iter().filter(|line| *line == "turn").count(), 4, "{journal:?}");

    // 4. A copy of 128 elements in four tiles the header gates, into workspace a copy then reads whole.
    let views = [(0, false), (1, true)]
        .map(|(id, written)| TensorView::row_major(id, ScalarDType::F32, vec![32], &["i"], MemorySpace::Gmem, written));
    let copy = ScheduleOp::elementwise(vec![0], 1, 0);
    let (family, variant) = (KernelFamily::Reduction, LaunchVariant::Main);
    let schedule =
        KernelSchedule::uniform_single_role("rime_gated_copy", family, variant, [4, 1, 1], 32, views.to_vec(), vec![copy]);
    let tiles = |view_id| ViewTileMap {
        view_id,
        global_shape: vec![128],
        mappings: vec![TileDimMap { axis: 0, source: TileIndexSource::Grid(GridAxis::X), step: 32 }],
    };
    let program = TiledProgram {
        schedule,
        grid_remap: GridRemap::Identity,
        tile_maps: vec![tiles(0), tiles(1)],
        op_attachments: Default::default(),
        physical_layout: None,
    };
    let launch = TiledLaunch { dynamic_work: Some(DynamicWorkBinding::global_tiles()), uses_pdl: false };
    let gated = lower_tiled_schedule_with(&program, TARGET, launch).unwrap();
    // SAFETY: rime-ptx lowered the PTX and its ABI together.
    let gated_k = unsafe { Kernel::load_ptx(&gpu, &gated.ptx_text, &gated.kernel.name, &gated.abi, TARGET) }.unwrap();
    let source = gpu.zeros(&mut stream, BufferDType::F32, &[128]).unwrap();
    let copied = gpu.zeros(&mut stream, BufferDType::F32, &[128]).unwrap();
    let mut step = Step::new().serial_placement();
    let header = step.dynamic_work_header().unwrap();
    let [vsource, vcopied] = [&source, &copied].map(|t| step.tensor(t));
    let staged = step.workspace(BufferDType::F32, &[128]).unwrap();
    step.launch(&gated_k, &[vsource, header], &[staged], &[]).unwrap();
    step.copy(staged, vcopied).unwrap();
    let mut gated_graph = gpu.compile(&mut stream, step).unwrap();
    for tiles in [4, 1, 0] {
        let mark = driver.journal().len();
        stream.replay_with_dynamic_work(&mut gated_graph, &[], None, |work| work.header.num_tiles_x = tiles).unwrap();
        stream.synchronize().unwrap();
        let journal = &driver.journal()[mark..];
        let zeroed = journal.iter().position(|line| line.starts_with("memset ") && line.contains(" 0 512 "));
        let launched = journal.iter().position(|line| line.starts_with(&format!("launch {} ", gated.kernel.name)));
        assert!(matches!((zeroed, launched), (Some(z), Some(l)) if z < l), "{tiles} tiles: {journal:?}");
    }

    // 5. Tables beside the header, as long as the step asks (past any fixed count): the host fills them before a
    //    replay, the header says where they are and how long, table fields view directly into stage/aux entries
    //    (driving loops/conditionals with zero fixed caps), and a header that says otherwise is refused.
    use rime_runtime::dynamic_work::{DynamicWorkTables, OFF_ROW_KV_CAPACITY, OFF_ROW_KV_TABLE, RowKv};
    let capacity = DynamicWorkTables { rows: 300, stages: 70, aux: 200 };
    let mut step = Step::new();
    let header = step.dynamic_work_header_with(capacity).unwrap();
    assert!(step.dynamic_work_header_with(DynamicWorkTables { rows: 1, ..capacity }).is_err());
    assert!(step.dynamic_work_word(rime_runtime::dynamic_work::WorkSource::Stage(70), BufferDType::U32).is_err());
    assert!(step.dynamic_work_word(rime_runtime::dynamic_work::WorkSource::Auxiliary(200), BufferDType::U32).is_err());
    assert!(step.dynamic_work_word(rime_runtime::dynamic_work::WorkSource::Auxiliary(0), BufferDType::U8).is_err());
    let aux_limit = step.dynamic_work_word(rime_runtime::dynamic_work::WorkSource::Auxiliary(199), BufferDType::U32).unwrap();
    use rime_runtime::dynamic_work::WorkSource;
    let _stage_view = step.dynamic_work_word(WorkSource::Stage(69), BufferDType::U32).unwrap();
    let _reads = step.dynamic_work_word(WorkSource::RowReads(299), BufferDType::U32).unwrap();
    assert!(step.dynamic_work_word(WorkSource::RowReads(300), BufferDType::U32).is_err());
    let _rows_view = step.dynamic_work_rows_view().unwrap();
    let _header_limit = step.dynamic_work_field(header, u64::from(OFF_DECODE_STEPS)).unwrap();
    let vs1 = step.tensor(&s1);
    let vs2 = step.tensor(&s2);
    // Copy of a zeroed tensor into an already-zeroed tensor is pruned by copy-of-known-fill propagation.
    step.zero(vs1).unwrap();
    step.zero(vs2).unwrap();
    step.copy(vs1, vs2).unwrap();
    step.repeat_dynamic_count(aux_limit, None, |body| body.zero(vs1)).unwrap();
    let mut tabled = gpu.compile(&mut stream, step).unwrap();
    let row = RowKv { reads: 7, start: 8, page_offset: 9 };
    let mark = driver.journal().len();
    stream
        .replay_with_dynamic_work(&mut tabled, &[], None, |work| {
            work.header.kv_active_slots = 300;
            work.rows[299] = row;
            work.stages[69] = 5;
            work.aux[199] = 3;
        })
        .unwrap();
    stream.synchronize().unwrap();
    let journal = &driver.journal()[mark..];
    // The redundant copy of zeroed `s1` onto already-zeroed `s2` was pruned.
    assert!(!journal.iter().any(|line| line.starts_with("copy ")), "copy-of-known-fill must prune: {journal:?}");
    // The dynamic loop ran exactly `aux[199] = 3` turns (3 memsets inside the loop + 1 before it).
    let s1_fills = journal
        .iter()
        .filter(|line| line.starts_with(&format!("memset {} ", address(&s1))))
        .count();
    assert_eq!(s1_fills, 4, "1 pre-loop + 3 aux[199]-driven loop turns: {journal:?}");
    let (_, tables_addr) = tabled.dynamic_work_addresses().unwrap();
    let tables_addr = tables_addr.unwrap();
    let (hdr_bytes, tbl_bytes) = tabled.read_dynamic_work_bytes().unwrap().unwrap();
    let tbl_bytes = tbl_bytes.unwrap();
    fn slice(buf: &[u8], at: usize, len: usize) -> &[u8] {
        &buf[at..at + len]
    }
    assert_eq!(slice(&hdr_bytes, OFF_ROW_KV_TABLE as usize, 8), tables_addr.to_le_bytes());
    assert_eq!(slice(&hdr_bytes, OFF_ROW_KV_CAPACITY as usize, 4), 300u32.to_le_bytes());
    assert_eq!(slice(&tbl_bytes, 299 * 12, 12), [7u32, 8, 9].map(u32::to_le_bytes).concat());
    assert_eq!(slice(&tbl_bytes, 300 * 12 + 69 * 4, 4), 5u32.to_le_bytes());
    assert_eq!(slice(&tbl_bytes, 300 * 12 + 70 * 4 + 199 * 4, 4), 3u32.to_le_bytes());
    for refused in [
        (|work: &mut rime_runtime::DynamicWorkPatch<'_>| work.header.kv_active_slots = 301) as fn(&mut rime_runtime::DynamicWorkPatch<'_>),
        |work| work.header.row_kv_table += 12,
    ] {
        assert!(stream.replay_with_dynamic_work(&mut tabled, &[], None, refused).is_err());
    }
    // Hosted dynamic replay patches the same table-backed graph cleanly under a stream mutex.
    let queue = std::sync::Mutex::new(stream);
    let mark = driver.journal().len();
    // SAFETY: `tabled` and its backing buffers are exclusively owned by this test through sync.
    let guard = unsafe {
        Stream::replay_hosted_with_dynamic_work(&queue, &mut tabled, &[], None, None, |work| {
            work.aux[199] = 1;
        })
    }
    .unwrap();
    drop(guard);
    let mut stream = queue.into_inner().unwrap();
    stream.synchronize().unwrap();
    let journal = &driver.journal()[mark..];
    let s1_fills = journal
        .iter()
        .filter(|line| line.starts_with(&format!("memset {} ", address(&s1))))
        .count();
    assert_eq!(s1_fills, 2, "1 pre-loop + 1 aux[199]-driven hosted loop turn: {journal:?}");

    drop((tabled, gated_graph, gated_k, copied, source, dynamic, two_k, one_k, ly, lx, flat, y, serial, overlapping));
    drop(halves);
    drop((copies, c, b, a, reserialized, s2, s1, whole, x, norm_k, stream, gpu));
    driver.assert_no_misuse();
}
