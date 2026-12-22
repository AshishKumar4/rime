//! CUDA devices as what a PJRT client runs programs on.
//!
//! All programs of a device go on one stream, in the order they are started, so each finds what earlier ones wrote
//! without waiting for it here. A thread of the device's own waits for each to end and says so. Memory is read on a
//! second stream, which waits for nothing but what it reads.

use std::any::Any;
use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rime_pjrt::client::{Event, Loaded, Memory};
use rime_pjrt::compile::{Action, Compiled, Target};
use rime_pjrt::kernel::Kernel;
use rime_pjrt::{Backend, Error};
use rime_runtime::cuda_core::{Context, DriverError, sys};
use rime_runtime::{BufferContract, BufferDType, Gpu, Graph, Marker, RuntimeError, Scalar, Step, Stream, Tensor};
use rime_runtime::{Kernel as LoadedKernel, Value};
use rime_xla::wire::{ArchSuffix, DeviceTarget};

/// The PTX that every driver takes which `rime-runtime` runs on, those of CUDA 13.
const DRIVER_PTX: (u16, u16) = (9, 0);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // Nothing here panics halfway through a change, so what a panicking thread leaves is whole.
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn failed(why: RuntimeError) -> Error {
    const NO_MEMORY: DriverError = DriverError(sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY);
    match why {
        RuntimeError::Driver(NO_MEMORY) => Error::exhausted("the device has no memory left for this"),
        why => Error::internal(why.to_string()),
    }
}

/// The CUDA devices this process sees.
pub(crate) struct Cuda {
    target: Target,
    devices: Vec<Arc<Device>>,
}

struct Device {
    gpu: Gpu,
    /// What it is called.
    kind: String,
    work: Mutex<Stream>,
    reads: Mutex<Stream>,
    /// Marks behind programs, for the device's thread to wait at, and the events that say they ended.
    ends: Sender<(Marker, Event)>,
}

fn say_when_over(ends: &Receiver<(Marker, Event)>) {
    for (marker, event) in ends {
        event.set(marker.wait().map_err(failed));
    }
}

impl Device {
    fn open(ordinal: usize) -> Result<Self, RuntimeError> {
        let gpu = Gpu::open(ordinal)?;
        let (ends, waiting) = channel();
        // It ends with the last who can send it something to wait for.
        let thread = std::thread::Builder::new().name(format!("rime-pjrt-cuda:{ordinal}"));
        thread.spawn(move || say_when_over(&waiting)).map_err(RuntimeError::Thread)?;
        Ok(Self {
            kind: gpu.context().device_name()?,
            work: Mutex::new(gpu.stream()?),
            reads: Mutex::new(gpu.stream()?),
            ends,
            gpu,
        })
    }

    /// What to compile for it.
    fn target(&self) -> Result<DeviceTarget, RuntimeError> {
        let context = self.gpu.context();
        let (major, minor) = context.compute_capability()?;
        Ok(DeviceTarget {
            sm_major: major as u16,
            sm_minor: minor as u16,
            // What came with and since Hopper, Rime uses.
            arch_suffix: if major >= 9 { ArchSuffix::Accelerated } else { ArchSuffix::Base },
            sm_count: context.multiprocessor_count()?,
            // CUDA does not say how large the second-level cache is, and no plan of Rime's depends on it or on clocks.
            clock_mhz: 0,
            l2_bytes: 0,
            smem_per_block_optin: context.max_opt_in_shared_memory_per_block()?,
            driver_ptx_major: DRIVER_PTX.0,
            driver_ptx_minor: DRIVER_PTX.1,
        })
    }
}

impl Cuda {
    pub(crate) fn open() -> Result<Self, Error> {
        let count = Context::device_count().map_err(|why| failed(why.into()))? as usize;
        let mut devices = Vec::with_capacity(count);
        let mut targets = Vec::with_capacity(count);
        for ordinal in 0..count {
            let device = Device::open(ordinal).map_err(failed)?;
            targets.push(device.target().map_err(failed)?);
            devices.push(Arc::new(device));
        }
        let Some(first) = targets.first().copied() else {
            return Err(Error::precondition("this process sees no CUDA device"));
        };
        if let Some(other) = targets.iter().position(|target| *target != first) {
            return Err(Error::precondition(format!(
                "device {other} is a {} and device 0 a {}: programs are compiled for one kind, so name devices that \
                 are alike in CUDA_VISIBLE_DEVICES",
                devices[other].kind, devices[0].kind
            )));
        }
        Ok(Self { target: Target { device: Some(first), devices: (0..count as i64).collect() }, devices })
    }

    fn device(&self, device: i64) -> Result<&Arc<Device>, Error> {
        let device = usize::try_from(device).ok().and_then(|nth| self.devices.get(nth));
        device.ok_or_else(|| Error::not_found("there is no such CUDA device"))
    }
}

impl Backend for Cuda {
    fn name(&self) -> &str {
        "rime_cuda"
    }

    fn version(&self) -> &str {
        concat!("rime ", env!("CARGO_PKG_VERSION"), " on CUDA")
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn kind(&self, device: i64) -> &str {
        self.device(device).map_or("", |device| &device.kind)
    }

    fn allocate(&self, device: i64, bytes: usize) -> Result<Arc<dyn Memory>, Error> {
        let device = Arc::clone(self.device(device)?);
        // CUDA has no memory of no bytes.
        let tensor = (bytes > 0).then(|| device.gpu.zeros(&mut lock(&device.work), BufferDType::U8, &[bytes as u64]));
        let tensor = tensor.transpose().map_err(failed)?;
        Ok(Arc::new(CudaMemory { tensor, device, written: Mutex::new(None) }))
    }

    fn load(&self, compiled: Arc<Compiled>, device: i64) -> Result<Arc<dyn Loaded>, Error> {
        Ok(Arc::new(CudaProgram::load(&compiled, Arc::clone(self.device(device)?))?))
    }
}

/// Memory on a device, as bytes. Every kernel sees it as the ABI it has says.
struct CudaMemory {
    /// `None` where it is no bytes.
    tensor: Option<Tensor>,
    device: Arc<Device>,
    /// Behind the last write from the host.
    written: Mutex<Option<Marker>>,
}

impl Memory for CudaMemory {
    fn len(&self) -> usize {
        self.tensor.as_ref().map_or(0, |tensor| tensor.storage().len_bytes())
    }

    fn write(&self, bytes: &[u8]) -> Result<(), Error> {
        if let Some(tensor) = &self.tensor {
            let mut work = lock(&self.device.work);
            tensor.write(&mut work, bytes).map_err(failed)?;
            *lock(&self.written) = Some(work.mark().map_err(failed)?);
        }
        Ok(())
    }

    fn read(&self, at: usize, into: &mut [u8]) -> Result<(), Error> {
        let Some(tensor) = &self.tensor else {
            return Ok(());
        };
        if let Some(written) = &*lock(&self.written) {
            written.wait().map_err(failed)?;
        }
        lock(&self.device.work).release_finished().map_err(failed)?;
        let bytes: Vec<u8> = tensor.to_host(&mut lock(&self.device.reads)).map_err(failed)?;
        let part = bytes.get(at..).and_then(|rest| rest.get(..into.len()));
        into.copy_from_slice(part.ok_or_else(|| Error::internal("a read past the end of a buffer"))?);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A program as one CUDA graph, whose arguments and results are named each time it runs.
struct CudaProgram {
    device: Arc<Device>,
    /// `None` where there is nothing to do.
    graph: Option<Mutex<Graph>>,
    /// For each argument of the graph, the argument or result of the program that it is.
    given: Vec<Given>,
    code_bytes: usize,
}

#[derive(Clone, Copy)]
enum Given {
    Input(usize),
    Output(usize),
}

impl CudaProgram {
    fn load(compiled: &Compiled, device: Arc<Device>) -> Result<Self, Error> {
        let mut work = lock(&device.work);
        let mut step = Step::new();
        let mut values: Vec<Option<Value>> = vec![None; compiled.tensors.len()];
        let bytes = |tensor: usize| compiled.tensors[tensor].shape.bytes() as u64;
        let mut given = Vec::new();
        let inputs = compiled.inputs.iter().enumerate().map(|(nth, tensor)| (*tensor, Given::Input(nth)));
        let outputs = compiled.outputs.iter().enumerate().map(|(nth, tensor)| (*tensor, Given::Output(nth)));
        for (tensor, which) in inputs.chain(outputs) {
            // A result that takes over an argument is that argument.
            if bytes(tensor) > 0 && values[tensor].is_none() {
                values[tensor] = Some(step.argument(BufferDType::U8, &[bytes(tensor)]).map_err(failed)?);
                given.push(which);
            }
        }
        for (tensor, value) in values.iter_mut().enumerate().filter(|(tensor, _)| bytes(*tensor) > 0) {
            if let Some(content) = compiled.tensors[tensor].content()? {
                let constant = device.gpu.from_host(&mut work, BufferDType::U8, &[bytes(tensor)], &content);
                *value = Some(step.tensor(&constant.map_err(failed)?));
            } else if value.is_none() {
                *value = Some(step.workspace(BufferDType::U8, &[bytes(tensor)]).map_err(failed)?);
            }
        }
        let mut loaded: HashMap<&str, LoadedKernel> = HashMap::new();
        let mut code_bytes = 0;
        for operation in &compiled.steps {
            let of = |tensors: &[usize]| tensors.iter().filter_map(|tensor| values[*tensor]).collect::<Vec<Value>>();
            let (reads, writes) = (of(&operation.reads), of(&operation.writes));
            match &operation.action {
                Action::Copy => {
                    for (from, to) in reads.iter().zip(&writes) {
                        step.copy(*from, *to).map_err(failed)?;
                    }
                }
                Action::Launch(kernel) => {
                    let symbol = kernel.code.kernel.symbol.as_str();
                    if !loaded.contains_key(symbol) {
                        code_bytes += kernel.code.kernel.ptx_text.len();
                        loaded.insert(symbol, load_kernel(&device.gpu, kernel)?);
                    }
                    launch(&mut step, &loaded[symbol], kernel, &reads, &writes).map_err(failed)?;
                }
                Action::Define(_) => {
                    return Err(Error::internal("the program has an operation without a kernel"));
                }
            }
        }
        let graph = if compiled.steps.iter().any(|step| step.writes.iter().any(|tensor| bytes(*tensor) > 0)) {
            Some(Mutex::new(device.gpu.compile(&mut work, step).map_err(failed)?))
        } else {
            None
        };
        drop(work);
        Ok(Self { device, graph, given, code_bytes })
    }
}

fn load_kernel(gpu: &Gpu, kernel: &Kernel) -> Result<LoadedKernel, Error> {
    #[allow(unsafe_code)]
    // SAFETY: `rime-ptx` emitted the PTX and its ABI together, and certified that the one does what the other says.
    let loaded = unsafe { LoadedKernel::load_ptx(gpu, &kernel.code.kernel) };
    loaded.map_err(|why| Error::internal(format!("{}: {why}", kernel.name)))
}

/// Adds a launch of `kernel` to `step`, with the bytes of its operands and results in `reads` and `writes`.
fn launch(
    step: &mut Step,
    loaded: &LoadedKernel,
    kernel: &Kernel,
    reads: &[Value],
    writes: &[Value],
) -> Result<(), RuntimeError> {
    let seen_as = |values: &[Value], contracts: &[BufferContract]| -> Result<Vec<Value>, RuntimeError> {
        let views = values.iter().zip(contracts).map(|(value, contract)| {
            step.view(*value, contract.dtype, &contract.dims[..usize::from(contract.rank)])
        });
        views.collect()
    };
    let args = seen_as(reads, &kernel.code.args)?;
    let rets = seen_as(writes, &kernel.code.rets)?;
    let scalars: Vec<Scalar> = kernel.code.scalars.iter().map(|bits| Scalar::F32(f32::from_bits(*bits))).collect();
    step.launch(loaded, &args, &rets, &scalars)
}

impl Loaded for CudaProgram {
    fn run(
        &self,
        inputs: &[Arc<dyn Memory>],
        outputs: &[Arc<dyn Memory>],
        after: &[Event],
    ) -> Result<Event, Error> {
        // What is still running is on the same stream, ahead of this.
        if let Some(Err(why)) = after.iter().filter_map(Event::outcome).find(Result::is_err) {
            return Err(why);
        }
        let Some(graph) = &self.graph else {
            return Ok(Event::over(Ok(())));
        };
        let mut arguments = Vec::with_capacity(self.given.len());
        for given in &self.given {
            let memory = match given {
                Given::Input(nth) => &inputs[*nth],
                Given::Output(nth) => &outputs[*nth],
            };
            let memory = memory.as_any().downcast_ref::<CudaMemory>();
            let memory = memory.ok_or_else(|| Error::internal("a buffer is not of this plugin"))?;
            let tensor = memory.tensor.as_ref();
            arguments.push(tensor.ok_or_else(|| Error::internal("a buffer has no memory"))?);
        }
        let mut graph = lock(graph);
        let mut work = lock(&self.device.work);
        work.replay_with(&mut graph, &arguments).map_err(failed)?;
        let marker = work.mark().map_err(failed)?;
        let over = Event::default();
        // In the order they were started, which is the order they end in.
        let sent = self.device.ends.send((marker, over.clone()));
        sent.map_err(|_| Error::internal("the device's thread has ended"))?;
        Ok(over)
    }

    fn code_bytes(&self) -> usize {
        self.code_bytes
    }
}
