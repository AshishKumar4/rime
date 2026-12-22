//! CUDA devices as what a PJRT client runs programs on.
//!
//! All programs of a device go on one stream, in the order they are started, so each finds what earlier ones wrote
//! without waiting for it here. So does what the host writes. A thread of the device's own waits for each to end and
//! says so ([`Ends`]). Memory is read on a second stream, which waits for nothing but what it reads.

use std::any::Any;
use std::collections::HashMap;
use std::sync::mpsc::{Sender, channel};
use std::thread::Builder;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rime_pjrt::client::{Event, Loaded, Memory};
use rime_pjrt::compile::{Action, Compiled, Step as Operation, Target, Until};
use rime_pjrt::kernel::Kernel;
use rime_pjrt::{Backend, Error};
use rime_runtime::cuda_core::{Context, DriverError, sys};
use rime_runtime::{BufferContract, BufferDType, Gpu, Graph, RuntimeError, Scalar, Step, Stream, Tensor};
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
    work: Arc<Mutex<Stream>>,
    reads: Mutex<Stream>,
    ends: Ends,
}

/// Waits for work that ends in the order it is added, and says when each does.
struct Ends(Sender<(Wait, Event)>);

type Wait = Box<dyn FnOnce() -> Result<(), Error> + Send>;

impl Ends {
    /// Its threads end once it is gone and all is said.
    fn new(ordinal: usize) -> Result<Self, RuntimeError> {
        let (ends, waiting) = channel::<(Wait, Event)>();
        let (calls, called) = channel();
        let wait = move || {
            for (wait, event) in waiting {
                // Whoever is called may wait for what ends next, so that is another thread's to do. It is there for as
                // long as this one.
                event.end(wait()).into_iter().for_each(|call| drop(calls.send(call)));
            }
        };
        let call = move || called.into_iter().for_each(|call| call());
        Builder::new().name(format!("rime-ends:{ordinal}")).spawn(wait).map_err(RuntimeError::Thread)?;
        Builder::new().name(format!("rime-calls:{ordinal}")).spawn(call).map_err(RuntimeError::Thread)?;
        Ok(Self(ends))
    }

    /// The event that is over once `wait` returns.
    fn add(&self, wait: impl FnOnce() -> Result<(), Error> + Send + 'static) -> Result<Event, Error> {
        let event = Event::default();
        let sent = self.0.send((Box::new(wait), event.clone()));
        sent.map_err(|_| Error::internal("the device's thread has ended"))?;
        Ok(event)
    }
}

impl Device {
    fn open(ordinal: usize) -> Result<Self, RuntimeError> {
        let gpu = Gpu::open(ordinal)?;
        Ok(Self {
            kind: gpu.context().device_name()?,
            work: Arc::new(Mutex::new(gpu.stream()?)),
            reads: Mutex::new(gpu.stream()?),
            ends: Ends::new(ordinal)?,
            gpu,
        })
    }

    /// The event that is over once all that was put on `work`, which is this device's, has ended, and nothing holds the
    /// memory it used on its behalf. It fails where one of `after` does, which are events of this device from before.
    fn end_of(&self, work: &mut Stream, after: &[Event]) -> Result<Event, Error> {
        let marker = work.mark().map_err(failed)?;
        let (after, stream) = (after.to_vec(), Arc::clone(&self.work));
        self.ends.add(move || {
            let ended = marker.wait().and_then(|()| lock(&stream).release_finished()).map_err(failed);
            // All of them are over by now.
            after.iter().try_for_each(Event::wait).and(ended)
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
        Ok(Arc::new(CudaMemory { tensor, device }))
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
}

impl Memory for CudaMemory {
    fn len(&self) -> usize {
        self.tensor.as_ref().map_or(0, |tensor| tensor.storage().len_bytes())
    }

    fn write(&self, bytes: &[u8]) -> Result<Event, Error> {
        let Some(tensor) = &self.tensor else {
            return Ok(Event::over(Ok(())));
        };
        let mut work = lock(&self.device.work);
        tensor.write(&mut work, bytes).map_err(failed)?;
        self.device.end_of(&mut work, &[])
    }

    fn read(&self, at: usize, into: &mut [u8]) -> Result<(), Error> {
        let Some(tensor) = &self.tensor else {
            return Ok(());
        };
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
        // Not the stream programs run on, which nothing is to wait for as long as this takes.
        let mut stream = device.gpu.stream().map_err(failed)?;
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
        let mut inside = Vec::new();
        for_each(&compiled.steps, &mut |step| {
            if let Action::Loop { own, .. } = &step.action {
                inside.extend(own.iter().copied());
            }
        });
        for (tensor, value) in values.iter_mut().enumerate().filter(|(tensor, _)| bytes(*tensor) > 0) {
            if let Some(content) = compiled.tensors[tensor].content()? {
                let constant = device.gpu.from_host(&mut stream, BufferDType::U8, &[bytes(tensor)], &content);
                *value = Some(step.tensor(&constant.map_err(failed)?));
            } else if value.is_none() && !inside.contains(&tensor) {
                *value = Some(step.workspace(BufferDType::U8, &[bytes(tensor)]).map_err(failed)?);
            }
        }
        // By their ABIs, which hold a digest of the code. Kernels that do different things may have one symbol.
        let mut loaded = HashMap::new();
        let (mut code_bytes, mut kernels) = (0, Vec::new());
        for_each(&compiled.steps, &mut |step| {
            if let Action::Launch(kernel) = &step.action {
                kernels.push(kernel);
            }
        });
        for kernel in kernels {
            let abi = &kernel.code.kernel.formal_abi;
            if !loaded.contains_key(abi) {
                code_bytes += kernel.code.kernel.ptx_text.len();
                loaded.insert(abi, load_kernel(&device.gpu, kernel)?);
            }
        }
        let kernel = |kernel: &Kernel| &loaded[&kernel.code.kernel.formal_abi];
        add(&mut step, &compiled.steps, &mut values, &kernel, &bytes).map_err(failed)?;
        let graph = if compiled.steps.iter().any(|step| step.writes.iter().any(|tensor| bytes(*tensor) > 0)) {
            Some(Mutex::new(device.gpu.compile(&mut stream, step).map_err(failed)?))
        } else {
            None
        };
        // Its constants and workspace are then there for the other stream.
        stream.synchronize().map_err(failed)?;
        Ok(Self { device, graph, given, code_bytes })
    }
}

/// Calls `visit` with each of `steps`, and those of the loops in them.
fn for_each<'s>(steps: &'s [Operation], visit: &mut impl FnMut(&'s Operation)) {
    for step in steps {
        visit(step);
        if let Action::Loop { steps, .. } = &step.action {
            for_each(steps, visit);
        }
    }
}

/// Adds `operations` to `step`, on `values`, which has one for each tensor that has bytes but for those that loops have
/// of their own.
fn add<'l>(
    step: &mut Step,
    operations: &[Operation],
    values: &mut [Option<Value>],
    loaded: &dyn Fn(&Kernel) -> &'l LoadedKernel,
    bytes: &dyn Fn(usize) -> u64,
) -> Result<(), RuntimeError> {
    for operation in operations {
        let of = |tensors: &[usize]| tensors.iter().filter_map(|tensor| values[*tensor]).collect::<Vec<Value>>();
        let (reads, writes) = (of(&operation.reads), of(&operation.writes));
        match &operation.action {
            Action::Copy => {
                for (from, to) in reads.iter().zip(&writes) {
                    step.copy(*from, *to)?;
                }
            }
            Action::Zero => writes.iter().try_for_each(|to| step.zero(*to))?,
            Action::Launch(kernel) => {
                launch(step, loaded(kernel), kernel, &reads, &writes)?;
            }
            Action::Loop { until, own, steps } => {
                let flag = if let Until::Zero(flag) = until { values[*flag] } else { None };
                let turn = |step: &mut Step| {
                    for tensor in own.iter().filter(|tensor| bytes(**tensor) > 0) {
                        values[*tensor] = Some(step.workspace(BufferDType::U8, &[bytes(*tensor)])?);
                    }
                    add(step, steps, values, loaded, bytes)
                };
                match (until, flag) {
                    (Until::Count(count), _) => step.repeat(*count, turn)?,
                    (Until::Zero(_), Some(flag)) => {
                        let flag = step.view(flag, BufferDType::U32, &[1])?;
                        step.repeat_while(flag, turn)?;
                    }
                    (Until::Zero(_), None) => {}
                }
            }
            // A program for a device has none that is computed so.
            Action::Define(_) => {}
        }
    }
    Ok(())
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
        if let Some(Err(why)) = after.iter().filter_map(Event::outcome).find(Result::is_err) {
            return Err(why);
        }
        // What is still running is on the same stream, ahead of this.
        let Some(graph) = &self.graph else {
            return self.device.end_of(&mut lock(&self.device.work), after);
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
        self.device.end_of(&mut work, after)
    }

    fn code_bytes(&self) -> usize {
        self.code_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On whichever device the process sees. Another stream is refused memory that this one still holds.
    #[test]
    fn what_has_ended_holds_no_memory() {
        let cuda = Cuda::open().expect("a device");
        let device = &cuda.devices[0];
        let memory = cuda.allocate(0, 4).expect("memory");
        memory.write(&[1; 4]).expect("an event").wait().expect("a write");
        let tensor = memory.as_any().downcast_ref::<CudaMemory>().and_then(|memory| memory.tensor.as_ref());
        let mut other = device.gpu.stream().expect("a stream");
        tensor.expect("a tensor").write(&mut other, &[2u8; 4]).expect("nothing holds it");
        other.synchronize().expect("a write");
        let mut bytes = [0; 4];
        memory.read(0, &mut bytes).expect("its bytes");
        assert_eq!(bytes, [2; 4]);
    }

    /// Whoever is called when one program ends may wait for the next.
    #[test]
    fn a_callback_waits_for_what_ends_later() {
        let ends = Ends::new(0).expect("threads");
        let (let_go, held) = channel();
        let first = ends.add(move || held.recv().map_err(|_| Error::internal("let go of too early"))).expect("an event");
        let second = ends.add(|| Err(Error::internal("lost"))).expect("an event");
        let (tell, told) = channel();
        let next = second.clone();
        first.on_over(move |outcome| drop(tell.send((outcome, next.wait()))));
        assert!(first.outcome().is_none());
        let_go.send(()).expect("the thread waits for this");
        assert_eq!(told.recv(), Ok((Ok(()), Err(Error::internal("lost")))));
        assert_eq!(second.wait(), Err(Error::internal("lost")));
    }
}
