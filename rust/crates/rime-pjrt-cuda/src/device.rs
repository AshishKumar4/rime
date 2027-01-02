//! CUDA devices as what a PJRT client runs programs on.
//!
//! Work is ordered on each device's primary stream. Programs release the queue around
//! callbacks, which can run other programs on the same devices. A thread of the device's
//! own waits for each to end and says so ([`Ends`]).

use std::any::Any;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::Builder;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use rime_pjrt::client::{Delivery, Event, ExternalStream, Held, LayoutKernels, LayoutTransfer, Loaded, Memory, Producer, Release, Run, Then, Transfers, through_host};
use rime_pjrt::compile::{Action, Compiled, Constant, StageTilesPlan, Step as Operation, Target, Tensor as Shaped, Until};
use rime_pjrt::cluster::{Invocation, Team, Transfers as GlobalTransfers};
use rime_pjrt::exchange::{Exchange, Kind, Peer, Peers};
use rime_pjrt::kernel::{Kernel, KernelParamBinding, Launch};
use rime_pjrt::program::{Binary, Shape, Space, WorkField};
use rime_pjrt::{Backend, Element, Error};
use rime_runtime::cuda_core::{Context, DeviceAllocation, DriverError, IntoResult, RawDeviceBuffer, sys};
use rime_runtime::{
    BufferContract, BufferDType, DynamicWorkPatch, Gpu, Graph, Host, RuntimeError, Scalar, Step, Stream, Tensor,
};
use rime_runtime::dynamic_work::{self, DynamicWorkTables, RowKv};
use rime_runtime::{Cancellation, Collective, Communicator, CommunicatorId, Index, Kernel as LoadedKernel, Ragged, Reduction, Rendezvous, Value};
use rime_xla::wire::{ArchSuffix, DeviceTarget};

use crate::cuda_abi::{
    check_driver_floor_ok, checked_row_bytes, collective_element_count, comm_id_byte_range,
    driver_ptx_for_cuda_version, validate_foreign_device_span,
};

fn driver_too_old_error(version: i32) -> Error {
    Error::unavailable(format!(
        "rime_cuda needs NVIDIA driver 570 or later (CUDA 12.8); this one is {}.{}",
        version / 1000,
        (version % 1000) / 10
    ))
}

fn check_driver_floor(version: i32) -> Result<(), Error> {
    if !check_driver_floor_ok(version) {
        Err(driver_too_old_error(version))
    } else {
        Ok(())
    }
}

fn unavailable_driver_error(why: DriverError, load_error: Option<&sys::DynLoadError>) -> Error {
    match load_error {
        Some(sys::DynLoadError::RuntimeTooOld { runtime_version, .. })
            if !check_driver_floor_ok(*runtime_version as i32) =>
        {
            driver_too_old_error(*runtime_version as i32)
        }
        Some(err @ sys::DynLoadError::RuntimeTooOld { .. }) => Error::unavailable(err.to_string()),
        _ => Error::unavailable(RuntimeError::from(why).to_string()),
    }
}

pub(crate) const PLATFORM_NAME: &str = "rime_cuda";
pub(crate) const PLATFORM_VERSION: &str = concat!("rime ", env!("CARGO_PKG_VERSION"), " on CUDA");

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // Nothing here panics halfway through a change, so what a panicking thread leaves is whole.
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn failed(why: RuntimeError) -> Error {
    const NO_MEMORY: DriverError = DriverError(sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY);
    match why {
        RuntimeError::OutOfMemory { device, bytes, host } => {
            let allocator = if host { "CUDA pinned host" } else { "CUDA driver" };
            Error::exhausted_memory(why.to_string(), i64::from(device), bytes, host, allocator)
        }
        RuntimeError::Driver(NO_MEMORY) => {
            Error::exhausted_memory("the device has no memory left for this", -1, 0, false, "CUDA driver")
        }
        // Another rank failed, which says why itself.
        RuntimeError::Peer { .. } => rime_pjrt::exchange::left_alone(),
        RuntimeError::External { code, message } => {
            Error::with_code(rime_pjrt::Code::from_i32(code).unwrap_or(rime_pjrt::Code::Internal), message)
        }
        why => Error::internal(why.to_string()),
    }
}

/// The CUDA devices this process sees.
pub(crate) struct Cuda {
    target: Target,
    devices: Vec<Arc<Device>>,
    order: Arc<Order>,
}

#[derive(Default)]
struct Order {
    /// Collectives must start on every rank in one order.
    ranks: Arc<Mutex<Vec<Launcher>>>,
    /// A cross-device copy links queues only between complete batches.
    primary: Arc<Mutex<()>>,
}

struct Device {
    gpu: Gpu,
    /// Layout conversions are loaded on the device that owns their
    /// addresses. Their word type depends on the actual input alignment.
    layout_kernels: LayoutKernels<LoadedKernel>,
    physical: DeviceTarget,
    /// What it is called.
    kind: String,
    /// What of its memory was free when it was opened, read once so that what programs are compiled to fit stays.
    limit: u64,
    work: Arc<Mutex<Stream>>,
    reads: Mutex<Stream>,
    /// External producers may put waits here without stalling unrelated work.
    external: Arc<rime_runtime::cuda_core::Stream>,
    ends: Ends,
}

struct Recorded(rime_runtime::Marker);

impl Producer for Recorded {
    #[allow(unsafe_code)]
    fn wait_on(&self, stream: ExternalStream<'_>) -> Result<(), Error> {
        let stream = std::ptr::with_exposed_provenance_mut(stream.handle() as usize);
        // SAFETY: PJRT lends a CUDA stream of the buffer's device until
        // this call returns. The recording belongs to this producer.
        unsafe { self.0.wait_on(stream) }.map_err(failed)
    }
}

/// A callback can enqueue and wait for another callback on this very
/// device. Reuse an idle worker, starting one only when all are busy.
/// The idle list owns the only senders for parked workers.
#[derive(Clone, Default)]
struct Calls(Arc<Mutex<Vec<Sender<Call>>>>);

struct Call {
    run: Release,
    worker: Sender<Call>,
}

impl Calls {
    fn issue(&self, run: Release) {
        let worker = lock(&self.0).pop().unwrap_or_else(|| {
            let (worker, next) = channel::<Call>();
            let idle = Arc::downgrade(&self.0);
            std::thread::spawn(move || {
                for call in next {
                    (call.run)();
                    let Some(idle) = idle.upgrade() else { break };
                    lock(&idle).push(call.worker);
                }
            });
            worker
        });
        worker.send(Call { run, worker: worker.clone() }).expect("an idle worker is waiting");
    }
}

/// Only device and dependency waits run here, in submission order.
struct Ends {
    pending: Sender<(Wait, Event)>,
    calls: Calls,
}

type Wait = Box<dyn FnOnce() -> Result<(), Error> + Send>;

impl Ends {
    /// Its threads end once it is gone and all is said.
    fn new(ordinal: usize) -> Result<Self, RuntimeError> {
        let (pending, waiting) = channel::<(Wait, Event)>();
        let calls = Calls::default();
        let dispatch = calls.clone();
        let wait = move || {
            for (wait, event) in waiting {
                event.dispatch(wait(), |call| dispatch.issue(call));
            }
        };
        Builder::new().name(format!("rime-ends:{ordinal}")).spawn(wait).map_err(RuntimeError::Thread)?;
        Ok(Self { pending, calls })
    }

    /// The event that is over once `wait` returns.
    fn add(&self, wait: impl FnOnce() -> Result<(), Error> + Send + 'static) -> Result<Event, Error> {
        self.track(Event::default(), wait)
    }

    fn track(&self, event: Event, wait: impl FnOnce() -> Result<(), Error> + Send + 'static) -> Result<Event, Error> {
        let sent = self.pending.send((Box::new(wait), event.clone()));
        sent.map_err(|_| Error::internal("the device's thread has ended"))?;
        Ok(event)
    }

    /// Register the consumer only after its caller has released the
    /// buffer lock. Neither a pending copy nor a ready one runs arbitrary
    /// code on the device completion thread.
    fn delivery(&self, copied: Event, give: impl FnOnce(Then) + Send + 'static) -> Delivery {
        let calls = self.calls.clone();
        Box::new(move |then| {
            let done = Event::default();
            let end = done.clone();
            copied.on_over(move |result| {
                end.dispatch(result.map(|()| give(then)), |call| calls.issue(call));
            });
            done
        })
    }
}

impl Device {
    fn open(ordinal: usize) -> Result<Self, RuntimeError> {
        let gpu = Gpu::open(ordinal)?;
        // Its programs run one at a time, on `work`, so their workspaces may be one.
        gpu.share_workspace()?;
        let physical = Self::target(&gpu)?;
        // Retain one transfer variant per SM. Eviction releases the
        // cache's reference, leaving in-flight submissions independent.
        let layout_kernels = LayoutKernels::with_capacity(physical.sm_count as usize);
        Ok(Self {
            physical,
            layout_kernels,
            kind: gpu.context().device_name()?,
            limit: gpu.free_memory()?,
            work: Arc::new(Mutex::new(gpu.stream()?)),
            reads: Mutex::new(gpu.stream()?),
            external: gpu.context().new_stream()?,
            ends: Ends::new(ordinal)?,
            gpu,
        })
    }

    /// The event that is over once all that was put on `work`, which is this device's, has ended, and nothing holds the
    /// memory it used on its behalf. It fails where one of `after` does, which are events of this device from before.
    fn end_of(&self, work: &mut Stream, after: &[Event], part: Option<&Part>) -> Result<Event, Error> {
        let cancel = part.and_then(|part| part.cancel.clone());
        let watch = part.and_then(|part| part.watch.clone());
        let marker = Arc::new(Recorded(work.mark().map_err(failed)?));
        let (after, stream) = (after.to_vec(), Arc::clone(&self.work));
        self.ends.track(Event::from_producer(marker.clone()), move || {
            // Until both the marker and its dependencies complete a
            // transport failure can still invalidate the submission.
            let _watch = watch;
            let ended = marker.0.wait().and_then(|()| lock(&stream).release_finished()).map_err(failed);
            after.iter().try_for_each(Event::wait).and(ended)?;
            if cancel.as_ref().is_some_and(Cancellation::stopped) {
                return Err(rime_pjrt::exchange::left_alone());
            }
            Ok(())
        })
    }

    /// What to compile for it.
    fn target(gpu: &Gpu) -> Result<DeviceTarget, RuntimeError> {
        let context = gpu.context();
        let (major, minor) = context.compute_capability()?;
        let (driver_ptx_major, driver_ptx_minor) =
            driver_ptx_for_cuda_version(rime_runtime::driver_version()?);
        Ok(DeviceTarget {
            sm_major: major as u16,
            sm_minor: minor as u16,
            arch_suffix: ArchSuffix::Base,
            sm_count: context.multiprocessor_count()?,
            // No plan of Rime's depends on clocks.
            clock_mhz: 0,
            l2_bytes: gpu.l2_bytes()?,
            smem_per_block_optin: context.max_opt_in_shared_memory_per_block()?,
            driver_ptx_major,
            driver_ptx_minor,
        })
    }
}

/// Pick a common instruction set from compiler legality and the live
/// driver ceiling. Accelerated instructions require an exact device match.
/// Portable PTX can target an earlier instruction set on a newer processor.
fn compilation_device(devices: &[DeviceTarget]) -> Result<DeviceTarget, Error> {
    let Some(mut target) = devices.first().copied() else {
        return Err(Error::precondition("no CUDA device in the assignment"));
    };
    let cc = |d: &DeviceTarget| (d.sm_major, d.sm_minor);
    let identical = devices.iter().all(|d| cc(d) == cc(&target));
    for dev in &devices[1..] {
        target.sm_count = target.sm_count.min(dev.sm_count);
        target.smem_per_block_optin = target.smem_per_block_optin.min(dev.smem_per_block_optin);
        target.l2_bytes = target.l2_bytes.min(dev.l2_bytes);
        (target.driver_ptx_major, target.driver_ptx_minor) = (target.driver_ptx_major, target.driver_ptx_minor)
            .min((dev.driver_ptx_major, dev.driver_ptx_minor));
        (target.sm_major, target.sm_minor) = cc(&target).min(cc(dev));
    }
    if identical {
        let accelerated = DeviceTarget { arch_suffix: ArchSuffix::Accelerated, ..target };
        if rime_xla::loops::facts(&accelerated).is_ok() { return Ok(accelerated); }
    }
    let arch = target.sm_major * 10 + target.sm_minor;
    for floor in (0..=arch).rev() {
        let portable = DeviceTarget { sm_major: floor / 10, sm_minor: floor % 10, arch_suffix: ArchSuffix::Base, ..target };
        if rime_xla::loops::facts(&portable).is_ok() { return Ok(portable); }
    }
    Err(Error::unavailable(format!("no legal PTX instruction set for {devices:?}")))
}

impl Cuda {
    pub(crate) fn open() -> Result<Self, Error> {
        let count = Context::device_count()
            .map_err(|why| unavailable_driver_error(why, sys::cuda_driver_load_error()))?
            as usize;
        let driver = rime_runtime::driver_version()
            .map_err(|why| Error::unavailable(RuntimeError::from(why).to_string()))?;
        check_driver_floor(driver)?;
        let mut devices = Vec::with_capacity(count);
        let mut targets = Vec::with_capacity(count);
        for ordinal in 0..count {
            let device = Device::open(ordinal).map_err(failed)?;
            targets.push(device.physical);
            devices.push(Arc::new(device));
        }
        let first = compilation_device(&targets)?;
        // The actual available memory after each primary context was opened.
        let memory = devices.iter().map(|device| device.limit).min();
        let device_memory = devices
            .iter()
            .enumerate()
            .map(|(ordinal, device)| (ordinal as i64, device.limit))
            .collect();
        let mut target = Target {
            device: Some(first),
            model: devices[0].kind.clone(),
            devices: (0..count as i64).collect(),
            memory,
            device_memory,
            ..Target::default()
        };
        for (src, from) in devices.iter().enumerate() {
            for (dst, to) in devices.iter().enumerate() {
                if src != dst && from.gpu.can_write(&to.gpu).map_err(failed)? {
                    target.peers.insert((src as i64, dst as i64));
                }
            }
        }
        Ok(Self { target, devices, order: Arc::default() })
    }

    fn device(&self, device: i64) -> Result<&Arc<Device>, Error> {
        let device = self.devices.get(self.target.topology.local(device)?);
        device.ok_or_else(|| Error::not_found("there is no such CUDA device"))
    }
}

impl Backend for Cuda {
    fn name(&self) -> &str {
        PLATFORM_NAME
    }

    fn version(&self) -> &str {
        PLATFORM_VERSION
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn target_mut(&mut self) -> &mut Target { &mut self.target }

    fn kind(&self, id: i64) -> &str {
        self.device(id).map_or(&self.target.model, |d| &d.kind)
    }

    fn physical_target(&self, id: i64) -> Option<DeviceTarget> {
        self.device(id).map(|d| d.physical).ok().or(self.target.device)
    }

    fn compilation_target(&self, devices: &[i64]) -> Result<std::borrow::Cow<'_, Target>, Error> {
        if self.target.devices.len() != self.devices.len() {
            // Multi-process targets have already negotiated a common ISA.
            return Ok(std::borrow::Cow::Borrowed(&self.target));
        }
        let physical = devices.iter().map(|&id| self.device(id).map(|d| d.physical)).collect::<Result<Vec<_>, _>>()?;
        let device = compilation_device(&physical)?;
        let kind = self.device(devices[0])?.kind.as_str();
        if Some(device) == self.target.device && kind == self.target.model {
            return Ok(std::borrow::Cow::Borrowed(&self.target));
        }
        let mut assigned = self.target.clone();
        assigned.device = Some(device);
        assigned.model = kind.to_owned();
        Ok(std::borrow::Cow::Owned(assigned))
    }

    fn external_stream(&self, device: i64) -> Result<isize, Error> {
        Ok(self.device(device)?.external.cu_stream().expose_provenance() as isize)
    }

    /// What the driver says is free of the device, of all it has, and what a program can have of it.
    /// This process's tensors' memory, which its pool holds, of what they may have: what programs are compiled to fit.
    fn memory(&self, device: i64) -> Result<Option<Held>, Error> {
        let device = self.device(device)?;
        let ws = device.gpu.workspace_memory();
        let held = device.gpu.pool_held().map_err(failed)?;
        let limit = device.limit;
        let pool = Some((held.reserved, held.reserved_most));
        let reserved =
            (device.gpu.has_shared_workspace() || ws.peak_mapped > 0).then_some((ws.mapped, ws.peak_mapped));
        Ok(Some(Held {
            in_use: ws.pool_live,
            peak: Some(ws.peak_pool),
            limit: Some(limit),
            pool,
            reserved,
            peak_allocated: Some(ws.peak_total),
        }))
    }

    fn clear_memory_stats(&self, device: i64) -> Result<(), Error> {
        self.device(device)?.gpu.clear_memory_stats().map_err(failed)
    }

    fn allocate(&self, device: i64, space: Space, bytes: usize) -> Result<Arc<dyn Memory>, Error> {
        let device = Arc::clone(self.device(device)?);
        let dims = [bytes as u64];
        // CUDA has no memory of no bytes.
        // Whoever asks for memory writes all of it before anything reads it.
        let tensor = (bytes > 0).then(|| match space {
            Space::Device => device.gpu.uninitialized(&mut lock(&device.work), BufferDType::U8, &dims),
            Space::PinnedHost => device.gpu.pinned(BufferDType::U8, &dims),
        });
        let tensor = tensor.transpose().map_err(failed)?;
        Ok(Arc::new(CudaMemory { tensor, device }))
    }

    fn allocate_from_host(&self, device: i64, space: Space, bytes: &[u8]) -> Result<(Arc<dyn Memory>, Event), Error> {
        let device = Arc::clone(self.device(device)?);
        if bytes.is_empty() {
            return Ok((Arc::new(CudaMemory { tensor: None, device }), Event::over(Ok(()))));
        }
        let dims = [bytes.len() as u64];
        if space == Space::PinnedHost {
            let tensor = device.gpu.pinned_from_host(BufferDType::U8, &dims, bytes).map_err(failed)?;
            return Ok((Arc::new(CudaMemory { tensor: Some(tensor), device }), Event::over(Ok(()))));
        }
        let mut work = lock(&device.work);
        let tensor = device.gpu.from_host(&mut work, BufferDType::U8, &dims, bytes).map_err(failed)?;
        let ready = device.end_of(&mut work, &[], None)?;
        drop(work);
        Ok((Arc::new(CudaMemory { tensor: Some(tensor), device }), ready))
    }

    /// The device's memory there, which another owns: the device's work waits for what is on the other's `stream` so far.
    #[allow(unsafe_code)]
    fn view(
        &self,
        (device, _): (i64, Space),
        (address, bytes): (u64, usize),
        release: Release,
        stream: Option<u64>,
    ) -> Result<(Arc<dyn Memory>, Event), Error> {
        let device = Arc::clone(self.device(device)?);
        if !validate_foreign_device_span(address, bytes) {
            return Err(Error::invalid(format!(
                "invalid foreign CUDA device buffer span ({address:#x}, {bytes} bytes)"
            )));
        }
        let context = Arc::clone(device.gpu.context());
        let owner = Arc::new(Foreign {
            address, bytes, context, release: Mutex::new(Some(release)), calls: device.ends.calls.clone(),
        });
        // CUDA has no memory of no bytes: nothing holds the other's, which is let go of at once.
        let tensor = (bytes > 0).then(move || {
            let storage = RawDeviceBuffer::foreign(owner, bytes);
            // SAFETY: the memory is its owner's to give, and here only this tensor reaches it.
            unsafe { Tensor::from_storage(BufferDType::U8, &[bytes as u64], storage) }
        });
        let tensor = tensor.transpose().map_err(failed)?;
        let mut work = lock(&device.work);
        if let Some(stream) = stream {
            let stream: sys::CUstream = std::ptr::with_exposed_provenance_mut(stream as usize);
            // SAFETY: the caller gave a stream of the device's primary context, which its work is of.
            unsafe { work.wait_for(stream) }.map_err(failed)?;
        }
        let ready = device.end_of(&mut work, &[], None)?;
        drop(work);
        Ok((Arc::new(CudaMemory { tensor, device }), ready))
    }

    fn duplicate(
        &self,
        memory: &Arc<dyn Memory>,
        (device, space): (i64, Space),
        after: &Event,
    ) -> Result<(Arc<dyn Memory>, Event), Error> {
        let target = self.device(device)?;
        let Some(from) = memory.as_any().downcast_ref::<CudaMemory>() else {
            return through_host(self, memory, (device, space), after);
        };
        let Some(tensor) = &from.tensor else {
            return Ok((self.allocate(device, space, 0)?, after.clone()));
        };
        if !Arc::ptr_eq(&from.device, target) {
            // A cross-stream wait between two ranks of one collective
            // could put its missing participant behind the wait. Order
            // both endpoints with whole multi-rank submissions first.
            let _order = lock(&self.order.primary);
            // Acquire streams in device order even on simultaneous opposite copies.
            let (mut source, mut dest) = if from.device.gpu.context().cu_device() < target.gpu.context().cu_device() {
                (lock(&from.device.work), lock(&target.work))
            } else {
                let dest = lock(&target.work);
                (lock(&from.device.work), dest)
            };
            let pinned = space == Space::PinnedHost;
            let copy = target.gpu.from_peer(&mut dest, &mut source, tensor, pinned).map_err(failed)?;
            let sent = from.device.end_of(&mut source, std::slice::from_ref(after), None)?;
            let ready = target.end_of(&mut dest, &[sent], None)?;
            let memory = CudaMemory { tensor: Some(copy), device: Arc::clone(target) };
            return Ok((Arc::new(memory), ready));
        }
        let copy = self.allocate(device, space, memory.len())?;
        let into = copy.as_any().downcast_ref::<CudaMemory>().and_then(|copy| copy.tensor.as_ref());
        let into = into.ok_or_else(|| Error::internal("a copy of a device's memory has none"))?;
        let mut work = lock(&target.work);
        tensor.copy_into(&mut work, into).map_err(failed)?;
        let ready = target.end_of(&mut work, std::slice::from_ref(after), None)?;
        Ok((copy, ready))
    }

    fn relayout(
        &self, memory: &Arc<dyn Memory>, transfer: &LayoutTransfer, (device, space): (i64, Space), after: &Event,
    ) -> Result<(Arc<dyn Memory>, Event), Error> {
        let owner = self.device(device)?;
        let source = memory.as_any().downcast_ref::<CudaMemory>()
            .filter(|m| Arc::ptr_eq(&m.device, owner))
            .ok_or_else(|| Error::invalid("layout conversion source is on another device"))?;
        let output = self.allocate(device, space, transfer.bytes())?;
        if transfer.bytes() == 0 { return Ok((output, after.clone())); }
        let from = source.tensor.as_ref().ok_or_else(|| Error::internal("empty layout source"))?;
        let to = output.as_any().downcast_ref::<CudaMemory>().and_then(|m| m.tensor.as_ref())
            .ok_or_else(|| Error::internal("empty layout destination"))?;
        let ty = transfer.word(from.storage().cu_deviceptr(), to.storage().cu_deviceptr());
        let kernel = owner.layout_kernels.get_or_build((transfer.clone(), ty), || {
            let target = compilation_device(&[owner.physical])?;
            let code = rime_xla::loops::compile_loops(&transfer.loops(ty), &target)
                .map_err(|e| Error::internal(e.to_string()))?.kernel;
            #[allow(unsafe_code)]
            // SAFETY: the same certified emission supplies both PTX and ABI.
            unsafe { LoadedKernel::load_ptx(
                &owner.gpu, &code.ptx_text, &code.symbol, &code.formal_abi, code.module.target_sm,
            ) }.map_err(failed)
        })?;
        let view = |tensor: &Tensor, bytes: usize| {
            let words = bytes as u64 / ty.bytes();
            let dtype = rime_xla::loops::Buffer { ty, count: words }.contract().dtype;
            tensor.view(dtype, &[words]).map_err(failed)
        };
        let (from, to) = (view(from, memory.len())?, view(to, transfer.bytes())?);
        let launch = kernel.launch(&[&from], &[&to], &[]).map_err(failed)?;
        let mut stream = lock(&owner.work);
        stream.run(launch).map_err(failed)?;
        let ready = owner.end_of(&mut stream, std::slice::from_ref(after), None)?;
        Ok((output, ready))
    }

    fn copy_active(
        &self, memory: &Arc<dyn Memory>, runs: rime_pjrt::client::ActiveRuns,
        (device, space): (i64, Space), after: &Event,
    ) -> Result<(Arc<dyn Memory>, Event), Error> {
        let target = self.device(device)?;
        let from = memory.as_any().downcast_ref::<CudaMemory>()
            .filter(|m| Arc::ptr_eq(&m.device, target))
            .ok_or_else(|| Error::invalid("live copy needs source memory on the assigned device"))?;
        let dst = self.allocate(device, space, runs.destination_bytes())?;
        if runs.destination_bytes() == 0 { return Ok((dst, after.clone())); }
        let into = dst.as_any().downcast_ref::<CudaMemory>()
            .and_then(|dst| dst.tensor.as_ref())
            .ok_or_else(|| Error::internal("padded device allocation has no tensor"))?;
        let mut work = lock(&target.work);
        // An empty source implies no live run. In that case only the
        // destination participates in the stream submission.
        from.tensor.as_ref().unwrap_or(into).copy_active(&mut work, into, runs).map_err(failed)?;
        let ready = target.end_of(&mut work, std::slice::from_ref(after), None)?;
        Ok((dst, ready))
    }

    fn load(&self, compiled: Arc<Compiled>, team: Team) -> Result<Arc<dyn Loaded>, Error> {
        let devices = team.local_devices().map(|device| self.device(device).cloned()).collect::<Result<_, _>>()?;
        let ffi = rime_pjrt::ffi::CompiledFfi::instantiate(&compiled, true)?;
        let program = CudaProgram::load(&compiled, devices, self.order.clone(), &team, 0, &ffi)?;
        if program.reentrant {
            let code_bytes = program.code_bytes();
            let devices = program.parts.iter().map(|part| part.device.clone()).collect();
            Ok(Arc::new(Interactive {
                compiled,
                devices,
                team,
                order: self.order.clone(),
                code_bytes,
                ffi,
                idle: Mutex::new(vec![(0, program)]),
            }))
        } else {
            Ok(Arc::new(program))
        }
    }
}

/// Memory on a device, as bytes. Every kernel sees it as the ABI it has says.
struct CudaMemory {
    /// `None` where it is no bytes.
    tensor: Option<Tensor>,
    device: Arc<Device>,
}

/// Memory of a device that another owns, let go of by `release` once nothing here holds it.
struct Foreign {
    address: sys::CUdeviceptr,
    bytes: usize,
    context: Arc<Context>,
    release: Mutex<Option<Release>>,
    calls: Calls,
}

#[allow(unsafe_code)]
// SAFETY: its owner gave its `bytes` bytes from `address` on, in `context`, until `release` runs.
unsafe impl DeviceAllocation for Foreign {
    fn device_ptr(&self) -> sys::CUdeviceptr {
        self.address
    }

    fn len_bytes(&self) -> usize {
        self.bytes
    }

    fn context(&self) -> Arc<Context> {
        Arc::clone(&self.context)
    }
}

impl Drop for Foreign {
    fn drop(&mut self) {
        if let Some(release) = self.release.get_mut().unwrap_or_else(PoisonError::into_inner).take() {
            // The last lease may be retiring under the submission lock.
            self.calls.issue(release);
        }
    }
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
        self.device.end_of(&mut work, &[], None)
    }

    fn read(&self, at: usize, into: &mut [u8]) -> Result<(), Error> {
        if into.is_empty() {
            return Ok(());
        }
        let tensor = self.tensor.as_ref().ok_or_else(|| Error::invalid("a read past an empty buffer"))?;
        let mut stream = lock(&self.device.reads);
        if tensor.copy_pinned_to_host(&mut stream, at, into).map_err(failed)? {
            return Ok(());
        }
        let staging = self.device.gpu.transfer_staging(into.len()).map_err(failed)?;
        staging.copy_from(&mut stream, tensor, at, into.len()).map_err(failed)?;
        stream.synchronize().map_err(failed)?;
        #[allow(unsafe_code)]
        // SAFETY: the stream has completed the copy of exactly these bytes.
        into.copy_from_slice(unsafe { staging.bytes(into.len()) });
        Ok(())
    }

    /// The copy goes on the device's work, after what makes the bytes and before what comes later, into pinned memory
    /// of the host, and the device's thread that says when work ends gives them to `then` once it has.
    fn start_read(&self, at: usize, len: usize, after: &Event) -> Result<Delivery, Error> {
        let after = after.clone();
        if len == 0 {
            return Ok(self.device.ends.delivery(after, |then| then(&[])));
        }
        let tensor = self.tensor.as_ref().ok_or_else(|| Error::invalid("a read past an empty buffer"))?;
        // For an already-ready `pinned_host` buffer (`after.is_ok()`, after `end_of` released any
        // prior `work` write lease), lease the pinned source directly without touching the main
        // `device.work` submission lock, syncing, or double-copying through an intermediate Vec.
        // Deliver synchronously inside `Delivery` (outside `Buffer::memory`'s lock) and drop the
        // lease immediately before returning `Event::over(Ok(()))` so subsequent writes/donations
        // after `read_then` returns never race a background thread.
        if tensor.is_pinned_host() && after.is_ok() {
            match tensor.try_lease_pinned_read(at, len) {
                Ok(Some(lease)) => {
                    return Ok(Box::new(move |then| {
                        then(lease.as_slice());
                        drop(lease);
                        Event::over(Ok(()))
                    }));
                }
                Ok(None)
                | Err(RuntimeError::Driver(DriverError(sys::cudaError_enum_CUDA_ERROR_NOT_READY))) => {}
                Err(err) => return Err(failed(err)),
            }
        }
        let staging = self.device.gpu.transfer_staging(len).map_err(failed)?;
        let mut work = lock(&self.device.work);
        staging.copy_from(&mut work, tensor, at, len).map_err(failed)?;
        let marker = work.mark().map_err(failed)?;
        drop(work);
        let device = Arc::clone(&self.device);
        let copied = self.device.ends.add(move || {
            // What made them ended before, as it was put on the work before.
            let copied = marker.wait().map_err(failed).and_then(|()| after.wait());
            lock(&device.work).release_finished().map_err(failed)?;
            copied
        })?;
        Ok(self.device.ends.delivery(copied, move |then| {
            #[allow(unsafe_code)]
            // SAFETY: the copy into it is done: the work is past the marker after it.
            let bytes = unsafe { staging.bytes(len) };
            then(bytes);
        }))
    }

    fn address(&self) -> u64 {
        self.tensor.as_ref().map_or(0, |tensor| tensor.storage().cu_deviceptr())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Each active invocation owns the mutable graph, staging buffer,
/// workspace and rank workers it can reenter. Reuse an idle invocation
/// without holding the pool lock while compiling, replaying or calling out.
struct Interactive {
    team: Team,
    compiled: Arc<Compiled>,
    devices: Vec<Arc<Device>>,
    order: Arc<Order>,
    code_bytes: usize,
    ffi: Arc<rime_pjrt::ffi::CompiledFfi>,
    idle: Mutex<Vec<(u64, CudaProgram)>>,
}

impl Loaded for Interactive {
    fn run(&self, runs: Vec<Run>, mut invocation: Invocation) -> Result<Vec<Event>, Error> {
        let (instance, available) = if self.team.distributed() {
            let mut candidates = std::mem::take(&mut *lock(&self.idle));
            let ids: Vec<_> = candidates.iter().map(|(id, _)| *id).collect();
            let instance = match invocation.instance(&ids) {
                Ok(instance) => instance,
                Err(why) => {
                    lock(&self.idle).extend(candidates);
                    return Err(why);
                }
            };
            let chosen = ids.iter().position(|&id| id == instance).map(|i| candidates.swap_remove(i).1);
            lock(&self.idle).extend(candidates);
            (instance, chosen)
        } else {
            (0, lock(&self.idle).pop().map(|(_, program)| program))
        };
        let global = invocation.transfers(&self.team);
        let program = match available {
            Some(program) => program,
            None => CudaProgram::load(
                &self.compiled,
                self.devices.clone(),
                self.order.clone(),
                &self.team,
                instance,
                &self.ffi,
            )
            .inspect_err(|_| { if let Some(owners) = &global { owners.fail(); } })?,
        };
        let result = program.submit(runs, global);
        if result.is_ok() {
            lock(&self.idle).push((instance, program));
        }
        result
    }

    fn code_bytes(&self) -> usize { self.code_bytes }

    fn has_external_calls(&self) -> bool { !self.ffi.is_empty() }
}

struct CudaProgram {
    parts: Arc<[Part]>,
    order: Arc<Order>,
    workers: Option<Arc<Mutex<Vec<Launcher>>>>,
    hosted: bool,
    /// True when host callbacks (`Transfer` or uncaptured `Piece::External`) or distributed/multi-rank
    /// hosted cuts require `Interactive` per-invocation pooling. Single-rank deferred conditional
    /// captures with zero host callbacks load directly as `CudaProgram`.
    reentrant: bool,
}

/// What one device does of a program, as one CUDA graph whose arguments and results are named each time it runs.
struct Part {
    device: Arc<Device>,
    /// Keep failure notification live through the last asynchronous marker.
    watch: Option<Arc<dyn Send + Sync>>,
    /// Immutable presence of host callbacks (`Transfer` or uncaptured `Piece::External`).
    has_host_work: bool,
    hosted: bool,
    /// `None` where there is nothing to do.
    graph: Option<Mutex<Graph>>,
    /// Available without locking the graph being submitted.
    cancel: Option<Cancellation>,
    /// What it exchanges tensors through.
    joined: Vec<Communicator>,
    /// For each argument of the graph, the argument or result of the program that it is.
    given: Vec<Given>,
    code_bytes: usize,
    /// Per-stage active-CTA evaluators patched into `DynamicWorkHeader` on each replay.
    stage_tiles: Vec<StageTilesPlan>,
    direct_tiles: Vec<StageTilesPlan>,
    loop_slot: Option<usize>,
    work_inputs: HashMap<WorkField, usize>,
    /// Offset of each distinct cache row map in the graph's auxiliary table.
    cache_rows: RowTables,
    /// Pre-allocated scratch for zero-allocation derived-gate `DimExpr` evaluation (`> 64` nodes).
    eval_scratch: Mutex<Vec<i64>>,
    /// Monotonic replay sequence number written into `DynamicWorkHeader::step_seq`.
    step_seq: AtomicU64,
}

/// Per-execution metadata forwarded to GPU FFI custom calls through `Host::user_context`.
struct RunEnv {
    run_id: i64,
    context: Option<Arc<rime_pjrt::ffi::ExecutionContext>>,
}

/// A run's transfers, as the runtime calls its host.
struct Through<'t> {
    transfers: Option<&'t dyn Transfers>,
    env: RunEnv,
    failure: Cell<Option<Error>>,
}

impl Through<'_> {
    fn failed(&self, why: Error) -> String {
        let message = why.message.clone();
        self.failure.set(Some(why));
        message
    }
}

impl Host for Through<'_> {
    fn send(&self, channel: i64, bytes: &[u8]) -> Result<(), String> {
        let Some(transfers) = self.transfers else {
            return Err(self.failed(Error::invalid(format!(
                "a program that transfers on channel {channel} is run with no transfers"
            ))));
        };
        transfers.send(channel, bytes).map_err(|why| self.failed(why))
    }

    fn receive(&self, channel: i64, into: &mut [u8]) -> Result<(), String> {
        let Some(transfers) = self.transfers else {
            return Err(self.failed(Error::invalid(format!(
                "a program that transfers on channel {channel} is run with no transfers"
            ))));
        };
        transfers.receive(channel, into).map_err(|why| self.failed(why))
    }

    fn user_context(&self) -> Option<&(dyn Any + Send + Sync)> {
        Some(&self.env)
    }
}

/// Stream-ordered CUDA pool scratch allocator passed into `XLA_FFI_DeviceMemory_Allocate`/`Free`.
fn validate_scratch_align(alignment: usize) -> Result<usize, Error> {
    let align = alignment.max(1);
    if !align.is_power_of_two() {
        return Err(Error::invalid(format!("unsupported scratch alignment {align}")));
    }
    Ok(align)
}

fn align_scratch_ptr(raw: u64, align: usize) -> Result<u64, Error> {
    let mask = (align as u64) - 1;
    raw.checked_add(mask)
        .map(|sum| sum & !mask)
        .ok_or_else(|| Error::internal("FFI scratch pointer alignment overflows"))
}

/// Graph-owned fixed scratch allocator for stream-captured (`COMMAND_BUFFER_COMPATIBLE`) GPU FFI
/// calls. Allocates off the capture stream via `Gpu::uninitialized` + `Stream::synchronize()` so
/// captured child graphs contain zero `CU_GRAPH_NODE_TYPE_MEM_ALLOC`/`MEM_FREE` nodes (remaining
/// cloneable on CUDA 12.8+ and across unrolled turns) and retains every backing `Tensor` with the
/// callback until `Run` drops after `cuGraphExecDestroy`.
struct CapturedScratch {
    state: Mutex<CapturedScratchState>,
    gpu: Gpu,
}

#[derive(Default)]
struct CapturedScratchState {
    retained: Vec<Tensor>,
    reusable: Vec<Tensor>,
    stream: Option<Stream>,
    active: HashSet<u64>,
}

impl CapturedScratch {
    fn new(gpu: Gpu) -> Self {
        Self { state: Mutex::default(), gpu }
    }

    /// Moves buffers retained by the previous capture into `reusable` so in-place recaptures on
    /// alternating argument addresses reuse stable graph-owned buffers in stream order instead of
    /// allocating a fresh GPU `Tensor` on every step.
    fn begin_capture(&self) {
        let mut state = lock(&self.state);
        state.active.clear();
        let prev = std::mem::take(&mut state.retained);
        state.reusable.extend(prev);
    }

    fn alloc_synced(gpu: &Gpu, stream: &mut Stream, bytes: usize) -> Result<Tensor, Error> {
        let len = u64::try_from(bytes).map_err(|_| Error::invalid("FFI scratch allocation size overflows"))?;
        let tensor = gpu.uninitialized(stream, BufferDType::U8, &[len]).map_err(failed)?;
        stream.synchronize().map_err(failed)?;
        Ok(tensor)
    }
}

impl rime_pjrt::ffi::ScratchAllocator for CapturedScratch {
    fn allocate(&self, size: usize, alignment: usize) -> Result<u64, Error> {
        if size == 0 {
            return Ok(0);
        }
        let align = validate_scratch_align(alignment)?;
        let mask = (align as u64) - 1;
        let mut state = lock(&self.state);
        // Best-fit reuse from prior-capture buffers (never aliasing allocations within the same
        // capture, and stream-ordered strictly after the previous graph launch).
        let mut best: Option<(usize, u64, u64)> = None;
        for (idx, tensor) in state.reusable.iter().enumerate() {
            let raw = tensor.storage().cu_deviceptr();
            let cap = tensor.storage().len_bytes() as u64;
            if let Ok(aligned) = align_scratch_ptr(raw, align)
                && let Some(pad) = aligned.checked_sub(raw)
                && let Some(need) = pad.checked_add(size as u64)
                && need <= cap
                && best.is_none_or(|(_, best_cap, _)| cap < best_cap)
            {
                best = Some((idx, cap, aligned));
            }
        }
        if let Some((idx, _, aligned)) = best {
            let tensor = state.reusable.swap_remove(idx);
            state.active.insert(aligned);
            state.retained.push(tensor);
            return Ok(aligned);
        }
        if state.stream.is_none() {
            state.stream = Some(self.gpu.stream().map_err(failed)?);
        }
        let stream = state.stream.as_mut().expect("initialized scratch stream");
        let alloc_over = |stream: &mut Stream| -> Result<(Tensor, u64), Error> {
            let over = size
                .checked_add(align - 1)
                .ok_or_else(|| Error::invalid("FFI scratch allocation size overflows"))?;
            let tensor = Self::alloc_synced(&self.gpu, stream, over)?;
            let aligned = align_scratch_ptr(tensor.storage().cu_deviceptr(), align)?;
            Ok((tensor, aligned))
        };
        let (tensor, aligned) = if align <= 256 {
            let tensor = Self::alloc_synced(&self.gpu, stream, size)?;
            let raw = tensor.storage().cu_deviceptr();
            if raw & mask == 0 {
                (tensor, raw)
            } else {
                drop(tensor);
                alloc_over(stream)?
            }
        } else {
            alloc_over(stream)?
        };
        state.active.insert(aligned);
        state.retained.push(tensor);
        Ok(aligned)
    }

    fn free(&self, ptr: u64, _size: usize) -> Result<(), Error> {
        if ptr == 0 {
            return Ok(());
        }
        let mut state = lock(&self.state);
        if !state.active.remove(&ptr) {
            return Err(Error::invalid("FFI scratch free of untracked device pointer"));
        }
        // Keep the backing `Tensor` alive in `state.retained` until `Run` drops after `cuGraphExecDestroy`.
        Ok(())
    }
}

struct CudaScratch {
    context: Arc<Context>,
    device: i32,
    stream: sys::CUstream,
    pool: sys::CUmemoryPool,
    /// Maps returned aligned device address -> raw pool allocation address.
    live: Mutex<HashMap<u64, u64>>,
}

#[allow(unsafe_code)]
// SAFETY: `CUstream` and `CUmemoryPool` handles are thread-safe CUDA driver handles; `context` is
// bound before every driver call and `live` is mutex-guarded.
unsafe impl Send for CudaScratch {}
#[allow(unsafe_code)]
// SAFETY: same as `Send`.
unsafe impl Sync for CudaScratch {}

impl CudaScratch {
    #[allow(unsafe_code)]
    fn bind_context(&self) -> Result<(), Error> {
        // SAFETY: `self.context` is live for the duration of this scratch allocator.
        unsafe { sys::cuCtxSetCurrent(self.context.cu_ctx()) }.result().map_err(|e| failed(e.into()))
    }

    #[allow(unsafe_code)]
    fn alloc_raw(&self, bytes: usize) -> Result<u64, Error> {
        let mut ptr: sys::CUdeviceptr = 0;
        // SAFETY: `self.context` is current and `self.pool`/`self.stream` belong to it.
        let res = unsafe { sys::cuMemAllocFromPoolAsync(&raw mut ptr, bytes, self.pool, self.stream) }.result();
        if let Err(err) = res {
            let runtime_err = if err == DriverError(sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY) {
                RuntimeError::OutOfMemory { device: self.device, bytes: bytes as u64, host: false }
            } else {
                RuntimeError::Driver(err)
            };
            return Err(failed(runtime_err));
        }
        Ok(ptr)
    }
    #[allow(unsafe_code)]
    fn alloc_over_aligned(&self, size: usize, align: usize) -> Result<(u64, u64), Error> {
        let alloc_size = size
            .checked_add(align - 1)
            .ok_or_else(|| Error::invalid("FFI scratch allocation size overflows"))?;
        let raw = self.alloc_raw(alloc_size)?;
        let Ok(aligned) = align_scratch_ptr(raw, align) else {
            // SAFETY: `raw` was just allocated from `self.pool` on `self.stream`.
            let _ = unsafe { sys::cuMemFreeAsync(raw, self.stream) };
            return Err(Error::internal("FFI scratch pointer alignment overflows"));
        };
        Ok((raw, aligned))
    }
}

impl rime_pjrt::ffi::ScratchAllocator for CudaScratch {
    #[allow(unsafe_code)]
    fn allocate(&self, size: usize, alignment: usize) -> Result<u64, Error> {
        if size == 0 {
            return Ok(0);
        }
        let align = validate_scratch_align(alignment)?;
        let mask = (align as u64) - 1;
        self.bind_context()?;
        // CUDA memory pools natively guarantee >= 256-byte alignment; over-allocate only when a
        // larger alignment is requested or the underlying pool returns an under-aligned pointer.
        let (raw, aligned) = if align <= 256 {
            let raw = self.alloc_raw(size)?;
            if raw & mask == 0 {
                (raw, raw)
            } else {
                // SAFETY: `raw` was just allocated from `self.pool` on `self.stream`.
                let _ = unsafe { sys::cuMemFreeAsync(raw, self.stream) };
                self.alloc_over_aligned(size, align)?
            }
        } else {
            self.alloc_over_aligned(size, align)?
        };
        lock(&self.live).insert(aligned, raw);
        Ok(aligned)
    }

    #[allow(unsafe_code)]
    fn free(&self, ptr: u64, _size: usize) -> Result<(), Error> {
        if ptr == 0 {
            return Ok(());
        }
        let mut live = lock(&self.live);
        let raw = *live
            .get(&ptr)
            .ok_or_else(|| Error::invalid("FFI scratch free of untracked device pointer"))?;
        self.bind_context()?;
        // SAFETY: `raw` is tracked in `self.live` on `self.context`/`self.pool` and freed stream-ordered.
        unsafe { sys::cuMemFreeAsync(raw, self.stream) }.result().map_err(|e| failed(e.into()))?;
        live.remove(&ptr);
        Ok(())
    }
}

impl Drop for CudaScratch {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        let leaked = std::mem::take(self.live.get_mut().unwrap_or_else(PoisonError::into_inner));
        if leaked.is_empty() {
            return;
        }
        if self.bind_context().is_err() {
            return;
        }
        for raw in leaked.into_values() {
            // SAFETY: stream-ordered release of any scratch allocation the handler failed to free.
            let _ = unsafe { sys::cuMemFreeAsync(raw, self.stream) };
        }
    }
}

#[derive(Clone, Copy)]
enum Given {
    Input(usize),
    Output(usize),
}

// A replay patches one vector per (cache layout, batch capacity).
// Equal layouts with unequal capacities need different sentinel tails.
type RowTables = BTreeMap<(rime_runtime::rime_graph::placement::CacheRows, usize), u32>;

/// Every graph edge initially carries bytes, including copies of live
/// counters into results. The consuming kernel or control op types them.
fn live_input(step: &mut Step, tensor: &Shaped, cache: &RowTables) -> Result<Option<Value>, RuntimeError> {
    let value = match tensor.constant {
        Some(Constant::Work(WorkField::Rows)) => step.dynamic_work_rows_view()?,
        Some(Constant::Work(WorkField::Destinations(rows))) => {
            let count = tensor.shape.count();
            let index = cache[&(rows, count)];
            step.dynamic_work_aux_view(index, count as u32, BufferDType::U32)?
        }
        Some(Constant::Work(field)) => {
            let header = step.dynamic_work_header()?;
            let (offset, words) = match field {
                WorkField::BranchSelector => (dynamic_work::OFF_BRANCH_SELECTOR, 1),
                WorkField::LoopPasses => (dynamic_work::OFF_LOOP_PASSES, 1),
                WorkField::EarlyExit => (dynamic_work::OFF_EARLY_EXIT_MASK, 1),
                WorkField::DecodeSteps => (dynamic_work::OFF_DECODE_STEPS, 1),
                WorkField::MoeCounts => (dynamic_work::OFF_MOE_ACTIVE_TOKENS, 2),
                WorkField::Rows | WorkField::Destinations(_) => unreachable!(),
            };
            step.dynamic_work_words(header, offset.into(), words)?
        }
        Some(Constant::LoopPasses(_)) => {
            let header = step.dynamic_work_header()?;
            step.dynamic_work_field(header, dynamic_work::OFF_LOOP_PASSES.into())?
        }
        Some(Constant::DynamicDim(slot)) => {
            let dtype = if tensor.shape.element == Element::U32 { BufferDType::U32 } else { BufferDType::S32 };
            step.dynamic_work_word(dynamic_work::WorkSource::Auxiliary(slot as u32), dtype)?
        }
        Some(Constant::StageTiles(stage)) => step.dynamic_work_word(dynamic_work::WorkSource::Stage(stage as u32), BufferDType::U32)?,
        _ => return Ok(None),
    };
    step.view(value, BufferDType::U8, &[tensor.shape.bytes() as u64]).map(Some)
}

impl Part {
    /// Makes the part of the device that `peer` is, once those of all others are as far.
    fn load(
        compiled: &Compiled,
        device: Arc<Device>,
        peer: &Peer<'_>,
        remote: Option<&ProcessLoss>,
        load_workers: usize,
        ffi: &rime_pjrt::ffi::CompiledFfi,
    ) -> Result<Self, Error> {
        // Release physical workspace pages left idle by previously run executables (such as a
        // cached initializer) before compiling and loading another program on this device.
        device.gpu.trim_workspace().map_err(failed)?;
        // Not the stream programs run on, which nothing is to wait for as long as this takes.
        let mut stream = device.gpu.stream().map_err(failed)?;
        let placements = compiled.schedule.for_rank(peer.own())
            .ok_or_else(|| Error::invalid("the program has no placement for this device"))?;
        let mut step = Step::new()
            .serial_placement()
            .flatten_counted_loops()
            .with_placement(placements.to_vec());
        let mut work_inputs = HashMap::new();
        let mut cache_rows = RowTables::new();
        for tensor in &compiled.tensors {
            if let Some(Constant::Work(field)) = tensor.constant {
                if !field.accepts(&tensor.shape) {
                    return Err(Error::invalid(format!("invalid work field {field:?} shape")));
                }
                let size = tensor.shape.count();
                if let WorkField::Destinations(rows) = field {
                    cache_rows.insert((rows, size), 0);
                } else if work_inputs.insert(field, size).is_some_and(|old| old != size) {
                    return Err(Error::invalid(format!("inconsistent work field {field:?} shape")));
                }
            }
        }
        let mut aux = u32::try_from(compiled.program.dynamic_inputs.len())
            .map_err(|_| Error::invalid("too many extent words"))?;
        for (&(_, size), index) in &mut cache_rows {
            let length = u32::try_from(size).map_err(|_| Error::invalid("cache update count exceeds u32"))?;
            *index = aux;
            aux = aux.checked_add(length).ok_or_else(|| Error::invalid("cache row table exceeds device index range"))?;
        }
        let decode_rows = work_inputs.get(&WorkField::Rows).copied().unwrap_or(0) / 3;
        if !compiled.program.dynamic_inputs.is_empty() || !compiled.stage_tiles.is_empty() || !work_inputs.is_empty() || !cache_rows.is_empty() {
            step.dynamic_work_header_with(DynamicWorkTables {
                rows: u32::try_from(decode_rows).map_err(|_| Error::invalid("row table exceeds device index range"))?,
                stages: u32::try_from(compiled.stage_tiles.len()).map_err(|_| Error::invalid("too many stage words"))?,
                aux,
            }).map_err(failed)?;
        }
        let mut loop_slot = None;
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
        let mut inside = vec![false; compiled.tensors.len()];
        for_each(&compiled.steps, &mut |step| {
            if let Action::Loop { own, .. } = &step.action {
                for &slot in own { inside[slot] = true; }
            }
        });
        for (tensor, value) in values.iter_mut().enumerate().filter(|(tensor, _)| bytes(*tensor) > 0) {
            if let Some(live) = live_input(&mut step, &compiled.tensors[tensor], &cache_rows).map_err(failed)? {
                if let Some(Constant::LoopPasses(slot)) = compiled.tensors[tensor].constant {
                    loop_slot = Some(slot);
                }
                *value = Some(live);
            } else if let Some(content) = compiled.tensors[tensor].content(peer.own(), compiled.program.partitions)? {
                let constant = device.gpu.from_host(&mut stream, BufferDType::U8, &[bytes(tensor)], &content);
                *value = Some(step.tensor(&constant.map_err(failed)?));
            } else if value.is_none() && compiled.tensors[tensor].space == Space::PinnedHost {
                // What the program offloads, which the executable holds in the host's memory, where kernels reach it.
                let held = device.gpu.pinned(BufferDType::U8, &[bytes(tensor)]).map_err(failed)?;
                *value = Some(step.tensor(&held));
            } else if value.is_none() && !inside[tensor] && compiled.tensors[tensor].within.is_none() {
                *value = Some(step.workspace(BufferDType::U8, &[bytes(tensor)]).map_err(failed)?);
            }
        }
        // By their ABIs, which hold a digest of the code, in the program's order. Kernels that do different things may
        // have one symbol.
        let mut seen = HashSet::new();
        let mut kernels: Vec<(_, &Launch)> = Vec::new();
        for_each(&compiled.steps, &mut |step| {
            if let Action::Launch(kernel) = &step.action {
                for launch in &kernel.launches {
                    if seen.insert(&launch.code.abi) {
                        kernels.push((&launch.code.abi, launch));
                    }
                }
            }
        });
        let code_bytes = kernels.iter().map(|(_, launch)| launch.code.ptx.len()).sum();
        let loaded = load_kernels(&device.gpu, kernels, load_workers)?;
        let joined = join(compiled, &device.gpu, peer, remote)?;
        let mut custom_iter = ffi.steps().iter();
        let mut writer = Writer {
            kernel: &|launch| &loaded[&launch.code.abi],
            gpu: device.gpu.clone(),
            own: peer.own(),
            joined: &joined,
            tensors: &compiled.tensors,
            custom_calls: &mut custom_iter,
        };
        writer.add(&mut step, &compiled.steps, &mut values).map_err(failed)?;
        let has_host_work = step.has_host_work();
        let mut hosted = has_host_work;
        let writes = compiled.steps.iter().any(|step| step.writes.iter().any(|tensor| bytes(*tensor) > 0));
        let graph = if writes || hosted || step.has_captured_externals() {
            let graph = if compiled.communicates() {
                device.gpu.compile_among(&mut stream, step, exchange_all(peer, compiled.program.devices()))
            } else {
                device.gpu.compile(&mut stream, step)
            };
            let graph = graph.map_err(failed)?;
            hosted |= graph.waits_for_host();
            Some(Mutex::new(graph))
        } else {
            None
        };
        // Its constants and workspace are then there for the other stream.
        stream.synchronize().map_err(failed)?;
        let cancel = graph.as_ref().and_then(|graph| lock(graph).cancellation());
        let max_nodes = compiled.stage_tiles.iter().map(|p| p.expr.nodes.len()).max().unwrap_or(0);
        Ok(Self {
            device,
            has_host_work,
            hosted,
            graph,
            cancel,
            joined: joined.into_values().collect(),
            given,
            code_bytes,
            stage_tiles: compiled.stage_tiles.clone(),
            direct_tiles: compiled.direct_tiles.clone(),
            loop_slot,
            work_inputs,
            cache_rows,
            eval_scratch: Mutex::new(vec![0i64; max_nodes]),
            step_seq: AtomicU64::new(0),
            watch: None,
        })
    }
}

fn exchange_all<'p>(peer: &'p Peer<'_>, partitions: u32) -> impl FnMut(&[u8]) -> std::io::Result<Vec<Vec<u8>>> + 'p {
    let all: Vec<_> = (0..partitions).collect();
    move |mine| {
        let data = peer.gather(&all, mine.to_vec()).map_err(std::io::Error::other)?;
        Ok(data.into_iter().map(Arc::unwrap_or_clone).collect())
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

/// The communicators of the groups in which `peer`'s device, `gpu`, exchanges tensors with others.
fn join(
    compiled: &Compiled, gpu: &Gpu, peer: &Peer<'_>, remote: Option<&ProcessLoss>,
) -> Result<HashMap<Vec<u32>, Communicator>, Error> {
    // A group needs a transport only when at least one of its operations
    // is captured by NCCL. All ranks visit such groups in the same order.
    let mut groups = BTreeMap::<&Vec<u32>, bool>::new();
    for_each(&compiled.steps, &mut |step| {
        let (exchange, transport) = match &step.action {
            Action::Peer(exchange, _) => (exchange, false),
            Action::Exchange(exchange, _) => (exchange, exchange.kind != Kind::RaggedAllToAll),
            _ => return,
        };
        for group in exchange.groups.iter().filter(|group| group.len() > 1) {
            *groups.entry(group).or_default() |= transport;
        }
    });
    let mut joined = HashMap::new();
    let mut nccl = Vec::new();
    let mut ids = Vec::new();
    let own = peer.own() as usize;
    for (group, transport) in groups {
        let ranks = move || group.iter().map(|&rank| rank as usize).collect::<Vec<_>>();
        if transport {
            let id = if group[0] == peer.own() {
                CommunicatorId::new().map_err(failed)?.to_bytes()
            } else { [0; CommunicatorId::BYTES] };
            ids.extend(id);
            nccl.push((group, ranks));
        } else if group.contains(&peer.own()) {
            joined.insert(group.clone(), Communicator::direct(gpu, &ranks(), own).map_err(failed)?);
        }
    }
    if !nccl.is_empty() {
        let all: Vec<u32> = (0..compiled.program.devices()).collect();
        let ids = peer.gather(&all, ids)?;
        let nccl_count = nccl.len();
        for (nth, (group, ranks)) in nccl.into_iter().enumerate() {
            if group.contains(&peer.own()) {
                let leader = ids
                    .get(group[0] as usize)
                    .ok_or_else(|| Error::internal("communicator leader rank out of bounds"))?;
                let (start, end) = comm_id_byte_range(nth, nccl_count, leader.len(), CommunicatorId::BYTES)
                    .ok_or_else(|| Error::internal("communicator ID payload truncated"))?;
                let raw: [u8; CommunicatorId::BYTES] = leader[start..end]
                    .try_into()
                    .map_err(|_| Error::internal("communicator ID byte length mismatch"))?;
                let id = CommunicatorId::from_bytes(&raw);
                let comm = match remote {
                    None => gpu.join(&id, &ranks(), own).map_err(failed)?,
                    Some(loss) => {
                        let comm = gpu.join_cancellable(&id, &ranks(), own, loss.stopped.clone()).map_err(failed)?;
                        let mut live = lock(&loss.communicators);
                        if loss.stopped.load(Ordering::Acquire) {
                            comm.abort();
                            return Err(rime_pjrt::exchange::left_alone());
                        }
                        live.push(comm.clone());
                        comm
                    }
                };
                joined.insert(group.clone(), comm);
            }
        }
    }
    Ok(joined)
}

/// What the runtime calls a way to combine elements; what is compiled for a device has no other.
fn reduction(by: Binary) -> Result<Reduction, RuntimeError> {
    match by {
        Binary::Add => Ok(Reduction::Sum),
        Binary::Multiply => Ok(Reduction::Product),
        Binary::Maximum => Ok(Reduction::Max),
        Binary::Minimum => Ok(Reduction::Min),
        by => Err(RuntimeError::Collective(format!("no network reduces by {by:?}"))),
    }
}

/// The type that a network adds up or compares elements in.
fn dtype(element: Element) -> Result<BufferDType, RuntimeError> {
    Ok(match element {
        Element::U8 => BufferDType::U8,
        Element::S32 => BufferDType::S32,
        Element::U32 => BufferDType::U32,
        Element::S64 => BufferDType::S64,
        Element::U64 => BufferDType::U64,
        Element::F16 => BufferDType::F16,
        Element::Bf16 => BufferDType::Bf16,
        Element::F32 => BufferDType::F32,
        Element::F64 => BufferDType::F64,
        element => return Err(RuntimeError::Collective(format!("no network reduces {element}"))),
    })
}

/// Writes steps down for the runtime.
struct Writer<'c> {
    kernel: &'c dyn Fn(&Launch) -> &'c LoadedKernel,
    gpu: Gpu,
    /// The number of the device, and its communicators by the groups they are of.
    own: u32,
    joined: &'c HashMap<Vec<u32>, Communicator>,
    tensors: &'c [Shaped],
    custom_calls: &'c mut std::slice::Iter<'c, Arc<rime_pjrt::ffi::FfiInstance>>,
}

impl Writer<'_> {
    fn bytes(&self, tensor: usize) -> u64 {
        self.tensors[tensor].shape.bytes() as u64
    }

    /// Has `values` hold the view that `tensor` is, if it is one and has bytes: those of the tensor it is of, from the
    /// byte it starts at there ([`Step::within`]), whose memory it is.
    fn viewed(&self, step: &mut Step, values: &mut [Option<Value>], tensor: usize) -> Result<(), RuntimeError> {
        let unmade = values[tensor].is_none() && self.bytes(tensor) > 0;
        let Some((of, from)) = self.tensors[tensor].within.filter(|_| unmade) else {
            return Ok(());
        };
        let of = values[of].ok_or(RuntimeError::OutOfScope)?;
        values[tensor] = Some(step.within(of, from, BufferDType::U8, &[self.bytes(tensor)])?);
        Ok(())
    }

    /// Adds `operations` to `step`, on `values`, which has one for each tensor that has bytes but for those that loops
    /// have of their own, and views, made as they are used.
    fn add(
        &mut self,
        step: &mut Step,
        operations: &[Operation],
        values: &mut [Option<Value>],
    ) -> Result<(), RuntimeError> {
        for operation in operations {
            // Loop summaries order storage, but consume no operands. Bind
            // views at their real use, after the owning frame has opened.
            if !matches!(operation.action, Action::Loop { .. }) {
                for tensor in operation.reads.iter().chain(&operation.writes) {
                    self.viewed(step, values, *tensor)?;
                }
            }
            let of = |tensors: &[usize]| tensors.iter().filter_map(|tensor| values[*tensor]).collect::<Vec<Value>>();
            let (reads, writes) = (of(&operation.reads), of(&operation.writes));
            if !operation.assembling.is_empty()
                && matches!(operation.action, Action::Launch(_) | Action::Zero)
            {
                let stacks: Vec<_> = operation
                    .assembling
                    .iter()
                    .filter_map(|&(t, rem)| Some((values[t]?, rem)))
                    .collect();
                // SAFETY: compile::stacks / direct_parts prove full coverage without reading
                // incoming bytes before the first observer, and trace every write-only
                // contributing launch/fill through placement.
                #[allow(unsafe_code)]
                unsafe { step.begin_assembling(&stacks)?; }
            }
            match &operation.action {
                Action::Barrier => step.barrier(&reads)?,
                Action::Copy => {
                    for (from, to) in reads.iter().zip(&writes) {
                        step.copy(*from, *to)?;
                    }
                }
                Action::Zero => writes.iter().try_for_each(|to| step.zero(*to))?,
                Action::Launch(kernel) => self.launch(step, kernel, operation, values)?,
                Action::Peer(what, shapes) => {
                    let group = what.group(self.own);
                    let Some(among) = self.joined.get(group) else {
                        let zeros = matches!(what.kind, Kind::Permute(_)) && what.givers(group) == [None];
                        for (from, to) in reads.into_iter().zip(writes) {
                            if zeros { step.zero(to)?; } else { step.copy(from, to)?; }
                        }
                        continue;
                    };
                    match what.peer_route(shapes) {
                        Some(rime_pjrt::exchange::PeerRoute::AllGather) => {
                            step.distribute(among, Collective::AllGather, reads.into_iter().zip(writes))?
                        }
                        Some(rime_pjrt::exchange::PeerRoute::AllToAll) => {
                            step.distribute(among, Collective::AllToAll, reads.into_iter().zip(writes))?
                        }
                        Some(rime_pjrt::exchange::PeerRoute::Permute) => {
                            let pairs: Vec<(Value, Value)> = reads.into_iter().zip(writes).collect();
                            step.peer_permute(among, &what.givers(group), &pairs)?;
                        }
                        Some(rime_pjrt::exchange::PeerRoute::WordMaximum(el)) => {
                            let ty = dtype(el)?;
                            let from = step.view(reads[0], ty, &[1])?;
                            let to = step.view(writes[0], ty, &[1])?;
                            step.word_maximum(among, from, to)?;
                        }
                        Some(rime_pjrt::exchange::PeerRoute::Reduce { by, scatter }) => {
                            let red = reduction(by)?;
                            let kind = if scatter {
                                Collective::ReduceScatter(red)
                            } else {
                                Collective::AllReduce(red)
                            };
                            let mut seen = Vec::with_capacity(shapes.len());
                            for (shape, (&from_t, &to_t)) in shapes.iter().zip(operation.reads.iter().zip(&operation.writes)) {
                                let (Some(from_v), Some(to_v)) = (values[from_t], values[to_t]) else { continue };
                                let ty = dtype(shape.element)?;
                                let elem_bytes = shape.element.bytes() as u64;
                                let view = |tensor: usize, value: Value| -> Result<Value, RuntimeError> {
                                    let count = collective_element_count(self.bytes(tensor), elem_bytes).ok_or_else(|| {
                                        RuntimeError::Collective(format!(
                                            "peer reduce byte length {} is not divisible by element width {elem_bytes}",
                                            self.bytes(tensor)
                                        ))
                                    })?;
                                    step.view(value, ty, &[count])
                                };
                                seen.push((view(from_t, from_v)?, view(to_t, to_v)?));
                            }
                            step.peer_reduce(among, kind, seen)?;
                        }
                        None => return Err(RuntimeError::Collective(format!("no direct route for {:?}", what.kind))),
                    }
                }
                Action::Exchange(what, shapes) if what.kind == Kind::RaggedAllToAll => {
                    self.ragged(step, (self.joined.get(what.group(self.own)), 1), operation, shapes, values)?;
                }
                Action::Land { sources, shapes } => {
                    self.ragged(step, (None, *sources), operation, shapes, values)?;
                }
                Action::Exchange(what, shapes) => {
                    let pairs = shapes.iter().zip(operation.reads.iter().zip(&operation.writes));
                    let pairs = pairs.filter_map(|(of, (from, to))| {
                        Some((of.element, [(*from, values[*from]?), (*to, values[*to]?)]))
                    });
                    let pairs: Vec<(Element, [(usize, Value); 2])> = pairs.collect();
                    self.exchange(step, what, &pairs)?;
                }
                Action::Loop { until: Until::Select(sel), steps: arms, .. } => {
                    self.viewed(step, values, *sel)?;
                    let Some(sel_val) = values[*sel] else {
                        return Err(RuntimeError::OutOfScope);
                    };
                    let selector = step.view(sel_val, BufferDType::U32, &[1])?;
                    // `Step::if_else` and `Step::switch_exhaustive` invoke arm closures strictly
                    // sequentially in `0..arms.len()` order, matching `abi/ffi` custom-call order.
                    let state = std::cell::RefCell::new((&mut *self, &mut *values));
                    let run_arm = |step: &mut Step, arm: &Operation| -> Result<(), RuntimeError> {
                        let Action::Loop { own, steps: arm_steps, .. } = &arm.action else {
                            return Err(RuntimeError::OutOfScope);
                        };
                        let (writer, vals) = &mut *state.borrow_mut();
                        for tensor in own.iter().filter(|tensor| writer.bytes(**tensor) > 0) {
                            vals[*tensor] = Some(step.workspace(BufferDType::U8, &[writer.bytes(*tensor)])?);
                        }
                        writer.add(step, arm_steps, vals)
                    };
                    match arms.as_slice() {
                        [arm0, arm1] => {
                            step.if_else(
                                selector,
                                |step| run_arm(step, arm0),
                                |step| run_arm(step, arm1),
                            )?;
                        }
                        _ => {
                            let mut closures: Vec<_> = arms
                                .iter()
                                .map(|arm| {
                                    let run_arm = &run_arm;
                                    move |step: &mut Step| run_arm(step, arm)
                                })
                                .collect();
                            let mut refs: Vec<rime_runtime::SwitchArm<'_>> = closures
                                .iter_mut()
                                .map(|f| f as rime_runtime::SwitchArm<'_>)
                                .collect();
                            // SAFETY: `frames::selector` clamps `selector` to `0..arms.len()`.
                            #[allow(unsafe_code)]
                            unsafe { step.switch_exhaustive(selector, &mut refs)?; }
                        }
                    }
                }
                Action::Loop { until, own, steps, stacks } => {
                    let flag = if let Until::Zero(flag) | Until::Extent(flag) = until { values[*flag] } else { None };
                    let stacks: Vec<_> = stacks.iter().filter_map(|s| Some((values[s.tensor]?, s.suffix?))).collect();
                    let primary = matches!(until, Until::Extent(tensor) if matches!(self.tensors[*tensor].constant, Some(Constant::LoopPasses(_))));
                    let turn = |step: &mut Step| {
                        for tensor in own.iter().filter(|tensor| self.bytes(**tensor) > 0) {
                            values[*tensor] = Some(step.workspace(BufferDType::U8, &[self.bytes(*tensor)])?);
                        }
                        self.add(step, steps, values)
                    };
                    match (until, flag) {
                        (Until::Choice, _) => {
                            // SAFETY: the compiler derives the flags from one
                            // selector, with the default arm covering every
                            // index outside the other arms. Each arm clears
                            // its own flag before returning.
                            #[allow(unsafe_code)]
                            unsafe { step.alternatives(turn)?; }
                        }
                        (Until::Count(count), _) if !stacks.is_empty() => {
                            // SAFETY: compile::stacks proves full row coverage
                            // before the first observer and traces the in-place
                            // stores through placement, including the suffix.
                            #[allow(unsafe_code)]
                            unsafe { step.repeat_assembling(*count, &stacks, turn)?; }
                        }
                        (Until::Count(count), _) => step.repeat(*count, turn)?,
                        (Until::Extent(_), _) => {
                            let limit = step.view(flag.ok_or(RuntimeError::OutOfScope)?, BufferDType::U32, &[1])?;
                            let early = if primary {
                                let header = step.dynamic_work_header()?;
                                Some(step.dynamic_work_field(header, dynamic_work::OFF_EARLY_EXIT_FLAG.into())?)
                            } else { None };
                            step.repeat_dynamic_count(limit, early, turn)?;
                        }
                        (Until::Zero(_), Some(flag)) => {
                            let flag = step.view(flag, BufferDType::U32, &[1])?;
                            step.repeat_while(flag, turn)?;
                        }
                        (Until::Zero(_), None) | (Until::Select(_) | Until::Arm, _) => return Err(RuntimeError::OutOfScope),
                    }
                }
                // What it sends or receives is the first tensor it reads or writes: the others are tokens, of no bytes.
                Action::Transfer { channel, to_host } => {
                    let data = if *to_host { operation.reads.first() } else { operation.writes.first() };
                    step.transfer(*channel, data.and_then(|tensor| values[*tensor]), *to_host)?;
                }
                Action::CustomCall(call) => {
                    let instance = Arc::clone(self.custom_calls.next().expect("instantiated custom call"));
                    let read_vals: Vec<Option<Value>> = operation.reads.iter().map(|&t| values[t]).collect();
                    let write_vals: Vec<Option<Value>> = operation.writes.iter().map(|&t| values[t]).collect();
                    let can_capture = !call.has_side_effect
                        && instance.command_buffer_compatible()
                        && step.can_capture_external(&read_vals, &write_vals)?;
                    let captured_scratch = can_capture.then(|| Arc::new(CapturedScratch::new(self.gpu.clone())));
                    let context = Arc::clone(self.gpu.context());
                    let callback: rime_runtime::ExternalCall = Arc::new(move |ctx| {
                        let dynamic_scratch = captured_scratch.is_none().then(|| CudaScratch {
                            context: Arc::clone(&context),
                            device: ctx.device,
                            stream: ctx.stream,
                            pool: ctx.pool,
                            live: Mutex::default(),
                        });
                        let scratch: &dyn rime_pjrt::ffi::ScratchAllocator = match (&captured_scratch, &dynamic_scratch) {
                            (Some(fixed), _) => {
                                fixed.begin_capture();
                                fixed.as_ref()
                            }
                            (None, Some(dyn_s)) => dyn_s,
                            (None, None) => unreachable!(),
                        };
                        let env = ctx.user_context.and_then(|u| u.downcast_ref::<RunEnv>());
                        let (run_id, exec_ctx) = match env {
                            Some(env) => (env.run_id, env.context.as_deref()),
                            None => (0, None),
                        };
                        #[allow(unsafe_code)]
                        // SAFETY: `ctx.stream` belongs to `ctx.device`, and `ctx.inputs`/`ctx.outputs`
                        // are bound live device addresses from `Graph::rebind` (or fixed workspace
                        // addresses during stream capture) matching declared shapes and `call.aliases`.
                        unsafe {
                            instance.execute_gpu(
                                rime_pjrt::ffi::GpuCall {
                                    recording: can_capture,
                                    device_ordinal: ctx.device,
                                    run_id,
                                    stream: ctx.stream.cast(),
                                    scratch,
                                    exec_ctx,
                                },
                                ctx.inputs,
                                ctx.outputs,
                            )
                        }
                        .map_err(|err| RuntimeError::External {
                            code: err.code as i32,
                            message: err.message,
                        })
                    });
                    if can_capture {
                        step.captured_external_call(&read_vals, &write_vals, &call.aliases, callback)?;
                    } else {
                        step.external_call(&read_vals, &write_vals, &call.aliases, callback)?;
                    }
                }
                // A program for a device has none that is computed so.
                Action::Define(_) => {}
            }
        }
        Ok(())
    }

    /// Adds the launches of `kernel` for `operation`, which writes its results and then its scratch.
    fn launch(
        &self,
        step: &mut Step,
        kernel: &Kernel,
        operation: &Operation,
        values: &[Option<Value>],
    ) -> Result<(), RuntimeError> {
        let (results, scratch) = operation.writes.split_at(operation.writes.len() - kernel.scratch.len());
        let value = |tensor: usize| {
            values[tensor].ok_or_else(|| RuntimeError::Buffers(format!("{} launches on a tensor of no bytes", kernel.name)))
        };
        let at = |of: &[usize], nths: &[u32]| -> Result<Vec<Value>, RuntimeError> {
            nths.iter().map(|nth| value(of[*nth as usize])).collect()
        };
        for each in &kernel.launches {
            let own = each.scratch.iter().map(|(nth, first)| Ok((value(scratch[*nth as usize])?, *first)));
            let own = own.collect::<Result<Vec<(Value, u64)>, RuntimeError>>()?;
            for zero in &each.zeroed_scratch {
                step.zero_part(value(scratch[zero.scratch_index as usize])?, zero.offset_bytes, zero.size_bytes)?;
            }
            let (reads, writes) = (at(&operation.reads, &each.operands)?, at(results, &each.results)?);
            launch(step, (self.kernel)(each), each, &reads, &writes, &own)?;
        }
        Ok(())
    }

    /// Adds a ragged all-to-all of `operation`'s rows into its result: its operands are the rows, the output where none
    /// land, and the updates' offsets, sizes and landings, then the sizes this device receives, each of the shape
    /// `shapes` says, as the program has it: the tensor it is in memory may be of other dimensions and type.
    fn ragged(
        &self,
        step: &mut Step,
        (among, sources): (Option<&Communicator>, u32),
        operation: &Operation,
        shapes: &[Shape],
        values: &[Option<Value>],
    ) -> Result<(), RuntimeError> {
        // The sizes each device receives are its senders' to say, which the kernel reads where they write.
        let (&[operand, output, starts, sizes, lands, ..], &[result]) = (&operation.reads[..], &operation.writes[..])
        else {
            return Err(RuntimeError::Collective(format!("a ragged all-to-all of {operation:?}")));
        };
        // Of no bytes, it is nothing; of rows of no bytes, it is its output, which no device sends rows into.
        let (Some(output), Some(result)) = (values[output], values[result]) else {
            return Ok(());
        };
        let Some(rows) = values[operand] else {
            return step.copy(output, result);
        };
        let rows_of = &shapes[0];
        let tail_dims = rows_of.dims.get(1..).ok_or_else(|| {
            RuntimeError::Collective("ragged all-to-all operand must have rank >= 1".into())
        })?;
        let row_bytes = checked_row_bytes(tail_dims, rows_of.element.bytes() as u64)
            .ok_or_else(|| RuntimeError::Collective("ragged all-to-all row byte stride overflows".into()))?;
        let offsets = |tensor: usize| -> Result<Value, RuntimeError> {
            values[tensor].ok_or_else(|| RuntimeError::Collective("a ragged all-to-all of no updates".into()))
        };
        let offsets = [offsets(starts)?, offsets(sizes)?, offsets(lands)?];
        let index = |shape: &Shape| Index { bytes: shape.element.bytes() as u8, signed: shape.element.is_signed() };
        let indices = [index(&shapes[2]), index(&shapes[3]), index(&shapes[4])];
        let ragged = Ragged { operand: rows, output, offsets, indices, result, row_bytes };
        if sources == 1 { step.ragged_all_to_all(among, ragged) } else { step.land_rows(sources, ragged) }
    }

    /// Adds an exchange of tensors, each given by its number and value beside the one that it becomes, and by what both are
    /// of.
    fn exchange(
        &self,
        step: &mut Step,
        what: &Exchange,
        pairs: &[(Element, [(usize, Value); 2])],
    ) -> Result<(), RuntimeError> {
        let kind = match &what.kind {
            Kind::AllReduce(by) => Some(Collective::AllReduce(reduction(*by)?)),
            Kind::ReduceScatter { by, .. } => Some(Collective::ReduceScatter(reduction(*by)?)),
            Kind::AllGather { .. } => Some(Collective::AllGather),
            Kind::AllToAll { .. } => Some(Collective::AllToAll),
            Kind::Permute(_) => None,
            Kind::RaggedAllToAll => {
                return Err(RuntimeError::Collective("a ragged all-to-all is not of each tensor by itself".into()));
            }
        };
        let reduces = matches!(what.kind, Kind::AllReduce(_) | Kind::ReduceScatter { .. });
        let mut seen = Vec::with_capacity(pairs.len());
        for (element, [from, to]) in pairs {
            // What is only moved is bytes, whatever they are of.
            let (dtype, size) = if reduces { (dtype(*element)?, element.bytes() as u64) } else { (BufferDType::U8, 1) };
            let see = |(tensor, value): &(usize, Value)| {
                let count = collective_element_count(self.bytes(*tensor), size).ok_or_else(|| {
                    RuntimeError::Collective(format!(
                        "collective tensor byte length {} is not divisible by element width {size}",
                        self.bytes(*tensor)
                    ))
                })?;
                step.view(*value, dtype, &[count])
            };
            seen.push((see(from)?, see(to)?));
        }
        let group = what.group(self.own);
        let givers = what.givers(group);
        match (self.joined.get(group), kind) {
            (Some(among), Some(kind)) => step.collective(among, kind, &seen),
            (Some(among), None) => step.permute(among, &givers, &seen),
            // Alone it gets what it gives, unless a permutation leaves it out.
            (None, _) => seen.into_iter().try_for_each(|(given, got)| {
                if givers == [None] { step.zero(got) } else { step.copy(given, got) }
            }),
        }
    }
}

/// Each of `kernels`, which the driver compiles for `gpu` as it loads them, using up to
/// `max_workers` scoped threads ordered largest-PTX-first via atomic work stealing.
fn load_kernels<K: Eq + std::hash::Hash + Sync>(
    gpu: &Gpu,
    kernels: Vec<(K, &Launch)>,
    max_workers: usize,
) -> Result<HashMap<K, LoadedKernel>, Error> {
    let loaded = rime_xla::try_map_lpt(
        &kernels,
        max_workers,
        |(_, launch)| launch.code.ptx.len(),
        |(_, launch)| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| load_kernel(gpu, launch)))
                .map_err(|_| Error::internal("a thread loading kernels panicked"))?
        },
    )?;
    Ok(kernels.into_iter().zip(loaded).map(|((key, _), k)| (key, k)).collect())
}

fn load_kernel(gpu: &Gpu, launch: &Launch) -> Result<LoadedKernel, Error> {
    let code = &launch.code;
    #[allow(unsafe_code)]
    // SAFETY: `rime-ptx` emitted the PTX and its ABI together, and certified that the one does what the other says; the
    // ABI holds the digest of the text, which loading checks.
    let loaded = unsafe { LoadedKernel::load_ptx(gpu, &code.ptx, &code.symbol, &code.abi, code.target) };
    loaded.map_err(|why| Error::internal(format!("{}: {why}", code.symbol)))
}

/// Adds `each`, a launch of `loaded`, to `step`, on `reads` and `writes`, its operands and results, and on `scratch`, each
/// scratch parameter's memory and the byte it starts at.
fn launch(
    step: &mut Step,
    loaded: &LoadedKernel,
    each: &Launch,
    reads: &[Value],
    writes: &[Value],
    scratch: &[(Value, u64)],
) -> Result<(), RuntimeError> {
    let seen_as = |values: &[Value], contracts: &[BufferContract]| -> Result<Vec<Value>, RuntimeError> {
        let views = values.iter().zip(contracts).map(|(value, contract)| {
            step.view(*value, contract.dtype, &contract.dims[..usize::from(contract.rank)])
        });
        views.collect()
    };
    let args = seen_as(reads, &each.args)?;
    let rets = seen_as(writes, &each.rets)?;
    let free = each
        .free_scalar_bindings()
        .map_err(|why| RuntimeError::Abi(why.to_string()))?;
    let scalars: Vec<Scalar> = free
        .into_iter()
        .map(|binding| match binding {
            KernelParamBinding::ScalarU32(v) => Ok(Scalar::U32(v)),
            KernelParamBinding::ScalarU64(v) => Ok(Scalar::U64(v)),
            KernelParamBinding::ScalarF32Bits(bits) => Ok(Scalar::F32(f32::from_bits(bits))),
            KernelParamBinding::ScalarF64Bits(bits) => Ok(Scalar::F64(f64::from_bits(bits))),
            other => Err(RuntimeError::Abi(format!("unsupported scalar parameter binding {other:?}"))),
        })
        .collect::<Result<_, _>>()?;
    step.launch_with_scratch(loaded, &args, &rets, scratch, &scalars)
}

struct Arguments<'a> {
    tensors: Vec<&'a Tensor>,
    destinations: Vec<u32>,
}

impl Part {
    /// What its graph is to run on, which is then ready for it.
    fn arguments<'r>(&self, run: &'r Run) -> Result<Arguments<'r>, Error> {
        let Run { inputs, outputs, after, .. } = run;
        let work = run.context.as_ref().and_then(|ctx| ctx.workload.as_ref());
        let mut destinations = Vec::new();
        if work.is_some() || !self.work_inputs.is_empty() || !self.cache_rows.is_empty() {
            for (field, supplied) in [
                (WorkField::Rows, work.is_some_and(|w| w.rows.is_some())),
                (WorkField::MoeCounts, work.is_some_and(|w| w.moe_counts.is_some())),
                (WorkField::DecodeSteps, work.is_some_and(|w| w.decode_steps.is_some())),
                (WorkField::BranchSelector, work.is_some_and(|w| w.branch_selector.is_some())),
                (WorkField::LoopPasses, work.is_some_and(|w| w.loop_passes.is_some())),
                (WorkField::EarlyExit, work.is_some_and(|w| w.early_exit.is_some())),
            ] {
                let implicit = self.loop_slot.is_some() && matches!(field, WorkField::LoopPasses | WorkField::EarlyExit);
                let required = self.work_inputs.contains_key(&field)
                    || (field == WorkField::Rows && !self.cache_rows.is_empty());
                if required && !supplied {
                    return Err(Error::invalid(format!("missing execution input {field:?}")));
                }
                if supplied && !required && !implicit {
                    return Err(Error::invalid(format!("no {field:?} consumer in executable")));
                }
            }
            if let Some(rows) = work.and_then(|w| w.rows.as_ref()) {
                if self.work_inputs.get(&WorkField::Rows).is_some_and(|&size| rows.len() > size / 3) {
                    return Err(Error::invalid("KV rows exceed the compiled row bound"));
                }
                for &(map, count) in self.cache_rows.keys() {
                    let start = destinations.len();
                    destinations.resize(start + count, 0);
                    map.destinations(rows, &mut destinations[start..]).map_err(Error::invalid)?;
                }
            }
            if let Some(slot) = self.loop_slot
                && work.and_then(|w| w.loop_passes).is_some_and(|count| count > run.dynamic_extents[slot])
            {
                return Err(Error::invalid("loop passes exceed the logical extent"));
            }
        }
        if let Some(Err(why)) = after.iter().filter_map(Event::outcome).find(Result::is_err) {
            return Err(why);
        }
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
        Ok(Arguments { tensors: arguments, destinations })
    }

    fn ready<'r>(&self, run: &'r Run) -> Result<Arguments<'r>, Error> {
        let arguments = self.arguments(run)?;
        if let Some(graph) = &self.graph {
            lock(graph).ready(&arguments.tensors).map_err(failed)?;
        }
        Ok(arguments)
    }

    /// Mark completion on the same stream before releasing its submission lock.
    fn start(&self, prepared: &Arguments<'_>, run: &Run, ranks: Option<(&Rendezvous, usize)>) -> Result<Event, Error> {
        let arguments = prepared.tensors.as_slice();
        if let Some(graph) = &self.graph {
            let mut graph = lock(graph);
            let needs_hosted = self.has_host_work || graph.waits_for_host() || ranks.is_some();
            let through = (needs_hosted || run.transfers.is_some() || run.context.is_some()).then(|| Through {
                transfers: run.transfers.as_deref(),
                env: RunEnv { run_id: run.run_id, context: run.context.clone() },
                failure: Cell::default(),
            });
            let host = through.as_ref().map(|through| through as &dyn Host);
            let error = |why| through.as_ref().and_then(|host| host.failure.take()).unwrap_or_else(|| failed(why));
            let has_dynamic = graph.dynamic_work_header().is_some();
            let work = run.context.as_ref().and_then(|ctx| ctx.workload.as_ref());
            let fill_patch = |patch: &mut DynamicWorkPatch<'_>| {
                patch.header.step_seq = self.step_seq.fetch_add(1, Ordering::Relaxed) + 1;
                patch.header.active_rows = run.dynamic_extents.first().copied().unwrap_or(0);
                let header = &mut *patch.header;
                header.flags = dynamic_work::DYN_FLAG_ACTIVE;
                // Explicit fields were validated before any rank began.
                // An implicit counted WHILE obtains its bound from the input
                // extent and resets its per-execution early-exit signal.
                if let Some(steps) = work.and_then(|w| w.decode_steps) { header.decode_steps = steps; }
                if let Some(count) = work.and_then(|w| w.loop_passes)
                    .or_else(|| self.loop_slot.map(|slot| run.dynamic_extents[slot]))
                {
                    header.loop_passes = count;
                }
                header.decode_iter = 0;
                header.loop_iter = 0;
                if let Some(mask) = work.and_then(|w| w.early_exit) {
                    header.early_exit_mask = mask;
                    header.early_exit_flag = u32::from(mask != 0);
                } else if self.loop_slot.is_some() {
                    header.early_exit_mask = 0;
                    header.early_exit_flag = 0;
                }
                if let Some(selector) = work.and_then(|w| w.branch_selector) { header.branch_selector = selector; }
                if let Some(counts) = work.and_then(|w| w.moe_counts) {
                    [header.moe_active_tokens, header.moe_active_experts] = counts;
                }
                let rows = work.and_then(|w| w.rows.as_deref()).unwrap_or_default();
                // Cache-only consumers use the resolved auxiliary vector.
                // Do not advertise raw descriptors in an absent row table.
                header.kv_active_slots = if patch.rows.is_empty() { 0 } else { rows.len() as u32 };
                if !rows.is_empty() || work.is_some_and(|w| w.decode_steps.is_some()) {
                    header.flags |= dynamic_work::DYN_FLAG_DECODE_MODE;
                }
                if work.is_some_and(|w| w.early_exit.is_some()) {
                    header.flags |= dynamic_work::DYN_FLAG_EARLY_EXIT_ENABLED;
                }
                if !patch.rows.is_empty() {
                    patch.rows[rows.len()..].fill(RowKv::default());
                    for (dst, &[reads, start, page_offset]) in patch.rows.iter_mut().zip(rows) {
                        *dst = RowKv { reads, start, page_offset };
                    }
                }
                let mut max_tiles = self.direct_tiles.iter()
                    .map(|plan| plan.eval(&run.dynamic_extents)).max().unwrap_or(0);
                if !self.stage_tiles.is_empty() {
                    let mut scratch = lock(&self.eval_scratch);
                    for (slot, plan) in patch.stages.iter_mut().zip(&self.stage_tiles) {
                        let tiles = plan.eval_with_scratch(&run.dynamic_extents, &mut scratch);
                        *slot = tiles;
                        max_tiles = max_tiles.max(tiles);
                    }
                }
                patch.header.num_tiles_x = max_tiles;
                let (extents, addresses) = patch.aux.split_at_mut(run.dynamic_extents.len());
                extents.copy_from_slice(&run.dynamic_extents);
                addresses.copy_from_slice(&prepared.destinations);
            };
            let mut stream = if needs_hosted {
                if has_dynamic {
                    #[allow(unsafe_code)]
                    // SAFETY: the invocation has its own graph and workspace; PJRT leases or takes
                    // ownership of every input before launch, and only this invocation has outputs.
                    unsafe {
                        Stream::replay_hosted_with_dynamic_work(
                            &self.device.work,
                            &mut graph,
                            arguments,
                            host,
                            ranks,
                            fill_patch,
                        )
                    }
                    .map_err(error)?
                } else {
                    #[allow(unsafe_code)]
                    // SAFETY: the invocation has its own graph and workspace; PJRT leases or takes
                    // ownership of every input before launch, and only this invocation has outputs.
                    unsafe { Stream::replay_hosted(&self.device.work, &mut graph, arguments, host, ranks) }
                        .map_err(error)?
                }
            } else {
                let mut stream = lock(&self.device.work);
                if has_dynamic {
                    stream
                        .replay_with_dynamic_work(&mut graph, arguments, host, fill_patch)
                        .map_err(error)?;
                } else {
                    stream.replay_with(&mut graph, arguments, host).map_err(error)?;
                }
                stream
            };
            return self.device.end_of(&mut stream, &run.after, Some(self));
        }
        self.device.end_of(&mut lock(&self.device.work), &run.after, Some(self))
    }
}

fn abort(parts: &[Part]) {
    Cancellation::stop_all(parts.iter().filter_map(|part| part.cancel.as_ref()));
    parts.iter().flat_map(|part| &part.joined).for_each(Communicator::abort);
}

/// The graph's references, including the tables peers can still address,
/// must survive until every stream has retired the failed submission.
fn drain(parts: &[Part], mut failure: Error) -> Error {
    for part in parts {
        if let Err(why) = lock(&part.device.work).synchronize() {
            failure.message.push_str(&format!("; while draining a peer: {why}"));
        }
    }
    failure
}

/// One in-flight submission across independently enqueuing ranks. No stream
/// starts before all bindings succeed. A failing start releases its peers
/// immediately, including peers already waiting at a device-to-host event.
struct Batch {
    parts: Arc<[Part]>,
    ready: Mutex<(usize, Option<Error>)>,
    changed: Condvar,
    ranks: Option<Rendezvous>,
    global: Option<Arc<GlobalTransfers>>,
}

impl Batch {
    fn start(&self, rank: usize, run: &Run) -> Result<Event, Error> {
        let part = &self.parts[rank];
        let arguments = part.ready(run)?;
        let mut ready = lock(&self.ready);
        ready.0 -= 1;
        if ready.0 == 0 {
            self.changed.notify_all();
        } else {
            ready = self.changed.wait_while(ready, |(left, why)| *left > 0 && why.is_none())
                .unwrap_or_else(PoisonError::into_inner);
        }
        if let Some(why) = &ready.1 { return Err(why.clone()); }
        drop(ready);
        part.start(&arguments, run, self.ranks.as_ref().map(|ranks| (ranks, rank)))
    }

    fn fail(&self, why: Error) {
        let mut ready = lock(&self.ready);
        if ready.1.is_some() {
            return;
        }
        ready.1 = Some(why);
        let started = ready.0 == 0;
        drop(ready);
        self.changed.notify_all();
        if let Some(global) = &self.global { global.fail(); }
        if started {
            abort(&self.parts);
            if let Some(ranks) = &self.ranks { ranks.stop(); }
        }
    }
}

/// Each active team has one worker per rank. The team lock pairs
/// each request with its reply. A worker
/// never holds that lock or needs another worker to report a failed start.
struct Launcher {
    send: Sender<(Arc<Batch>, Run)>,
    result: Receiver<Result<Event, Error>>,
}

impl Launcher {
    fn new(rank: usize) -> Result<Self, Error> {
        let (send, work) = channel::<(Arc<Batch>, Run)>();
        let (done, result) = channel();
        let launch = move || {
            for (batch, run) in work {
                let start = std::panic::AssertUnwindSafe(|| batch.start(rank, &run));
                let outcome = std::panic::catch_unwind(start)
                    .unwrap_or_else(|_| Err(Error::internal("a device's start panicked")));
                if let Err(why) = &outcome {
                    batch.fail(why.clone());
                }
                drop((batch, run));
                if done.send(outcome).is_err() {
                    break;
                }
            }
        };
        Builder::new().name(format!("rime-start:{rank}")).spawn(launch)
            .map_err(|why| Error::unavailable(format!("no thread for a device: {why}")))?;
        Ok(Self { send, result })
    }
}

/// A remote process can disappear during communicator initialization,
/// graph construction or a running collective. Signal the initializer
/// before taking any of the live communicators' locks.
#[derive(Default)]
struct ProcessLoss {
    stopped: Arc<AtomicBool>,
    communicators: Mutex<Vec<Communicator>>,
    markers: Mutex<Vec<Cancellation>>,
}

impl ProcessLoss {
    fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        Cancellation::stop_all(lock(&self.markers).iter());
        for comm in lock(&self.communicators).iter() { comm.abort(); }
    }
}

impl CudaProgram {
    fn load(
        compiled: &Compiled,
        devices: Vec<Arc<Device>>,
        order: Arc<Order>,
        team: &Team,
        instance: u64,
        ffi: &rime_pjrt::ffi::CompiledFfi,
    ) -> Result<Self, Error> {
        let loss = team.distributed().then(|| Arc::new(ProcessLoss::default()));
        let watch = loss.as_ref().and_then(|loss| {
            let loss = loss.clone();
            team.on_loss(move || loss.stop())
        });
        let load_workers = (std::thread::available_parallelism()
            .map_or(1, std::num::NonZero::get)
            / devices.len().max(1))
        .max(1);
        let parts = team.build(instance, devices, |peer, device| {
            let mut part = Part::load(compiled, device, &peer, loss.as_deref(), load_workers, ffi)?;
            if let Some(loss) = &loss {
                let mut markers = lock(&loss.markers);
                if loss.stopped.load(Ordering::Acquire) { return Err(rime_pjrt::exchange::left_alone()); }
                markers.extend(part.cancel.clone());
                part.watch.clone_from(&watch);
            }
            if part.hosted && team.distributed() && let Some(graph) = &mut part.graph {
                graph.get_mut().unwrap_or_else(PoisonError::into_inner)
                    .coordinate_distributed(peer.own() as usize, team.ranks(), exchange_all(&peer, compiled.program.devices()))
                    .map_err(failed)?;
            }
            Ok(part)
        })?;
        Self::new(parts, order, team.distributed())
    }

    fn new(mut parts: Vec<Part>, order: Arc<Order>, distributed: bool) -> Result<Self, Error> {
        let hosted = parts.iter().any(|p| p.hosted);
        let reentrant =
            parts.iter().any(|p| p.has_host_work) || (hosted && (distributed || parts.len() > 1));
        if hosted && !distributed && parts.len() > 1 {
            let mut graphs: Vec<_> = parts.iter_mut().filter_map(|p| p.graph.as_mut())
                .map(|g| g.get_mut().unwrap_or_else(PoisonError::into_inner)).collect();
            Graph::coordinate(&mut graphs).map_err(failed)?;
        }
        // Always launch multi-device local programs on per-rank worker threads so no single thread
        // serializes `cuGraphLaunch` across GPUs (preventing GPFIFO backpressure deadlocks when an
        // early rank stalls in an in-graph peer barrier or collective before later ranks launch).
        let concurrent = parts.len() > 1 || (hosted && distributed);
        let workers = if concurrent {
            // A nested mesh must never wait for its own caller's workers.
            let team = if hosted { Arc::default() } else { order.ranks.clone() };
            let mut workers = lock(&team);
            for rank in workers.len()..parts.len() {
                workers.push(Launcher::new(rank)?);
            }
            drop(workers);
            Some(team)
        } else { None };
        Ok(Self { parts: parts.into(), order, workers, hosted, reentrant })
    }

    fn together(
        &self, workers: &[Launcher], runs: Vec<Run>, global: Option<Arc<GlobalTransfers>>,
    ) -> Result<Vec<Event>, Error> {
        let batch = Arc::new(Batch {
            parts: Arc::clone(&self.parts),
            ready: Mutex::new((runs.len(), None)),
            ranks: self.hosted.then(|| {
                let local = Rendezvous::new(
                    self.order.primary.clone(), self.parts.iter().map(|p| p.device.work.clone()).collect(),
                    { let parts = self.parts.clone(); move || abort(&parts) },
                );
                let Some(remote) = global.clone() else { return local };
                local.distributed(move |rank, group, piece| {
                    let grant = remote.ready(rank, group, piece)
                        .map_err(|why| RuntimeError::Exchange(std::io::Error::other(why)))?;
                    Ok(Box::new(grant))
                })
            }),
            global,
            changed: Condvar::new(),
        });
        let mut sent = 0;
        for (worker, run) in workers.iter().zip(runs) {
            if worker.send.send((Arc::clone(&batch), run)).is_err() {
                batch.fail(Error::unavailable("a device's launch thread has ended"));
                break;
            }
            sent += 1;
        }
        // Drain every submitted rank before another program can take the streams.
        let mut events = Vec::with_capacity(sent);
        for worker in &workers[..sent] {
            match worker.result.recv() {
                Ok(Ok(event)) => events.push(event),
                Ok(Err(why)) => batch.fail(why),
                Err(_) => batch.fail(Error::unavailable("a device's launch thread has ended")),
            }
        }
        let (left, failure) = lock(&batch.ready).clone();
        if let Some(why) = failure {
            return Err(if left == 0 { drain(&self.parts, why) } else { why });
        }
        Ok(events)
    }
    fn submit(&self, runs: Vec<Run>, global: Option<Arc<GlobalTransfers>>) -> Result<Vec<Event>, Error> {
        if runs.len() != self.parts.len() {
            return Err(Error::invalid("a run must supply every rank once"));
        }
        // Only peers need a preflight before any stream starts. A single replay binds once under
        // its stream lock, so another caller cannot move its arguments between binding and launch.
        if global.is_none() && let ([part], [run]) = (&self.parts[..], &runs[..]) {
            return Ok(vec![part.start(&part.arguments(run)?, run, None)?]);
        }
        // Transfer programs take the same order at the communicating
        // pieces alone. No callback needs to wait for its caller.
        let _order = (!self.hosted).then(|| lock(&self.order.primary));
        if let Some(workers) = &self.workers {
            return self.together(&lock(workers), runs, global);
        }
        // A device that starts waits for those that do not, so none does before all can.
        let ready = self.parts.iter().zip(&runs).map(|(part, run)| Ok((part, part.ready(run)?, run)));
        let ready = ready.collect::<Result<Vec<_>, Error>>()?;
        let started = ready.into_iter().map(|(part, arguments, run)| part.start(&arguments, run, None))
            .collect::<Result<_, _>>();
        started.map_err(|why| {
            abort(&self.parts);
            drain(&self.parts, why)
        })
    }

}

impl Loaded for CudaProgram {
    fn run(&self, runs: Vec<Run>, mut invocation: Invocation) -> Result<Vec<Event>, Error> {
        // No stream, argument or communicator lock spans a remote wait.
        // The grant lasts only through submission, including one local
        // device participating in a larger clique.
        if invocation.distributed() {
            for (part, run) in self.parts.iter().zip(&runs) { part.ready(run)?; }
        }
        let _grant = invocation.admit(true)?;
        let result = self.submit(runs, None);
        if result.is_err() && _grant.is_some() { abort(&self.parts); }
        result
    }

    fn code_bytes(&self) -> usize {
        // Devices have the same code.
        self.parts.first().map_or(0, |part| part.code_bytes)
    }
}

#[cfg(test)]
mod tests {
    use rime_pjrt::client::{Buffer, Client};
    use rime_pjrt::program::Shape;

    use super::*;

    /// The stand-in captures a host call on device zero only. Its launcher
    /// waits for the all-reduced flag before it can enqueue the loop body.
    /// Neither rank needs an explicit transfer for this dependency to exist.
    #[test]
    #[ignore = "uses two devices and the stand-in NCCL's host capture"]
    fn host_controlled_collective_ranks_start_together() {
        let cuda = Arc::new(Cuda::open().unwrap());
        for (fail, preview) in [(false, false), (true, false), (false, true)] {
            let id = CommunicatorId::new().unwrap();
            let devices = cuda.devices[..2].to_vec();
            let built = rime_pjrt::exchange::Room::run(devices, |peer, device| {
                let own = peer.own() as usize;
                let gpu = &device.gpu;
                let world = gpu.join(&id, &[0, 1], own).map_err(failed)?;
                let mut stream = gpu.stream().map_err(failed)?;
                let mut word = |n: u32| gpu.from_host(&mut stream, BufferDType::U32, &[1], &[n]).map_err(failed);
                let (seed, more, flag, total) = (word(own as u32)?, word(0)?, word(0)?, word(1)?);
                let mut step = Step::new();
                let [seed, more, flag, value] = [&seed, &more, &flag, &total].map(|word| step.tensor(word));
                step.copy(seed, more).map_err(failed)?;
                let max = Collective::AllReduce(Reduction::Max);
                step.collective(&world, max, &[(more, flag)]).map_err(failed)?;
                step.repeat_while(flag, |step| {
                    if (preview && own == 1) || fail {
                        // Rank zero may already be waiting for the next
                        // collective when this callback fails.
                        step.transfer(7, None, true)?;
                    }
                    step.collective(&world, Collective::AllReduce(Reduction::Sum), &[(value, value)])?;
                    if preview && own == 0 {
                        // Same meetings, callback on opposite sides of the sum.
                        step.transfer(7, None, true)?;
                    }
                    step.zero(more)?;
                    step.collective(&world, max, &[(more, flag)])
                }).map_err(failed)?;
                let exchange = |mine: &[u8]| {
                    let replies = peer.gather(&[0, 1], mine.to_vec()).map_err(std::io::Error::other)?;
                    Ok(replies.iter().map(|bytes| bytes.to_vec()).collect())
                };
                let graph = gpu.compile_among(&mut stream, step, exchange).map_err(failed)?;
                stream.synchronize().map_err(failed)?;
                let part = Part {
                    device, has_host_work: preview || fail, hosted: preview || fail, watch: None,
                    cancel: graph.cancellation(), graph: Some(Mutex::new(graph)), joined: vec![world],
                    given: Vec::new(), code_bytes: 0, stage_tiles: Vec::new(), direct_tiles: Vec::new(), loop_slot: None, work_inputs: HashMap::new(), cache_rows: RowTables::new(),
                    eval_scratch: Mutex::default(), step_seq: AtomicU64::new(0),
                };
                Ok((part, total))
            }).unwrap();
            let (parts, totals): (Vec<_>, Vec<_>) = built.into_iter().unzip();
            let program = CudaProgram::new(parts, Arc::clone(&cuda.order), false).unwrap();
            let runs = || (0..2).map(|_| Run {
                inputs: vec![], outputs: vec![], after: vec![], transfers: None, context: None, run_id: 0,
                dynamic_extents: Vec::new(),
            }).collect::<Vec<_>>();
            let mut invalid = runs();
            let why = Error::invalid("input failed");
            invalid[1].after.push(Event::over(Err(why.clone())));
            assert_eq!(program.run(invalid, Invocation::default()).err(), Some(why));
            for part in &*program.parts {
                part.joined[0].status().unwrap();
            }
            if fail {
                let pending = Event::default();
                let mut first = runs();
                for run in &mut first { run.transfers = Some(Arc::new(Recorder { sent: Mutex::default() })); }
                first.iter_mut().for_each(|run| run.after.push(pending.clone()));
                let earlier = program.run(first, Invocation::default()).unwrap();
                let mut given = runs();
                let failed = Arc::new(FailSend::default());
                given[0].transfers = Some(Arc::new(Recorder { sent: Mutex::default() }));
                given[1].transfers = Some(failed.clone());
                assert_eq!(program.run(given, Invocation::default()).err().unwrap().code, rime_pjrt::Code::InvalidArgument);
                pending.set(Ok(()));
                for event in earlier {
                    assert!(event.wait().is_err());
                }
                assert_eq!(*lock(&failed.channel), Some(7));
                assert!(program.run(runs(), Invocation::default()).is_err());
                for part in &*program.parts {
                    assert!(part.joined[0].status().is_err());
                }
            } else {
                for _ in 0..2 {
                    let mut given = runs();
                    if preview {
                        for (rank, run) in given.iter_mut().enumerate() {
                            run.transfers = Some(Arc::new(Preview { cuda: cuda.clone(), rank: rank as i64 }));
                        }
                    }
                    for end in program.run(given, Invocation::default()).unwrap() {
                        end.wait().unwrap();
                    }
                }
                for (part, total) in program.parts.iter().zip(totals) {
                    let received: Vec<u32> = total.to_host(&mut lock(&part.device.work)).unwrap();
                    assert_eq!(received, [4]);
                }
            }
        }
    }

    /// Non-hosted monolithic multi-GPU programs MUST launch every local rank concurrently on
    /// separate `Launcher` threads so GPFIFO backpressure during `cuGraphLaunch` on GPU 0 (waiting
    /// inside an in-graph peer barrier or collective) never prevents GPU 1's `cuGraphLaunch`.
    #[test]
    #[ignore = "uses two devices and the stand-in driver"]
    #[allow(unsafe_code)]
    fn monolithic_multi_gpu_program_launches_ranks_concurrently() {
        use std::ffi::{c_char, c_int, c_void};
        const RTLD_NOW: c_int = 2;
        const RTLD_NOLOAD: c_int = 4;
        unsafe extern "C" {
            fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
            fn dlclose(handle: *mut c_void) -> c_int;
        }
        struct BlockingWorldGuard {
            handle: *mut c_void,
            setter: unsafe extern "C" fn(*const c_char, c_int) -> c_int,
            id_bytes: [u8; CommunicatorId::BYTES],
        }
        impl Drop for BlockingWorldGuard {
            fn drop(&mut self) {
                // SAFETY: `setter` is resolved from the loaded stand-in driver (`libcuda.so.1`),
                // scoped strictly to this test's unique `CommunicatorId`, and `handle` stays alive
                // until `dlclose` below.
                unsafe {
                    let _ = (self.setter)(self.id_bytes.as_ptr().cast(), 0);
                    dlclose(self.handle);
                }
            }
        }
        let cuda = Arc::new(Cuda::open().unwrap());
        let id = CommunicatorId::new().unwrap();
        let devices = cuda.devices[..2].to_vec();
        let built = rime_pjrt::exchange::Room::run(devices, |peer, device| {
            let gpu = &device.gpu;
            let mut stream = gpu.stream().map_err(failed)?;
            let world = gpu.join(&id, &[0, 1], peer.own() as usize).map_err(failed)?;
            let src = gpu.from_host(&mut stream, BufferDType::U32, &[2], &[peer.own() + 1, 5]).map_err(failed)?;
            let dst = gpu.zeros(&mut stream, BufferDType::U32, &[2]).map_err(failed)?;
            let mut step = Step::new();
            let (vs, vd) = (step.tensor(&src), step.tensor(&dst));
            step.collective(&world, Collective::AllReduce(Reduction::Sum), &[(vs, vd)])
                .map_err(failed)?;
            let exchange = |mine: &[u8]| {
                let replies = peer.gather(&[0, 1], mine.to_vec()).map_err(std::io::Error::other)?;
                Ok(replies.iter().map(|bytes| bytes.to_vec()).collect())
            };
            let graph = gpu.compile_among(&mut stream, step, exchange).map_err(failed)?;
            stream.synchronize().map_err(failed)?;
            let part = Part {
                device,
                has_host_work: false,
                hosted: false,
                watch: None,
                cancel: graph.cancellation(),
                graph: Some(Mutex::new(graph)),
                joined: vec![world],
                given: Vec::new(),
                code_bytes: 0,
                stage_tiles: Vec::new(), direct_tiles: Vec::new(), loop_slot: None, work_inputs: HashMap::new(), cache_rows: RowTables::new(),
                eval_scratch: Mutex::default(),
                step_seq: AtomicU64::new(0),
            };
            Ok((part, dst))
        })
        .unwrap();
        let (parts, dsts): (Vec<_>, Vec<_>) = built.into_iter().unzip();
        let program = CudaProgram::new(parts, Arc::clone(&cuda.order), false).unwrap();
        assert!(program.workers.is_some(), "multi-GPU non-hosted program must allocate concurrent launchers");
        // SAFETY: `Cuda::open` loaded the stand-in `libcuda.so.1`, which exports
        // `extern "C" fn stand_in_blocking_graph_launch_world(const char*, int) -> int`.
        // Scoping by `id` isolates blocking `cuGraphLaunch` strictly to this test's communicator world.
        let guard = unsafe {
            let handle = dlopen(c"libcuda.so.1".as_ptr(), RTLD_NOW | RTLD_NOLOAD);
            assert!(!handle.is_null(), "libcuda.so.1 must already be loaded");
            let sym = dlsym(handle, c"stand_in_blocking_graph_launch_world".as_ptr());
            assert!(!sym.is_null(), "stand-in driver must export stand_in_blocking_graph_launch_world");
            let setter = std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_char, c_int) -> c_int>(sym);
            let id_bytes = id.to_bytes();
            let guard = BlockingWorldGuard { handle, setter, id_bytes };
            assert_eq!((guard.setter)(guard.id_bytes.as_ptr().cast(), 1), 1);
            guard
        };
        let runs: Vec<_> = (0..2)
            .map(|_| Run {
                inputs: vec![],
                outputs: vec![],
                after: vec![],
                transfers: None,
                context: None,
                run_id: 0,
                dynamic_extents: Vec::new(),
            })
            .collect();
        let events = program.run(runs, Invocation::default());
        drop(guard);
        for end in events.unwrap() {
            end.wait().unwrap();
        }
        for (part, dst) in program.parts.iter().zip(dsts) {
            let got: Vec<u32> = dst.to_host(&mut lock(&part.device.work)).unwrap();
            assert_eq!(got, [3, 10]);
        }
    }

    #[derive(Default)]
    struct FailSend {
        channel: Mutex<Option<i64>>,
    }

    /// A callback may upload to the calling rank and synchronously use
    /// the result on another GPU, over a link or through staging.
    struct Preview {
        cuda: Arc<Cuda>,
        rank: i64,
    }

    impl Transfers for Preview {
        fn send(&self, channel: i64, _: &[u8]) -> Result<(), Error> {
            let memory = self.cuda.allocate(self.rank, Space::Device, 4)?;
            let bytes = [self.rank as u8, channel as u8, 1, 2];
            let ready = memory.write(&bytes)?;
            for target in [1 - self.rank, 2] {
                let (on_peer, copied) = self.cuda.duplicate(&memory, (target, Space::Device), &ready)?;
                copied.wait()?;
                let mut got = [0; 4];
                on_peer.read(0, &mut got)?;
                assert_eq!(got, bytes);
            }
            Ok(())
        }

        fn receive(&self, _: i64, _: &mut [u8]) -> Result<(), Error> {
            unreachable!()
        }
    }

    impl Transfers for FailSend {
        fn send(&self, channel: i64, _: &[u8]) -> Result<(), Error> {
            *lock(&self.channel) = Some(channel);
            Err(Error::invalid("the designated transfer failed"))
        }

        fn receive(&self, _: i64, _: &mut [u8]) -> Result<(), Error> {
            unreachable!()
        }
    }

    /// Runs on `rime-runtime`'s stand-in for the driver and NCCL, which computes no kernels: what is only exchanged and
    /// moved by copies is all there. Two
    /// programs are started again and again by a thread each.
    #[test]
    #[ignore = "it needs four devices, and rows of elements to be exchanged by the stand-in for NCCL"]
    fn four_devices_exchange_what_they_have() {
        let (part, own) = ("tensor<2xi32>", "tensor<8xi32>");
        let groups = "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, use_global_device_ids, \
                      replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>";
        let ring = "source_target_pairs = dense<[[0, 1], [1, 2], [2, 3]]> : tensor<3x2xi64>, \
                    channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>";
        let program = format!(
            "\"builtin.module\"() ({{
               \"sdy.mesh\"() <{{mesh = #sdy.mesh<[\"d\"=4]>, sym_name = \"mesh\"}}> : () -> ()
               \"func.func\"() <{{sym_name = \"main\", function_type = ({own}) -> ({part}, {own}, {own}, {own})}}> ({{
                 ^bb0(%x: {own}):
                 %r:4 = \"sdy.manual_computation\"(%x) <{{
                   in_shardings = #sdy.sharding_per_value<[<@mesh, [{{\"d\"}}]>]>, manual_axes = #sdy<manual_axes{{\"d\"}}>,
                   out_shardings = #sdy.sharding_per_value<
                     [<@mesh, [{{}}]>, <@mesh, [{{}}]>, <@mesh, [{{\"d\"}}]>, <@mesh, [{{\"d\"}}]>]>}}> ({{
                   ^bb0(%a: {part}):
                   %sum = \"stablehlo.all_reduce\"(%a) <{{{groups}}}> ({{
                     ^bb0(%p: tensor<i32>, %q: tensor<i32>):
                     %s = \"stablehlo.add\"(%p, %q) : (tensor<i32>, tensor<i32>) -> tensor<i32>
                     \"stablehlo.return\"(%s) : (tensor<i32>) -> ()
                   }}) : ({part}) -> {part}
                   %all = \"stablehlo.all_gather\"(%a) <{{all_gather_dim = 0 : i64, {groups}}}> : ({part}) -> {own}
                   %next = \"stablehlo.collective_permute\"(%a) <{{{ring}}}> : ({part}) -> {part}
                   \"sdy.return\"(%sum, %all, %next, %a) : ({part}, {own}, {part}, {part}) -> ()
                 }}) : ({own}) -> ({part}, {own}, {own}, {own})
                 \"func.return\"(%r#0, %r#1, %r#2, %r#3) : ({part}, {own}, {own}, {own}) -> ()
               }}) : () -> ()
             }}) {{mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32}} : () -> ()"
        );
        let client = Client::new(Box::new(Cuda::open().expect("devices")));
        // Of a program for four partitions, whose arguments and results may be split where it does not say how: fields 5,
        // 12 and 18.
        let options = [0x1a, 7, 0x28, 4, 0x60, 1, 0x90, 1, 1];
        // Two by two they go their own ways, through a branch and a loop: what the runtime asks of all of them is asked of
        // those that meet. The stand-in could not compute which way that is.
        let pairs = "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, use_global_device_ids, \
                     replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>";
        let (int, word) = ("tensor<i32>", "tensor<ui32>");
        let sum = |of: &str| {
            format!(
                "\"stablehlo.all_reduce\"({of}) <{{{pairs}}}> ({{
                   ^bb0(%p: {int}, %q: {int}):
                   %s = \"stablehlo.add\"(%p, %q) : ({int}, {int}) -> {int}
                   \"stablehlo.return\"(%s) : ({int}) -> ()
                 }}) : ({part}) -> {part}"
            )
        };
        let compare = |a: &str, b: &str, by: &str| {
            format!(
                "\"stablehlo.compare\"({a}, {b}) <{{comparison_direction = #stablehlo<comparison_direction {by}>}}> : \
                 ({word}, {word}) -> tensor<i1>"
            )
        };
        let divided = format!(
            "\"builtin.module\"() ({{
               \"sdy.mesh\"() <{{mesh = #sdy.mesh<[\"d\"=4]>, sym_name = \"mesh\"}}> : () -> ()
               \"func.func\"() <{{sym_name = \"main\", function_type = ({own}) -> ({own})}}> ({{
                 ^bb0(%x: {own}):
                 %r = \"sdy.manual_computation\"(%x) <{{
                   in_shardings = #sdy.sharding_per_value<[<@mesh, [{{\"d\"}}]>]>, manual_axes = #sdy<manual_axes{{\"d\"}}>,
                   out_shardings = #sdy.sharding_per_value<[<@mesh, [{{\"d\"}}]>]>}}> ({{
                   ^bb0(%a: {part}):
                   %id = \"stablehlo.partition_id\"() : () -> {word}
                   %two = \"stablehlo.constant\"() <{{value = dense<2> : {word}}}> : () -> {word}
                   %one = \"stablehlo.constant\"() <{{value = dense<1> : {word}}}> : () -> {word}
                   %none = \"stablehlo.constant\"() <{{value = dense<0> : {word}}}> : () -> {word}
                   %row = \"stablehlo.divide\"(%id, %two) : ({word}, {word}) -> {word}
                   %first = {first}
                   %b = \"stablehlo.if\"(%first) ({{
                     %y = {of_a}
                     \"stablehlo.return\"(%y) : ({part}) -> ()
                   }}, {{
                     %y = {of_a}
                     %z = {of_y}
                     \"stablehlo.return\"(%z) : ({part}) -> ()
                   }}) : (tensor<i1>) -> {part}
                   %l:2 = \"stablehlo.while\"(%none, %b) ({{
                     ^bb0(%i: {word}, %c: {part}):
                     %more = {more}
                     \"stablehlo.return\"(%more) : (tensor<i1>) -> ()
                   }}, {{
                     ^bb0(%i: {word}, %c: {part}):
                     %n = \"stablehlo.add\"(%i, %one) : ({word}, {word}) -> {word}
                     %t = \"stablehlo.collective_permute\"(%c) <{{
                       source_target_pairs = dense<[[0, 1], [3, 2]]> : tensor<2x2xi64>,
                       channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>}}> : ({part}) -> {part}
                     \"stablehlo.return\"(%n, %t) : ({word}, {part}) -> ()
                   }}) : ({word}, {part}) -> ({word}, {part})
                   \"sdy.return\"(%l#1) : ({part}) -> ()
                 }}) : ({own}) -> {own}
                 \"func.return\"(%r) : ({own}) -> ()
               }}) : () -> ()
             }}) {{mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32}} : () -> ()",
            first = compare("%row", "%none", "EQ"),
            more = compare("%i", "%row", "LT"),
            of_a = sum("%a"),
            of_y = sum("%y"),
        );
        client.compile(divided.as_bytes(), &options).expect("a program whose devices go their own ways");
        let compile = || client.compile(program.as_bytes(), &options).expect("a program");
        let programs = [compile(), compile()];
        let run = |program: &rime_pjrt::client::Executable, first: i32| {
            let part = |device: i32| [first + 2 * device, first + 2 * device + 1];
            let given = |device: i32| {
                let bytes: Vec<u8> = part(device).iter().flat_map(|val| val.to_le_bytes()).collect();
                client.buffer(device.into(), Space::Device, Shape { element: Element::S32, dims: vec![2] }, &bytes).expect("a buffer")
            };
            let given: Vec<Buffer> = (0..4).map(given).collect();
            let ended = program.execute(&given.iter().collect::<Vec<_>>(), &[], &[]).expect("a run");
            for (device, (results, end)) in (0..4).zip(ended) {
                end.wait().expect("results");
                let read = |buffer: &Buffer| -> Vec<i32> {
                    let mut bytes = vec![0; buffer.shape().bytes()];
                    buffer.read(0, &mut bytes).expect("its bytes");
                    bytes.as_chunks::<4>().0.iter().map(|val| i32::from_le_bytes(*val)).collect()
                };
                let all: Vec<i32> = (0..4).flat_map(part).collect();
                let next = if device == 0 { [0, 0] } else { part(device - 1) };
                let want = [vec![4 * first + 12, 4 * first + 16], all, next.to_vec(), part(device).to_vec()];
                assert_eq!(results.iter().map(read).collect::<Vec<_>>(), want, "device {device}");
            }
        };
        std::thread::scope(|scope| {
            for (nth, program) in (0..).zip(&programs) {
                let run = &run;
                scope.spawn(move || (0..5).for_each(|turn| run(program, 100 * nth + turn)));
            }
            // Interleave peer and staged copies with the all-reduces.
            scope.spawn(|| {
                for turn in 0..10 {
                    let bytes = [turn; 8];
                    let shape = Shape { element: Element::S32, dims: vec![2] };
                    let source = client.buffer(0, Space::Device, shape, &bytes).unwrap();
                    for device in [1, 2] {
                        let copy = source.copy_to(device, Space::Device).unwrap();
                        let mut got = [0; 8];
                        copy.read(0, &mut got).unwrap();
                        assert_eq!(got, bytes);
                    }
                }
            });
        });
    }

    /// What needs devices that run, as nvgpu-lean's do and the stand-in for CUDA does not: programs whose kernels must
    /// run, and the host's pinned memory.
    mod running {
        use super::*;

        /// Neither the branch nor the loop contributes a value to the answer. The two
        /// callbacks are still observable, including those in a condition's final test.
        #[test]
        #[ignore = "runs the callbacks on the CUDA device as well as on the reference client"]
        fn nested_callbacks_survive_dead_result_elimination() {
            let module = r#""builtin.module"() ({
              "func.func"() <{sym_name = "main", function_type = (tensor<i32>) -> tensor<i32>}> ({
                ^bb0(%x: tensor<i32>):
                %zero = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
                %loop = "stablehlo.while"(%zero) ({
                  ^bb0(%i: tensor<i32>):
                  %test = "stablehlo.create_token"() : () -> !stablehlo.token
                  %sent = "stablehlo.send"(%i, %test) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 2>,
                    is_host_transfer = true}> : (tensor<i32>, !stablehlo.token) -> !stablehlo.token
                  %two = "stablehlo.constant"() <{value = dense<2> : tensor<i32>}> : () -> tensor<i32>
                  %more = "stablehlo.compare"(%i, %two) <{comparison_direction = #stablehlo<comparison_direction LT>,
                    compare_type = #stablehlo<comparison_type SIGNED>}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
                  "stablehlo.return"(%more) : (tensor<i1>) -> ()
                }, {
                  ^bb0(%j: tensor<i32>):
                  %unused = "stablehlo.case"(%j) ({
                    %t = "stablehlo.create_token"() : () -> !stablehlo.token
                    %a = "stablehlo.send"(%x, %t) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 2>,
                      is_host_transfer = true}> : (tensor<i32>, !stablehlo.token) -> !stablehlo.token
                    "stablehlo.return"(%x) : (tensor<i32>) -> ()
                  }, {
                    %u = "stablehlo.create_token"() : () -> !stablehlo.token
                    %b = "stablehlo.send"(%j, %u) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 2>,
                      is_host_transfer = true}> : (tensor<i32>, !stablehlo.token) -> !stablehlo.token
                    "stablehlo.return"(%j) : (tensor<i32>) -> ()
                  }) : (tensor<i32>) -> tensor<i32>
                  %one = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
                  %next = "stablehlo.add"(%j, %one) : (tensor<i32>, tensor<i32>) -> tensor<i32>
                  "stablehlo.return"(%next) : (tensor<i32>) -> ()
                }) : (tensor<i32>) -> tensor<i32>
                %never = "stablehlo.constant"() <{value = dense<false> : tensor<i1>}> : () -> tensor<i1>
                %answer = "stablehlo.select"(%never, %loop, %x) : (tensor<i1>, tensor<i32>, tensor<i32>) -> tensor<i32>
                "func.return"(%answer) : (tensor<i32>) -> ()
              }) : () -> ()
            }) : () -> ()"#;
            let host = Client::new(Box::new(rime_pjrt::host::Host::new(1)));
            let cuda = Client::new(Box::new(Cuda::open().unwrap()));
            for client in [host, cuda] {
                let program = client.compile(module.as_bytes(), &[]).unwrap();
                let x = client.buffer(0, Space::Device, Shape { element: Element::S32, dims: vec![] }, &7i32.to_le_bytes()).unwrap();
                let record = Arc::new(Recorder { sent: Mutex::new(Vec::new()) });
                let transfers: [Arc<dyn Transfers>; 1] = [record.clone()];
                let (out, end) = program.execute(&[&x], &[], &transfers).unwrap().remove(0);
                end.wait().unwrap();
                let mut result = [0; 4];
                out[0].read(0, &mut result).unwrap();
                assert_eq!(i32::from_le_bytes(result), 7);
                let sent = lock(&record.sent);
                let got: Vec<_> = sent.iter().map(|(id, bytes)| (*id, i32::from_le_bytes(bytes[..].try_into().unwrap()))).collect();
                assert_eq!(got, [(3, 0), (1, 7), (3, 1), (2, 1), (3, 2)]);
            }
        }

        /// A tensor's memory is the process's, of the device's that it may have, until it lets go: the pool's, which
        /// keeps it for the process's next.
        #[test]
        #[ignore = "it needs a device whose memory a pool holds, as nvgpu-lean's"]
        fn a_tensors_memory_is_held_by_the_process_of_what_it_may_have() {
            const BYTES: usize = 1 << 24;
            let cuda = Cuda::open().expect("a device");
            let before = cuda.memory(0).expect("statistics").expect("of a device");
            let memory = cuda.allocate(0, Space::Device, BYTES).expect("memory");
            memory.write(&vec![1; BYTES]).expect("an event").wait().expect("a write");
            let held = cuda.memory(0).expect("statistics").expect("of a device");
            let pool = held.pool.expect("its pool's");
            assert!(held.in_use >= before.in_use + BYTES as u64, "{before:?} then {held:?}");
            assert!(held.peak >= Some(held.in_use) && pool.0 >= held.in_use && pool.1 >= pool.0, "{held:?}");
            assert!(held.limit >= Some(held.in_use), "{held:?}");
        }

        /// Elements side by side of an argument, from a byte any tensor may start at, are read where the argument is:
        /// a view of it, made of where it is in each run. A view of a branch's private update
        /// has to wait for the branch's own storage before it can be bound.
        #[test]
        #[ignore = "it needs a device that runs programs, as nvgpu-lean's do"]
        fn a_program_reads_elements_side_by_side_where_its_argument_is() {
            let program = r#""builtin.module"() ({
  "func.func"() <{function_type = (tensor<4096xf32>, tensor<64xf32>, tensor<i32>, tensor<i32>) -> tensor<1024xf32>, sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%arg0: tensor<4096xf32>, %patch: tensor<64xf32>, %at: tensor<i32>, %which: tensor<i32>):
    %0 = "stablehlo.case"(%which) ({
      %1 = "stablehlo.slice"(%arg0) <{limit_indices = array<i64: 1088>, start_indices = array<i64: 64>, strides = array<i64: 1>}> : (tensor<4096xf32>) -> tensor<1024xf32>
      "stablehlo.return"(%1) : (tensor<1024xf32>) -> ()
    }, {
      %2 = "stablehlo.dynamic_update_slice"(%arg0, %patch, %at) : (tensor<4096xf32>, tensor<64xf32>, tensor<i32>) -> tensor<4096xf32>
      %3 = "stablehlo.slice"(%2) <{limit_indices = array<i64: 1088>, start_indices = array<i64: 64>, strides = array<i64: 1>}> : (tensor<4096xf32>) -> tensor<1024xf32>
      "stablehlo.return"(%3) : (tensor<1024xf32>) -> ()
    }) : (tensor<i32>) -> tensor<1024xf32>
    "func.return"(%0) : (tensor<1024xf32>) -> ()
  }) : () -> ()
}) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
            let client = Client::new(Box::new(Cuda::open().expect("a device")));
            let program = client.compile(program.as_bytes(), &[]).expect("a program");
            assert!(program.compiled().tensors.iter().any(|tensor| tensor.within.is_some()), "a view of the argument");
            let words = |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|val| val.to_le_bytes()).collect() };
            let scalar = |word: i32| {
                let shape = Shape { element: Element::S32, dims: vec![] };
                client.buffer(0, Space::Device, shape, &word.to_le_bytes()).unwrap()
            };
            let small = Shape { element: Element::F32, dims: vec![64] };
            let patch = client.buffer(0, Space::Device, small, &words(&[-7.0; 64])).unwrap();
            for (first, branch) in [(0.0, 0), (0.5, 1), (1.5, 0)] {
                let mut all: Vec<f32> = (0..4096).map(|at| at as f32 + first).collect();
                let shape = Shape { element: Element::F32, dims: vec![4096] };
                let given = client.buffer(0, Space::Device, shape, &words(&all)).expect("a buffer");
                let args = [&given, &patch, &scalar(73), &scalar(branch)];
                let (results, end) = program.execute(&args, &[], &[]).expect("a run").remove(0);
                end.wait().expect("results");
                let mut bytes = vec![0; 4096];
                results[0].read(0, &mut bytes).expect("its bytes");
                if branch != 0 { all[73..137].fill(-7.0); }
                assert!(bytes == words(&all[64..1088]), "from {first}");
            }
        }

        /// Where XLA's debug options ask that runs agree (`xla_gpu_deterministic_ops`), the rows of a scatter that go to
        /// one place, as an embedding's gradient's do, are added in one order: two runs give the same bits, the sums of
        /// what goes to each row.
        #[test]
        #[ignore = "it needs a device that runs kernels, as nvgpu-lean's do"]
        fn a_scatters_rows_are_added_alike_in_every_run_where_runs_are_to_agree() {
            let (table, at, rows) = ("tensor<64x128xf32>", "tensor<512x1xi32>", "tensor<512x128xf32>");
            let program = format!(
                "\"builtin.module\"() ({{
                   \"func.func\"() <{{function_type = ({table}, {at}, {rows}) -> {table}, sym_name = \"main\"}}> ({{
                   ^bb0(%table: {table}, %at: {at}, %rows: {rows}):
                     %sums = \"stablehlo.scatter\"(%table, %at, %rows) <{{scatter_dimension_numbers = #stablehlo.scatter<
                       update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0],
                       index_vector_dim = 1>}}> ({{
                       ^bb0(%old: tensor<f32>, %new: tensor<f32>):
                       %sum = \"stablehlo.add\"(%old, %new) : (tensor<f32>, tensor<f32>) -> tensor<f32>
                       \"stablehlo.return\"(%sum) : (tensor<f32>) -> ()
                     }}) : ({table}, {at}, {rows}) -> {table}
                     \"func.return\"(%sums) : ({table}) -> ()
                   }}) : () -> ()
                 }}) {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} : () -> ()"
            );
            // The build options' debug options, with `xla_gpu_deterministic_ops`.
            let deterministic = [0x1a, 5, 0x1a, 3, 0xa0, 0x09, 1];
            let client = Client::new(Box::new(Cuda::open().expect("a device")));
            let program = client.compile(program.as_bytes(), &deterministic).expect("a program");
            let words = |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|val| val.to_le_bytes()).collect() };
            let places: Vec<i32> = (0..512).map(|nth| nth * 37 % 61).collect();
            let added: Vec<f32> = (0..512 * 128).map(|nth| ((nth * 7919 % 1000) as f32 - 500.0) / 7.0).collect();
            let given = [
                (vec![64, 128], words(&vec![0.0; 64 * 128]), Element::F32),
                (vec![512, 1], places.iter().flat_map(|place| place.to_le_bytes()).collect(), Element::S32),
                (vec![512, 128], words(&added), Element::F32),
            ];
            let buffers: Vec<_> = given
                .into_iter()
                .map(|(dims, bytes, element)| client.buffer(0, Space::Device, Shape { element, dims }, &bytes).expect("a buffer"))
                .collect();
            let run = || {
                let (results, end) = program.execute(&buffers.iter().collect::<Vec<_>>(), &[], &[]).expect("a run").remove(0);
                end.wait().expect("results");
                let mut bytes = vec![0; 64 * 128 * 4];
                results[0].read(0, &mut bytes).expect("its bytes");
                bytes.as_chunks::<4>().0.iter().map(|word| f32::from_le_bytes(*word)).collect::<Vec<f32>>()
            };
            let first = run();
            assert!(first.iter().zip(run()).all(|(one, other)| one.to_bits() == other.to_bits()), "two runs agree");
            let mut sums = vec![0.0f64; 64 * 128];
            for (nth, place) in places.iter().enumerate() {
                for column in 0..128 {
                    sums[*place as usize * 128 + column] += f64::from(added[nth * 128 + column]);
                }
            }
            let near = first.iter().zip(&sums).all(|(found, sum)| (f64::from(*found) - sum).abs() <= 1e-3 * sum.abs().max(1.0));
            assert!(near, "the sums of what goes to each row");
        }

        /// JAX's memory kinds on a device: a program takes a tensor in the host's pinned memory, which the device
        /// reaches, moves it to the device's own, doubles it there, and gives it back in the host's.
        #[test]
        #[ignore = "it needs a device that maps the host's memory, as nvgpu-lean's do"]
        fn a_program_takes_and_gives_tensors_in_the_hosts_pinned_memory() {
            let program = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../rime-pjrt/tests/fixtures/pinned.generic.mlir"));
            let client = Client::new(Box::new(Cuda::open().expect("a device")));
            let program = client.compile(program.as_bytes(), &[]).expect("a program");
            let words = |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|val| val.to_le_bytes()).collect() };
            let shape = Shape { element: Element::F32, dims: vec![3] };
            let given = client.buffer(0, Space::PinnedHost, shape, &words(&[1.0, 2.0, 3.0])).expect("a buffer");
            let (results, end) = program.execute(&[&given], &[], &[]).expect("a run").remove(0);
            end.wait().expect("results");
            let mut bytes = vec![0; 12];
            results[0].read(0, &mut bytes).expect("its bytes");
            assert_eq!((results[0].space(), bytes), (Space::PinnedHost, words(&[2.0, 4.0, 6.0])));
        }

        /// The gradient of a scan that offloads what its turns keep for the way back to the host's pinned memory, run on a
        /// device that maps the host's memory: as it is computed by definition, and its residuals are in the host's memory.
        /// Its products are of every bit of their floats, as the definition's are, rather than of TF32's.
        #[test]
        #[ignore = "it needs a device that maps the host's memory and runs kernels, as nvgpu-lean's do"]
        fn what_a_program_offloads_to_the_host_comes_back_for_the_way_back() {
            let program = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../rime-pjrt/tests/fixtures/offload.generic.mlir"));
            let program = program.replace("precision DEFAULT", "precision HIGHEST");
            let program = program.as_bytes();
            let device = Client::new(Box::new(Cuda::open().expect("a device")));
            let defined = Client::new(Box::new(rime_pjrt::host::Host::new(1)));
            let (ws, x) = ([4, 16, 16], [8, 16]);
            let numbers = |count: usize, scale: f32| -> Vec<u8> {
                (0..count).flat_map(|nth| ((nth % 7) as f32 * scale - 0.3).to_le_bytes()).collect()
            };
            let run = |client: &Client| -> Vec<f32> {
                let program = client.compile(program, &[]).expect("a program");
                let hosted = program.compiled().tensors.iter().filter(|tensor| tensor.space == Space::PinnedHost).count();
                let shape = |dims: &[u64]| Shape { element: Element::F32, dims: dims.to_vec() };
                let ws = client.buffer(0, Space::Device, shape(&ws), &numbers(4 * 16 * 16, 0.05)).expect("weights");
                let x = client.buffer(0, Space::Device, shape(&x), &numbers(8 * 16, 0.1)).expect("inputs");
                let (results, end) = program.execute(&[&ws, &x], &[], &[]).expect("a run").remove(0);
                end.wait().expect("results");
                let mut bytes = vec![0; 4 * 16 * 16 * 4];
                results[0].read(0, &mut bytes).expect("its bytes");
                assert_eq!(hosted, 1);
                bytes.as_chunks::<4>().0.iter().map(|word| f32::from_le_bytes(*word)).collect()
            };
            let (found, want) = (run(&device), run(&defined));
            for (found, want) in found.iter().zip(&want) {
                assert!((found - want).abs() <= 1e-4 * want.abs().max(1.0), "{found} for {want}");
            }
        }

        // Independent PJRT clients, each owning two of the four devices.
        // The rendezvous store is available during client creation only.
        fn across_processes(run: impl Fn(Client) + Sync) {
            #[derive(Default)]
            struct Store(Mutex<HashMap<String, Vec<u8>>>, Condvar);
            impl rime_pjrt::cluster::Store for Store {
                fn put(&self, key: &str, value: &[u8]) -> Result<(), Error> {
                    assert!(lock(&self.0).insert(key.to_owned(), value.to_vec()).is_none());
                    self.1.notify_all();
                    Ok(())
                }

                fn get(&self, key: &str) -> Result<Vec<u8>, Error> {
                    let store = self.1.wait_while(lock(&self.0), |s| !s.contains_key(key)).unwrap();
                    Ok(store[key].clone())
                }
            }
            let cuda = Cuda::open().unwrap();
            let clients = {
                let store = Store::default();
                std::thread::scope(|scope| {
                    let join = |process: i32| {
                        let mut target = cuda.target.clone();
                        target.devices = vec![0, 1];
                        target.peers.retain(|&(a, b)| a < 2 && b < 2);
                        let devices = cuda.devices.as_chunks::<2>().0[process as usize].to_vec();
                        let local = Cuda { target, devices, order: Arc::default() };
                        Client::join(Box::new(local), process, 2, None, &store).unwrap()
                    };
                    let first = scope.spawn(move || join(0));
                    let second = join(1);
                    [first.join().unwrap(), second]
                })
            };
            std::thread::scope(|scope| {
                let [first, second] = clients;
                let run = &run;
                scope.spawn(move || run(first));
                run(second);
            });
        }

        /// Transpose shards and gather the same input in non-device order.
        /// Keep both launches in flight, with different bindings and a
        /// partial vector at the end of each transposed row.
        #[test]
        #[ignore = "needs four peer devices that execute kernels"]
        fn direct_exchanges_follow_the_current_binding_and_group_order() {
            let text = r#""builtin.module"() ({
              "sdy.mesh"() <{mesh = #sdy.mesh<["d"=4]>, sym_name = "m"}> : () -> ()
              "func.func"() <{sym_name = "main", function_type = (tensor<16x257xi32>, tensor<16x257xi32>) -> (tensor<16x257xi32>, tensor<16x257xi32>, tensor<16x257xi32>)}> ({
              ^bb0(%x: tensor<16x257xi32>, %z: tensor<16x257xi32>):
                %y:3 = "sdy.manual_computation"(%x, %z) <{
                  in_shardings = #sdy.sharding_per_value<[<@m, [{"d"}, {}]>, <@m, [{"d"}, {}]>]>, manual_axes = #sdy<manual_axes{"d"}>,
                  out_shardings = #sdy.sharding_per_value<[<@m, [{}, {}]>, <@m, [{}, {}]>, <@m, [{"d"}, {}]>]>}> ({
                ^bb0(%a: tensor<4x257xi32>, %b: tensor<4x257xi32>):
                  %g:2 = "stablehlo.all_gather"(%a, %b) <{all_gather_dim = 0 : i64, use_global_device_ids,
                    channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
                    replica_groups = dense<[[2, 0, 3, 1]]> : tensor<1x4xi64>}> : (tensor<4x257xi32>, tensor<4x257xi32>) -> (tensor<16x257xi32>, tensor<16x257xi32>)
                  %t = "stablehlo.all_to_all"(%a) <{split_dimension = 0 : i64, concat_dimension = 0 : i64, split_count = 4 : i64,
                    channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>,
                    replica_groups = dense<[[2, 0, 3, 1]]> : tensor<1x4xi64>}> : (tensor<4x257xi32>) -> tensor<4x257xi32>
                  "sdy.return"(%g#0, %g#1, %t) : (tensor<16x257xi32>, tensor<16x257xi32>, tensor<4x257xi32>) -> ()
                }) : (tensor<16x257xi32>, tensor<16x257xi32>) -> (tensor<16x257xi32>, tensor<16x257xi32>, tensor<16x257xi32>)
                "func.return"(%y#0, %y#1, %y#2) : (tensor<16x257xi32>, tensor<16x257xi32>, tensor<16x257xi32>) -> ()
              }) : () -> ()
            }) {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
            let client = Client::new(Box::new(Cuda::open().unwrap()));
            let options = [0x1a, 7, 0x28, 4, 0x60, 1, 0x90, 1, 1];
            let serialized = client.compile(text.as_bytes(), &options).unwrap().serialize().unwrap();
            let program = client.deserialize(&serialized, None).unwrap();
            let target = client.backend().target();
            let rank_order = [2usize, 0, 3, 1];
            let mut disconnected = target.clone();
            disconnected.peers.remove(&(0, 3));
            let staged = rime_pjrt::compile::compile(
                rime_pjrt::program::Program::read(text.as_bytes()).unwrap(),
                &rime_pjrt::options::Options::read(&options).unwrap(), &disconnected,
            ).unwrap();
            assert!(program.compiled().workspace < staged.workspace);
            let row = |batch: usize, rank: usize, piece: usize| {
                (0..257).flat_map(move |i| (((batch * 4 + rank) * 4 + piece) as i32 * 257 + i).to_le_bytes())
            };
            let input = |batch, rank| (0..4).flat_map(move |piece| row(batch, rank, piece)).collect::<Vec<u8>>();
            let exercise = |client: &Client, program: &rime_pjrt::client::Executable| {
                let local: Vec<_> = program.devices().iter().copied().enumerate()
                    .filter(|(_, id)| program.local_devices().contains(id)).collect();
                let submit = |batch| {
                    let buffers = local.iter().flat_map(|&(rank, device)| [batch, batch + 2].map(|which| {
                        let shape = Shape { element: Element::S32, dims: vec![4, 257] };
                        client.buffer(device, Space::Device, shape, &input(which, rank)).unwrap()
                    })).collect::<Vec<_>>();
                    let refs = buffers.iter().collect::<Vec<_>>();
                    (program.execute(&refs, &[], &[]).unwrap(), buffers)
                };
                for (batch, (results, inputs)) in [submit(0), submit(1)].into_iter().enumerate() {
                    assert_eq!(results.len() * 2, inputs.len());
                    let [all, other] = [batch, batch + 2].map(|which| {
                        rank_order.into_iter().flat_map(|rank| input(which, rank)).collect::<Vec<_>>()
                    });
                    for (&(rank, _), (outputs, done)) in local.iter().zip(results) {
                        done.wait().unwrap();
                        let piece = rank_order.iter().position(|r| *r == rank).unwrap();
                        let transposed = rank_order.into_iter().flat_map(|src| row(batch, src, piece)).collect::<Vec<_>>();
                        assert_eq!(outputs.len(), 3);
                        for (output, expected) in outputs.iter().zip([&all, &other, &transposed]) {
                            let mut got = vec![0; expected.len()];
                            output.read(0, &mut got).unwrap();
                            assert_eq!(&got, expected);
                        }
                    }
                }
            };
            exercise(&client, &program);
            across_processes(|client| {
                // Reload the direct executable onto an interleaved global
                // assignment. Both operations now cross the process boundary.
                let options = [0x1a, 25, 0x28, 4, 0x60, 1, 0x90, 1, 1, 0x4a, 16,
                    26, 2, 8, 2, 26, 2, 8, 0, 26, 2, 8, 3, 26, 2, 8, 1];
                let program = client.deserialize(&serialized, Some(&options)).unwrap();
                let addressable = if client.backend().target().topology.process == 0 { [0, 1] } else { [2, 3] };
                assert_eq!(program.local_devices(), addressable);
                exercise(&client, &program);
            });
        }

        /// JAX's `ragged_all_to_all` within `shard_map`, compiled and run on four devices: each device's updates of its rows
        /// land in the output of the device each is for, where the update says. The stand-in computes no kernels, which
        /// write the rows; nvgpu-lean's devices do.
        #[test]
        #[ignore = "it needs four devices that run kernels, as nvgpu-lean's do"]
        fn four_devices_land_ragged_rows_where_they_say() {
            const EACH: usize = 2;
            let (rows, landing, updates) = (4_usize, 16_usize, 4 * EACH);
            let (part, out, index) = ("tensor<4x2xi32>", "tensor<16x2xi32>", "tensor<8xi32>");
            let (all_rows, all_out, all_index) = ("tensor<16x2xi32>", "tensor<64x2xi32>", "tensor<32xi32>");
            let split = |rank: usize| if rank == 2 { "<@mesh, [{\"d\"}, {}]>" } else { "<@mesh, [{\"d\"}]>" };
            let given = [2, 2, 1, 1, 1, 1].map(split).join(", ");
            let module = |before: &str, after: &str| format!(
                "\"builtin.module\"() ({{
                   \"sdy.mesh\"() <{{mesh = #sdy.mesh<[\"d\"=4]>, sym_name = \"mesh\"}}> : () -> ()
                   \"func.func\"() <{{sym_name = \"main\", function_type = ({all_rows}, {all_out}, {all_index}, {all_index}, \
                     {all_index}, {all_index}) -> ({all_out})}}> ({{
                     ^bb0(%r: {all_rows}, %o: {all_out}, %a: {all_index}, %b: {all_index}, %c: {all_index}, %d: {all_index}):
                     %y = \"sdy.manual_computation\"(%r, %o, %a, %b, %c, %d) <{{
                       in_shardings = #sdy.sharding_per_value<[{given}]>, manual_axes = #sdy<manual_axes{{\"d\"}}>,
                       out_shardings = #sdy.sharding_per_value<[{landed}]>}}> ({{
                       ^bb0(%rp: {part}, %op: {out}, %ap: {index}, %bp: {index}, %cp: {index}, %dp: {index}):
                       {before}
                       %z = \"stablehlo.custom_call\"(%rp, %op, %ap, %bp, %cp, %dp) <{{api_version = 4 : i32,
                         backend_config = {{channel_id = 1 : i64, replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>}},
                         call_target_name = \"ragged_all_to_all\"}}> : ({part}, {out}, {index}, {index}, {index}, {index}) -> {out}
                       {after}
                       \"sdy.return\"(%z) : ({out}) -> ()
                     }}) : ({all_rows}, {all_out}, {all_index}, {all_index}, {all_index}, {all_index}) -> {all_out}
                     \"func.return\"(%y) : ({all_out}) -> ()
                   }}) : () -> ()
                 }}) {{mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32}} : () -> ()",
                landed = split(2),
            );
            let client = Client::new(Box::new(Cuda::open().expect("devices")));
            let options = [0x1a, 7, 0x28, 4, 0x60, 1, 0x90, 1, 1];
            let program = client.compile(module("", "").as_bytes(), &options).expect("a program");
            let start = |d: usize, i: usize| ((d + 2 * i) % 3) as i32;
            let size = |d: usize, i: usize| ((d + i) % 3) as i32;
            let land = |d: usize, i: usize| ((d * EACH + i % EACH) * 2) as i32;
            let received = |d: usize, i: usize| size(i / EACH, d * EACH + i % EACH);
            let row = |d: usize, r: usize| [(100 * d + 10 * r) as i32, (100 * d + 10 * r + 1) as i32];
            let words = |numbers: &[i32]| -> Vec<u8> { numbers.iter().flat_map(|val| val.to_le_bytes()).collect() };
            let arguments = |client: &Client, devices: &[i64]| {
                let buffer = |device: usize, dims: &[u64], numbers: &[i32]| {
                    let shape = Shape { element: Element::S32, dims: dims.to_vec() };
                    client.buffer(device as i64, Space::Device, shape, &words(numbers)).expect("a buffer")
                };
                let indices = |device: usize, of: &dyn Fn(usize, usize) -> i32| {
                    buffer(device, &[updates as u64], &(0..updates).map(|i| of(device, i)).collect::<Vec<i32>>())
                };
                let mut given: Vec<Buffer> = Vec::new();
                for &id in devices {
                    let device = id as usize;
                    given.push(buffer(device, &[rows as u64, 2], &(0..rows).flat_map(|r| row(device, r)).collect::<Vec<i32>>()));
                    given.push(buffer(device, &[landing as u64, 2], &vec![-1; landing * 2]));
                    for of in [&start as &dyn Fn(usize, usize) -> i32, &size, &land, &received] {
                        given.push(indices(device, of));
                    }
                }
                given
            };
            let given = arguments(&client, program.local_devices());
            // An interrupted sender cannot strand a peer waiting at either
            // barrier. A different program then takes the same buffers again.
            let send = |value: &str, ty: &str, channel: u32| format!(
                "%token{channel} = \"stablehlo.create_token\"() : () -> !stablehlo.token
                 %sent{channel} = \"stablehlo.send\"({value}, %token{channel}) <{{
                   channel_handle = #stablehlo.channel_handle<handle = {channel}, type = 2>, is_host_transfer = true
                 }}> : ({ty}, !stablehlo.token) -> !stablehlo.token"
            );
            let with_transfers = module(&send("%rp", part, 3), &send("%z", out, 4));
            let interrupted = client.compile(with_transfers.as_bytes(), &options).unwrap();
            let given: Vec<_> = given.iter().collect();
            let fail = Arc::new(FailSend::default());
            let mut hosts: Vec<Arc<dyn Transfers>> = (0..4).map(|_| {
                Arc::new(Recorder { sent: Mutex::new(Vec::new()) }) as Arc<dyn Transfers>
            }).collect();
            hosts[1] = fail.clone();
            let outcome = interrupted.execute(&given, &[], &hosts);
            assert_eq!(outcome.err().unwrap().code, rime_pjrt::Code::InvalidArgument);
            assert_eq!(*lock(&fail.channel), Some(3));
            assert!(interrupted.execute(&given, &[], &hosts).is_err());
            drop(interrupted);
            let check = |program: &rime_pjrt::client::Executable, given: &[&Buffer]| {
                let ended = program.execute(given, &[], &[]).expect("a run");
                for (&device, (results, end)) in program.local_devices().iter().zip(ended) {
                    let to = device as usize;
                    end.wait().expect("results");
                    let mut want = vec![-1; landing * 2];
                    for from in 0..4 {
                        for i in to * EACH..(to + 1) * EACH {
                            for r in 0..size(from, i) as usize {
                                let at = (land(from, i) as usize + r) * 2;
                                want[at..at + 2].copy_from_slice(&row(from, start(from, i) as usize + r));
                            }
                        }
                    }
                    let mut bytes = vec![0; results[0].shape().bytes()];
                    results[0].read(0, &mut bytes).expect("its bytes");
                    assert_eq!(bytes, words(&want), "device {to}");
                }
            };
            check(&program, &given);
            let serialized = program.serialize().unwrap();
            across_processes(|client| {
                // The cache can be warm on only one process. Replanning
                // the peer route and compiling fresh must name one load.
                let program = if client.backend().target().topology.process == 0 {
                    client.deserialize(&serialized, None).unwrap()
                } else {
                    client.compile(module("", "").as_bytes(), &options).unwrap()
                };
                let inputs = arguments(&client, program.local_devices());
                let given = inputs.iter().collect::<Vec<_>>();
                let interrupted = client.compile(with_transfers.as_bytes(), &options).unwrap();
                let callbacks = program.local_devices().iter().map(|&device| -> Arc<dyn Transfers> {
                    if device == 1 { Arc::new(FailSend::default()) }
                    else { Arc::new(Recorder { sent: Mutex::new(Vec::new()) }) }
                }).collect::<Vec<_>>();
                // One owner fails its transfer before the NCCL graph.
                // The other cannot enter the collective or wait forever.
                assert!(interrupted.execute(&given, &[], &callbacks).is_err());
                check(&program, &given);
            });
        }
    }

    /// On whichever device the process sees. Another stream is refused memory that this one still holds.
    /// The process's one backend for its devices, as a framework's one client is, which the tests that run on every
    /// device share: each that opened its own would reserve all of a device's memory again.
    fn shared() -> &'static Cuda {
        static CUDA: std::sync::OnceLock<Cuda> = std::sync::OnceLock::new();
        CUDA.get_or_init(|| Cuda::open().expect("a device"))
    }

    #[test]
    fn what_has_ended_holds_no_memory() {
        let cuda = shared();
        let device = &cuda.devices[0];
        let memory = cuda.allocate(0, Space::Device, 4).expect("memory");
        memory.write(&[1; 4]).expect("an event").wait().expect("a write");
        let tensor = memory.as_any().downcast_ref::<CudaMemory>().and_then(|memory| memory.tensor.as_ref());
        let mut other = device.gpu.stream().expect("a stream");
        tensor.expect("a tensor").write(&mut other, &[2u8; 4]).expect("nothing holds it");
        other.synchronize().expect("a write");
        let mut bytes = [0; 4];
        memory.read(0, &mut bytes).expect("its bytes");
        assert_eq!(bytes, [2; 4]);
    }

    /// Memory another owns on the device is a buffer's where it is: what is there is read through the view and what is
    /// written through it is there, after what the other's stream (here CUDA's legacy one) holds; and the other is told
    /// once nothing here holds it.
    #[test]
    fn a_view_reaches_memory_another_owns_where_it_is() {
        let cuda = shared();
        let theirs = cuda.allocate(0, Space::Device, 8).expect("memory");
        theirs.write(&[1, 2, 3, 4, 5, 6, 7, 8]).expect("an event").wait().expect("a write");
        let (tell, told) = channel();
        let release = Box::new(move || {
            let other = cuda.allocate(0, Space::Device, 8).unwrap();
            other.write(&[7; 8]).unwrap().wait().unwrap();
            tell.send(()).expect("the test waits to be told");
        });
        let stream = cuda.external_stream(0).unwrap() as u64;
        let (view, ready) = cuda.view((0, Space::Device), (theirs.address(), 8), release, Some(stream)).expect("a view");
        ready.wait().expect("the other's work");
        assert_eq!(view.address(), theirs.address());
        let mut bytes = [0; 8];
        view.read(0, &mut bytes).expect("its bytes");
        assert_eq!(bytes, [1, 2, 3, 4, 5, 6, 7, 8]);
        let (legacy, ready) = cuda.view((0, Space::Device), (theirs.address(), 8), Box::new(|| ()), Some(1)).unwrap();
        ready.wait().unwrap();
        view.write(&[9; 8]).expect("an event").wait().expect("a write");
        legacy.read(0, &mut bytes).expect("its bytes");
        assert_eq!(bytes, [9; 8]);
        assert!(told.try_recv().is_err(), "let go of while a buffer holds it");
        // A stream may release its final reference while retiring work.
        // The callback must be free to submit work on the same stream.
        let work = lock(&cuda.devices[0].work);
        drop(view);
        drop(work);
        assert_eq!(told.recv_timeout(std::time::Duration::from_secs(60)), Ok(()));
    }

    /// A read waits for nothing where it is asked for: its bytes are copied after what was put on the device before it and
    /// before what comes after, and given once they are there. A copy of memory on its own device is the device's.
    #[test]
    #[ignore = "it needs a CUDA driver, as rime-runtime's stand-in for one is"]
    fn reads_and_copies_wait_for_nothing_and_come_in_the_device_order() {
        let cuda = Cuda::open().expect("a device");
        let memory = cuda.allocate(0, Space::Device, 8).expect("memory");
        let written = memory.write(&[1, 2, 3, 4, 5, 6, 7, 8]).expect("an event");
        let (copy, copied) = cuda.duplicate(&memory, (0, Space::Device), &written).expect("a copy");
        let (tell, told) = channel();
        let pending = copy.start_read(2, 4, &copied).unwrap();
        let read = pending(Box::new(move |bytes| tell.send(bytes.to_vec()).unwrap()));
        // What comes after the read does not change what it reads.
        memory.write(&[0; 8]).expect("an event");
        copy.write(&[9; 8]).expect("an event").wait().expect("a write");
        read.wait().expect("the read");
        assert_eq!(told.recv(), Ok(vec![3, 4, 5, 6]));
        // A cross-device transfer is ordered by CUDA events. It can be
        // submitted while an earlier completion is still pending on the host.
        for device in [1, 2] {
            let word = [device as u8; 8];
            let put = memory.write(&word).unwrap();
            let pending = Event::default();
            let (other, ready) = cuda.duplicate(&memory, (device, Space::Device), &pending).unwrap();
            let changed = memory.write(&[0; 8]).unwrap();
            assert!(ready.outcome().is_none());
            pending.set(Ok(()));
            put.wait().unwrap();
            ready.wait().unwrap();
            changed.wait().unwrap();
            let (pinned, offload) = cuda.duplicate(&other, (0, Space::PinnedHost), &ready).unwrap();
            let (restored, on_device) = cuda.duplicate(&pinned, (device, Space::Device), &offload).unwrap();
            offload.wait().unwrap();
            // Direct zero-DMA read and ready `start_read` lease on `Space::PinnedHost`:
            // while the `PinnedReadLease` is live, concurrent GPU writes are rejected; once
            // delivered synchronously, the lease drops immediately so subsequent writes succeed.
            let mut pin_got = [0; 6];
            pinned.read(1, &mut pin_got).unwrap();
            assert_eq!(pin_got, [device as u8; 6]);
            // Oversized length on a tiny pinned tensor must fail range validation before allocating.
            assert!(pinned.start_read(0, usize::MAX, &Event::over(Ok(()))).is_err());
            let (pin_tell, pin_told) = channel();
            let pin_delivery = pinned.start_read(2, 4, &offload).unwrap();
            assert!(pinned.write(&[0x55; 8]).is_err(), "active pinned read lease must exclude GPU writes");
            let pin_done = pin_delivery(Box::new(move |bytes| pin_tell.send(bytes.to_vec()).unwrap()));
            assert!(pin_done.is_ok(), "ready pinned_host delivery completes synchronously and drops its lease");
            let pin_overwrite = pinned.write(&[0x55; 8]).unwrap();
            // Even a safe `Memory` caller passing an already-ready event while `pin_overwrite` is
            // still queued on `work` orders cleanly without racing via lease check + fallback.
            let (after_tell, after_told) = channel();
            let after_delivery = pinned.start_read(0, 4, &Event::over(Ok(()))).unwrap();
            let after_done = after_delivery(Box::new(move |bytes| after_tell.send(bytes.to_vec()).unwrap()));
            pin_done.wait().unwrap();
            pin_overwrite.wait().unwrap();
            after_done.wait().unwrap();
            assert_eq!(pin_told.recv(), Ok(vec![device as u8; 4]));
            assert_eq!(after_told.recv(), Ok(vec![0x55; 4]));
            drop((other, pinned));
            on_device.wait().unwrap();
            let mut got = [0; 6];
            restored.read(1, &mut got).unwrap();
            assert_eq!(got, [device as u8; 6]);
        }
    }

    /// What a test's host was sent, and gives back.
    struct Recorder {
        sent: Mutex<Vec<(i64, Vec<u8>)>>,
    }

    impl Transfers for Recorder {
        fn send(&self, channel: i64, bytes: &[u8]) -> Result<(), Error> {
            lock(&self.sent).push((channel, bytes.to_vec()));
            Ok(())
        }

        fn receive(&self, channel: i64, into: &mut [u8]) -> Result<(), Error> {
            into.iter_mut().enumerate().for_each(|(nth, byte)| *byte = channel as u8 * 10 + nth as u8);
            Ok(())
        }
    }

    /// A program that hands a tensor to the host and takes one back runs to the first, calls the host, and goes on with
    /// what it gave: as JAX's callbacks on a TPU do, on whichever device the process sees.
    #[test]
    #[ignore = "it needs a CUDA driver, as rime-runtime's stand-in for one is"]
    fn a_program_sends_to_the_host_and_takes_back_what_it_gives() {
        let (row, token) = ("tensor<4xui8>", "!stablehlo.token");
        let handle = |id: u32, kind: u32| format!("channel_handle = #stablehlo.channel_handle<handle = {id}, type = {kind}>");
        let module = format!(
            "\"builtin.module\"() ({{
               \"func.func\"() <{{sym_name = \"main\", function_type = ({row}) -> {row}}}> ({{
                 ^bb0(%x: {row}):
                 %t0 = \"stablehlo.create_token\"() : () -> {token}
                 %t1 = \"stablehlo.send\"(%x, %t0) <{{{}, is_host_transfer = true}}> : ({row}, {token}) -> {token}
                 %y:2 = \"stablehlo.recv\"(%t1) <{{{}, is_host_transfer = true}}> : ({token}) -> ({row}, {token})
                 \"func.return\"(%y#0) : ({row}) -> ()
               }}) : () -> ()
             }}) : () -> ()",
            handle(1, 2),
            handle(2, 3),
        );
        let client = Client::new(Box::new(Cuda::open().expect("a device")));
        let program = client.compile(module.as_bytes(), &[]).expect("a program");
        let given = client.buffer(0, Space::Device, Shape { element: Element::U8, dims: vec![4] }, &[1, 2, 3, 4]);
        let host = Arc::new(Recorder { sent: Mutex::new(Vec::new()) });
        let transfers: [Arc<dyn Transfers>; 1] = [host.clone()];
        let (results, end) = program.execute(&[&given.expect("a buffer")], &[], &transfers).expect("a run").remove(0);
        end.wait().expect("results");
        let mut got = [0; 4];
        results[0].read(0, &mut got).expect("its bytes");
        assert_eq!(got, [20, 21, 22, 23]);
        assert_eq!(*lock(&host.sent), [(1, vec![1, 2, 3, 4])]);
    }

    /// Rank zero can reach an outer sum before rank one requests a
    /// preview that runs this same executable across both GPUs.
    #[test]
    #[ignore = "uses two devices and the stand-in NCCL"]
    fn a_mesh_callback_reenters_its_own_executable() {
        let module = r#""builtin.module"() ({
          "sdy.mesh"() <{mesh = #sdy.mesh<["d"=2]>, sym_name = "mesh"}> : () -> ()
          "func.func"() <{sym_name = "main", function_type = (tensor<2xi32>) -> tensor<1xi32>}> ({
            ^bb0(%x: tensor<2xi32>):
            %r = "sdy.manual_computation"(%x) <{
              in_shardings = #sdy.sharding_per_value<[<@mesh, [{"d"}]>]>, manual_axes = #sdy<manual_axes{"d"}>,
              out_shardings = #sdy.sharding_per_value<[<@mesh, [{}]>]>}> ({
              ^bb0(%a: tensor<1xi32>):
              %t = "stablehlo.create_token"() : () -> !stablehlo.token
              %u = "stablehlo.send"(%a, %t) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 2>,
                is_host_transfer = true}> : (tensor<1xi32>, !stablehlo.token) -> !stablehlo.token
              %y:2 = "stablehlo.recv"(%u) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 3>,
                is_host_transfer = true}> : (!stablehlo.token) -> (tensor<1xi32>, !stablehlo.token)
              %sum = "stablehlo.all_reduce"(%y#0) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>,
                use_global_device_ids, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> ({
                ^bb0(%p: tensor<i32>, %q: tensor<i32>):
                %s = "stablehlo.add"(%p, %q) : (tensor<i32>, tensor<i32>) -> tensor<i32>
                "stablehlo.return"(%s) : (tensor<i32>) -> ()
              }) : (tensor<1xi32>) -> tensor<1xi32>
              "sdy.return"(%sum) : (tensor<1xi32>) -> ()
            }) : (tensor<2xi32>) -> tensor<1xi32>
            "func.return"(%r) : (tensor<1xi32>) -> ()
          }) : () -> ()
        }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
        struct Nested {
            client: Arc<Client>,
            program: Arc<rime_pjrt::client::Executable>,
            word: Mutex<i32>,
        }

        impl Nested {
            fn sum(&self, inputs: [i32; 2]) -> Result<i32, Error> {
                let shape = Shape { element: Element::S32, dims: vec![1] };
                let first = self.client.buffer(0, Space::Device, shape.clone(), &inputs[0].to_le_bytes())?;
                let last = self.client.buffer(1, Space::Device, shape, &inputs[1].to_le_bytes())?;
                let callbacks: [Arc<dyn Transfers>; 2] = [(); 2].map(|()| Arc::new(Self {
                    client: self.client.clone(), program: self.program.clone(), word: Mutex::default(),
                }) as Arc<dyn Transfers>);
                let outputs = self.program.execute(&[&first, &last], &[], &callbacks)?;
                let mut total = None;
                for (result, end) in outputs {
                    end.wait()?;
                    let mut bytes = [0; 4];
                    result[0].read(0, &mut bytes)?;
                    let value = i32::from_le_bytes(bytes);
                    assert_eq!(*total.get_or_insert(value), value);
                }
                Ok(total.unwrap())
            }
        }

        impl Transfers for Nested {
            fn send(&self, _: i64, bytes: &[u8]) -> Result<(), Error> {
                let value = i32::from_le_bytes(bytes.try_into().unwrap());
                *lock(&self.word) = if value < 0 { self.sum([-value, 3])? } else { value };
                Ok(())
            }

            fn receive(&self, _: i64, into: &mut [u8]) -> Result<(), Error> {
                into.copy_from_slice(&lock(&self.word).to_le_bytes());
                Ok(())
            }
        }

        let client = Arc::new(Client::new(Box::new(Cuda::open().unwrap())));
        let options = [0x1a, 7, 0x28, 2, 0x60, 1, 0x90, 1, 1];
        let program = Arc::new(client.compile(module.as_bytes(), &options).unwrap());
        let preview = Nested { client, program, word: Mutex::default() };
        assert_eq!(preview.sum([5, -7]).unwrap(), 15);
        assert_eq!(preview.sum([-2, 8]).unwrap(), 13);
    }

    /// Whoever is called when one program ends may wait for the next.
    #[test]
    fn a_callback_waits_for_what_ends_later() {
        let ends = Arc::new(Ends::new(0).expect("threads"));
        let (let_go, held) = channel();
        let first = ends.add(move || held.recv().map_err(|_| Error::internal("let go of too early"))).expect("an event");
        let second = ends.add(|| Ok(())).expect("an event");
        let (tell, told) = channel();
        let deliver = ends.delivery(second.clone(), |then| then(&[]));
        let nested = ends.clone();
        let read = deliver(Box::new(move |_| {
            nested.add(|| Ok(())).unwrap().wait().unwrap();
        }));
        let failed = ends.add(|| Err(Error::internal("lost"))).unwrap();
        let fail = ends.delivery(failed, |then| then(&[]));
        let rejected = fail(Box::new(|_| panic!("a failed read has no bytes")));
        first.on_over(move |outcome| tell.send((outcome, read.wait(), rejected.wait())).unwrap());
        assert!(first.outcome().is_none());
        let_go.send(()).expect("the thread waits for this");
        assert_eq!(told.recv(), Ok((Ok(()), Ok(()), Err(Error::internal("lost")))));
    }

    /// `Cuda::memory` must keep `peak` (tensors) and `reserved.1` (workspace) paired with their
    /// current fields and expose their simultaneous high-water mark in `peak_allocated`, surviving
    /// allocate-while-mapped followed by `trim_workspace` without an intermediate query.
    #[test]
    #[ignore = "needs a CUDA device or the stand-in driver"]
    fn memory_stats_report_pool_workspace_and_combined_peaks_across_trim() {
        let cuda = Cuda::open().expect("open cuda backend");
        let dev = cuda.device(0).expect("device 0");
        const TENSOR: u64 = 1 << 20; // 1 MiB
        const EXTRA: u64 = 8 << 20; // 8 MiB
        let (src, dst, graph) = {
            let mut stream = lock(&dev.work);
            let mut step = Step::new();
            let [a, b] = [0; 2].map(|_| step.argument(BufferDType::U8, &[TENSOR]).unwrap());
            let scratch = step.workspace(BufferDType::U8, &[TENSOR]).unwrap();
            step.copy(a, scratch).unwrap();
            step.copy(scratch, b).unwrap();
            let src = dev.gpu.zeros(&mut stream, BufferDType::U8, &[TENSOR]).unwrap();
            let dst = dev.gpu.zeros(&mut stream, BufferDType::U8, &[TENSOR]).unwrap();
            let mut graph = dev.gpu.compile(&mut stream, step).unwrap();
            stream.replay_with(&mut graph, &[&src, &dst], None).unwrap();
            stream.synchronize().unwrap();
            (src, dst, graph)
        };
        let ws_bytes = dev.gpu.workspace_bytes().expect("shared workspace");
        assert!(ws_bytes >= TENSOR);

        // Allocate 8 MiB while workspace stays mapped (no intermediate `memory()` query),
        // then trim workspace to 0 and retire the extra tensor into `Kept`.
        let extra = {
            let mut stream = lock(&dev.work);
            let extra = dev.gpu.zeros(&mut stream, BufferDType::U8, &[EXTRA]).unwrap();
            assert!(dev.gpu.trim_workspace().unwrap());
            stream.synchronize().unwrap();
            extra
        };
        drop(extra);

        let held = cuda.memory(0).expect("memory stats").expect("held stats");
        assert_eq!(held.in_use, 2 * TENSOR);
        assert_eq!(held.peak, Some(2 * TENSOR + EXTRA));
        assert_eq!(held.reserved, Some((0, ws_bytes)));
        assert_eq!(held.peak_allocated, Some(2 * TENSOR + EXTRA + ws_bytes));
        let (pool_now, pool_most) = held.pool.expect("pool stats");
        assert!(pool_now >= held.in_use && pool_most >= pool_now);
        cuda.clear_memory_stats(0).expect("clear_memory_stats");
        let cleared = cuda.memory(0).expect("memory stats after clear").expect("held stats");
        assert_eq!(cleared.in_use, 2 * TENSOR);
        assert_eq!(cleared.peak, Some(2 * TENSOR));
        assert_eq!(cleared.peak_allocated, Some(2 * TENSOR));
        assert_eq!(cleared.reserved, Some((0, 0)));
        drop((src, dst, graph));
    }

    #[test]
    #[ignore = "needs a CUDA device or the stand-in driver"]
    #[allow(unsafe_code)]
    fn cuda_ffi_custom_call_uses_stream_scratch_allocator_and_bitcast() {
        use std::ffi::{c_int, c_void};
        use std::sync::atomic::{AtomicUsize, Ordering};

        // The subset of XLA_FFI_CallFrame exercised via the real GPU registration API.
        #[repr(C)]
        struct ApiVer { struct_size: usize, ext: *mut c_void, maj: c_int, min: c_int }
        #[repr(C)]
        struct FfiBuf { struct_size: usize, ext: *mut c_void, dtype: c_int, data: *mut c_void, rank: i64, dims: *mut i64 }
        #[repr(C)]
        struct FfiVec { struct_size: usize, ext: *mut c_void, size: i64, types: *mut c_int, ptrs: *mut *mut c_void }
        #[repr(C)]
        struct FfiAttrs { struct_size: usize, ext: *mut c_void, size: i64, types: *mut c_int, names: *mut c_void, attrs: *mut c_void }
        #[repr(C)]
        struct ErrDestroyArgs { struct_size: usize, ext: *mut c_void, err: *mut c_void }
        #[repr(C)]
        struct StreamArgs { struct_size: usize, ext: *mut c_void, ctx: *mut c_void, stream: *mut c_void }
        #[repr(C)]
        struct RunIdArgs { struct_size: usize, ext: *mut c_void, ctx: *mut c_void, run_id: i64 }
        #[repr(C)]
        struct OrdArgs { struct_size: usize, ext: *mut c_void, ctx: *mut c_void, ordinal: i32 }
        #[repr(C)]
        struct AllocArgs { struct_size: usize, ext: *mut c_void, ctx: *mut c_void, size: usize, align: usize, data: *mut c_void }
        #[repr(C)]
        struct FreeArgs { struct_size: usize, ext: *mut c_void, ctx: *mut c_void, size: usize, data: *mut c_void }
        #[repr(C)]
        struct FfiApi {
            struct_size: usize,
            ext: *mut c_void,
            ver: ApiVer,
            internal: *const c_void,
            err_create: *const c_void,
            err_details: *const c_void,
            err_destroy: Option<unsafe extern "C" fn(*mut ErrDestroyArgs)>,
            handler_reg: *const c_void,
            stream_get: Option<unsafe extern "C" fn(*mut StreamArgs) -> *mut c_void>,
            type_reg: *const c_void,
            ctx_get: *const c_void,
            state_set: *const c_void,
            state_get: *const c_void,
            mem_alloc: Option<unsafe extern "C" fn(*mut AllocArgs) -> *mut c_void>,
            mem_free: Option<unsafe extern "C" fn(*mut FreeArgs) -> *mut c_void>,
            tp_sched: *const c_void,
            tp_num: *const c_void,
            fut_create: *const c_void,
            fut_avail: *const c_void,
            fut_err: *const c_void,
            run_id: Option<unsafe extern "C" fn(*mut RunIdArgs) -> *mut c_void>,
            dev_ord: Option<unsafe extern "C" fn(*mut OrdArgs) -> *mut c_void>,
            find_ext: *const c_void,
            custom_opts: *const c_void,
        }
        #[repr(C)]
        struct CallFrame {
            struct_size: usize,
            ext: *mut c_void,
            api: *const FfiApi,
            ctx: *mut c_void,
            stage: c_int,
            args: FfiVec,
            rets: FfiVec,
            attrs: FfiAttrs,
            future: *mut c_void,
        }

        static CALLS: AtomicUsize = AtomicUsize::new(0);
        static LAST_RUN_ID: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
        unsafe fn copy_via_aligned_scratch(
            frame: *mut CallFrame,
            check_run_id: bool,
            counter: &AtomicUsize,
        ) -> *mut c_void {
            // SAFETY: `frame`, `f.api`, `f.args`, and `f.rets` are live XLA FFI structs for this call.
            unsafe {
                let f = &*frame;
                assert_eq!(f.struct_size, std::mem::offset_of!(CallFrame, attrs) + size_of::<FfiAttrs>());
                let api = &*f.api;
                let mut sa = StreamArgs { struct_size: size_of::<StreamArgs>(), ext: std::ptr::null_mut(), ctx: f.ctx, stream: std::ptr::null_mut() };
                assert!(api.stream_get.unwrap()(&raw mut sa).is_null() && !sa.stream.is_null());
                if check_run_id {
                    let mut ra = RunIdArgs { struct_size: size_of::<RunIdArgs>(), ext: std::ptr::null_mut(), ctx: f.ctx, run_id: 0 };
                    assert!(api.run_id.unwrap()(&raw mut ra).is_null() && ra.run_id > 0);
                    LAST_RUN_ID.store(ra.run_id, Ordering::Release);
                }
                let mut oa = OrdArgs { struct_size: std::mem::offset_of!(OrdArgs, ordinal) + size_of::<c_int>(), ext: std::ptr::null_mut(), ctx: f.ctx, ordinal: -1 };
                assert!(api.dev_ord.unwrap()(&raw mut oa).is_null() && oa.ordinal == 0);
                let mut aa = AllocArgs { struct_size: size_of::<AllocArgs>(), ext: std::ptr::null_mut(), ctx: f.ctx, size: 16, align: 4096, data: std::ptr::null_mut() };
                assert!(api.mem_alloc.unwrap()(&raw mut aa).is_null() && !aa.data.is_null());
                assert_eq!((aa.data as usize) % 4096, 0, "4096-byte scratch alignment must be honored");
                let src = &*(*f.args.ptrs).cast::<FfiBuf>();
                let dst = &*(*f.rets.ptrs).cast::<FfiBuf>();
                let stream = sa.stream as sys::CUstream;
                assert_eq!(sys::cuMemcpyDtoDAsync_v2(aa.data as u64, src.data as u64, 16, stream), sys::cudaError_enum_CUDA_SUCCESS);
                assert_eq!(sys::cuMemcpyDtoDAsync_v2(dst.data as u64, aa.data as u64, 16, stream), sys::cudaError_enum_CUDA_SUCCESS);
                let mut bad_free = FreeArgs { struct_size: size_of::<FreeArgs>(), ext: std::ptr::null_mut(), ctx: f.ctx, size: 16, data: 0xdead_beefusize as *mut c_void };
                let bad_err = api.mem_free.unwrap()(&raw mut bad_free);
                assert!(!bad_err.is_null(), "untracked scratch free must fail");
                let mut ed = ErrDestroyArgs { struct_size: size_of::<ErrDestroyArgs>(), ext: std::ptr::null_mut(), err: bad_err };
                api.err_destroy.unwrap()(&raw mut ed);
                let mut fa = FreeArgs { struct_size: size_of::<FreeArgs>(), ext: std::ptr::null_mut(), ctx: f.ctx, size: 16, data: aa.data };
                assert!(api.mem_free.unwrap()(&raw mut fa).is_null());
                counter.fetch_add(1, Ordering::AcqRel);
                std::ptr::null_mut()
            }
        }
        unsafe extern "C" fn gpu_scratch_copy(frame: *mut CallFrame) -> *mut c_void {
            // SAFETY: forwards valid XLA FFI `CallFrame` from PJRT dispatch.
            unsafe { copy_via_aligned_scratch(frame, true, &CALLS) }
        }

        let register_ffi_opts = |name: &str, prep, exec, traits, record| {
            let mut handlers = [std::ptr::null_mut(); 5];
            handlers[1] = prep;
            handlers[3] = exec;
            handlers[4] = record;
            // SAFETY: the plugin API is static and the handlers are test
            // functions with the XLA_FFI_Handler ABI.
            unsafe { (*crate::GetPjrtApi()).register_call(name.as_bytes(), 1, traits, handlers) }.unwrap();
        };
        let register_ffi = |name: &str, exec: *mut c_void| {
            register_ffi_opts(name, std::ptr::null_mut(), exec, 0, std::ptr::null_mut());
        };
        register_ffi("rime_cuda_test_scratch_copy", gpu_scratch_copy as *mut c_void);

        let client = Client::new(Box::new(Cuda::open().expect("open cuda")));
        let mlir = br#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>) -> tensor<4xf32>}> ({
          ^bb0(%x: tensor<4xf32>):
            %y = "stablehlo.custom_call"(%x) <{
              api_version = 4 : i32,
              call_target_name = "rime_cuda_test_scratch_copy"
            }> : (tensor<4xf32>) -> tensor<4xf32>
            "func.return"(%y) : (tensor<4xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let prog = client.compile(mlir, &[]).expect("compile cuda ffi");
        let vals = [1.0f32, -2.5, 3.25, 8.0];
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = client.buffer(0, Space::Device, Shape { element: Element::F32, dims: vec![4] }, &bytes).unwrap();
        let (outs, done) = prog.execute(&[&x], &[], &[]).unwrap().remove(0);
        done.wait().unwrap();
        let run1 = LAST_RUN_ID.load(Ordering::Acquire);
        let (_, done2) = prog.execute(&[&x], &[], &[]).unwrap().remove(0);
        done2.wait().unwrap();
        let run2 = LAST_RUN_ID.load(Ordering::Acquire);
        assert_eq!(CALLS.load(Ordering::Acquire), 2);
        assert!(run1 > 0 && run2 > 0 && run1 != run2, "distinct executions must observe distinct run_ids");

        // Zero-copy Buffer::bitcast + Client::uninitialized on real Cuda backend.
        let as_u32 = outs[0].bitcast(Shape { element: Element::U32, dims: vec![4] }).unwrap();
        assert!(outs[0].is_deleted());
        let mut got = [0u8; 16];
        as_u32.read(0, &mut got).unwrap();
        let words: Vec<u32> = got.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
        assert_eq!(words, vals.map(f32::to_bits));
        let uninit = client.uninitialized(0, Space::Device, Shape { element: Element::U8, dims: vec![32] }).unwrap();
        assert_eq!(uninit.shape().bytes(), 32);

        // Distinct FFI custom calls on both arms of a 2-branch `stablehlo.case` (`Until::Select`
        // -> `Step::if_else`): verify pre-order custom-call binding never swaps arm 0 and arm 1,
        // driving an explicit `U32` selector via `Action::Copy` (no PTX or poison-byte reliance).
        static ARM_A_CALLS: AtomicUsize = AtomicUsize::new(0);
        static ARM_B_CALLS: AtomicUsize = AtomicUsize::new(0);
        unsafe fn fill_arm_byte(frame: *mut CallFrame, byte: u8, counter: &AtomicUsize) -> *mut c_void {
            // SAFETY: `frame`, `f.api`, and `f.rets.ptrs[0]` are valid XLA FFI structs; writing
            // via `cuMemsetD8Async` on the call's stream is valid on both stand-in and real CUDA.
            unsafe {
                let f = &*frame;
                let api = &*f.api;
                let mut sa = StreamArgs {
                    struct_size: size_of::<StreamArgs>(),
                    ext: std::ptr::null_mut(),
                    ctx: f.ctx,
                    stream: std::ptr::null_mut(),
                };
                assert!(api.stream_get.unwrap()(&raw mut sa).is_null() && !sa.stream.is_null());
                assert_eq!(f.rets.size, 1);
                let dst = &*(*f.rets.ptrs).cast::<FfiBuf>();
                let stream = sa.stream as sys::CUstream;
                assert_eq!(
                    sys::cuMemsetD8Async(dst.data as u64, byte, 4, stream),
                    sys::cudaError_enum_CUDA_SUCCESS
                );
            }
            counter.fetch_add(1, Ordering::AcqRel);
            std::ptr::null_mut()
        }
        unsafe extern "C" fn fill_arm_a(frame: *mut CallFrame) -> *mut c_void {
            // SAFETY: forwards valid XLA FFI `CallFrame` from PJRT dispatch.
            unsafe { fill_arm_byte(frame, 0x11, &ARM_A_CALLS) }
        }
        unsafe extern "C" fn fill_arm_b(frame: *mut CallFrame) -> *mut c_void {
            // SAFETY: forwards valid XLA FFI `CallFrame` from PJRT dispatch.
            unsafe { fill_arm_byte(frame, 0x22, &ARM_B_CALLS) }
        }
        register_ffi("rime_cuda_test_cond_arm_a", fill_arm_a as *mut c_void);
        register_ffi("rime_cuda_test_cond_arm_b", fill_arm_b as *mut c_void);
        let cond_mlir = br#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<i32>, tensor<1xui32>) -> tensor<1xui32>}> ({
          ^bb0(%k: tensor<i32>, %x: tensor<1xui32>):
            %r = "stablehlo.case"(%k) ({
              %a = "stablehlo.custom_call"(%x) <{api_version = 4 : i32, call_target_name = "rime_cuda_test_cond_arm_a"}> : (tensor<1xui32>) -> tensor<1xui32>
              "stablehlo.return"(%a) : (tensor<1xui32>) -> ()
            }, {
              %b = "stablehlo.custom_call"(%x) <{api_version = 4 : i32, call_target_name = "rime_cuda_test_cond_arm_b"}> : (tensor<1xui32>) -> tensor<1xui32>
              "stablehlo.return"(%b) : (tensor<1xui32>) -> ()
            }) : (tensor<i32>) -> tensor<1xui32>
            "func.return"(%r) : (tensor<1xui32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let copy_select_steps = |comp: &Compiled| -> Vec<Operation> {
            let mut steps = comp.steps.clone();
            let sel = steps
                .iter()
                .find_map(|s| match s.action {
                    Action::Loop { until: Until::Select(sel), .. } => Some(sel),
                    _ => None,
                })
                .expect("2-arm case must emit Until::Select");
            let writer = steps
                .iter_mut()
                .find(|s| s.writes.contains(&sel))
                .expect("selector writer step");
            writer.action = Action::Copy;
            writer.reads = vec![comp.inputs[0]];
            writer.writes = vec![sel];
            steps
        };
        let compiled_case = client.compile(cond_mlir, &[]).unwrap();
        let compiled = compiled_case.compiled();
        // Stand-in driver does not execute PTX loops; lower the real `compiled.steps` through
        // `Writer` + `Step` with the selector copied directly from input 0 so `1u32` selects
        // `arm0` (`when_nonzero`) and `0u32` selects `arm1` (`when_zero`).
        let steps = copy_select_steps(compiled);

        let cuda = Cuda::open().expect("open cuda");
        let dev = cuda.device(0).expect("device 0");
        let mut stream = dev.gpu.stream().unwrap();
        let joined = HashMap::new();
        let build_test_step = |compiled: &Compiled, steps: &[Operation]| -> Step {
            let mut step = Step::new().serial_compute();
            let mut values: Vec<Option<Value>> = vec![None; compiled.tensors.len()];
            let bytes = |t: usize| compiled.tensors[t].shape.bytes() as u64;
            for &t in compiled.inputs.iter().chain(&compiled.outputs) {
                if bytes(t) > 0 && values[t].is_none() {
                    values[t] = Some(step.argument(BufferDType::U8, &[bytes(t)]).unwrap());
                }
            }
            let mut inside = vec![false; compiled.tensors.len()];
            for_each(steps, &mut |s| {
                if let Action::Loop { own, .. } = &s.action {
                    for &slot in own {
                        inside[slot] = true;
                    }
                }
            });
            for (t, value) in values.iter_mut().enumerate().filter(|(t, _)| bytes(*t) > 0) {
                if value.is_none() && !inside[t] && compiled.tensors[t].within.is_none() {
                    *value = Some(step.workspace(BufferDType::U8, &[bytes(t)]).unwrap());
                }
            }
            let ffi = rime_pjrt::ffi::CompiledFfi::instantiate(compiled, true).unwrap();
            let mut custom_iter = ffi.steps().iter();
            let mut writer = Writer {
                kernel: &|_| unreachable!("test fixture replaces PTX launches with Copy"),
                gpu: dev.gpu.clone(),
                own: 0,
                joined: &joined,
                tensors: &compiled.tensors,
                custom_calls: &mut custom_iter,
            };
            writer.add(&mut step, steps, &mut values).unwrap();
            assert_eq!(writer.custom_calls.len(), 0, "every FFI instance must be bound");
            step
        };
        let step = build_test_step(compiled, &steps);
        let mut graph = dev.gpu.compile(&mut stream, step).unwrap();
        let x_t = dev.gpu.from_host(&mut stream, BufferDType::U8, &[4], &0u32.to_le_bytes()).unwrap();
        let out_t = dev.gpu.zeros(&mut stream, BufferDType::U8, &[4]).unwrap();
        for (sel_word, want_word, want_counts) in [
            (1u32, 0x1111_1111u32, (1, 0)),
            (0u32, 0x2222_2222u32, (1, 1)),
        ] {
            let sel_t = dev.gpu.from_host(&mut stream, BufferDType::U8, &[4], &sel_word.to_le_bytes()).unwrap();
            stream.replay_with(&mut graph, &[&sel_t, &x_t, &out_t], None).unwrap();
            stream.synchronize().unwrap();
            let got: Vec<u8> = out_t.to_host(&mut stream).unwrap();
            assert_eq!(u32::from_le_bytes(got.try_into().unwrap()), want_word, "sel={sel_word} bound wrong arm FFI handler");
            assert_eq!(
                (ARM_A_CALLS.load(Ordering::Acquire), ARM_B_CALLS.load(Ordering::Acquire)),
                want_counts
            );
        }

        // `COMMAND_BUFFER_COMPATIBLE` GPU FFI v4 custom calls on fixed/workspace buffers capture
        // directly into a monolithic `CUgraphExec` child graph (including inside `stablehlo.if`),
        // running once at compile/capture and zero times on host per replay, while side-effectful,
        // non-compatible, prepare-staged, and argument-bound calls stay host-dispatched (`Piece::External`).
        static CAP_CALLS: AtomicUsize = AtomicUsize::new(0);
        static RECORD_CALLS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn gpu_record_copy(frame: *mut CallFrame) -> *mut c_void {
            // SAFETY: PJRT supplies a live capture frame during registration's record stage.
            unsafe {
                assert_eq!((*frame).stage, 4);
                RECORD_CALLS.fetch_add(1, Ordering::AcqRel);
                copy_via_aligned_scratch(frame, false, &CAP_CALLS)
            }
        }
        static NOOP_PREP_CALLS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn gpu_captured_copy(frame: *mut CallFrame) -> *mut c_void {
            // SAFETY: forwards valid XLA FFI `CallFrame` from stream-capture dispatch.
            unsafe { copy_via_aligned_scratch(frame, false, &CAP_CALLS) }
        }
        unsafe extern "C" fn gpu_noop_prepare(_frame: *mut CallFrame) -> *mut c_void {
            NOOP_PREP_CALLS.fetch_add(1, Ordering::AcqRel);
            std::ptr::null_mut()
        }
        let cb_trait = rime_pjrt::ffi::COMMAND_BUFFER_COMPATIBLE;
        register_ffi_opts("rime_cuda_test_cap_copy", std::ptr::null_mut(), gpu_captured_copy as *mut c_void, cb_trait, gpu_record_copy as *mut c_void);
        register_ffi_opts("rime_cuda_test_uncap_copy", std::ptr::null_mut(), gpu_captured_copy as *mut c_void, 0, std::ptr::null_mut());
        register_ffi_opts(
            "rime_cuda_test_prep_copy",
            gpu_noop_prepare as *mut c_void,
            gpu_captured_copy as *mut c_void,
            cb_trait,
            std::ptr::null_mut(),
        );

        let ws_cap_mlir = br#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>) -> tensor<4xf32>}> ({
          ^bb0(%x: tensor<4xf32>):
            %t0 = "stablehlo.add"(%x, %x) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
            %t1 = "stablehlo.custom_call"(%t0) <{api_version = 4 : i32, call_target_name = "rime_cuda_test_cap_copy", has_side_effect = false}> : (tensor<4xf32>) -> tensor<4xf32>
            %out = "stablehlo.add"(%t1, %t1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
            "func.return"(%out) : (tensor<4xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let before = CAP_CALLS.load(Ordering::Acquire);
        let prog_cap = client.compile(ws_cap_mlir, &[]).expect("compile monolithic captured FFI with offline placement");
        assert_eq!(CAP_CALLS.load(Ordering::Acquire), before + 1, "captured FFI must execute once at graph capture");
        assert_eq!(RECORD_CALLS.load(Ordering::Acquire), 1);
        let (_, done_c1) = prog_cap.execute(&[&x], &[], &[]).unwrap().remove(0);
        done_c1.wait().unwrap();
        let (_, done_c2) = prog_cap.execute(&[&x], &[], &[]).unwrap().remove(0);
        done_c2.wait().unwrap();
        assert_eq!(CAP_CALLS.load(Ordering::Acquire), before + 1, "captured FFI must not re-enter host across replays");

        // Verify fresh-input data propagation through the captured FFI child graph on the stand-in driver
        // by replacing the two PTX `add` launches around the real `Action::CustomCall` with `Action::Copy`.
        let cap_compiled = prog_cap.compiled();
        let mut cap_steps = cap_compiled.steps.clone();
        let mut replaced_launches = 0usize;
        for s in &mut cap_steps {
            if matches!(s.action, Action::Launch(_)) {
                s.action = Action::Copy;
                s.reads.truncate(1);
                replaced_launches += 1;
            }
        }
        assert_eq!(replaced_launches, 2, "expected surrounding add launches around workspace custom call");
        let cap_step = build_test_step(cap_compiled, &cap_steps);
        assert!(!cap_step.has_host_work(), "captured FFI step must have zero host work");
        assert!(cap_step.has_captured_externals(), "captured FFI step must record captured external");
        let before_replay = CAP_CALLS.load(Ordering::Acquire);
        let mut cap_graph = dev.gpu.compile(&mut stream, cap_step).unwrap();
        assert!(!cap_graph.waits_for_host(), "captured FFI graph must stay Control::Device");
        assert_eq!(CAP_CALLS.load(Ordering::Acquire), before_replay + 1);
        let cap_out = dev.gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
        for trial in [[1.0f32, -2.5, 3.25, 8.0], [9.5f32, 0.25, -4.0, 16.0]] {
            let in_bytes: Vec<u8> = trial.iter().flat_map(|v| v.to_le_bytes()).collect();
            let cap_in = dev.gpu.from_host(&mut stream, BufferDType::U8, &[16], &in_bytes).unwrap();
            stream.replay_with(&mut cap_graph, &[&cap_in, &cap_out], None).unwrap();
            stream.synchronize().unwrap();
            let got: Vec<u8> = cap_out.to_host(&mut stream).unwrap();
            assert_eq!(got, in_bytes, "captured child graph must replay fresh workspace bytes");
            assert_eq!(CAP_CALLS.load(Ordering::Acquire), before_replay + 1);
        }

        // Captured FFI inside a `stablehlo.if` arm compiles with offline placement and captures once.
        let if_cap_mlir = br#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<i1>, tensor<4xf32>) -> tensor<4xf32>}> ({
          ^bb0(%p: tensor<i1>, %x: tensor<4xf32>):
            %t0 = "stablehlo.add"(%x, %x) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
            %r = "stablehlo.if"(%p) ({
              %c = "stablehlo.custom_call"(%t0) <{api_version = 4 : i32, call_target_name = "rime_cuda_test_cap_copy", has_side_effect = false}> : (tensor<4xf32>) -> tensor<4xf32>
              "stablehlo.return"(%c) : (tensor<4xf32>) -> ()
            }, {
              %n = "stablehlo.negate"(%t0) : (tensor<4xf32>) -> tensor<4xf32>
              "stablehlo.return"(%n) : (tensor<4xf32>) -> ()
            }) : (tensor<i1>) -> tensor<4xf32>
            %out = "stablehlo.add"(%r, %r) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
            "func.return"(%out) : (tensor<4xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let before_if = CAP_CALLS.load(Ordering::Acquire);
        let prog_if = client.compile(if_cap_mlir, &[]).expect("compile captured FFI inside stablehlo.if");
        assert_eq!(CAP_CALLS.load(Ordering::Acquire), before_if + 1);
        let pred_buf = client.buffer(0, Space::Device, Shape { element: Element::Pred, dims: vec![] }, &[1u8]).unwrap();
        let (_, done_if) = prog_if.execute(&[&pred_buf, &x], &[], &[]).unwrap().remove(0);
        done_if.wait().unwrap();
        assert_eq!(CAP_CALLS.load(Ordering::Acquire), before_if + 1);

        // Top-level argument-bound `COMMAND_BUFFER_COMPATIBLE` GPU FFI custom calls defer capture
        // until first argument binding, keep zero host splits (`!has_host_work()`, `!waits_for_host()`),
        // skip re-capture when bound addresses stay unchanged, and update in place via
        // `cuGraphExecChildGraphNodeSetParams` on pointer relocation.
        let arg_cap_mlir = br#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>) -> tensor<4xf32>}> ({
          ^bb0(%x: tensor<4xf32>):
            %out = "stablehlo.custom_call"(%x) <{api_version = 4 : i32, call_target_name = "rime_cuda_test_cap_copy", has_side_effect = false}> : (tensor<4xf32>) -> tensor<4xf32>
            "func.return"(%out) : (tensor<4xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let before_arg = CAP_CALLS.load(Ordering::Acquire);
        let prog_arg = client.compile(arg_cap_mlir, &[]).expect("compile argument-bound captured FFI");
        assert_eq!(CAP_CALLS.load(Ordering::Acquire), before_arg, "argument-bound capture defers until first bind");
        let arg_step = build_test_step(prog_arg.compiled(), &prog_arg.compiled().steps);
        assert!(!arg_step.has_host_work(), "argument-bound captured FFI must have zero host splits");
        assert!(arg_step.has_captured_externals(), "argument-bound captured FFI must record captured external");
        let mut arg_graph = dev.gpu.compile(&mut stream, arg_step).unwrap();
        assert!(!arg_graph.waits_for_host(), "argument-bound captured FFI graph must stay Control::Device");
        let arg_out = dev.gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
        let bytes1: Vec<u8> = [1.5f32, -3.0, 4.25, 7.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let arg_in1 = dev.gpu.from_host(&mut stream, BufferDType::U8, &[16], &bytes1).unwrap();
        stream.replay_with(&mut arg_graph, &[&arg_in1, &arg_out], None).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(arg_out.to_host::<u8>(&mut stream).unwrap(), bytes1);
        assert_eq!(CAP_CALLS.load(Ordering::Acquire), before_arg + 1, "first bind captures once");
        // Replay with identical addresses: zero re-capture.
        stream.replay_with(&mut arg_graph, &[&arg_in1, &arg_out], None).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(CAP_CALLS.load(Ordering::Acquire), before_arg + 1, "unchanged addresses must not re-capture");
        // Relocate input argument: updates child graph in place via cuGraphExecChildGraphNodeSetParams.
        let bytes2: Vec<u8> = [9.0f32, 0.5, -6.25, 11.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let arg_in2 = dev.gpu.from_host(&mut stream, BufferDType::U8, &[16], &bytes2).unwrap();
        stream.replay_with(&mut arg_graph, &[&arg_in2, &arg_out], None).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(arg_out.to_host::<u8>(&mut stream).unwrap(), bytes2, "relocated child graph must read new input");
        assert_eq!(CAP_CALLS.load(Ordering::Acquire), before_arg + 2, "moved argument re-captures child graph once");

        // Argument-bound `COMMAND_BUFFER_COMPATIBLE` GPU FFI custom calls inside dynamic control
        // (`stablehlo.case` -> `Until::Select`) also defer capture until first argument binding,
        // resolve the enclosing conditional to `Control::Device` (`!waits_for_host()`), skip
        // re-capture on unchanged pointers, and update the nested child graph in place on pointer
        // relocation.
        {
            let arg_if_mlir = br#""builtin.module"() ({
              "func.func"() <{sym_name = "main", function_type = (tensor<i32>, tensor<4xf32>) -> tensor<4xf32>}> ({
              ^bb0(%k: tensor<i32>, %x: tensor<4xf32>):
                %r = "stablehlo.case"(%k) ({
                  "stablehlo.return"(%x) : (tensor<4xf32>) -> ()
                }, {
                  %c = "stablehlo.custom_call"(%x) <{api_version = 4 : i32, call_target_name = "rime_cuda_test_cap_copy", has_side_effect = false}> : (tensor<4xf32>) -> tensor<4xf32>
                  "stablehlo.return"(%c) : (tensor<4xf32>) -> ()
                }) : (tensor<i32>) -> tensor<4xf32>
                %out = "stablehlo.add"(%r, %r) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                "func.return"(%out) : (tensor<4xf32>) -> ()
              }) : () -> ()
            }) : () -> ()"#;
            let c0 = CAP_CALLS.load(Ordering::Acquire);
            let prog_arg_if = client.compile(arg_if_mlir, &[]).expect("compile argument-bound captured FFI in if");
            assert_eq!(CAP_CALLS.load(Ordering::Acquire), c0, "deferred capture must not fire at compile");
            // Exercise REAL loaded-program dispatch (not only raw `Graph`): eligible deferred
            // conditional capture loads directly as `CudaProgram` (non-`Interactive`), captures on
            // first `execute()`, demotes `!waits_for_host()`, skips re-capture on unchanged buffers,
            // and rebinds in place on relocated buffers.
            let k_arm1 = client
                .buffer(0, Space::Device, Shape { element: Element::S32, dims: vec![] }, &0i32.to_le_bytes())
                .unwrap();
            let (_, done_a1) = prog_arg_if.execute(&[&k_arm1, &x], &[], &[]).unwrap().remove(0);
            done_a1.wait().unwrap();
            assert_eq!(CAP_CALLS.load(Ordering::Acquire), c0 + 1, "first real execute captures once");
            let (_, done_a2) = prog_arg_if.execute(&[&k_arm1, &x], &[], &[]).unwrap().remove(0);
            done_a2.wait().unwrap();
            assert_eq!(CAP_CALLS.load(Ordering::Acquire), c0 + 1, "unchanged buffers must not re-capture on real execute");
            let x_moved = client
                .buffer(
                    0,
                    Space::Device,
                    Shape { element: Element::F32, dims: vec![4] },
                    &bytes2,
                )
                .unwrap();
            let (_, done_a3) = prog_arg_if.execute(&[&k_arm1, &x_moved], &[], &[]).unwrap().remove(0);
            done_a3.wait().unwrap();
            assert_eq!(CAP_CALLS.load(Ordering::Acquire), c0 + 2, "relocated buffer re-captures once on real execute");

            // Confirm `CudaProgram::new` marks `reentrant == false` for `arg_if_mlir` (avoiding
            // `Interactive` pooling) while a pure `!has_side_effect` NON-compatible handler stays
            // `reentrant == true` (`Interactive`).
            let load_single_part = |comp: &Compiled| -> CudaProgram {
                let ffi = rime_pjrt::ffi::CompiledFfi::instantiate(comp, true).unwrap();
                let parts = rime_pjrt::exchange::Room::run(vec![dev.clone()], |peer, device| {
                    Part::load(comp, device, &peer, None, 1, &ffi)
                })
                .unwrap();
                CudaProgram::new(parts, Arc::clone(&cuda.order), false).unwrap()
            };
            let loaded_arg = load_single_part(prog_arg_if.compiled());
            assert!(!loaded_arg.reentrant, "eligible deferred conditional capture must not stay on Interactive");
            assert!(!loaded_arg.parts[0].has_host_work);

            let uncap_if_mlir = br#""builtin.module"() ({
              "func.func"() <{sym_name = "main", function_type = (tensor<i32>, tensor<4xf32>) -> tensor<4xf32>}> ({
              ^bb0(%k: tensor<i32>, %x: tensor<4xf32>):
                %out = "stablehlo.case"(%k) ({
                  %c = "stablehlo.custom_call"(%x) <{api_version = 4 : i32, call_target_name = "rime_cuda_test_uncap_copy", has_side_effect = false}> : (tensor<4xf32>) -> tensor<4xf32>
                  "stablehlo.return"(%c) : (tensor<4xf32>) -> ()
                }, {
                  "stablehlo.return"(%x) : (tensor<4xf32>) -> ()
                }) : (tensor<i32>) -> tensor<4xf32>
                "func.return"(%out) : (tensor<4xf32>) -> ()
              }) : () -> ()
            }) : () -> ()"#;
            let uc0 = CAP_CALLS.load(Ordering::Acquire);
            let prog_uncap_if = client
                .compile(uncap_if_mlir, &[])
                .expect("compile pure non-compatible FFI in if");
            assert_eq!(CAP_CALLS.load(Ordering::Acquire), uc0, "non-compatible handler must not capture at compile");
            let loaded_uncap = load_single_part(prog_uncap_if.compiled());
            assert!(loaded_uncap.reentrant, "pure non-compatible FFI must stay on Interactive/hosted");
            assert!(loaded_uncap.parts[0].has_host_work);
            // Execute twice on arm 0 (`k = 0`): host handler must fire on every real `execute()`.
            let (_, done_u1) = prog_uncap_if.execute(&[&k_arm1, &x], &[], &[]).unwrap().remove(0);
            done_u1.wait().unwrap();
            let (_, done_u2) = prog_uncap_if.execute(&[&k_arm1, &x], &[], &[]).unwrap().remove(0);
            done_u2.wait().unwrap();
            assert_eq!(
                CAP_CALLS.load(Ordering::Acquire),
                uc0 + 2,
                "pure non-compatible FFI must dispatch on host on every real execute"
            );

            let c_low = CAP_CALLS.load(Ordering::Acquire);
            let comp_if = prog_arg_if.compiled();
            let mut if_steps = copy_select_steps(comp_if);
            for s in &mut if_steps {
                if matches!(s.action, Action::Launch(_)) {
                    s.action = Action::Copy;
                    s.reads.truncate(1);
                }
            }
            let arg_if_step = build_test_step(comp_if, &if_steps);
            assert!(!arg_if_step.has_host_work(), "argument-bound FFI in if must have zero host splits");
            assert!(arg_if_step.has_captured_externals(), "argument-bound FFI in if must capture");
            let mut arg_if_graph = dev.gpu.compile(&mut stream, arg_if_step).unwrap();
            let sel_arm1 = dev.gpu.from_host(&mut stream, BufferDType::U8, &[4], &0u32.to_le_bytes()).unwrap();
            let if_out = dev.gpu.zeros(&mut stream, BufferDType::U8, &[16]).unwrap();
            stream.replay_with(&mut arg_if_graph, &[&sel_arm1, &arg_in1, &if_out], None).unwrap();
            stream.synchronize().unwrap();
            assert!(!arg_if_graph.waits_for_host(), "pure-GPU argument-bound FFI inside if must resolve to Control::Device");
            assert_eq!(if_out.to_host::<u8>(&mut stream).unwrap(), bytes1);
            assert_eq!(CAP_CALLS.load(Ordering::Acquire), c_low + 1, "first bind inside if captures once");
            stream.replay_with(&mut arg_if_graph, &[&sel_arm1, &arg_in1, &if_out], None).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(CAP_CALLS.load(Ordering::Acquire), c_low + 1, "unchanged args inside if must not re-capture");
            stream.replay_with(&mut arg_if_graph, &[&sel_arm1, &arg_in2, &if_out], None).unwrap();
            stream.synchronize().unwrap();
            assert_eq!(if_out.to_host::<u8>(&mut stream).unwrap(), bytes2, "relocated args inside if must update child graph");
            assert_eq!(CAP_CALLS.load(Ordering::Acquire), c_low + 2, "relocated args inside if re-capture once");
        }

        // Negative guards: side-effectful, non-compatible, and prepare-staged calls stay
        // host-dispatched (`calls == 0` at compile, `+1` on execute).
        let neg_cases: [(&str, &[u8]); 3] = [
            (
                "has_side_effect",
                br#""builtin.module"() ({
                  "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>) -> tensor<4xf32>}> ({
                  ^bb0(%x: tensor<4xf32>):
                    %t0 = "stablehlo.add"(%x, %x) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    %t1 = "stablehlo.custom_call"(%t0) <{api_version = 4 : i32, call_target_name = "rime_cuda_test_cap_copy", has_side_effect = true}> : (tensor<4xf32>) -> tensor<4xf32>
                    %out = "stablehlo.add"(%t1, %t1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    "func.return"(%out) : (tensor<4xf32>) -> ()
                  }) : () -> ()
                }) : () -> ()"#,
            ),
            (
                "missing_trait",
                br#""builtin.module"() ({
                  "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>) -> tensor<4xf32>}> ({
                  ^bb0(%x: tensor<4xf32>):
                    %t0 = "stablehlo.add"(%x, %x) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    %t1 = "stablehlo.custom_call"(%t0) <{api_version = 4 : i32, call_target_name = "rime_cuda_test_uncap_copy", has_side_effect = false}> : (tensor<4xf32>) -> tensor<4xf32>
                    %out = "stablehlo.add"(%t1, %t1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    "func.return"(%out) : (tensor<4xf32>) -> ()
                  }) : () -> ()
                }) : () -> ()"#,
            ),
            (
                "prepare_stage",
                br#""builtin.module"() ({
                  "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>) -> tensor<4xf32>}> ({
                  ^bb0(%x: tensor<4xf32>):
                    %t0 = "stablehlo.add"(%x, %x) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    %t1 = "stablehlo.custom_call"(%t0) <{api_version = 4 : i32, call_target_name = "rime_cuda_test_prep_copy", has_side_effect = false}> : (tensor<4xf32>) -> tensor<4xf32>
                    %out = "stablehlo.add"(%t1, %t1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    "func.return"(%out) : (tensor<4xf32>) -> ()
                  }) : () -> ()
                }) : () -> ()"#,
            ),
        ];
        for (label, mlir_src) in neg_cases {
            let c0 = CAP_CALLS.load(Ordering::Acquire);
            let p = client.compile(mlir_src, &[]).unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(CAP_CALLS.load(Ordering::Acquire), c0, "{label} must not stream-capture at compile");
            let (_, done_n) = p.execute(&[&x], &[], &[]).unwrap().remove(0);
            done_n.wait().unwrap();
            assert_eq!(CAP_CALLS.load(Ordering::Acquire), c0 + 1, "{label} must invoke handler on host per replay");
        }
        assert_eq!(NOOP_PREP_CALLS.load(Ordering::Acquire), 1, "prepare_stage case must invoke prepare handler");
    }

    #[test]
    #[ignore = "needs a CUDA device or the stand-in driver"]
    fn ready_pinned_host_start_read_delivers_without_work_lock_or_staging() {
        let cuda = Cuda::open().expect("open cuda backend");
        let dev = cuda.device(0).expect("device 0");
        let payload: Vec<u8> = (0u8..64).collect();
        let (mem, ready) = cuda
            .allocate_from_host(0, Space::PinnedHost, &payload)
            .expect("pinned host buffer");
        assert!(ready.is_ok(), "pinned_host allocation is immediately ready");
        // Hold the main GPU submission lock across the entire async read + delivery so any
        // attempt by `start_read` to lock `device.work` deadlocks immediately.
        let _hold_work = lock(&dev.work);
        let delivery = mem.start_read(8, 24, &ready).expect("start_read ready pinned_host");
        let got = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&got);
        let done = delivery(Box::new(move |bytes| {
            lock(&sink).extend_from_slice(bytes);
        }));
        done.wait().expect("pinned delivery completes without work lock");
        assert_eq!(*lock(&got), payload[8..32]);
        drop(_hold_work);
    }

    #[test]
    fn driver_version_maps_to_ptx_isa_and_typed_floor_refusal() {
        assert_eq!(driver_ptx_for_cuda_version(12_080), (8, 7));
        assert_eq!(driver_ptx_for_cuda_version(12_090), (8, 8));
        assert_eq!(driver_ptx_for_cuda_version(13_000), (9, 0));
        assert_eq!(driver_ptx_for_cuda_version(13_010), (9, 1));
        assert_eq!(driver_ptx_for_cuda_version(13_020), (9, 2));
        assert_eq!(driver_ptx_for_cuda_version(13_030), (9, 3));
        assert_eq!(driver_ptx_for_cuda_version(13_040), (9, 4));
        assert_eq!(driver_ptx_for_cuda_version(14_000), (10, 0));
        assert_eq!(check_driver_floor(12_060).unwrap_err().code, rime_pjrt::Code::Unavailable);
        assert!(check_driver_floor(12_080).is_ok());
        assert!(check_driver_floor(13_040).is_ok());
        let why = DriverError(sys::cudaError_enum_CUDA_ERROR_NOT_INITIALIZED);
        let old = sys::DynLoadError::RuntimeTooOld { compile_version: 12_080, runtime_version: 11_080 };
        let mismatch = sys::DynLoadError::RuntimeTooOld { compile_version: 13_040, runtime_version: 12_080 };
        let floor_err = unavailable_driver_error(why, Some(&old));
        let mismatch_err = unavailable_driver_error(why, Some(&mismatch));
        let raw_err = unavailable_driver_error(why, None);
        assert_eq!(floor_err.code, rime_pjrt::Code::Unavailable);
        assert_eq!(mismatch_err.code, rime_pjrt::Code::Unavailable);
        assert_eq!(raw_err.code, rime_pjrt::Code::Unavailable);
        assert_ne!(floor_err.message, raw_err.message);
        assert_eq!(mismatch_err.message, mismatch.to_string());

        // Synthetic driver OOM must distinguish pinned host (host=true) from device (host=false)
        // allocations while preserving device ordinal and requested bytes.
        let dev_oom = failed(RuntimeError::OutOfMemory { device: 2, bytes: 1 << 20, host: false });
        assert_eq!(dev_oom.code, rime_pjrt::Code::ResourceExhausted);
        assert_eq!(dev_oom.payloads.len(), 1);
        assert_eq!(dev_oom.payloads[0].0, rime_pjrt::options::MEMORY_ALLOCATION_FAILURE_KEY);
        assert_eq!(
            rime_pjrt::options::read_memory_allocation_failure(&dev_oom.payloads[0].1).unwrap(),
            (2, 1 << 20, false, "CUDA driver".to_owned()),
        );
        let host_oom = failed(RuntimeError::OutOfMemory { device: 2, bytes: 4096, host: true });
        assert_eq!(host_oom.code, rime_pjrt::Code::ResourceExhausted);
        assert_eq!(host_oom.payloads.len(), 1);
        assert_eq!(host_oom.payloads[0].0, rime_pjrt::options::MEMORY_ALLOCATION_FAILURE_KEY);
        assert_eq!(
            rime_pjrt::options::read_memory_allocation_failure(&host_oom.payloads[0].1).unwrap(),
            (2, 4096, true, "CUDA pinned host".to_owned()),
        );

        // Verified CUDA PJRT boundary invariants (`cuda_abi`): foreign span bounds, communicator
        // ID slicing, collective element divisibility, and overflow-checked ragged row strides.
        assert!(validate_foreign_device_span(0, 0));
        assert!(!validate_foreign_device_span(0, 64));
        assert!(!validate_foreign_device_span(u64::MAX - 7, 16));
        assert!(validate_foreign_device_span(0x1000, 4096));
        assert_eq!(
            comm_id_byte_range(1, 2, 2 * CommunicatorId::BYTES, CommunicatorId::BYTES),
            Some((CommunicatorId::BYTES, 2 * CommunicatorId::BYTES)),
        );
        assert_eq!(comm_id_byte_range(1, 2, CommunicatorId::BYTES, CommunicatorId::BYTES), None);
        assert_eq!(comm_id_byte_range(2, 2, 4 * CommunicatorId::BYTES, CommunicatorId::BYTES), None);
        assert_eq!(collective_element_count(16, 4), Some(4));
        assert_eq!(collective_element_count(14, 4), None);
        assert_eq!(collective_element_count(16, 0), None);
        assert_eq!(checked_row_bytes(&[4, 8], 2), Some(64));
        assert_eq!(checked_row_bytes(&[u64::MAX, 0], 4), Some(0));
        assert_eq!(checked_row_bytes(&[u64::MAX / 2, 4], 2), None);
    }

    /// Compiles 2-branch (`Step::if_else`), 3-branch (`Step::switch_exhaustive`), and nested
    /// `stablehlo.case` modules through the full CUDA PJRT backend against the stand-in driver,
    /// proving offline `Step::with_placement` matches `StepPlan::make` with zero host cuts.
    #[test]
    #[ignore = "uses the stand-in driver"]
    fn native_stage6_cond_and_switch_load_with_offline_placement() {
        let client = Client::new(Box::new(Cuda::open().expect("open cuda")));
        let cond_2 = r#""builtin.module"() ({
          "func.func"() <{function_type = (tensor<i1>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>, sym_name = "main"}> ({
          ^bb0(%p: tensor<i1>, %a: tensor<4xf32>, %b: tensor<4xf32>):
            %r = "stablehlo.if"(%p) ({
              %t = "stablehlo.add"(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
              "stablehlo.return"(%t) : (tensor<4xf32>) -> ()
            }, {
              %t = "stablehlo.multiply"(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
              "stablehlo.return"(%t) : (tensor<4xf32>) -> ()
            }) : (tensor<i1>) -> tensor<4xf32>
            "func.return"(%r) : (tensor<4xf32>) -> ()
          }) : () -> ()
        }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
        let switch_3_nested = r#""builtin.module"() ({
          "func.func"() <{function_type = (tensor<i32>, tensor<i1>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>, sym_name = "main"}> ({
          ^bb0(%k: tensor<i32>, %p: tensor<i1>, %a: tensor<4xf32>, %b: tensor<4xf32>):
            %r = "stablehlo.case"(%k) ({
              %t = "stablehlo.add"(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
              "stablehlo.return"(%t) : (tensor<4xf32>) -> ()
            }, {
              %t = "stablehlo.subtract"(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
              "stablehlo.return"(%t) : (tensor<4xf32>) -> ()
            }, {
              %n = "stablehlo.if"(%p) ({
                %u = "stablehlo.negate"(%a) : (tensor<4xf32>) -> tensor<4xf32>
                "stablehlo.return"(%u) : (tensor<4xf32>) -> ()
              }, {
                %u = "stablehlo.multiply"(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                "stablehlo.return"(%u) : (tensor<4xf32>) -> ()
              }) : (tensor<i1>) -> tensor<4xf32>
              "stablehlo.return"(%n) : (tensor<4xf32>) -> ()
            }) : (tensor<i32>) -> tensor<4xf32>
            "func.return"(%r) : (tensor<4xf32>) -> ()
          }) : () -> ()
        }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
        for (label, mlir, want_arms) in [("cond_2", cond_2, 2usize), ("switch_3_nested", switch_3_nested, 3)] {
            let exec = client
                .compile(mlir.as_bytes(), &[])
                .unwrap_or_else(|e| panic!("{label} must compile & load through Step::with_placement: {e}"));
            assert!(
                exec.compiled().steps.iter().any(|s| matches!(
                    s.action,
                    Action::Loop { until: Until::Select(_), ref steps, .. } if steps.len() == want_arms
                )),
                "{label} must lower to {want_arms}-arm Until::Select"
            );
        }

        // Verify `CapturedScratch` reuses stable graph-owned buffers across repeated recaptures
        // (such as alternating argument relocations) instead of leaking a fresh `Tensor` per step.
        let gpu = Gpu::open(0).expect("stand-in gpu 0");
        let scratch = CapturedScratch::new(gpu);
        use rime_pjrt::ffi::ScratchAllocator;
        let mut first_ptr = 0u64;
        for step_i in 0..6 {
            scratch.begin_capture();
            let ptr = scratch.allocate(1024, 256).expect("allocate 1024B scratch");
            assert_ne!(ptr, 0);
            if step_i == 0 {
                first_ptr = ptr;
            } else {
                assert_eq!(ptr, first_ptr, "recapture {step_i} must reuse the existing scratch buffer");
            }
            scratch.free(ptr, 1024).expect("free scratch");
            let state = lock(&scratch.state);
            assert_eq!(
                state.retained.len() + state.reusable.len(),
                1,
                "alternating recaptures must keep bounded scratch allocations"
            );
        }
    }

    #[test]
    #[ignore = "uses the stand-in driver"]
    fn live_work_fields_are_replayed_as_tensor_inputs() {
        use rime_pjrt::ffi::ExecutionContext;
        use rime_pjrt::program::{FfiAttr, Program};
        let cuda = Arc::new(Cuda::open().unwrap());
        let fields = [
            ("rows", "2x3x", 6), ("decode_steps", "", 1), ("loop_passes", "", 1),
            ("early_exit", "", 1), ("moe_counts", "2x", 2), ("branch_selector", "", 1),
        ];
        let types = fields.map(|(_, dims, _)| format!("tensor<{dims}ui32>")).join(", ");
        let calls = fields.map(|(field, dims, _)| format!(
            r#"%{field} = "stablehlo.custom_call"() <{{api_version = 4 : i32, call_target_name = "rime.dynamic_work.{field}", backend_config = {{}}}}> : () -> tensor<{dims}ui32>"#
        )).join("\n");
        let names = fields.map(|(field, _, _)| format!("%{field}")).join(", ");
        let mlir = format!(r#""builtin.module"() ({{
            "func.func"() <{{function_type = () -> ({types}), sym_name = "main"}}> ({{
                {calls}
                "func.return"({names}) : ({types}) -> ()
            }}) : () -> ()
        }}) : () -> ()"#);
        let compiled = rime_pjrt::compile::compile(
            Program::read(mlir.as_bytes()).unwrap(), &Default::default(), cuda.target(),
        ).unwrap();
        let ffi = rime_pjrt::ffi::CompiledFfi::instantiate(&compiled, true).unwrap();
        let parts = rime_pjrt::exchange::Room::run(vec![Arc::clone(&cuda.devices[0])], |peer, device| {
            Part::load(&compiled, device, &peer, None, 1, &ffi)
        }).unwrap();
        let prog = CudaProgram::new(parts, Arc::clone(&cuda.order), false).unwrap();
        let outputs = fields.map(|(_, _, count)| cuda.allocate(0, Space::Device, 4 * count).unwrap());
        for (round, n) in [6, 3, 0].into_iter().enumerate() {
            let mut expected = Vec::new();
            let mut options = Vec::new();
            for (i, (field, _, capacity)) in fields.iter().enumerate() {
                let count = if *field == "rows" { n } else { *capacity };
                let words: Vec<_> = (0..count).map(|j| (100 * round + 10 * i + j + 1) as i64).collect();
                let bytes = words.iter().flat_map(|v| v.to_le_bytes()).collect();
                let attr = if count == 1 { FfiAttr::Scalar { element: Element::S64, bytes } }
                    else { FfiAttr::Array { element: Element::S64, count, bytes } };
                options.push((format!("rime.dynamic_work.{field}"), attr));
                let mut values: Vec<_> = words.into_iter().flat_map(|v| (v as u32).to_le_bytes()).collect();
                values.resize(4 * capacity, 0);
                expected.push(values);
            }
            let mut run = Run {
                inputs: vec![], outputs: outputs.to_vec(), after: vec![], transfers: None,
                context: None, run_id: round as i64, dynamic_extents: vec![],
            };
            assert!(prog.parts[0].arguments(&run).is_err());
            for (missing, (field, _, _)) in fields.iter().enumerate() {
                let mut incomplete = options.clone();
                incomplete.remove(missing);
                run.context = Some(ExecutionContext::from_custom_options(incomplete).unwrap());
                assert!(prog.parts[0].arguments(&run).is_err(), "omitted {field}");
            }
            run.context = Some(ExecutionContext::from_custom_options(options).unwrap());
            for event in prog.run(vec![run], Invocation::default()).unwrap() { event.wait().unwrap(); }
            for (output, want) in outputs.iter().zip(expected) {
                let mut got = vec![0; want.len()];
                output.read(0, &mut got).unwrap();
                assert_eq!(got, want);
            }
        }
    }

    #[test]
    #[ignore = "uses the stand-in driver"]
    fn cache_writes_replay_only_exclusive_physical_destinations() {
        use rime_pjrt::ffi::ExecutionContext;
        use rime_pjrt::program::{FfiAttr, Program};
        let cuda = Cuda::open().unwrap();
        let code = br#""builtin.module"() ({
          "func.func"() <{sym_name = "main", arg_attrs = [{tf.aliasing_output = 0 : i32}, {}, {tf.aliasing_output = 1 : i32}, {}],
            function_type = (tensor<4x5x8xf32>, tensor<3x8xf32>, tensor<4x5x8xf32>, tensor<2x8xf32>) -> (tensor<4x5x8xf32>, tensor<4x5x8xf32>)}> ({
          ^bb0(%cache: tensor<4x5x8xf32>, %x: tensor<3x8xf32>, %other: tensor<4x5x8xf32>, %y: tensor<2x8xf32>):
            %out = "stablehlo.custom_call"(%cache, %x) <{api_version = 4 : i32,
              call_target_name = "rime.paged_kv_write", backend_config = {}}> :
                (tensor<4x5x8xf32>, tensor<3x8xf32>) -> tensor<4x5x8xf32>
            %second = "stablehlo.custom_call"(%other, %y) <{api_version = 4 : i32,
              call_target_name = "rime.paged_kv_write", backend_config = {}}> :
                (tensor<4x5x8xf32>, tensor<2x8xf32>) -> tensor<4x5x8xf32>
            "func.return"(%out, %second) : (tensor<4x5x8xf32>, tensor<4x5x8xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let compiled = rime_pjrt::compile::compile(Program::read(code).unwrap(), &Default::default(), cuda.target()).unwrap();
        assert_eq!(compiled.aliases, [Some(0), None, Some(1), None]);
        let ffi = rime_pjrt::ffi::CompiledFfi::instantiate(&compiled, true).unwrap();
        let parts = rime_pjrt::exchange::Room::run(vec![Arc::clone(&cuda.devices[0])], |peer, device| {
            Part::load(&compiled, device, &peer, None, 1, &ffi)
        }).unwrap();
        let prog = CudaProgram::new(parts, Arc::clone(&cuda.order), false).unwrap();
        let cache = cuda.allocate(0, Space::Device, 4 * 5 * 8 * 4).unwrap();
        let update = cuda.allocate(0, Space::Device, 3 * 8 * 4).unwrap();
        let other = cuda.allocate(0, Space::Device, 4 * 5 * 8 * 4).unwrap();
        let pair = cuda.allocate(0, Space::Device, 2 * 8 * 4).unwrap();
        let replay = |rows: &[i64]| {
            let bytes = rows.iter().flat_map(|&n| n.to_le_bytes()).collect();
            let attr = FfiAttr::Array { element: Element::S64, count: rows.len(), bytes };
            let context = ExecutionContext::from_custom_options(vec![("rime.dynamic_work.rows".into(), attr)]).unwrap();
            let run = Run {
                inputs: vec![Arc::clone(&cache), Arc::clone(&update), Arc::clone(&other), Arc::clone(&pair)],
                outputs: vec![Arc::clone(&cache), Arc::clone(&other)],
                after: vec![], transfers: None, context: Some(context), run_id: 0, dynamic_extents: vec![],
            };
            let events = prog.run(vec![run], Invocation::default())?;
            for event in events { event.wait()?; }
            let graph = lock(prog.parts[0].graph.as_ref().unwrap());
            Ok::<_, Error>(graph.dynamic_work_tables_snapshot().unwrap().2.to_vec())
        };
        assert_eq!(replay(&[8, 3, 2, 1, 1, 0]).unwrap(), [11, 2, 11, 2, 20]);
        assert!(replay(&[8, 3, 2, 1, 1, 0, 1, 0, 3]).is_err());
        assert!(replay(&[5, 3, 2, 0, 3, 2]).is_err());
        assert!(replay(&[0, 0, 4]).is_err());
        assert_eq!(replay(&[]).unwrap(), [20; 5]);
    }

    /// Compiles a bounded-dynamic StableHLO module ONCE on the stand-in CUDA driver and verifies:
    /// 1. Deduplicated `StageTilesPlan` + PDL roles on `sm_90+` gated `Loops` kernels.
    /// 2. Live `DynamicWorkHeader` + `stage_tiles` + `aux` snapshots update across nonzero replays
    ///    (`actual = 8 -> 32 -> 64`) on reused fixed-address buffers with ZERO `set-node` calls and
    ///    ZERO graph duplication, plus async device-side `copy_active` on cross-bound chaining
    ///    (`bound=8, actual=3` -> `bound=16`) with zero host `download` sync.
    #[test]
    #[ignore = "uses the stand-in driver"]
    fn bounded_dynamic_single_graph_replays_across_shapes_without_duplication() {
        let cuda = Arc::new(Cuda::open().expect("open cuda"));
        // Two sequential gated dim-0 loops separated by an optimization_barrier (forcing 2 launches
        // of identical dynamic shape [?<=64, 64] that deduplicate to 1 `StageTilesPlan` and emit a
        // PDL edge on Hopper/Blackwell) plus a dynamic reduction.
        // Two sequential bounded-dynamic stages with DIFFERENT shapes/grids (`[?<=64, 64]` and
        // `[?<=64, 64, 2]`), proving device-side `DynamicWorkGate::Linear` derivation requires ZERO
        // per-stage `StageTilesPlan` host entries (`stage_tiles.is_empty()`), emits PDL edges on
        // `sm_90+`, and replays with O(1) fixed-address `aux[0]` updates and zero node rebinds.
        let mlir = r#""builtin.module"() ({
          "func.func"() <{
            function_type = (tensor<?x64xf32, #stablehlo.bounds<64, ?>>) -> (tensor<?x64x2xf32, #stablehlo.bounds<64, ?, ?>>, tensor<64xf32>),
            sym_name = "main"
          }> ({
          ^bb0(%x: tensor<?x64xf32, #stablehlo.bounds<64, ?>>):
            %zero = "stablehlo.constant"() <{value = dense<0.0> : tensor<f32>}> : () -> tensor<f32>
            %two = "stablehlo.constant"() <{value = dense<2.0> : tensor<f32>}> : () -> tensor<f32>
            %two_b = "stablehlo.broadcast_in_dim"(%two) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<64x64x2xf32>
            %y = "stablehlo.add"(%x, %x) : (tensor<?x64xf32, #stablehlo.bounds<64, ?>>, tensor<?x64xf32, #stablehlo.bounds<64, ?>>) -> tensor<?x64xf32, #stablehlo.bounds<64, ?>>
            %b = "stablehlo.optimization_barrier"(%y) : (tensor<?x64xf32, #stablehlo.bounds<64, ?>>) -> tensor<?x64xf32, #stablehlo.bounds<64, ?>>
            %wide = "stablehlo.broadcast_in_dim"(%b) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<?x64xf32, #stablehlo.bounds<64, ?>>) -> tensor<?x64x2xf32, #stablehlo.bounds<64, ?, ?>>
            %z = "stablehlo.multiply"(%wide, %two_b) : (tensor<?x64x2xf32, #stablehlo.bounds<64, ?, ?>>, tensor<64x64x2xf32>) -> tensor<?x64x2xf32, #stablehlo.bounds<64, ?, ?>>
            %s = "stablehlo.reduce"(%x, %zero) <{dimensions = array<i64: 0>}> ({
            ^bb1(%a: tensor<f32>, %c: tensor<f32>):
              %r = "stablehlo.add"(%a, %c) : (tensor<f32>, tensor<f32>) -> tensor<f32>
              "stablehlo.return"(%r) : (tensor<f32>) -> ()
            }) : (tensor<?x64xf32, #stablehlo.bounds<64, ?>>, tensor<f32>) -> tensor<64xf32>
            "func.return"(%z, %s) : (tensor<?x64x2xf32, #stablehlo.bounds<64, ?, ?>>, tensor<64xf32>) -> ()
          }) : () -> ()
        }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;

        let compiled = Arc::new(
            rime_pjrt::compile::compile(
                rime_pjrt::program::Program::read(mlir.as_bytes()).expect("parse mlir"),
                &rime_pjrt::options::Options::default(),
                cuda.target(),
            )
            .expect("compile bounded-dynamic on cuda"),
        );
        assert_eq!(compiled.program.dynamic_inputs.len(), 1);
        assert!(
            compiled.stage_tiles.is_empty(),
            "direct dynamic-dim gated stages must derive CTAs on device with 0 StageTilesPlan slots, got {}",
            compiled.stage_tiles.len()
        );
        let linear_gated_count = compiled
            .steps
            .iter()
            .filter_map(|s| match &s.action {
                Action::Launch(k) => Some(k),
                _ => None,
            })
            .flat_map(|k| &k.launches)
            .filter(|l| l.code.ptx.contains("p_dyn_extent"))
            .count();
        assert!(
            linear_gated_count >= 2,
            "both distinct-shape stages must emit device-side p_dyn_extent gating, got {linear_gated_count}"
        );
        let our_syms: HashSet<String> = compiled
            .steps
            .iter()
            .filter_map(|s| match &s.action {
                Action::Launch(k) => Some(k),
                _ => None,
            })
            .flat_map(|k| &k.launches)
            .map(|l| l.code.symbol.clone())
            .collect();
        if cuda.target().device.is_some_and(|d| d.sm_major >= 9) {
            let pdl_kernels = compiled
                .steps
                .iter()
                .filter_map(|s| match &s.action {
                    Action::Launch(k) => Some(k),
                    _ => None,
                })
                .flat_map(|k| &k.launches)
                .filter(|l| {
                    let roles = rime_runtime::ptx_entry_pdl_roles(&l.code.ptx, &l.code.symbol);
                    roles.producer && roles.consumer
                })
                .count();
            assert!(pdl_kernels >= 2, "sm_90+ gated loops must emit PDL producer+consumer roles");
        }

        // Helper reading the stand-in driver's journal via `dlsym` to verify live driver counters.
        let read_journal = || -> Vec<String> {
            use std::ffi::{c_char, c_void};
            #[allow(unsafe_code)]
            unsafe extern "C" {
                fn dlopen(filename: *const c_char, flags: std::ffi::c_int) -> *mut c_void;
                fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
            }
            type JournalFn = unsafe extern "C" fn(*mut c_char, usize) -> usize;
            #[allow(unsafe_code)]
            // SAFETY: stand-in `libcuda.so.1` exports `stand_in_journal` for test verification.
            unsafe {
                let handle = dlopen(c"libcuda.so.1".as_ptr(), 1 /* RTLD_LAZY */);
                assert!(!handle.is_null(), "stand-in libcuda.so.1 must be loaded");
                let sym = dlsym(handle, c"stand_in_journal".as_ptr());
                assert!(!sym.is_null(), "stand_in_journal symbol must exist");
                let f: JournalFn = std::mem::transmute(sym);
                let mut buf = vec![0u8; 64 * 1024];
                let need = f(buf.as_mut_ptr().cast(), buf.len());
                if need > buf.len() {
                    buf.resize(need, 0);
                    let _ = f(buf.as_mut_ptr().cast(), buf.len());
                }
                buf.truncate(need);
                String::from_utf8_lossy(&buf).lines().map(str::to_owned).collect()
            }
        };

        // Load directly into `CudaProgram` so we can inspect the live `Graph`'s dynamic header/tables
        // and verify fixed-address replays across `actual = 8 -> 32 -> 64` with nonzero changing data.
        let ffi = rime_pjrt::ffi::CompiledFfi::instantiate(&compiled, true).expect("ffi");
        let dev = Arc::clone(&cuda.devices[0]);
        let parts = rime_pjrt::exchange::Room::run(vec![dev], |peer, device| {
            Part::load(&compiled, device, &peer, None, 1, &ffi)
        })
        .expect("load Part");
        let prog = CudaProgram::new(parts, Arc::clone(&cuda.order), false).expect("build CudaProgram");
        let in_mem = cuda.allocate(0, Space::Device, 64 * 64 * 4).expect("alloc in");
        let out0_mem = cuda.allocate(0, Space::Device, 64 * 128 * 4).expect("alloc out0");
        let out1_mem = cuda.allocate(0, Space::Device, 64 * 4).expect("alloc out1");
        let part = &prog.parts[0];
        let mut prev_hdr_addr = 0u64;
        for (step_idx, actual) in [8u32, 32, 64].into_iter().enumerate() {
            let data: Vec<u8> = (0..64 * 64)
                .flat_map(|i| (((i + step_idx) % 17) as f32 + 1.0).to_le_bytes())
                .collect();
            in_mem.write(&data).expect("upload nonzero input").wait().expect("wait upload");
            let _ = read_journal();
            let run = Run {
                inputs: vec![Arc::clone(&in_mem)],
                outputs: vec![Arc::clone(&out0_mem), Arc::clone(&out1_mem)],
                after: Vec::new(),
                transfers: None,
                context: None,
                run_id: (step_idx + 1) as i64,
                dynamic_extents: vec![actual],
            };
            let mut run = run;
            for field in ["loop_passes", "early_exit", "decode_steps", "branch_selector"] {
                run.context = Some(rime_pjrt::ffi::ExecutionContext::from_custom_options(vec![(
                    format!("rime.dynamic_work.{field}"),
                    rime_pjrt::program::FfiAttr::Scalar { element: Element::S64, bytes: 1i64.to_le_bytes().to_vec() },
                )]).unwrap());
                assert!(part.arguments(&run).is_err());
            }
            run.context = None;
            let events = prog.run(vec![run], Invocation::default()).expect("replay fixed-address dynamic graph");
            for ev in events {
                ev.wait().expect("wait replay");
            }
            let journal = read_journal();
            if step_idx == 0 && cuda.target().device.is_some_and(|d| d.sm_major >= 9) {
                assert!(
                    journal
                        .iter()
                        .any(|l| l.starts_with("pdl-edge ") && our_syms.iter().any(|s| l.contains(s))),
                    "first build on sm_90+ must record PDL programmatic edge between gated loops: {journal:?}"
                );
            }
            let launched_ours = journal
                .iter()
                .filter(|l| l.starts_with("launch ") && our_syms.iter().any(|s| l.contains(s)))
                .count();
            assert!(
                launched_ours >= 2,
                "replay {step_idx} must execute our gated kernels on stand-in driver, saw {launched_ours}"
            );
            let graph = lock(part.graph.as_ref().expect("live graph"));
            // Per-graph exact counters (immune to parallel tests): 1 build total, 0 rebinds across
            // all 3 shapes (`actual = 8 -> 32 -> 64`) on fixed-address buffers!
            assert_eq!(graph.build_count(), 1, "single monolithic graph must never be duplicated");
            assert_eq!(graph.rebind_count(), 0, "fixed-address dynamic replay must perform zero node rebinds");
            let (hdr_addr, tbl_addr) = graph.dynamic_work_addresses().expect("dynamic work addresses");
            assert!(tbl_addr.is_some());
            if step_idx == 0 {
                prev_hdr_addr = hdr_addr;
            } else {
                assert_eq!(hdr_addr, prev_hdr_addr, "header address must stay fixed across replays");
            }
            let hdr = graph.dynamic_work_header().expect("dynamic header");
            assert_eq!(hdr.step_seq, (step_idx + 1) as u64);
            assert_eq!(hdr.active_rows, actual);
            assert_eq!(hdr.num_tiles_x, compiled.direct_tiles.iter().map(|p| p.eval(&[actual])).max().unwrap());
            let (_, stages, aux) = graph.dynamic_work_tables_snapshot().expect("tables snapshot");
            assert!(stages.is_empty(), "device-side linear gating must use 0 per-stage slots, got {stages:?}");
            assert_eq!(aux, &[actual], "live aux[0] must hold actual={actual}");
            // Verify live pinned table bytes contain exactly one 4-byte word (`aux[0] == actual`).
            let (_, tbl_bytes) = graph.read_dynamic_work_bytes().expect("read pinned").expect("present");
            let tbl_bytes = tbl_bytes.expect("table bytes");
            assert_eq!(tbl_bytes, actual.to_le_bytes(), "O(1) table must be 4 bytes for 1 dynamic dim");
        }
        // Moving input buffer triggers exactly 1 in-place rebind without duplicating the graph.
        let moved_in = cuda.allocate(0, Space::Device, 64 * 64 * 4).expect("alloc moved in");
        let events = prog
            .run(
                vec![Run {
                    inputs: vec![Arc::clone(&moved_in)],
                    outputs: vec![Arc::clone(&out0_mem), Arc::clone(&out1_mem)],
                    after: Vec::new(),
                    transfers: None,
                    context: None,
                    run_id: 4,
                    dynamic_extents: vec![16],
                }],
                Invocation::default(),
            )
            .expect("replay moved-address dynamic graph");
        for ev in events {
            ev.wait().expect("wait moved replay");
        }
        {
            let graph = lock(part.graph.as_ref().expect("live graph"));
            assert_eq!(graph.build_count(), 1, "moved buffer must still reuse the single graph");
            assert_eq!(graph.rebind_count(), 1, "moved buffer must record exactly 1 rebind");
            let (_, stages, aux) = graph.dynamic_work_tables_snapshot().expect("tables snapshot");
            assert!(stages.is_empty());
            assert_eq!(aux, &[16]);
        }

        // Cross-bound chaining (`bound=8, actual=3` -> `bound=16`) through `Client::execute`:
        // verifies async device-side `Cuda::copy_active` preserves `actual = 3` with zero host
        // `download` of the source device buffer.
        let client = Client::new(Box::new(Cuda::open().expect("open cuda client")));
        let exec_b16 = client
            .compile(
                r#""builtin.module"() ({
                  "func.func"() <{
                    function_type = (tensor<?x64xf32, #stablehlo.bounds<16, ?>>) -> tensor<?x64xf32, #stablehlo.bounds<16, ?>>,
                    sym_name = "main"
                  }> ({
                  ^bb0(%x: tensor<?x64xf32, #stablehlo.bounds<16, ?>>):
                    %y = "stablehlo.add"(%x, %x) : (tensor<?x64xf32, #stablehlo.bounds<16, ?>>, tensor<?x64xf32, #stablehlo.bounds<16, ?>>) -> tensor<?x64xf32, #stablehlo.bounds<16, ?>>
                    "func.return"(%y) : (tensor<?x64xf32, #stablehlo.bounds<16, ?>>) -> ()
                  }) : () -> ()
                }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#
                    .as_bytes(),
                &[],
            )
            .expect("compile bound-16 cuda exec");
        let nonzero_b8: Vec<u8> = (0..8 * 64).flat_map(|i| ((i as f32) + 1.0).to_le_bytes()).collect();
        let chained_buf = client
            .buffer_with_dynamic_dims(
                0,
                Space::Device,
                Shape { element: Element::F32, dims: vec![8, 64] },
                vec![3, 64],
                vec![0],
                &nonzero_b8,
            )
            .expect("create bound-8/actual-3 buffer");
        let src_addr = chained_buf.address().expect("chained src addr");
        let _ = read_journal();
        let (outs, ev) = exec_b16.execute(&[&chained_buf], &[], &[]).expect("execute chained cuda").pop().unwrap();
        ev.wait().expect("wait chained cuda");
        let pad_journal = read_journal();
        assert!(
            !pad_journal.iter().any(|l| l.starts_with(&format!("download {src_addr} "))),
            "chained CUDA copy_active must not download source to host: {pad_journal:?}"
        );
        assert_eq!(outs[0].shape().dims, vec![16, 64]);
        assert_eq!(outs[0].unpadded_dims(), &[3, 64], "chained CUDA copy_active must preserve logical actual=3");
        assert_eq!(outs[0].dynamic_dim_indices(), &[0]);

        // A dynamic inner axis leaves a gap after every physical row.
        // The stand-in executes the copies and fills, so every active
        // word and every padding byte can be checked independently.
        let matrix = "tensor<3x?xi32, #stablehlo.bounds<?, 5>>";
        let copy = client.compile(format!(r#""builtin.module"() ({{
          "func.func"() <{{function_type = ({matrix}) -> {matrix}, sym_name = "main"}}> ({{
          ^bb0(%x: {matrix}):
            "func.return"(%x) : ({matrix}) -> ()
          }}) : () -> ()
        }}) : () -> ()"#).as_bytes(), &[]).unwrap();
        let bytes: Vec<_> = [1i32, 2, -1, 3, 4, -1, 5, 6, -1].into_iter().flat_map(i32::to_le_bytes).collect();
        let tight = client.buffer_with_dynamic_dims(
            0, Space::Device, Shape { element: Element::S32, dims: vec![3, 3] }, vec![3, 2], vec![1], &bytes,
        ).unwrap();
        let address = tight.address().unwrap();
        let _ = read_journal();
        let (outputs, copied) = copy.execute(&[&tight], &[], &[]).unwrap().pop().unwrap();
        copied.wait().unwrap();
        assert!(!read_journal().iter().any(|line| line.starts_with(&format!("download {address} "))));
        let mut result = [0u8; 60];
        outputs[0].read(0, &mut result).unwrap();
        assert_eq!(outputs[0].unpadded_dims(), [3, 2]);
        assert_eq!(result.as_chunks::<4>().0.iter().copied().map(i32::from_le_bytes).collect::<Vec<_>>(),
            [1, 2, 0, 0, 0, 3, 4, 0, 0, 0, 5, 6, 0, 0, 0]);

        // A tiled output and the same allocation reused as the next
        // operand must stay in device memory across both conversions.
        // CompileOptionsProto: result f32[3,5]{1,0:T(2,2)}.
        let options = [26, 20, 18, 18, 16, 11, 26, 2, 3, 5, 42, 10, 10, 2, 1, 0, 50, 4, 10, 2, 2, 2];
        let program = br#""builtin.module"() ({
          "func.func"() <{function_type = (tensor<3x5xf32>) -> tensor<3x5xf32>, sym_name = "main"}> ({
          ^bb0(%x: tensor<3x5xf32>):
            "func.return"(%x) : (tensor<3x5xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let tiled = client.compile(program, &options).unwrap();
        let x = client.buffer(0, Space::Device, Shape { element: Element::F32, dims: vec![3, 5] }, &[1; 60]).unwrap();
        x.ready().wait().unwrap();
        let _ = read_journal();
        let (a, _) = tiled.execute(&[&x], &[], &[]).unwrap().pop().unwrap();
        assert_eq!(a[0].storage_bytes(), 96);
        let (b, done) = tiled.execute(&[&a[0]], &[], &[]).unwrap().pop().unwrap();
        done.wait().unwrap();
        assert_eq!(b[0].storage_bytes(), 96);
        let log = read_journal();
        // The journal is shared by concurrent clients. Follow our
        // identity copies and the two pointer parameters of every
        // conversion, including any transient dense allocation.
        let first = a[0].address().unwrap();
        let last = b[0].address().unwrap();
        let mut live = HashSet::from([x.address().unwrap()]);
        let mut packed = HashSet::new();
        let mut unpacked = false;
        for line in &log {
            let fields: Vec<_> = line.split_whitespace().collect();
            match fields.as_slice() {
                ["copy", from, to, _] if live.contains(&from.parse::<u64>().unwrap()) => {
                    live.insert(to.parse().unwrap());
                }
                ["launch", _, _, _, _, _, _, src, dst] if src.len() == 16 && dst.len() == 16 => {
                    let address = |s| u64::from_str_radix(s, 16).unwrap().swap_bytes();
                    let (from, to) = (address(src), address(dst));
                    if live.contains(&from) {
                        live.insert(to);
                        unpacked |= from == first;
                        if to == first || to == last { packed.insert(to); }
                    }
                }
                ["download", from, _, _] => assert!(!live.contains(&from.parse::<u64>().unwrap()), "{log:?}"),
                _ => {}
            }
        }
        assert!(unpacked, "{log:?}");
        assert_eq!(packed, HashSet::from([first, last]));

        // Derived-gate (`min(n, 32)`) fixed-buffer CUDA replay: verifies preallocated `StageTiles`
        // header/table storage + zero-alloc `eval_with_scratch` + `build_count == 1` + `rebind_count == 0`.
        let derived_mlir = r#""builtin.module"() ({
          "func.func"() <{
            function_type = (tensor<?x64xf32, #stablehlo.bounds<64, ?>>) -> tensor<?x64xf32, #stablehlo.bounds<64, ?>>,
            sym_name = "main"
          }> ({
          ^bb0(%x: tensor<?x64xf32, #stablehlo.bounds<64, ?>>):
            %n = "stablehlo.get_dimension_size"(%x) <{dimension = 0 : i64}> : (tensor<?x64xf32, #stablehlo.bounds<64, ?>>) -> tensor<i32>
            %cap = "stablehlo.constant"() <{value = dense<32> : tensor<i32>}> : () -> tensor<i32>
            %m = "stablehlo.minimum"(%n, %cap) : (tensor<i32>, tensor<i32>) -> tensor<i32>
            %d = "stablehlo.set_dimension_size"(%x, %m) <{dimension = 0 : i64}> : (tensor<?x64xf32, #stablehlo.bounds<64, ?>>, tensor<i32>) -> tensor<?x64xf32, #stablehlo.bounds<64, ?>>
            %y = "stablehlo.add"(%d, %d) : (tensor<?x64xf32, #stablehlo.bounds<64, ?>>, tensor<?x64xf32, #stablehlo.bounds<64, ?>>) -> tensor<?x64xf32, #stablehlo.bounds<64, ?>>
            "func.return"(%y) : (tensor<?x64xf32, #stablehlo.bounds<64, ?>>) -> ()
          }) : () -> ()
        }) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
        let derived_c = Arc::new(
            rime_pjrt::compile::compile(
                rime_pjrt::program::Program::read(derived_mlir.as_bytes()).expect("parse derived"),
                &rime_pjrt::options::Options::default(),
                cuda.target(),
            )
            .expect("compile derived cuda"),
        );
        assert_eq!(derived_c.stage_tiles.len(), 1);
        let d_ffi = rime_pjrt::ffi::CompiledFfi::instantiate(&derived_c, true).expect("derived ffi");
        let d_parts = rime_pjrt::exchange::Room::run(vec![Arc::clone(&cuda.devices[0])], |peer, device| {
            Part::load(&derived_c, device, &peer, None, 1, &d_ffi)
        })
        .expect("load derived Part");
        let d_prog = CudaProgram::new(d_parts, Arc::clone(&cuda.order), false).expect("build derived CudaProgram");
        let d_in = cuda.allocate(0, Space::Device, 64 * 64 * 4).expect("alloc d_in");
        let d_out = cuda.allocate(0, Space::Device, 64 * 64 * 4).expect("alloc d_out");
        for (idx, (actual, want_tiles)) in [(8u32, 1u32), (32, 2), (64, 2)].into_iter().enumerate() {
            let evs = d_prog
                .run(
                    vec![Run {
                        inputs: vec![Arc::clone(&d_in)],
                        outputs: vec![Arc::clone(&d_out)],
                        after: Vec::new(),
                        transfers: None,
                        context: None,
                        run_id: (idx + 10) as i64,
                        dynamic_extents: vec![actual],
                    }],
                    Invocation::default(),
                )
                .expect("replay derived fixed-buffer");
            for ev in evs {
                ev.wait().expect("wait derived replay");
            }
            let g = lock(d_prog.parts[0].graph.as_ref().expect("derived graph"));
            assert_eq!(g.build_count(), 1);
            assert_eq!(g.rebind_count(), 0);
            let (_, stages, aux) = g.dynamic_work_tables_snapshot().expect("derived tables");
            assert_eq!(stages, &[want_tiles], "min({actual}, 32) must clamp stage_tiles to {want_tiles}");
            assert_eq!(aux, &[actual]);
        }
    }
}
