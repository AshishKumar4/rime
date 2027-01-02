//! Runs programs on the host, by the definition of each operation.
//!
//! It stands in for a device: what a program computes here is what it means, and how it is run is as a device would
//! run it. Everything is where the plan puts it, and operations run in as different an order from the program's as
//! their waits allow, so a plan that forgets a wait or shares memory too early gives wrong results here too.

use std::collections::BinaryHeap;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

use crate::Error;
use crate::client::{Backend, Event, Held, Loaded, Memory, Release, Run};
use crate::compile::{Action, Compiled, Target};
use crate::eval::{self, Bytes};
use crate::cluster::{Invocation, Team};
use crate::exchange::Peers;
use crate::program::Space;

#[derive(Default)]
struct HostStats {
    in_use: AtomicU64,
    peak: AtomicU64,
}

impl HostStats {
    fn add(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let now = self.in_use.fetch_add(bytes, Ordering::Relaxed).saturating_add(bytes);
        self.peak.fetch_max(now, Ordering::Relaxed);
    }

    fn sub(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        self.in_use.fetch_sub(bytes, Ordering::Relaxed);
    }

    fn snapshot(&self) -> (u64, u64) {
        let in_use = self.in_use.load(Ordering::Relaxed);
        let peak = self.peak.load(Ordering::Relaxed).max(in_use);
        (in_use, peak)
    }

    fn clear_peak(&self) {
        let in_use = self.in_use.load(Ordering::Relaxed);
        self.peak.store(in_use, Ordering::Relaxed);
    }
}

/// The host, as several devices.
pub struct Host {
    target: Target,
    stats: Vec<Arc<HostStats>>,
}

impl Host {
    pub fn new(devices: u16) -> Self {
        let count = usize::from(devices);
        Self {
            target: Target { devices: (0..devices.into()).collect(), ..Target::default() },
            stats: (0..count).map(|_| Arc::default()).collect(),
        }
    }

    fn local_stats(&self, device: i64) -> Result<&Arc<HostStats>, Error> {
        let local = self.target.topology.local(device)?;
        self.stats
            .get(local)
            .ok_or_else(|| Error::not_found(format!("host has no device {device}")))
    }
}

struct HostMemory {
    bytes: RwLock<Vec<u8>>,
    len: u64,
    stats: Arc<HostStats>,
}

impl Drop for HostMemory {
    fn drop(&mut self) {
        self.stats.sub(self.len);
    }
}

impl Memory for HostMemory {
    fn len(&self) -> usize {
        self.bytes.read().unwrap_or_else(PoisonError::into_inner).len()
    }

    fn write(&self, bytes: &[u8]) -> Result<Event, Error> {
        let mut memory = self.bytes.write().unwrap_or_else(PoisonError::into_inner);
        if memory.len() != bytes.len() {
            return Err(Error::internal(format!("{} bytes for a buffer of {}", bytes.len(), memory.len())));
        }
        memory.copy_from_slice(bytes);
        Ok(Event::over(Ok(())))
    }

    fn read(&self, at: usize, into: &mut [u8]) -> Result<(), Error> {
        let memory = self.bytes.read().unwrap_or_else(PoisonError::into_inner);
        let part = memory.get(at..).and_then(|rest| rest.get(..into.len()));
        into.copy_from_slice(part.ok_or_else(|| Error::internal("a read past the end of a buffer"))?);
        Ok(())
    }

    /// Its bytes never move: nothing resizes them.
    fn address(&self) -> u64 {
        self.bytes.read().unwrap_or_else(PoisonError::into_inner).as_ptr().expose_provenance() as u64
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Bytes of the host's memory that another owns, let go of by `release` once nothing here holds them.
struct HostView {
    address: u64,
    bytes: usize,
    release: std::sync::Mutex<Option<Release>>,
}

impl HostView {
    /// Its bytes from `at` on, `len` of them, or none past its end.
    fn place(&self, at: usize, len: usize) -> Result<*mut u8, Error> {
        if at.checked_add(len).is_none_or(|end| end > self.bytes) {
            return Err(Error::internal("a read or write past the end of a buffer"));
        }
        Ok(std::ptr::with_exposed_provenance_mut::<u8>(self.address as usize).wrapping_add(at))
    }
}

#[allow(unsafe_code)]
impl Memory for HostView {
    fn len(&self) -> usize {
        self.bytes
    }

    fn write(&self, bytes: &[u8]) -> Result<Event, Error> {
        if bytes.len() != self.bytes {
            return Err(Error::internal(format!("{} bytes for a buffer of {}", bytes.len(), self.bytes)));
        }
        let to = self.place(0, bytes.len())?;
        // SAFETY: its owner gave its `bytes` bytes from `address` on to be read and written until `release` runs.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to, bytes.len()) };
        Ok(Event::over(Ok(())))
    }

    fn read(&self, at: usize, into: &mut [u8]) -> Result<(), Error> {
        let from = self.place(at, into.len())?;
        // SAFETY: as in `write`.
        unsafe { std::ptr::copy_nonoverlapping(from, into.as_mut_ptr(), into.len()) };
        Ok(())
    }

    fn address(&self) -> u64 {
        self.address
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Drop for HostView {
    fn drop(&mut self) {
        if let Some(release) = self.release.get_mut().unwrap_or_else(PoisonError::into_inner).take() {
            release();
        }
    }
}

impl Backend for Host {
    fn name(&self) -> &str {
        "rime_host"
    }

    fn version(&self) -> &str {
        concat!("rime ", env!("CARGO_PKG_VERSION"), " by definition")
    }

    fn target(&self) -> &Target {
        &self.target
    }

    fn target_mut(&mut self) -> &mut Target { &mut self.target }

    fn kind(&self, _: i64) -> &str {
        "host"
    }

    fn memory(&self, device: i64) -> Result<Option<Held>, Error> {
        let (in_use, peak) = self.local_stats(device)?.snapshot();
        Ok(Some(Held {
            in_use,
            peak: Some(peak),
            limit: self.target.memory_of(device),
            pool: None,
            reserved: None,
            peak_allocated: Some(peak),
        }))
    }

    fn clear_memory_stats(&self, device: i64) -> Result<(), Error> {
        self.local_stats(device)?.clear_peak();
        Ok(())
    }

    fn relayout(
        &self, memory: &Arc<dyn Memory>, transfer: &crate::client::LayoutTransfer,
        (device, space): (i64, Space), after: &Event,
    ) -> Result<(Arc<dyn Memory>, Event), Error> {
        after.wait()?;
        let mut src = eval::zeroed(memory.len())?;
        memory.read(0, &mut src)?;
        let mut dst = eval::zeroed(transfer.bytes())?;
        transfer.source.convert(&transfer.target, &transfer.shape, &src, &mut dst);
        self.allocate_from_host(device, space, &dst)
    }

    /// The host's memory, whichever the device's is to be.
    fn allocate(&self, device: i64, _: Space, bytes: usize) -> Result<Arc<dyn Memory>, Error> {
        let stats = Arc::clone(self.local_stats(device)?);
        // Its devices' memory is the host's.
        let held = eval::zeroed(bytes).map_err(|_| Error::exhausted(format!("no memory for {bytes} bytes of a device's")))?;
        let len = bytes as u64;
        stats.add(len);
        Ok(Arc::new(HostMemory { bytes: RwLock::new(held), len, stats }))
    }

    /// The host's memory there, as its devices' memory is; the host has no streams to wait for.
    fn view(
        &self,
        (device, _): (i64, Space),
        (address, bytes): (u64, usize),
        release: Release,
        _: Option<u64>,
    ) -> Result<(Arc<dyn Memory>, Event), Error> {
        self.local_stats(device)?;
        let view = HostView { address, bytes, release: std::sync::Mutex::new(Some(release)) };
        Ok((Arc::new(view), Event::over(Ok(()))))
    }

    fn load(&self, compiled: Arc<Compiled>, team: Team) -> Result<Arc<dyn Loaded>, Error> {
        let mut constants = Vec::with_capacity(team.ranks().len());
        for &own in team.ranks() {
            let content = compiled.tensors.iter().map(|tensor| tensor.content(own, compiled.program.partitions));
            constants.push(content.collect::<Result<_, _>>()?);
        }
        let ffi = crate::ffi::CompiledFfi::instantiate(&compiled, false)?;
        let mut next_call = 0usize;
        let step_calls = compiled
            .steps
            .iter()
            .map(|step| {
                matches!(step.action, Action::CustomCall(_)).then(|| {
                    let idx = next_call;
                    next_call += 1;
                    idx
                })
            })
            .collect();
        Ok(Arc::new(HostProgram { compiled, constants, ffi, step_calls, team }))
    }
}

struct HostProgram {
    team: Team,
    compiled: Arc<Compiled>,
    /// By device, what each tensor holds that is constant.
    constants: Vec<Vec<Option<Vec<u8>>>>,
    /// Executable-scoped FFI instances shared across all ranks and nested control-flow iterations.
    ffi: Arc<crate::ffi::CompiledFfi>,
    /// Maps each top-level step index to its index in `ffi.steps()`.
    step_calls: Vec<Option<usize>>,
}

/// Where a tensor is during a run.
enum Place<'a> {
    Constant(&'a [u8]),
    DynamicDim(usize),
    /// From this byte of the workspace on.
    Workspace(usize),
    Buffer(&'a Arc<dyn Memory>),
}

impl HostProgram {
    /// Runs it to its end on the device that `peers` says.
    fn run_one(
        &self,
        local: usize,
        Run { inputs, outputs, after, transfers, context, run_id, dynamic_extents }: Run,
        peers: &dyn Peers,
    ) -> Result<(), Error> {
        after.iter().try_for_each(Event::wait)?;
        let constants = &self.constants[local];
        let Compiled { program, steps, schedule, tensors, .. } = &*self.compiled;
        let crate::compile::Schedule::Host(plan) = schedule else {
            return Err(Error::invalid("a device program cannot run on the host"));
        };
        let mut places: Vec<Place<'_>> = (0..tensors.len())
            .map(|tensor| match (&tensors[tensor].constant, &constants[tensor]) {
                (Some(crate::frames::Constant::DynamicDim(slot)), _) => Place::DynamicDim(*slot),
                (_, Some(bytes)) => Place::Constant(bytes),
                _ => Place::Workspace(plan.offsets[tensor] as usize),
            })
            .collect();
        let given = self.compiled.inputs.iter().zip(&inputs).chain(self.compiled.outputs.iter().zip(&outputs));
        given.for_each(|(tensor, memory)| places[*tensor] = Place::Buffer(memory));
        let bytes = usize::try_from(plan.bytes).map_err(|_| Error::exhausted("no memory for the workspace"))?;
        let mut workspace = eval::zeroed(bytes)?;
        // Nothing may depend on what it holds before.
        workspace.fill(0xa5);

        let mut waits: Vec<usize> = plan.waits.iter().map(Vec::len).collect();
        let mut waiting = vec![Vec::new(); steps.len()];
        for (op, before) in plan.waits.iter().enumerate() {
            before.iter().for_each(|before| waiting[*before].push(op));
        }
        // Of those that may run, the last in the program goes first.
        let mut ready: BinaryHeap<usize> = (0..steps.len()).filter(|op| waits[*op] == 0).collect();
        while let Some(op) = ready.pop() {
            let step = &steps[op];
            let mut ins = Vec::with_capacity(step.reads.len());
            for tensor in &step.reads {
                let size = tensors[*tensor].shape.bytes();
                let mut bytes = eval::zeroed(size)?;
                match &places[*tensor] {
                    Place::Constant(from) => bytes.copy_from_slice(from),
                    Place::DynamicDim(slot) => {
                        let extent = dynamic_extents.get(*slot).copied().ok_or_else(|| {
                            Error::internal(format!("dynamic dimension slot {slot} missing at execution"))
                        })?;
                        bytes.copy_from_slice(&(extent as i32).to_le_bytes());
                    }
                    Place::Workspace(at) => bytes.copy_from_slice(&workspace[*at..][..size]),
                    Place::Buffer(memory) => memory.read(0, &mut bytes)?,
                }
                ins.push(Rc::new(bytes));
            }
            let made = |tensor: &usize| Rc::new(vec![0; tensors[*tensor].shape.bytes()]);
            let results: Vec<Bytes> = match &step.action {
                Action::Define(node) => eval::node_with_ffi(
                    program,
                    node,
                    ins,
                    peers,
                    transfers.as_deref(),
                    eval::EvalContext {
                        context: context.as_deref(),
                        ffi: Some(&self.ffi),
                        run_id,
                        dynamic_extents: &dynamic_extents,
                    },
                )?,
                Action::Copy => ins,
                Action::Zero => step.writes.iter().map(made).collect(),
                &Action::Transfer { channel, to_host } => {
                    let sizes = step.writes.iter().map(|id| tensors[*id].shape.bytes());
                    eval::transfer(transfers.as_deref(), channel, to_host, &ins, sizes)?
                }
                Action::CustomCall(call) => {
                    let call_idx = self.step_calls[op].expect("instantiated custom call");
                    let instance = &self.ffi.steps()[call_idx];
                    let slices: Vec<&[u8]> = ins.iter().map(|b| &b[..]).collect();
                    let out = instance.execute_host(
                        peers.own() as i32,
                        run_id,
                        &slices,
                        &call.aliases,
                        context.as_deref(),
                    )?;
                    out.into_iter().map(Rc::new).collect()
                }
                Action::Launch(_) | Action::Exchange(..) | Action::Peer(..) | Action::Land { .. }
                | Action::Loop { .. } | Action::Barrier => {
                    return Err(Error::internal("the host was given a program for a device"));
                }
            };
            for (tensor, bytes) in step.writes.iter().zip(results) {
                match &places[*tensor] {
                    Place::Constant(_) | Place::DynamicDim(_) => {
                        return Err(Error::internal("a program writes to a constant"));
                    }
                    Place::Workspace(at) => workspace[*at..][..bytes.len()].copy_from_slice(&bytes),
                    Place::Buffer(memory) => memory.write(&bytes)?.wait()?,
                }
            }
            for next in &waiting[op] {
                waits[*next] -= 1;
                if waits[*next] == 0 {
                    ready.push(*next);
                }
            }
        }
        Ok(())
    }
}

impl Loaded for HostProgram {
    fn run(&self, runs: Vec<Run>, invocation: Invocation) -> Result<Vec<Event>, Error> {
        let runs = runs.into_iter().enumerate().collect();
        let ends = self.team.run(invocation, runs, |peer, (local, run)| self.run_one(local, run, &peer))?;
        Ok(ends.into_iter().map(|()| Event::over(Ok(()))).collect())
    }

    fn code_bytes(&self) -> usize {
        0
    }

    fn has_external_calls(&self) -> bool {
        !self.ffi.is_empty()
    }
}
