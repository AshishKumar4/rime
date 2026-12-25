//! Runs programs on the host, by the definition of each operation.
//!
//! It stands in for a device: what a program computes here is what it means, and how it is run is as a device would
//! run it. Everything is where the plan puts it, and operations run in as different an order from the program's as
//! their waits allow, so a plan that forgets a wait or shares memory too early gives wrong results here too.

use std::collections::BinaryHeap;
use std::rc::Rc;
use std::sync::{Arc, PoisonError, RwLock};

use crate::Error;
use crate::client::{Backend, Event, Held, Loaded, Memory, Run};
use crate::compile::{Action, Compiled, Target};
use crate::eval::{self, Bytes};
use crate::exchange::{Peers, Room};
use crate::program::Space;

/// The host, as several devices.
pub struct Host {
    target: Target,
}

impl Host {
    pub fn new(devices: u16) -> Self {
        Self { target: Target { devices: (0..devices.into()).collect(), ..Target::default() } }
    }
}

struct HostMemory(RwLock<Vec<u8>>);

impl Memory for HostMemory {
    fn len(&self) -> usize {
        self.0.read().unwrap_or_else(PoisonError::into_inner).len()
    }

    fn write(&self, bytes: &[u8]) -> Result<Event, Error> {
        let mut memory = self.0.write().unwrap_or_else(PoisonError::into_inner);
        if memory.len() != bytes.len() {
            return Err(Error::internal(format!("{} bytes for a buffer of {}", bytes.len(), memory.len())));
        }
        memory.copy_from_slice(bytes);
        Ok(Event::over(Ok(())))
    }

    fn read(&self, at: usize, into: &mut [u8]) -> Result<(), Error> {
        let memory = self.0.read().unwrap_or_else(PoisonError::into_inner);
        let part = memory.get(at..).and_then(|rest| rest.get(..into.len()));
        into.copy_from_slice(part.ok_or_else(|| Error::internal("a read past the end of a buffer"))?);
        Ok(())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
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

    fn kind(&self, _: i64) -> &str {
        "host"
    }

    /// The host's memory is the operating system's to say of.
    fn memory(&self, _: i64) -> Result<Option<Held>, Error> {
        Ok(None)
    }

    /// The host's memory, whichever the device's is to be.
    fn allocate(&self, _: i64, _: Space, bytes: usize) -> Result<Arc<dyn Memory>, Error> {
        // Its devices' memory is the host's.
        let held = eval::zeroed(bytes).map_err(|_| Error::exhausted(format!("no memory for {bytes} bytes of a device's")))?;
        Ok(Arc::new(HostMemory(RwLock::new(held))))
    }

    fn load(&self, compiled: Arc<Compiled>, devices: &[i64]) -> Result<Arc<dyn Loaded>, Error> {
        let mut constants = Vec::with_capacity(devices.len());
        for (own, _) in (0..).zip(devices) {
            let content = compiled.tensors.iter().map(|tensor| tensor.content(own));
            constants.push(content.collect::<Result<_, _>>()?);
        }
        Ok(Arc::new(HostProgram { compiled, constants }))
    }
}

struct HostProgram {
    compiled: Arc<Compiled>,
    /// By device, what each tensor holds that is constant.
    constants: Vec<Vec<Option<Vec<u8>>>>,
}

/// Where a tensor is during a run.
enum Place<'a> {
    Constant(&'a [u8]),
    /// From this byte of the workspace on.
    Workspace(usize),
    Buffer(&'a Arc<dyn Memory>),
}

impl HostProgram {
    /// Runs it to its end on the device that `peers` says.
    fn run_one(&self, Run { inputs, outputs, after, transfers }: Run, peers: &dyn Peers) -> Result<(), Error> {
        after.iter().try_for_each(Event::wait)?;
        let constants = &self.constants[peers.own() as usize];
        let Compiled { program, steps, graph, plan, tensors, .. } = &*self.compiled;
        let mut places: Vec<Place<'_>> = (0..tensors.len())
            .map(|tensor| match &constants[tensor] {
                Some(bytes) => Place::Constant(bytes),
                None => Place::Workspace(plan.offsets[tensor] as usize),
            })
            .collect();
        let given = self.compiled.inputs.iter().zip(&inputs).chain(self.compiled.outputs.iter().zip(&outputs));
        given.for_each(|(tensor, memory)| places[*tensor] = Place::Buffer(memory));
        let bytes = usize::try_from(plan.bytes).map_err(|_| Error::exhausted("no memory for the workspace"))?;
        let mut workspace = eval::zeroed(bytes)?;
        // Nothing may depend on what it holds before.
        workspace.fill(0xa5);

        let mut waits: Vec<usize> = plan.waits.iter().map(Vec::len).collect();
        let mut waiting = vec![Vec::new(); graph.ops.len()];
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
                    Place::Workspace(at) => bytes.copy_from_slice(&workspace[*at..][..size]),
                    Place::Buffer(memory) => memory.read(0, &mut bytes)?,
                }
                ins.push(Rc::new(bytes));
            }
            let made = |tensor: &usize| Rc::new(vec![0; tensors[*tensor].shape.bytes()]);
            let results: Vec<Bytes> = match &step.action {
                Action::Define(node) => eval::node(program, node, ins, peers)?,
                Action::Copy => ins,
                Action::Zero => step.writes.iter().map(made).collect(),
                &Action::Transfer { channel, to_host } => {
                    let transfers = transfers.as_ref().ok_or_else(|| {
                        Error::invalid(format!("a program that transfers on channel {channel} is run with no transfers"))
                    })?;
                    let mut results: Vec<Bytes> = step.writes.iter().map(made).collect();
                    match (to_host, ins.first(), results.first_mut()) {
                        (true, Some(sent), _) => transfers.send(channel, sent)?,
                        (false, _, Some(got)) => {
                            let got: &mut Vec<u8> = Rc::make_mut(got);
                            transfers.receive(channel, got)?;
                        }
                        _ => return Err(Error::internal("a transfer has nothing to send or receive")),
                    }
                    results
                }
                Action::Launch(_) | Action::Exchange(..) | Action::Loop { .. } => {
                    return Err(Error::internal("the host was given a program for a device"));
                }
            };
            for (tensor, bytes) in step.writes.iter().zip(results) {
                match &places[*tensor] {
                    Place::Constant(_) => return Err(Error::internal("a program writes to a constant")),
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
    fn run(&self, runs: Vec<Run>) -> Result<Vec<Event>, Error> {
        let ends = Room::run(runs, |peer, run| self.run_one(run, &peer))?;
        Ok(ends.into_iter().map(|()| Event::over(Ok(()))).collect())
    }

    fn code_bytes(&self) -> usize {
        0
    }
}
