//! A PJRT client: devices, buffers on them, and programs compiled to run there.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, RwLock};

use crate::compile::{Compiled, Target, compile, fit};
use crate::cluster::{Cluster, Invocation, Processes, Store, Team};
use crate::options::Options;
use crate::program::{Program, Shape, Space};
use crate::{Code, Element, Error, serial};

/// What runs compiled programs.
pub trait Backend: Send + Sync {
    /// The name frontends select it by.
    fn name(&self) -> &str;
    /// What runs there, for people.
    fn version(&self) -> &str;
    /// What to compile for. Its devices are this backend's, and each has one memory.
    fn target(&self) -> &Target;
    /// At creation, before compiling any programs, join the other
    /// processes' targets to the local one.
    fn target_mut(&mut self) -> &mut Target;
    /// What kind of device `device` is.
    fn kind(&self, device: i64) -> &str;
    /// A stream reserved for producers of externally owned memory.
    fn external_stream(&self, _device: i64) -> Result<isize, Error> {
        Err(Error::unimplemented("this backend has no device streams"))
    }
    /// How much of `device`'s memory is held, where its backend can say.
    fn memory(&self, device: i64) -> Result<Option<Held>, Error>;
    /// Resets peak memory statistics for `device` to current live usage, where supported.
    fn clear_memory_stats(&self, _device: i64) -> Result<(), Error> {
        Err(Error::unimplemented("clearing memory statistics of this device"))
    }
    /// `bytes` bytes of `device`'s memory `space`, holding anything.
    fn allocate(&self, device: i64, space: Space, bytes: usize) -> Result<Arc<dyn Memory>, Error>;
    /// Allocates memory on `device` in `space` initialized with `bytes`, returning both memory
    /// and its readiness event. Backends may fuse allocation and upload under one stream lock or
    /// write directly into freshly allocated mapped host memory.
    fn allocate_from_host(&self, device: i64, space: Space, bytes: &[u8]) -> Result<(Arc<dyn Memory>, Event), Error> {
        let memory = self.allocate(device, space, bytes.len())?;
        let ready = memory.write(bytes)?;
        Ok((memory, ready))
    }
    /// Memory of `device`'s `space` holding what `memory` holds once `after` is over, and the event that is over once it
    /// does. Work started after this changes neither before the copy is made.
    fn duplicate(
        &self,
        memory: &Arc<dyn Memory>,
        (device, space): (i64, Space),
        after: &Event,
    ) -> Result<(Arc<dyn Memory>, Event), Error> {
        through_host(self, memory, (device, space), after)
    }
    /// Allocates `padded_bytes` in `(device, space)`, copies the leading `active_bytes` from
    /// `memory` once `after` completes, and zeroes `[active_bytes..padded_bytes)`. GPU backends
    /// override this with an async device-to-device copy + memset without host synchronization.
    fn pad_prefix(
        &self,
        memory: &Arc<dyn Memory>,
        active_bytes: usize,
        padded_bytes: usize,
        (device, space): (i64, Space),
        after: &Event,
    ) -> Result<(Arc<dyn Memory>, Event), Error> {
        after.wait()?;
        let mut padded = crate::eval::zeroed(padded_bytes)?;
        if active_bytes > 0 {
            memory.read(0, &mut padded[..active_bytes])?;
        }
        self.allocate_from_host(device, space, &padded)
    }
    /// Makes `compiled` ready to run on as many devices as it is for.
    fn load(&self, compiled: Arc<Compiled>, team: Team) -> Result<Arc<dyn Loaded>, Error>;
    /// The bytes of a device's memory (`place`: the device and which of its memories) from an address on (`span`: it and
    /// how many), which another owns and lets go of by `release` once nothing here holds them; what is on the device's
    /// `stream` of the other's, where there is one, writes them first. Their memory here, and the event over once it
    /// holds them.
    fn view(&self, place: (i64, Space), span: (u64, usize), release: Release, stream: Option<u64>)
    -> Result<(Arc<dyn Memory>, Event), Error>;
}

/// `memory`'s bytes in memory of `device`'s `space`, read to the host once `after` is over and written again: how a
/// backend whose devices have no copies between them duplicates memory ([`Backend::duplicate`]).
pub fn through_host<B: Backend + ?Sized>(
    backend: &B,
    memory: &Arc<dyn Memory>,
    (device, space): (i64, Space),
    after: &Event,
) -> Result<(Arc<dyn Memory>, Event), Error> {
    after.wait()?;
    let mut bytes = crate::eval::zeroed(memory.len())?;
    memory.read(0, &mut bytes)?;
    backend.allocate_from_host(device, space, &bytes)
}

/// How much of a device's memory this process's tensors hold, in bytes: now and the most they have, the most they can,
/// which is what they hold and what is theirs to take, and what its pool holds of the device, now and at most, which
/// is theirs and what it keeps of what they let go, where a backend can say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Held {
    pub in_use: u64,
    pub peak: Option<u64>,
    pub limit: Option<u64>,
    pub pool: Option<(u64, u64)>,
    /// What is held apart from `in_use` for programs' workspaces, now and at most, where the
    /// device maps workspace outside the tensor pool.
    pub reserved: Option<(u64, u64)>,
    /// Simultaneous high-water mark of `in_use + reserved` (`PJRT_Device_MemoryStats::peak_allocated_bytes`).
    pub peak_allocated: Option<u64>,
}

/// Bytes on a device. Whoever writes to them, or runs a program that does, sees to it that nobody else calls this
/// meanwhile.
pub trait Memory: Send + Sync {
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Replaces all of them, once all work on them so far is done. The event returned is over when they are there.
    /// `bytes` are not needed after this.
    fn write(&self, bytes: &[u8]) -> Result<Event, Error>;

    /// Reads the bytes from `at` on. What writes them is done.
    fn read(&self, at: usize, into: &mut [u8]) -> Result<(), Error>;

    /// Order a read after the producer and before later writes. The returned
    /// delivery runs outside the buffer lock, even for synchronous reads.
    fn start_read(&self, at: usize, len: usize, after: &Event) -> Result<Delivery, Error> {
        after.wait()?;
        let mut bytes = crate::eval::zeroed(len)?;
        self.read(at, &mut bytes)?;
        Ok(Box::new(move |then| {
            then(&bytes);
            Event::over(Ok(()))
        }))
    }

    /// Where its bytes start in the addresses of its device's memory (the host's, for memory of the host), for a caller
    /// that reaches them there itself, as a collective library or another framework does.
    fn address(&self) -> u64;

    /// Itself, for the backend that made it.
    fn as_any(&self) -> &dyn std::any::Any;
}

/// What lets go of memory another owns, once nothing here holds it ([`Backend::view`]).
pub type Release = Box<dyn FnOnce() + Send>;

/// What takes the bytes a read gives it ([`Buffer::read_then`]).
pub type Then = Box<dyn FnOnce(&[u8]) + Send>;

/// The snapshot is retained through delivery. Only a successful copy
/// runs the consumer, and its completion includes the consumer's work.
pub type Delivery = Box<dyn FnOnce(Then) -> Event + Send>;

/// What one device is given to run a program on.
pub struct Run {
    /// Memory for each of the program's arguments and results. An argument whose memory a result takes over has the same
    /// as that result.
    pub inputs: Vec<Arc<dyn Memory>>,
    pub outputs: Vec<Arc<dyn Memory>>,
    /// Arguments may still be computed: they are there when all of these are over.
    pub after: Vec<Event>,
    /// What the program's transfers go to, where it has any.
    pub transfers: Option<Arc<dyn Transfers>>,
    /// Per-execution opaque FFI context (user data & custom options), where provided.
    pub context: Option<Arc<crate::ffi::ExecutionContext>>,
    /// Unique positive identifier shared by all ranks and FFI calls of one logical execution.
    pub run_id: i64,
    /// Runtime bounded-dynamic input extents (`dynamic_extents[slot]` for `DynamicInput` `slot`).
    pub dynamic_extents: Vec<u32>,
}

/// What a program on one device sends to the host and receives from there, by channel
/// ([`Action::Transfer`](crate::compile::Action::Transfer)): each call when all before it is done, and what comes after
/// once it has returned.
pub trait Transfers: Send + Sync {
    /// Takes what the program sends on `channel`.
    fn send(&self, channel: i64, bytes: &[u8]) -> Result<(), Error>;
    /// Fills `into` with what the program receives on `channel`.
    fn receive(&self, channel: i64, into: &mut [u8]) -> Result<(), Error>;
}

/// A program on its devices.
pub trait Loaded: Send + Sync {
    /// Starts the program on all its devices, each with one of `runs`. The event returned for each is over when all its
    /// results are written.
    ///
    /// Of programs that use the same memory, each finds it as those started before it leave it, and changes it only when
    /// they are done with it, whether or not they are over when this returns.
    fn run(&self, runs: Vec<Run>, invocation: Invocation) -> Result<Vec<Event>, Error>;

    /// Bytes of machine code it is.
    fn code_bytes(&self) -> usize;

    /// Whether this loaded executable invokes external FFI / custom-call host callbacks that could
    /// mutate or donate caller buffer handles during execution.
    fn has_external_calls(&self) -> bool {
        false
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // Nothing here panics halfway through a change, so what a panicking thread leaves is whole.
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Something that will be over, well or not.
#[derive(Clone, Default)]
pub struct Event(Arc<Pending>);

type Callback = Box<dyn FnOnce(Result<(), Error>) + Send>;

/// A live platform stream borrowed from the PJRT caller for one call.
/// The consumer owns the stream and keeps it alive through the wait.
pub struct ExternalStream<'a>(pub(crate) &'a isize);

impl ExternalStream<'_> {
    pub fn handle(self) -> isize {
        *self.0
    }
}

/// An ordered marker at the exact point where a buffer became ready.
pub trait Producer: Send + Sync {
    fn wait_on(&self, stream: ExternalStream<'_>) -> Result<(), Error>;
}

const EVENT_PENDING: u8 = 0;
const EVENT_OK: u8 = 1;
const EVENT_ERR: u8 = 2;

#[derive(Default)]
struct Pending {
    done: AtomicU8,
    state: Mutex<State>,
    over: Condvar,
}

#[derive(Default)]
struct State {
    outcome: Option<Result<(), Error>>,
    /// Internal runtime continuations (alias fulfillment, pending copy/read, deferred execute,
    /// in-flight deregistration) drained transitively before any external user `callbacks` run.
    internal: Vec<Callback>,
    /// External caller callbacks (`Event::on_over` / `PJRT_Event_OnReady`), dispatched only after
    /// all transitive `forwarders` and `internal` continuations have published their outcomes.
    callbacks: Vec<Callback>,
    producer: Option<Arc<dyn Producer>>,
    /// Downstream events forwarded from `self`. Outcomes and late stream producers propagate
    /// iteratively to every transitive forwarder before any external `callbacks` execute.
    forwarders: Vec<Event>,
    #[cfg(test)]
    stream_waiters: usize,
}

#[derive(Default)]
struct DispatchQueues {
    /// Non-blocking internal state/error/alias/deregistration continuations.
    internal: VecDeque<(Callback, Result<(), Error>)>,
    /// Potentially blocking deferred submissions (`duplicate`, `loaded.run`) routed off `Ends` via
    /// the caller's executor on `Event::dispatch`, or drained before deliveries/user callbacks on `Event::set`.
    submit: VecDeque<Release>,
    /// Host-read deliveries (`read_then`), drained after `submit` and before `user` `on_over`
    /// callbacks on `Event::set` (or routed off `Ends` via `send` on `Event::dispatch`).
    deliver: VecDeque<Release>,
    /// External user callbacks (`Event::on_over` / `PJRT_Event_OnReady`), always dispatched last.
    user: VecDeque<Release>,
}

thread_local! {
    /// Active top-level `Event::dispatch` frame so nested `Event::set` / `Event::dispatch` calls
    /// from internal continuations publish outcomes and drain all transitive and sibling work
    /// before any external user callback executes.
    static ACTIVE_DISPATCH: RefCell<Option<DispatchQueues>> = const { RefCell::new(None) };
}

struct ClearDispatch;
impl Drop for ClearDispatch {
    fn drop(&mut self) {
        ACTIVE_DISPATCH.with(|slot| {
            *slot.borrow_mut() = None;
        });
    }
}

struct RestoreDispatch(Option<DispatchQueues>);
impl Drop for RestoreDispatch {
    fn drop(&mut self) {
        ACTIVE_DISPATCH.with(|slot| {
            *slot.borrow_mut() = self.0.take();
        });
    }
}

/// Suspends the current thread-local dispatch frame across an external callout (`then`,
/// `loaded.run`, `backend.duplicate`, or a custom-executor `Event::dispatch`) so independent
/// completions triggered inside it run their own complete frame without queuing behind the callout.
fn with_suspended_dispatch<R>(f: impl FnOnce() -> R) -> R {
    let saved = ACTIVE_DISPATCH.with(|slot| slot.borrow_mut().take());
    let _restore = RestoreDispatch(saved);
    f()
}

/// Schedules deferred submission work (`duplicate` / `loaded.run`): inside an active dispatch
/// frame, queues it in `submit` (keeping it off CUDA `Ends` and before inline user callbacks);
/// outside a dispatch frame, runs it immediately on the caller thread.
fn enqueue_submit(work: Release) {
    let mut pending = Some(work);
    ACTIVE_DISPATCH.with(|slot| {
        if let Some(queues) = slot.borrow_mut().as_mut()
            && let Some(job) = pending.take()
        {
            queues.submit.push_back(job);
        }
    });
    if let Some(job) = pending {
        job();
    }
}

/// Schedules host-read delivery work (`read_then`'s `then` callback): inside an active dispatch
/// frame, queues it in `deliver` so it stays off CUDA `Ends`, runs after sibling `submit` work,
/// and settles before external `Event::on_over` callbacks run.
fn enqueue_delivery(work: Release) {
    let mut pending = Some(work);
    ACTIVE_DISPATCH.with(|slot| {
        if let Some(queues) = slot.borrow_mut().as_mut()
            && let Some(job) = pending.take()
        {
            queues.deliver.push_back(job);
        }
    });
    if let Some(job) = pending {
        job();
    }
}

fn publish_chain(
    root: &Event,
    outcome: Result<(), Error>,
    internal_out: &mut VecDeque<(Callback, Result<(), Error>)>,
    user_out: &mut VecDeque<Release>,
) -> bool {
    let mut pending = vec![root.clone()];
    let mut root_changed = false;
    let mut first = true;
    while let Some(ev) = pending.pop() {
        let mut state = lock(&ev.0.state);
        if state.outcome.is_some() {
            first = false;
            continue;
        }
        if first {
            root_changed = true;
            first = false;
        }
        state.outcome = Some(outcome.clone());
        let done = if outcome.is_ok() { EVENT_OK } else { EVENT_ERR };
        ev.0.done.store(done, Ordering::Release);
        let producer = state.producer.take();
        let forwarders = std::mem::take(&mut state.forwarders);
        let internal = std::mem::take(&mut state.internal);
        let callbacks = std::mem::take(&mut state.callbacks);
        drop(state);
        ev.0.over.notify_all();
        drop(producer);
        for cont in internal {
            internal_out.push_back((cont, outcome.clone()));
        }
        for cb in callbacks {
            let result = outcome.clone();
            user_out.push_back(Box::new(move || cb(result)));
        }
        pending.extend(forwarders);
    }
    root_changed
}

impl Event {
    /// Until completion the producer can order a consumer stream directly,
    /// without enqueueing another marker after unrelated work.
    pub fn from_producer(producer: Arc<dyn Producer>) -> Self {
        let state = State { producer: Some(producer), ..State::default() };
        Self(Arc::new(Pending {
            done: AtomicU8::new(EVENT_PENDING),
            state: Mutex::new(state),
            over: Condvar::new(),
        }))
    }

    /// Whether the event is already known to have succeeded, without taking a lock.
    pub fn is_ok(&self) -> bool {
        self.0.done.load(Ordering::Acquire) == EVENT_OK
    }

    /// Orders `stream` after this event's completion. When a GPU stream producer marker is already
    /// attached, enqueues a non-blocking stream wait immediately; when the event is still gated on
    /// an unsatisfied host dependency (e.g. `Buffer_DonateWithControlDependency`, pending async H2D,
    /// or a deferred launch), waits until either a stream producer attaches or the event finishes
    /// and propagates any completion error.
    pub(crate) fn wait_on(&self, stream: ExternalStream<'_>) -> Result<(), Error> {
        if self.is_ok() {
            return Ok(());
        }
        let mut state = lock(&self.0.state);
        loop {
            if let Some(outcome) = &state.outcome {
                return outcome.clone();
            }
            if let Some(producer) = state.producer.clone() {
                drop(state);
                return producer.wait_on(stream);
            }
            #[cfg(test)]
            {
                state.stream_waiters += 1;
                self.0.over.notify_all();
            }
            state = self.0.over.wait(state).unwrap_or_else(PoisonError::into_inner);
            #[cfg(test)]
            {
                state.stream_waiters -= 1;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn wait_until_stream_waiter_blocked(&self) {
        let mut state = lock(&self.0.state);
        while state.stream_waiters == 0 && state.outcome.is_none() && state.producer.is_none() {
            state = self.0.over.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        assert!(state.stream_waiters > 0, "expected a stream waiter blocked inside Event::wait_on");
    }

    /// Attaches `producer` to `self` (if still pending without one) and propagates it iteratively
    /// to every transitive forwarder, waking `wait_on` callers immediately.
    fn set_producer(&self, producer: Arc<dyn Producer>) {
        let mut pending = vec![self.clone()];
        while let Some(ev) = pending.pop() {
            let mut state = lock(&ev.0.state);
            if state.outcome.is_some() || state.producer.is_some() {
                continue;
            }
            state.producer = Some(Arc::clone(&producer));
            let forwarders = state.forwarders.clone();
            drop(state);
            ev.0.over.notify_all();
            pending.extend(forwarders);
        }
    }

    /// Forwards `source`'s stream producer (immediately if attached, or when it later attaches)
    /// and completion outcome to `self` before any external `source` callbacks run.
    fn forward_from(&self, source: &Self) {
        enum ForwardInit {
            Done(Result<(), Error>),
            Producer(Arc<dyn Producer>),
            Pending,
        }
        let init = {
            let mut src = lock(&source.0.state);
            if let Some(outcome) = src.outcome.clone() {
                ForwardInit::Done(outcome)
            } else {
                src.forwarders.push(self.clone());
                match src.producer.clone() {
                    Some(producer) => ForwardInit::Producer(producer),
                    None => ForwardInit::Pending,
                }
            }
        };
        match init {
            ForwardInit::Done(outcome) => {
                self.set(outcome);
            }
            ForwardInit::Producer(producer) => {
                self.set_producer(producer);
            }
            ForwardInit::Pending => {}
        }
    }

    /// Creates a cancellable wrapper event preserving any stream producer so `Device_PoisonExecution`
    /// can fail an in-flight launch's outputs while `wait_on(stream)` keeps direct stream ordering.
    fn wrap_for_poison(&self) -> Self {
        if self.outcome().is_some() {
            return self.clone();
        }
        let wrapped = Self::default();
        wrapped.forward_from(self);
        wrapped
    }

    /// One that is over already.
    pub fn over(outcome: Result<(), Error>) -> Self {
        let done = if outcome.is_ok() { EVENT_OK } else { EVENT_ERR };
        let state = State { outcome: Some(outcome), ..State::default() };
        Self(Arc::new(Pending {
            done: AtomicU8::new(done),
            state: Mutex::new(state),
            over: Condvar::new(),
        }))
    }

    /// Ends it and calls everyone who asked to be. Whether it was not over before.
    pub fn set(&self, outcome: Result<(), Error>) -> bool {
        self.dispatch_inner(outcome, |call| call(), true)
    }

    /// Notify waiters, publish forwarded outcomes transitively, and drain non-blocking internal
    /// continuations before handing deferred submissions and external user callbacks to `send`.
    pub fn dispatch(&self, outcome: Result<(), Error>, send: impl FnMut(Release)) -> bool {
        // Suspend any outer inline dispatch frame so a custom `send` executor is always honored.
        with_suspended_dispatch(|| self.dispatch_inner(outcome, send, false))
    }

    fn dispatch_inner(
        &self,
        outcome: Result<(), Error>,
        mut send: impl FnMut(Release),
        inline_submit: bool,
    ) -> bool {
        let mut local_internal = VecDeque::new();
        let mut local_user = VecDeque::new();
        let root_changed = publish_chain(self, outcome, &mut local_internal, &mut local_user);

        let nested = ACTIVE_DISPATCH.with(|slot| {
            if let Some(queues) = slot.borrow_mut().as_mut() {
                queues.internal.extend(local_internal);
                queues.user.extend(local_user);
                true
            } else {
                *slot.borrow_mut() = Some(DispatchQueues {
                    internal: local_internal,
                    submit: VecDeque::new(),
                    deliver: VecDeque::new(),
                    user: local_user,
                });
                false
            }
        });
        if nested {
            return root_changed;
        }
        let guard = ClearDispatch;
        loop {
            let next = ACTIVE_DISPATCH.with(|slot| {
                let mut borrow = slot.borrow_mut();
                let q = borrow.as_mut()?;
                if let Some((cont, res)) = q.internal.pop_front() {
                    Some(Box::new(move || cont(res)) as Release)
                } else if inline_submit {
                    q.submit.pop_front().or_else(|| q.deliver.pop_front())
                } else {
                    None
                }
            });
            let Some(step) = next else {
                break;
            };
            step();
        }
        let (submit_work, deliver_work, user_callbacks) = ACTIVE_DISPATCH.with(|slot| {
            slot.borrow_mut()
                .as_mut()
                .map(|q| {
                    (
                        std::mem::take(&mut q.submit),
                        std::mem::take(&mut q.deliver),
                        std::mem::take(&mut q.user),
                    )
                })
                .unwrap_or_default()
        });
        // Clear the thread-local frame before dispatching through `send` so any re-entrant
        // `Event::set` / `Device_PoisonExecution` starts its own clean frame and nothing
        // potentially blocking runs on a completion-polling thread like CUDA `Ends`.
        drop(guard);
        for work in submit_work {
            send(work);
        }
        for work in deliver_work {
            send(work);
        }
        for callback in user_callbacks {
            send(callback);
        }
        root_changed
    }

    /// Registers an internal runtime continuation drained iteratively before any external
    /// `on_over` callback runs.
    fn on_internal(&self, callback: impl FnOnce(Result<(), Error>) + Send + 'static) {
        let outcome = if self.is_ok() {
            Ok(())
        } else {
            let mut state = lock(&self.0.state);
            match state.outcome.clone() {
                Some(outcome) => outcome,
                None => {
                    state.internal.push(Box::new(callback));
                    return;
                }
            }
        };
        let mut pending: Option<Callback> = Some(Box::new(callback));
        ACTIVE_DISPATCH.with(|slot| {
            if let Some(queues) = slot.borrow_mut().as_mut()
                && let Some(cb) = pending.take()
            {
                queues.internal.push_back((cb, outcome.clone()));
            }
        });
        if let Some(cb) = pending {
            cb(outcome);
        }
    }

    /// How it ended, if it did.
    pub fn outcome(&self) -> Option<Result<(), Error>> {
        if self.is_ok() {
            return Some(Ok(()));
        }
        lock(&self.0.state).outcome.clone()
    }

    pub fn wait(&self) -> Result<(), Error> {
        if self.is_ok() {
            return Ok(());
        }
        let mut state = lock(&self.0.state);
        loop {
            if let Some(outcome) = &state.outcome {
                return outcome.clone();
            }
            state = self.0.over.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Calls `callback` when it is over, or now.
    pub fn on_over(&self, callback: impl FnOnce(Result<(), Error>) + Send + 'static) {
        if self.is_ok() {
            callback(Ok(()));
            return;
        }
        let mut state = lock(&self.0.state);
        match state.outcome.clone() {
            Some(outcome) => {
                drop(state);
                callback(outcome);
            }
            None => state.callbacks.push(Box::new(callback)),
        }
    }
}

static NEXT_LAUNCH_SEQ: AtomicU64 = AtomicU64::new(1);

struct InFlightLaunch {
    seq: u64,
    launch_id: i32,
    done: Event,
}

type DeviceLaunches = Arc<Mutex<HashMap<i64, VecDeque<InFlightLaunch>>>>;

/// A backend and what frontends do with it.
pub struct Client {
    backend: Arc<dyn Backend>,
    cluster: Option<Cluster>,
    launches: DeviceLaunches,
}

/// Whether both are one backend, and so what each made can be used with the other.
fn same(one: &Arc<dyn Backend>, other: &Arc<dyn Backend>) -> bool {
    std::ptr::addr_eq(Arc::as_ptr(one), Arc::as_ptr(other))
}

impl Client {
    pub fn new(backend: Box<dyn Backend>) -> Self {
        Self { backend: backend.into(), cluster: None, launches: Arc::default() }
    }

    /// Join several backends, borrowing the store only during startup.
    pub fn join(mut backend: Box<dyn Backend>, process: i32, count: i32, partition: Option<i32>, store: &dyn Store) -> Result<Self, Error> {
        let nodes = Processes { process, count, partition };
        nodes.check()?;
        if count == 1 { return Ok(Self::standalone(backend, partition)); }
        let cluster = Cluster::connect(backend.target_mut(), nodes, store)?;
        Ok(Self { backend: backend.into(), cluster: Some(cluster), launches: Arc::default() })
    }

    /// Poisons the earliest unfinished execution on `device` with `launch_id`, failing its output
    /// buffers and completion event with `error`. Claims entries under the queue lock and notifies
    /// callbacks strictly outside the lock so re-entrant `Event::on_over` callbacks never deadlock.
    pub fn poison_execution(&self, device: i64, launch_id: i32, error: Error) -> bool {
        loop {
            let candidate = {
                let mut by_dev = lock(&self.launches);
                let Some(queue) = by_dev.get_mut(&device) else {
                    return false;
                };
                queue.retain(|entry| entry.done.outcome().is_none());
                let Some(pos) = queue.iter().position(|entry| entry.launch_id == launch_id) else {
                    return false;
                };
                queue.remove(pos)
            };
            let Some(entry) = candidate else {
                return false;
            };
            if entry.done.set(Err(error.clone())) {
                return true;
            }
        }
    }

    pub fn backend(&self) -> &dyn Backend {
        &*self.backend
    }

    pub(crate) fn update_process(&self, process: i32, incarnation: Option<u64>) {
        if let Some(cluster) = &self.cluster { cluster.update(process, incarnation); }
    }

    pub(crate) fn standalone(mut backend: Box<dyn Backend>, partition: Option<i32>) -> Self {
        let target = backend.target_mut();
        target.topology.standalone(target.devices.len(), partition);
        Self::new(backend)
    }

    pub fn devices(&self) -> &[i64] {
        &self.backend.target().devices
    }

    /// Compiles a module, in MLIR bytecode or generic text, with a serialized `CompileOptionsProto`.
    pub fn compile(&self, code: &[u8], options: &[u8]) -> Result<Executable, Error> {
        let (compiled, devices) = compile_assigned(self.backend.target(), code, options)?;
        self.load(Arc::new(compiled), (code.to_vec(), options.to_vec()), devices)
    }

    /// The executable that `bytes`, which [`Executable::serialize`] made, are, with nothing compiled: on the devices it
    /// was compiled for, or on those that `options`, a serialized `CompileOptionsProto`, name. Bytes that another build of
    /// this plugin made, or that are for another kind of device, are refused.
    pub fn deserialize(&self, bytes: &[u8], options: Option<&[u8]>) -> Result<Executable, Error> {
        let (compiled, made) = serial::read(bytes, self.backend.target().device.as_ref())?;
        self.load_compiled(Arc::new(compiled), made.code, made.options, made.devices, options)
    }

    /// Loads an already-compiled [`Executable`] (e.g. from offline [`Executable::compile_offline`])
    /// onto this client, reusing its compiled plan when target, memory budget, and options match.
    pub fn load_executable(&self, executable: &Executable, options: Option<&[u8]>) -> Result<Executable, Error> {
        if !serial::compatible_target(executable.target_device.as_ref(), self.backend.target().device.as_ref()) {
            return Err(Error::invalid(format!(
                "the executable was compiled for {:?}, and this plugin's devices are {:?}",
                executable.target_device,
                self.backend.target().device,
            )));
        }
        self.load_compiled(
            Arc::clone(&executable.compiled),
            executable.code.clone(),
            executable.options.clone(),
            executable.devices.clone(),
            options,
        )
    }

    fn load_compiled(
        &self,
        mut compiled: Arc<Compiled>,
        made_code: Vec<u8>,
        made_options: Vec<u8>,
        made_devices: Vec<i64>,
        options: Option<&[u8]>,
    ) -> Result<Executable, Error> {
        let given = options.map_or_else(|| made_options.clone(), <[u8]>::to_vec);
        let (asked, own) = (Options::read(&given)?, Options::read(&made_options)?);
        // On the devices asked for, else those it was compiled for, however it comes to be compiled.
        let devices = if asked.devices.is_empty() { made_devices } else { asked.devices.clone() };
        let devices = self.devices_for(asked.devices_count()?, &devices)?;
        // Compiled under other options, or where its devices had more memory than the assigned devices have: compiled
        // again as it would be here.
        let alike = (
            asked.replicas,
            asked.partitions,
            &asked.inputs,
            &asked.outputs,
            asked.deterministic,
            &asked.argument_layouts,
            &asked.result_layouts,
            asked.tupled_arguments,
        ) == (
            own.replicas,
            own.partitions,
            &own.inputs,
            &own.outputs,
            own.deterministic,
            &own.argument_layouts,
            &own.result_layouts,
            own.tupled_arguments,
        );
        let target = self.backend.target();
        let (limit, _) = target.memory_for(&devices);
        let fits = limit.is_none_or(|most| compiled.bytes() <= most);
        if !fits || !alike || compiled.sku != target.sku() || !target.same_routes(&compiled.steps, &devices, &compiled.program.links) {
            let options = Options { devices: devices.clone(), ..asked };
            let recompiled = compile(Program::read(&made_code)?, &options, self.backend.target())?;
            return self.load(Arc::new(recompiled), (made_code, given), devices);
        }
        fit(&compiled.program, &asked)?;
        if self.cluster.is_some() {
            // The binary may have come from another device order, or
            // even a topology with other links that it never used.
            let options = Options { devices: devices.clone(), ..asked };
            let digest = crate::fingerprint::fingerprint(&Program::read(&made_code)?, &options, target);
            let fp = rime_canon::framing::to_hex(&digest);
            if compiled.fingerprint != fp {
                Arc::make_mut(&mut compiled).fingerprint = fp;
            }
        }
        self.load(compiled, (made_code, given), devices)
    }

    /// The devices that a program for `count` runs on: those `asked` for, or the first `count`.
    fn devices_for(&self, count: u32, asked: &[i64]) -> Result<Vec<i64>, Error> {
        devices_for_list(self.devices(), count, asked)
    }

    /// `compiled`, made of `code` under `options`, ready to run on `devices`.
    fn load(&self, compiled: Arc<Compiled>, (code, options): (Vec<u8>, Vec<u8>), devices: Vec<i64>) -> Result<Executable, Error> {
        let participating = self
            .cluster
            .as_ref()
            .filter(|_| compiled.communicates() || !compiled.program.dynamic_inputs.is_empty());
        let team = Team::new(&devices, &self.backend.target().topology, participating, &compiled.fingerprint)?;
        let local = team.local_devices().collect();
        let loaded = self.backend.load(Arc::clone(&compiled), team.clone())?;
        let backend = Arc::clone(&self.backend);
        let target_device = backend.target().device;
        let live_plan = crate::plan::RegisteredPlan::register(Arc::clone(&compiled));
        Ok(Executable {
            backend: Some(backend),
            launches: Some(Arc::clone(&self.launches)),
            target_device,
            compiled,
            devices,
            local,
            team,
            code,
            options,
            loaded: Mutex::new(Some(loaded)),
            live_plan,
        })
    }

    /// A tensor in `device`'s memory `space` with these elements, in row-major order.
    pub fn buffer(&self, device: i64, space: Space, shape: Shape, bytes: &[u8]) -> Result<Buffer, Error> {
        Buffer::holding(&self.backend, (device, space), shape, bytes)
    }

    /// A tensor in `device`'s memory `space` stored with dense `minor_to_major` layout (`None` = row-major),
    /// where `bytes` are already ordered in that physical layout.
    pub fn buffer_with_layout(
        &self,
        device: i64,
        space: Space,
        shape: Shape,
        minor_to_major: Option<Vec<usize>>,
        bytes: &[u8],
    ) -> Result<Buffer, Error> {
        let layout = crate::options::normalize_layout(minor_to_major.as_deref(), shape.dims.len())?;
        Ok(Buffer::holding(&self.backend, (device, space), shape, bytes)?.with_layout(layout))
    }

    /// A padded bounded-dynamic tensor in `device`'s memory `space` with backing storage `shape`,
    /// logical `unpadded_dims` (`unpadded_dims[d] <= shape.dims[d]`), and `dynamic_dim_indices`.
    pub fn buffer_with_dynamic_dims(
        &self,
        device: i64,
        space: Space,
        shape: Shape,
        unpadded_dims: Vec<u64>,
        dynamic_dim_indices: Vec<usize>,
        bytes: &[u8],
    ) -> Result<Buffer, Error> {
        if unpadded_dims.len() != shape.dims.len() {
            return Err(Error::invalid(format!(
                "unpadded_dims rank {} does not match shape rank {}",
                unpadded_dims.len(),
                shape.dims.len()
            )));
        }
        for (d, (&u, &b)) in unpadded_dims.iter().zip(&shape.dims).enumerate() {
            if u > b {
                return Err(Error::invalid(format!(
                    "unpadded dim {d} ({u}) exceeds padded bound ({b})"
                )));
            }
        }
        for &d in &dynamic_dim_indices {
            if d >= shape.dims.len() {
                return Err(Error::invalid(format!(
                    "dynamic dim index {d} out of range for rank {}",
                    shape.dims.len()
                )));
            }
        }
        let buf = Buffer::holding(&self.backend, (device, space), shape, bytes)?;
        Ok(buf.with_dynamic_dims(unpadded_dims, dynamic_dim_indices))
    }

    /// An uninitialized tensor of `shape` in `device`'s memory `space`.
    pub fn uninitialized(&self, device: i64, space: Space, shape: Shape) -> Result<Buffer, Error> {
        self.uninitialized_with_layout(device, space, shape, None)
    }

    pub fn uninitialized_with_layout(
        &self,
        device: i64,
        space: Space,
        shape: Shape,
        minor_to_major: Option<Vec<usize>>,
    ) -> Result<Buffer, Error> {
        let layout = crate::options::normalize_layout(minor_to_major.as_deref(), shape.dims.len())?;
        let memory = self.backend.allocate(device, space, shape.bytes())?;
        Ok(Buffer::new(&self.backend, shape, (device, space), memory, Event::over(Ok(()))).with_layout(layout))
    }

    /// A tensor in `device`'s memory `space` carrying a failed readiness future without allocating memory.
    pub fn error_buffer(&self, device: i64, space: Space, shape: Shape, error: Error) -> Buffer {
        Buffer::error(&self.backend, shape, (device, space), error)
    }

    pub fn error_buffer_with_layout(
        &self,
        device: i64,
        space: Space,
        shape: Shape,
        minor_to_major: Option<Vec<usize>>,
        error: Error,
    ) -> Result<Buffer, Error> {
        let layout = crate::options::normalize_layout(minor_to_major.as_deref(), shape.dims.len())?;
        Ok(Buffer::error(&self.backend, shape, (device, space), error).with_layout(layout))
    }

    /// Creates a placeholder alias buffer fulfilled asynchronously via the returned [`AliasFulfill`].
    pub fn create_alias_buffer(&self, device: i64, space: Space, shape: Shape) -> (Buffer, AliasFulfill) {
        Buffer::alias_with_layout(&self.backend, shape, (device, space), None)
    }

    pub fn create_alias_buffer_with_layout(
        &self,
        device: i64,
        space: Space,
        shape: Shape,
        minor_to_major: Option<Vec<usize>>,
    ) -> Result<(Buffer, AliasFulfill), Error> {
        let layout = crate::options::normalize_layout(minor_to_major.as_deref(), shape.dims.len())?;
        Ok(Buffer::alias_with_layout(&self.backend, shape, (device, space), layout))
    }

    /// Creates a streaming async host-to-device transfer manager for `shapes` on `(device, space)`.
    pub fn create_async_h2d_manager(&self, device: i64, space: Space, shapes: Vec<Shape>) -> AsyncH2DManager {
        let entries = shapes.into_iter().map(|shape| (shape, None)).collect();
        self.create_async_h2d_manager_with_layouts(device, space, entries)
            .expect("canonical layouts are always valid")
    }

    pub fn create_async_h2d_manager_with_layouts(
        &self,
        device: i64,
        space: Space,
        shapes: Vec<(Shape, Option<Vec<usize>>)>,
    ) -> Result<AsyncH2DManager, Error> {
        let mut slots = Vec::with_capacity(shapes.len());
        for (shape, minor_to_major) in shapes {
            let layout = crate::options::normalize_layout(minor_to_major.as_deref(), shape.dims.len())?;
            let (buffer, fulfill) = Buffer::alias_with_layout(&self.backend, shape.clone(), (device, space), layout.clone());
            slots.push(Mutex::new(TransferSlot {
                shape,
                minor_to_major: layout,
                staging: None,
                buffer: Some(buffer),
                fulfill: Some(fulfill),
            }));
        }
        Ok(AsyncH2DManager { backend: Arc::clone(&self.backend), device, space, slots, metadata: Mutex::default() })
    }

    /// A tensor of `shape` in `device`'s memory `space` from `address` on, by rows, which another owns: see
    /// [`Backend::view`].
    pub fn view(
        &self,
        (device, space): (i64, Space),
        shape: Shape,
        address: u64,
        (release, stream): (Release, Option<u64>),
    ) -> Result<Buffer, Error> {
        self.view_with_layout((device, space), shape, None, address, (release, stream))
    }

    pub fn view_with_layout(
        &self,
        (device, space): (i64, Space),
        shape: Shape,
        minor_to_major: Option<Vec<usize>>,
        address: u64,
        (release, stream): (Release, Option<u64>),
    ) -> Result<Buffer, Error> {
        let layout = crate::options::normalize_layout(minor_to_major.as_deref(), shape.dims.len())?;
        let (memory, ready) = self.backend.view((device, space), (address, shape.bytes()), release, stream)?;
        Ok(Buffer::new(&self.backend, shape, (device, space), memory, ready).with_layout(layout))
    }
}

/// Shared ownership state attached directly to a live [`Memory`] allocation so source buffers,
/// fulfilled aliases, sister aliases, bitcasts, and pending reads/copies all observe the exact
/// same live-owner and external-reference counts symmetrically.
struct SharedMemory {
    memory: Arc<dyn Memory>,
    holds: Mutex<StorageHolds>,
}

struct StorageHolds {
    /// Active [`SharedHandle`]s referencing this storage (live buffers, aliases, pending reads/copies).
    /// Donation runs in-place only when `owners == 1 && external == 0`.
    owners: usize,
    /// Active external references held via [`Buffer::hold`]; precludes in-place donation and bitcast.
    external: usize,
}

/// RAII handle to a [`SharedMemory`] allocation; cloning increments `owners`, dropping decrements it.
struct SharedHandle(Arc<SharedMemory>);

impl SharedHandle {
    fn new(memory: Arc<dyn Memory>) -> Self {
        Self(Arc::new(SharedMemory { memory, holds: Mutex::new(StorageHolds { owners: 1, external: 0 }) }))
    }

    fn memory(&self) -> &Arc<dyn Memory> {
        &self.0.memory
    }

    /// Returns `Ok(true)` if this handle is the sole owner with zero external references (eligible
    /// for zero-copy in-place donation), `Ok(false)` if shared (requiring copy-on-write), or `Err`
    /// if an outside reference is held via [`Buffer::hold`].
    fn can_donate_in_place(&self, what: &str) -> Result<bool, Error> {
        let holds = lock(&self.0.holds);
        if holds.external != 0 {
            return Err(Error::invalid(format!("{what} while something outside holds its memory")));
        }
        Ok(holds.owners == 1)
    }

    fn require_no_external(&self, what: &str) -> Result<(), Error> {
        if lock(&self.0.holds).external != 0 {
            return Err(Error::invalid(format!("{what} while something outside holds its memory")));
        }
        Ok(())
    }

    fn pin_external(&self) -> ExternalHold {
        let shared = self.clone();
        lock(&shared.0.holds).external += 1;
        ExternalHold(shared)
    }
}

impl Clone for SharedHandle {
    fn clone(&self) -> Self {
        lock(&self.0.holds).owners += 1;
        Self(Arc::clone(&self.0))
    }
}

impl Drop for SharedHandle {
    fn drop(&mut self) {
        lock(&self.0.holds).owners -= 1;
    }
}

/// RAII guard for one [`Buffer::hold`] reference; survives `Buffer::delete()` until `Buffer::let_go()`.
struct ExternalHold(SharedHandle);

impl Drop for ExternalHold {
    fn drop(&mut self) {
        lock(&self.0.0.holds).external -= 1;
    }
}

/// Serializes alias-to-alias parent linking so transitive cycles (`A <- B <- A`) are rejected
/// atomically even under concurrent fulfillment.
static ALIAS_LINKS: Mutex<()> = Mutex::new(());

#[derive(Default)]
struct AliasState {
    resolved: Option<Result<SharedHandle, Error>>,
    parent: Option<Arc<AliasSlot>>,
    /// True when this alias inherits an external host-side control dependency from its source.
    host_gated: bool,
    /// Number of live [`AliasRef`]s (buffer handles, pending reads/copies, deferred runs) pointing
    /// to this slot. Donation of an alias runs in-place only when `handles == 1` and its resolved
    /// storage also has `owners == 1`.
    handles: usize,
}

struct AliasSlot {
    state: Mutex<AliasState>,
    ready: Event,
}

impl AliasSlot {
    fn with_ready(ready: Event) -> Self {
        Self { state: Mutex::default(), ready }
    }

    /// Records `err` without notifying `self.ready` (used when one shared completion event
    /// notifies all outputs and the device event together).
    fn record_error(&self, err: Error) {
        let mut state = lock(&self.state);
        state.parent = None;
        if state.resolved.is_none() {
            state.resolved = Some(Err(err));
        }
    }

    fn set_error(&self, err: Error) {
        self.record_error(err.clone());
        self.ready.set(Err(err));
    }

    fn set_live(&self, shared: SharedHandle, source_ready: Event, host_gated: bool) {
        let mut state = lock(&self.state);
        state.parent = None;
        state.host_gated |= host_gated;
        if state.resolved.is_none() {
            state.resolved = Some(Ok(shared));
            drop(state);
            self.ready.forward_from(&source_ready);
        }
    }

    /// Records `shared` for an alias whose `self.ready` event is completed externally by its
    /// enclosing execution. Drops `shared` immediately if `self.ready` already failed.
    fn bind_shared_live(&self, shared: SharedHandle) {
        let failed = self.ready.outcome().and_then(Result::err);
        let mut state = lock(&self.state);
        state.parent = None;
        if state.resolved.is_none() {
            state.resolved = Some(match failed {
                Some(err) => Err(err),
                None => Ok(shared),
            });
        }
    }

    /// Atomically snapshots `(is_resolved, host_gated)` under one guard so concurrent `set_live`
    /// cannot expose a host-gated alias as fast-path ready.
    fn gate_snapshot(&self) -> (bool, bool) {
        let state = lock(&self.state);
        (state.resolved.is_some(), state.host_gated)
    }

    fn resolved(&self) -> Result<SharedHandle, Error> {
        if let Some(Err(err)) = self.ready.outcome() {
            return Err(err);
        }
        match lock(&self.state).resolved.as_ref() {
            Some(Ok(shared)) => Ok(shared.clone()),
            Some(Err(err)) => Err(err.clone()),
            None => Err(Error::precondition("alias buffer has not been fulfilled yet")),
        }
    }

    /// Checks whether a sole [`AliasRef`] holding this slot can donate its resolved storage
    /// in-place (`handles == 1` and `owners == 1 && external == 0`).
    fn can_donate_in_place(&self, what: &str) -> Result<bool, Error> {
        if let Some(Err(err)) = self.ready.outcome() {
            return Err(err);
        }
        let state = lock(&self.state);
        let handles = state.handles;
        let shared = match state.resolved.as_ref() {
            Some(Ok(shared)) => shared,
            Some(Err(err)) => return Err(err.clone()),
            None => return Err(Error::precondition("alias buffer has not been fulfilled yet")),
        };
        let holds = lock(&shared.0.holds);
        if holds.external != 0 {
            return Err(Error::invalid(format!("{what} while something outside holds its memory")));
        }
        Ok(handles == 1 && holds.owners == 1)
    }

    fn require_no_external(&self, what: &str) -> Result<(), Error> {
        let state = lock(&self.state);
        if let Some(Ok(shared)) = state.resolved.as_ref() {
            shared.require_no_external(what)?;
        }
        Ok(())
    }
}

/// RAII handle to an [`AliasSlot`]; tracks live references (`handles`) so donating an alias while
/// a pending read or `CopyRawFuture` references the same slot triggers copy-on-write.
struct AliasRef(Arc<AliasSlot>);

impl AliasRef {
    fn new(slot: Arc<AliasSlot>) -> Self {
        lock(&slot.state).handles += 1;
        Self(slot)
    }

    fn slot(&self) -> &Arc<AliasSlot> {
        &self.0
    }
}

impl Clone for AliasRef {
    fn clone(&self) -> Self {
        lock(&self.0.state).handles += 1;
        Self(Arc::clone(&self.0))
    }
}

impl Drop for AliasRef {
    fn drop(&mut self) {
        lock(&self.0.state).handles -= 1;
    }
}

#[derive(Clone)]
enum Backing {
    Live(SharedHandle),
    Error(Error),
    Alias(AliasRef),
}

enum Gate {
    Ready,
    Pending(Event),
    Error(Error),
}

impl Backing {
    /// Atomically classifies whether operations on `(self, ready, host_gated)` can take the
    /// synchronous fast path or must wait on a host-side readiness gate.
    fn gate(&self, ready: &Event, host_gated: bool) -> Gate {
        match self {
            Self::Error(err) => Gate::Error(err.clone()),
            Self::Alias(alias) => {
                let slot = alias.slot();
                let (resolved, slot_gated) = slot.gate_snapshot();
                let gated = host_gated || slot_gated;
                let gate_event = if host_gated { ready } else { &slot.ready };
                if !resolved || (gated && !gate_event.is_ok()) {
                    match gate_event.outcome() {
                        Some(Err(err)) => Gate::Error(err),
                        Some(Ok(())) => match slot.resolved() {
                            Ok(_) => Gate::Ready,
                            Err(err) => Gate::Error(err),
                        },
                        None => Gate::Pending(gate_event.clone()),
                    }
                } else {
                    match slot.resolved() {
                        Ok(_) => Gate::Ready,
                        Err(err) => Gate::Error(err),
                    }
                }
            }
            Self::Live(_) if host_gated && !ready.is_ok() => match ready.outcome() {
                Some(Err(err)) => Gate::Error(err),
                Some(Ok(())) => Gate::Ready,
                None => Gate::Pending(ready.clone()),
            },
            Self::Live(_) => Gate::Ready,
        }
    }

    fn require_no_external(&self, what: &str) -> Result<(), Error> {
        match self {
            Self::Live(shared) => shared.require_no_external(what),
            Self::Alias(alias) => alias.slot().require_no_external(what),
            Self::Error(_) => Ok(()),
        }
    }

    fn can_donate_in_place(&self, what: &str) -> Result<bool, Error> {
        match self {
            Self::Live(shared) => shared.can_donate_in_place(what),
            Self::Alias(alias) => alias.slot().can_donate_in_place(what),
            Self::Error(err) => Err(err.clone()),
        }
    }

    fn resolved_handle(&self) -> Result<SharedHandle, Error> {
        match self {
            Self::Live(shared) => Ok(shared.clone()),
            Self::Error(err) => Err(err.clone()),
            Self::Alias(alias) => alias.slot().resolved(),
        }
    }
}

/// One-shot callback handle fulfilling an alias [`Buffer`] with a live buffer or error.
pub struct AliasFulfill {
    slot: Arc<AliasSlot>,
    backend: Arc<dyn Backend>,
    shape: Shape,
    minor_to_major: Option<Vec<usize>>,
    device: i64,
    space: Space,
    done: bool,
}

impl AliasFulfill {
    pub fn fulfill_buffer(mut self, source: &Buffer) -> Result<(), Error> {
        self.done = true;
        if !same(&source.backend, &self.backend) {
            let err = Error::invalid("alias fulfillment buffer belongs to another client");
            self.slot.set_error(err.clone());
            return Err(err);
        }
        if source.device != self.device
            || source.space != self.space
            || source.shape != self.shape
            || source.minor_to_major != self.minor_to_major
        {
            let err = Error::invalid(format!(
                "alias fulfillment buffer ({:?} layout {:?} on device {} {}) does not match alias ({:?} layout {:?} on device {} {})",
                source.shape, source.minor_to_major, source.device, source.space.name(),
                self.shape, self.minor_to_major, self.device, self.space.name(),
            ));
            self.slot.set_error(err.clone());
            return Err(err);
        }
        let guard = source.memory.read().unwrap_or_else(PoisonError::into_inner);
        let Some(backing) = guard.as_ref().cloned() else {
            let err = deleted();
            self.slot.set_error(err.clone());
            return Err(err);
        };
        let source_ready = source.ready.clone();
        let source_gated = source.host_gated;
        drop(guard);
        match backing {
            Backing::Live(shared) => self.slot.set_live(shared, source_ready, source_gated),
            Backing::Error(err) => self.slot.set_error(err),
            Backing::Alias(other_ref) => {
                // Detect direct and transitive cycles (`A <- B <- A`) atomically under `ALIAS_LINKS`.
                let (cyclic, other_gated) = {
                    let _link_guard = lock(&ALIAS_LINKS);
                    let mut cur = Some(Arc::clone(other_ref.slot()));
                    let mut found_cycle = false;
                    while let Some(node) = cur {
                        if Arc::ptr_eq(&node, &self.slot) {
                            found_cycle = true;
                            break;
                        }
                        cur = lock(&node.state).parent.clone();
                    }
                    let (other_resolved, other_slot_gated) = other_ref.slot().gate_snapshot();
                    let other_gated = source_gated || other_slot_gated;
                    if !found_cycle {
                        let mut st = lock(&self.slot.state);
                        st.host_gated |= other_gated;
                        if !other_resolved {
                            st.parent = Some(Arc::clone(other_ref.slot()));
                        }
                    }
                    (found_cycle, other_gated)
                };
                if cyclic {
                    let err = Error::invalid("cyclic alias buffer fulfillment");
                    self.slot.set_error(err.clone());
                    return Err(err);
                }
                // Move the counted `AliasRef` into the callback so `other`'s handle count stays
                // >= 2 until this chained fulfillment completes, preventing racy in-place donation.
                let target = Arc::clone(&self.slot);
                source_ready.on_internal(move |res| {
                    match res {
                        Ok(()) => match other_ref.slot().resolved() {
                            Ok(shared) => target.set_live(shared, Event::over(Ok(())), other_gated),
                            Err(err) => target.set_error(err),
                        },
                        Err(err) => target.set_error(err),
                    }
                    drop(other_ref);
                });
            }
        }
        Ok(())
    }

    pub fn fulfill_error(mut self, error: Error) {
        self.done = true;
        self.slot.set_error(error);
    }

    fn record_shared_error(mut self, error: Error) {
        self.done = true;
        self.slot.record_error(error);
    }

    fn fulfill_raw(mut self, memory: Arc<dyn Memory>, ready: Event) {
        self.done = true;
        self.slot.set_live(SharedHandle::new(memory), ready, false);
    }

    fn bind_shared_live(mut self, memory: Arc<dyn Memory>) {
        self.done = true;
        self.slot.bind_shared_live(SharedHandle::new(memory));
    }
}

impl Drop for AliasFulfill {
    fn drop(&mut self) {
        if !self.done {
            self.slot.set_error(Error::with_code(
                Code::Cancelled,
                "alias buffer callback dropped before fulfillment",
            ));
        }
    }
}

/// One-shot callback handle completing a [`Buffer::donate_with_control_dependency`] transfer.
pub struct ControlDependency {
    source_ready: Event,
    out_ready: Event,
    done: bool,
}

impl ControlDependency {
    pub fn complete(mut self, outcome: Result<(), Error>) {
        self.done = true;
        match outcome {
            Ok(()) => self.out_ready.forward_from(&self.source_ready),
            Err(err) => {
                self.out_ready.set(Err(err));
            }
        }
    }
}

impl Drop for ControlDependency {
    fn drop(&mut self) {
        if !self.done {
            self.out_ready.set(Err(Error::with_code(
                Code::Cancelled,
                "control dependency callback dropped before completion",
            )));
        }
    }
}

/// One-shot callback handle completing a [`Buffer::copy_raw_future`] host copy once `dst` is ready.
pub struct CopyRawFuture {
    backing: Backing,
    ready: Event,
    host_gated: bool,
    at: usize,
    len: usize,
    done: Event,
    finished: bool,
}

impl CopyRawFuture {
    pub fn transfer_size(&self) -> usize {
        self.len
    }

    pub fn complete(mut self, result: Result<Then, Error>) {
        self.finished = true;
        match result {
            Err(err) => {
                self.done.set(Err(err));
            }
            Ok(then) => {
                let backing = self.backing.clone();
                let ev = match start_backing_read(backing, self.ready.clone(), self.host_gated, self.at, self.len, then) {
                    Ok(ev) => ev,
                    Err(err) => Event::over(Err(err)),
                };
                self.done.forward_from(&ev);
            }
        }
    }
}

impl Drop for CopyRawFuture {
    fn drop(&mut self) {
        if !self.finished {
            self.done.set(Err(Error::with_code(
                Code::Cancelled,
                "raw host copy future dropped before completion",
            )));
        }
    }
}

/// Typed value retained from `PJRT_AsyncHostToDeviceTransferManager_AddMetadata`.
#[derive(Clone, Debug, PartialEq)]
pub enum MetadataValue {
    Bytes(Vec<u8>),
    Integer(i64),
    Integers(Vec<i64>),
    Float(f32),
    Bool(bool),
}

struct TransferSlot {
    shape: Shape,
    minor_to_major: Option<Vec<usize>>,
    staging: Option<Vec<u8>>,
    buffer: Option<Buffer>,
    fulfill: Option<AliasFulfill>,
}

/// Streaming host-to-device transfer manager backing `PJRT_AsyncHostToDeviceTransferManager`.
pub struct AsyncH2DManager {
    backend: Arc<dyn Backend>,
    device: i64,
    space: Space,
    slots: Vec<Mutex<TransferSlot>>,
    metadata: Mutex<Vec<(String, MetadataValue)>>,
}

impl AsyncH2DManager {
    pub fn buffer_count(&self) -> usize {
        self.slots.len()
    }

    pub fn add_metadata(&self, entries: Vec<(String, MetadataValue)>) {
        lock(&self.metadata).extend(entries);
    }

    #[cfg(test)]
    pub(crate) fn metadata(&self) -> Vec<(String, MetadataValue)> {
        lock(&self.metadata).clone()
    }

    fn slot(&self, index: usize) -> Result<&Mutex<TransferSlot>, Error> {
        self.slots.get(index).ok_or_else(|| {
            Error::invalid(format!("buffer index {index} out of range for {} buffers", self.slots.len()))
        })
    }

    pub fn buffer_size(&self, index: usize) -> Result<usize, Error> {
        Ok(lock(self.slot(index)?).shape.bytes())
    }

    pub fn buffer_layout(&self, index: usize) -> Result<Option<Vec<usize>>, Error> {
        Ok(lock(self.slot(index)?).minor_to_major.clone())
    }

    pub fn buffer_shape_and_layout(&self, index: usize) -> Result<(Shape, Option<Vec<usize>>), Error> {
        let slot = lock(self.slot(index)?);
        Ok((slot.shape.clone(), slot.minor_to_major.clone()))
    }

    pub fn retrieve_buffer(&self, index: usize) -> Result<Buffer, Error> {
        lock(self.slot(index)?)
            .buffer
            .take()
            .ok_or_else(|| Error::precondition(format!("buffer {index} was already retrieved")))
    }

    pub fn transfer_data(&self, index: usize, offset: usize, bytes: &[u8], is_last: bool) -> Result<Event, Error> {
        let mut slot = lock(self.slot(index)?);
        if slot.fulfill.is_none() {
            return Err(Error::precondition(format!("transfer for buffer {index} already finished")));
        }
        let total = slot.shape.bytes();
        let end = offset.checked_add(bytes.len()).filter(|&end| end <= total).ok_or_else(|| {
            Error::invalid(format!("{} bytes at offset {offset} exceed buffer size {total}", bytes.len()))
        })?;
        // Single-shot full transfer fast path: skip intermediate host staging buffer.
        if is_last && slot.staging.is_none() && offset == 0 && end == total {
            let fulfill = slot.fulfill.take().expect("checked above");
            drop(slot);
            return self.upload_and_fulfill(fulfill, bytes);
        }
        let staging = match slot.staging.as_mut() {
            Some(buf) => buf,
            None => slot.staging.insert(crate::eval::zeroed(total)?),
        };
        staging[offset..end].copy_from_slice(bytes);
        if !is_last {
            return Ok(Event::over(Ok(())));
        }
        let full = slot.staging.take().expect("staging allocated");
        let fulfill = slot.fulfill.take().expect("checked above");
        drop(slot);
        self.upload_and_fulfill(fulfill, &full)
    }

    pub fn transfer_literal(&self, index: usize, shape: &Shape, bytes: &[u8]) -> Result<Event, Error> {
        let mut slot = lock(self.slot(index)?);
        if slot.fulfill.is_none() {
            return Err(Error::precondition(format!("transfer for buffer {index} already finished")));
        }
        if slot.shape != *shape {
            return Err(Error::invalid(format!(
                "literal shape {:?} does not match expected buffer shape {:?}",
                shape, slot.shape
            )));
        }
        if bytes.len() != shape.bytes() {
            return Err(Error::invalid(format!(
                "{} literal bytes do not match buffer size {}",
                bytes.len(),
                shape.bytes()
            )));
        }
        slot.staging = None;
        let fulfill = slot.fulfill.take().expect("checked above");
        drop(slot);
        self.upload_and_fulfill(fulfill, bytes)
    }

    pub fn set_buffer_error(&self, index: usize, error: Error) -> Result<(), Error> {
        let mut slot = lock(self.slot(index)?);
        slot.staging = None;
        let fulfill = slot
            .fulfill
            .take()
            .ok_or_else(|| Error::precondition(format!("transfer for buffer {index} already finished")))?;
        drop(slot);
        fulfill.fulfill_error(error);
        Ok(())
    }

    fn upload_and_fulfill(&self, fulfill: AliasFulfill, bytes: &[u8]) -> Result<Event, Error> {
        match self.backend.allocate_from_host(self.device, self.space, bytes) {
            Ok((memory, ready)) => {
                fulfill.fulfill_raw(memory, ready);
                // `bytes` was synchronously copied into the backend's upload buffer/device.
                Ok(Event::over(Ok(())))
            }
            Err(err) => {
                fulfill.fulfill_error(err.clone());
                Err(err)
            }
        }
    }
}

/// Schedules a read against `backing` without holding any buffer lock and while retaining a live
/// ownership lease on the underlying storage until the read finishes. When `host_gated` is set or
/// `backing` is an alias, waits asynchronously via `ready.on_over` instead of blocking inline.
fn start_backing_read(
    backing: Backing,
    ready: Event,
    host_gated: bool,
    at: usize,
    len: usize,
    then: Then,
) -> Result<Event, Error> {
    match backing.gate(&ready, host_gated) {
        Gate::Error(err) => Ok(Event::over(Err(err))),
        Gate::Ready => {
            let shared = backing.resolved_handle()?;
            let pending = shared.memory().start_read(at, len, &ready)?;
            let ev = pending(then);
            if !ev.is_ok() {
                ev.on_internal(move |_| {
                    drop(shared);
                    drop(backing);
                });
            }
            Ok(ev)
        }
        Gate::Pending(gate) => {
            let out = Event::default();
            let out_done = out.clone();
            gate.on_internal(move |res| match res {
                Err(err) => {
                    out_done.set(Err(err));
                }
                Ok(()) => enqueue_delivery(Box::new(move || match backing.resolved_handle() {
                    Err(err) => {
                        out_done.set(Err(err));
                    }
                    Ok(shared) => match with_suspended_dispatch(|| shared.memory().start_read(at, len, &Event::over(Ok(())))) {
                        Ok(pending) => {
                            let ev = with_suspended_dispatch(|| pending(then));
                            ev.on_internal(move |r| {
                                drop(shared);
                                drop(backing);
                                out_done.set(r);
                            });
                        }
                        Err(err) => {
                            out_done.set(Err(err));
                        }
                    },
                })),
            });
            Ok(out)
        }
    }
}

type HiddenMemSlot = Arc<std::sync::OnceLock<Arc<dyn Memory>>>;
type ShardGroupMap = std::collections::BTreeMap<(Vec<u64>, u64), Vec<(usize, u64)>>;

/// Per-axis source for a bounded-dynamic buffer's logical extent.
#[derive(Clone)]
enum DimSource {
    Known(u64),
    DeviceS32 {
        mem: HiddenMemSlot,
        shard_start: u64,
        local_bound: u64,
    },
}

/// Logical unpadded dimensions for a bounded-dynamic [`Buffer`], either known at dispatch time
/// or resolved lazily on readiness from hidden `S32` device outputs (`Case`/`If`/`While`).
#[derive(Clone)]
enum DynDims {
    Known(Vec<u64>),
    Pending {
        ready: Event,
        sources: Vec<DimSource>,
        resolved: std::sync::OnceLock<Vec<u64>>,
    },
}

/// A tensor on a device.
pub struct Buffer {
    backend: Arc<dyn Backend>,
    shape: Shape,
    /// Non-canonical dense `minor_to_major` device layout (`None` = canonical row-major).
    minor_to_major: Option<Vec<usize>>,
    /// Logical unpadded dimensions when this buffer carries bounded-dynamic axes (`len == shape.dims.len()`).
    dyn_dims: Option<DynDims>,
    /// Sorted indices of dynamic dimensions on this buffer.
    dynamic_dim_indices: Vec<usize>,
    device: i64,
    /// Which of the device's memories it is in.
    space: Space,
    /// `None` once it was deleted, or a program took it over, neither of which happens while someone reads this.
    memory: RwLock<Option<Backing>>,
    ready: Event,
    /// True when `ready` depends on an external host-side control dependency (e.g.
    /// [`Buffer::donate_with_control_dependency`]) that is NOT ordered by device stream FIFO.
    host_gated: bool,
    /// External references held via [`Buffer::hold`] survive deletion until [`Buffer::let_go`].
    external: Mutex<Vec<ExternalHold>>,
}

fn deleted() -> Error {
    Error::precondition("the buffer was deleted, or a program took it over")
}

impl Buffer {
    fn new(
        backend: &Arc<dyn Backend>,
        shape: Shape,
        (device, space): (i64, Space),
        memory: Arc<dyn Memory>,
        ready: Event,
    ) -> Self {
        Self::with_backing(backend, shape, (device, space), Backing::Live(SharedHandle::new(memory)), ready, false)
    }

    fn error(
        backend: &Arc<dyn Backend>,
        shape: Shape,
        (device, space): (i64, Space),
        error: Error,
    ) -> Self {
        let ready = Event::over(Err(error.clone()));
        Self::with_backing(backend, shape, (device, space), Backing::Error(error), ready, false)
    }

    fn alias_with_layout(
        backend: &Arc<dyn Backend>,
        shape: Shape,
        place: (i64, Space),
        minor_to_major: Option<Vec<usize>>,
    ) -> (Self, AliasFulfill) {
        Self::alias_with_ready_and_layout(backend, shape, place, Event::default(), minor_to_major)
    }

    fn alias_with_ready_and_layout(
        backend: &Arc<dyn Backend>,
        shape: Shape,
        (device, space): (i64, Space),
        ready: Event,
        minor_to_major: Option<Vec<usize>>,
    ) -> (Self, AliasFulfill) {
        let minor_to_major = minor_to_major.filter(|order| !crate::options::is_canonical_minor_to_major(order));
        let slot = Arc::new(AliasSlot::with_ready(ready.clone()));
        let buf = Self::with_backing(
            backend,
            shape.clone(),
            (device, space),
            Backing::Alias(AliasRef::new(Arc::clone(&slot))),
            ready,
            false,
        )
        .with_layout(minor_to_major.clone());
        let fulfill = AliasFulfill {
            slot,
            backend: Arc::clone(backend),
            shape,
            minor_to_major,
            device,
            space,
            done: false,
        };
        (buf, fulfill)
    }

    fn with_backing(
        backend: &Arc<dyn Backend>,
        shape: Shape,
        (device, space): (i64, Space),
        backing: Backing,
        ready: Event,
        host_gated: bool,
    ) -> Self {
        let memory = RwLock::new(Some(backing));
        Self {
            backend: Arc::clone(backend),
            shape,
            minor_to_major: None,
            dyn_dims: None,
            dynamic_dim_indices: Vec::new(),
            device,
            space,
            memory,
            ready,
            host_gated,
            external: Mutex::default(),
        }
    }

    pub(crate) fn with_layout(mut self, minor_to_major: Option<Vec<usize>>) -> Self {
        self.minor_to_major = minor_to_major.filter(|order| !crate::options::is_canonical_minor_to_major(order));
        self
    }

    /// Non-canonical dense `minor_to_major` device layout, or `None` for canonical row-major.
    pub fn minor_to_major(&self) -> Option<&[usize]> {
        self.minor_to_major.as_deref()
    }

    fn copy_dynamic_dims_from(&mut self, src: &Self) {
        self.minor_to_major.clone_from(&src.minor_to_major);
        self.dyn_dims.clone_from(&src.dyn_dims);
        self.dynamic_dim_indices.clone_from(&src.dynamic_dim_indices);
    }

    pub(crate) fn with_dynamic_dims(mut self, unpadded_dims: Vec<u64>, dynamic_dim_indices: Vec<usize>) -> Self {
        if !dynamic_dim_indices.is_empty() {
            self.dyn_dims = Some(DynDims::Known(unpadded_dims));
            self.dynamic_dim_indices = dynamic_dim_indices;
        }
        self
    }

    fn with_pending_dynamic_dims(
        mut self,
        ready: Event,
        sources: Vec<DimSource>,
        dynamic_dim_indices: Vec<usize>,
    ) -> Self {
        if !dynamic_dim_indices.is_empty() {
            self.dyn_dims = Some(DynDims::Pending {
                ready,
                sources,
                resolved: std::sync::OnceLock::new(),
            });
            self.dynamic_dim_indices = dynamic_dim_indices;
        }
        self
    }

    /// Returns logical unpadded dimensions immediately if already known without waiting on device.
    pub(crate) fn known_unpadded_dims(&self) -> Option<&[u64]> {
        match &self.dyn_dims {
            None => Some(&self.shape.dims),
            Some(DynDims::Known(dims)) => Some(dims),
            Some(DynDims::Pending { resolved, .. }) => resolved.get().map(Vec::as_slice),
        }
    }

    /// Resolves logical unpadded dimensions for bounded-dynamic buffers, waiting on producer
    /// completion when extents depend on device control flow (`Case`/`If`/`While`).
    pub fn unpadded_dims_result(&self) -> Result<&[u64], Error> {
        match &self.dyn_dims {
            None => Ok(&self.shape.dims),
            Some(DynDims::Known(dims)) => Ok(dims),
            Some(DynDims::Pending { ready, sources, resolved }) => {
                if let Some(dims) = resolved.get() {
                    return Ok(dims);
                }
                ready.wait()?;
                let mut dims = Vec::with_capacity(sources.len());
                for src in sources {
                    let dim = match src {
                        DimSource::Known(v) => *v,
                        DimSource::DeviceS32 { mem, shard_start, local_bound } => {
                            let m = mem
                                .get()
                                .ok_or_else(|| Error::internal("missing device dynamic dimension output"))?;
                            let mut raw = [0u8; 4];
                            m.read(0, &mut raw)?;
                            let global = u64::try_from(i32::from_le_bytes(raw)).unwrap_or(0);
                            global.saturating_sub(*shard_start).min(*local_bound)
                        }
                    };
                    dims.push(dim);
                }
                let _ = resolved.set(dims);
                Ok(resolved.get().expect("just set"))
            }
        }
    }

    /// Logical unpadded dimensions for bounded-dynamic buffers, or [`Self::shape`]'s dims when static.
    pub fn unpadded_dims(&self) -> &[u64] {
        self.unpadded_dims_result().unwrap_or(&self.shape.dims)
    }

    /// Indices of bounded-dynamic dimensions on this buffer (empty for static shapes).
    pub fn dynamic_dim_indices(&self) -> &[usize] {
        &self.dynamic_dim_indices
    }

    /// Returns a pending host-side readiness event that must complete before device execution
    /// can access this buffer (an unfulfilled alias or an unsatisfied external control dependency,
    /// including one inherited through alias fulfillment), or `None` for the synchronous fast path.
    fn pending_gate(&self) -> Result<Option<Event>, Error> {
        let guard = self.memory.read().unwrap_or_else(PoisonError::into_inner);
        let backing = guard.as_ref().ok_or_else(deleted)?;
        match backing.gate(&self.ready, self.host_gated) {
            Gate::Ready => Ok(None),
            Gate::Pending(ev) => Ok(Some(ev)),
            Gate::Error(err) => Err(err),
        }
    }

    /// Clones a live [`SharedHandle`] to this buffer's storage (waiting if an alias is pending),
    /// keeping `owners >= 2` until dropped so concurrent donation copies-on-write instead of mutating.
    fn resolve_live(&self) -> Result<SharedHandle, Error> {
        let backing = {
            let guard = self.memory.read().unwrap_or_else(PoisonError::into_inner);
            guard.as_ref().ok_or_else(deleted)?.clone()
        };
        match backing {
            Backing::Live(shared) => Ok(shared),
            Backing::Error(err) => Err(err),
            Backing::Alias(alias) => {
                alias.slot().ready.wait()?;
                alias.slot().resolved()
            }
        }
    }

    fn holding(backend: &Arc<dyn Backend>, (device, space): (i64, Space), shape: Shape, bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != shape.bytes() {
            let (given, wanted) = (bytes.len(), shape.bytes());
            return Err(Error::invalid(format!("{given} bytes are given for a tensor of {wanted}")));
        }
        let (memory, ready) = backend.allocate_from_host(device, space, bytes)?;
        Ok(Self::new(backend, shape, (device, space), memory, ready))
    }

    /// Whether `client` made it.
    pub fn is_of(&self, client: &Client) -> bool {
        same(&self.backend, &client.backend)
    }

    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    pub const fn device(&self) -> i64 {
        self.device
    }

    pub const fn space(&self) -> Space {
        self.space
    }

    /// Over when it holds its elements, and an error at once if it no longer does.
    pub fn ready(&self) -> Event {
        if self.is_deleted() { Event::over(Err(deleted())) } else { self.ready.clone() }
    }

    /// Where its elements start in its device's memory, for a caller that reaches them there itself.
    pub fn address(&self) -> Result<u64, Error> {
        Ok(self.resolve_live()?.memory().address())
    }

    /// Something outside holds a reference to its memory, which lives until it lets go of it
    /// ([`Self::let_go`]).
    pub fn hold(&self) -> Result<(), Error> {
        let shared = self.resolve_live()?;
        let guard = self.memory.read().unwrap_or_else(PoisonError::into_inner);
        if guard.is_none() {
            return Err(deleted());
        }
        lock(&self.external).push(shared.pin_external());
        Ok(())
    }

    /// Something outside lets go of a reference it held ([`Self::hold`]).
    pub fn let_go(&self) -> Result<(), Error> {
        let held = lock(&self.external).pop();
        held.map(drop).ok_or_else(|| Error::precondition("nothing outside holds a reference to the buffer"))
    }

    /// Releases the handle. Active submissions retain their own memory.
    pub fn delete(&self) {
        self.memory.write().unwrap_or_else(PoisonError::into_inner).take();
    }

    pub fn is_deleted(&self) -> bool {
        self.memory.read().unwrap_or_else(PoisonError::into_inner).is_none()
    }

    /// Reads its bytes from `at` on, in row-major order, retaining a storage lease across the read
    /// so concurrent donation copies-on-write instead of mutating live bytes.
    pub fn read(&self, at: usize, into: &mut [u8]) -> Result<(), Error> {
        let all = self.shape.bytes();
        if at.checked_add(into.len()).is_none_or(|end| end > all) {
            return Err(Error::invalid(format!("{} bytes from byte {at} of a buffer of {all}", into.len())));
        }
        let (backing, ready) = {
            let guard = self.memory.read().unwrap_or_else(PoisonError::into_inner);
            (guard.as_ref().ok_or_else(deleted)?.clone(), self.ready.clone())
        };
        ready.wait()?;
        let shared = backing.resolved_handle()?;
        shared.memory().read(at, into)
    }

    /// Gives `then` its `len` bytes from `at` on, in row-major order, once they are there, without waiting for that here:
    /// the event returned is over once `then` has had them.
    pub fn read_then(&self, at: usize, len: usize, then: Then) -> Result<Event, Error> {
        let all = self.shape.bytes();
        if at.checked_add(len).is_none_or(|end| end > all) {
            return Err(Error::invalid(format!("{len} bytes from byte {at} of a buffer of {all}")));
        }
        let (backing, ready) = {
            let guard = self.memory.read().unwrap_or_else(PoisonError::into_inner);
            (guard.as_ref().ok_or_else(deleted)?.clone(), self.ready.clone())
        };
        start_backing_read(backing, ready, self.host_gated, at, len, then)
    }

    /// Prepares a deferred raw host copy of `[at..at + len)` whose destination arrives later via
    /// [`CopyRawFuture::complete`], holding a symmetric storage lease across donation/deletion until done.
    pub fn copy_raw_future(&self, at: usize, len: usize) -> Result<(Event, CopyRawFuture), Error> {
        let all = self.shape.bytes();
        if at.checked_add(len).is_none_or(|end| end > all) {
            return Err(Error::invalid(format!("{len} bytes from byte {at} of a buffer of {all}")));
        }
        let (backing, ready) = {
            let guard = self.memory.read().unwrap_or_else(PoisonError::into_inner);
            (guard.as_ref().ok_or_else(deleted)?.clone(), self.ready.clone())
        };
        let done = Event::default();
        let future = CopyRawFuture {
            backing,
            ready,
            host_gated: self.host_gated,
            at,
            len,
            done: done.clone(),
            finished: false,
        };
        Ok((done, future))
    }

    /// Another tensor with the same elements, in any memory of its client: another device's, another of its device's,
    /// or its own, as a copy apart from it (JAX's `device_put(..., may_alias=False)`).
    pub fn copy_to(&self, device: i64, space: Space) -> Result<Self, Error> {
        let (backing, ready) = {
            let guard = self.memory.read().unwrap_or_else(PoisonError::into_inner);
            (guard.as_ref().ok_or_else(deleted)?.clone(), self.ready.clone())
        };
        match backing.gate(&ready, self.host_gated) {
            Gate::Error(err) => Ok(Self::error(&self.backend, self.shape.clone(), (device, space), err)
                .with_layout(self.minor_to_major.clone())),
            Gate::Pending(gate) => {
                let backend = Arc::clone(&self.backend);
                let (mut out_buf, fulfill) =
                    Self::alias_with_layout(&backend, self.shape.clone(), (device, space), self.minor_to_major.clone());
                out_buf.copy_dynamic_dims_from(self);
                gate.on_internal(move |res| match res {
                    Err(err) => fulfill.fulfill_error(err),
                    Ok(()) => enqueue_submit(Box::new(move || {
                        match backing.resolved_handle().and_then(|shared| {
                            let dup = with_suspended_dispatch(|| {
                                backend.duplicate(shared.memory(), (device, space), &Event::over(Ok(())))
                            })?;
                            Ok((dup, shared))
                        }) {
                            Ok(((copy, ev), shared)) => {
                                let ev_drop = ev.clone();
                                fulfill.fulfill_raw(copy, ev);
                                ev_drop.on_internal(move |_| {
                                    drop(shared);
                                    drop(backing);
                                });
                            }
                            Err(err) => fulfill.fulfill_error(err),
                        }
                    })),
                });
                Ok(out_buf)
            }
            Gate::Ready => {
                let shared = backing.resolved_handle()?;
                let (copy, ev) = self.backend.duplicate(shared.memory(), (device, space), &ready)?;
                if !ev.is_ok() {
                    ev.on_internal(move |_| {
                        drop(shared);
                        drop(backing);
                    });
                }
                let mut out_buf = Self::new(&self.backend, self.shape.clone(), (device, space), copy, ev);
                out_buf.copy_dynamic_dims_from(self);
                Ok(out_buf)
            }
        }
    }

    /// Metadata-only zero-copy bitcast to `shape` (exact same on-device byte size), donating this
    /// buffer and transferring ownership of its underlying memory to the returned buffer.
    pub fn bitcast(&self, shape: Shape) -> Result<Self, Error> {
        self.bitcast_with_layout(shape, None)
    }

    pub fn bitcast_with_layout(&self, shape: Shape, minor_to_major: Option<Vec<usize>>) -> Result<Self, Error> {
        let layout = crate::options::normalize_layout(minor_to_major.as_deref(), shape.dims.len())?;
        if shape.bytes() != self.shape.bytes() {
            return Err(Error::invalid(format!(
                "cannot bitcast buffer of {} bytes to {:?} ({} bytes)",
                self.shape.bytes(),
                shape,
                shape.bytes()
            )));
        }
        let mut memory = self.memory.write().unwrap_or_else(PoisonError::into_inner);
        let backing = memory.as_ref().ok_or_else(deleted)?;
        backing.require_no_external("cannot bitcast a buffer")?;
        let handed = memory.take().expect("checked above");
        drop(memory);
        Ok(Self::with_backing(
            &self.backend,
            shape,
            (self.device, self.space),
            handed,
            self.ready.clone(),
            self.host_gated,
        )
        .with_layout(layout))
    }

    /// Donates this buffer into a new handle whose readiness waits on both this buffer's producer
    /// event and an external [`ControlDependency`].
    pub fn donate_with_control_dependency(&self) -> Result<(Self, ControlDependency), Error> {
        let mut memory = self.memory.write().unwrap_or_else(PoisonError::into_inner);
        let backing = memory.as_ref().ok_or_else(deleted)?;
        backing.require_no_external("cannot donate a buffer")?;
        let handed = memory.take().expect("checked above");
        drop(memory);
        let out_ready = Event::default();
        let mut out_buf = Self::with_backing(
            &self.backend,
            self.shape.clone(),
            (self.device, self.space),
            handed,
            out_ready.clone(),
            true,
        );
        out_buf.copy_dynamic_dims_from(self);
        let dep = ControlDependency { source_ready: self.ready.clone(), out_ready, done: false };
        Ok((out_buf, dep))
    }
}

/// The devices in `available` that a program for `count` runs on: those `asked` for, or the first `count`.
fn devices_for_list(available: &[i64], count: u32, asked: &[i64]) -> Result<Vec<i64>, Error> {
    let count = count as usize;
    let devices = if asked.is_empty() { available.get(..count) } else { Some(asked) };
    let devices = devices.ok_or_else(|| {
        Error::precondition(format!("a program for {count} devices, of which there are {}", available.len()))
    })?;
    if devices.len() != count
        || (1..count).any(|nth| devices[..nth].contains(&devices[nth]))
        || devices.iter().any(|device| !available.contains(device))
    {
        return Err(Error::invalid(format!("the devices {devices:?} for a program for {count}")));
    }
    Ok(devices.to_vec())
}

/// Resolves the assigned device list before compiling so invalid assignments fail immediately
/// and compilation plans against the assigned devices' memory budget.
fn compile_assigned(target: &Target, code: &[u8], options: &[u8]) -> Result<(Compiled, Vec<i64>), Error> {
    let read = Options::read(options)?;
    let devices = devices_for_list(&target.devices, read.devices_count()?, &read.devices)?;
    let compile_options = Options { devices: devices.clone(), ..read };
    let compiled = compile(Program::read(code)?, &compile_options, target)?;
    Ok((compiled, devices))
}

/// A program compiled for some devices (loaded on a client, or compiled offline for AOT serialization).
pub struct Executable {
    backend: Option<Arc<dyn Backend>>,
    launches: Option<DeviceLaunches>,
    target_device: Option<rime_xla::wire::DeviceTarget>,
    team: Team,
    compiled: Arc<Compiled>,
    devices: Vec<i64>,
    /// Addressable devices, in the same order as the global assignment.
    local: Vec<i64>,
    /// What it was compiled from, and under which options.
    code: Vec<u8>,
    options: Vec<u8>,
    /// `None` once deleted, or for an offline AOT executable not bound to a live client.
    loaded: Mutex<Option<Arc<dyn Loaded>>>,
    /// Keeps this executable registered under a unique ID for opt-in native `rime.memory_plan` lookup.
    live_plan: crate::plan::RegisteredPlan,
}

impl Executable {
    /// Compiles a module offline against `target` without a live backend or GPU, suitable for
    /// `PJRT_Compile`, memory/cost inspection, and `PJRT_Executable_Serialize`.
    pub fn compile_offline(target: &Target, code: &[u8], options: &[u8]) -> Result<Self, Error> {
        let (compiled, devices) = compile_assigned(target, code, options)?;
        let compiled = Arc::new(compiled);
        let team = Team::new(&devices, &target.topology, None, &compiled.fingerprint)?;
        let local = team.local_devices().collect();
        let live_plan = crate::plan::RegisteredPlan::register(Arc::clone(&compiled));
        Ok(Self {
            backend: None,
            launches: None,
            target_device: target.device,
            team,
            compiled,
            devices,
            local,
            code: code.to_vec(),
            options: options.to_vec(),
            loaded: Mutex::new(None),
            live_plan,
        })
    }

    pub(crate) fn plan_id(&self) -> &str {
        self.live_plan.id()
    }

    pub fn compiled(&self) -> &Compiled {
        &self.compiled
    }

    /// The devices it runs on, each by its number in the program.
    pub fn devices(&self) -> &[i64] {
        &self.devices
    }

    pub fn local_devices(&self) -> &[i64] {
        &self.local
    }

    pub fn code(&self) -> &[u8] {
        &self.code
    }

    pub fn options(&self) -> &[u8] {
        &self.options
    }

    /// Bytes that [`Client::deserialize`] makes it of again, in another process of this build of the plugin.
    pub fn serialize(&self) -> Result<Vec<u8>, Error> {
        serial::write(&self.compiled, (&self.code, &self.options), &self.devices, self.target_device.as_ref())
    }

    pub fn delete(&self) {
        lock(&self.loaded).take();
    }

    pub fn is_deleted(&self) -> bool {
        lock(&self.loaded).is_none()
    }

    pub fn code_bytes(&self) -> usize {
        if let Some(loaded) = lock(&self.loaded).as_ref() {
            return loaded.code_bytes();
        }
        // Offline executable: report distinct emitted PTX bytes across all launches.
        let mut seen = std::collections::HashSet::new();
        let mut bytes = 0usize;
        serial::each_kernel(&self.compiled.steps, &mut |kernel| {
            if seen.insert(Arc::as_ptr(kernel)) {
                bytes += kernel.launches.iter().map(|launch| launch.code.ptx.len()).sum::<usize>();
            }
        });
        bytes
    }

    /// The shapes of its user-visible results, as each device has them.
    pub fn outputs(&self) -> &[Shape] {
        &self.compiled.results[..self.compiled.user_outputs()]
    }

    /// The memory each argument is to be in, and each user-visible result is in.
    pub fn spaces(&self) -> (Vec<Space>, &[Space]) {
        let main = self.compiled.program.main();
        (main.params.iter().map(|param| param.space).collect(), &main.spaces[..self.compiled.user_outputs()])
    }

    /// Runs it on `args`, those of each device one after the other. An argument whose memory a result takes over is gone
    /// after that, unless its place is in `keep`. Each device's results, and when they are there.
    pub fn execute(
        &self,
        args: &[&Buffer],
        keep: &[i64],
        transfers: &[Arc<dyn Transfers>],
    ) -> Result<Vec<(Vec<Buffer>, Event)>, Error> {
        self.execute_with(self.begin(0), args, keep, transfers, None)
    }

    pub(crate) fn begin(&self, launch_id: i32) -> Invocation { self.team.begin(launch_id) }

    pub(crate) fn execute_with(
        &self,
        mut invocation: Invocation,
        args: &[&Buffer],
        keep: &[i64],
        transfers: &[Arc<dyn Transfers>],
        context: Option<Arc<crate::ffi::ExecutionContext>>,
    ) -> Result<Vec<(Vec<Buffer>, Event)>, Error> {
        let backend = self
            .backend
            .as_ref()
            .ok_or_else(|| Error::precondition("an offline executable must be loaded before execution"))?;
        let loaded = lock(&self.loaded).clone();
        let loaded = loaded.ok_or_else(|| Error::precondition("the program was deleted"))?;
        let Compiled { inputs, aliases, results: shapes, .. } = &*self.compiled;
        if !transfers.is_empty() && transfers.len() != self.local.len() {
            let (given, devices) = (transfers.len(), self.local.len());
            return Err(Error::invalid(format!("transfers of {given} devices are given to a program on {devices}")));
        }
        if args.len() != inputs.len() * self.local.len() {
            let (given, taken, devices) = (args.len(), inputs.len(), self.local.len());
            let why = format!("{given} arguments are given to a program that takes {taken} on each of {devices} devices");
            return Err(Error::invalid(why));
        }
        // Which of the program's arguments each is, and for which device.
        let of = |nth: usize| (nth % inputs.len(), self.local[nth / inputs.len()]);
        let main = self.compiled.program.main();
        let params = &main.params;
        let user_outputs = self.compiled.user_outputs();
        let spaces = &main.spaces[..user_outputs];
        let user_shapes = &shapes[..user_outputs];
        let dyn_inputs = &self.compiled.program.dynamic_inputs;
        let mut local_extents = vec![vec![0u64; dyn_inputs.len()]; self.local.len()];
        let mut dynamic_extents = vec![vec![0u32; dyn_inputs.len()]; self.local.len()];
        let mut needs_pad: Vec<Option<(usize, usize)>> = vec![None; args.len()];
        let global_rank = |rank_idx: usize| -> usize {
            self.devices.iter().position(|&d| d == self.local[rank_idx]).unwrap_or(rank_idx)
        };
        for (nth, arg) in args.iter().enumerate() {
            let (own, device) = of(nth);
            let rank_idx = nth / inputs.len();
            let wanted = self.compiled.input_logical_shape(own);
            let expected_layout = self.compiled.input_layout(own);
            if !same(&arg.backend, backend) {
                return Err(Error::invalid(format!("argument {own} is of another client than the program")));
            }
            let taken_space = params[own].space;
            if arg.space != taken_space {
                let (given, taken) = (arg.space.name(), taken_space.name());
                return Err(Error::invalid(format!("argument {own} is in {given} memory, and the program takes it in {taken}")));
            }
            if arg.device != device {
                let Shape { element, dims } = &arg.shape;
                return Err(Error::invalid(format!(
                    "argument {own} is {dims:?} {element} on device {}, and the program takes {:?} {} on device {device}",
                    arg.device, wanted.dims, wanted.element
                )));
            }
            if arg.minor_to_major() != expected_layout {
                return Err(Error::invalid(format!(
                    "argument {own} has layout {:?}, and the program expects {:?}",
                    arg.minor_to_major(),
                    expected_layout
                )));
            }
            let unpadded = arg.unpadded_dims_result()?;
            let param_dyn_axes: Vec<(usize, usize)> = dyn_inputs
                .iter()
                .enumerate()
                .filter(|(_, di)| di.param == own)
                .map(|(slot, di)| (slot, di.dim))
                .collect();
            let static_axes_match = arg.shape.element == wanted.element
                && arg.shape.dims.len() == wanted.dims.len()
                && (0..wanted.dims.len()).all(|d| {
                    param_dyn_axes.iter().any(|&(_, dim)| dim == d)
                        || (arg.shape.dims[d] == wanted.dims[d] && unpadded[d] == wanted.dims[d])
                });
            if !static_axes_match {
                let Shape { element, dims } = &arg.shape;
                return Err(Error::invalid(format!(
                    "argument {own} is {dims:?} (logical {unpadded:?}) {element} on device {}, and the program takes {:?} {} on device {device}",
                    arg.device, wanted.dims, wanted.element
                )));
            }
            if arg.shape == wanted {
                for &(slot, dim) in &param_dyn_axes {
                    let local_bound = wanted.dims[dim];
                    let actual = unpadded[dim];
                    if actual > local_bound {
                        return Err(Error::invalid(format!(
                            "argument {own} dim {dim} local extent {actual} exceeds local bound {local_bound}"
                        )));
                    }
                    local_extents[rank_idx][slot] = actual;
                }
            } else if let &[(slot, 0)] = param_dyn_axes.as_slice()
                && aliases[own].is_none()
                && arg.minor_to_major.is_none()
            {
                // Repack outermost-dynamic buffer from its local logical dim 0 against the local
                // shard bound `wanted.dims[0]` so active bytes never exceed local padded storage.
                let local_bound = wanted.dims[0];
                let actual = unpadded[0];
                if actual > local_bound || actual > arg.shape.dims[0] {
                    return Err(Error::invalid(format!(
                        "argument {own} dim 0 local logical extent {actual} exceeds local bound {local_bound} or storage {}",
                        arg.shape.dims[0]
                    )));
                }
                local_extents[rank_idx][slot] = actual;
                let row_elems = wanted.dims[1..]
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
                    .ok_or_else(|| Error::invalid("argument row size overflows"))?;
                let active_bytes = usize::try_from(actual)
                    .ok()
                    .and_then(|a| a.checked_mul(row_elems))
                    .and_then(|e| e.checked_mul(wanted.element.bytes()))
                    .ok_or_else(|| Error::invalid("argument active prefix byte size overflows"))?;
                needs_pad[nth] = Some((active_bytes, wanted.bytes()));
            } else {
                let Shape { element, dims } = &arg.shape;
                return Err(Error::invalid(format!(
                    "argument {own} is {dims:?} (logical {unpadded:?}) {element} on device {}, and the program takes {:?} {} on device {device}",
                    arg.device, wanted.dims, wanted.element
                )));
            }
        }
        // Derive global logical extents from per-rank local shard extents across all devices
        // (gathering across hosts on the open invocation entry meeting when distributed),
        // separating global SPMD coordinates (`Op::DynamicDim`, `get_dimension_size`, global
        // `Op::Iota` masks) from rank-local shard bounds and prefix repacking.
        let total_ranks = self.devices.len();
        let mut all_local_extents: Vec<Vec<u64>> = vec![vec![0u64; dyn_inputs.len()]; total_ranks];
        let mut local_rank_of: Vec<Option<usize>> = vec![None; total_ranks];
        for (rank_idx, row) in local_extents.iter().enumerate() {
            let gr = global_rank(rank_idx);
            if gr < total_ranks {
                all_local_extents[gr].clone_from(row);
                local_rank_of[gr] = Some(rank_idx);
            }
        }
        if !dyn_inputs.is_empty() && invocation.distributed() {
            let mut mine = Vec::with_capacity(self.local.len() * (4 + dyn_inputs.len() * 8));
            for (rank_idx, row) in local_extents.iter().enumerate() {
                let gr = u32::try_from(global_rank(rank_idx))
                    .map_err(|_| Error::internal("global rank overflows u32"))?;
                mine.extend_from_slice(&gr.to_le_bytes());
                for &ext in row {
                    mine.extend_from_slice(&ext.to_le_bytes());
                }
            }
            let gathered = invocation.exchange_entry(mine)?;
            let entry_bytes = 4 + dyn_inputs.len() * 8;
            let mut seen = vec![false; total_ranks];
            for chunk in gathered {
                if chunk.len() % entry_bytes != 0 {
                    return Err(Error::internal("corrupted distributed dynamic extent payload"));
                }
                for rec in chunk.chunks_exact(entry_bytes) {
                    let gr = u32::from_le_bytes(rec[0..4].try_into().expect("4 bytes")) as usize;
                    if gr >= total_ranks || seen[gr] {
                        return Err(Error::internal("duplicate or out-of-range distributed rank extent"));
                    }
                    seen[gr] = true;
                    for (slot, word) in rec[4..].as_chunks::<8>().0.iter().enumerate() {
                        all_local_extents[gr][slot] = u64::from_le_bytes(*word);
                    }
                }
            }
            if seen.iter().any(|&s| !s) {
                return Err(Error::internal("missing distributed rank dynamic extent"));
            }
        }
        for (slot, di) in dyn_inputs.iter().enumerate() {
            let split = self.compiled.splits.0.get(di.param).and_then(Option::as_ref);
            let shard_count = split.and_then(|s| s.counts.get(di.dim).copied()).unwrap_or(1);
            let local_bound = self.compiled.input_logical_shape(di.param).dims[di.dim];
            if shard_count <= 1 {
                let expected = all_local_extents[0][slot];
                for row in &all_local_extents {
                    if row[slot] != expected {
                        return Err(Error::invalid(format!(
                            "replicated dynamic input {} dim {} disagrees across ranks ({} vs {})",
                            di.param, di.dim, expected, row[slot]
                        )));
                    }
                }
                let e32 = u32::try_from(expected).map_err(|_| {
                    Error::invalid(format!(
                        "argument {} dynamic dim {} extent {expected} overflows u32",
                        di.param, di.dim
                    ))
                })?;
                for row in &mut dynamic_extents {
                    row[slot] = e32;
                }
            } else {
                let mut groups: ShardGroupMap = ShardGroupMap::new();
                for gr in 0..total_ranks {
                    let mut key_places = split
                        .and_then(|s| s.places.get(gr).cloned())
                        .unwrap_or_default();
                    let shard_pos = key_places.get(di.dim).copied().unwrap_or(0);
                    if let Some(p) = key_places.get_mut(di.dim) {
                        *p = 0;
                    }
                    let share = split.and_then(|s| s.shares.get(gr).copied()).unwrap_or(0);
                    groups.entry((key_places, share)).or_default().push((gr, shard_pos));
                }
                let mut agreed_global: Option<u64> = None;
                for members in groups.values() {
                    let mut by_pos: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
                    for &(gr, shard_pos) in members {
                        by_pos.entry(shard_pos).or_default().push(gr);
                    }
                    if by_pos.len() as u64 != shard_count || !(0..shard_count).all(|p| by_pos.contains_key(&p)) {
                        return Err(Error::invalid(format!(
                            "sharded argument {} dim {} expected {shard_count} shard positions, found {}",
                            di.param, di.dim, by_pos.len()
                        )));
                    }
                    let mut pos_extents = Vec::with_capacity(by_pos.len());
                    for (&shard_pos, ranks_at_pos) in &by_pos {
                        let first = all_local_extents[ranks_at_pos[0]][slot];
                        for &gr in &ranks_at_pos[1..] {
                            let got = all_local_extents[gr][slot];
                            if got != first {
                                return Err(Error::invalid(format!(
                                    "sharded argument {} dim {} shard {shard_pos} extent disagrees across replicas ({first} vs {got})",
                                    di.param, di.dim
                                )));
                            }
                        }
                        pos_extents.push((shard_pos, first));
                    }
                    let global_actual: u64 = pos_extents.iter().map(|&(_, ext)| ext).sum();
                    if global_actual > di.bound {
                        return Err(Error::invalid(format!(
                            "sharded argument {} dim {} global extent {global_actual} exceeds global bound {}",
                            di.param, di.dim, di.bound
                        )));
                    }
                    for (shard_pos, ext) in pos_extents {
                        let expected_local = global_actual.saturating_sub(shard_pos * local_bound).min(local_bound);
                        if ext != expected_local {
                            return Err(Error::invalid(format!(
                                "sharded argument {} dim {} shard {shard_pos} extent {ext} disagrees with contiguous global extent {global_actual}",
                                di.param, di.dim
                            )));
                        }
                    }
                    if let Some(prev) = agreed_global {
                        if prev != global_actual {
                            return Err(Error::invalid(format!(
                                "sharded argument {} dim {} global extent disagrees across replicas ({prev} vs {global_actual})",
                                di.param, di.dim
                            )));
                        }
                    } else {
                        agreed_global = Some(global_actual);
                    }
                    let g32 = u32::try_from(global_actual).map_err(|_| {
                        Error::invalid(format!(
                            "argument {} global dynamic dim {} extent {global_actual} overflows u32",
                            di.param, di.dim
                        ))
                    })?;
                    for &(gr, _) in members {
                        if let Some(local_idx) = local_rank_of[gr] {
                            dynamic_extents[local_idx][slot] = g32;
                        }
                    }
                }
            }
        }
        let output_dyn_meta: OutputDynMeta = if self.compiled.program.output_dims.is_empty() {
            Vec::new()
        } else {
            dynamic_extents
                .iter()
                .enumerate()
                .map(|(rank_idx, exts)| {
                    let gr = global_rank(rank_idx);
                    self.compiled
                        .program
                        .output_dims
                        .iter()
                        .zip(user_shapes)
                        .enumerate()
                        .map(|(out_idx, (per_dim, shape))| {
                            let out_split = self.compiled.splits.1.get(out_idx).and_then(Option::as_ref);
                            let mut indices = Vec::new();
                            let mut specs = Vec::with_capacity(shape.dims.len());
                            let mut any_device = false;
                            for (d, (resolver_opt, &local_bound)) in per_dim.iter().zip(&shape.dims).enumerate() {
                                let shard_pos = out_split
                                    .and_then(|s| s.places.get(gr)?.get(d).copied())
                                    .unwrap_or(0);
                                let shard_start = shard_pos.saturating_mul(local_bound);
                                match resolver_opt {
                                    None => specs.push(OutputDimSpec::Known(local_bound)),
                                    Some(crate::program::OutputDim::Host(expr)) => {
                                        let global = expr.eval(exts);
                                        specs.push(OutputDimSpec::Known(
                                            global.saturating_sub(shard_start).min(local_bound),
                                        ));
                                        indices.push(d);
                                    }
                                    Some(crate::program::OutputDim::DeviceResult(hidden_idx)) => {
                                        specs.push(OutputDimSpec::Device {
                                            hidden_idx: *hidden_idx,
                                            shard_start,
                                            local_bound,
                                        });
                                        indices.push(d);
                                        any_device = true;
                                    }
                                }
                            }
                            if indices.is_empty() {
                                None
                            } else if !any_device {
                                let unpadded = specs
                                    .into_iter()
                                    .map(|s| match s {
                                        OutputDimSpec::Known(v) => v,
                                        OutputDimSpec::Device { .. } => unreachable!(),
                                    })
                                    .collect();
                                Some(OutputDynPlan::Known(unpadded, indices))
                            } else {
                                Some(OutputDynPlan::Pending(specs, indices))
                            }
                        })
                        .collect()
                })
                .collect()
        };
        // A result takes over an argument's memory, or that of a copy where the caller keeps the argument.
        let is_kept = |own: usize| !keep.is_empty() && keep.contains(&(own as i64));
        let is_taken = |nth: usize| {
            let own = of(nth).0;
            aliases[own].is_some() && !is_kept(own)
        };
        let mut kept: Vec<usize> = (0..args.len())
            .filter(|&nth| {
                let own = of(nth).0;
                aliases[own].is_some() && is_kept(own)
            })
            .collect();
        // Check whether any input has an unsatisfied host-side gate (unfulfilled alias buffer or
        // external control dependency). When none is pending, run the zero-overhead synchronous path;
        // otherwise defer submission asynchronously via `Event::on_over` so single-threaded callers
        // can execute before calling `TransferData` / `FulfillAliasBuffer` / `dependency_ready_callback`
        // without deadlocking and GPU backends never enqueue ahead of a host control dependency.
        let mut pending_gates = Vec::new();
        for arg in args {
            if let Some(gate) = arg.pending_gate()? {
                pending_gates.push(gate);
            }
        }
        // Take the handles in address order. A callback can delete or
        // donate the same handle, so keep the bytes without holding a
        // handle lock across user code.
        let place = |nth: usize| std::ptr::from_ref(args[nth]).addr();
        let mut order: Vec<usize> = (0..args.len()).collect();
        order.sort_by_key(|nth| place(*nth));
        let has_external = loaded.has_external_calls();
        let run_id = next_run_id();
        if !pending_gates.is_empty() {
            return self.execute_deferred(
                backend,
                loaded,
                invocation,
                args,
                &order,
                is_taken,
                kept,
                transfers,
                context,
                run_id,
                pending_gates,
                dynamic_extents,
                needs_pad,
                output_dyn_meta,
            );
        }
        let (mut reading, mut taking) = (Vec::new(), Vec::new());
        let mut leases: Vec<Backing> = Vec::new();
        let mut slots: Vec<Option<Arc<dyn Memory>>> = vec![None; args.len()];
        let track_non_donated = !transfers.is_empty() || has_external || invocation.distributed();
        for same in order.chunk_by(|a, b| place(*a) == place(*b)) {
            let nth = same[0];
            let mem = if let Some(&nth) = same.iter().find(|&&nth| is_taken(nth)) {
                if same.len() > 1 {
                    let own = of(nth).0;
                    return Err(Error::invalid(format!("argument {own} is taken over by a result and given twice")));
                }
                let memory = args[nth].memory.write().unwrap_or_else(PoisonError::into_inner);
                let backing = memory.as_ref().ok_or_else(deleted)?;
                let own = of(nth).0;
                if !backing.can_donate_in_place(&format!("argument {own} is taken over by a result"))?
                    && !kept.contains(&nth)
                {
                    kept.push(nth);
                }
                let shared = backing.resolved_handle()?;
                let mem = Arc::clone(shared.memory());
                taking.push(memory);
                mem
            } else {
                let memory = args[nth].memory.read().unwrap_or_else(PoisonError::into_inner);
                let backing = memory.as_ref().ok_or_else(deleted)?;
                let shared = backing.resolved_handle()?;
                let mem = Arc::clone(shared.memory());
                let is_alias = matches!(backing, Backing::Alias(_));
                if !track_non_donated && !is_alias {
                    reading.push(memory);
                } else {
                    leases.push(backing.clone());
                }
                mem
            };
            for &idx in &same[1..] {
                slots[idx] = Some(Arc::clone(&mem));
            }
            slots[same[0]] = Some(mem);
        }
        let mut memory: Vec<Arc<dyn Memory>> = slots.into_iter().map(|m| m.expect("every argument resolved")).collect();
        let mut arg_meta: Vec<(Space, Event)> = args.iter().map(|a| (a.space, a.ready.clone())).collect();
        pad_tight_inputs(backend, &self.local, inputs.len(), needs_pad, &mut memory, &mut arg_meta)?;
        let (outputs, runs) = prepare_runs(
            backend,
            &self.compiled,
            &self.local,
            memory,
            &arg_meta,
            &kept,
            transfers,
            context,
            run_id,
            &dynamic_extents,
        )?;
        let launch_id = invocation.launch_id();
        // Whatever comes of the run, there is no telling what they hold after it.
        taking.iter_mut().for_each(|memory| drop(memory.take()));
        drop(taking);
        let ends = loaded.run(runs, invocation)?;
        drop((reading, leases));
        let mut results = Vec::with_capacity(self.local.len());
        for (rank_idx, ((outputs, end), &device)) in outputs.into_iter().zip(ends).zip(&self.local).enumerate() {
            let public_end = if end.is_ok() {
                end
            } else {
                let wrapped = end.wrap_for_poison();
                if let Some(launches) = &self.launches {
                    register_in_flight(launches, device, launch_id, wrapped.clone());
                }
                wrapped
            };
            let bufs = outputs
                .iter()
                .take(user_outputs)
                .zip(user_shapes)
                .zip(spaces)
                .enumerate()
                .map(|(out_idx, ((memory, shape), space))| {
                    let out_layout = self.compiled.output_layout(out_idx).map(<[usize]>::to_vec);
                    let buf = Buffer::new(backend, shape.clone(), (device, *space), Arc::clone(memory), public_end.clone())
                        .with_layout(out_layout);
                    let plan = output_dyn_meta.get(rank_idx).and_then(|r| r.get(out_idx)).and_then(Option::as_ref);
                    attach_output_dyn_plan(buf, plan, &public_end, |hidden_idx, slot| {
                        let _ = slot.set(Arc::clone(&outputs[hidden_idx]));
                    })
                })
                .collect();
            results.push((bufs, public_end));
        }
        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_deferred(
        &self,
        backend: &Arc<dyn Backend>,
        loaded: Arc<dyn Loaded>,
        invocation: Invocation,
        args: &[&Buffer],
        order: &[usize],
        is_taken: impl Fn(usize) -> bool,
        kept: Vec<usize>,
        transfers: &[Arc<dyn Transfers>],
        context: Option<Arc<crate::ffi::ExecutionContext>>,
        run_id: i64,
        pending_gates: Vec<Event>,
        dynamic_extents: Vec<Vec<u32>>,
        needs_pad: Vec<Option<(usize, usize)>>,
        output_dyn_meta: OutputDynMeta,
    ) -> Result<Vec<(Vec<Buffer>, Event)>, Error> {
        let Compiled { inputs, results: shapes, .. } = &*self.compiled;
        let user_outputs = self.compiled.user_outputs();
        let user_shapes = &shapes[..user_outputs];
        let spaces = &self.compiled.program.main().spaces[..user_outputs];
        let of = |nth: usize| (nth % inputs.len(), self.local[nth / inputs.len()]);
        let place = |nth: usize| std::ptr::from_ref(args[nth]).addr();

        // Validate every argument up front before taking any donated handle out of `args`.
        let mut taking = Vec::new();
        let mut reading = Vec::new();
        for same in order.chunk_by(|a, b| place(*a) == place(*b)) {
            let nth = same[0];
            if let Some(&nth) = same.iter().find(|&&nth| is_taken(nth)) {
                if same.len() > 1 {
                    let own = of(nth).0;
                    return Err(Error::invalid(format!("argument {own} is taken over by a result and given twice")));
                }
                let memory = args[nth].memory.write().unwrap_or_else(PoisonError::into_inner);
                let backing = memory.as_ref().ok_or_else(deleted)?;
                if let Backing::Error(err) = backing {
                    return Err(err.clone());
                }
                backing.require_no_external(&format!("argument {} is taken over by a result", of(nth).0))?;
                taking.push((nth, memory));
            } else {
                let memory = args[nth].memory.read().unwrap_or_else(PoisonError::into_inner);
                let backing = memory.as_ref().ok_or_else(deleted)?;
                if let Backing::Error(err) = backing {
                    return Err(err.clone());
                }
                reading.push((same, backing.clone()));
            }
        }
        // All checks passed: move donated handles (preserving exact owner count) and retain cloned
        // non-donated handles as live storage leases.
        let mut slots: Vec<Option<(Backing, bool)>> = vec![None; args.len()];
        for (nth, mut guard) in taking {
            let moved = guard.take().expect("checked above");
            slots[nth] = Some((moved, true));
        }
        for (same, backing) in reading {
            for &idx in &same[1..] {
                slots[idx] = Some((backing.clone(), false));
            }
            slots[same[0]] = Some((backing, false));
        }

        let captured: Vec<DeferredArg> = slots
            .into_iter()
            .zip(args.iter())
            .map(|(slot, arg)| {
                let (backing, taken) = slot.expect("every argument captured");
                DeferredArg { backing, taken, space: arg.space, ready: arg.ready.clone() }
            })
            .collect();

        let launch_id = invocation.launch_id();
        let mut results_out = Vec::with_capacity(self.local.len());
        let mut out_fulfills = Vec::with_capacity(self.local.len());
        let mut hidden_dim_slots: Vec<Vec<(usize, HiddenMemSlot)>> = Vec::with_capacity(self.local.len());
        let mut done_events = Vec::with_capacity(self.local.len());
        for (rank_idx, &device) in self.local.iter().enumerate() {
            let done = Event::default();
            let mut dev_bufs = Vec::with_capacity(user_shapes.len());
            let mut dev_fulfills = Vec::with_capacity(user_shapes.len());
            let mut dev_hidden: Vec<(usize, HiddenMemSlot)> = Vec::new();
            for (out_idx, (shape, &space)) in user_shapes.iter().zip(spaces).enumerate() {
                let out_layout = self.compiled.output_layout(out_idx).map(<[usize]>::to_vec);
                let (buf, fulfill) =
                    Buffer::alias_with_ready_and_layout(backend, shape.clone(), (device, space), done.clone(), out_layout);
                let plan = output_dyn_meta.get(rank_idx).and_then(|r| r.get(out_idx)).and_then(Option::as_ref);
                let buf = attach_output_dyn_plan(buf, plan, &done, |hidden_idx, slot| {
                    dev_hidden.push((hidden_idx, slot));
                });
                dev_bufs.push(buf);
                dev_fulfills.push(fulfill);
            }
            if let Some(launches) = &self.launches {
                register_in_flight(launches, device, launch_id, done.clone());
            }
            results_out.push((dev_bufs, done.clone()));
            out_fulfills.push(dev_fulfills);
            hidden_dim_slots.push(dev_hidden);
            done_events.push(done);
        }

        let job = Arc::new(Mutex::new(Some(DeferredJob {
            backend: Arc::clone(backend), loaded, compiled: Arc::clone(&self.compiled), local: self.local.clone(),
            captured, kept, transfers: transfers.to_vec(), context, invocation, run_id, dynamic_extents, needs_pad,
            out_fulfills, hidden_dim_slots, done_events,
        })));
        let remaining = Arc::new(AtomicUsize::new(pending_gates.len()));
        let first_err: Arc<Mutex<Option<Error>>> = Arc::default();
        for gate in pending_gates {
            let job = Arc::clone(&job);
            let remaining = Arc::clone(&remaining);
            let first_err = Arc::clone(&first_err);
            gate.on_internal(move |res| {
                if let Err(err) = res {
                    lock(&first_err).get_or_insert(err);
                }
                if remaining.fetch_sub(1, Ordering::AcqRel) == 1
                    && let Some(job) = lock(&job).take()
                {
                    let err = lock(&first_err).clone();
                    if err.is_some() {
                        job.finish(err);
                    } else {
                        enqueue_submit(Box::new(move || job.finish(None)));
                    }
                }
            });
        }
        Ok(results_out)
    }
}

struct DeferredArg {
    backing: Backing,
    taken: bool,
    space: Space,
    ready: Event,
}

struct DeferredJob {
    backend: Arc<dyn Backend>,
    loaded: Arc<dyn Loaded>,
    compiled: Arc<Compiled>,
    local: Vec<i64>,
    captured: Vec<DeferredArg>,
    kept: Vec<usize>,
    transfers: Vec<Arc<dyn Transfers>>,
    context: Option<Arc<crate::ffi::ExecutionContext>>,
    invocation: Invocation,
    run_id: i64,
    dynamic_extents: Vec<Vec<u32>>,
    needs_pad: Vec<Option<(usize, usize)>>,
    out_fulfills: Vec<Vec<AliasFulfill>>,
    hidden_dim_slots: Vec<Vec<(usize, HiddenMemSlot)>>,
    done_events: Vec<Event>,
}

impl DeferredJob {
    fn fail_outputs(out_fulfills: Vec<Vec<AliasFulfill>>, done_events: Vec<Event>, err: Error) {
        for (dev_fulfills, done) in out_fulfills.into_iter().zip(done_events) {
            for fulfill in dev_fulfills {
                fulfill.record_shared_error(err.clone());
            }
            done.set(Err(err.clone()));
        }
    }

    fn finish(self, gate_err: Option<Error>) {
        let Self {
            backend,
            loaded,
            compiled,
            local,
            captured,
            mut kept,
            transfers,
            context,
            invocation,
            run_id,
            dynamic_extents,
            needs_pad,
            out_fulfills,
            hidden_dim_slots,
            done_events,
        } = self;
        if let Some(err) = gate_err {
            return Self::fail_outputs(out_fulfills, done_events, err);
        }
        if let Some(Err(poison)) = done_events.iter().find_map(Event::outcome) {
            return Self::fail_outputs(out_fulfills, done_events, poison);
        }
        let inputs_len = compiled.inputs.len();
        let mut memory = Vec::with_capacity(captured.len());
        let mut arg_meta = Vec::with_capacity(captured.len());
        for (nth, arg) in captured.iter().enumerate() {
            if arg.taken {
                let what = format!("argument {} is taken over by a result", nth % inputs_len);
                match arg.backing.can_donate_in_place(&what) {
                    Ok(true) => {}
                    Ok(false) => {
                        if !kept.contains(&nth) {
                            kept.push(nth);
                        }
                    }
                    Err(err) => return Self::fail_outputs(out_fulfills, done_events, err),
                }
            }
            let shared = match arg.backing.resolved_handle() {
                Ok(shared) => shared,
                Err(err) => return Self::fail_outputs(out_fulfills, done_events, err),
            };
            memory.push(Arc::clone(shared.memory()));
            arg_meta.push((arg.space, arg.ready.clone()));
        }
        let (outputs, ends) = match with_suspended_dispatch(|| {
            pad_tight_inputs(&backend, &local, inputs_len, needs_pad, &mut memory, &mut arg_meta)?;
            let (outputs, runs) = prepare_runs(
                &backend,
                &compiled,
                &local,
                memory,
                &arg_meta,
                &kept,
                &transfers,
                context,
                run_id,
                &dynamic_extents,
            )?;
            let ends = loaded.run(runs, invocation)?;
            Ok((outputs, ends))
        }) {
            Ok(pair) => pair,
            Err(err) => return Self::fail_outputs(out_fulfills, done_events, err),
        };
        drop(captured);
        for (((dev_outs, dev_fulfills), dev_hidden), (end, done)) in outputs
            .into_iter()
            .zip(out_fulfills)
            .zip(hidden_dim_slots)
            .zip(ends.into_iter().zip(done_events))
        {
            for (hidden_idx, slot) in dev_hidden {
                let _ = slot.set(Arc::clone(&dev_outs[hidden_idx]));
            }
            for (mem, fulfill) in dev_outs.into_iter().zip(dev_fulfills) {
                fulfill.bind_shared_live(mem);
            }
            done.forward_from(&end);
        }
    }
}

fn register_in_flight(launches: &DeviceLaunches, device: i64, launch_id: i32, done: Event) {
    let seq = NEXT_LAUNCH_SEQ.fetch_add(1, Ordering::Relaxed);
    {
        let mut by_dev = lock(launches);
        let queue = by_dev.entry(device).or_default();
        queue.retain(|entry| entry.done.outcome().is_none());
        queue.push_back(InFlightLaunch { seq, launch_id, done: done.clone() });
    }
    let launches_cb = Arc::clone(launches);
    done.on_internal(move |_| {
        let mut by_dev = lock(&launches_cb);
        if let Some(queue) = by_dev.get_mut(&device) {
            queue.retain(|entry| entry.seq != seq);
            if queue.is_empty() {
                by_dev.remove(&device);
            }
        }
    });
}

enum OutputDimSpec {
    Known(u64),
    Device { hidden_idx: usize, shard_start: u64, local_bound: u64 },
}

enum OutputDynPlan {
    Known(Vec<u64>, Vec<usize>),
    Pending(Vec<OutputDimSpec>, Vec<usize>),
}

fn attach_output_dyn_plan(
    buf: Buffer,
    plan: Option<&OutputDynPlan>,
    ready: &Event,
    mut bind_hidden: impl FnMut(usize, HiddenMemSlot),
) -> Buffer {
    match plan {
        Some(OutputDynPlan::Known(unpadded, indices)) => buf.with_dynamic_dims(unpadded.clone(), indices.clone()),
        Some(OutputDynPlan::Pending(specs, indices)) => {
            let sources = specs
                .iter()
                .map(|s| match *s {
                    OutputDimSpec::Known(v) => DimSource::Known(v),
                    OutputDimSpec::Device { hidden_idx, shard_start, local_bound } => {
                        let slot = Arc::new(std::sync::OnceLock::new());
                        bind_hidden(hidden_idx, Arc::clone(&slot));
                        DimSource::DeviceS32 { mem: slot, shard_start, local_bound }
                    }
                })
                .collect();
            buf.with_pending_dynamic_dims(ready.clone(), sources, indices.clone())
        }
        None => buf,
    }
}

type OutputDynMeta = Vec<Vec<Option<OutputDynPlan>>>;

fn pad_tight_inputs(
    backend: &Arc<dyn Backend>,
    local: &[i64],
    inputs_len: usize,
    needs_pad: Vec<Option<(usize, usize)>>,
    memory: &mut [Arc<dyn Memory>],
    arg_meta: &mut [(Space, Event)],
) -> Result<(), Error> {
    for (nth, pad_span) in needs_pad.into_iter().enumerate() {
        let Some((active_bytes, padded_bytes)) = pad_span else {
            continue;
        };
        let device = local[nth / inputs_len];
        let (space, ref ready) = arg_meta[nth];
        let (new_mem, new_ev) = backend.pad_prefix(&memory[nth], active_bytes, padded_bytes, (device, space), ready)?;
        memory[nth] = new_mem;
        arg_meta[nth].1 = new_ev;
    }
    Ok(())
}

type PreparedRuns = (Vec<Vec<Arc<dyn Memory>>>, Vec<Run>);

#[allow(clippy::too_many_arguments)]
fn prepare_runs(
    backend: &Arc<dyn Backend>,
    compiled: &Compiled,
    local: &[i64],
    mut memory: Vec<Arc<dyn Memory>>,
    arg_meta: &[(Space, Event)],
    kept: &[usize],
    transfers: &[Arc<dyn Transfers>],
    context: Option<Arc<crate::ffi::ExecutionContext>>,
    run_id: i64,
    dynamic_extents: &[Vec<u32>],
) -> Result<PreparedRuns, Error> {
    let Compiled { inputs, aliases, results: shapes, .. } = compiled;
    let spaces = &compiled.program.main().spaces;
    let mut dup_ready: Vec<Option<Event>> = if kept.is_empty() { Vec::new() } else { vec![None; memory.len()] };
    for &nth in kept {
        let dev = local[nth / inputs.len()];
        let (space, ref ready) = arg_meta[nth];
        let (dup, ev) = backend.duplicate(&memory[nth], (dev, space), ready)?;
        memory[nth] = dup;
        dup_ready[nth] = Some(ev);
    }
    let mut all_inputs = Some(memory);
    let mut iter = Vec::new().into_iter();
    if local.len() > 1 {
        iter = all_inputs.take().expect("inputs present").into_iter();
    }
    let mut runs = Vec::with_capacity(local.len());
    for (nth, device) in local.iter().enumerate() {
        let own = nth * inputs.len()..(nth + 1) * inputs.len();
        let dev_inputs = all_inputs
            .take()
            .unwrap_or_else(|| iter.by_ref().take(inputs.len()).collect());
        let mut over: Vec<Option<Arc<dyn Memory>>> = vec![None; shapes.len()];
        for (alias, mem) in aliases.iter().zip(&dev_inputs) {
            alias.iter().for_each(|result| over[*result] = Some(Arc::clone(mem)));
        }
        let mut outputs = Vec::with_capacity(over.len());
        for ((over, shape), space) in over.into_iter().zip(shapes).zip(spaces) {
            outputs.push(over.map_or_else(|| backend.allocate(*device, *space, shape.bytes()), Ok)?);
        }
        let after: Vec<Event> = own
            .filter_map(|idx| {
                let ev = dup_ready.get(idx).and_then(Option::as_ref).unwrap_or(&arg_meta[idx].1);
                (!ev.is_ok()).then(|| ev.clone())
            })
            .collect();
        let transfers = transfers.get(nth).cloned();
        let exts = dynamic_extents.get(nth).cloned().unwrap_or_default();
        runs.push(Run {
            inputs: dev_inputs,
            outputs,
            after,
            transfers,
            context: context.clone(),
            run_id,
            dynamic_extents: exts,
        });
    }
    let outputs = runs.iter().map(|run| run.outputs.clone()).collect();
    Ok((outputs, runs))
}

static NEXT_RUN_ID: AtomicI64 = AtomicI64::new(1);

fn next_run_id() -> i64 {
    NEXT_RUN_ID.fetch_add(1, Ordering::Relaxed)
}

/// Copies a tensor between row-major order and any other: `strides` are the bytes from each element to the next along
/// each dimension, from the one at `start`. Calls `copy` with where each run of `count` bytes is in the first and
/// in the second.
/// Returns `(outer, run_bytes)` where dimensions `outer..dims.len()` form one contiguous
/// row-major run of `run_bytes` bytes. Requires `strides.len() == dims.len()` and `!dims.contains(&0)`.
fn contiguous_suffix(element: Element, dims: &[u64], strides: &[i64]) -> (usize, usize) {
    let mut run = element.bytes();
    let mut outer = dims.len();
    while outer > 0 && (strides[outer - 1] == run as i64 || dims[outer - 1] == 1) {
        let Some(next) = usize::try_from(dims[outer - 1]).ok().and_then(|d| run.checked_mul(d)) else {
            break;
        };
        outer -= 1;
        run = next;
    }
    (outer, run)
}

/// Whether `strides` lays out `(element, dims)` as one contiguous row-major byte slice `[0..bytes)`.
pub(crate) fn is_row_major_contiguous(element: Element, dims: &[u64], strides: &[i64]) -> bool {
    if strides.len() != dims.len() {
        return false;
    }
    dims.contains(&0) || contiguous_suffix(element, dims, strides).0 == 0
}

pub(crate) fn strided(
    (element, dims): (Element, &[u64]),
    strides: &[i64],
    mut copy: impl FnMut(usize, isize, usize),
) -> Result<(), Error> {
    if strides.len() != dims.len() {
        return Err(Error::invalid(format!("{} strides for {} dimensions", strides.len(), dims.len())));
    }
    if dims.contains(&0) {
        return Ok(());
    }
    // The inner dimensions that are laid out as here are one run.
    let (outer, run) = contiguous_suffix(element, dims, strides);
    let mut index = vec![0; outer];
    let mut at = 0;
    loop {
        let mut there = 0i64;
        for (&ix, &stride) in index.iter().zip(strides) {
            let ix_i64 = i64::try_from(ix)
                .map_err(|_| Error::invalid(format!("the strides {strides:?} lead outside of any buffer")))?;
            let term = ix_i64
                .checked_mul(stride)
                .ok_or_else(|| Error::invalid(format!("the strides {strides:?} lead outside of any buffer")))?;
            there = there
                .checked_add(term)
                .ok_or_else(|| Error::invalid(format!("the strides {strides:?} lead outside of any buffer")))?;
        }
        let there_isize = isize::try_from(there)
            .map_err(|_| Error::invalid(format!("the strides {strides:?} lead outside of any buffer")))?;
        copy(at, there_isize, run);
        at += run;
        let Some(dim) = (0..outer).rev().find(|dim| index[*dim] + 1 < dims[*dim]) else {
            return Ok(());
        };
        index[dim] += 1;
        index[dim + 1..].fill(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::Host;
    use crate::number::Number;

    fn client() -> Client {
        Client::new(Box::new(Host::new(2)))
    }

    fn floats(client: &Client, dims: &[u64], values: &[f32]) -> Buffer {
        let bytes: Vec<u8> = values.iter().flat_map(|val| val.to_le_bytes()).collect();
        let shape = Shape { element: Element::F32, dims: dims.to_vec() };
        client.buffer(client.devices()[0], Space::Device, shape, &bytes).expect("a buffer")
    }

    fn numbers(buffer: &Buffer) -> Vec<f64> {
        let mut bytes = vec![0; buffer.shape().bytes()];
        buffer.read(0, &mut bytes).expect("its bytes");
        let element = buffer.shape().element;
        bytes.chunks_exact(element.bytes()).map(|bytes| Number::read(element, bytes).float()).collect()
    }

    /// The results of a program for one device, once they are there.
    fn run(program: &Executable, args: &[&Buffer], keep: &[i64]) -> Result<Vec<Buffer>, Error> {
        let (results, done) = program.execute(args, keep, &[])?.remove(0);
        done.wait().map(|()| results)
    }

    fn compiled(client: &Client, name: &str) -> Executable {
        client.compile(&crate::fixtures::read(&format!("{name}.1.27.3.mixed.mlirbc")), &[]).expect(name)
    }

    #[test]
    fn exported_programs_compute_what_they_say() {
        let client = client();
        let run = |name: &str, args: &[&Buffer]| -> Vec<Vec<f64>> {
            self::run(&compiled(&client, name), args, &[]).expect(name).iter().map(numbers).collect()
        };
        assert_eq!(run("add_one", &[&floats(&client, &[3], &[1.0, 2.5, -1.0])]), [[2.0, 3.5, 0.0]]);

        let x: Vec<f32> = (0..20).map(|i| (i as f32 * 7.0) % 11.0 - 5.0).collect();
        let start = client.buffer(0, Space::Device, Shape { element: Element::S32, dims: vec![] }, &1i32.to_le_bytes()).expect("one");
        let found = run("shapes", &[&floats(&client, &[4, 5], &x), &start]);
        // Rows 1 and 2, columns 0 to 2, twice, the second time upside down; padded, turned, and every third taken.
        let slice = [[x[5], x[6], x[7]], [x[10], x[11], x[12]]];
        let rows = [slice[0], slice[1], slice[1], slice[0]];
        let padded = |row: usize, column: usize| if row == 0 || column > 2 { 7.0 } else { rows[row - 1][column] };
        let flat: Vec<f32> = (0..25).map(|i| padded(i % 5, i / 5)).collect();
        let every_third: Vec<f64> = (1..20).step_by(3).map(|i| flat[i].into()).collect();
        assert_eq!(found[0], every_third);
        let largest = |row: &[f32]| (0..5).fold(0, |best, i| if row[i] > row[best] { i } else { best }) as f64;
        assert_eq!(found[1], x.chunks(5).map(largest).collect::<Vec<_>>());
        assert_eq!(found[2], x.iter().map(|val| f64::from(val.abs().trunc())).collect::<Vec<_>>());
        let updated = |i: usize| if i / 5 < 2 && (1..4).contains(&(i % 5)) { slice[i / 5][i % 5 - 1] } else { x[i] };
        assert_eq!(found[3], (0..20).map(|i| updated(i).into()).collect::<Vec<f64>>());

        let three = client.buffer(0, Space::Device, Shape { element: Element::S32, dims: vec![] }, &3i32.to_le_bytes()).expect("three");
        assert_eq!(run("loop", &[&three]), [[(0..5).fold(3, |c, i| c * 2 + i).into()]]);
        assert_eq!(
            run("consts", &[&floats(&client, &[2, 2], &[1.0; 4])]),
            [vec![f64::INFINITY; 4], vec![1.0, 0.0, 1.0], vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]
        );
    }

    /// `loss_grad` returns a loss and its gradient, which has to be how the loss changes.
    #[test]
    fn a_gradient_is_that_of_its_loss() {
        let client = client();
        let program = compiled(&client, "loss_grad");
        let values = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|i| ((i * 37 % 17) as f32 - 8.0) * scale).collect() };
        let (w, x, y) = (values(12, 0.05), values(20, 0.1), values(15, 0.02));
        let run = |w: &[f32]| -> Vec<Vec<f64>> {
            let args = [&floats(&client, &[4, 3], w), &floats(&client, &[5, 4], &x), &floats(&client, &[5, 3], &y)];
            self::run(&program, &args, &[]).expect("a result").iter().map(numbers).collect()
        };
        let gradient = &run(&w)[1];
        for i in 0..w.len() {
            let moved = |by: f32| {
                let mut w = w.clone();
                w[i] += by;
                run(&w)[0][0]
            };
            let slope = (moved(0.01) - moved(-0.01)) / 0.02;
            assert!((slope - gradient[i]).abs() < 1e-4, "{i}: {slope} is not {}", gradient[i]);
        }
    }

    /// A module whose main maps `%a`, which its first result may take over, to `results`.
    fn taking_over(body: &str, results: &str, count: usize) -> String {
        let ty = "tensor<4xf32>";
        let types = vec![ty; count].join(", ");
        format!(
            "\"builtin.module\"() ({{
               \"func.func\"() <{{sym_name = \"main\", function_type = ({ty}) -> ({types}),
                                  arg_attrs = [{{tf.aliasing_output = 0 : i32}}]}}> ({{
                 ^bb0(%a: {ty}):
                 {body}
                 \"func.return\"({results}) : ({types}) -> ()
               }}) : () -> ()
             }}) : () -> ()"
        )
    }

    #[test]
    fn a_result_takes_over_its_argument_only_where_that_is_right() {
        let client = client();
        let negate = |from: &str, to: &str| {
            format!("{to} = \"stablehlo.negate\"({from}) : (tensor<4xf32>) -> tensor<4xf32>\n")
        };
        let first = [1.0f32, 2.0, 3.0, 4.0];
        let minus: Vec<f64> = first.iter().map(|val| -f64::from(*val)).collect();
        let plus: Vec<f64> = first.iter().map(|val| f64::from(*val)).collect();
        // The argument is read only before the result is written; read by the same operation; read after it; returned.
        let cases = [
            (negate("%a", "%b") + &negate("%b", "%c") + &negate("%c", "%r"), "%r", vec![&minus], true),
            (negate("%a", "%r"), "%r", vec![&minus], false),
            (negate("%a", "%b") + &negate("%b", "%c") + &negate("%c", "%r") + &negate("%a", "%s"), "%r, %s",
                vec![&minus, &minus], false),
            (negate("%a", "%b") + &negate("%b", "%c") + &negate("%c", "%r"), "%r, %a", vec![&minus, &plus], false),
        ];
        for (body, results, want, shares) in cases {
            let program = client.compile(taking_over(&body, results, want.len()).as_bytes(), &[]).expect(&body);
            assert_eq!(program.compiled().aliases, [shares.then_some(0)], "{body}");
            for keep in [&[][..], &[0]] {
                let arg = floats(&client, &[4], &first);
                let found = run(&program, &[&arg], keep).expect(&body);
                assert_eq!(found.iter().map(numbers).collect::<Vec<_>>().iter().collect::<Vec<_>>(), want, "{body}");
                assert_eq!(arg.is_deleted(), shares && keep.is_empty());
                if !arg.is_deleted() {
                    assert_eq!(numbers(&arg), plus);
                }
            }
        }
    }

    /// Whoever comes second finds it gone, and whoever reads it at that time finds it whole.
    #[test]
    fn one_program_takes_an_argument_over_while_others_want_it() {
        let client = client();
        let twice = "\"stablehlo.add\"(%a, %a) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>\n";
        let takes = |last: &str| {
            let body = format!("%b = {twice} %r = \"stablehlo.{last}\"(%b) : (tensor<4xf32>) -> tensor<4xf32>\n");
            client.compile(taking_over(&body, "%r", 1).as_bytes(), &[]).expect(last)
        };
        let (negate, sqrt) = (takes("negate"), takes("sqrt"));
        let first = [2.0f32, 8.0, 18.0, 32.0];
        let given: Vec<f64> = first.iter().map(|val| f64::from(*val)).collect();
        for _ in 0..200 {
            let arg = floats(&client, &[4], &first);
            let start = std::sync::Barrier::new(3);
            let run = |program: &Executable| {
                start.wait();
                self::run(program, &[&arg], &[]).map(|found| numbers(&found[0]))
            };
            let (minus, root, read) = std::thread::scope(|scope| {
                let (minus, root) = (scope.spawn(|| run(&negate)), scope.spawn(|| run(&sqrt)));
                start.wait();
                let mut bytes = [0; 16];
                let read = arg.read(0, &mut bytes).map(|()| bytes);
                (minus.join().expect("no panic"), root.join().expect("no panic"), read)
            });
            assert!(minus.is_ok() != root.is_ok());
            if let Ok(found) = minus {
                assert_eq!(found, [-4.0, -16.0, -36.0, -64.0]);
            }
            if let Ok(found) = root {
                assert_eq!(found, [2.0, 4.0, 6.0, 8.0]);
            }
            if let Ok(bytes) = read {
                let read = bytes.as_chunks::<4>().0.iter().map(|bytes| Number::read(Element::F32, bytes).float());
                assert_eq!(read.collect::<Vec<_>>(), given);
            }
            assert!(arg.is_deleted() && arg.ready().wait().is_err());
        }
    }

    /// A result has its own shape and type in the memory of an argument that has others.
    #[test]
    fn a_result_takes_over_an_argument_of_another_shape() {
        let client = client();
        let add = "%b = \"stablehlo.add\"(%a, %a) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>\n";
        let cases = [("reshape", "tensor<2x2xf32>", Element::F32, vec![2, 2]), ("bitcast_convert", "tensor<4xi32>", Element::S32, vec![4])];
        for (op, ty, element, dims) in cases {
            let body = format!("{add} %r = \"stablehlo.{op}\"(%b) : (tensor<4xf32>) -> {ty}\n");
            let code = taking_over(&body, "%r", 1).replace("-> (tensor<4xf32>),", &format!("-> ({ty}),"));
            let code = code.replace("\"func.return\"(%r) : (tensor<4xf32>)", &format!("\"func.return\"(%r) : ({ty})"));
            let program = client.compile(code.as_bytes(), &[]).expect(op);
            assert_eq!(program.compiled().aliases, [Some(0)]);
            let wanted = Shape { element, dims };
            assert_eq!(program.outputs(), std::slice::from_ref(&wanted));
            let found = run(&program, &[&floats(&client, &[4], &[0.5, 1.0, 1.5, 2.0])], &[]).expect(op);
            assert_eq!(found[0].shape(), &wanted);
            let mut bytes = [0; 16];
            found[0].read(0, &mut bytes).expect("its bytes");
            let read = bytes.as_chunks::<4>().0.iter().map(|bytes| Number::read(Element::F32, bytes).float());
            assert_eq!(read.collect::<Vec<_>>(), [1.0, 2.0, 3.0, 4.0]);
        }
    }

    /// A branch may use what is around it in a function that is called more than once, and what a call returned.
    #[test]
    fn branches_use_the_values_of_the_call_they_are_in() {
        let client = client();
        let (flag, ty) = ("tensor<i1>", "tensor<2xf32>");
        let module = format!(
            "\"builtin.module\"() ({{
               \"func.func\"() <{{sym_name = \"main\", function_type = ({flag}, {ty}, {ty}) -> ({ty}, {ty}, {ty})}}> ({{
                 ^bb0(%p: {flag}, %x: {ty}, %y: {ty}):
                 %a = \"func.call\"(%p, %x, %y) <{{callee = @choose}}> : ({flag}, {ty}, {ty}) -> {ty}
                 %b = \"func.call\"(%p, %y, %a) <{{callee = @choose}}> : ({flag}, {ty}, {ty}) -> {ty}
                 %c = \"stablehlo.if\"(%p) ({{
                   %n = \"stablehlo.negate\"(%b) : ({ty}) -> {ty}
                   \"stablehlo.return\"(%n) : ({ty}) -> ()
                 }}, {{ \"stablehlo.return\"(%a) : ({ty}) -> () }}) : ({flag}) -> {ty}
                 \"func.return\"(%a, %b, %c) : ({ty}, {ty}, {ty}) -> ()
               }}) : () -> ()
               \"func.func\"() <{{sym_name = \"choose\", function_type = ({flag}, {ty}, {ty}) -> ({ty})}}> ({{
                 ^bb0(%p: {flag}, %x: {ty}, %y: {ty}):
                 %m = \"stablehlo.negate\"(%y) : ({ty}) -> {ty}
                 %r = \"stablehlo.if\"(%p) ({{ \"stablehlo.return\"(%x) : ({ty}) -> () }}, {{
                   \"stablehlo.return\"(%m) : ({ty}) -> ()
                 }}) : ({flag}) -> {ty}
                 \"func.return\"(%r) : ({ty}) -> ()
               }}) : () -> ()
             }}) : () -> ()"
        );
        let program = client.compile(module.as_bytes(), &[]).expect("a program");
        let (x, y) = (floats(&client, &[2], &[1.0, 2.0]), floats(&client, &[2], &[3.0, 4.0]));
        let run = |flag: u8| -> Vec<Vec<f64>> {
            let flag = client.buffer(0, Space::Device, Shape { element: Element::Pred, dims: vec![] }, &[flag]).expect("a flag");
            self::run(&program, &[&flag, &x, &y], &[]).expect("results").iter().map(numbers).collect()
        };
        assert_eq!(run(1), [[1.0, 2.0], [3.0, 4.0], [-3.0, -4.0]]);
        assert_eq!(run(0), [[-3.0, -4.0], [3.0, 4.0], [-3.0, -4.0]]);
    }

    /// What a call returns may be what a call in it returns, its own argument, or a constant.
    #[test]
    fn calls_return_what_they_were_given_or_got() {
        let client = client();
        let ty = "tensor<2xf32>";
        let function = |name: &str, results: usize, body: &str| {
            let types = vec![ty; results].join(", ");
            format!(
                "\"func.func\"() <{{sym_name = \"{name}\", function_type = ({ty}) -> ({types})}}> ({{
                   ^bb0(%a: {ty}):
                   {body} : ({types}) -> ()
                 }}) : () -> ()\n"
            )
        };
        let call = |name: &str| format!("\"func.call\"(%a) <{{callee = @{name}}}> : ({ty}) -> ({ty}, {ty}, {ty})\n");
        let inner = format!(
            "%n = \"stablehlo.negate\"(%a) : ({ty}) -> {ty}
             %c = \"stablehlo.constant\"() <{{value = dense<7.0> : {ty}}}> : () -> {ty}
             \"func.return\"(%n, %a, %c)"
        );
        let outer = format!("%r:3 = {} \"func.return\"(%r#0, %r#1, %r#2)", call("inner"));
        let main = format!("%r:3 = {} \"func.return\"(%r#2, %r#0, %r#1, %r#0)", call("outer"));
        let functions = function("main", 4, &main) + &function("outer", 3, &outer) + &function("inner", 3, &inner);
        let module = format!("\"builtin.module\"() ({{ {functions} }}) : () -> ()");
        let program = client.compile(module.as_bytes(), &[]).expect("a program");
        let found = run(&program, &[&floats(&client, &[2], &[1.0, 2.0])], &[]).expect("results");
        let found: Vec<Vec<f64>> = found.iter().map(numbers).collect();
        assert_eq!(found, [[7.0, 7.0], [-1.0, -2.0], [1.0, 2.0], [-1.0, -2.0]]);
    }

    /// JAX's memory kinds: a program whose argument and result are in the host's pinned memory, which it moves to the
    /// device's and back as it says, takes a tensor there and gives one there, and either moves to the device's own.
    #[test]
    fn a_program_takes_and_gives_tensors_in_the_hosts_pinned_memory() {
        let client = client();
        let program = crate::fixtures::read("pinned.generic.mlir");
        let program = client.compile(&program, &[]).expect("a program");
        assert_eq!(program.spaces(), (vec![Space::PinnedHost], &[Space::PinnedHost][..]));
        let bytes: Vec<u8> = [1.0f32, 2.0, 3.0].iter().flat_map(|val| val.to_le_bytes()).collect();
        let shape = Shape { element: Element::F32, dims: vec![3] };
        let given = client.buffer(0, Space::PinnedHost, shape, &bytes).expect("a buffer");
        let (results, end) = program.execute(&[&given], &[], &[]).expect("a run").remove(0);
        end.wait().expect("results");
        assert_eq!((results[0].space(), numbers(&results[0])), (Space::PinnedHost, vec![2.0, 4.0, 6.0]));
        let back = results[0].copy_to(0, Space::Device).expect("a copy");
        assert_eq!((back.space(), numbers(&back)), (Space::Device, vec![2.0, 4.0, 6.0]));
        // A synchronous read may release its own source in the callback.
        let back = Arc::new(back);
        let source = back.clone();
        back.read_then(4, 4, Box::new(move |bytes| {
            source.delete();
            assert_eq!(bytes, 4.0f32.to_le_bytes());
        })).unwrap().wait().unwrap();
        assert!(back.is_deleted());
    }

    /// What a test's host was sent, by channel, and gives back on each channel it is asked for.
    struct Recorder {
        sent: Mutex<Vec<(i64, Vec<f32>)>>,
        input: Arc<Buffer>,
        donate: Option<Executable>,
    }

    impl Transfers for Recorder {
        fn send(&self, channel: i64, bytes: &[u8]) -> Result<(), Error> {
            // The input is used again after the callback by the add.
            if let Some(program) = &self.donate {
                let answer = run(program, &[&self.input], &[])?;
                assert_eq!(numbers(&answer[0]), [-1.0, -2.0, -3.0, -4.0]);
            } else {
                self.input.delete();
            }
            let values = bytes.as_chunks::<4>().0.iter().map(|word| f32::from_le_bytes(*word));
            lock(&self.sent).push((channel, values.collect()));
            Ok(())
        }

        fn receive(&self, channel: i64, into: &mut [u8]) -> Result<(), Error> {
            if lock(&self.sent).is_empty() {
                return Err(Error::internal("the receive overtook its send"));
            }
            let given: Vec<u8> = (0..into.len() / 4).flat_map(|nth| (channel as f32 * 10.0 + nth as f32).to_le_bytes()).collect();
            into.copy_from_slice(&given);
            Ok(())
        }
    }

    /// A program that hands a tensor to the host and takes one back, in order, as JAX does for a callback on a TPU,
    /// calls what it runs with for each, and computes on with what the host gave; one run without that is refused.
    #[test]
    fn a_program_sends_to_the_host_and_receives_from_it_in_order() {
        let client = client();
        let (row, token) = ("tensor<4xf32>", "!stablehlo.token");
        let handle = |id: u32, kind: u32| format!("channel_handle = #stablehlo.channel_handle<handle = {id}, type = {kind}>");
        let module = format!(
            "\"builtin.module\"() ({{
               \"func.func\"() <{{sym_name = \"main\", function_type = ({row}) -> {row}}}> ({{
                 ^bb0(%x: {row}):
                 %t0 = \"stablehlo.create_token\"() : () -> {token}
                 %t1 = \"stablehlo.send\"(%x, %t0) <{{{}, is_host_transfer = true}}> : ({row}, {token}) -> {token}
                 %y:2 = \"stablehlo.recv\"(%t1) <{{{}, is_host_transfer = true}}> : ({token}) -> ({row}, {token})
                 %z = \"stablehlo.add\"(%x, %y#0) : ({row}, {row}) -> {row}
                 \"func.return\"(%z) : ({row}) -> ()
               }}) : () -> ()
             }}) : () -> ()",
            handle(1, 2),
            handle(2, 3),
        );
        let program = client.compile(module.as_bytes(), &[]).expect("a program");
        let input = || Arc::new(floats(&client, &[4], &[1.0, 2.0, 3.0, 4.0]));
        assert!(run(&program, &[&input()], &[]).is_err());
        let negate = |a: &str, b: &str| format!("{b} = \"stablehlo.negate\"({a}) : ({row}) -> {row}\n");
        let body = negate("%a", "%b") + &negate("%b", "%c") + &negate("%c", "%d");
        let nested = client.compile(taking_over(&body, "%d", 1).as_bytes(), &[]).unwrap();
        for donate in [None, Some(nested)] {
            let given = input();
            let host = Arc::new(Recorder { sent: Mutex::default(), input: given.clone(), donate });
            let transfers: [Arc<dyn Transfers>; 1] = [host.clone()];
            let (results, end) = program.execute(&[&given], &[], &transfers).expect("a run").remove(0);
            end.wait().expect("results");
            assert_eq!(numbers(&results[0]), [21.0, 23.0, 25.0, 27.0]);
            assert_eq!(*lock(&host.sent), [(1, vec![1.0, 2.0, 3.0, 4.0])]);
            assert!(given.is_deleted());
        }
    }

    #[test]
    fn what_cannot_run_says_why() {
        let client = client();
        let refused = |name: &str| {
            let code = crate::fixtures::read(&format!("{name}.1.27.3.mixed.mlirbc"));
            client.compile(&code, &[]).err().expect(name)
        };
        // It is for eight devices.
        assert_eq!(refused("sharded").code, crate::Code::InvalidArgument);
        let program = compiled(&client, "add_one");
        let good = floats(&client, &[3], &[0.0; 3]);
        assert!(program.execute(&[], &[], &[]).is_err());
        assert!(program.execute(&[&floats(&client, &[4], &[0.0; 4])], &[], &[]).is_err());
        let elsewhere = good.copy_to(client.devices()[1], Space::Device).expect("a copy");
        assert!(program.execute(&[&elsewhere], &[], &[]).is_err());
        let apart = good.copy_to(good.device(), good.space()).expect("a copy in its own memory");
        let other = self::client();
        assert!(program.execute(&[&floats(&other, &[3], &[0.0; 3])], &[], &[]).is_err());
        good.delete();
        assert_eq!(numbers(&apart), [0.0; 3]);
        assert_eq!(program.execute(&[&good], &[], &[]).err().expect("an error").code, crate::Code::FailedPrecondition);
        program.delete();
        assert!(program.execute(&[&elsewhere], &[], &[]).is_err());
    }

    #[test]
    fn events_call_back_once_and_wake_whoever_waits() {
        struct Recording(Mutex<Vec<isize>>);
        impl Producer for Recording {
            fn wait_on(&self, stream: ExternalStream<'_>) -> Result<(), Error> {
                lock(&self.0).push(stream.handle());
                Ok(())
            }
        }
        let recording = Arc::new(Recording(Mutex::default()));
        let event = Event::from_producer(recording.clone());
        event.wait_on(ExternalStream(&17)).unwrap();
        event.wait_on(ExternalStream(&0)).unwrap();
        assert_eq!(*lock(&recording.0), [17, 0]);
        let lifetime = Arc::downgrade(&recording);
        drop(recording);
        let calls = Arc::new(Mutex::new(Vec::new()));
        let note = |event: &Event| {
            let calls = Arc::clone(&calls);
            event.on_over(move |outcome| calls.lock().expect("no panic").push(outcome.is_ok()));
        };
        note(&event);
        assert!(event.outcome().is_none());
        let waiting = std::thread::spawn({
            let event = event.clone();
            move || event.wait()
        });
        assert!(event.set(Err(Error::invalid("no"))));
        assert!(!event.set(Ok(())));
        assert!(lifetime.upgrade().is_none());
        assert_eq!(event.wait_on(ExternalStream(&0)), Err(Error::invalid("no")));
        note(&event);
        assert!(waiting.join().expect("no panic").is_err());
        assert_eq!(*calls.lock().expect("no panic"), [false, false]);

        // Chained pending events (`outer <- mid <- late_producer`) block `wait_on` until a stream
        // producer attaches, then immediately forward to the producer without awaiting GPU completion;
        // a failed pending event propagates its error to waiting stream consumers.
        let mid = Event::default();
        let outer = Event::default();
        outer.forward_from(&mid);
        let late_rec = Arc::new(Recording(Mutex::default()));
        let late_src = Event::from_producer(late_rec.clone());
        let attached = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let waiter = std::thread::spawn({
            let outer = outer.clone();
            let attached = Arc::clone(&attached);
            move || {
                outer.wait_on(ExternalStream(&42))?;
                assert!(attached.load(Ordering::Acquire), "wait_on must wait until producer attaches");
                Ok::<(), Error>(())
            }
        });
        outer.wait_until_stream_waiter_blocked();
        attached.store(true, Ordering::Release);
        mid.forward_from(&late_src);
        waiter.join().expect("no panic").expect("forwarded producer must satisfy wait_on");
        assert_eq!(*lock(&late_rec.0), [42]);
        assert!(late_src.outcome().is_none(), "wait_on must not block on GPU completion once producer attaches");
        assert!(late_src.set(Ok(())));
        assert_eq!(outer.wait(), Ok(()));

        let failing = Event::default();
        let fail_waiter = std::thread::spawn({
            let failing = failing.clone();
            move || failing.wait_on(ExternalStream(&99))
        });
        failing.wait_until_stream_waiter_blocked();
        assert!(failing.set(Err(Error::invalid("dep failed"))));
        assert_eq!(fail_waiter.join().expect("no panic"), Err(Error::invalid("dep failed")));

        // Reentrancy: register an external `on_over` on `root` BEFORE forwarding `root -> hop1 -> hop2`.
        // When `root` fails, `root`'s callback calling `wait_on` on `hop1` and `hop2` must observe the
        // error immediately without deadlocking behind queued forwarding callbacks.
        let root = Event::default();
        let hop1 = Event::default();
        let hop2 = Event::default();
        let reentrant_seen = Arc::new(Mutex::new(Vec::new()));
        let seen_cb = Arc::clone(&reentrant_seen);
        let (hop1_cb, hop2_cb) = (hop1.clone(), hop2.clone());
        root.on_over(move |_| {
            lock(&seen_cb).push(hop1_cb.wait_on(ExternalStream(&7)));
            lock(&seen_cb).push(hop2_cb.wait_on(ExternalStream(&8)));
        });
        hop1.forward_from(&root);
        hop2.forward_from(&hop1);
        assert!(root.set(Err(Error::invalid("reentrant err"))));
        assert_eq!(
            *lock(&reentrant_seen),
            vec![Err(Error::invalid("reentrant err")), Err(Error::invalid("reentrant err"))]
        );

        // Non-inline `Event::dispatch` (CUDA `Ends` model): deferred submissions and host-read
        // deliveries must NOT execute on the `dispatch` thread — they route through `send` in
        // submit -> delivery -> user order, while inline `Event::set` drains submit + delivery
        // (and their nested completions) before external `on_over` callbacks can await them.
        let ends_ev = Event::default();
        let submit_done = Event::default();
        let deliver_done = Event::default();
        let on_over_ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let submit_done_cb = submit_done.clone();
        let deliver_done_cb = deliver_done.clone();
        let on_over_ran_cb = Arc::clone(&on_over_ran);
        ends_ev.on_over(move |_| {
            on_over_ran_cb.store(true, Ordering::Release);
        });
        ends_ev.on_internal(move |_| {
            let s = submit_done_cb.clone();
            let d = deliver_done_cb.clone();
            enqueue_submit(Box::new(move || {
                s.set(Ok(()));
            }));
            enqueue_delivery(Box::new(move || {
                assert!(submit_done_cb.is_ok(), "submit must be dispatched ahead of delivery");
                d.set(Ok(()));
            }));
        });
        let mut dispatched: Vec<Release> = Vec::new();
        assert!(ends_ev.dispatch(Ok(()), |call| dispatched.push(call)));
        // Neither submission, delivery, nor external callback ran on the `dispatch` thread.
        assert!(submit_done.outcome().is_none());
        assert!(deliver_done.outcome().is_none());
        assert!(!on_over_ran.load(Ordering::Acquire));
        assert_eq!(dispatched.len(), 3);
        for job in dispatched {
            job();
        }
        assert!(submit_done.is_ok() && deliver_done.is_ok() && on_over_ran.load(Ordering::Acquire));

        // Inline `Event::set(Ok)`: external `on_over` registered FIRST awaits both the deferred
        // submission event AND the host-read delivery event without deadlocking.
        let inline_ev = Event::default();
        let inline_sub = Event::default();
        let inline_del = Event::default();
        let awaited = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (sub_wait, del_wait, awaited_cb) = (inline_sub.clone(), inline_del.clone(), Arc::clone(&awaited));
        inline_ev.on_over(move |_| {
            sub_wait.wait().expect("deferred submission must finish before OnReady");
            del_wait.wait().expect("delivery must finish before OnReady");
            awaited_cb.store(true, Ordering::Release);
        });
        inline_ev.on_internal(move |_| {
            let s = inline_sub.clone();
            let d = inline_del.clone();
            enqueue_submit(Box::new(move || {
                s.set(Ok(()));
            }));
            enqueue_delivery(Box::new(move || {
                assert!(inline_sub.is_ok(), "sibling submit must finish before delivery");
                d.set(Ok(()));
            }));
        });
        assert!(inline_ev.set(Ok(())));
        assert!(awaited.load(Ordering::Acquire));

        // Suspended-frame isolation: inside a synchronous host `read_then(A)` callback triggered
        // by completing pending H2D `A`, completing an independent pending H2D `B` with a pending
        // `C = copy_to(B)` must publish `C` immediately (not queue `C` behind the active `then`),
        // and a nested `Event::dispatch` with its own `send` executor must honor that executor.
        let c = client();
        let dev0 = c.devices()[0];
        let dev1 = c.devices()[1];
        let shape = Shape { element: Element::F32, dims: vec![2] };
        let mgr_a = c.create_async_h2d_manager(dev0, Space::Device, vec![shape.clone()]);
        let buf_a = mgr_a.retrieve_buffer(0).unwrap();
        let mgr_b = c.create_async_h2d_manager(dev0, Space::Device, vec![shape]);
        let buf_b = mgr_b.retrieve_buffer(0).unwrap();
        let buf_c = buf_b.copy_to(dev1, Space::Device).unwrap();
        let c_ready = buf_c.ready();
        let seen_outcome = Arc::new(Mutex::new(None));
        let seen_nested_send = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let seen_outcome_cb = Arc::clone(&seen_outcome);
        let seen_nested_cb = Arc::clone(&seen_nested_send);
        let bytes_a: Vec<u8> = [1.0f32, 2.0].into_iter().flat_map(f32::to_le_bytes).collect();
        let bytes_a_want = bytes_a.clone();
        let bytes_b: Vec<u8> = [3.0f32, 4.0].into_iter().flat_map(f32::to_le_bytes).collect();
        let read_ev = buf_a
            .read_then(
                0,
                8,
                Box::new(move |got| {
                    assert_eq!(got, bytes_a_want.as_slice());
                    mgr_b.transfer_data(0, 0, &bytes_b, true).unwrap();
                    *lock(&seen_outcome_cb) = c_ready.outcome();
                    assert_eq!(c_ready.wait(), Ok(()));
                    // Nested custom-executor `dispatch` honors its own `send` even during a callback.
                    let custom = Event::default();
                    let custom_ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
                    let custom_ran_cb = Arc::clone(&custom_ran);
                    custom.on_over(move |_| custom_ran_cb.store(true, Ordering::Release));
                    let mut custom_jobs = Vec::new();
                    custom.dispatch(Ok(()), |job| custom_jobs.push(job));
                    assert!(!custom_ran.load(Ordering::Acquire));
                    assert_eq!(custom_jobs.len(), 1);
                    custom_jobs.pop().unwrap()();
                    seen_nested_cb.store(custom_ran.load(Ordering::Acquire), Ordering::Release);
                }),
            )
            .unwrap();
        mgr_a.transfer_data(0, 0, &bytes_a, true).unwrap();
        assert_eq!(read_ev.wait(), Ok(()));
        assert_eq!(*lock(&seen_outcome), Some(Ok(())));
        assert!(seen_nested_send.load(Ordering::Acquire));
        assert_eq!(numbers(&buf_c), vec![3.0, 4.0]);
    }

    #[test]
    fn strides_say_where_each_element_is() {
        let places = |dims: &[u64], strides: &[i64]| {
            let mut found = Vec::new();
            strided((Element::S16, dims), strides, |at, there, count| found.push((at, there, count))).map(|()| found)
        };
        assert_eq!(places(&[2, 3], &[6, 2]), Ok(vec![(0, 0, 12)]));
        assert_eq!(places(&[2, 3], &[8, 2]), Ok(vec![(0, 0, 6), (6, 8, 6)]));
        assert_eq!(places(&[2, 2], &[2, 4]), Ok(vec![(0, 0, 2), (2, 4, 2), (4, 2, 2), (6, 6, 2)]));
        assert_eq!(places(&[2], &[-2]), Ok(vec![(0, 0, 2), (2, -2, 2)]));
        assert_eq!(places(&[0, 3], &[1, 1]), Ok(vec![]));
        assert_eq!(places(&[], &[]), Ok(vec![(0, 0, 2)]));
        assert!(places(&[2], &[]).is_err());
    }

    #[test]
    fn per_device_memory_limits_govern_assigned_compile_deserialize_and_oom_ordinal() {
        let opts_for = |devices: &[u8]| -> Vec<u8> {
            let mut assignment = vec![0x08, 1, 0x10, devices.len() as u8];
            for &d in devices {
                assignment.extend_from_slice(&[0x1a, 2, 0x08, d]);
            }
            let mut build = vec![0x20, 1, 0x28, devices.len() as u8, 0x4a, assignment.len() as u8];
            build.extend_from_slice(&assignment);
            let mut msg = vec![0x1a, build.len() as u8];
            msg.extend_from_slice(&build);
            msg
        };
        let mlir = br#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<256xf32>) -> tensor<256xf32>}> ({
          ^bb0(%x: tensor<256xf32>):
            %y = "stablehlo.add"(%x, %x) : (tensor<256xf32>, tensor<256xf32>) -> tensor<256xf32>
            "func.return"(%y) : (tensor<256xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;

        // GPU 0 has only 128 B free, GPU 1 has 1 MiB free, global min is 128 B.
        let mut host = Host::new(2);
        host.target_mut().memory = Some(128);
        host.target_mut().device_memory.insert(0, 128);
        host.target_mut().device_memory.insert(1, 1 << 20);
        let client = Client::new(Box::new(host));

        // Compiling explicitly for GPU 1 succeeds and executes on GPU 1 despite GPU 0's 128 B limit.
        let on_dev1 = client.compile(mlir, &opts_for(&[1])).expect("compile on GPU 1 with 1 MiB must succeed");
        assert_eq!(on_dev1.devices(), &[1]);
        let payload = on_dev1.serialize().expect("serialize GPU 1 executable");
        let x1 = client
            .buffer(1, Space::Device, Shape { element: Element::F32, dims: vec![256] }, &[0u8; 1024])
            .expect("buffer on GPU 1");
        let (out1, done1) = on_dev1.execute(&[&x1], &[], &[]).unwrap().remove(0);
        done1.wait().unwrap();
        assert_eq!(out1[0].device(), 1);

        // Compiling for GPU 0 (or default) refuses with ResourceExhausted citing ordinal 0.
        for raw_opts in [opts_for(&[0]), Vec::new()] {
            let err = client.compile(mlir, &raw_opts).err().expect("GPU 0 must refuse over 128 B");
            assert_eq!(err.code, crate::Code::ResourceExhausted);
            let (ord, req, is_host, alloc) =
                crate::options::read_memory_allocation_failure(&err.payloads[0].1).expect("valid payload");
            assert_eq!((ord, is_host, alloc.as_str()), (0, false, "rime"));
            assert!(req >= 2048);
        }

        // Deserializing GPU 1's executable onto GPU 1 fits; onto GPU 0 detects 128 B limit and refuses with ord 0.
        let reloaded1 = client.deserialize(&payload, Some(&opts_for(&[1]))).expect("deserialize onto GPU 1 fits");
        assert_eq!(reloaded1.devices(), &[1]);
        let err0 = client.deserialize(&payload, Some(&opts_for(&[0]))).err().expect("deserialize onto GPU 0 must refuse");
        assert_eq!(err0.code, crate::Code::ResourceExhausted);
        let (ord0, _, _, _) = crate::options::read_memory_allocation_failure(&err0.payloads[0].1).unwrap();
        assert_eq!(ord0, 0);

        // Invalid device assignment fails upfront before compilation on both live and offline paths
        // (never returning a spurious ResourceExhausted from a tight default device limit).
        let bad = client.compile(mlir, &opts_for(&[9])).err().expect("unknown device must fail");
        assert_eq!(bad.code, crate::Code::InvalidArgument);
        let bad_offline = Executable::compile_offline(client.backend().target(), mlir, &opts_for(&[9]))
            .err()
            .expect("offline compile on unknown device must fail upfront");
        assert_eq!(bad_offline.code, crate::Code::InvalidArgument);
        let ok_offline = Executable::compile_offline(client.backend().target(), mlir, &opts_for(&[1]))
            .expect("offline compile on GPU 1 with 1 MiB must succeed");
        assert_eq!(ok_offline.devices(), &[1]);

        // When GPU 0 has 1 MiB and GPU 1 has 128 B, a 2-partition compile on [0, 1] cites the limiting GPU (ord 1).
        let sharded_mlir = br#""builtin.module"() ({
          "sdy.mesh"() <{mesh = #sdy.mesh<["d"=2]>, sym_name = "m"}> : () -> ()
          "func.func"() <{sym_name = "main", function_type = (tensor<512xf32>) -> tensor<512xf32>}> ({
          ^bb0(%x: tensor<512xf32>):
            %y = "sdy.manual_computation"(%x) <{
              in_shardings = #sdy.sharding_per_value<[<@m, [{"d"}]>]>,
              manual_axes = #sdy<manual_axes{"d"}>,
              out_shardings = #sdy.sharding_per_value<[<@m, [{"d"}]>]>}> ({
            ^bb0(%a: tensor<256xf32>):
              %s = "stablehlo.add"(%a, %a) : (tensor<256xf32>, tensor<256xf32>) -> tensor<256xf32>
              "sdy.return"(%s) : (tensor<256xf32>) -> ()
            }) : (tensor<512xf32>) -> tensor<512xf32>
            "func.return"(%y) : (tensor<512xf32>) -> ()
          }) : () -> ()
        }) {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = 1 : i32} : () -> ()"#;
        let mut host_flip = Host::new(2);
        host_flip.target_mut().memory = Some(128);
        host_flip.target_mut().device_memory.insert(0, 1 << 20);
        host_flip.target_mut().device_memory.insert(1, 128);
        let client_flip = Client::new(Box::new(host_flip));
        let err_both = client_flip
            .compile(sharded_mlir, &opts_for(&[0, 1]))
            .err()
            .expect("2-partition compile limited by GPU 1 must refuse");
        assert_eq!(err_both.code, crate::Code::ResourceExhausted);
        let (ord_lim, _, _, _) = crate::options::read_memory_allocation_failure(&err_both.payloads[0].1).unwrap();
        assert_eq!(ord_lim, 1, "OOM payload must report limiting local GPU ordinal 1, not 0");
    }

    #[test]
    fn event_fast_path_and_execute_with_repeated_and_kept_arguments() {
        let ok = Event::over(Ok(()));
        assert!(ok.is_ok());
        assert_eq!(ok.outcome(), Some(Ok(())));
        assert_eq!(ok.wait(), Ok(()));
        let seen = Arc::new(Mutex::new(None));
        let seen_ok = Arc::clone(&seen);
        ok.on_over(move |res| *lock(&seen_ok) = Some(res));
        assert_eq!(*lock(&seen), Some(Ok(())));

        let err_ev = Event::over(Err(Error::invalid("boom")));
        assert!(!err_ev.is_ok());
        assert_eq!(err_ev.outcome(), Some(Err(Error::invalid("boom"))));
        assert_eq!(err_ev.wait(), Err(Error::invalid("boom")));

        let pending = Event::default();
        assert!(!pending.is_ok());
        assert_eq!(pending.outcome(), None);
        let cb_res = Arc::new(Mutex::new(None));
        let cb_slot = Arc::clone(&cb_res);
        pending.on_over(move |res| *lock(&cb_slot) = Some(res));
        assert!(pending.set(Ok(())));
        assert!(!pending.set(Err(Error::invalid("late"))));
        assert!(pending.is_ok());
        assert_eq!(pending.outcome(), Some(Ok(())));
        assert_eq!(*lock(&cb_res), Some(Ok(())));

        let pending_err = Event::default();
        assert!(pending_err.set(Err(Error::invalid("failed"))));
        assert!(!pending_err.is_ok());
        assert_eq!(pending_err.outcome(), Some(Err(Error::invalid("failed"))));
        assert_eq!(pending_err.wait(), Err(Error::invalid("failed")));

        let dummy_stream = 0isize;
        assert_eq!(ok.wait_on(ExternalStream(&dummy_stream)), Ok(()));
        assert_eq!(err_ev.wait_on(ExternalStream(&dummy_stream)), Err(Error::invalid("boom")));

        let client = client();
        let mlir = br#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>}> ({
          ^bb0(%a: tensor<4xf32>, %b: tensor<4xf32>):
            %s = "stablehlo.add"(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
            "func.return"(%s) : (tensor<4xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let prog = client.compile(mlir, &[]).expect("compile");
        let x = floats(&client, &[4], &[1.0, 2.0, 3.0, 4.0]);
        let got = run(&prog, &[&x, &x], &[]).expect("repeated read-only arg");
        assert_eq!(numbers(&got[0]), [2.0, 4.0, 6.0, 8.0]);

        let donated_body = "%b = \"stablehlo.add\"(%a, %a) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>\n\
                            %r = \"stablehlo.negate\"(%b) : (tensor<4xf32>) -> tensor<4xf32>\n";
        let donated = client.compile(taking_over(donated_body, "%r", 1).as_bytes(), &[]).expect("donated");
        let keep_arg = floats(&client, &[4], &[1.0, -2.0, 3.0, -4.0]);
        let kept_out = run(&donated, &[&keep_arg], &[0]).expect("keep donated arg");
        assert!(!keep_arg.is_deleted());
        assert_eq!(numbers(&keep_arg), [1.0, -2.0, 3.0, -4.0]);
        assert_eq!(numbers(&kept_out[0]), [-2.0, 4.0, -6.0, 8.0]);
    }
}
