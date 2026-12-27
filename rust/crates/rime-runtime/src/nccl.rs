use std::ffi::{CStr, c_char, c_int, c_void};
use std::hash::{BuildHasher, RandomState};
use std::ptr::{null, null_mut};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use cuda_core::sys::CUstream;
use libloading::Library;
use rime_graph::{Kind, Reduction};
use rime_ptx::codegen::tma::BufferDType;

use crate::RuntimeError;

/// A communicator of NCCL's, `ncclComm_t`.
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub(crate) struct Handle(pub(crate) *mut c_void);

// SAFETY: NCCL takes a communicator from any thread, one at a time.
unsafe impl Send for Handle {}

/// `ncclUniqueId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
struct UniqueId([u8; 128]);

/// What tells the communicator that ranks are about to make from all others. One rank makes it, with
/// [`new`](Self::new), and gives its bytes to the rest. Each is for one communicator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommunicatorId {
    nccl: UniqueId,
    /// Of its own, since NCCL can be set to use one id for all (`NCCL_COMM_ID`).
    made: u64,
}

impl CommunicatorId {
    /// As many as its bytes are.
    pub const BYTES: usize = 128 + size_of::<u64>();

    pub fn new() -> Result<Self, RuntimeError> {
        let library = Nccl::get()?;
        let mut nccl = UniqueId([0; 128]);
        // SAFETY: NCCL writes the 128 bytes of an `ncclUniqueId`.
        library.check("ncclGetUniqueId", unsafe {
            (library.get_unique_id)(&mut nccl)
        })?;
        // A state is seeded at random in each process, and is another each time.
        let made = RandomState::new().hash_one(std::process::id());
        Ok(Self { nccl, made })
    }

    pub fn to_bytes(&self) -> [u8; Self::BYTES] {
        let mut bytes = [0; Self::BYTES];
        let (nccl, made) = bytes.split_at_mut(self.nccl.0.len());
        nccl.copy_from_slice(&self.nccl.0);
        made.copy_from_slice(&self.made.to_le_bytes());
        bytes
    }

    pub fn from_bytes(bytes: &[u8; Self::BYTES]) -> Self {
        let mut nccl = UniqueId([0; 128]);
        let mut made = [0; size_of::<u64>()];
        let (first, last) = bytes.split_at(nccl.0.len());
        nccl.0.copy_from_slice(first);
        made.copy_from_slice(last);
        Self {
            nccl,
            made: u64::from_le_bytes(made),
        }
    }
}

/// `ncclConfig_t` as NCCL 2.29 has it. Later ones only add to its end, and take what they are given.
#[repr(C)]
struct Config {
    size: usize,
    magic: u32,
    version: u32,
    blocking: c_int,
    cga_cluster_size: c_int,
    min_ctas: c_int,
    max_ctas: c_int,
    net_name: *const c_char,
    split_share: c_int,
    traffic_class: c_int,
    comm_name: *const c_char,
    collnet_enable: c_int,
    cta_policy: c_int,
    shrink_share: c_int,
    nvls_ctas: c_int,
    channels_per_net_peer: c_int,
    nvlink_centric_sched: c_int,
    graph_usage_mode: c_int,
    rma_contexts: c_int,
}

impl Config {
    /// NCCL's defaults, but for one. It would put events in every graph to keep apart the graphs and other
    /// work of a communicator, and a loop's graph may not have any. [`Stream::submit`] keeps them apart.
    ///
    /// [`Stream::submit`]: crate::Stream::submit
    fn new() -> Self {
        const UNSET: c_int = c_int::MIN;
        Self {
            size: size_of::<Self>(),
            magic: 0xcafe_beef,
            version: OLDEST as u32,
            blocking: UNSET,
            cga_cluster_size: UNSET,
            min_ctas: UNSET,
            max_ctas: UNSET,
            net_name: null(),
            split_share: UNSET,
            traffic_class: UNSET,
            comm_name: null(),
            collnet_enable: UNSET,
            cta_policy: UNSET,
            shrink_share: UNSET,
            nvls_ctas: UNSET,
            channels_per_net_peer: UNSET,
            nvlink_centric_sched: UNSET,
            graph_usage_mode: 1,
            rma_contexts: UNSET,
        }
    }
}

/// `ncclInProgress`.
const IN_PROGRESS: c_int = 7;
/// `ncclRemoteError`: another rank is gone.
pub(crate) const REMOTE_ERROR: c_int = 6;

/// NCCL 2.29.0, the first to let a communicator say how graphs use it.
const OLDEST: c_int = 22_900;

macro_rules! functions {
    ($($field:ident = $name:literal: fn($($arg:ty),*);)*) => {
        /// The functions of NVIDIA's NCCL this crate calls, with the types `nccl.h` gives them.
        pub(crate) struct Nccl {
            $($field: unsafe extern "C" fn($($arg),*) -> c_int,)*
            error_string: unsafe extern "C" fn(c_int) -> *const c_char,
        }

        impl Nccl {
            /// # Safety
            /// `library` must be NCCL, and must stay loaded.
            unsafe fn of(library: &Library) -> Result<Self, libloading::Error> {
                // SAFETY: these are the names and types `nccl.h` declares.
                unsafe {
                    Ok(Self {
                        $($field: *library.get(concat!($name, "\0").as_bytes())?,)*
                        error_string: *library.get(b"ncclGetErrorString\0")?,
                    })
                }
            }
        }
    };
}

functions! {
    get_version = "ncclGetVersion": fn(*mut c_int);
    get_unique_id = "ncclGetUniqueId": fn(*mut UniqueId);
    comm_init = "ncclCommInitRankConfig": fn(*mut Handle, c_int, UniqueId, c_int, *mut Config);
    comm_destroy = "ncclCommDestroy": fn(Handle);
    comm_abort = "ncclCommAbort": fn(Handle);
    window_register = "ncclCommWindowRegister": fn(Handle, *mut c_void, usize, *mut *mut c_void, c_int);
    window_deregister = "ncclCommWindowDeregister": fn(Handle, *mut c_void);
    comm_count = "ncclCommCount": fn(Handle, *mut c_int);
    comm_rank = "ncclCommUserRank": fn(Handle, *mut c_int);
    async_error = "ncclCommGetAsyncError": fn(Handle, *mut c_int);
    group_start = "ncclGroupStart": fn();
    group_end = "ncclGroupEnd": fn();
    all_reduce = "ncclAllReduce": fn(*const c_void, *mut c_void, usize, c_int, c_int, Handle, CUstream);
    all_gather = "ncclAllGather": fn(*const c_void, *mut c_void, usize, c_int, Handle, CUstream);
    reduce_scatter = "ncclReduceScatter": fn(*const c_void, *mut c_void, usize, c_int, c_int, Handle, CUstream);
    all_to_all = "ncclAlltoAll": fn(*const c_void, *mut c_void, usize, c_int, Handle, CUstream);
    send = "ncclSend": fn(*const c_void, usize, c_int, c_int, Handle, CUstream);
    receive = "ncclRecv": fn(*mut c_void, usize, c_int, c_int, Handle, CUstream);
}

/// One buffer of a collective: where it is read and written, its element type by NCCL's number, and the count
/// NCCL asks for.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Part {
    pub(crate) from: u64,
    pub(crate) to: u64,
    pub(crate) element: c_int,
    pub(crate) count: u64,
}

/// The rank that this one gives to in a permutation, and the one it gets from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Peers {
    pub(crate) gives: Option<usize>,
    pub(crate) gets: Option<usize>,
}

impl Nccl {
    /// NCCL, loaded when first asked for and never unloaded: it has threads of its own.
    pub(crate) fn get() -> Result<&'static Self, RuntimeError> {
        static NCCL: OnceLock<Result<Nccl, String>> = OnceLock::new();
        NCCL.get_or_init(|| Self::load().map_err(|error| error.to_string()))
            .as_ref()
            .map_err(|error| RuntimeError::NoNccl(error.clone()))
    }

    fn load() -> Result<Self, Box<dyn std::error::Error>> {
        // SAFETY: loading NCCL runs nothing but its own initializers.
        let library = unsafe { Library::new("libnccl.so.2") }?;
        // SAFETY: it is NCCL by its name, and is leaked below.
        let nccl = unsafe { Self::of(&library) }?;
        std::mem::forget(library);
        let mut version = 0;
        // SAFETY: NCCL writes one integer.
        nccl.check("ncclGetVersion", unsafe {
            (nccl.get_version)(&mut version)
        })?;
        if version < OLDEST {
            let (major, minor) = (version / 10_000, version / 100 % 100);
            return Err(
                format!("NCCL {major}.{minor} is too old: 2.29 is the first that will do").into(),
            );
        }
        Ok(nccl)
    }

    pub(crate) fn check(&self, call: &'static str, code: c_int) -> Result<(), RuntimeError> {
        if code == 0 {
            return Ok(());
        }
        // Its text for the last error, `ncclGetLastError`, is written by any thread at any time.
        // SAFETY: NCCL has a constant string for any code.
        let message = unsafe { CStr::from_ptr((self.error_string)(code)) };
        let message = message.to_string_lossy().into_owned();
        Err(RuntimeError::Nccl {
            call,
            code,
            message,
        })
    }

    /// The outcome of a call on a communicator that returned `code`, once there is one. NCCL can be set, by its
    /// caller or its environment, to return at once and go on with what it was asked on a thread of its own.
    ///
    /// # Safety
    /// `handle` must be live, and no other thread may use it meanwhile.
    unsafe fn finish(
        &self,
        call: &'static str,
        handle: Handle,
        mut code: c_int,
        stop: Option<&AtomicBool>,
    ) -> Result<(), RuntimeError> {
        while code == IN_PROGRESS {
            if stop.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return self.check(call, REMOTE_ERROR);
            }
            std::thread::sleep(Duration::from_millis(1));
            // SAFETY: the handle is live, and NCCL writes one integer.
            self.check("ncclCommGetAsyncError", unsafe {
                (self.async_error)(handle, &mut code)
            })?;
        }
        self.check(call, code)
    }

    /// # Safety
    /// The handle is exclusively held. All ranks register one live,
    /// exportable VMM allocation each with equal collective offsets.
    pub(crate) unsafe fn register(
        &self, handle: Handle, address: u64, length: usize, stop: Option<&AtomicBool>,
    ) -> Result<*mut c_void, RuntimeError> {
        const NCCL_WIN_COLL_SYMMETRIC: c_int = 1;
        let mut window = null_mut();
        // SAFETY: the caller supplies the allocation and peer contract.
        // Registration runs outside any NCCL group on the capture thread.
        unsafe {
            let code = (self.window_register)(handle, address as *mut _, length, &mut window, NCCL_WIN_COLL_SYMMETRIC);
            self.finish("ncclCommWindowRegister", handle, code, stop)?;
        }
        // NCCL returns null on success when window support is disabled.
        Ok(window)
    }

    /// # Safety
    /// The handle is exclusively held and the window has no pending use.
    pub(crate) unsafe fn deregister(&self, handle: Handle, window: *mut c_void, stop: Option<&AtomicBool>) -> Result<(), RuntimeError> {
        // SAFETY: this is the window's communicator and its only release.
        unsafe { self.finish("ncclCommWindowDeregister", handle, (self.window_deregister)(handle, window), stop) }
    }

    /// Joins the communicator `id` as rank `own` of `ranks`, once all of them have come.
    ///
    /// # Safety
    /// The context current must be that of the device to join with.
    pub(crate) unsafe fn join(
        &self,
        id: &CommunicatorId,
        ranks: usize,
        own: usize,
        stop: Option<&AtomicBool>,
    ) -> Result<Handle, RuntimeError> {
        let mut handle = Handle(null_mut());
        let number = |ranks: usize| {
            let too_many = |_| RuntimeError::Ranks(format!("{ranks} are too many"));
            c_int::try_from(ranks).map_err(too_many)
        };
        let (ranks, own) = (number(ranks)?, number(own)?);
        let mut config = Config::new();
        // A remote failure may arrive even before this handle exists.
        if stop.is_some() { config.blocking = 0; }
        // SAFETY: NCCL reads the configuration during the call, and writes one handle.
        let code = unsafe { (self.comm_init)(&mut handle, ranks, id.nccl, own, &mut config) };
        if handle.0.is_null() {
            self.check("ncclCommInitRankConfig", code)?;
        }
        // SAFETY: the handle is live once NCCL has set it, and no one else has it.
        let joined = unsafe { self.finish("ncclCommInitRankConfig", handle, code, stop) };
        if joined.is_err() && !handle.0.is_null() {
            // SAFETY: as above, and it is not used after this.
            unsafe { (self.comm_abort)(handle) };
        }
        joined.map(|()| handle)
    }

    /// The number of ranks of a communicator, and which of them this one is.
    ///
    /// # Safety
    /// `handle` must be live.
    pub(crate) unsafe fn place(&self, handle: Handle) -> Result<(usize, usize), RuntimeError> {
        let (mut ranks, mut own) = (0, 0);
        // SAFETY: the handle is live, and NCCL writes one integer in each call.
        self.check("ncclCommCount", unsafe {
            (self.comm_count)(handle, &mut ranks)
        })?;
        // SAFETY: as above.
        self.check("ncclCommUserRank", unsafe {
            (self.comm_rank)(handle, &mut own)
        })?;
        Ok((ranks as usize, own as usize))
    }

    /// The error a communicator has met since it was made, if any.
    ///
    /// # Safety
    /// `handle` must be live.
    pub(crate) unsafe fn status(&self, handle: Handle) -> Result<(), RuntimeError> {
        let mut met = 0;
        // SAFETY: the handle is live, and NCCL writes one integer.
        self.check("ncclCommGetAsyncError", unsafe {
            (self.async_error)(handle, &mut met)
        })?;
        match met {
            IN_PROGRESS => Ok(()),
            met => self.check("a collective", met),
        }
    }

    /// Waits for every graph that uses the communicator to be gone, then frees it. One that has failed cannot
    /// wait for its other ranks.
    ///
    /// # Safety
    /// `handle` must be live, and is not after this.
    pub(crate) unsafe fn destroy(&self, handle: Handle, failed: bool) -> Result<(), RuntimeError> {
        // SAFETY: the caller's promise.
        let failed = failed || unsafe { self.status(handle) }.is_err();
        let (call, end) = match failed {
            true => ("ncclCommAbort", self.comm_abort),
            false => ("ncclCommDestroy", self.comm_destroy),
        };
        // SAFETY: the caller's promise.
        match unsafe { end(handle) } {
            // NCCL goes on to free it, and the handle can no longer be asked about it.
            IN_PROGRESS => Ok(()),
            code => self.check(call, code),
        }
    }

    /// Puts one collective on `stream` for each of `parts`, all started together, and returns once all are there.
    ///
    /// # Safety
    /// `handle` and `stream` must be live and of one device, no other thread may use `handle` meanwhile, and
    /// each part's buffers must be what `kind` makes of its count and stay so until the work is done.
    pub(crate) unsafe fn collective(
        &self,
        handle: Handle,
        kind: Kind,
        peers: Peers,
        parts: &[Part],
        stream: CUstream,
        stop: Option<&AtomicBool>,
    ) -> Result<(), RuntimeError> {
        // SAFETY: it only marks this thread.
        self.check("ncclGroupStart", unsafe { (self.group_start)() })?;
        let mut started = Ok(());
        for part in parts {
            let (from, to) = (part.from as *const c_void, part.to as *mut c_void);
            let (count, element) = (part.count as usize, part.element);
            // SAFETY: the caller's promises.
            let (call, code) = unsafe {
                match kind {
                    Kind::AllReduce(by) => (
                        "ncclAllReduce",
                        (self.all_reduce)(from, to, count, element, operator(by), handle, stream),
                    ),
                    Kind::AllGather => (
                        "ncclAllGather",
                        (self.all_gather)(from, to, count, element, handle, stream),
                    ),
                    Kind::ReduceScatter(by) => (
                        "ncclReduceScatter",
                        (self.reduce_scatter)(
                            from,
                            to,
                            count,
                            element,
                            operator(by),
                            handle,
                            stream,
                        ),
                    ),
                    Kind::AllToAll => (
                        "ncclAlltoAll",
                        (self.all_to_all)(from, to, count, element, handle, stream),
                    ),
                    Kind::RaggedAllToAll => {
                        unreachable!("a ragged all-to-all is no call of NCCL's: see `Step::ragged_all_to_all`")
                    }
                    Kind::Permute(_) => {
                        // Grouped as they are, no rank waits for one to get before it gives. One may be both.
                        let gives = peers.gives.map(|peer| {
                            (self.send)(from, count, element, peer as c_int, handle, stream)
                        });
                        let gets = peers.gets.map(|peer| {
                            (self.receive)(to, count, element, peer as c_int, handle, stream)
                        });
                        match (gives, gets) {
                            (Some(code), None) => ("ncclSend", code),
                            (Some(code), _) if code != 0 && code != IN_PROGRESS => {
                                ("ncclSend", code)
                            }
                            (_, code) => ("ncclRecv", code.unwrap_or(0)),
                        }
                    }
                }
            };
            // Within a group nothing is begun yet.
            if code != IN_PROGRESS {
                started = started.and(self.check(call, code));
            }
        }
        // SAFETY: it ends what this thread started above, which it must whatever happened since. The caller has
        // `handle` to itself until this returns.
        let ended = unsafe { self.finish("ncclGroupEnd", handle, (self.group_end)(), stop) };
        started.and(ended)
    }
}

/// Makes `call` on a thread of its own. Within a group (`ncclGroupStart`) NCCL puts off what a thread asks of
/// it until the group ends, and the caller's thread may be in one.
pub(crate) fn apart<T: Send>(call: impl FnOnce() -> T + Send) -> Result<T, RuntimeError> {
    std::thread::scope(|scope| {
        let thread = std::thread::Builder::new().name("rime-nccl".into());
        let thread = thread
            .spawn_scoped(scope, call)
            .map_err(RuntimeError::Thread)?;
        Ok(thread
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
    })
}

/// NCCL's `ncclRedOp_t`.
fn operator(reduction: Reduction) -> c_int {
    match reduction {
        Reduction::Sum => 0,
        Reduction::Product => 1,
        Reduction::Max => 2,
        Reduction::Min => 3,
        Reduction::Average => 4,
    }
}

/// NCCL's `ncclDataType_t`, where it has the type.
pub(crate) fn element(dtype: BufferDType) -> Option<c_int> {
    Some(match dtype {
        BufferDType::S8 => 0,
        BufferDType::U8 => BYTE,
        BufferDType::S32 => 2,
        BufferDType::U32 => 3,
        BufferDType::S64 => 4,
        BufferDType::U64 => 5,
        BufferDType::F16 => 6,
        BufferDType::F32 => 7,
        BufferDType::F64 => 8,
        BufferDType::Bf16 => 9,
        BufferDType::F8E4M3Fn => 10,
        BufferDType::F8E5M2 => 11,
        BufferDType::U16 | BufferDType::F4E2M1Fn | BufferDType::F8E8M0Fnu => return None,
    })
}

/// `ncclUint8`, which any type can be moved as.
pub(crate) const BYTE: c_int = 1;
