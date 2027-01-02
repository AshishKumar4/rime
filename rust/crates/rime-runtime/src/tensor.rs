use std::sync::Arc;

use cuda_core::bytemuck::{AnyBitPattern, NoUninit, cast_slice};
use cuda_core::{DeviceBuffer, DeviceCopy, DriverError, IntoResult, RawDeviceBuffer, memset_d8_async, sys};
use rime_ptx::codegen::tma::{BufferContract, BufferDType};

use crate::{RuntimeError, Stream};

#[derive(Clone, Copy, Debug)]
struct HostPtr(*const u8);

// SAFETY: `HostPtr` points to the pinned host allocation owned by `Tensor::storage`
// (`PinnedMemory`), which is allocated with `CU_MEMHOSTALLOC_PORTABLE` and remains valid
// across threads for the entire lifetime of `Tensor::storage`.
unsafe impl Send for HostPtr {}
// SAFETY: Shared references to `HostPtr` only read the raw pointer value; every dereference
// acquires a read lease on `Tensor::storage` via a dedicated never-submitted `reader` stream.
unsafe impl Sync for HostPtr {}

#[derive(Clone, Debug)]
struct PinnedHost {
    ptr: HostPtr,
    /// Dedicated never-submitted stream identity distinct from every user stream so
    /// `RawDeviceBuffer::acquire(&reader, false, false)` rejects any active writer on *any*
    /// stream (including the caller's own stream) and blocks every GPU writer until released.
    reader: Arc<cuda_core::Stream>,
}

/// Active read lease directly over a `Space::PinnedHost` tensor's host-mapped memory
/// (`[at..at + len)`). Keeps the dedicated-identity read lease alive (dropped before backing
/// storage and reader stream) so no GPU stream — same or other — can acquire a write lease while
/// the host copies directly into caller memory outside any GPU submission lock.
pub struct PinnedReadLease {
    _lease: Box<dyn Send>,
    _reader: Arc<cuda_core::Stream>,
    _storage: RawDeviceBuffer,
    ptr: HostPtr,
    at: usize,
    len: usize,
}

impl PinnedReadLease {
    /// Host-mapped byte slice `[at..at + len)` held under the active read lease.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `_storage` keeps the pinned host allocation alive, `_lease` holds an active
        // read lease on the dedicated never-submitted `_reader` stream (excluding all GPU writers),
        // and `try_lease_pinned_read` validated `at + len <= self._storage.len_bytes()`.
        unsafe { std::slice::from_raw_parts(self.ptr.0.add(self.at), self.len) }
    }
}

/// Device memory with the element type and shape a kernel's ABI is checked against.
///
/// Clones share the memory. It is freed when the last clone is gone and every launch and graph
/// using it is finished.
#[derive(Clone, Debug)]
pub struct Tensor {
    contract: BufferContract,
    storage: RawDeviceBuffer,
    /// Host pointer + dedicated reader identity when backed by pinned host memory (`Gpu::pinned*`).
    host: Option<PinnedHost>,
    /// The allocation is mapped into every CUDA context.
    pub(crate) portable: bool,
    /// The runtime can grant peers access only for pools it owns.
    pub(crate) pool: Option<Arc<crate::gpu::Pool>>,
}

impl Tensor {
    /// `storage` seen as a row-major `dtype` array of `dims`, which must be exactly its size.
    ///
    /// This is how another runtime's memory comes in without a copy:
    /// [`RawDeviceBuffer::foreign`] holds its owner.
    ///
    /// # Safety
    /// - Whatever else uses this memory, such as the runtime it came from, must be ordered with
    ///   every stream that uses the tensor. cuda-core's leases order only the work that takes them.
    /// - Every byte must be initialized whenever the tensor is read.
    /// - Any bytes may be written to it. So no other live view of it may have a type that some
    ///   bytes are not a value of, such as `bool`.
    pub unsafe fn from_storage(
        dtype: BufferDType,
        dims: &[u64],
        storage: RawDeviceBuffer,
    ) -> Result<Self, RuntimeError> {
        let (contract, expected) = contract(dtype, dims)?;
        check_bytes(contract, expected, storage.len_bytes())?;
        Self::new(contract, storage)
    }

    /// `storage` holds exactly the bytes of `contract`.
    pub(crate) fn new(
        contract: BufferContract,
        storage: RawDeviceBuffer,
    ) -> Result<Self, RuntimeError> {
        aligned(storage.cu_deviceptr(), contract.dtype)?;
        Ok(Self { contract, storage, host: None, portable: false, pool: None })
    }

    /// Reinterpret the entire storage without changing ownership, stream
    /// leases, or device/host placement.
    pub fn view(&self, dtype: BufferDType, dims: &[u64]) -> Result<Self, RuntimeError> {
        let (contract, expected) = contract(dtype, dims)?;
        check_bytes(contract, expected, self.storage.len_bytes())?;
        aligned(self.storage.cu_deviceptr(), dtype)?;
        Ok(Self { contract, ..self.clone() })
    }

    /// Writes `data` directly into this pinned host allocation when uncontested across every GPU
    /// stream (verified by acquiring an exclusive write lease on the dedicated never-submitted
    /// `host.reader` stream identity), returning `Ok(true)` if written directly or `Ok(false)` if
    /// any GPU stream currently holds a read or write lease on this tensor.
    pub(crate) fn try_write_pinned_direct(&self, data: &[u8]) -> Result<bool, RuntimeError> {
        let bytes = self.storage.len_bytes();
        if data.len() != bytes {
            return Err(RuntimeError::Outside { at: 0, len: data.len(), bytes });
        }
        let Some(host) = &self.host else {
            return Ok(false);
        };
        let lease = match self.storage.acquire(&host.reader, true, false) {
            Ok(lease) => lease,
            Err(err) if err.0 == sys::cudaError_enum_CUDA_ERROR_NOT_READY => return Ok(false),
            Err(err) => return Err(err.into()),
        };
        // SAFETY: `lease` holds an exclusive write lease on `host.reader` (distinct from every
        // user stream, excluding all GPU readers and writers), `host.ptr.0` owns `bytes` pinned
        // bytes for the lifetime of `self.storage`, and `data.len() == bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), host.ptr.0.cast_mut(), bytes);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        drop(lease);
        Ok(true)
    }

    pub(crate) fn set_host(&mut self, ptr: *const u8, reader: Arc<cuda_core::Stream>) {
        self.host = Some(PinnedHost { ptr: HostPtr(ptr), reader });
    }

    /// Whether this tensor resides in device-mapped pinned host memory directly readable on CPU.
    pub fn is_pinned_host(&self) -> bool {
        self.host.is_some()
    }

    /// Synchronizes `stream` (releasing any prior write leases held by `stream`), acquires a
    /// dedicated host-read lease excluding every GPU stream, and invokes `read` on `[at..at + len)`.
    fn with_pinned_host_slice(
        &self,
        stream: &mut Stream,
        at: usize,
        len: usize,
        read: impl FnOnce(&[u8]) -> Result<(), RuntimeError>,
    ) -> Result<bool, RuntimeError> {
        let bytes = self.storage.len_bytes();
        if crate::runtime_abi::checked_slice_span(at, len, bytes).is_none() {
            return Err(RuntimeError::Outside { at, len, bytes });
        }
        let Some(host) = &self.host else {
            return Ok(false);
        };
        if self.storage.context() != stream.raw().context() {
            return Err(DriverError(sys::cudaError_enum_CUDA_ERROR_INVALID_CONTEXT).into());
        }
        stream.synchronize()?;
        let lease = self.storage.acquire(&host.reader, false, false)?;
        // SAFETY: `lease` holds an active read lease on `host.reader` (distinct from every user
        // stream, excluding all GPU writers), `host.ptr.0` owns `bytes` pinned bytes for the
        // lifetime of `self.storage`, and `at + len <= bytes`.
        let src = unsafe { std::slice::from_raw_parts(host.ptr.0.add(at), len) };
        let res = read(src);
        drop(lease);
        res?;
        Ok(true)
    }

    /// Copies `[at..at + into.len())` directly from host RAM when this tensor resides in
    /// device-mapped pinned host memory, synchronizing `stream` and holding a dedicated host read
    /// lease across the CPU copy. Returns `Ok(true)` if copied directly in host RAM, or `Ok(false)`
    /// for device-only tensors.
    pub fn copy_pinned_to_host(
        &self,
        stream: &mut Stream,
        at: usize,
        into: &mut [u8],
    ) -> Result<bool, RuntimeError> {
        self.with_pinned_host_slice(stream, at, into.len(), |src| {
            into.copy_from_slice(src);
            Ok(())
        })
    }

    /// Acquires a non-blocking host read lease over `[at..at + len)` in host-mapped pinned memory
    /// without synchronizing any GPU stream or allocating/copying into an intermediate buffer.
    /// Uses a dedicated never-submitted stream identity so *every* active GPU writer (including on
    /// the caller's own stream) returns `Err(CUDA_ERROR_NOT_READY)` and *every* GPU stream is
    /// excluded from acquiring a write lease until the returned [`PinnedReadLease`] drops.
    /// Returns `Ok(None)` for device-only tensors or `Err(Outside)` if the slice exceeds bounds.
    pub fn try_lease_pinned_read(
        &self,
        at: usize,
        len: usize,
    ) -> Result<Option<PinnedReadLease>, RuntimeError> {
        let bytes = self.storage.len_bytes();
        if crate::runtime_abi::checked_slice_span(at, len, bytes).is_none() {
            return Err(RuntimeError::Outside { at, len, bytes });
        }
        let Some(host) = &self.host else {
            return Ok(None);
        };
        let lease = self.storage.acquire(&host.reader, false, false)?;
        Ok(Some(PinnedReadLease {
            _lease: Box::new(lease),
            _reader: Arc::clone(&host.reader),
            _storage: self.storage.clone(),
            ptr: host.ptr,
            at,
            len,
        }))
    }

    pub fn contract(&self) -> BufferContract {
        self.contract
    }

    pub fn storage(&self) -> &RawDeviceBuffer {
        &self.storage
    }

    /// Puts a write of `data`, exactly the tensor's size, on `stream` without waiting for it.
    pub fn write<T: NoUninit>(&self, stream: &mut Stream, data: &[T]) -> Result<(), RuntimeError> {
        check_host_type::<T>(self.contract.dtype)?;
        check_bytes(self.contract, self.storage.len_bytes(), size_of_val(data))?;
        stream.upload(self, cast_slice(data))
    }

    /// Puts a copy of all of it into `into`, of exactly its size, on `stream` without waiting for it.
    pub fn copy_into(&self, stream: &mut Stream, into: &Tensor) -> Result<(), RuntimeError> {
        let bytes = self.storage.len_bytes();
        check_bytes(into.contract, into.storage.len_bytes(), bytes)?;
        let (from, to) = (self.storage.cu_deviceptr(), into.storage.cu_deviceptr());
        if from != to {
            crate::graph::apart((from, bytes as u64), (to, bytes as u64))?;
        }
        let buffers = [(&self.storage, false), (&into.storage, true)];
        stream.submit(self.storage.context(), buffers, (), |raw| {
            if from == to {
                return Ok(());
            }
            // SAFETY: both hold `bytes` bytes, and the submission holds them until the copy is done.
            unsafe { sys::cuMemcpyDtoDAsync_v2(to, from, bytes, raw.cu_stream()) }.result()
        })
    }

    /// Copies ordered disjoint live regions, initializing every gap and
    /// the final tail to zero. All commands share one stream lease.
    pub fn copy_active(
        &self, stream: &mut Stream, into: &Tensor, regions: impl Iterator<Item = (usize, usize, usize)>,
    ) -> Result<(), RuntimeError> {
        let (src_len, dst_len) = (self.storage.len_bytes(), into.storage.len_bytes());
        let (from, to) = (self.storage.cu_deviceptr(), into.storage.cu_deviceptr());
        let mut regions = regions.peekable();
        if regions.peek().is_some() {
            crate::graph::apart((from, src_len as u64), (to, dst_len as u64))?;
        }
        let buffers = [(&self.storage, false), (&into.storage, true)];
        stream.submit(self.storage.context(), buffers, (), |raw| {
            let mut written = 0;
            for (src, dst, bytes) in regions {
                if dst < written || src > src_len || bytes > src_len - src || dst > dst_len || bytes > dst_len - dst {
                    return Err(RuntimeError::Buffers(format!(
                        "live copy {src}->{dst} of {bytes} bytes outside {src_len} or {written}..{dst_len}"
                    )));
                }
                if written < dst {
                    // SAFETY: this gap is inside the leased destination.
                    unsafe { memset_d8_async(to + written as u64, 0, dst - written, raw) }?;
                }
                if bytes != 0 {
                    // SAFETY: both intervals are within the disjoint leased buffers.
                    unsafe { sys::cuMemcpyDtoDAsync_v2(to + dst as u64, from + src as u64, bytes, raw.cu_stream()) }.result()?;
                }
                written = dst + bytes;
            }
            if written < dst_len {
                // SAFETY: the tail is inside the leased destination.
                unsafe { memset_d8_async(to + written as u64, 0, dst_len - written, raw) }?;
            }
            Ok(())
        })
    }

    pub(crate) fn zero(&self, stream: &mut Stream) -> Result<(), RuntimeError> {
        let (address, bytes) = (self.storage.cu_deviceptr(), self.storage.len_bytes());
        stream.submit(
            self.storage.context(),
            [(&self.storage, true)],
            (),
            |raw| {
                // SAFETY: the storage is `bytes` long, and the submission holds it.
                unsafe { memset_d8_async(address, 0, bytes, raw) }
            },
        )
    }

    /// A copy of the elements, once `stream` has finished everything put on it so far.
    pub fn to_host<T: DeviceCopy + AnyBitPattern>(
        &self,
        stream: &mut Stream,
    ) -> Result<Vec<T>, RuntimeError> {
        check_host_type::<T>(self.contract.dtype)?;
        let bytes = self.storage.len_bytes();
        let elements = bytes / size_of::<T>();
        let mut out = Vec::<T>::new();
        if self.with_pinned_host_slice(stream, 0, bytes, |src| {
            out.try_reserve_exact(elements).map_err(|_| RuntimeError::OutOfMemory {
                device: self.storage.context().cu_device(),
                bytes: bytes as u64,
                host: true,
            })?;
            // SAFETY: `out` has capacity for `elements` items (`bytes` bytes), `src` is disjoint
            // pinned host memory, and `T: AnyBitPattern` is valid for every bit pattern.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), out.as_mut_ptr().cast::<u8>(), bytes);
                out.set_len(elements);
            }
            Ok(())
        })? {
            return Ok(out);
        }
        // SAFETY: the storage holds `elements` of `T`. Any bytes a device's memory holds are a valid `T`, written or
        // not: the copy writes every one of the host's.
        let typed =
            unsafe { DeviceBuffer::<T>::from_storage_copy(self.storage.clone(), elements)? };
        stream.wait_with(|raw| typed.to_host_vec(raw))
    }
}

/// Check the type a consumer reads, which can be wider than the allocation's element.
pub(crate) fn aligned(address: u64, dtype: BufferDType) -> Result<(), RuntimeError> {
    if address.is_multiple_of(dtype.element_bytes()) {
        Ok(())
    } else {
        Err(RuntimeError::Misaligned { dtype, address })
    }
}

pub(crate) fn check_host_type<T>(dtype: BufferDType) -> Result<(), RuntimeError> {
    let expected = dtype.element_bytes() as usize;
    if size_of::<T>() == expected {
        Ok(())
    } else {
        Err(RuntimeError::HostType {
            dtype,
            expected,
            got: size_of::<T>(),
        })
    }
}

pub(crate) fn check_bytes(contract: BufferContract, expected: usize, got: usize) -> Result<(), RuntimeError> {
    if got == expected {
        Ok(())
    } else {
        Err(RuntimeError::Bytes {
            dtype: contract.dtype,
            dims: contract.dims[..contract.rank as usize].to_vec(),
            expected,
            got,
        })
    }
}

/// The contract of a `dtype` array of `dims`, and its size in bytes.
pub(crate) fn contract(
    dtype: BufferDType,
    dims: &[u64],
) -> Result<(BufferContract, usize), RuntimeError> {
    let shape = || RuntimeError::Shape {
        dtype,
        dims: dims.to_vec(),
    };
    let mut contract = BufferContract {
        dtype,
        rank: dims.len() as u8,
        dims: Default::default(),
    };
    if dims.is_empty() || dims.contains(&0) {
        return Err(shape());
    }
    contract
        .dims
        .get_mut(..dims.len())
        .ok_or_else(shape)?
        .copy_from_slice(dims);
    let bytes = contract
        .checked_byte_len()
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(shape)?;
    Ok((contract, bytes))
}
