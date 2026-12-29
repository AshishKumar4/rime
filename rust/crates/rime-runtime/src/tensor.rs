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
unsafe impl Sync for HostPtr {}

/// Device memory with the element type and shape a kernel's ABI is checked against.
///
/// Clones share the memory. It is freed when the last clone is gone and every launch and graph
/// using it is finished.
#[derive(Clone, Debug)]
pub struct Tensor {
    contract: BufferContract,
    storage: RawDeviceBuffer,
    /// Host pointer when backed by portable device-mapped pinned host memory (`Gpu::pinned*`).
    host: Option<HostPtr>,
    /// The allocation is mapped into every CUDA context.
    pub(crate) portable: bool,
    /// The runtime can grant peers access only for pools it owns.
    pub(crate) pool: Option<std::sync::Arc<crate::gpu::Pool>>,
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

    pub(crate) fn set_host(&mut self, ptr: *const u8) {
        self.host = Some(HostPtr(ptr));
    }

    /// Whether this tensor resides in device-mapped pinned host memory directly readable on CPU.
    pub fn is_pinned_host(&self) -> bool {
        self.host.is_some()
    }

    /// Returns a host-readable byte slice `[at..at + len)` when this tensor resides in
    /// device-mapped pinned host memory, avoiding any staging allocation or DMA copy.
    ///
    /// # Safety
    /// Every GPU write targeting this tensor must have completed before reading the returned
    /// slice, and no concurrent write may race with it while the slice is borrowed.
    pub unsafe fn host_bytes(&self, at: usize, len: usize) -> Result<Option<&[u8]>, RuntimeError> {
        let bytes = self.storage.len_bytes();
        if at.checked_add(len).is_none_or(|end| end > bytes) {
            return Err(RuntimeError::Outside { at, len, bytes });
        }
        let Some(ptr) = self.host else {
            return Ok(None);
        };
        // SAFETY: `ptr.0` owns `bytes` pinned host bytes for the lifetime of `self.storage`,
        // `at + len <= bytes`, and the caller guarantees prior GPU writes completed.
        Ok(Some(unsafe { std::slice::from_raw_parts(ptr.0.add(at), len) }))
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
        if self.is_pinned_host() {
            if self.storage.context() != stream.raw().context() {
                return Err(DriverError(sys::cudaError_enum_CUDA_ERROR_INVALID_CONTEXT).into());
            }
            // Acquire the read lease and synchronize `stream` without creating an event or
            // issuing a DMA copy; refuses with `CUDA_ERROR_NOT_READY` if another stream still
            // holds an unfinished write lease.
            stream.wait_with(|raw| {
                let _lease = self.storage.acquire(raw, false, false)?;
                raw.synchronize()
            })?;
            // SAFETY: `raw.synchronize()` completed every prior GPU write ordered before our
            // lease, `bytes == elements * size_of::<T>()`, and `T: AnyBitPattern` admits any bytes.
            let src = unsafe { self.host_bytes(0, bytes)? }.expect("pinned host tensor has host ptr");
            let mut out = Vec::<T>::with_capacity(elements);
            // SAFETY: `out` has capacity for `elements` items (`bytes` bytes), `src` is disjoint
            // pinned memory, and `T: AnyBitPattern` is valid for every bit pattern.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), out.as_mut_ptr().cast::<u8>(), bytes);
                out.set_len(elements);
            }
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
