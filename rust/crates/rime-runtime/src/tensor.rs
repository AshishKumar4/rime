use cuda_core::bytemuck::{AnyBitPattern, NoUninit, cast_slice};
use cuda_core::completion::retain_until_complete;
use cuda_core::{DeviceBuffer, DeviceCopy, RawDeviceBuffer, memcpy_htod_async, memset_d8_async};
use rime_ptx::codegen::tma::{BufferContract, BufferDType};

use crate::{RuntimeError, Stream};

/// Device memory with the element type and shape a kernel's ABI is checked against.
///
/// Clones share the memory. It is freed when the last clone is gone and every launch and graph
/// using it is finished.
#[derive(Clone, Debug)]
pub struct Tensor {
    contract: BufferContract,
    storage: RawDeviceBuffer,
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
        let address = storage.cu_deviceptr();
        if !address.is_multiple_of(contract.dtype.element_bytes()) {
            return Err(RuntimeError::Misaligned {
                dtype: contract.dtype,
                address,
            });
        }
        Ok(Self { contract, storage })
    }

    pub fn contract(&self) -> BufferContract {
        self.contract
    }

    pub fn storage(&self) -> &RawDeviceBuffer {
        &self.storage
    }

    pub(crate) fn address(&self) -> usize {
        self.storage.cu_deviceptr() as usize
    }

    /// Puts a write of `data`, exactly the tensor's size, on `stream` without waiting for it.
    pub fn write<T: NoUninit>(&self, stream: &mut Stream, data: &[T]) -> Result<(), RuntimeError> {
        check_host_type::<T>(self.contract.dtype)?;
        check_bytes(self.contract, self.storage.len_bytes(), size_of_val(data))?;
        let stream = stream.raw();
        let lease = self.storage.acquire(stream, true, false)?;
        // The device may read the source long after this returns, or after an error here, so it
        // reads a copy that is kept until it is done.
        let source: Vec<u8> = cast_slice(data).to_vec();
        let address = self.storage.cu_deviceptr();
        // SAFETY: the storage is as long as `source`, and both are kept until the copy completes.
        let copied = unsafe { memcpy_htod_async(address, source.as_ptr(), source.len(), stream) };
        let source_kept = retain_until_complete(source, stream);
        lease.retain_until_complete(stream)?;
        Ok(source_kept.and(copied)?)
    }

    pub(crate) fn zero(&self, stream: &mut Stream) -> Result<(), RuntimeError> {
        let stream = stream.raw();
        let lease = self.storage.acquire(stream, true, false)?;
        let (address, bytes) = (self.storage.cu_deviceptr(), self.storage.len_bytes());
        // SAFETY: the storage is `bytes` long, and the lease holds it until the write completes.
        let zeroed = unsafe { memset_d8_async(address, 0, bytes, stream) };
        lease.retain_until_complete(stream)?;
        Ok(zeroed?)
    }

    /// A copy of the elements, once `stream` has finished everything put on it so far.
    pub fn to_host<T: DeviceCopy + AnyBitPattern>(
        &self,
        stream: &mut Stream,
    ) -> Result<Vec<T>, RuntimeError> {
        check_host_type::<T>(self.contract.dtype)?;
        let elements = self.storage.len_bytes() / size_of::<T>();
        // SAFETY: the storage holds `elements` of `T`, and any bytes a kernel left are a valid `T`.
        let typed =
            unsafe { DeviceBuffer::<T>::from_storage_copy(self.storage.clone(), elements)? };
        Ok(typed.to_host_vec(stream.raw())?)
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

fn check_bytes(contract: BufferContract, expected: usize, got: usize) -> Result<(), RuntimeError> {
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
        dims: [0; 4],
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
