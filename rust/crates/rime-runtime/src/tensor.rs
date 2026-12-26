use std::sync::Arc;

use cuda_core::bytemuck::{AnyBitPattern, NoUninit, cast_slice};
use cuda_core::{
    Context, DeviceAllocation, DeviceBuffer, DeviceCopy, IntoResult, RawDeviceBuffer, memcpy_htod_async, memset_d8_async, sys,
};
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

    /// A row-major `dtype` array of `dims` in its memory from byte `from`, which it shares: a view of it, which holds its
    /// memory as long as it is there. It is read where this tensor is; whatever orders this one's use orders its.
    pub fn within(&self, from: u64, dtype: BufferDType, dims: &[u64]) -> Result<Self, RuntimeError> {
        let (contract, bytes) = contract(dtype, dims)?;
        let end = usize::try_from(from).ok().and_then(|from| from.checked_add(bytes));
        let got = self.storage.len_bytes();
        let Some(from) = end.filter(|end| *end <= got).map(|end| end - bytes) else {
            let (dims, expected) = (dims.to_vec(), end.unwrap_or(usize::MAX));
            return Err(RuntimeError::Bytes { dtype, dims, expected, got });
        };
        let part = Part { of: self.storage.clone(), from, bytes };
        Self::new(contract, RawDeviceBuffer::foreign(Arc::new(part), bytes))
    }

    pub fn storage(&self) -> &RawDeviceBuffer {
        &self.storage
    }

    /// Puts a write of `data`, exactly the tensor's size, on `stream` without waiting for it.
    pub fn write<T: NoUninit>(&self, stream: &mut Stream, data: &[T]) -> Result<(), RuntimeError> {
        check_host_type::<T>(self.contract.dtype)?;
        check_bytes(self.contract, self.storage.len_bytes(), size_of_val(data))?;
        // The device may read the source long after this returns, or after an error here, so it
        // reads a copy the submission keeps.
        let source: Arc<[u8]> = Arc::from(cast_slice::<T, u8>(data));
        let address = self.storage.cu_deviceptr();
        stream.submit(
            self.storage.context(),
            &[(self.storage.clone(), true)],
            source.clone(),
            |raw| {
                // SAFETY: the storage is as long as `source`, and the submission holds both.
                unsafe { memcpy_htod_async(address, source.as_ptr(), source.len(), raw) }
            },
        )
    }

    /// Puts a copy of all of it into `into`, of exactly its size, on `stream` without waiting for it.
    pub fn copy_into(&self, stream: &mut Stream, into: &Tensor) -> Result<(), RuntimeError> {
        let bytes = self.storage.len_bytes();
        check_bytes(into.contract, into.storage.len_bytes(), bytes)?;
        let (from, to) = (self.storage.cu_deviceptr(), into.storage.cu_deviceptr());
        let buffers = [(self.storage.clone(), false), (into.storage.clone(), true)];
        stream.submit(self.storage.context(), &buffers, (), |raw| {
            // SAFETY: both hold `bytes` bytes, and the submission holds them until the copy is done.
            unsafe { sys::cuMemcpyDtoDAsync_v2(to, from, bytes, raw.cu_stream()) }.result()
        })
    }

    pub(crate) fn zero(&self, stream: &mut Stream) -> Result<(), RuntimeError> {
        let (address, bytes) = (self.storage.cu_deviceptr(), self.storage.len_bytes());
        stream.submit(
            self.storage.context(),
            &[(self.storage.clone(), true)],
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
        let elements = self.storage.len_bytes() / size_of::<T>();
        // SAFETY: the storage holds `elements` of `T`. Any bytes a device's memory holds are a valid `T`, written or
        // not: the copy writes every one of the host's.
        let typed =
            unsafe { DeviceBuffer::<T>::from_storage_copy(self.storage.clone(), elements)? };
        stream.wait_with(|raw| typed.to_host_vec(raw))
    }
}

/// Bytes of another's memory, from byte `from`.
struct Part {
    of: RawDeviceBuffer,
    from: usize,
    bytes: usize,
}

// SAFETY: its bytes are `of`'s from byte `from`, which `of` holds for as long as it is there.
unsafe impl DeviceAllocation for Part {
    fn device_ptr(&self) -> sys::CUdeviceptr {
        self.of.cu_deviceptr() + self.from as u64
    }
    fn len_bytes(&self) -> usize {
        self.bytes
    }
    fn context(&self) -> Arc<Context> {
        self.of.context().clone()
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
