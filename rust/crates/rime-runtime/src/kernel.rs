use std::sync::Arc;

use cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cuda_async::error::DeviceError;
use cuda_async::launch::{AsyncKernelLaunch, AsyncKernelLaunchBuilder};
use cuda_core::{Context, Function, LaunchConfig, Module, RawDeviceBuffer, memset_d8_async};
use rime_facts::TargetSm;
use rime_ffi::bundle::ImageEntry;
use rime_ffi::tma_encode::encode_tma_tiled;
use rime_ptx::codegen::abi::{
    FormalKernelAbi, decode_formal_abi, validate_runtime_buffer_aliases,
    verify_ptx_header_matches_abi,
};
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::tma::{BufferContract, KernelParamBinding, TmaTiledSpec};

use crate::error::INVALID_CONTEXT;
use crate::{Gpu, RuntimeError, Tensor};

/// A Rime kernel loaded on one device, with the ABI its launches are checked against.
#[derive(Clone, Debug)]
pub struct Kernel {
    function: Arc<Function>,
    abi: Arc<FormalKernelAbi>,
    target: TargetSm,
}

/// A value for a kernel parameter the ABI leaves to the caller, such as a norm's epsilon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    U32(u32),
    U64(u64),
    F32(f32),
    F64(f64),
}

impl From<Scalar> for KernelParamBinding {
    fn from(scalar: Scalar) -> Self {
        match scalar {
            Scalar::U32(value) => Self::ScalarU32(value),
            Scalar::U64(value) => Self::ScalarU64(value),
            Scalar::F32(value) => Self::ScalarF32Bits(value.to_bits()),
            Scalar::F64(value) => Self::ScalarF64Bits(value.to_bits()),
        }
    }
}

impl Kernel {
    /// Loads a kernel from a bundle, after checking its digests and that it can run on `gpu`.
    ///
    /// # Safety
    /// The image must be a whole cubin, as `ptxas` wrote it. In every launch the ABI in its record
    /// accepts, whatever its buffers hold, its code must:
    /// - take the parameters the ABI lists;
    /// - read and write nothing outside the buffers they describe;
    /// - write no argument, but for one the ABI lets a result share;
    /// - be free of data races.
    ///
    /// The digests show the image is the one its author made, not that these are true of it.
    pub unsafe fn load(gpu: &Gpu, image: &ImageEntry) -> Result<Self, RuntimeError> {
        image.verify()?;
        let record = &image.record;
        let abi = decode_formal_abi(&record.abi_spec).map_err(RuntimeError::Abi)?;
        require_target(gpu, record.target_sm, Code::Machine)?;
        // SAFETY: the caller promises a whole cubin, and `verify` matched these bytes to its digest.
        let module = unsafe { gpu.context().load_module_from_bytes(&image.cubin) }?;
        Self::from_module(&module, &record.entry_symbol, abi, record.target_sm)
    }

    /// Loads a kernel from the PTX `rime-ptx` emitted, which the driver compiles for `gpu`.
    ///
    /// # Safety
    /// As for [`load`](Self::load), of the PTX and the ABI beside it.
    pub unsafe fn load_ptx(gpu: &Gpu, kernel: &GeneratedKernel) -> Result<Self, RuntimeError> {
        let abi = &kernel.formal_abi;
        verify_ptx_header_matches_abi(&kernel.ptx_text, &kernel.symbol, abi)
            .map_err(RuntimeError::Abi)?;
        let target = kernel.module.target_sm;
        require_target(gpu, target, Code::Ptx)?;
        let module = gpu.context().load_module_from_ptx_src(&kernel.ptx_text)?;
        Self::from_module(&module, &kernel.symbol, abi.clone(), target)
    }

    fn from_module(
        module: &Arc<Module>,
        symbol: &str,
        abi: FormalKernelAbi,
        target: TargetSm,
    ) -> Result<Self, RuntimeError> {
        let function = module.load_function(symbol)?;
        // Above the portable limit, the driver refuses shared memory a function has not opted into.
        function.set_max_dynamic_shared_memory_bytes(abi.smem_bytes)?;
        Ok(Self {
            function: Arc::new(function),
            abi: Arc::new(abi),
            target,
        })
    }

    pub fn abi(&self) -> &FormalKernelAbi {
        &self.abi
    }

    /// One launch reading `args` and writing `rets`, both in the ABI's order. `scalars` are the
    /// parameters the ABI leaves open, in order; it derives the others from the shapes.
    ///
    /// Nothing runs yet: [`Stream::run`](crate::Stream::run) runs the launch, and
    /// [`Gpu::record`] records it into a graph.
    pub fn launch(
        &self,
        args: &[&Tensor],
        rets: &[&Tensor],
        scalars: &[Scalar],
    ) -> Result<Launch, RuntimeError> {
        let context = self.function.context();
        if (args.iter().chain(rets)).any(|tensor| tensor.storage().context() != context) {
            return Err(INVALID_CONTEXT.into());
        }
        let contracts = |tensors: &[&Tensor]| -> Vec<BufferContract> {
            tensors.iter().map(|tensor| tensor.contract()).collect()
        };
        let addresses = |tensors: &[&Tensor]| -> Vec<usize> {
            tensors.iter().map(|tensor| tensor.address()).collect()
        };
        let (arg_contracts, ret_contracts) = (contracts(args), contracts(rets));
        let free: Vec<KernelParamBinding> = scalars.iter().copied().map(Into::into).collect();
        // The aliases are in the addresses, which the next check reads.
        let certified =
            self.abi
                .eval_launch(self.target, &arg_contracts, &ret_contracts, &free, None)?;
        validate_runtime_buffer_aliases(
            &self.abi,
            &addresses(args),
            &arg_contracts,
            &addresses(rets),
            &ret_contracts,
        )
        .map_err(RuntimeError::Aliasing)?;

        let mut builder = AsyncKernelLaunchBuilder::new(self.function.clone());
        for binding in certified.bindings() {
            match *binding {
                KernelParamBinding::DeviceArg(index) => {
                    builder.push_scalar_arg(args[index as usize].storage().cu_deviceptr());
                }
                KernelParamBinding::DeviceRet(index) => {
                    builder.push_scalar_arg(rets[index as usize].storage().cu_deviceptr());
                }
                KernelParamBinding::TmaInput { arg_index, spec } => {
                    self.push_tensor_map(&mut builder, &spec, args[arg_index as usize])?;
                }
                KernelParamBinding::TmaOutput { ret_index, spec } => {
                    self.push_tensor_map(&mut builder, &spec, rets[ret_index as usize])?;
                }
                KernelParamBinding::ScalarU32(bits) | KernelParamBinding::ScalarF32Bits(bits) => {
                    builder.push_scalar_arg(bits);
                }
                KernelParamBinding::ScalarU64(bits) | KernelParamBinding::ScalarF64Bits(bits) => {
                    builder.push_scalar_arg(bits);
                }
            }
        }
        if self.abi.required_cluster != [1, 1, 1] {
            builder.set_cluster_dim(self.abi.required_cluster.into());
        }
        let config = LaunchConfig {
            grid_dim: certified.grid().into(),
            block_dim: self.abi.required_block.into(),
            shared_mem_bytes: self.abi.smem_bytes,
        };
        // SAFETY: whoever loaded the kernel promised its code honours `abi`. `eval_launch` derived
        // the grid and every parameter from that ABI and these buffers; block, cluster and shared
        // memory are the ABI's own; none of the buffers overlap in a way the ABI forbids; and only
        // `Stream` and `Graph` can run this, which hold them all until it is done.
        let kernel = unsafe { builder.finalize_unchecked(config) };
        let held = |tensors: &[&Tensor], written: bool| -> Vec<(RawDeviceBuffer, bool)> {
            let storage = |tensor: &&Tensor| (tensor.storage().clone(), written);
            tensors.iter().map(storage).collect()
        };
        let zeroed = self.abi.zeroed_ret_indices.iter();
        Ok(Launch {
            context: context.clone(),
            buffers: [held(args, false), held(rets, true)].concat(),
            zeroed: zeroed
                .map(|&index| rets[index as usize].storage().clone())
                .collect(),
            kernel,
        })
    }

    fn push_tensor_map(
        &self,
        builder: &mut AsyncKernelLaunchBuilder<'static>,
        spec: &TmaTiledSpec,
        tensor: &Tensor,
    ) -> Result<(), RuntimeError> {
        let address = std::ptr::without_provenance_mut(tensor.address());
        // SAFETY: `spec` was derived from this tensor's contract, which its storage satisfies, and
        // the launch holds that storage for as long as the descriptor is used.
        let descriptor = unsafe { encode_tma_tiled(spec, self.target, address) }?;
        builder.push_scalar_arg(descriptor);
        Ok(())
    }
}

/// One checked launch of a [`Kernel`], holding every buffer it uses.
#[must_use = "a launch does nothing until it is run or recorded"]
#[derive(Debug)]
pub struct Launch {
    /// The kernel's, and every buffer's.
    context: Arc<Context>,
    /// Every buffer, and whether the kernel writes it.
    pub(crate) buffers: Vec<(RawDeviceBuffer, bool)>,
    /// Results the kernel adds into, so they must start at zero.
    zeroed: Vec<RawDeviceBuffer>,
    kernel: AsyncKernelLaunch<'static>,
}

impl Launch {
    /// Puts the launch on the stream of `context`, or records it if that stream is recording. The
    /// caller has taken `buffers` and holds them until that stream, or the graph, is done.
    pub(crate) fn enqueue(self, context: &ExecutionContext) -> Result<(), DeviceError> {
        if &self.context != context.get_cuda_stream().context() {
            return Err(INVALID_CONTEXT.into());
        }
        for storage in self.zeroed {
            let (address, bytes) = (storage.cu_deviceptr(), storage.len_bytes());
            // SAFETY: the storage is `bytes` long, and is one of the buffers the caller holds.
            unsafe { memset_d8_async(address, 0, bytes, context.get_cuda_stream()) }?;
        }
        // SAFETY: the stream is in the kernel's context, and the caller holds every buffer the
        // parameters point into.
        unsafe { self.kernel.execute(context) }
    }
}

#[derive(Clone, Copy)]
enum Code {
    /// Compiled for one compute capability.
    Machine,
    /// Compiled by the driver for the device at load.
    Ptx,
}

fn require_target(gpu: &Gpu, target: TargetSm, code: Code) -> Result<(), RuntimeError> {
    let device = gpu.context().compute_capability()?;
    if runs_on(target, code, device) {
        Ok(())
    } else {
        Err(RuntimeError::Target { target, device })
    }
}

/// Whether a device of compute capability `device` runs `code` built for `target`.
///
/// Machine code runs on later minor revisions of its own major. PTX compiles for any later device.
/// An architecture-accelerated target (`sm_90a`) runs on exactly its own, in either form.
fn runs_on(target: TargetSm, code: Code, device: (i32, i32)) -> bool {
    let Some((major, minor)) = target.compute_capability() else {
        return false;
    };
    let built_for = (major as i32, minor as i32);
    if target.is_arch_accelerated() {
        return device == built_for;
    }
    match code {
        Code::Machine => device.0 == built_for.0 && device.1 >= built_for.1,
        Code::Ptx => device >= built_for,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_runs_only_where_cuda_says_it_does() {
        for (target, code, device, runs) in [
            (TargetSm::Sm80, Code::Machine, (8, 0), true),
            (TargetSm::Sm80, Code::Machine, (8, 9), true),
            (TargetSm::Sm89, Code::Machine, (8, 0), false),
            (TargetSm::Sm80, Code::Machine, (9, 0), false),
            (TargetSm::Sm80, Code::Ptx, (9, 0), true),
            (TargetSm::Sm90, Code::Ptx, (8, 9), false),
            (TargetSm::Sm90a, Code::Machine, (9, 0), true),
            (TargetSm::Sm100a, Code::Machine, (10, 3), false),
            (TargetSm::Sm100a, Code::Ptx, (10, 3), false),
        ] {
            assert_eq!(
                runs_on(target, code, device),
                runs,
                "{target} on {device:?}"
            );
        }
    }
}
