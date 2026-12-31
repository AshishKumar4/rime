use std::sync::Arc;

use cuda_core::{Context, Module, RawDeviceBuffer};
use rime_facts::TargetSm;
use rime_ffi::bundle::ImageEntry;
use rime_ffi::tma_encode::encode_tma_tiled;
use rime_ptx::codegen::abi::{
    CertifiedLaunch, FormalKernelAbi, decode_formal_abi, validate_runtime_buffers,
    verify_ptx_header_matches_abi,
};
use rime_ptx::codegen::tma::{BufferContract, KernelParamBinding, TmaTiledSpec};

use crate::error::INVALID_CONTEXT;
use crate::owned::Owned;
use crate::work::{EntryPoint, Param, Work};
use crate::{Gpu, RuntimeError, Tensor};

/// A Rime kernel loaded on one device, with the ABI its launches are checked against.
#[derive(Clone, Debug)]
pub struct Kernel {
    function: Arc<EntryPoint>,
    abi: Arc<FormalKernelAbi>,
    target: TargetSm,
    pdl_producer: bool,
    pdl_consumer: bool,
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
    /// - write nothing but its results, and so an argument only where it is the same buffer as one;
    /// - write all of each result, and use nothing the result held before, unless the ABI has it start at
    ///   zeros or it is the same buffer as an argument;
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
        let module = Owned::new(gpu.context().clone(), module);
        Self::from_module(&module, &record.entry_symbol, abi, record.target_sm, (false, false))
    }

    /// Loads entry `symbol` of `ptx`, PTX for `target` that `rime-ptx` emitted with `abi`, which the driver compiles
    /// for `gpu`.
    ///
    /// # Safety
    /// As for [`load`](Self::load), of the PTX and the ABI beside it.
    pub unsafe fn load_ptx(
        gpu: &Gpu,
        ptx: &str,
        symbol: &str,
        abi: &FormalKernelAbi,
        target: TargetSm,
    ) -> Result<Self, RuntimeError> {
        verify_ptx_header_matches_abi(ptx, symbol, abi).map_err(RuntimeError::Abi)?;
        require_target(gpu, target, Code::Ptx)?;
        let module = gpu.context().load_module_from_ptx_src(ptx)?;
        let module = Owned::new(gpu.context().clone(), module);
        let pdl = if target_supports_pdl(target) {
            ptx_entry_pdl_flags(ptx, symbol)
        } else {
            (false, false)
        };
        Self::from_module(&module, symbol, abi.clone(), target, pdl)
    }

    fn from_module(
        module: &Arc<Module>,
        symbol: &str,
        abi: FormalKernelAbi,
        target: TargetSm,
        (pdl_producer, pdl_consumer): (bool, bool),
    ) -> Result<Self, RuntimeError> {
        let function = module.load_function(symbol)?;
        let function = EntryPoint::new(function.context().clone(), function);
        // Above the portable limit, the driver refuses shared memory a function has not opted into.
        function.set_max_dynamic_shared_memory_bytes(abi.smem_bytes)?;
        Ok(Self {
            function: Arc::new(function),
            abi: Arc::new(abi),
            target,
            pdl_producer,
            pdl_consumer,
        })
    }

    pub fn abi(&self) -> &FormalKernelAbi {
        &self.abi
    }

    pub(crate) fn context(&self) -> &Arc<Context> {
        self.function.context()
    }

    /// One launch reading `args` and writing `rets`, both in the ABI's order. `scalars` are the
    /// parameters the ABI leaves open, in order; it derives the others from the shapes.
    ///
    /// Nothing runs yet: [`Stream::run`](crate::Stream::run) runs the launch. To put launches in a
    /// graph, see [`Step`](crate::Step).
    pub fn launch(
        &self,
        args: &[&Tensor],
        rets: &[&Tensor],
        scalars: &[Scalar],
    ) -> Result<Launch, RuntimeError> {
        let context = self.context();
        if (args.iter().chain(rets)).any(|tensor| tensor.storage().context() != context) {
            return Err(INVALID_CONTEXT.into());
        }
        let buffers = |tensors: &[&Tensor]| -> Vec<Buffer> {
            let buffer = |tensor: &&Tensor| Buffer {
                contract: tensor.contract(),
                address: tensor.storage().cu_deviceptr(),
            };
            tensors.iter().map(buffer).collect()
        };
        let contracts = |tensors: &[&Tensor]| -> Vec<BufferContract> {
            tensors.iter().map(|tensor| tensor.contract()).collect()
        };
        let certified = self.certify(&contracts(args), &contracts(rets), scalars)?;
        let work = self.bind(&certified, &buffers(args), &buffers(rets), &[])?;
        let held = |tensors: &[&Tensor], written: bool| -> Vec<(RawDeviceBuffer, bool)> {
            let storage = |tensor: &&Tensor| (tensor.storage().clone(), written);
            tensors.iter().map(storage).collect()
        };
        let zeroed = self.zeroed().map(|index| rets[index].storage().clone());
        Ok(Launch {
            context: context.clone(),
            buffers: [held(args, false), held(rets, true)].concat(),
            zeroed: zeroed.collect(),
            work,
        })
    }

    /// The results the kernel adds into, which must hold zeros when it starts.
    pub(crate) fn zeroed(&self) -> impl Iterator<Item = usize> {
        self.abi
            .zeroed_ret_indices
            .iter()
            .map(|&index| index as usize)
    }

    /// What a launch on buffers of these shapes is, wherever they are.
    pub(crate) fn certify(
        &self,
        args: &[BufferContract],
        rets: &[BufferContract],
        scalars: &[Scalar],
    ) -> Result<CertifiedLaunch, RuntimeError> {
        let free: Vec<KernelParamBinding> = scalars.iter().copied().map(Into::into).collect();
        // Which buffers are the same is in their addresses, which `bind` checks.
        Ok(self.abi.eval_launch(self.target, args, rets, &free, None)?)
    }

    /// The launch `certified` describes, on the buffers it was certified for, its scratch parameters at the addresses
    /// `scratch` has.
    pub(crate) fn bind(
        &self,
        certified: &CertifiedLaunch,
        args: &[Buffer],
        rets: &[Buffer],
        scratch: &[u64],
    ) -> Result<Work, RuntimeError> {
        let split = |buffers: &[Buffer]| -> (Vec<usize>, Vec<BufferContract>) {
            (buffers.iter())
                .map(|buffer| (buffer.address as usize, buffer.contract))
                .unzip()
        };
        let ((arg_addresses, arg_contracts), (ret_addresses, ret_contracts)) =
            (split(args), split(rets));
        validate_runtime_buffers(
            &self.abi,
            &arg_addresses,
            &arg_contracts,
            &ret_addresses,
            &ret_contracts,
        )
        .map_err(RuntimeError::Buffers)?;
        let params = certified.bindings().iter().map(|binding| {
            Ok(match *binding {
                KernelParamBinding::DeviceArg(index) => Param::U64(args[index as usize].address),
                KernelParamBinding::DeviceRet(index) => Param::U64(rets[index as usize].address),
                KernelParamBinding::TmaInput { arg_index, spec } => {
                    self.tensor_map(&spec, args[arg_index as usize].address)?
                }
                KernelParamBinding::TmaOutput { ret_index, spec } => {
                    self.tensor_map(&spec, rets[ret_index as usize].address)?
                }
                KernelParamBinding::ScalarU32(bits) | KernelParamBinding::ScalarF32Bits(bits) => {
                    Param::U32(bits)
                }
                KernelParamBinding::ScalarU64(bits) | KernelParamBinding::ScalarF64Bits(bits) => {
                    Param::U64(bits)
                }
                KernelParamBinding::Scratch(index) => {
                    let (address, spec) = (scratch.get(usize::from(index)), self.abi.scratch_specs.get(usize::from(index)));
                    match (address, spec) {
                        (Some(address), Some(spec)) if address.is_multiple_of(u64::from(spec.min_align)) => Param::U64(*address),
                        _ => {
                            let given = scratch.len();
                            return Err(RuntimeError::Buffers(format!(
                                "scratch parameter {index} of {given} given, or at an address its ABI does not align"
                            )));
                        }
                    }
                }
            })
        });
        // Whoever loaded the kernel promised its code honours `abi`. `eval_launch` derived the grid and
        // every parameter from that ABI and these buffers' shapes, the rest are the ABI's own, and none
        // of the buffers overlap in a way it forbids.
        Ok(Work {
            function: self.function.clone(),
            grid: certified.grid(),
            block: self.abi.required_block,
            cluster: self.abi.required_cluster,
            smem_bytes: self.abi.smem_bytes,
            params: params.collect::<Result<_, RuntimeError>>()?,
            pdl_producer: self.pdl_producer,
            pdl_consumer: self.pdl_consumer,
        })
    }

    pub(crate) fn tensor_map(&self, spec: &TmaTiledSpec, address: u64) -> Result<Param, RuntimeError> {
        let address = std::ptr::without_provenance_mut(address as usize);
        // SAFETY: `spec` was derived from this buffer's contract, and whoever runs the launch holds the
        // buffer for as long as the descriptor is used.
        let map = unsafe { encode_tma_tiled(spec, self.target, address) }?;
        Ok(Param::TensorMap(Box::new(map)))
    }
}

/// Whether `target` supports Hopper/Blackwell Programmatic Dependent Launch (`griddepcontrol`, sm_90+).
const fn target_supports_pdl(target: TargetSm) -> bool {
    matches!(
        target,
        TargetSm::Sm90
            | TargetSm::Sm90a
            | TargetSm::Sm100
            | TargetSm::Sm100a
            | TargetSm::Sm103
            | TargetSm::Sm103a
            | TargetSm::Sm110
            | TargetSm::Sm110a
            | TargetSm::Sm120
            | TargetSm::Sm120a
            | TargetSm::Sm121
            | TargetSm::Sm121a
    )
}

/// Extracts `(pdl_producer, pdl_consumer)` strictly within the balanced `{ ... }` body of
/// `.entry <symbol>` using proper PTX tokenization (skipping `//` line comments, `/* ... */`
/// block comments, and `"..."` string literals both before and inside the entry, and matching exact
/// standalone `griddepcontrol.launch_dependents` / `griddepcontrol.wait` instruction tokens).
fn ptx_entry_pdl_flags(ptx: &str, symbol: &str) -> (bool, bool) {
    let bytes = ptx.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    let is_ident = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$' | b'.');
    let next_token = |idx: &mut usize| -> Option<&str> {
        while *idx < len {
            let b = bytes[*idx];
            if b.is_ascii_whitespace() {
                *idx += 1;
                continue;
            }
            if b == b'/' && *idx + 1 < len && bytes[*idx + 1] == b'/' {
                *idx += 2;
                while *idx < len && bytes[*idx] != b'\n' {
                    *idx += 1;
                }
                continue;
            }
            if b == b'/' && *idx + 1 < len && bytes[*idx + 1] == b'*' {
                *idx += 2;
                while *idx + 1 < len && !(bytes[*idx] == b'*' && bytes[*idx + 1] == b'/') {
                    *idx += 1;
                }
                *idx = (*idx + 2).min(len);
                continue;
            }
            if b == b'"' {
                *idx += 1;
                while *idx < len {
                    if bytes[*idx] == b'\\' && *idx + 1 < len {
                        *idx += 2;
                    } else if bytes[*idx] == b'"' {
                        *idx += 1;
                        break;
                    } else {
                        *idx += 1;
                    }
                }
                continue;
            }
            let start = *idx;
            if is_ident(b) {
                while *idx < len && is_ident(bytes[*idx]) {
                    *idx += 1;
                }
            } else {
                *idx += 1;
            }
            return Some(&ptx[start..*idx]);
        }
        None
    };

    while let Some(tok) = next_token(&mut i) {
        if tok != ".entry" {
            continue;
        }
        let Some(name) = next_token(&mut i) else {
            break;
        };
        if name != symbol {
            continue;
        }
        // Advance past parameter list to the opening `{` of the entry body (or `;` prototype).
        let mut found_body = false;
        while let Some(t) = next_token(&mut i) {
            if t == "{" {
                found_body = true;
                break;
            }
            if t == ";" {
                break;
            }
        }
        if !found_body {
            continue;
        }
        let mut depth = 1usize;
        let mut producer = false;
        let mut consumer = false;
        while depth > 0 {
            let Some(t) = next_token(&mut i) else {
                break;
            };
            match t {
                "{" => depth += 1,
                "}" => depth -= 1,
                "griddepcontrol.launch_dependents" => producer = true,
                "griddepcontrol.wait" => consumer = true,
                _ => {}
            }
        }
        return (producer, consumer);
    }
    (false, false)
}

#[cfg(test)]
mod pdl_tests {
    use super::ptx_entry_pdl_flags;

    #[test]
    fn ptx_entry_pdl_flags_ignores_comments_strings_and_siblings() {
        let ptx = r#"
            // .entry target() { griddepcontrol.wait; griddepcontrol.launch_dependents; }
            /* .entry target() { griddepcontrol.wait; } */
            .visible .entry sibling() {
                griddepcontrol.wait;
                griddepcontrol.launch_dependents;
                ret;
            }
            .visible .entry target(.param .u64 p0) {
                /* griddepcontrol.wait; */
                // griddepcontrol.launch_dependents;
                .pragma "griddepcontrol.wait";
                griddepcontrol.launch_dependents;
                ret;
            }
        "#;
        assert_eq!(ptx_entry_pdl_flags(ptx, "target"), (true, false));
        assert_eq!(ptx_entry_pdl_flags(ptx, "sibling"), (true, true));
        assert_eq!(ptx_entry_pdl_flags(ptx, "missing"), (false, false));
    }
}

/// Device memory of a known type and shape.
#[derive(Clone, Copy)]
pub(crate) struct Buffer {
    pub(crate) contract: BufferContract,
    pub(crate) address: u64,
}

/// One checked launch of a [`Kernel`], holding every buffer it uses.
#[must_use = "a launch does nothing until it is run"]
#[derive(Debug)]
pub struct Launch {
    /// The kernel's, and every buffer's.
    pub(crate) context: Arc<Context>,
    /// Every buffer, and whether the kernel writes it.
    pub(crate) buffers: Vec<(RawDeviceBuffer, bool)>,
    /// Results the kernel adds into, so they must start at zero.
    pub(crate) zeroed: Vec<RawDeviceBuffer>,
    pub(crate) work: Work,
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
