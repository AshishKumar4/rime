#![deny(unsafe_code)]
//! The PJRT plugin that runs programs on CUDA devices with Rime's kernels.
//!
//! ```sh
//! PJRT_NAMES_AND_LIBRARY_PATHS=rime_cuda:target/release/librime_pjrt_cuda.so JAX_PLATFORMS=rime_cuda python ...
//! ```
//!
//! It runs what Rime has kernels for: the composites that `rime-xla` plans, and products of two BF16 matrices. A
//! program with anything else is refused when it is compiled, with all it would need by name. Its devices are those
//! the process sees, which have to be alike: `CUDA_VISIBLE_DEVICES` chooses among others.

mod cuda_abi;
mod device;

use rime_pjrt::{Api, Backend, Error, Plugin, Target, TopologyInfo, Value};

use device::Cuda;

struct CudaPlugin;

impl Plugin for CudaPlugin {
    const STREAMS: bool = true;

    fn open(options: &[(String, Value)]) -> Result<Box<dyn Backend>, Error> {
        if let Some((name, value)) = options.first() {
            return Err(Error::invalid(format!("the CUDA plugin has no option {name} of {value:?}")));
        }
        Ok(Box::new(Cuda::open()?))
    }

    fn topology(name: &str, options: &[(String, Value)]) -> Result<TopologyInfo, Error> {
        Ok(TopologyInfo {
            name: device::PLATFORM_NAME.into(),
            version: device::PLATFORM_VERSION.into(),
            target: Target::cuda_offline(name, options)?,
        })
    }
}

static API: Api = rime_pjrt::api::<CudaPlugin>();

/// Where every PJRT frontend looks for a plugin's functions.
#[allow(unsafe_code)]
// SAFETY: no other function of this name is in a plugin, which is a library of its own.
#[unsafe(no_mangle)]
pub extern "C" fn GetPjrtApi() -> *const Api {
    &raw const API
}

rime_pjrt::export_memory_plan_abi!();
