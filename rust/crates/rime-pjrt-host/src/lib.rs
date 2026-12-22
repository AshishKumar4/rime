#![deny(unsafe_code)]
//! The PJRT plugin that runs programs on the host, by the definition of each operation.
//!
//! It is a reference to check devices against, not a fast way to run anything. JAX finds it by its path:
//!
//! ```sh
//! PJRT_NAMES_AND_LIBRARY_PATHS=rime_host:target/release/librime_pjrt_host.so JAX_PLATFORMS=rime_host python ...
//! ```
//!
//! The option `num_devices` makes the host several devices.

use rime_pjrt::host::Host;
use rime_pjrt::{Api, Backend, Error, Plugin, Value};

struct HostPlugin;

impl Plugin for HostPlugin {
    fn open(options: &[(String, Value)]) -> Result<Box<dyn Backend>, Error> {
        let mut devices = 1;
        for (name, value) in options {
            devices = match (name.as_str(), value) {
                ("num_devices", Value::Integer(count)) => {
                    let count = u16::try_from(*count).ok().filter(|count| *count > 0);
                    count.ok_or_else(|| Error::invalid(format!("the host cannot be {value:?} devices")))?
                }
                _ => return Err(Error::invalid(format!("the host plugin has no option {name} of {value:?}"))),
            };
        }
        Ok(Box::new(Host::new(devices)))
    }
}

static API: Api = rime_pjrt::api::<HostPlugin>();

/// Where every PJRT frontend looks for a plugin's functions.
#[allow(unsafe_code)]
// SAFETY: no other function of this name is in a plugin, which is a library of its own.
#[unsafe(no_mangle)]
pub extern "C" fn GetPjrtApi() -> *const Api {
    &raw const API
}
