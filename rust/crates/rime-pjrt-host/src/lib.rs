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
use rime_pjrt::{Api, Backend, Error, Plugin, TopologyInfo, Value};

struct HostPlugin;

fn parse_devices(options: &[(String, Value)]) -> Result<Option<u16>, Error> {
    let mut devices = None;
    for (name, value) in options {
        devices = Some(match (name.as_str(), value) {
            ("num_devices", Value::Integer(count)) => {
                let count = u16::try_from(*count).ok().filter(|count| *count > 0);
                count.ok_or_else(|| Error::invalid(format!("the host cannot be {value:?} devices")))?
            }
            _ => return Err(Error::invalid(format!("the host plugin has no option {name} of {value:?}"))),
        });
    }
    Ok(devices)
}

impl Plugin for HostPlugin {
    fn open(options: &[(String, Value)]) -> Result<Box<dyn Backend>, Error> {
        Ok(Box::new(Host::new(parse_devices(options)?.unwrap_or(1))))
    }

    fn topology(name: &str, options: &[(String, Value)]) -> Result<TopologyInfo, Error> {
        let from_options = parse_devices(options)?;
        let from_name = if name.is_empty() {
            None
        } else {
            let count = name.parse::<u16>().ok().filter(|count| *count > 0);
            Some(count.ok_or_else(|| Error::invalid(format!("the host cannot be `{name}` devices")))?)
        };
        let devices = match (from_name, from_options) {
            (Some(a), Some(b)) if a != b => {
                return Err(Error::invalid(format!("conflicting host device counts: `{name}` vs {b}")));
            }
            (Some(n), _) | (None, Some(n)) => n,
            (None, None) => 1,
        };
        let host = Host::new(devices);
        Ok(TopologyInfo {
            name: host.name().into(),
            version: host.version().into(),
            target: host.target().clone(),
        })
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

rime_pjrt::export_memory_plan_abi!();
