#![deny(unsafe_code)]
//! Runs StableHLO programs through the PJRT C API, so that JAX and other frontends can use Rime as a device.
//!
//! A program goes through these steps, each a module:
//!
//! 1. [`read`] turns MLIR bytecode or text into a tree of operations.
//! 2. [`program`] gives each operation its meaning and checks its shapes. Some are others put together ([`composed`]).
//! 3. [`partition`] has it as what one device does, with the exchanges between them that this takes.
//! 4. [`compile`] finds kernels for what Rime has them for, makes loops of the rest, and has [`rime_graph`] order the
//!    operations and place what they compute.
//! 5. A [`Backend`] runs the plan: [`host`] here, by the definition of each operation ([`eval`]).
//!
//! [`client`] is a PJRT client in safe Rust. [`abi`] is the only unsafe part: it turns the C API's arguments into
//! calls of the client and back, and does nothing else. A compiled program is written down as bytes, which another
//! process of the same build loads with nothing compiled, by [`serial`].

// Constants keep the names C has for them.
#[allow(unsafe_code, non_upper_case_globals)]
mod abi;
mod ahead;
mod alike;
mod apart;
pub mod client;
pub mod cluster;
pub mod compile;
mod composed;
mod error;
mod eval;
pub mod exchange;
mod fingerprint;
#[cfg(test)]
mod fixtures;
mod flat;
mod frames;
mod fuse;
mod fusion;
mod next;
pub mod host;
pub mod kernel;
mod number;
pub mod options;
mod partition;
pub mod plan;
mod placement;
pub mod program;
mod read;
mod serial;
mod simplify;
mod spaces;
pub mod sharding;

pub use abi::{Api, Plugin, TopologyInfo, Value, api, layout};
pub use client::Backend;
pub use compile::{DEFAULT_DRIVER_PTX, Target};
pub use error::{Code, Error};
pub use number::Element;

/// This crate's build: a digest of the sources of it and of every crate it depends on by path (`build.rs`), which
/// names what wrote a serialized executable (`serial`) and the platform's version a frontend keys its compiled
/// programs by.
pub const BUILD: &str = env!("RIME_PJRT_BUILD");
