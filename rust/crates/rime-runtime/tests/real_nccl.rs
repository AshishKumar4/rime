//! NVIDIA's own NCCL, which needs no GPU to be loaded: that it has each function this crate calls, by the name
//! this crate has for it, and a version that will do.

use rime_runtime::{CommunicatorId, RuntimeError};

#[test]
#[ignore = "needs libnccl.so.2, on the library path"]
fn nccl_has_what_is_asked_of_it() {
    let id = CommunicatorId::new();
    // Making an id may need a network. Finding the functions comes first.
    assert!(!matches!(id, Err(RuntimeError::NoNccl(_))), "{id:?}");
}
