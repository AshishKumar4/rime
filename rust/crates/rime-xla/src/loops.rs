//! Kernels for whatever has none of its own: loops over the elements of tensors, with every operation on an element in
//! them.

use rime_ptx::codegen::certify::EmitError;
pub use rime_ptx::codegen::loops::{
    Binary, Buffer, Compare, Fold, Index, Loops, LoopsError, MOST_BUFFERS, Node, Part, Store, Ty, Unary, has_binary,
    has_reduction, has_unary,
};

use crate::XlaError;
use crate::compile::EmittedKernel;
use crate::plan::driver_ptx_supports_target;
use crate::wire::DeviceTarget;

/// Compiles `loops` for `target`, whose driver assembles it. Where it is too large for one kernel, that is
/// [`XlaError::UnsupportedLoops`].
pub fn compile_loops(loops: &Loops, target: &DeviceTarget) -> Result<EmittedKernel, XlaError> {
    let known = target.to_target_sm();
    let known = known.filter(|sm| driver_ptx_supports_target(*sm, target.driver_ptx_major, target.driver_ptx_minor));
    let sm = known.ok_or_else(|| XlaError::Verification(format!("no kernel can be compiled for {target:?}")))?;
    let kernel = rime_ptx::codegen::loops::emit(loops, sm).map_err(|why| match why {
        EmitError::Plan(why @ (LoopsError::TooLarge | LoopsError::Target(_))) => XlaError::UnsupportedLoops(why),
        why => XlaError::Verification(format!("{why:?}")),
    })?;
    let contracts = |buffers: &[Buffer]| buffers.iter().map(Buffer::contract).collect();
    Ok(EmittedKernel { kernel, args: contracts(&loops.inputs), rets: contracts(&loops.outputs), scalars: Vec::new() })
}
