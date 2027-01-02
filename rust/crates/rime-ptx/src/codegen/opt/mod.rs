//! Post-lowering optimization of the PTX that certification and assembly both see.
//!
//! The pass ideas follow `rysana-os/ftlc` (MIT, af021ce, `src/cuda/ptx`). Here
//! operands, effects and register roles come from the same IR as the auditor.
//!
//! MIT License
//!
//! Copyright (c) 2026 Rysana, Inc.
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in all
//! copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//! SOFTWARE.

mod addresses;
mod analysis;
mod arith;
mod cfg;
mod coalesce;
mod convergence;
mod gvn;
mod ir;
mod memory;
mod placement;

use crate::codegen::abi::FormalScratchSpec;
use crate::codegen::ir::{PtxKernel, audit_kernel_ir};
use crate::codegen::legalize::NvidiaTargetFacts;

/// Register pressure for placement and the set of possible thread IDs
/// for scalar arithmetic. Neither depends on tensor-core instruction sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_threads_per_block: u32,
    pub thread_registers: u32,
}

impl From<NvidiaTargetFacts> for Limits {
    fn from(facts: NvidiaTargetFacts) -> Self {
        Self { max_threads_per_block: facts.max_threads_per_block, thread_registers: facts.thread_registers }
    }
}

/// Keep malformed input observable even when the offending statement is dead.
pub fn optimize_kernel(
    mut kernel: PtxKernel,
    limits: impl Into<Limits>,
    scratch: &[FormalScratchSpec],
) -> Result<PtxKernel, String> {
    let limits = limits.into();
    audit_kernel_ir(&kernel)?;
    // Only now are replay and resident-work guards part of the graph.
    kernel.body = crate::codegen::sync_check::bind_transfers(kernel.body);
    let mut code = cfg::Function::lift(&kernel)?;
    if !scratch.is_empty() {
        analysis::retain_bounds(&mut code);
    }
    memory::idle_barriers(&mut code);
    convergence::common_prefixes(&mut code);
    convergence::test_ahead(&mut code);
    placement::loops(&mut code, limits.thread_registers);
    gvn::dominated(&mut code);
    gvn::simplify(&mut code, limits.max_threads_per_block);
    analysis::remove_dead(&mut code);
    placement::sink(&mut code);
    coalesce::allocate(&mut code);
    code.lower(&mut kernel);
    crate::codegen::sync_check::check_rings(kernel.body.stmts()?, kernel.body.rings())?;
    Ok(kernel)
}

#[cfg(test)]
mod tests;
