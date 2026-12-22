//! Core algebra engine error, saturation limit, telemetry, and MILP session re-exports.
//!
//! All saturation, pricing, in-process MILP/B&B extraction, and direct `CheckedDag` boundary
//! validation run natively through [`crate::egraph`].

use std::collections::BTreeMap;

use rime_facts::FactsError;
use thiserror::Error;

pub use crate::milp::{MilpProblem, MilpSession, ResolvedMilpChoices};
use crate::validate::ValidationError;

/// Derived saturation budget (`engine.Saturation`): nodes at `growth` per equation and iterations
/// at `depth` per longest chain level, each at least 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Saturation {
    pub growth: usize,
    pub depth: usize,
}

pub const DEFAULT_SATURATION: Saturation = Saturation {
    growth: 64,
    depth: 4,
};

#[derive(Debug, Error)]
pub enum AlgebraError {
    #[error("invalid saturation limits: growth={growth}, depth={depth} (both must be >= 1)")]
    InvalidSaturation { growth: usize, depth: usize },
    #[error("saturation limits overflow: growth={growth}, equations={equations}, depth={depth}, chain_depth={chain_depth}")]
    SaturationOverflow {
        growth: usize,
        equations: usize,
        depth: usize,
        chain_depth: usize,
    },
    #[error("unknown ruleset {0:?}")]
    UnknownRuleset(String),
    #[error("e-graph execution failed: {0}")]
    Egglog(String),
    #[error("extraction found no valid acyclic DAG for root {0:?}")]
    ExtractionFailed(String),
    #[error("extracted DAG failed boundary validation: {0}")]
    ValidationFailed(#[from] ValidationError),
    #[error("greedy extraction priced {greedy:.6e} above exact optimum {exact:.6e}")]
    GreedyDearerThanExact { greedy: f64, exact: f64 },
    #[error(transparent)]
    Facts(#[from] FactsError),
    #[error("product pricing failed: {0}")]
    Product(String),
    #[error("node {op:?} is priced with a NaN or a negative amount, which no extraction orders")]
    Unpriced { op: String },
}

impl Saturation {
    pub fn new(growth: usize, depth: usize) -> Result<Self, AlgebraError> {
        if growth < 1 || depth < 1 {
            return Err(AlgebraError::InvalidSaturation { growth, depth });
        }
        Ok(Self { growth, depth })
    }

    pub fn checked_limits(
        self,
        equations: usize,
        chain_depth: usize,
    ) -> Result<(usize, usize), AlgebraError> {
        let eq_n = if equations == 0 { 1 } else { equations };
        let dep_n = if chain_depth == 0 { 1 } else { chain_depth };
        let node_limit = self.growth.checked_mul(eq_n).ok_or(AlgebraError::SaturationOverflow {
            growth: self.growth,
            equations: eq_n,
            depth: self.depth,
            chain_depth: dep_n,
        })?;
        let iter_limit = self.depth.checked_mul(dep_n).ok_or(AlgebraError::SaturationOverflow {
            growth: self.growth,
            equations: eq_n,
            depth: self.depth,
            chain_depth: dep_n,
        })?;
        Ok((node_limit, iter_limit))
    }
}

/// Telemetry report matching `engine.AlgebraReport`.
#[derive(Debug, Clone)]
pub struct SaturationReport {
    pub equations: usize,
    pub admitted: Vec<String>,
    pub fired: BTreeMap<String, usize>,
    pub node_limit: usize,
    pub iter_limit: usize,
    pub iterations: usize,
    pub nodes: usize,
    pub limited: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_saturation_bounds_nodes_by_equations_and_iterations_by_depth() {
        assert!(Saturation::new(0, 5).is_err() && Saturation::new(3, 0).is_err());
        let saturation = Saturation::new(3, 5).unwrap();
        assert_eq!(saturation.checked_limits(2, 7).unwrap(), (6, 35));
        assert_eq!(saturation.checked_limits(0, 0).unwrap(), (3, 5));
        assert!(Saturation::new(usize::MAX, 1).unwrap().checked_limits(2, 1).is_err());
        assert!(Saturation::new(1, usize::MAX).unwrap().checked_limits(1, 2).is_err());
    }
}
