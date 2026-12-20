//! Stage 6 explicit sharding specification, deterministic transfer rules, and self-verifying
//! collective transition planner (`rime_algebra::sharding`).
//!
//! Architecture & invariants:
//! - Pure safe Rust (`#![forbid(unsafe_code)]`) aligned with `rime_canon::region::Aval`.
//! - Per-dimension `PartitionSpec` tuples (`ShardingSpec::dims[d]`) strictly preserve axis order
//!   (outermost -> innermost): `P((x, y))` and `P((y, x))` represent distinct element ownership
//!   maps and are never sorted together.
//! - [`plan_reshard`] plans legal ordered suffix collectives (`LocalSlice`, `ReduceScatter`,
//!   `AllReduce`, `AllToAll`, `AllGather`, `MarkReduced`) and verifies actual per-rank contiguous
//!   shard offsets `[lo, hi)` on every step.
//! - [`transfer::simplify_singleton_group_gather`] rewrites singleton-axis gathers to broadcasts
//!   only under proven in-bounds or clamped index semantics (`GatherBoundsMode::PromiseInBounds`
//!   or `GatherBoundsMode::Clamp`).

mod reshard;
mod transfer;

use std::collections::{BTreeMap, BTreeSet};

use thiserror::Error;

pub use reshard::{CollectiveOp, ReshardPlan, plan_reshard};
pub use transfer::{
    DotDims, GatherBoundsMode, SingletonGatherRewrite, propagate_broadcast_in_dim,
    propagate_dot_general, propagate_elementwise, propagate_reduce_sum,
    simplify_singleton_group_gather,
};

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ShardingError {
    #[error("invalid mesh: {0}")]
    InvalidMesh(String),
    #[error("invalid sharding spec: {0}")]
    InvalidSpec(String),
    #[error("invalid op sharding propagation: {0}")]
    InvalidPropagation(String),
    #[error("contracting dimension sharding mismatch: {0}")]
    ContractingMismatch(String),
    #[error("unreduced operand disallowed on nonlinear op {op}: unreduced axes {axes:?}")]
    NonlinearUnreduced { op: String, axes: Vec<String> },
    #[error("reshard verification failed: {0}")]
    VerificationFailed(String),
}

/// Ordered multi-dimensional device mesh (axis order is semantically preserved).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceMesh {
    axes: Vec<(String, u32)>,
    index: BTreeMap<String, (usize, u32)>,
}

impl DeviceMesh {
    pub fn new(axes: Vec<(String, u32)>) -> Result<Self, ShardingError> {
        let mut index = BTreeMap::new();
        let mut total: u128 = 1;
        for (pos, (name, size)) in axes.iter().enumerate() {
            if name.is_empty() {
                return Err(ShardingError::InvalidMesh(
                    "mesh axis name must be non-empty".into(),
                ));
            }
            if *size == 0 {
                return Err(ShardingError::InvalidMesh(format!(
                    "mesh axis {name:?} size must be positive"
                )));
            }
            if index.insert(name.clone(), (pos, *size)).is_some() {
                return Err(ShardingError::InvalidMesh(format!(
                    "duplicate mesh axis {name:?}"
                )));
            }
            total = total
                .checked_mul(u128::from(*size))
                .ok_or_else(|| ShardingError::InvalidMesh("mesh device count overflow".into()))?;
            if total > u128::from(u64::MAX) {
                return Err(ShardingError::InvalidMesh(
                    "mesh device count exceeds u64::MAX".into(),
                ));
            }
        }
        Ok(Self { axes, index })
    }

    pub fn axes(&self) -> &[(String, u32)] {
        &self.axes
    }

    pub fn axis_size(&self, name: &str) -> Option<u32> {
        self.index.get(name).map(|&(_, sz)| sz)
    }

    pub fn axis_order(&self, name: &str) -> Option<usize> {
        self.index.get(name).map(|&(pos, _)| pos)
    }

    pub fn total_devices(&self) -> u64 {
        self.axes.iter().map(|(_, s)| u64::from(*s)).product()
    }

    pub fn axes_product<'a>(
        &self,
        axes: impl IntoIterator<Item = &'a str>,
    ) -> Result<u64, ShardingError> {
        let mut prod: u128 = 1;
        for a in axes {
            let sz = self
                .axis_size(a)
                .ok_or_else(|| ShardingError::InvalidSpec(format!("unknown mesh axis {a:?}")))?;
            prod = prod
                .checked_mul(u128::from(sz))
                .ok_or_else(|| ShardingError::InvalidSpec("sharding factor overflow".into()))?;
            if prod > u128::from(u64::MAX) {
                return Err(ShardingError::InvalidSpec(
                    "sharding factor exceeds u64::MAX".into(),
                ));
            }
        }
        Ok(prod as u64)
    }

    /// Strips size-1 trivial axes while **preserving exact tuple order** for dimension specs.
    pub(crate) fn strip_trivial_ordered(
        &self,
        axes: impl IntoIterator<Item = String>,
    ) -> Result<Vec<String>, ShardingError> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        for a in axes {
            let Some(&(_, sz)) = self.index.get(&a) else {
                return Err(ShardingError::InvalidSpec(format!("unknown mesh axis {a:?}")));
            };
            if !seen.insert(a.clone()) {
                return Err(ShardingError::InvalidSpec(format!(
                    "duplicate axis {a:?} in axis list"
                )));
            }
            if sz > 1 {
                out.push(a);
            }
        }
        Ok(out)
    }

    /// Canonicalizes an unordered axis set (`unreduced`/`reduced`) into mesh axis order,
    /// dropping size-1 trivial axes.
    pub(crate) fn canonical_axis_set(
        &self,
        axes: impl IntoIterator<Item = String>,
    ) -> Result<Vec<String>, ShardingError> {
        let mut ordered: Vec<(usize, String)> = Vec::new();
        let mut seen = BTreeSet::new();
        for a in axes {
            let Some(&(pos, sz)) = self.index.get(&a) else {
                return Err(ShardingError::InvalidSpec(format!("unknown mesh axis {a:?}")));
            };
            if !seen.insert(a.clone()) {
                return Err(ShardingError::InvalidSpec(format!(
                    "duplicate axis {a:?} in axis set"
                )));
            }
            if sz > 1 {
                ordered.push((pos, a));
            }
        }
        ordered.sort_by_key(|(pos, _)| *pos);
        Ok(ordered.into_iter().map(|(_, a)| a).collect())
    }
}

/// Explicit sharding specification matching JAX Explicit `PartitionSpec` + `unreduced`/`reduced`.
///
/// `dims[d]` is an **ordered tuple** (outermost axis first, innermost axis last).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardingSpec {
    pub dims: Vec<Vec<String>>,
    pub unreduced: BTreeSet<String>,
    pub reduced: BTreeSet<String>,
}

impl ShardingSpec {
    pub fn replicated(rank: usize) -> Self {
        Self {
            dims: vec![Vec::new(); rank],
            unreduced: BTreeSet::new(),
            reduced: BTreeSet::new(),
        }
    }

    pub fn validate(&self, mesh: &DeviceMesh, shape: &[u64]) -> Result<(), ShardingError> {
        if self.dims.len() != shape.len() {
            return Err(ShardingError::InvalidSpec(format!(
                "sharding rank {} does not match tensor rank {}",
                self.dims.len(),
                shape.len()
            )));
        }
        let mut used: BTreeSet<&str> = BTreeSet::new();
        for (dim_idx, (dim_axes, &dim_size)) in self.dims.iter().zip(shape.iter()).enumerate() {
            let mut factor: u128 = 1;
            for axis in dim_axes {
                let sz = mesh.axis_size(axis).ok_or_else(|| {
                    ShardingError::InvalidSpec(format!(
                        "dim {dim_idx} references unknown mesh axis {axis:?}"
                    ))
                })?;
                if !used.insert(axis.as_str()) {
                    return Err(ShardingError::InvalidSpec(format!(
                        "mesh axis {axis:?} appears multiple times in sharding spec"
                    )));
                }
                factor *= u128::from(sz);
            }
            if factor > 1 && u128::from(dim_size) % factor != 0 {
                return Err(ShardingError::InvalidSpec(format!(
                    "dim {dim_idx} size {dim_size} is not divisible by sharding factor {factor}"
                )));
            }
        }
        for axis in &self.unreduced {
            if mesh.axis_size(axis).is_none() {
                return Err(ShardingError::InvalidSpec(format!(
                    "unreduced references unknown mesh axis {axis:?}"
                )));
            }
            if !used.insert(axis.as_str()) {
                return Err(ShardingError::InvalidSpec(format!(
                    "mesh axis {axis:?} cannot be both sharded and unreduced"
                )));
            }
        }
        for axis in &self.reduced {
            if mesh.axis_size(axis).is_none() {
                return Err(ShardingError::InvalidSpec(format!(
                    "reduced references unknown mesh axis {axis:?}"
                )));
            }
            if !used.insert(axis.as_str()) {
                return Err(ShardingError::InvalidSpec(format!(
                    "mesh axis {axis:?} cannot appear in reduced alongside dims or unreduced"
                )));
            }
        }
        Ok(())
    }

    /// Strips size-1 trivial axes while **preserving exact per-dimension tuple order**.
    pub fn canonical(&self, mesh: &DeviceMesh) -> Result<Self, ShardingError> {
        let mut dims = Vec::with_capacity(self.dims.len());
        for d in &self.dims {
            dims.push(mesh.strip_trivial_ordered(d.iter().cloned())?);
        }
        let unreduced: BTreeSet<String> = mesh
            .canonical_axis_set(self.unreduced.iter().cloned())?
            .into_iter()
            .collect();
        let reduced: BTreeSet<String> = mesh
            .canonical_axis_set(self.reduced.iter().cloned())?
            .into_iter()
            .collect();
        Ok(Self {
            dims,
            unreduced,
            reduced,
        })
    }

    pub fn local_shape(
        &self,
        mesh: &DeviceMesh,
        global_shape: &[u64],
    ) -> Result<Vec<u64>, ShardingError> {
        self.validate(mesh, global_shape)?;
        let mut out = Vec::with_capacity(global_shape.len());
        for (dim_axes, &dim_size) in self.dims.iter().zip(global_shape.iter()) {
            let factor = mesh.axes_product(dim_axes.iter().map(String::as_str))?;
            out.push(dim_size / factor);
        }
        Ok(out)
    }

    pub fn local_bytes(
        &self,
        mesh: &DeviceMesh,
        global_shape: &[u64],
        elem_bytes: u64,
    ) -> Result<u64, ShardingError> {
        let local = self.local_shape(mesh, global_shape)?;
        let mut elems: u128 = 1;
        for d in local {
            elems = elems.checked_mul(u128::from(d)).ok_or_else(|| {
                ShardingError::InvalidSpec("local tensor element count overflow".into())
            })?;
        }
        let bytes = elems.checked_mul(u128::from(elem_bytes)).ok_or_else(|| {
            ShardingError::InvalidSpec("local tensor byte size overflow".into())
        })?;
        u64::try_from(bytes)
            .map_err(|_| ShardingError::InvalidSpec("local tensor bytes exceed u64::MAX".into()))
    }

    /// Exact contiguous element range `[lo, hi)` owned by a device with mesh coordinates `coords`
    /// along dimension `dim` (outermost axis first, innermost axis last).
    ///
    /// Strictly validates `dim`, spec divisibility, presence of every sharded axis in `coords`,
    /// and `0 <= coords[axis] < mesh.axis_size(axis)`.
    pub fn owned_range(
        &self,
        mesh: &DeviceMesh,
        global_shape: &[u64],
        dim: usize,
        coords: &BTreeMap<String, u64>,
    ) -> Result<(u64, u64), ShardingError> {
        self.validate(mesh, global_shape)?;
        if dim >= global_shape.len() {
            return Err(ShardingError::InvalidSpec(format!(
                "dim {dim} out of range for rank {}",
                global_shape.len()
            )));
        }
        let mut lo: u128 = 0;
        let mut len: u128 = u128::from(global_shape[dim]);
        for axis in &self.dims[dim] {
            let sz = u64::from(
                mesh.axis_size(axis)
                    .ok_or_else(|| ShardingError::InvalidSpec(format!("unknown axis {axis:?}")))?,
            );
            let Some(&rank) = coords.get(axis) else {
                return Err(ShardingError::InvalidSpec(format!(
                    "missing mesh coordinate for sharded axis {axis:?}"
                )));
            };
            if rank >= sz {
                return Err(ShardingError::InvalidSpec(format!(
                    "coordinate {rank} for axis {axis:?} out of range 0..{sz}"
                )));
            }
            let piece = len / u128::from(sz);
            lo += u128::from(rank) * piece;
            len = piece;
        }
        Ok((lo as u64, (lo + len) as u64))
    }
}
