//! Versioned, arena-indexed typed Region DAG captured at the post-JAX-transform seam.
//!
//! Preserves closed constant bindings, effects/tokens, nested `Manual`/`Explicit`/`Auto` mesh
//! axes and variance (`pvary`), and opaque call/AD boundaries by exact replay slot rather than
//! reconstructing jaxprs from StableHLO.

use thiserror::Error;

use crate::framing::DigestWriter;
use crate::keys::SemanticKey;

/// Schema version of the post-transform Region DAG IR.
pub const REGION_IR_VERSION: u32 = 3;

const DOMAIN_REGION_SEMANTIC_V3: &[u8] = b"dew.region.semantic.v3";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AvalId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VarId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegionId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OpaqueBoundaryId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AxisMode {
    Auto = 0,
    Explicit = 1,
    Manual = 2,
}

impl AxisMode {
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Auto),
            1 => Some(Self::Explicit),
            2 => Some(Self::Manual),
            _ => None,
        }
    }
}

/// Mesh axis descriptor. Semantic hashing can omit concrete axis size (`unsized`) so 1-GPU and
/// 8-GPU derivations share keys while replay retains concrete sizes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MeshAxis {
    pub name: String,
    pub mode: AxisMode,
    pub size: Option<u32>,
}

/// Abstract value preserving full JAX placement identity (`terms.py:498-514`): shape, dtype,
/// weak type, mesh axes, PartitionSpec (partitions + unreduced/reduced/unreduced_kind), memory
/// kind, memory space, layout, and manual axis type (varying/unreduced/reduced/unreduced_kind).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Aval {
    pub dtype: String,
    pub shape: Vec<i64>,
    pub weak_type: bool,
    pub mesh_axes: Vec<MeshAxis>,
    /// Partition spec per tensor dimension (empty vec = replicated, else axis name(s)).
    pub partition_spec: Vec<Vec<String>>,
    pub spec_unreduced: Vec<String>,
    pub spec_reduced: Vec<String>,
    pub spec_unreduced_kind: Option<String>,
    pub memory_kind: Option<String>,
    pub memory_space: Option<String>,
    /// Canonical encoded layout bytes (empty = absent/default).
    pub layout_bytes: Vec<u8>,
    /// Manual axes along which this value varies (`jax_core.pvary_p` / `manual_axis_type.varying`).
    pub varying_axes: Vec<String>,
    pub manual_unreduced: Vec<String>,
    pub manual_reduced: Vec<String>,
    pub manual_unreduced_kind: Option<String>,
}

/// Closed-over constant binding captured alongside its typed content digest and replay slot.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ConstBinding {
    pub var: VarId,
    pub content_digest: [u8; 32],
    pub is_fully_addressable: bool,
    /// Exact index into the caller's replay constant table.
    pub replay_slot: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum OpaqueKind {
    Pjit = 0,
    CustomVjp = 1,
    CustomJvp = 2,
    Remat = 3,
    Scan = 4,
    Cond = 5,
    While = 6,
    MarkedCall = 7,
    ExternalCall = 8,
}

impl OpaqueKind {
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Pjit),
            1 => Some(Self::CustomVjp),
            2 => Some(Self::CustomJvp),
            3 => Some(Self::Remat),
            4 => Some(Self::Scan),
            5 => Some(Self::Cond),
            6 => Some(Self::While),
            7 => Some(Self::MarkedCall),
            8 => Some(Self::ExternalCall),
            _ => None,
        }
    }
}

/// Opaque call or AD boundary preserved for exact replay without StableHLO round-tripping.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct OpaqueBoundary {
    pub kind: OpaqueKind,
    pub name: String,
    /// Canonical identity digest of the boundary's static payload / rule metadata.
    pub metadata_digest: [u8; 32],
    /// Exact index into the host replay table for reconstructing the untouched JAX call.
    pub replay_slot: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Atom {
    Var(VarId),
    /// Literal value represented by its canonical content digest + dtype/shape aval.
    Literal {
        aval: AvalId,
        value_digest: [u8; 32],
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EqnNode {
    pub primitive: String,
    pub invars: Vec<Atom>,
    pub outvars: Vec<VarId>,
    /// Canonical digest of primitive static parameters (already normalized via `CanonArena`).
    pub params_digest: [u8; 32],
    pub effects: Vec<String>,
    pub subregions: Vec<RegionId>,
    pub opaque_boundary: Option<OpaqueBoundaryId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionBody {
    pub constvars: Vec<ConstBinding>,
    pub invars: Vec<VarId>,
    pub outvars: Vec<Atom>,
    pub eqns: Vec<EqnNode>,
    pub effects: Vec<String>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum RegionError {
    #[error("region id {0} out of bounds for arena with {1} regions")]
    InvalidRegion(u32, usize),
    #[error("aval id {0} out of bounds for arena with {1} avals")]
    InvalidAval(u32, usize),
    #[error("var id {0} out of bounds for arena with {1} vars")]
    InvalidVar(u32, usize),
    #[error("opaque boundary id {0} out of bounds for arena with {1} boundaries")]
    InvalidBoundary(u32, usize),
    #[error("cyclic subregion reference detected at region {0}")]
    CyclicSubregion(u32),
    #[error("variable {0} bound twice in a region")]
    DuplicateBinder(u32),
}

/// Number locals by binder order and free operands by first use. A child closure is
/// reusable across callers because its free operands are bound at each call site.
#[derive(Default)]
struct Scope {
    locals: std::collections::HashMap<VarId, u32>,
    captures: std::collections::HashMap<VarId, u32>,
    operands: Vec<VarId>,
}

impl Scope {
    fn bind(&mut self, v: VarId) -> Result<(), RegionError> {
        let slot = self.locals.len() as u32;
        if self.locals.insert(v, slot).is_some() {
            return Err(RegionError::DuplicateBinder(v.0));
        }
        Ok(())
    }

    fn capture(&mut self, v: VarId) -> u32 {
        *self.captures.entry(v).or_insert_with(|| {
            let slot = self.operands.len() as u32;
            self.operands.push(v);
            slot
        })
    }
}

/// Local and closure slots have independent namespaces.
pub fn write_slot(w: &mut DigestWriter, capture: bool, slot: u32) {
    let tag = if capture { 2 } else { 1 };
    w.write_u8(tag);
    w.write_u32(slot);
}

/// Arena owning a post-transform typed region DAG and all its nested subregions.
#[derive(Debug, Clone, Default)]
pub struct RegionArena {
    pub avals: Vec<Aval>,
    /// Maps `VarId(i)` -> `AvalId`.
    pub var_avals: Vec<AvalId>,
    pub boundaries: Vec<OpaqueBoundary>,
    pub regions: Vec<RegionBody>,
}

impl RegionArena {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_aval(&mut self, aval: Aval) -> AvalId {
        let id = AvalId(self.avals.len() as u32);
        self.avals.push(aval);
        id
    }

    pub fn add_var(&mut self, aval: AvalId) -> Result<VarId, RegionError> {
        if (aval.0 as usize) >= self.avals.len() {
            return Err(RegionError::InvalidAval(aval.0, self.avals.len()));
        }
        let id = VarId(self.var_avals.len() as u32);
        self.var_avals.push(aval);
        Ok(id)
    }

    pub fn add_boundary(&mut self, boundary: OpaqueBoundary) -> OpaqueBoundaryId {
        let id = OpaqueBoundaryId(self.boundaries.len() as u32);
        self.boundaries.push(boundary);
        id
    }

    pub fn add_region(&mut self, body: RegionBody) -> RegionId {
        let id = RegionId(self.regions.len() as u32);
        self.regions.push(body);
        id
    }

    /// Computes the SKU-independent `SemanticKey` of `root` using an explicit iterative stack
    /// (zero recursion). Variables are alpha-normalized by binder order inside each region so
    /// identical regions with different JAX `Var` ids produce identical `SemanticKey`s.
    pub fn semantic_key(
        &self,
        root: RegionId,
        numerics_policy: &str,
        unsized_mesh: bool,
    ) -> Result<SemanticKey, RegionError> {
        let root_idx = root.0 as usize;
        if root_idx >= self.regions.len() {
            return Err(RegionError::InvalidRegion(root.0, self.regions.len()));
        }

        // Compute post-order over reachable subregions iteratively (rejecting cycles).
        let mut state: Vec<u8> = vec![0; self.regions.len()]; // 0=unvisited, 1=visiting, 2=done
        let mut postorder: Vec<usize> = Vec::new();
        let mut stack: Vec<(usize, bool)> = vec![(root_idx, false)];

        while let Some((rid, expanded)) = stack.pop() {
            if expanded {
                state[rid] = 2;
                postorder.push(rid);
                continue;
            }
            if state[rid] == 2 {
                continue;
            }
            if state[rid] == 1 {
                return Err(RegionError::CyclicSubregion(rid as u32));
            }
            state[rid] = 1;
            stack.push((rid, true));
            let body = &self.regions[rid];
            for eqn in body.eqns.iter().rev() {
                for &sub in eqn.subregions.iter().rev() {
                    let sid = sub.0 as usize;
                    if sid >= self.regions.len() {
                        return Err(RegionError::InvalidRegion(sub.0, self.regions.len()));
                    }
                    if state[sid] == 1 {
                        return Err(RegionError::CyclicSubregion(sub.0));
                    }
                    if state[sid] == 0 {
                        stack.push((sid, false));
                    }
                }
            }
        }

        let mut region_hashes: Vec<[u8; 32]> = vec![[0u8; 32]; self.regions.len()];
        let mut operands = vec![Vec::new(); self.regions.len()];
        for &rid in &postorder {
            let body = &self.regions[rid];
            let mut scope = Scope::default();
            let mut w = DigestWriter::new(DOMAIN_REGION_SEMANTIC_V3);
            w.write_u32(REGION_IR_VERSION);
            w.write_str(numerics_policy);
            w.write_bool(unsized_mesh);

            // Bind closed constants in positional order.
            w.write_u64(body.constvars.len() as u64);
            for cb in &body.constvars {
                let aval_id = self.var_aval(cb.var)?;
                scope.bind(cb.var)?;
                self.write_aval(&mut w, aval_id, unsized_mesh)?;
                w.write_bool(cb.is_fully_addressable);
                w.write_hash32(&cb.content_digest);
            }

            // Bind region inputs in positional order.
            w.write_u64(body.invars.len() as u64);
            for &v in &body.invars {
                let aval_id = self.var_aval(v)?;
                scope.bind(v)?;
                self.write_aval(&mut w, aval_id, unsized_mesh)?;
            }

            // Region-level effects.
            w.write_u64(body.effects.len() as u64);
            for eff in &body.effects {
                w.write_str(eff);
            }

            // Equations in topological order.
            w.write_u64(body.eqns.len() as u64);
            for eqn in &body.eqns {
                w.write_str(&eqn.primitive);
                w.write_hash32(&eqn.params_digest);

                w.write_u64(eqn.effects.len() as u64);
                for eff in &eqn.effects {
                    w.write_str(eff);
                }

                w.write_u64(eqn.invars.len() as u64);
                for atom in &eqn.invars {
                    self.write_atom(&mut w, *atom, &mut scope, unsized_mesh)?;
                }

                w.write_u64(eqn.subregions.len() as u64);
                for &sub in &eqn.subregions {
                    let child = sub.0 as usize;
                    w.write_hash32(&region_hashes[child]);
                    w.write_u64(operands[child].len() as u64);
                    for &v in &operands[child] {
                        self.write_atom(&mut w, Atom::Var(v), &mut scope, unsized_mesh)?;
                    }
                }

                match eqn.opaque_boundary {
                    None => w.write_u8(0),
                    Some(bid) => {
                        let b = self.boundaries.get(bid.0 as usize).ok_or(
                            RegionError::InvalidBoundary(bid.0, self.boundaries.len()),
                        )?;
                        w.write_u8(1);
                        w.write_u8(b.kind as u8);
                        w.write_str(&b.name);
                        w.write_hash32(&b.metadata_digest);
                    }
                }

                w.write_u64(eqn.outvars.len() as u64);
                for &v in &eqn.outvars {
                    let aval_id = self.var_aval(v)?;
                    scope.bind(v)?;
                    self.write_aval(&mut w, aval_id, unsized_mesh)?;
                }
            }

            // Outputs.
            w.write_u64(body.outvars.len() as u64);
            for atom in &body.outvars {
                self.write_atom(&mut w, *atom, &mut scope, unsized_mesh)?;
            }

            // Only an open root has an external environment with no enclosing binders.
            if rid == root_idx {
                w.write_u64(scope.operands.len() as u64);
                for v in &scope.operands {
                    w.write_u32(v.0);
                }
            }
            operands[rid] = scope.operands;
            let (digest, _) = w.finalize();
            region_hashes[rid] = digest;
        }

        Ok(SemanticKey(region_hashes[root_idx]))
    }

    fn var_aval(&self, v: VarId) -> Result<AvalId, RegionError> {
        self.var_avals
            .get(v.0 as usize)
            .copied()
            .ok_or(RegionError::InvalidVar(v.0, self.var_avals.len()))
    }

    fn write_atom(
        &self,
        w: &mut DigestWriter,
        atom: Atom,
        scope: &mut Scope,
        unsized_mesh: bool,
    ) -> Result<(), RegionError> {
        match atom {
            Atom::Var(v) => {
                if let Some(&slot) = scope.locals.get(&v) {
                    write_slot(w, false, slot);
                } else {
                    write_slot(w, true, scope.capture(v));
                    self.write_aval(w, self.var_aval(v)?, unsized_mesh)?;
                }
            }
            Atom::Literal { aval, value_digest } => {
                w.write_u8(3);
                self.write_aval(w, aval, unsized_mesh)?;
                w.write_hash32(&value_digest);
            }
        }
        Ok(())
    }

    fn write_aval(
        &self,
        w: &mut DigestWriter,
        aval_id: AvalId,
        unsized_mesh: bool,
    ) -> Result<(), RegionError> {
        let aval = self
            .avals
            .get(aval_id.0 as usize)
            .ok_or(RegionError::InvalidAval(aval_id.0, self.avals.len()))?;
        w.write_str(&aval.dtype);
        w.write_u64(aval.shape.len() as u64);
        for &dim in &aval.shape {
            w.write_i64(dim);
        }
        w.write_bool(aval.weak_type);
        w.write_u64(aval.mesh_axes.len() as u64);
        for axis in &aval.mesh_axes {
            w.write_str(&axis.name);
            w.write_u8(axis.mode as u8);
            if unsized_mesh {
                w.write_u8(0);
            } else {
                match axis.size {
                    Some(sz) => {
                        w.write_u8(1);
                        w.write_u32(sz);
                    }
                    None => w.write_u8(0),
                }
            }
        }
        w.write_u64(aval.partition_spec.len() as u64);
        for dim_axes in &aval.partition_spec {
            w.write_u64(dim_axes.len() as u64);
            for axis in dim_axes {
                w.write_str(axis);
            }
        }
        write_str_list(w, &aval.spec_unreduced);
        write_str_list(w, &aval.spec_reduced);
        write_opt_str(w, aval.spec_unreduced_kind.as_deref());
        write_opt_str(w, aval.memory_kind.as_deref());
        write_opt_str(w, aval.memory_space.as_deref());
        w.write_bytes(&aval.layout_bytes);
        write_str_list(w, &aval.varying_axes);
        write_str_list(w, &aval.manual_unreduced);
        write_str_list(w, &aval.manual_reduced);
        write_opt_str(w, aval.manual_unreduced_kind.as_deref());
        Ok(())
    }
}

fn write_str_list(w: &mut DigestWriter, items: &[String]) {
    w.write_u64(items.len() as u64);
    for item in items {
        w.write_str(item);
    }
}

fn write_opt_str(w: &mut DigestWriter, value: Option<&str>) {
    match value {
        Some(text) => {
            w.write_u8(1);
            w.write_str(text);
        }
        None => w.write_u8(0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_region(mesh_size: u32, varying: Vec<String>) -> (RegionArena, RegionId) {
        let mut arena = RegionArena::new();
        let aval = arena.add_aval(Aval {
            dtype: "bfloat16".into(),
            shape: vec![128, 256],
            weak_type: false,
            mesh_axes: vec![MeshAxis {
                name: "fsdp".into(),
                mode: AxisMode::Manual,
                size: Some(mesh_size),
            }],
            partition_spec: vec![vec!["fsdp".into()], vec![]],
            spec_unreduced: vec![],
            spec_reduced: vec![],
            spec_unreduced_kind: None,
            memory_kind: None,
            memory_space: None,
            layout_bytes: vec![],
            varying_axes: varying,
            manual_unreduced: vec![],
            manual_reduced: vec![],
            manual_unreduced_kind: None,
        });
        let c = arena.add_var(aval).unwrap();
        let x = arena.add_var(aval).unwrap();
        let y = arena.add_var(aval).unwrap();
        let boundary = arena.add_boundary(OpaqueBoundary {
            kind: OpaqueKind::CustomVjp,
            name: "dew_rms_norm".into(),
            metadata_digest: [7u8; 32],
            replay_slot: 0,
        });
        let root = arena.add_region(RegionBody {
            constvars: vec![ConstBinding {
                var: c,
                content_digest: [3u8; 32],
                is_fully_addressable: true,
                replay_slot: 0,
            }],
            invars: vec![x],
            outvars: vec![Atom::Var(y)],
            eqns: vec![EqnNode {
                primitive: "add".into(),
                invars: vec![Atom::Var(x), Atom::Var(c)],
                outvars: vec![y],
                params_digest: [1u8; 32],
                effects: vec!["ordered_io".into()],
                subregions: vec![],
                opaque_boundary: Some(boundary),
            }],
            effects: vec!["ordered_io".into()],
        });
        (arena, root)
    }

    #[test]
    fn lexical_binding_survives_shared_nested_calls_and_alpha_renaming() {
        let key = |swap_slots: bool, rename: bool, repeat_first: bool| {
            let (mut arena, root) = sample_region(1, vec![]);
            let a = arena.add_var(AvalId(0)).unwrap();
            let b = arena.add_var(AvalId(0)).unwrap();
            let (x, y) = if rename { (b, a) } else { (a, b) };
            let leaf = arena.add_region(RegionBody {
                constvars: vec![],
                invars: vec![],
                outvars: vec![Atom::Var(x), Atom::Var(if repeat_first { x } else { y })],
                eqns: vec![],
                effects: vec![],
            });
            let mut mid = arena.regions[root.0 as usize].clone();
            mid.eqns[0].subregions = vec![leaf, leaf];
            let child = arena.add_region(mid);
            let outer = &mut arena.regions[root.0 as usize];
            outer.invars.extend(if swap_slots { [y, x] } else { [x, y] });
            outer.eqns[0].subregions = vec![child, leaf];
            arena.semantic_key(root, "default", true).unwrap()
        };
        let first = key(false, false, false);
        assert_ne!(first, key(true, false, false));
        assert_ne!(first, key(false, false, true));
        assert_eq!(first, key(false, true, false));
    }

    #[test]
    fn unsized_mesh_key_shares_across_mesh_sizes_but_distinguishes_pvary() {
        let (a1, r1) = sample_region(1, vec!["fsdp".into()]);
        let (a8, r8) = sample_region(8, vec!["fsdp".into()]);
        let (a_novma, r_novma) = sample_region(8, vec![]);

        // Unsized key matches across 1-device and 8-device meshes.
        assert_eq!(
            a1.semantic_key(r1, "default", true).unwrap(),
            a8.semantic_key(r8, "default", true).unwrap(),
        );
        // Sized key distinguishes 1-device from 8-device mesh.
        assert_ne!(
            a1.semantic_key(r1, "default", false).unwrap(),
            a8.semantic_key(r8, "default", false).unwrap(),
        );
        // Varying axes (`pvary`) always distinguish semantic keys.
        assert_ne!(
            a8.semantic_key(r8, "default", true).unwrap(),
            a_novma.semantic_key(r_novma, "default", true).unwrap(),
        );
    }
}
