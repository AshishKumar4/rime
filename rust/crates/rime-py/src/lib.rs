//! Thin PyO3 `abi3-py312` bridge (`_rime`) exposing Rime (Dew's Rust compiler core) and its XLA
//! FFI handlers to Python with zero compile-time CUDA or `jaxlib` linkage.

macro_rules! register_pyfunctions {
    ($m:expr, $($f:ident),+ $(,)?) => {{
        $( $m.add_function(pyo3::wrap_pyfunction!($f, $m)?)?; )+
    }};
}

mod algebra_proofs_py;
mod algebra_py;
mod canon_py;
#[cfg(feature = "compiler")]
mod compiler;
mod digests;
mod errors;
mod facts_py;
mod native_algebra_py;
mod online_cal_py;
mod remat_py;
mod sharding_py;
mod stated_py;

#[cfg(feature = "compiler")]
use rime_canon::framing::to_hex;

use crate::digests::parse_hash32;
use crate::errors::val_err;
use rime_canon::region::{
    Atom, Aval, AvalId, AxisMode, ConstBinding, EqnNode, MeshAxis, OpaqueBoundary,
    OpaqueBoundaryId, OpaqueKind, REGION_IR_VERSION, RegionArena, RegionBody, RegionId, VarId,
};
use pyo3::prelude::*;

/// Arena builder for post-JAX-transform typed Region DAGs (`REGION_IR_VERSION = 2`).
#[pyclass]
struct RegionBuilder {
    arena: RegionArena,
}

#[pymethods]
impl RegionBuilder {
    #[new]
    fn new() -> Self {
        Self {
            arena: RegionArena::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        dtype,
        shape,
        weak_type,
        mesh_axes,
        partition_spec,
        varying_axes,
        memory_kind=None,
        spec_unreduced=vec![],
        spec_reduced=vec![],
        spec_unreduced_kind=None,
        memory_space=None,
        layout_bytes=vec![],
        manual_unreduced=vec![],
        manual_reduced=vec![],
        manual_unreduced_kind=None,
    ))]
    fn add_aval(
        &mut self,
        dtype: String,
        shape: Vec<i64>,
        weak_type: bool,
        mesh_axes: Vec<(String, u8, Option<u32>)>,
        partition_spec: Vec<Vec<String>>,
        varying_axes: Vec<String>,
        memory_kind: Option<String>,
        spec_unreduced: Vec<String>,
        spec_reduced: Vec<String>,
        spec_unreduced_kind: Option<String>,
        memory_space: Option<String>,
        layout_bytes: Vec<u8>,
        manual_unreduced: Vec<String>,
        manual_reduced: Vec<String>,
        manual_unreduced_kind: Option<String>,
    ) -> PyResult<u32> {
        let mut parsed_axes = Vec::with_capacity(mesh_axes.len());
        for (name, mode_u8, size) in mesh_axes {
            let mode = AxisMode::from_u8(mode_u8)
                .ok_or_else(|| val_err(format!("invalid AxisMode {mode_u8}")))?;
            parsed_axes.push(MeshAxis { name, mode, size });
        }
        let id = self.arena.add_aval(Aval {
            dtype,
            shape,
            weak_type,
            mesh_axes: parsed_axes,
            partition_spec,
            spec_unreduced,
            spec_reduced,
            spec_unreduced_kind,
            memory_kind,
            memory_space,
            layout_bytes,
            varying_axes,
            manual_unreduced,
            manual_reduced,
            manual_unreduced_kind,
        });
        Ok(id.0)
    }

    fn add_var(&mut self, aval_id: u32) -> PyResult<u32> {
        Ok(self.arena.add_var(AvalId(aval_id)).map_err(val_err)?.0)
    }

    fn add_boundary(
        &mut self,
        kind: u8,
        name: String,
        metadata_digest_hex: &str,
        replay_slot: u32,
    ) -> PyResult<u32> {
        let opaque_kind = OpaqueKind::from_u8(kind)
            .ok_or_else(|| val_err(format!("invalid OpaqueKind {kind}")))?;
        let metadata_digest = parse_hash32(metadata_digest_hex)?;
        let id = self.arena.add_boundary(OpaqueBoundary {
            kind: opaque_kind,
            name,
            metadata_digest,
            replay_slot,
        });
        Ok(id.0)
    }

    /// Adds a region body.
    /// - `constvars`: `[(var_id, content_digest_hex, is_fully_addressable, replay_slot)]`
    /// - `invars`: `[var_id]`
    /// - `outvars`: `[("var", var_id, None) | ("lit", aval_id, digest_hex)]`
    /// - `eqns`: `[(primitive, invars_atoms, outvars_ids, params_digest_hex, effects, subregions, opaque_boundary_opt)]`
    #[allow(clippy::type_complexity)]
    fn add_region(
        &mut self,
        constvars: Vec<(u32, String, bool, u32)>,
        invars: Vec<u32>,
        outvars: Vec<(String, u32, Option<String>)>,
        eqns: Vec<(
            String,
            Vec<(String, u32, Option<String>)>,
            Vec<u32>,
            String,
            Vec<String>,
            Vec<u32>,
            Option<u32>,
        )>,
        effects: Vec<String>,
    ) -> PyResult<u32> {
        let parse_atom = |(tag, id, hex_opt): (String, u32, Option<String>)| -> PyResult<Atom> {
            match tag.as_str() {
                "var" => Ok(Atom::Var(VarId(id))),
                "lit" => {
                    let hex = hex_opt
                        .as_deref()
                        .ok_or_else(|| val_err("literal atom requires hex digest"))?;
                    Ok(Atom::Literal {
                        aval: AvalId(id),
                        value_digest: parse_hash32(hex)?,
                    })
                }
                other => Err(val_err(format!("unknown atom tag {other:?}"))),
            }
        };

        let mut cbs = Vec::with_capacity(constvars.len());
        for (v, hex, addr, slot) in constvars {
            cbs.push(ConstBinding {
                var: VarId(v),
                content_digest: parse_hash32(&hex)?,
                is_fully_addressable: addr,
                replay_slot: slot,
            });
        }
        let mut parsed_outs = Vec::with_capacity(outvars.len());
        for atom in outvars {
            parsed_outs.push(parse_atom(atom)?);
        }
        let mut parsed_eqns = Vec::with_capacity(eqns.len());
        for (prim, in_atoms, out_ids, params_hex, eqn_effs, subs, boundary) in eqns {
            let mut ins = Vec::with_capacity(in_atoms.len());
            for a in in_atoms {
                ins.push(parse_atom(a)?);
            }
            parsed_eqns.push(EqnNode {
                primitive: prim,
                invars: ins,
                outvars: out_ids.into_iter().map(VarId).collect(),
                params_digest: parse_hash32(&params_hex)?,
                effects: eqn_effs,
                subregions: subs.into_iter().map(RegionId).collect(),
                opaque_boundary: boundary.map(OpaqueBoundaryId),
            });
        }

        let id = self.arena.add_region(RegionBody {
            constvars: cbs,
            invars: invars.into_iter().map(VarId).collect(),
            outvars: parsed_outs,
            eqns: parsed_eqns,
            effects,
        });
        Ok(id.0)
    }

    #[pyo3(signature = (root_region, numerics_policy="default", unsized_mesh=true))]
    fn semantic_key(
        &self,
        root_region: u32,
        numerics_policy: &str,
        unsized_mesh: bool,
    ) -> PyResult<String> {
        let key = self
            .arena
            .semantic_key(RegionId(root_region), numerics_policy, unsized_mesh)
            .map_err(val_err)?;
        Ok(key.to_hex())
    }

    fn region_count(&self) -> usize {
        self.arena.regions.len()
    }

    fn boundary_count(&self) -> usize {
        self.arena.boundaries.len()
    }
}

#[pymodule]
fn _rime(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("REGION_IR_VERSION", REGION_IR_VERSION)?;
    m.add("RIME_CORE_VERSION", env!("CARGO_PKG_VERSION"))?;
    m.add("RIME_SOURCE_DIGEST", env!("RIME_SOURCE_DIGEST"))?;
    m.add(
        "RIME_ALGEBRA_SOURCE_DIGEST",
        env!("RIME_ALGEBRA_SOURCE_DIGEST"),
    )?;

    canon_py::register_canon(m)?;
    stated_py::register_stated(m)?;
    m.add_class::<RegionBuilder>()?;

    facts_py::register_facts(m)?;
    online_cal_py::register_online_cal(m)?;
    algebra_py::register_algebra(m)?;
    algebra_proofs_py::register_algebra_proofs(m)?;
    native_algebra_py::register_native_algebra(m)?;
    remat_py::register_remat(m)?;
    sharding_py::register_sharding(m)?;
    #[cfg(feature = "compiler")]
    compiler::register(m)?;
    Ok(())
}
