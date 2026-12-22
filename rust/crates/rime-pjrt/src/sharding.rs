//! Shardy's meshes and shardings, in the terms of Rime's own sharding algebra.
//!
//! They are read, checked and kept with the program. Nothing here splits one: a program for more than one
//! partition is refused when it is compiled.

use std::collections::{BTreeMap, BTreeSet};

use rime_algebra::sharding::{DeviceMesh, ShardingSpec};

use crate::Error;
use crate::program::Shape;
use crate::read::{Attr, AttrId, Module};

/// The meshes a program names.
#[derive(Clone, Debug, Default)]
pub struct Meshes(BTreeMap<String, DeviceMesh>);

/// How a tensor is split over a mesh.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sharding {
    pub mesh: DeviceMesh,
    pub spec: ShardingSpec,
}

fn unfit<T>(what: &str) -> Result<T, Error> {
    Err(Error::invalid(format!("the program has a {what} that is not one")))
}

impl Meshes {
    pub fn get(&self, name: &str) -> Option<&DeviceMesh> {
        self.0.get(name)
    }

    pub(crate) fn add(&mut self, name: String, module: &Module, attr: AttrId) -> Result<(), Error> {
        let mesh = mesh(module, attr)?;
        match self.0.insert(name.clone(), mesh) {
            None => Ok(()),
            Some(_) => Err(Error::invalid(format!("two meshes are named {name}"))),
        }
    }

    pub(crate) fn sharding(&self, module: &Module, attr: AttrId) -> Result<Sharding, Error> {
        let Attr::Sharding { mesh: of, dims, replicated, unreduced } = &module.attrs[attr] else {
            return unfit("sharding");
        };
        let mesh = match &module.attrs[*of] {
            Attr::Symbol(path) => {
                let known = path.first().and_then(|name| self.get(name));
                known.cloned().ok_or_else(|| Error::invalid(format!("no mesh is named {}", path.join("::"))))?
            }
            _ => mesh(module, *of)?,
        };
        let dims = dims.iter().map(|dim| match &module.attrs[*dim] {
            Attr::Dimension { axes, .. } => axes.iter().map(|axis| axis_name(module, *axis)).collect(),
            _ => unfit("dimension sharding"),
        });
        let dims = dims.collect::<Result<_, _>>()?;
        let set = |axes: &[AttrId]| axes.iter().map(|axis| axis_name(module, *axis)).collect::<Result<_, _>>();
        // An axis that nothing splits holds copies, whether or not the sharding says so.
        let _: BTreeSet<String> = set(replicated)?;
        Ok(Sharding { mesh, spec: ShardingSpec { dims, unreduced: set(unreduced)?, reduced: BTreeSet::new() } })
    }
}

impl Sharding {
    /// Whether a tensor of `shape` can be split so.
    pub(crate) fn check(&self, shape: &Shape) -> Result<(), Error> {
        let checked = self.spec.validate(&self.mesh, &shape.dims);
        checked.map_err(|why| Error::invalid(format!("a tensor of {:?}: {why}", shape.dims)))
    }
}

fn mesh(module: &Module, attr: AttrId) -> Result<DeviceMesh, Error> {
    let Attr::Mesh { axes, .. } = &module.attrs[attr] else {
        return unfit("mesh");
    };
    let axis = |axis: &AttrId| match &module.attrs[*axis] {
        Attr::MeshAxis { name, size } => {
            let size = u32::try_from(*size);
            size.map(|size| (name.clone(), size)).or_else(|_| unfit("mesh axis"))
        }
        _ => unfit("mesh axis"),
    };
    let axes = axes.iter().map(axis).collect::<Result<_, _>>()?;
    DeviceMesh::new(axes).map_err(|why| Error::invalid(why.to_string()))
}

fn axis_name(module: &Module, attr: AttrId) -> Result<String, Error> {
    match &module.attrs[attr] {
        Attr::Axis { name, sub: None } => Ok(name.clone()),
        Attr::Axis { name, sub: Some(_) } => {
            Err(Error::unimplemented(format!("splitting a tensor over a part of the mesh axis {name}")))
        }
        _ => unfit("mesh axis"),
    }
}
