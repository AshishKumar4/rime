//! Shardy's meshes and shardings, in the terms of Rime's own sharding algebra, and which part of a tensor each device
//! has by them.

use std::collections::{BTreeMap, BTreeSet};

use rime_algebra::sharding::{DeviceMesh, ShardingSpec};

use crate::Error;
use crate::program::Shape;
use crate::read::{Attr, AttrId, Module};

/// The meshes a program names.
#[derive(Clone, Debug, Default)]
pub struct Meshes(BTreeMap<String, Mesh>);

/// Devices of a program, as places along axes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mesh {
    pub axes: DeviceMesh,
    /// The device at each place, those along the last axis next to each other. Empty where that is their own order.
    pub devices: Vec<u32>,
}

/// How a tensor is split over a mesh.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sharding {
    pub mesh: Mesh,
    pub spec: ShardingSpec,
}

/// Which part of a tensor each device has: along each dimension, how many parts there are and which of them it is.
/// However axes are named, those that say the same are equal.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Split {
    pub counts: Vec<u64>,
    /// By device, then by dimension.
    pub places: Vec<Vec<u64>>,
}

fn unfit<T>(what: &str) -> Result<T, Error> {
    Err(Error::invalid(format!("the program has a {what} that is not one")))
}

impl Meshes {
    pub(crate) fn add(&mut self, name: String, module: &Module, attr: AttrId) -> Result<(), Error> {
        let mesh = mesh(module, attr)?;
        match self.0.insert(name.clone(), mesh) {
            None => Ok(()),
            Some(_) => Err(Error::invalid(format!("two meshes are named {name}"))),
        }
    }

    /// The mesh that `attr` is, or names.
    fn mesh(&self, module: &Module, attr: AttrId) -> Result<Mesh, Error> {
        let name = match &module.attrs[attr] {
            Attr::Symbol(path) => path.join("::"),
            Attr::String(name) => name.clone(),
            _ => return mesh(module, attr),
        };
        self.0.get(&name).cloned().ok_or_else(|| Error::invalid(format!("no mesh is named {name}")))
    }

    pub(crate) fn sharding(&self, module: &Module, attr: AttrId) -> Result<Sharding, Error> {
        let Attr::Sharding { mesh, dims, replicated, unreduced } = &module.attrs[attr] else {
            return unfit("sharding");
        };
        let mesh = self.mesh(module, *mesh)?;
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

    /// The shardings of an attribute that lists them.
    pub(crate) fn shardings(&self, module: &Module, attr: AttrId) -> Result<Vec<Sharding>, Error> {
        match &module.attrs[attr] {
            Attr::Array(items) => items.iter().map(|item| self.sharding(module, *item)).collect(),
            _ => unfit("list of shardings"),
        }
    }

    /// The groups of `devices` devices that differ only along some axes of a mesh, those along the last of the axes
    /// next to each other: what StableHLO's `replica_group_mesh_axes` with these fields stands for.
    pub(crate) fn groups(
        &self,
        module: &Module,
        fields: &[(String, AttrId)],
        devices: u32,
    ) -> Result<Vec<Vec<u32>>, Error> {
        let field = |fields: &[(String, AttrId)], wanted: &str| {
            fields.iter().find(|(name, _)| name == wanted).map(|(_, attr)| *attr)
        };
        let (Some(of), Some(axes)) = (field(fields, "mesh"), field(fields, "axes")) else {
            return unfit("group of devices");
        };
        let mesh = self.mesh(module, of)?;
        let Attr::Array(axes) = &module.attrs[axes] else {
            return unfit("group of devices");
        };
        let axis = |axis: &AttrId| {
            let Attr::Dict(fields) = &module.attrs[*axis] else {
                return unfit("mesh axis");
            };
            if field(fields, "sub_axis_info").is_some_and(|sub| module.attrs[sub] != Attr::Unit) {
                return Err(Error::unimplemented("groups of devices along a part of a mesh axis"));
            }
            match field(fields, "name").map(|name| &module.attrs[name]) {
                Some(Attr::String(name)) => mesh.axes.axis_order(name).map_or_else(|| unfit("mesh axis"), Ok),
                _ => unfit("mesh axis"),
            }
        };
        let along: Vec<usize> = axes.iter().map(axis).collect::<Result<_, _>>()?;
        // By where they are along the other axes, then by where along these.
        let mut groups: BTreeMap<Vec<u64>, BTreeMap<Vec<u64>, u32>> = BTreeMap::new();
        for (device, at) in mesh.places(devices)? {
            let inside = along.iter().map(|axis| at[*axis]).collect();
            let others = at.iter().enumerate().filter(|(axis, _)| !along.contains(axis)).map(|(_, at)| *at);
            groups.entry(others.collect()).or_default().insert(inside, device);
        }
        Ok(groups.into_values().map(|group| group.into_values().collect()).collect())
    }
}

impl Mesh {
    /// Each of `devices` devices, which are all there are, and where it is along each axis.
    fn places(&self, devices: u32) -> Result<Vec<(u32, Vec<u64>)>, Error> {
        if self.axes.total_devices() != devices.into() {
            let sizes: Vec<u32> = self.axes.axes().iter().map(|(_, size)| *size).collect();
            return Err(Error::unimplemented(format!("a mesh of {sizes:?} in a program for {devices} devices")));
        }
        let mut found = Vec::with_capacity(devices as usize);
        for nth in 0..devices {
            let mut left = u64::from(nth);
            let mut at = vec![0; self.axes.axes().len()];
            for (at, (_, size)) in at.iter_mut().zip(self.axes.axes()).rev() {
                *at = left % u64::from(*size);
                left /= u64::from(*size);
            }
            found.push((self.devices.get(nth as usize).copied().unwrap_or(nth), at));
        }
        Ok(found)
    }
}

impl Sharding {
    /// Whether a tensor of `shape` can be split so.
    pub(crate) fn check(&self, shape: &Shape) -> Result<(), Error> {
        self.part(shape).map(|_| ())
    }

    /// The shape of the part of a tensor of `shape` that each device has.
    pub(crate) fn part(&self, shape: &Shape) -> Result<Shape, Error> {
        let dims = self.spec.local_shape(&self.mesh.axes, &shape.dims);
        let dims = dims.map_err(|why| Error::invalid(format!("a tensor of {:?}: {why}", shape.dims)))?;
        Ok(Shape { element: shape.element, dims })
    }

    /// Which part each of `devices` devices has, or `None` where each has all of it.
    pub(crate) fn split(&self, devices: u32) -> Result<Option<Split>, Error> {
        if !self.spec.unreduced.is_empty() {
            return Err(Error::unimplemented("a tensor whose parts are still to be added up over devices"));
        }
        let sizes = self.mesh.axes.axes();
        let orders = |dim: &Vec<String>| dim.iter().filter_map(|axis| self.mesh.axes.axis_order(axis)).collect();
        let dims: Vec<Vec<usize>> = self.spec.dims.iter().map(orders).collect();
        let count = |dim: &Vec<usize>| dim.iter().map(|axis| u64::from(sizes[*axis].1)).product();
        let counts: Vec<u64> = dims.iter().map(count).collect();
        if counts.iter().all(|count| *count == 1) {
            return Ok(None);
        }
        let mut places = vec![Vec::new(); devices as usize];
        for (device, at) in self.mesh.places(devices)? {
            let place = |dim: &Vec<usize>| {
                dim.iter().fold(0, |place, axis| place * u64::from(sizes[*axis].1) + at[*axis])
            };
            places[device as usize] = dims.iter().map(place).collect();
        }
        Ok(Some(Split { counts, places }))
    }
}

fn mesh(module: &Module, attr: AttrId) -> Result<Mesh, Error> {
    let Attr::Mesh { axes, device_ids } = &module.attrs[attr] else {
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
    let axes = DeviceMesh::new(axes).map_err(|why| Error::invalid(why.to_string()))?;
    let devices: Option<Vec<u32>> = device_ids.iter().map(|device| u32::try_from(*device).ok()).collect();
    // Each once, where they are listed.
    let devices = devices.filter(|devices| {
        let listed: BTreeSet<u32> = devices.iter().copied().collect();
        let count = devices.len() as u64;
        devices.is_empty() || count == axes.total_devices() && (0..devices.len() as u32).eq(listed)
    });
    devices.map_or_else(|| unfit("mesh"), |devices| Ok(Mesh { axes, devices }))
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
