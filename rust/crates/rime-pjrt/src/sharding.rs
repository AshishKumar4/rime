//! Shardy's meshes and shardings, and which part of a tensor each device has by them.
//!
//! A mesh numbers its devices, those along its last axis next to each other. An axis, or a part of one, is then the
//! devices that are so many numbers apart, whatever mesh names it and however: axes of several meshes, whole ones and
//! parts, can be compared, joined and divided as numbers.

use std::collections::{BTreeMap, BTreeSet};

use rime_algebra::sharding::DeviceMesh;
use rime_cute::{AxisProjection, FlatLayout, Mode};

use crate::Error;
use crate::program::Shape;
use crate::read::{Attr, AttrId, Module, field};

/// The meshes a program names, and how many devices run it.
#[derive(Clone, Debug, Default)]
pub struct Meshes {
    named: BTreeMap<String, Mesh>,
    pub(crate) devices: u32,
}

/// Devices of a program, as places along axes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Mesh {
    axes: Vec<(String, Axis)>,
    /// The device of each number. Empty where that is the number itself.
    devices: Vec<u32>,
    /// How many there are.
    count: u64,
}

/// Places along which `size` devices lie, their numbers `stride` apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Axis {
    pub stride: u64,
    pub size: u64,
}

/// Execution placement, separate from the mixed-radix data axes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Placement {
    #[default]
    Distributed,
    Maximal(u32),
    Manual,
    Unknown,
    Subgroups,
}

/// How a tensor is split over devices, as far as that is said.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Sharding {
    pub placement: Placement,
    /// Subgroup axes on which the caller independently supplies each rank's value.
    pub manual: Vec<Axis>,
    /// The device of each number that axes count by. Empty where that is the number itself.
    pub devices: Vec<u32>,
    pub dims: Vec<Dim>,
    /// Axes along which all devices have the same.
    pub replicated: Vec<Axis>,
    /// Each device holds a summand of the same logical elements.
    pub unreduced: Vec<Axis>,
}

/// Caller placement information which cannot be recovered from a
/// physical split. These annotations refer to the original, global
/// tensor shapes and must never constrain the per-device program.
pub(crate) type Placements = BTreeMap<usize, Sharding>;

pub(crate) fn placements<'a>(decls: impl Iterator<Item = &'a Option<Sharding>>) -> Placements {
    decls.enumerate().filter_map(|(i, s)| {
        s.as_ref().filter(|s| s.placement != Placement::Distributed).map(|s| (i, s.clone()))
    }).collect()
}

/// How one dimension is split.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Dim {
    /// Neighbouring parts are next to each other along the last of these.
    pub axes: Vec<Axis>,
    /// Whether it may be split further, over axes after these.
    pub open: bool,
    /// Earlier priorities propagate before later ones. All constraints
    /// are reserved throughout, including those of lower priority.
    pub priority: u64,
}

/// Which part of a tensor each device has: along each dimension, how many parts there are and which of them it is.
/// However axes are named, those that say the same are equal.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Split {
    pub counts: Vec<u64>,
    /// By device, then by dimension.
    pub places: Vec<Vec<u64>>,
    /// Summand index per device, empty for fully reduced tiles.
    pub shares: Vec<u64>,
}

fn unfit<T>(what: &str) -> Result<T, Error> {
    Err(Error::invalid(format!("the program has a {what} that is not one")))
}

impl Axis {
    /// Where the device of `number` is along it.
    const fn place(self, number: u64) -> u64 {
        number / self.stride % self.size
    }

    /// The first stride that is past it.
    const fn end(self) -> u64 {
        self.stride * self.size
    }

    /// Whether all of it is along `other`.
    pub(crate) const fn is_in(self, other: Self) -> bool {
        other.stride <= self.stride && self.end() <= other.end()
    }

    const fn meets(self, other: Self) -> bool {
        self.stride < other.end() && other.stride < self.end()
    }
}

impl Meshes {
    pub(crate) fn add(&mut self, name: String, module: &Module, attr: AttrId) -> Result<(), Error> {
        let mesh = Mesh::read(module, attr)?;
        match self.named.insert(name.clone(), mesh) {
            None => Ok(()),
            Some(_) => Err(Error::invalid(format!("two meshes are named {name}"))),
        }
    }

    /// Registers a round-tripped `xla.sdy.meshes` entry, allowing an identical mesh already
    /// declared by a top-level `sdy.mesh` op while still rejecting conflicting definitions.
    pub(crate) fn add_roundtrip(&mut self, name: String, module: &Module, attr: AttrId) -> Result<(), Error> {
        let mesh = Mesh::read(module, attr)?;
        match self.named.get(&name) {
            Some(existing) if *existing == mesh => Ok(()),
            Some(_) => Err(Error::invalid(format!("two meshes are named {name}"))),
            None => {
                self.named.insert(name, mesh);
                Ok(())
            }
        }
    }

    /// The mesh that `attr` is, or names. One without axes is any number of devices that all do the same.
    fn mesh(&self, module: &Module, attr: AttrId) -> Result<Mesh, Error> {
        let name = match &module.attrs[attr] {
            Attr::Symbol(path) => path.join("::"),
            Attr::String(name) => name.clone(),
            _ => return self.fitting(Mesh::read(module, attr)?),
        };
        let mesh = self.named.get(&name).cloned().ok_or_else(|| Error::invalid(format!("no mesh is named {name}")))?;
        self.fitting(mesh)
    }

    fn fitting(&self, mesh: Mesh) -> Result<Mesh, Error> {
        if mesh.count == self.devices.into() || mesh.axes.is_empty() && mesh.devices.is_empty() {
            return Ok(mesh);
        }
        let sizes: Vec<u64> = mesh.axes.iter().map(|(_, axis)| axis.size).collect();
        Err(Error::unimplemented(format!("a mesh of {sizes:?} in a program for {} devices", self.devices)))
    }

    /// Normalize GSPMD's text form onto the same row-major modes as a
    /// Shardy mesh. A reshape/transpose iota is equivalent to its explicit
    /// tile device list. A replication mode is minor to all data modes.
    pub(crate) fn legacy(&self, text: &str, rank: usize) -> Result<Sharding, Error> {
        let bad = || Error::invalid(format!("invalid mhlo.sharding {text:?} for rank {rank}"));
        let text = text.trim().strip_prefix('{').and_then(|s| s.strip_suffix('}')).ok_or_else(bad)?.trim();
        let fixed = |placement| Sharding {
            placement,
            dims: vec![Dim { open: placement == Placement::Unknown, ..Dim::default() }; rank],
            ..Sharding::default()
        };
        match text {
            "replicated" => return Ok(fixed(Placement::Distributed)),
            "manual" => return Ok(fixed(Placement::Manual)),
            "unknown" => return Ok(fixed(Placement::Unknown)),
            "unreduced" => {
                let mut s = fixed(Placement::Distributed);
                s.unreduced.push(Axis { stride: 1, size: self.devices.into() });
                return Ok(s);
            }
            _ => {}
        }
        if let Some(id) = text.strip_prefix("maximal device=") {
            let device = id.parse::<u32>().map_err(|_| bad())?;
            if self.devices > 1 && device >= self.devices { return Err(bad()); }
            return Ok(fixed(Placement::Maximal(device)));
        }
        let raw = text.strip_prefix("devices=").ok_or_else(bad)?;
        let (raw, kinds) = if let Some(s) = raw.strip_suffix("last_tile_dim_replicate") {
            (s.trim_end(), vec!["replicated"])
        } else if let Some((s, group)) = raw.split_once("last_tile_dims=") {
            let names = group.trim().strip_prefix('{').and_then(|s| s.strip_suffix('}')).ok_or_else(bad)?;
            (s.trim_end(), names.split(',').map(str::trim).collect())
        } else {
            (raw, Vec::new())
        };
        let list = |text: &str| text.split(',').map(|s| s.trim().parse::<u32>().map_err(|_| bad()))
            .collect::<Result<Vec<_>, Error>>();
        let modes = |text: &str| {
            let dims: Vec<_> = list(text)?.into_iter().map(u64::from).collect();
            let layout = FlatLayout::compact_row_major(&dims).map_err(|_| bad())?;
            if layout.size().map_err(|_| bad())? != u64::from(self.devices) { return Err(bad()); }
            Ok(layout.modes)
        };
        let (shape, order) = raw.strip_prefix('[').and_then(|s| s.split_once(']')).ok_or_else(bad)?;
        let assignment = modes(shape)?;
        if assignment.len() != rank + kinds.len() { return Err(bad()); }
        let order = order.trim();
        let devices = if let Some(spec) = order.strip_prefix("<=[") {
            let (dims, tail) = spec.split_once(']').ok_or_else(bad)?;
            let source = modes(dims)?;
            if tail.trim().is_empty() {
                Vec::new()
            } else {
                let axes = list(tail.trim().strip_prefix("T(").and_then(|s| s.strip_suffix(')')).ok_or_else(bad)?)?;
                if axes.len() != source.len()
                    || !axes.iter().copied().collect::<BTreeSet<_>>().into_iter().eq(0..source.len() as u32)
                {
                    return Err(bad());
                }
                (0..self.devices).map(|index| {
                    let mut pos = u64::from(index);
                    let mut device = 0;
                    for &axis in axes.iter().rev() {
                        let mode = &source[axis as usize];
                        device += (pos % mode.shape) * mode.stride;
                        pos /= mode.shape;
                    }
                    device as u32
                }).collect()
            }
        } else {
            let ids = list(order)?;
            if ids.len() != self.devices as usize
                || !ids.iter().copied().collect::<BTreeSet<_>>().into_iter().eq(0..self.devices)
            {
                return Err(bad());
            }
            ids
        };
        let devices = if devices.iter().copied().eq(0..self.devices) { Vec::new() } else { devices };
        let axes = |mode: &Mode| (mode.shape > 1).then_some(Axis { size: mode.shape, stride: mode.stride })
            .into_iter().collect::<Vec<_>>();
        let dims = assignment[..rank].iter().map(|m| Dim { axes: axes(m), ..Dim::default() }).collect();
        let mut sharding = Sharding { dims, devices, ..Sharding::default() };
        if kinds.len() > 1 || matches!(kinds.as_slice(), ["manual" | "unreduced"]) {
            sharding.placement = Placement::Subgroups;
        }
        for (mode, &kind) in assignment[rank..].iter().zip(&kinds) {
            let axis = Axis { size: mode.shape, stride: mode.stride };
            match kind {
                // One final replication factor on a closed mesh is
                // implicit in Shardy. Retain explicit subgroup order for
                // mixed or repeated factors, including manual lanes.
                "replicated" if kinds.len() == 1 => {}
                "replicated" => sharding.replicated.push(axis),
                "manual" => sharding.manual.push(axis),
                "unreduced" => sharding.unreduced.push(axis),
                _ => return Err(bad()),
            }
        }
        Ok(sharding)
    }

    pub(crate) fn sharding(&self, module: &Module, attr: AttrId) -> Result<Sharding, Error> {
        let Attr::Sharding { mesh, dims, replicated, unreduced } = &module.attrs[attr] else {
            return unfit("sharding");
        };
        let mesh = self.mesh(module, *mesh)?;
        let dims = dims.iter().map(|dim| match &module.attrs[*dim] {
            Attr::Dimension { axes, closed, priority } => Ok(Dim {
                axes: mesh.axes(module, axes)?, open: !closed, priority: priority.unwrap_or_default(),
            }),
            _ => unfit("dimension sharding"),
        });
        let sharding = Sharding {
            dims: dims.collect::<Result<_, _>>()?,
            replicated: mesh.axes(module, replicated)?,
            unreduced: mesh.axes(module, unreduced)?,
            devices: mesh.devices,
            ..Sharding::default()
        };
        let mut axes: Vec<Axis> = sharding.axes().collect();
        axes.sort_unstable();
        if axes.windows(2).any(|pair| pair[0].meets(pair[1])) {
            return unfit("sharding");
        }
        Ok(sharding)
    }

    /// The axis named `name` in the meshes that the program names, which all have it alike.
    pub(crate) fn axis_named(&self, name: &str) -> Result<Vec<u32>, Error> {
        let mut axes = BTreeSet::new();
        for mesh in self.named.values() {
            if let Some((_, axis)) = mesh.axes.iter().find(|(own, _)| own == name) {
                let mesh = self.fitting(mesh.clone())?;
                let mut at = vec![0; self.devices as usize];
                for i in 0..mesh.count {
                    at[device(&mesh.devices, i) as usize] = axis.place(i) as u32;
                }
                axes.insert(at);
            }
        }
        let mut axes = axes.into_iter();
        match (axes.next(), axes.next()) {
            (Some(axis), None) => Ok(axis),
            (None, _) => Err(Error::invalid(format!("no mesh of the program has an axis named {name}"))),
            _ => Err(Error::invalid(format!("the program's meshes have axes named {name} that are not alike"))),
        }
    }

    /// The shardings of an attribute that lists them.
    pub(crate) fn shardings(&self, module: &Module, attr: AttrId) -> Result<Vec<Sharding>, Error> {
        match &module.attrs[attr] {
            Attr::Array(items) => items.iter().map(|item| self.sharding(module, *item)).collect(),
            _ => unfit("list of shardings"),
        }
    }

    /// The non-empty mesh referenced by a single sharding or sharding-per-value attribute.
    pub(crate) fn sharding_attr_mesh(&self, module: &Module, attr: AttrId) -> Result<Option<Mesh>, Error> {
        match &module.attrs[attr] {
            Attr::Sharding { mesh, .. } => {
                let mesh = self.mesh(module, *mesh)?;
                Ok((!mesh.axes.is_empty()).then_some(mesh))
            }
            Attr::Array(_) => self.sharding_list_mesh(module, attr),
            _ => Ok(None),
        }
    }

    /// The first non-empty mesh referenced by any sharding inside `(module, list_attr)`.
    pub(crate) fn sharding_list_mesh(&self, module: &Module, list_attr: AttrId) -> Result<Option<Mesh>, Error> {
        if let Attr::Array(items) = &module.attrs[list_attr] {
            for sharding in items {
                if let Attr::Sharding { mesh, .. } = &module.attrs[*sharding] {
                    let mesh = self.mesh(module, *mesh)?;
                    if !mesh.axes.is_empty() {
                        return Ok(Some(mesh));
                    }
                }
            }
        }
        Ok(None)
    }

    /// Resolves `manual_axes` `attrs` inside `mesh` (empty `attrs` needs no mesh).
    pub(crate) fn manual_in(&self, mesh: Option<&Mesh>, module: &Module, attrs: &[AttrId]) -> Result<Vec<Axis>, Error> {
        if let Some(mesh) = mesh {
            return mesh.axes(module, attrs);
        }
        if attrs.is_empty() {
            return Ok(Vec::new());
        }
        // When a zero-operand, zero-result manual computation carries manual_axes without any
        // sharding list, fall back to the program's unique non-empty mesh if one exists.
        let mut meshes = self.named.values().filter(|m| !m.axes.is_empty());
        if let (Some(only), None) = (meshes.next(), meshes.next()) {
            let mesh = self.fitting(only.clone())?;
            return mesh.axes(module, attrs);
        }
        unfit("mesh axis")
    }

    /// The axes named by `attrs`, of the mesh that the first of `shardings` in `lists` is over.
    pub(crate) fn manual(&self, module: &Module, attrs: &[AttrId], lists: &[AttrId]) -> Result<Vec<Axis>, Error> {
        for &list in lists {
            if let Some(mesh) = self.sharding_list_mesh(module, list)? {
                return mesh.axes(module, attrs);
            }
        }
        self.manual_in(None, module, attrs)
    }

    /// The groups of devices that differ only along some axes of a mesh, those along the last of the axes next to each
    /// other: what StableHLO's `replica_group_mesh_axes` with these fields stands for.
    pub(crate) fn groups(&self, module: &Module, fields: &[(String, AttrId)]) -> Result<Vec<Vec<u32>>, Error> {
        let (Some(of), Some(axes)) = (field(fields, "mesh"), field(fields, "axes")) else {
            return unfit("group of devices");
        };
        let mesh = self.mesh(module, of)?;
        let Attr::Array(axes) = &module.attrs[axes] else {
            return unfit("group of devices");
        };
        let along = mesh.axes(module, axes)?;
        // Refine the mesh along the sub-axis boundaries before projecting.
        let Some(mut grid) = Grid::new(self.devices, std::iter::empty(), along.iter().copied()) else {
            return unfit("mesh group");
        };
        grid.order = mesh.devices;
        let selected: Vec<_> = along.iter().flat_map(|&axis| grid.along(axis)).collect();
        let mut seen = BTreeSet::new();
        if !selected.iter().all(|&axis| seen.insert(axis)) { return unfit("repeated group axis"); }
        Ok(grid.groups(&selected))
    }
}

/// The axes by which `devices` devices lie as they do along `axes`, where these are of the numbers that the first of `orders`
/// gives them, and those of the second. A mesh that is another with its axes changed about, or made of parts of them, has
/// such axes; one that has devices in no such order has none.
pub(crate) fn moved(axes: &[Axis], (from, to): (&[u32], &[u32]), devices: u32) -> Option<Vec<Axis>> {
    if from == to {
        return Some(axes.to_vec());
    }
    let mut numbers = vec![0; devices as usize];
    for number in 0..u64::from(devices) {
        numbers[device(to, number) as usize] = number;
    }
    // One where every device is at the place that it has along `axis`.
    let alike = |axis: Axis| {
        let strides = (1..=u64::from(devices) / axis.size).filter(|stride| u64::from(devices).is_multiple_of(stride * axis.size));
        let same = |other: &Axis| {
            (0..u64::from(devices)).all(|number| axis.place(number) == other.place(numbers[device(from, number) as usize]))
        };
        strides.map(|stride| Axis { stride, size: axis.size }).find(same)
    };
    let mut found = Vec::with_capacity(axes.len());
    for axis in axes {
        // What is left of it, and the parts of it that are found, the last of them first.
        let (mut left, mut parts) = (*axis, Vec::new());
        while left.size > 1 {
            let sizes = (2..=left.size).rev().filter(|size| left.size.is_multiple_of(*size));
            let last = sizes.map(|size| Axis { size, ..left }).find_map(|part| Some((part, alike(part)?)));
            let (part, own) = last?;
            parts.push(own);
            left = Axis { stride: part.end(), size: left.size / part.size };
        }
        found.extend(parts.into_iter().rev());
    }
    Some(found)
}

pub(crate) fn device(order: &[u32], number: u64) -> u32 {
    order.get(number as usize).copied().unwrap_or(number as u32)
}

impl Mesh {
    fn read(module: &Module, attr: AttrId) -> Result<Self, Error> {
        let Attr::Mesh { axes, device_ids } = &module.attrs[attr] else {
            return unfit("mesh");
        };
        let mut labels = Vec::with_capacity(axes.len());
        let mut sizes = Vec::with_capacity(axes.len());
        for &axis in axes {
            let Attr::MeshAxis { name, size } = &module.attrs[axis] else { return unfit("mesh axis") };
            labels.push(name.clone());
            sizes.push(u64::try_from(*size).map_err(|_| Error::invalid("negative mesh axis"))?);
        }
        let Ok(layout) = FlatLayout::compact_row_major(&sizes) else { return unfit("mesh axis") };
        let count = layout.size().expect("compact layout has a representable size");
        if count > u64::from(u32::MAX) { return unfit("mesh size"); }
        let named: Vec<_> = labels.into_iter().zip(layout.modes)
            .map(|(name, mode)| (name, Axis { stride: mode.stride, size: mode.shape })).collect();
        let names: BTreeSet<&str> = named.iter().map(|(name, _)| name.as_str()).collect();
        let devices: Option<Vec<u32>> = device_ids.iter().map(|device| u32::try_from(*device).ok()).collect();
        // Each once, where they are listed.
        let devices = devices.filter(|devices| {
            let listed: BTreeSet<u32> = devices.iter().copied().collect();
            devices.is_empty() || named.is_empty() || devices.len() as u64 == count && (0..devices.len() as u32).eq(listed)
        });
        let Some(devices) = devices.filter(|_| names.len() == named.len()) else {
            return unfit("mesh");
        };
        let is_plain = devices.iter().copied().eq(0..devices.len() as u32);
        Ok(Self { axes: named, devices: if is_plain && count > 1 { Vec::new() } else { devices }, count })
    }

    /// The axis named `name`, or the part of it that is of the second size of `part`, behind parts of the first.
    fn axis(&self, name: &str, part: Option<(i64, i64)>) -> Result<Axis, Error> {
        let Some((_, axis)) = self.axes.iter().find(|(known, _)| known == name) else {
            return unfit("mesh axis");
        };
        let Some((before, size)) = part else {
            return Ok(*axis);
        };
        let (before, size) = (u64::try_from(before).unwrap_or(0), u64::try_from(size).unwrap_or(0));
        match before.checked_mul(size).filter(|count| *count > 0 && axis.size.is_multiple_of(*count)) {
            Some(count) => Ok(Axis { stride: axis.stride * (axis.size / count), size }),
            None => unfit("mesh axis"),
        }
    }

    /// The axes that `attrs` name, but for those of one device.
    fn axes(&self, module: &Module, attrs: &[AttrId]) -> Result<Vec<Axis>, Error> {
        let mut axes = Vec::with_capacity(attrs.len());
        for attr in attrs {
            // Shardy stores the reference directly. A StableHLO
            // replica group wraps the same sub-axis in an AxisRef.
            let (name, sub) = match &module.attrs[*attr] {
                Attr::String(name) => (name, None),
                Attr::Axis { name, sub } => (name, *sub),
                Attr::Dict(fields) => {
                    let Some(Attr::String(name)) = field(fields, "name").map(|id| &module.attrs[id]) else {
                        return unfit("mesh axis");
                    };
                    (name, field(fields, "sub_axis_info"))
                }
                _ => return unfit("mesh axis"),
            };
            let part = match sub.map(|id| &module.attrs[id]) {
                None | Some(Attr::Unit) => None,
                Some(Attr::SubAxis { pre_size, size }) => Some((*pre_size, *size)),
                Some(Attr::Dict(fields)) => {
                    let number = |key| match field(fields, key).map(|id| &module.attrs[id]) {
                        Some(Attr::Integer { value, .. }) => Ok(*value),
                        _ => unfit("mesh sub-axis"),
                    };
                    Some((number("pre_size")?, number("size")?))
                }
                _ => return unfit("mesh sub-axis"),
            };
            let axis = self.axis(name, part)?;
            axes.extend(Some(axis).filter(|axis| axis.size > 1));
        }
        Ok(axes)
    }
}

impl Sharding {
    pub(crate) fn rank_local(&self) -> bool {
        self.placement == Placement::Manual || !self.manual.is_empty()
    }

    /// All axes it names.
    pub(crate) fn axes(&self) -> impl Iterator<Item = Axis> {
        self.dims.iter().flat_map(|dim| &dim.axes).chain(&self.replicated).chain(&self.unreduced).chain(&self.manual).copied()
    }

    /// The same by axes of the numbers that `order` gives the devices, where there are such.
    pub(crate) fn in_order(&self, order: &[u32], devices: u32) -> Option<Self> {
        let moved = |axes: &[Axis]| moved(axes, (&self.devices, order), devices);
        let dims = self.dims.iter().map(|dim| Some(Dim { axes: moved(&dim.axes)?, ..*dim }));
        Some(Self {
            devices: order.to_vec(), dims: dims.collect::<Option<_>>()?,
            replicated: moved(&self.replicated)?, unreduced: moved(&self.unreduced)?,
            placement: self.placement, manual: moved(&self.manual)?,
        })
    }

    /// The shape of the part of a tensor of `shape` that each device has by those of its axes that are along `over`.
    pub(crate) fn part(&self, shape: &Shape, over: &[Axis]) -> Result<Shape, Error> {
        let misfit = || Error::invalid(format!("a tensor of {:?} is not split into equal parts", shape.dims));
        if self.dims.len() != shape.dims.len() {
            return Err(misfit());
        }
        let count = |dim: &Dim| -> u64 {
            let inside = dim.axes.iter().filter(|axis| over.iter().any(|over| axis.is_in(*over)));
            inside.map(|axis| axis.size).product()
        };
        let part = |(dim, size): (&Dim, &u64)| size.is_multiple_of(count(dim)).then(|| size / count(dim));
        let dims = self.dims.iter().zip(&shape.dims).map(part).collect::<Option<_>>();
        Ok(Shape { element: shape.element, dims: dims.ok_or_else(misfit)? })
    }
}

/// A change of mixed radix when two meshes have crossing boundaries,
/// for example 2×3 and 3×2 on six devices. Each mesh is broken into
/// prime-sized digits, then equal radices are put in the same places.
/// This is a permutation of devices, never a split of one device's data.
pub(crate) struct Basis {
    digits: Vec<(Axis, Axis)>,
}

impl Basis {
    pub(crate) fn new(devices: u32, axes: impl Iterator<Item = Axis>) -> Result<Self, Error> {
        let mut boundaries = BTreeSet::from([1, u64::from(devices)]);
        boundaries.extend(axes.flat_map(|a| [a.stride, a.end()]));
        let mut places = Vec::new();
        let mut stride = 1;
        for end in boundaries {
            if !end.is_multiple_of(stride) { return unfit("overlapping sub-axes of one mesh"); }
            let mut size = end / stride;
            let mut factor = 2;
            while size > 1 {
                if factor * factor > size { factor = size; }
                if size.is_multiple_of(factor) {
                    places.push(Axis { stride, size: factor });
                    stride *= factor;
                    size /= factor;
                } else {
                    factor += 1;
                }
            }
        }
        places.sort_by_key(|axis| axis.size);
        let mut stride = 1;
        let mut digits: Vec<_> = places.into_iter().map(|axis| {
            let new = Axis { stride, size: axis.size };
            stride = new.end();
            (axis, new)
        }).collect();
        digits.sort_by_key(|(old, _)| std::cmp::Reverse(old.stride));
        Ok(Self { digits })
    }

    pub(crate) fn axes(&self, axes: &[Axis]) -> Vec<Axis> {
        axes.iter().flat_map(|axis| self.digits.iter().filter_map(move |(old, new)| old.is_in(*axis).then_some(*new))).collect()
    }

    /// Which physical device held each combination of the new digits.
    pub(crate) fn devices(&self, order: &[u32], count: u32) -> Vec<u32> {
        (0..u64::from(count)).map(|number| {
            let before = self.digits.iter().map(|(old, new)| old.stride * new.place(number)).sum();
            device(order, before)
        }).collect()
    }

    pub(crate) fn rewrite(&self, sharding: &mut Sharding, order: &[u32]) {
        for dim in &mut sharding.dims { dim.axes = self.axes(&dim.axes); }
        sharding.unreduced = self.axes(&sharding.unreduced);
        sharding.replicated = self.axes(&sharding.replicated);
        sharding.manual = self.axes(&sharding.manual);
        sharding.devices = order.to_vec();
    }
}

/// The devices of a program as places along axes so fine that all its shardings are made of whole ones.
#[derive(Clone, Debug)]
pub(crate) struct Grid {
    /// Mesh modes in descending stride order. Each sub-axis is
    /// represented by its own contiguous block of modes.
    pub(crate) layout: FlatLayout,
    /// The device of each number, if that is not the number itself.
    order: Vec<u32>,
    pub(crate) devices: u32,
}

impl Grid {
    /// One for `devices` devices in which `shardings`, all of which have them in one order, can be said, and all of the axes
    /// `more`.
    pub(crate) fn new<'s>(
        devices: u32,
        shardings: impl IntoIterator<Item = &'s Sharding>,
        more: impl IntoIterator<Item = Axis>,
    ) -> Option<Self> {
        let mut order: &[u32] = &[];
        let mut ends = BTreeSet::from([1, u64::from(devices)]);
        for sharding in shardings {
            order = &sharding.devices;
            ends.extend(sharding.axes().flat_map(|axis| [axis.stride, axis.end()]));
        }
        ends.extend(more.into_iter().flat_map(|axis| [axis.stride, axis.end()]));
        let ends: Vec<u64> = ends.into_iter().collect();
        if ends.windows(2).any(|pair| !pair[1].is_multiple_of(pair[0])) {
            return None;
        }
        let modes = ends.windows(2).rev().map(|pair| Mode {
            shape: pair[1] / pair[0], stride: pair[0],
        }).collect();
        // The checked nonempty intervals partition 1..devices. The
        // one-device mesh has no axes (the empty product has size 1).
        let layout = FlatLayout { modes };
        Some(Self { layout, order: order.to_vec(), devices })
    }

    /// A Shardy axis at a boundary of the refined layout.
    pub(crate) fn axis(&self, nth: usize) -> Axis {
        let mode = self.layout.modes[nth];
        Axis { size: mode.shape, stride: mode.stride }
    }

    /// Has the axis `nth` as two, the first of which is of `size`.
    pub(crate) fn divide(&mut self, nth: usize, size: u64) {
        let Mode { stride, shape } = self.layout.modes[nth];
        let after = Mode { stride, shape: shape / size };
        self.layout.modes.splice(nth..=nth, [Mode { shape: size, stride: stride * after.shape }, after]);
    }

    /// The numbers here of the axes that `axis` is made of.
    pub(crate) fn along(&self, axis: Axis) -> impl Iterator<Item = usize> {
        (0..self.layout.modes.len()).filter(move |&nth| self.axis(nth).is_in(axis))
    }

    /// How many devices lie along the axes `some` together.
    pub(crate) fn count(&self, some: &[usize]) -> u64 {
        some.iter().map(|&axis| self.layout.modes[axis].shape).product()
    }

    fn projection(&self, axes: &[usize]) -> AxisProjection {
        self.layout.row_major_projection(axes).expect("distinct axes of a checked mesh")
    }

    /// Where each device is along the axes `some`, taken as one of which the last changes fastest.
    pub(crate) fn places(&self, some: &[usize]) -> Vec<u64> {
        let projection = self.projection(some);
        let mut places = vec![0; self.devices as usize];
        for number in 0..u64::from(self.devices) {
            places[device(&self.order, number) as usize] = projection.project(number);
        }
        places
    }

    /// The groups of devices that differ only along the axes `some`, in the order that [`Self::places`] has them.
    pub(crate) fn groups(&self, some: &[usize]) -> Vec<Vec<u32>> {
        let other: Vec<_> = (0..self.layout.modes.len()).filter(|axis| !some.contains(axis)).collect();
        let group = self.projection(&other);
        let place = self.projection(some);
        let mut groups = vec![vec![0; place.size() as usize]; group.size() as usize];
        for number in 0..u64::from(self.devices) {
            groups[group.project(number) as usize][place.project(number) as usize] = device(&self.order, number);
        }
        groups
    }

    /// Which part each device has of a tensor whose dimensions are split over the axes `dims`, or `None` where each has
    /// all of it.
    pub(crate) fn split(&self, dims: &[Vec<usize>], unreduced: &[usize]) -> Option<Split> {
        if dims.iter().all(Vec::is_empty) && unreduced.is_empty() {
            return None;
        }
        let along: Vec<Vec<u64>> = dims.iter().map(|axes| self.places(axes)).collect();
        let places = (0..self.devices as usize).map(|device| along.iter().map(|places| places[device]).collect());
        let shares = if unreduced.is_empty() { Vec::new() } else { self.places(unreduced) };
        Some(Split { counts: dims.iter().map(|axes| self.count(axes)).collect(), places: places.collect(), shares })
    }

    /// The same for the planner of exchanges, which knows axes by names: [`name`] has them.
    pub(crate) fn mesh(&self) -> Result<DeviceMesh, Error> {
        let axes = self.layout.modes.iter().enumerate().map(|(nth, mode)| (name(nth), mode.shape as u32));
        DeviceMesh::new(axes.collect()).map_err(|why| Error::internal(why.to_string()))
    }
}

/// What the axis `nth` of a [`Grid`] is called.
pub(crate) fn name(nth: usize) -> String {
    nth.to_string()
}
