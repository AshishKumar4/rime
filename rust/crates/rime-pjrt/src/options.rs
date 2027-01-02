//! XLA protocol buffers at the PJRT boundary, including the delimited
//! metadata preceding an IFRT executable.

use crate::Error;

/// How many copies of a program run at once, and where.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub replicas: u32,
    pub partitions: u32,
    /// The device of each partition of each replica; empty where the caller leaves it open.
    pub devices: Vec<i64>,
    /// The arguments and the results that may be split over partitions where the program does not say how. Of any others
    /// each partition has all.
    pub inputs: Which,
    pub outputs: Which,
    /// Whether runs are to agree to the bit, each sum taken in one order: what XLA's `xla_gpu_deterministic_ops` and
    /// `xla_gpu_exclude_nondeterministic_ops` ask (`DebugOptions` fields 148 and 297, xla/xla.proto).
    pub deterministic: bool,
    /// Caller-chosen argument layouts. Empty when all use the program default.
    pub argument_layouts: Vec<BoundaryLayout>,
    /// Caller-chosen result layouts. Empty when all use the program default.
    pub result_layouts: Vec<BoundaryLayout>,
    /// Whether `CompileOptionsProto.parameter_is_tupled_arguments` was set.
    pub tupled_arguments: bool,
}

/// Some of a list: all or none of it where one thing is said, and else as is said of each.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Which(pub Vec<bool>);

impl Which {
    pub fn has(&self, nth: usize) -> bool {
        match self.0[..] {
            [all] => all,
            _ => self.0.get(nth).copied().unwrap_or(false),
        }
    }
}

impl Options {
    /// Total logical device count (`replicas * partitions`), failing on overflow.
    pub(crate) fn devices_count(&self) -> Result<u32, Error> {
        self.replicas
            .checked_mul(self.partitions)
            .ok_or_else(|| Error::invalid(format!("{} replicas of {} partitions overflow device count", self.replicas, self.partitions)))
    }
}

impl Default for Options {
    fn default() -> Self {
        Self {
            replicas: 1,
            partitions: 1,
            devices: Vec::new(),
            inputs: Which::default(),
            outputs: Which::default(),
            deterministic: false,
            argument_layouts: Vec::new(),
            result_layouts: Vec::new(),
            tupled_arguments: false,
        }
    }
}

/// One field of a protocol buffer message.
enum Field<'a> {
    Number(u64),
    Bytes(&'a [u8]),
    /// Of a fixed size, as floats are.
    Fixed,
}

fn malformed<T>() -> Result<T, Error> {
    Err(Error::invalid("malformed XLA protocol buffer"))
}

/// Writes `value` as an unsigned LEB128 base-128 varint (7 bits per byte).
pub(crate) fn write_varint(message: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        message.push(value as u8 | 0x80);
        value >>= 7;
    }
    message.push(value as u8);
}

/// Reads an unsigned LEB128 base-128 varint from `message`, advancing the slice.
pub(crate) fn read_varint(message: &mut &[u8]) -> Result<u64, Error> {
    let mut val = 0u64;
    for shift in (0..64).step_by(7) {
        let Some((byte, rest)) = message.split_first() else {
            return malformed();
        };
        *message = rest;
        if shift == 63 && *byte > 1 { return malformed(); }
        val |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(val);
        }
    }
    malformed()
}

fn take<'a>(message: &mut &'a [u8], count: u64) -> Result<&'a [u8], Error> {
    let split = usize::try_from(count).ok().and_then(|count| message.split_at_checked(count));
    let Some((taken, rest)) = split else {
        return malformed();
    };
    *message = rest;
    Ok(taken)
}

fn delimited<'a>(message: &mut &'a [u8]) -> Result<&'a [u8], Error> {
    let length = read_varint(message)?;
    take(message, length)
}

/// Type URL packed inside `xla::PjRtTopologyDescriptionProto.platform_specific_topology` (`Any`).
const TOPOLOGY_TYPE_URL: &str = "type.googleapis.com/rime.pjrt.TopologyDescription";

/// Payload key for `stream_executor.MemoryAllocationFailure` (`xla/stream_executor/error_payloads.proto`).
pub const MEMORY_ALLOCATION_FAILURE_KEY: &str = "tf-allocator-allocation-error";

pub(crate) fn write_varint_field(out: &mut Vec<u8>, field_number: u8, value: u64) {
    if value == 0 {
        return;
    }
    write_varint(out, u64::from(field_number) << 3);
    write_varint(out, value);
}

pub(crate) fn write_bytes_field(out: &mut Vec<u8>, field_number: u8, bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    write_varint(out, u64::from(field_number) << 3 | 2);
    write_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

/// XLA `Layout::kHostMemorySpace` (`xla/layout.h`).
pub(crate) const XLA_HOST_MEMORY_SPACE: i64 = 5;

/// Writes a packed repeated varint protobuf field (`field_number`, wire type 2) when non-empty.
pub(crate) fn write_packed_varint_field(out: &mut Vec<u8>, field_number: u8, values: impl IntoIterator<Item = u64>) {
    let mut packed = Vec::new();
    for v in values {
        write_varint(&mut packed, v);
    }
    write_bytes_field(out, field_number, &packed);
}

/// Whether `minor_to_major` is the canonical row-major order `[rank - 1, ..., 0]`.
pub(crate) fn is_canonical_minor_to_major(minor_to_major: &[usize]) -> bool {
    minor_to_major.iter().copied().eq((0..minor_to_major.len()).rev())
}

/// Validates that `order` is a permutation of `0..rank`, returning `None` for canonical
/// row-major (`[rank - 1, ..., 0]`) and `Some(order)` for a non-canonical dense permutation.
pub(crate) fn validate_minor_to_major_usize(order: &[usize], rank: usize) -> Result<Option<Vec<usize>>, Error> {
    if order.len() != rank {
        return Err(Error::invalid(format!("{order:?} is no order of {rank} dimensions")));
    }
    let mut seen = vec![false; rank];
    for &idx in order {
        if idx >= rank || std::mem::replace(&mut seen[idx], true) {
            return Err(Error::invalid(format!("{order:?} is no order of {rank} dimensions")));
        }
    }
    Ok((!is_canonical_minor_to_major(order)).then(|| order.to_vec()))
}

/// Validates and normalizes an optional dense `minor_to_major` layout for `rank`.
pub(crate) fn normalize_layout(layout: Option<&[usize]>, rank: usize) -> Result<Option<Vec<usize>>, Error> {
    match layout {
        None => Ok(None),
        Some(order) => validate_minor_to_major_usize(order, rank),
    }
}

/// Validates that `raw` is a permutation of `0..rank`, returning `None` for canonical row-major
/// and `Some(minor_to_major)` for a non-canonical dense permutation.
pub(crate) fn validate_minor_to_major(raw: &[i64], rank: usize) -> Result<Option<Vec<usize>>, Error> {
    let order: Vec<usize> = raw
        .iter()
        .map(|&d| usize::try_from(d).map_err(|_| Error::invalid(format!("{raw:?} is no order of {rank} dimensions"))))
        .collect::<Result<_, _>>()?;
    validate_minor_to_major_usize(&order, rank)
}

/// Major-to-minor dimension order `p` (`p[i] = minor_to_major[rank - 1 - i]`).
pub(crate) fn major_to_minor(minor_to_major: &[usize]) -> Vec<usize> {
    minor_to_major.iter().rev().copied().collect()
}

/// Inverse permutation `inv` satisfying `inv[perm[i]] == i`.
pub(crate) fn inverse_perm(perm: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; perm.len()];
    for (i, &p) in perm.iter().enumerate() {
        inv[p] = i;
    }
    inv
}

/// Physical row-major extents corresponding to logical `dims` stored with `minor_to_major`.
pub(crate) fn permute_dims(dims: &[u64], minor_to_major: &[usize]) -> Vec<u64> {
    major_to_minor(minor_to_major).into_iter().map(|d| dims[d]).collect()
}

/// Logical extents corresponding to physical row-major `phys_dims` stored with `minor_to_major`.
pub(crate) fn unpermute_dims(phys_dims: &[u64], minor_to_major: &[usize]) -> Vec<u64> {
    let inv = inverse_perm(&major_to_minor(minor_to_major));
    inv.into_iter().map(|i| phys_dims[i]).collect()
}

/// An XLA ShapeProto, preserving the layout even for a zero-rank array.
/// Tokens have no layout. LayoutProto and TileProto numbers follow xla_data.proto.
pub(crate) fn write_shape_proto_with_layout(
    element_type: i32, dims: &[u64], storage: Option<&BoundaryLayout>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(dims.len() * 4 + 24);
    write_varint_field(&mut out, 2, element_type as u64);
    write_packed_varint_field(&mut out, 3, dims.iter().copied());
    if let Some(storage) = storage {
        let mut layout = Vec::new();
        write_packed_varint_field(&mut layout, 1, storage.axes(dims.len()).map(|d| d as u64));
        for sizes in &storage.tiles {
            let mut tile = Vec::new();
            write_packed_varint_field(&mut tile, 1, sizes.iter().map(|&d| d as u64));
            write_bytes_field(&mut layout, 6, &tile);
        }
        write_varint_field(&mut layout, 7, u64::from(storage.element_bits));
        write_varint_field(&mut layout, 8, storage.memory_space());
        write_varint_field(&mut layout, 16, storage.tail_alignment);
        write_varint(&mut out, (5u64 << 3) | 2);
        write_varint(&mut out, layout.len() as u64);
        out.extend_from_slice(&layout);
    }
    out
}

/// Decoded `xla::ShapeProto`: `(element_type, dimensions, optional (minor_to_major, memory_space))`.
#[cfg(test)]
pub(crate) type ShapeProtoFields = (i32, Vec<i64>, Option<(Vec<i64>, i64)>);

/// Decodes the shape and memory space for metadata tests.
#[cfg(test)]
pub(crate) fn read_shape_proto(message: &[u8]) -> Result<ShapeProtoFields, Error> {
    let mut element_type = 0i32;
    let mut dims = Vec::new();
    let mut layout = None;
    fields(message, |number, field| {
        match (number, field) {
            (2, Field::Number(v)) => element_type = v as i32,
            (3, field) => numbers(&field, &mut dims)?,
            (5, Field::Bytes(bytes)) => {
                let mut minor_to_major = Vec::new();
                let mut memory_space = 0i64;
                fields(bytes, |lnum, lfield| {
                    match (lnum, lfield) {
                        (1, lf) => numbers(&lf, &mut minor_to_major)?,
                        (8, Field::Number(v)) => memory_space = v as i64,
                        _ => {}
                    }
                    Ok(())
                })?;
                layout = Some((minor_to_major, memory_space));
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok((element_type, dims, layout))
}

/// Serializes `stream_executor.MemoryAllocationFailure` (`xla/stream_executor/error_payloads.proto`):
/// `1: int64 device_ordinal`, `2: uint64 requested_bytes`, `3: bool host`, `4: string allocator`.
pub(crate) fn write_memory_allocation_failure(
    device_ordinal: i64,
    requested_bytes: u64,
    host: bool,
    allocator: &str,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(allocator.len() + 32);
    write_varint_field(&mut out, 1, device_ordinal as u64);
    write_varint_field(&mut out, 2, requested_bytes);
    write_varint_field(&mut out, 3, u64::from(host));
    write_bytes_field(&mut out, 4, allocator.as_bytes());
    out
}

/// Decodes `stream_executor.MemoryAllocationFailure` (`xla/stream_executor/error_payloads.proto`)
/// into `(device_ordinal, requested_bytes, host, allocator)`.
pub fn read_memory_allocation_failure(message: &[u8]) -> Result<(i64, u64, bool, String), Error> {
    let (mut device_ordinal, mut requested_bytes, mut host, mut allocator) = (0i64, 0u64, false, String::new());
    fields(message, |number, field| {
        match (number, field) {
            (1, Field::Number(v)) => device_ordinal = v as i64,
            (2, Field::Number(v)) => requested_bytes = v,
            (3, Field::Number(v)) => host = v != 0,
            (4, Field::Bytes(bytes)) => {
                allocator = std::str::from_utf8(bytes)
                    .map_err(|_| Error::invalid("allocator is not UTF-8"))?
                    .to_owned();
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok((device_ordinal, requested_bytes, host, allocator))
}

/// Wraps Rime's serialized topology bytes in `xla::PjRtTopologyDescriptionProto`
/// (`xla/pjrt/proto/topology_description.proto`) so JAX's `TopologyDescription.serialize`
/// and `deserialize` round-trip through `PjRtCApiTopologyDescription::ToProto`.
pub(crate) fn write_topology_proto(name: &str, version: &str, payload: &[u8]) -> Vec<u8> {
    let mut any = Vec::with_capacity(TOPOLOGY_TYPE_URL.len() + payload.len() + 16);
    write_bytes_field(&mut any, 1, TOPOLOGY_TYPE_URL.as_bytes());
    write_bytes_field(&mut any, 2, payload);
    let mut proto = Vec::with_capacity(name.len() + version.len() + any.len() + 24);
    write_bytes_field(&mut proto, 2, name.as_bytes());
    write_bytes_field(&mut proto, 3, version.as_bytes());
    write_bytes_field(&mut proto, 9, &any);
    proto
}

/// Decoded `xla::PjRtTopologyDescriptionProto` envelope around Rime's serialized topology bytes.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct TopologyEnvelope<'a> {
    pub(crate) name: Option<&'a str>,
    pub(crate) version: Option<&'a str>,
    pub(crate) payload: &'a [u8],
}

/// Extracts Rime's serialized topology bytes and optional envelope `(platform_name, platform_version)`
/// from an `xla::PjRtTopologyDescriptionProto`.
pub(crate) fn read_topology_proto(message: &[u8]) -> Result<TopologyEnvelope<'_>, Error> {
    let mut name: Option<&str> = None;
    let mut version: Option<&str> = None;
    let mut any_bytes: Option<&[u8]> = None;
    fields(message, |number, field| {
        match (number, field) {
            (2, Field::Bytes(bytes)) => {
                name = Some(
                    std::str::from_utf8(bytes)
                        .map_err(|_| Error::invalid("topology proto platform_name is not UTF-8"))?,
                );
            }
            (3, Field::Bytes(bytes)) => {
                version = Some(
                    std::str::from_utf8(bytes)
                        .map_err(|_| Error::invalid("topology proto platform_version is not UTF-8"))?,
                );
            }
            // The payload describes the logical topology. LoadOptions supplies its origin.
            (9, Field::Bytes(bytes)) => any_bytes = Some(bytes),
            _ => {}
        }
        Ok(())
    })?;
    let any = any_bytes.ok_or_else(|| Error::invalid("topology proto is missing platform_specific_topology"))?;
    let mut type_url: Option<&[u8]> = None;
    let mut value: Option<&[u8]> = None;
    fields(any, |number, field| {
        match (number, field) {
            (1, Field::Bytes(bytes)) => type_url = Some(bytes),
            (2, Field::Bytes(bytes)) => value = Some(bytes),
            _ => {}
        }
        Ok(())
    })?;
    if type_url != Some(TOPOLOGY_TYPE_URL.as_bytes()) {
        return Err(Error::invalid("topology proto does not carry a Rime topology payload"));
    }
    let payload =
        value.ok_or_else(|| Error::invalid("topology proto platform_specific_topology is missing value"))?;
    Ok(TopologyEnvelope { name, version, payload })
}

/// XLA's `PjRtExecutable::CommonMetadata::Serialize` writes one delimited
/// SerializedXlaExecutableMetadata followed by the PJRT bytes verbatim.
/// Reading a plan needs none of the IFRT-only fields or device bindings.
pub(crate) fn ifrt_payload(mut bytes: &[u8]) -> Result<&[u8], Error> {
    let metadata = delimited(&mut bytes)?;
    fields(metadata, |_, _| Ok(()))?;
    Ok(bytes)
}

/// Calls `each` with the number and content of every field of `message`.
fn fields<'a>(
    mut message: &'a [u8],
    mut each: impl FnMut(u64, Field<'a>) -> Result<(), Error>,
) -> Result<(), Error> {
    while !message.is_empty() {
        let tag = read_varint(&mut message)?;
        if tag >> 3 == 0 || tag > u64::from(u32::MAX) { return malformed(); }
        let field = match tag & 7 {
            0 => Field::Number(read_varint(&mut message)?),
            1 => take(&mut message, 8).map(|_| Field::Fixed)?,
            2 => Field::Bytes(delimited(&mut message)?),
            5 => take(&mut message, 4).map(|_| Field::Fixed)?,
            _ => return malformed(),
        };
        each(tag >> 3, field)?;
    }
    Ok(())
}

/// A list of numbers, which is one field where packed and many where not.
fn numbers(field: &Field<'_>, into: &mut Vec<i64>) -> Result<(), Error> {
    match field {
        Field::Number(val) => into.push(*val as i64),
        Field::Bytes(packed) => {
            let mut packed = *packed;
            while !packed.is_empty() {
                into.push(read_varint(&mut packed)? as i64);
            }
        }
        Field::Fixed => return malformed(),
    }
    Ok(())
}

fn truths(field: &Field<'_>, into: &mut Which) -> Result<(), Error> {
    let mut all = Vec::new();
    numbers(field, &mut all)?;
    into.0.extend(all.into_iter().map(|one| one != 0));
    Ok(())
}

/// A serialized XLA layout, before partitioning determines the local shape.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BoundaryLayout {
    pub order: Option<Vec<usize>>,
    pub tiles: Vec<Vec<i64>>,
    pub element_bits: u32,
    pub tail_alignment: u64,
    pub space: Option<crate::program::Space>,
}

impl BoundaryLayout {
    fn axes(&self, rank: usize) -> impl Iterator<Item = usize> + '_ {
        (0..rank).map(move |i| self.order.as_ref().map_or(rank - i - 1, |order| order[i]))
    }

    fn memory_space(&self) -> u64 {
        match self.space {
            Some(crate::program::Space::PinnedHost) => XLA_HOST_MEMORY_SPACE as u64,
            Some(crate::program::Space::Device) | None => 0,
        }
    }

    /// XLA Layout::Print orders suffixes as tiles, alignment, bit width, memory.
    pub(crate) fn text(&self, rank: usize) -> String {
        let order = self.axes(rank).map(|axis| axis.to_string()).collect::<Vec<_>>().join(",");
        let mut suffix = String::new();
        if !self.tiles.is_empty() {
            suffix.push('T');
            for tile in &self.tiles {
                suffix.push('(');
                suffix.push_str(&tile.iter().map(i64::to_string).collect::<Vec<_>>().join(","));
                suffix.push(')');
            }
        }
        for (tag, size) in [('L', self.tail_alignment), ('E', u64::from(self.element_bits)), ('S', self.memory_space())] {
            if size > 0 {
                suffix.push_str(&format!("{tag}({size})"));
            }
        }
        let separator = if suffix.is_empty() { "" } else { ":" };
        format!("{{{order}{separator}{suffix}}}")
    }

    pub(crate) fn resolve(&self, shape: &crate::program::Shape) -> Result<crate::layout::Layout, Error> {
        let order = normalize_layout(self.order.as_deref(), shape.dims.len())?;
        let layout = if self.tiles.is_empty() {
            crate::layout::Layout::dense(order)
        } else {
            let order = order.unwrap_or_else(|| (0..shape.dims.len()).rev().collect());
            let order: Vec<_> = order.into_iter().map(|d| d as i64).collect();
            let ranks: Vec<_> = self.tiles.iter().map(Vec::len).collect();
            crate::layout::Layout::tiled(shape, &order, &ranks, &self.tiles.concat())?
        };
        layout.packed(shape, self.element_bits, self.tail_alignment.max(1))
    }
}

fn read_shape_layouts(message: &[u8], out: &mut Vec<BoundaryLayout>) -> Result<(), Error> {
    let mut element_type = 0u64;
    let mut dims = Vec::new();
    let mut children = Vec::new();
    let mut layout_bytes = &[][..];
    fields(message, |number, field| {
        match (number, field) {
            (2, Field::Number(v)) => element_type = v,
            (3, f) => numbers(&f, &mut dims)?,
            (4, Field::Bytes(sub)) => children.push(sub),
            (5, Field::Bytes(l)) => layout_bytes = l,
            _ => {}
        }
        Ok(())
    })?;
    if !children.is_empty() || element_type == 13 {
        for child in children { read_shape_layouts(child, out)?; }
        return Ok(());
    }
    let mut order = Vec::new();
    let mut layout = BoundaryLayout::default();
    fields(layout_bytes, |number, field| {
        match (number, field) {
            (1, f) => numbers(&f, &mut order)?,
            (6, Field::Bytes(tile)) => {
                let mut sizes = Vec::new();
                fields(tile, |n, f| if n == 1 { numbers(&f, &mut sizes) } else { malformed() })?;
                if !sizes.is_empty() { layout.tiles.push(sizes); }
            }
            (7, Field::Number(bits)) => {
                layout.element_bits = u32::try_from(bits).map_err(|_| Error::invalid("element bit width overflows"))?;
            }
            (8, Field::Number(v)) => {
                use crate::program::Space;
                layout.space = match v as i64 {
                    0 => None,
                    XLA_HOST_MEMORY_SPACE => Some(Space::PinnedHost),
                    id => return Err(Error::invalid(format!("unknown memory space {id}"))),
                };
            }
            (9, f) => {
                let mut levels = Vec::new();
                numbers(&f, &mut levels)?;
                if levels.iter().any(|&v| v != 0) {
                    return Err(Error::unimplemented("sparse dimension levels"));
                }
            }
            (16, Field::Number(n)) => layout.tail_alignment = if n > 1 { n } else { 0 },
            _ => return Err(Error::invalid(format!("unknown layout field {number}"))),
        }
        Ok(())
    })?;
    if !order.is_empty() {
        layout.order = validate_minor_to_major(&order, dims.len())?;
    }
    out.push(layout);
    Ok(())
}

fn deterministic_override(entry: &[u8]) -> Result<Option<(usize, bool)>, Error> {
    let (mut key, mut value) = (&[][..], &[][..]);
    fields(entry, |n, f| {
        match (n, f) {
            (1, Field::Bytes(name)) => key = name,
            (2, Field::Bytes(v)) => value = v,
            _ => {}
        }
        Ok(())
    })?;
    let index = match key {
        b"xla_gpu_deterministic_ops" => 0,
        b"xla_gpu_exclude_nondeterministic_ops" => 1,
        _ => return Ok(None),
    };
    let mut flag = None;
    fields(value, |n, f| {
        flag = Some(match (n, f) {
            (1, Field::Bytes(b"true" | b"1")) | (2 | 3, Field::Number(1)) => true,
            (1, Field::Bytes(b"false" | b"0")) | (2 | 3, Field::Number(0)) => false,
            _ => return Err(Error::invalid("a deterministic option must be boolean")),
        });
        Ok(())
    })?;
    flag.map(|v| Some((index, v))).ok_or_else(|| Error::invalid("missing deterministic override"))
}

impl Options {
    /// Reads a serialized `CompileOptionsProto`, preserving dense caller-chosen argument/result
    /// layouts, `parameter_is_tupled_arguments`, replica/partition counts, device assignment, and
    /// determinism flags.
    pub fn read(message: &[u8]) -> Result<Self, Error> {
        let mut options = Self::default();
        let mut debug = [false; 2];
        let mut overrides = [None; 2];
        fields(message, |number, field| {
            match (number, field) {
                (1, Field::Bytes(layout)) if !layout.is_empty() => {
                    read_shape_layouts(layout, &mut options.argument_layouts)?;
                }
                (2, Field::Number(tupled)) => {
                    options.tupled_arguments = tupled != 0;
                }
                (3, Field::Bytes(build)) => options.read_build(build, &mut debug)?,
                (7, Field::Bytes(entry)) => {
                    if let Some((index, value)) = deterministic_override(entry)? {
                        overrides[index] = Some(value);
                    }
                }
                _ => {}
            }
            Ok(())
        })?;
        options.deterministic = overrides.into_iter().zip(debug).any(|(value, default)| value.unwrap_or(default));
        if options.argument_layouts.iter().all(|l| l == &BoundaryLayout::default()) {
            options.argument_layouts.clear();
        }
        if options.result_layouts.iter().all(|l| l == &BoundaryLayout::default()) {
            options.result_layouts.clear();
        }
        Ok(options)
    }

    /// An `ExecutableBuildOptionsProto`.
    fn read_build(&mut self, message: &[u8], flags: &mut [bool; 2]) -> Result<(), Error> {
        let count = |val: u64| u32::try_from(val).ok().filter(|val| *val > 0).map_or_else(malformed, Ok);
        fields(message, |number, field| {
            match (number, field) {
                (2, Field::Bytes(layout)) if !layout.is_empty() => {
                    self.result_layouts.clear();
                    read_shape_layouts(layout, &mut self.result_layouts)?;
                }
                (3, Field::Bytes(debug)) => fields(debug, |n, f| {
                    if let (148 | 297, Field::Number(value)) = (n, f) {
                        flags[usize::from(n == 297)] = value != 0;
                    }
                    Ok(())
                })?,
                (4, Field::Number(replicas)) => self.replicas = count(replicas)?,
                (5, Field::Number(partitions)) => self.partitions = count(partitions)?,
                (9, Field::Bytes(assignment)) => self.read_assignment(assignment)?,
                (12, field) => truths(&field, &mut self.outputs)?,
                (18, field) => truths(&field, &mut self.inputs)?,
                _ => {}
            }
            Ok(())
        })
    }

    /// A `DeviceAssignmentProto`: for each partition, the device of each replica.
    fn read_assignment(&mut self, message: &[u8]) -> Result<(), Error> {
        let mut by_partition: Vec<Vec<i64>> = Vec::new();
        fields(message, |number, field| {
            if let (3, Field::Bytes(computation)) = (number, field) {
                let mut replicas = Vec::new();
                fields(computation, |number, field| if number == 1 { numbers(&field, &mut replicas) } else { Ok(()) })?;
                by_partition.push(replicas);
            }
            Ok(())
        })?;
        let replicas = by_partition.first().map_or(0, Vec::len);
        if by_partition.iter().any(|devices| devices.len() != replicas) {
            return malformed();
        }
        self.devices = (0..replicas).flat_map(|r| by_partition.iter().map(move |devices| devices[r])).collect();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_tiled_layout_preserves_alignment_and_bits_across_exports() {
        use crate::program::{Shape, Space};
        let shape = Shape { element: crate::Element::U4, dims: vec![2, 3] };
        let spec = BoundaryLayout {
            order: Some(vec![0, 1]), tiles: vec![vec![1, 2]], element_bits: 4,
            tail_alignment: 16, space: Some(Space::PinnedHost),
        };
        let storage = spec.resolve(&shape).unwrap();
        assert_eq!(storage.bytes(&shape), 8);
        let external = storage.xla(Space::PinnedHost).unwrap();
        assert_eq!(external.text(2), "{0,1:T(1,2)L(16)E(4)S(5)}");
        let serialized = write_shape_proto_with_layout(shape.element.xla_ffi_dtype(), &shape.dims, Some(&external));
        let mut compile_options = Vec::new();
        write_bytes_field(&mut compile_options, 1, &serialized);
        let restored = Options::read(&compile_options).unwrap();
        assert_eq!(restored.argument_layouts, [spec]);
        assert_eq!(restored.argument_layouts[0].resolve(&shape).unwrap(), storage);
    }

    #[test]
    fn the_options_jax_sends_are_read() {
        let message = crate::fixtures::read("compile_options.pb");
        let no = || Which(vec![false]);
        assert_eq!(Options::read(&message), Ok(Options { inputs: no(), outputs: no(), ..Options::default() }));
        for end in 0..message.len() {
            let _ = Options::read(&message[..end]);
        }
    }

    #[test]
    fn a_device_assignment_is_by_replica_and_then_partition() {
        // Two replicas of three partitions; the second partition's devices are not packed.
        let assignment = [
            &[0x08, 2, 0x10, 3][..],
            &[0x1a, 4, 0x0a, 2, 10, 20],
            &[0x1a, 4, 0x08, 11, 0x08, 21],
            &[0x1a, 4, 0x0a, 2, 12, 22],
        ]
        .concat();
        let build = [&[0x20, 2, 0x28, 3, 0x4a, assignment.len() as u8][..], &assignment].concat();
        let message = [&[0x1a, build.len() as u8][..], &build].concat();
        let want = Options { replicas: 2, partitions: 3, devices: vec![10, 11, 12, 20, 21, 22], ..Options::default() };
        assert_eq!(Options::read(&message), Ok(want));
        // What is said of results and of arguments, as a list and one after the other.
        let build = [0x62, 2, 1, 0, 0x90, 1, 1];
        let options = Options::read(&[&[0x1a, build.len() as u8][..], &build].concat()).expect("options");
        assert_eq!([0, 1, 2].map(|nth| options.outputs.has(nth)), [true, false, false]);
        assert_eq!([0, 1, 2].map(|nth| options.inputs.has(nth)), [true, true, true]);
        assert!(Options::read(&[0x10, 1]).expect("tupled args").tupled_arguments);
        assert!(Options::read(&[0x1a, 2, 0x20, 0]).is_err());
    }

    #[test]
    fn deterministic_ops_are_read_from_xla_debug_options() {
        // `xla_gpu_deterministic_ops` (148) and `xla_gpu_exclude_nondeterministic_ops` (297), in the build options'
        // `debug_options` (3), among others of XLA's that say nothing of it.
        let deterministic = |debug: &[u8]| {
            let build = [&[0x1a, debug.len() as u8][..], debug].concat();
            Options::read(&[&[0x1a, build.len() as u8][..], &build].concat()).expect("options").deterministic
        };
        let mut opts = Vec::new();
        let mut entry = Vec::new();
        write_bytes_field(&mut entry, 1, b"xla_gpu_deterministic_ops");
        write_bytes_field(&mut entry, 2, &[0x10, 1]);
        write_bytes_field(&mut opts, 7, &entry);
        assert!(Options::read(&opts).unwrap().deterministic);
        assert!(deterministic(&[0x08, 1, 0xa0, 0x09, 1]));
        assert!(deterministic(&[0xc8, 0x12, 1, 0x08, 0]));
        assert!(!deterministic(&[0xa0, 0x09, 0, 0x08, 1]));
        assert!(!deterministic(&[]));
    }

    #[test]
    fn topology_proto_roundtrips_and_rejects_bad_envelopes() {
        let payload = b"rime-topology-payload";
        let proto = write_topology_proto("rime_host", "rime 0.1", payload);
        let want = TopologyEnvelope { name: Some("rime_host"), version: Some("rime 0.1"), payload };
        assert_eq!(read_topology_proto(&proto), Ok(want));
        // The same payload describes a slice before its load origin is chosen.
        let mut with_id = vec![0x08, 42];
        with_id.extend_from_slice(&proto);
        assert_eq!(read_topology_proto(&with_id), Ok(TopologyEnvelope {
            name: Some("rime_host"),
            version: Some("rime 0.1"),
            payload,
        }));
        let mut subslice = proto.clone();
        subslice.extend_from_slice(&[0x20, 1]);
        assert_eq!(read_topology_proto(&subslice), read_topology_proto(&proto));
        // Missing Any or wrong type_url fails.
        assert!(read_topology_proto(&[]).is_err());
        let mut wrong_any = Vec::new();
        write_bytes_field(&mut wrong_any, 1, b"type.googleapis.com/other.Proto");
        write_bytes_field(&mut wrong_any, 2, payload);
        let mut wrong_proto = Vec::new();
        write_bytes_field(&mut wrong_proto, 9, &wrong_any);
        assert!(read_topology_proto(&wrong_proto).is_err());
    }

    #[test]
    fn memory_allocation_failure_proto_round_trips() {
        for (ord, req, host, alloc) in [
            (0i64, 338_809_399_192u64, false, "rime"),
            (-1i64, 0u64, false, "CUDA driver"),
            (3i64, 1 << 34, true, "host"),
        ] {
            let bytes = write_memory_allocation_failure(ord, req, host, alloc);
            assert_eq!(
                read_memory_allocation_failure(&bytes).expect("valid MemoryAllocationFailure proto"),
                (ord, req, host, alloc.to_owned()),
            );
        }
    }

    #[test]
    fn shape_proto_round_trips_arrays_scalars_and_tokens() {
        let host = BoundaryLayout { space: Some(crate::program::Space::PinnedHost), ..Default::default() };
        let arr = write_shape_proto_with_layout(11, &[2, 3, 4], Some(&host));
        assert_eq!(read_shape_proto(&arr).expect("array shape"), (11, vec![2, 3, 4], Some((vec![2, 1, 0], 5))));
        let scalar = write_shape_proto_with_layout(11, &[], Some(&BoundaryLayout::default()));
        assert_eq!(read_shape_proto(&scalar).expect("scalar shape"), (11, vec![], Some((vec![], 0))));
        let token = write_shape_proto_with_layout(17, &[], None);
        assert_eq!(read_shape_proto(&token).expect("token shape"), (17, vec![], None));

        // Memory placement survives even for canonical permutations.
        let mut opts_ok = Vec::new();
        write_bytes_field(&mut opts_ok, 1, &arr);
        let mut build_ok = Vec::new();
        write_bytes_field(&mut build_ok, 2, &scalar);
        write_bytes_field(&mut opts_ok, 3, &build_ok);
        assert_eq!(Options::read(&opts_ok).unwrap().argument_layouts[0].space, Some(crate::program::Space::PinnedHost));

        let col_major = write_shape_proto_with_layout(11, &[2, 3], Some(&BoundaryLayout { order: Some(vec![0, 1]), ..Default::default() }));
        let mut opts_col = Vec::new();
        write_bytes_field(&mut opts_col, 1, &col_major);
        let mut build_col = Vec::new();
        write_bytes_field(&mut build_col, 2, &col_major);
        write_bytes_field(&mut opts_col, 3, &build_col);
        let parsed_col = Options::read(&opts_col).expect("dense col-major layouts");
        assert_eq!(parsed_col.argument_layouts[0].order, Some(vec![0, 1]));
        assert_eq!(parsed_col.result_layouts, parsed_col.argument_layouts);

        // Shape binding checks the element width and derives the padded allocation span.
        for (field_num, val) in [(7u8, 4u64), (16u8, 128u64)] {
            let mut l = Vec::new();
            write_packed_varint_field(&mut l, 1, [1, 0]);
            write_varint_field(&mut l, field_num, val);
            let mut shape = Vec::new();
            write_varint_field(&mut shape, 2, 11);
            write_packed_varint_field(&mut shape, 3, [2, 3]);
            write_bytes_field(&mut shape, 5, &l);
            let mut opts = Vec::new();
            write_bytes_field(&mut opts, 1, &shape);
            let physical = &Options::read(&opts).unwrap().argument_layouts[0];
            let logical = crate::program::Shape { element: crate::Element::F32, dims: vec![2, 3] };
            if field_num == 7 {
                assert!(physical.resolve(&logical).is_err());
            } else {
                assert_eq!(physical.resolve(&logical).unwrap().bytes(&logical), 128 * 4);
            }
        }
    }
}
