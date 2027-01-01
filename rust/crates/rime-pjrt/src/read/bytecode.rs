//! MLIR bytecode, as StableHLO's portable artifacts and JAX's modules use it: operations of the VHLO, builtin and
//! Shardy dialects. After MLIR's `BytecodeFormat.md`, `BytecodeReader.cpp` and `BuiltinDialectBytecode.td`.


use super::cursor::Cursor;
use super::text::Parser;
use super::{Attr, Block, BlockId, Malformed, Module, Op, Type, TypeId, ValueId, element_bits, scalar_integer, vhlo};

/// The floats of fewer bits than 16 that MLIR's builtin dialect writes as its types 21 to 32, in order
/// (`BuiltinDialectTypes` in its `BuiltinDialectBytecode.td`), as Shardy's operations have them where VHLO's have its own.
const SMALL_FLOATS: [&str; 12] = [
    "tf32", "f8E5M2", "f8E4M3", "f8E4M3FN", "f8E5M2FNUZ", "f8E4M3FNUZ", "f8E4M3B11FNUZ", "f8E3M4", "f4E2M1FN", "f6E2M3FN",
    "f6E3M2FN", "f8E8M0FNU",
];

pub(super) const MAGIC: &[u8] = b"ML\xefR";

/// Versions of the format, by what each brought.
mod version {
    /// Regions that see nothing around them are sections of their own.
    pub(super) const LAZY: u64 = 2;
    pub(super) const USE_LISTS: u64 = 3;
    /// Block arguments of unknown location do not name one, and the number of operation names comes first.
    pub(super) const ELIDED_LOCATIONS: u64 = 4;
    /// Properties are apart from the attributes that anyone may add.
    pub(super) const PROPERTIES: u64 = 5;
    pub(super) const NEWEST: u64 = 6;
}

/// Sections, by their number.
mod section {
    pub(super) const STRINGS: usize = 0;
    pub(super) const DIALECTS: usize = 1;
    pub(super) const ATTRS: usize = 2;
    pub(super) const ATTR_OFFSETS: usize = 3;
    pub(super) const IR: usize = 4;
    pub(super) const DIALECT_VERSION: usize = 7;
    pub(super) const PROPERTIES: usize = 8;
    pub(super) const COUNT: usize = 9;
}

/// What an operation's encoding includes.
mod has {
    pub(super) const ATTRS: u8 = 1;
    pub(super) const RESULTS: u8 = 1 << 1;
    pub(super) const OPERANDS: u8 = 1 << 2;
    pub(super) const SUCCESSORS: u8 = 1 << 3;
    pub(super) const REGIONS: u8 = 1 << 4;
    pub(super) const USE_LISTS: u8 = 1 << 5;
    pub(super) const PROPERTIES: u8 = 1 << 6;
}

pub(super) fn read(code: &[u8]) -> Result<Module, Malformed> {
    let mut input = Cursor::new(code);
    input.bytes(MAGIC.len() as u64)?;
    let version = input.varint()?;
    if !(version::LAZY..=version::NEWEST).contains(&version) {
        let (from, to) = (version::LAZY, version::NEWEST);
        return Err(Malformed::new(format!("bytecode version {version} is not between {from} and {to}")));
    }
    input.terminated()?;
    let mut sections = [const { None }; section::COUNT];
    while !input.is_empty() {
        let (id, data) = section(&mut input)?;
        if sections[id].replace(data).is_some() {
            return Err(Malformed::new(format!("the bytecode has two sections {id}")));
        }
    }
    let of = |id: usize| {
        sections[id].ok_or_else(|| Malformed::new(format!("the bytecode has no section {id}")))
    };
    let mut reader = Reader {
        version,
        strings: strings(of(section::STRINGS)?)?,
        dialects: Vec::new(),
        op_names: Vec::new(),
        properties: match sections[section::PROPERTIES] {
            Some(mut data) => data.list(|data| data.blob().map(Cursor::new))?,
            None => Vec::new(),
        },
        named: Vec::new(),
        module: Module::default(),
    };
    reader.dialects(of(section::DIALECTS)?)?;
    reader.attrs_and_types(of(section::ATTRS)?, of(section::ATTR_OFFSETS)?)?;
    reader.ir(of(section::IR)?)?;
    Ok(reader.module)
}

/// The number of the next section, and what is in it.
fn section<'a>(input: &mut Cursor<'a>) -> Result<(usize, Cursor<'a>), Malformed> {
    let id = input.byte()?;
    let len = input.varint()?;
    if id & 0x80 != 0 {
        let alignment = input.varint()?;
        input.align(alignment)?;
    }
    let id = usize::from(id & 0x7f);
    if id >= section::COUNT {
        return Err(Malformed::new(format!("the bytecode has a section {id}, which no version defines")));
    }
    Ok((id, input.part(len)?))
}

/// The strings: how long each is, from the last to the first, and then all their text, each ending in a zero.
fn strings(mut data: Cursor<'_>) -> Result<Vec<&str>, Malformed> {
    let mut lens = data.list(Cursor::varint)?;
    lens.reverse();
    let strings = lens.into_iter().map(|len| {
        let text = data.bytes(len)?;
        let text = text.strip_suffix(&[0]).ok_or_else(|| Malformed::new("a string has no end"))?;
        std::str::from_utf8(text).map_err(|_| Malformed::new("a string in the bytecode is not UTF-8"))
    });
    strings.collect()
}

fn entry<T: Clone>(table: &[T], at: u64, what: &str) -> Result<T, Malformed> {
    let found = usize::try_from(at).ok().and_then(|at| table.get(at)).cloned();
    found.ok_or_else(|| Malformed::new(format!("the bytecode names {what} {at} of {}", table.len())))
}

struct Reader<'a> {
    version: u64,
    strings: Vec<&'a str>,
    dialects: Vec<&'a str>,
    /// Each operation's dialect and name, and whether whoever wrote it knew the operation.
    op_names: Vec<(&'a str, &'a str, bool)>,
    properties: Vec<Cursor<'a>>,
    /// Attributes made of the names in others, which may not have been read when they are.
    named: Vec<(usize, Named)>,
    module: Module,
}

#[derive(Debug)]
enum Named {
    Dict(Vec<(usize, usize)>),
    /// A symbol, and the symbols nested in it.
    Symbol(usize, Vec<usize>),
}

/// The bytes of one attribute or type.
struct Encoded<'a> {
    dialect: &'a str,
    /// Whether they are in its dialect's own encoding, not text.
    custom: bool,
    data: Cursor<'a>,
}

/// Regions still being read.
struct Open<'a> {
    /// `None` where the operation's regions are inline, in the bytes of the operation around it.
    own: Option<Cursor<'a>>,
    op: usize,
    regions_left: usize,
    /// The blocks of the current region still to come, and the operations left in this one.
    blocks: std::vec::IntoIter<BlockId>,
    block: Option<(BlockId, u64)>,
    /// Values known before this region, and where its next one goes.
    outer: usize,
    next: usize,
    isolated: bool,
}

impl<'a> Reader<'a> {
    fn string(&self, input: &mut Cursor<'a>) -> Result<&'a str, Malformed> {
        entry(&self.strings, input.varint()?, "string")
    }

    fn dialects(&mut self, mut data: Cursor<'a>) -> Result<(), Malformed> {
        self.dialects = data.list(|data| {
            let (name, versioned) = data.flagged()?;
            if versioned && section(data)?.0 != section::DIALECT_VERSION {
                return Err(Malformed::new("a dialect's version is no version section"));
            }
            entry(&self.strings, name, "string")
        })?;
        if self.version >= version::ELIDED_LOCATIONS {
            data.varint()?;
        }
        while !data.is_empty() {
            let dialect = entry(&self.dialects, data.varint()?, "dialect")?;
            for _ in 0..data.varint()? {
                let (name, known) =
                    if self.version >= version::PROPERTIES { data.flagged()? } else { (data.varint()?, true) };
                self.op_names.push((dialect, entry(&self.strings, name, "string")?, known));
            }
        }
        Ok(())
    }

    fn attrs_and_types(&mut self, mut data: Cursor<'a>, mut offsets: Cursor<'a>) -> Result<(), Malformed> {
        let (n_attrs, n_types) = (offsets.varint()?, offsets.varint()?);
        let mut encoded = Vec::new();
        while !offsets.is_empty() {
            let dialect = entry(&self.dialects, offsets.varint()?, "dialect")?;
            for _ in 0..offsets.varint()? {
                let (len, custom) = offsets.flagged()?;
                encoded.push(Encoded { dialect, custom, data: data.part(len)? });
            }
        }
        if n_attrs.checked_add(n_types) != Some(encoded.len() as u64) {
            return Err(Malformed::new("the bytecode miscounts its attributes and types"));
        }
        // Reading text adds the attributes and types inside it, which come after all that have a number.
        let types = encoded.split_off(n_attrs as usize);
        self.module.attrs = vec![Attr::Unit; encoded.len()];
        self.module.types = vec![Type::Other("unread".into()); types.len()];
        // A complex type may come before the type of its parts, so it is named once all of them are read.
        let mut complex = Vec::new();
        let mut tensor_encodings: Vec<(TypeId, usize)> = Vec::new();
        for (at, encoded) in types.into_iter().enumerate() {
            let (read, parts, encoding) = self.ty(encoded)?;
            self.module.types[at] = read;
            complex.extend(parts.map(|parts| (at, parts)));
            tensor_encodings.extend(encoding.map(|enc| (at, enc)));
        }
        for (at, parts) in complex {
            self.module.types[at] = Type::Element(format!("complex<{}>", self.element(parts)?));
        }
        // An attribute says of others only their number, so the order they are read in does not matter.
        for (at, encoded) in encoded.into_iter().enumerate() {
            let read = self.attr(at, encoded)?;
            self.module.attrs[at] = read;
        }
        for (at, enc) in tensor_encodings {
            if let Attr::Bounds(bounds) = &self.module.attrs[enc]
                && let Type::Tensor { bounds: slot, .. } = &mut self.module.types[at]
            {
                *slot = bounds.clone();
            }
        }
        // Symbols are nested in others by naming them, so those that nest none come first.
        self.named.sort_by_key(|(_, named)| matches!(named, Named::Symbol(_, nested) if !nested.is_empty()));
        for (at, named) in std::mem::take(&mut self.named) {
            self.module.attrs[at] = match named {
                Named::Dict(pairs) => {
                    let pairs = pairs.into_iter().map(|(name, val)| Ok((self.name(name)?, val)));
                    Attr::Dict(pairs.collect::<Result<_, Malformed>>()?)
                }
                Named::Symbol(root, nested) => {
                    let mut path = vec![self.name(root)?];
                    for at in nested {
                        match &self.module.attrs[at] {
                            Attr::Symbol(names) => path.extend_from_slice(names),
                            other => return Err(Malformed::new(format!("{other:?} is nested in a symbol"))),
                        }
                    }
                    Attr::Symbol(path)
                }
            };
        }
        Ok(())
    }

    /// The number of a type; that it exists is checked here, so nothing else has to.
    fn type_id(&self, input: &mut Cursor<'a>) -> Result<TypeId, Malformed> {
        let at = input.varint()?;
        entry(&self.module.types, at, "type").map(|_| at as usize)
    }

    fn attr_id(&self, input: &mut Cursor<'a>) -> Result<usize, Malformed> {
        let at = input.varint()?;
        self.known_attr(at)
    }

    fn known_attr(&self, at: u64) -> Result<usize, Malformed> {
        entry(&self.module.attrs, at, "attribute").map(|_| at as usize)
    }

    fn optional_attr(&self, input: &mut Cursor<'a>) -> Result<Option<usize>, Malformed> {
        let (at, present) = input.flagged()?;
        present.then(|| self.known_attr(at)).transpose()
    }

    /// The type that is encoded so, optional complex part type, and optional tensor encoding attr.
    fn ty(&mut self, Encoded { dialect, custom, mut data }: Encoded<'a>) -> Result<(Type, Option<TypeId>, Option<usize>), Malformed> {
        if !custom {
            let text = data.terminated()?;
            return Parser::new(text, &mut self.module)?.lone_type().map(|ty| (ty, None, None));
        }
        let code = data.varint()?;
        let extents = |data: &mut Cursor<'a>| {
            data.list(|data| Ok(u64::try_from(data.signed()?).ok()))
        };
        let ids = |data: &mut Cursor<'a>| data.list(|data| self.type_id(data));
        let mut encoding = None;
        let ty = match (dialect, code) {
            ("vhlo", 1) | ("builtin", 9) => {
                let parts = self.type_id(&mut data)?;
                return self.exhausted(&data, "a type").map(|()| (Type::Other("complex".into()), Some(parts), None));
            }
            ("vhlo", 8) | ("builtin", 2) => Type::Function { inputs: ids(&mut data)?, results: ids(&mut data)? },
            ("vhlo", 20) | ("builtin", 13) => {
                Type::Tensor { dims: extents(&mut data)?, element: self.type_id(&mut data)?, bounds: Vec::new(), encoded: false }
            }
            ("vhlo", 21) | ("builtin", 14) => {
                encoding = Some(self.attr_id(&mut data)?);
                Type::Tensor { dims: extents(&mut data)?, element: self.type_id(&mut data)?, bounds: Vec::new(), encoded: true }
            }
            ("vhlo", 23) | ("builtin", 15) => Type::Tuple(ids(&mut data)?),
            ("vhlo", 22) => Type::Other("token".into()),
            ("vhlo", 33) => Type::Other("none".into()),
            ("vhlo", code) => match vhlo::element(code) {
                Some(name) => Type::Element(name.into()),
                None => return Ok((Type::Other(format!("VHLO type {code}")), None, None)),
            },
            ("builtin", 0) => {
                let val = data.varint()?;
                let (width, sign) = (val >> 2, ["i", "si", "ui"].get(val as usize & 3));
                let sign = sign.ok_or_else(|| Malformed::new("an integer type has no such sign"))?;
                Type::Element(format!("{sign}{width}"))
            }
            ("builtin", 1) => Type::Element("index".into()),
            ("builtin", 3) => Type::Element("bf16".into()),
            ("builtin", 4) => Type::Element("f16".into()),
            ("builtin", 5) => Type::Element("f32".into()),
            ("builtin", 6) => Type::Element("f64".into()),
            ("builtin", code @ 21..=32) => Type::Element(SMALL_FLOATS[code as usize - 21].into()),
            // Others say no more than that this module cannot be run, which naming them does better.
            (dialect, code) => return Ok((Type::Other(format!("{dialect} type {code}")), None, None)),
        };
        self.exhausted(&data, "a type").map(|()| (ty, None, encoding))
    }

    fn element(&self, ty: TypeId) -> Result<&str, Malformed> {
        match &self.module.types[ty] {
            Type::Element(name) => Ok(name),
            other => Err(Malformed::new(format!("{other:?} is no element type"))),
        }
    }

    fn exhausted(&self, data: &Cursor<'a>, what: &str) -> Result<(), Malformed> {
        if data.is_empty() { Ok(()) } else { Err(Malformed::new(format!("{what} has {} bytes too many", data.len()))) }
    }

    fn attr(&mut self, at: usize, Encoded { dialect, custom, mut data }: Encoded<'a>) -> Result<Attr, Malformed> {
        if !custom {
            let text = data.terminated()?;
            return Parser::new(text, &mut self.module)?.lone_attr();
        }
        let code = data.varint()?;
        let attr = match dialect {
            "vhlo" => self.vhlo_attr(at, code, &mut data)?,
            "builtin" => self.builtin_attr(at, code, &mut data)?,
            "sdy" => self.sdy_attr(code, &mut data)?,
            _ => None,
        };
        match attr {
            Some(attr) => self.exhausted(&data, "an attribute").map(|()| attr),
            None => Ok(Attr::Other(format!("{dialect} attribute {code}"))),
        }
    }

    fn attr_ids(&self, data: &mut Cursor<'a>) -> Result<Vec<usize>, Malformed> {
        data.list(|data| self.attr_id(data))
    }

    fn pairs(&self, data: &mut Cursor<'a>) -> Result<Vec<(usize, usize)>, Malformed> {
        data.list(|data| Ok((self.attr_id(data)?, self.attr_id(data)?)))
    }

    /// Notes that attribute `at` is `named`, and stands in for it until all are read.
    fn later(&mut self, at: usize, named: Named) -> Attr {
        self.named.push((at, named));
        Attr::Unit
    }

    /// The value of an integer or the bits of a float of type `ty`.
    fn number(&self, ty: TypeId, data: &mut Cursor<'a>) -> Result<i64, Malformed> {
        let name = self.element(ty)?;
        let bits = element_bits(name).filter(|bits| *bits <= 64);
        let bits = bits.ok_or_else(|| Malformed::new(format!("a number is of type {name}")))?;
        if bits > 8 {
            return data.signed();
        }
        let byte = data.byte()?;
        let signed = name.starts_with(['i', 's']) && bits > 1;
        let unused = 8 - bits;
        Ok(if signed { i64::from((byte << unused) as i8 >> unused) } else { byte.into() })
    }

    /// The text of the attribute `at`, which names something.
    fn name(&self, at: usize) -> Result<String, Malformed> {
        match &self.module.attrs[at] {
            Attr::String(name) => Ok(name.clone()),
            other => Err(Malformed::new(format!("a name is {other:?}"))),
        }
    }

    fn vhlo_attr(&mut self, at: usize, code: u64, data: &mut Cursor<'a>) -> Result<Option<Attr>, Malformed> {
        Ok(Some(match code {
            1 => Attr::Array(self.attr_ids(data)?),
            2 => Attr::Bool(data.varint()? == 1),
            code if vhlo::is_enumeration(code) => {
                let val = data.varint()?;
                let case = vhlo::case(code, val);
                Attr::Case(case.ok_or_else(|| Malformed::new(format!("enumeration {code} has no case {val}")))?.into())
            }
            6 => {
                let pairs = self.pairs(data)?;
                self.later(at, Named::Dict(pairs))
            }
            8 | 9 => {
                let ty = self.type_id(data)?;
                let val = self.number(ty, data)?;
                if code == 8 { Attr::Float { ty, bits: val as u64 } } else { Attr::Integer { ty, value: val } }
            }
            10 => {
                let output_tuple_indices = data.list(Cursor::signed)?;
                let operand_index = data.signed()?;
                let operand_tuple_indices = data.list(Cursor::signed)?;
                Attr::OutputOperandAlias { output_tuple_indices, operand_index, operand_tuple_indices }
            }
            14 => Attr::String(self.string(data)?.into()),
            15 => {
                let ty = self.type_id(data)?;
                Attr::Dense(self.module.dense(ty, data.blob()?)?)
            }
            17 => Attr::Type(self.type_id(data)?),
            18 => {
                let raw = data.list(Cursor::signed)?;
                Attr::Bounds(raw.into_iter().map(|b| u64::try_from(b).ok()).collect())
            }
            21 => Attr::SubAxis { pre_size: data.signed()?, size: data.signed()? },
            // Structs, as the dictionaries that text has them as.
            22 => {
                let mut fields = vec![("name".into(), self.attr_id(data)?)];
                if data.varint()? != 0 {
                    fields.push(("sub_axis_info".into(), self.attr_id(data)?));
                }
                Attr::Dict(fields)
            }
            23 => Attr::Dict(vec![("mesh".into(), self.attr_id(data)?), ("axes".into(), self.attr_id(data)?)]),
            _ => return Ok(None),
        }))
    }

    fn builtin_attr(&mut self, at: usize, code: u64, data: &mut Cursor<'a>) -> Result<Option<Attr>, Malformed> {
        let somewhere = || Attr::Location { name: None, source: None, of: Vec::new(), alias: None };
        Ok(Some(match code {
            0 => Attr::Array(self.attr_ids(data)?),
            1 => {
                let pairs = self.pairs(data)?;
                self.later(at, Named::Dict(pairs))
            }
            2 => Attr::String(self.string(data)?.into()),
            3 => {
                let text = self.string(data)?.into();
                self.type_id(data)?;
                Attr::String(text)
            }
            4 | 5 => {
                let root = self.attr_id(data)?;
                let nested = if code == 5 { self.attr_ids(data)? } else { Vec::new() };
                self.later(at, Named::Symbol(root, nested))
            }
            6 => Attr::Type(self.type_id(data)?),
            7 => Attr::Unit,
            8 => {
                let ty = self.type_id(data)?;
                let value = self.number(ty, data)?;
                scalar_integer(self.element(ty)?, ty, value)?
            }
            9 => {
                let ty = self.type_id(data)?;
                Attr::Float { ty, bits: self.number(ty, data)? as u64 }
            }
            // A call's place: the callee, then the caller.
            10 => {
                let of = vec![self.attr_id(data)?, self.attr_id(data)?];
                Attr::Location { name: None, source: None, of, alias: None }
            }
            // A file, a line and a column.
            11 => {
                let (file, line) = (self.attr_id(data)?, data.varint()?);
                data.varint()?;
                Attr::Location { name: None, source: Some((file, line)), of: Vec::new(), alias: None }
            }
            12 => Attr::Location { name: None, source: None, of: self.attr_ids(data)?, alias: None },
            13 => {
                let of = self.attr_ids(data)?;
                self.attr_id(data)?;
                Attr::Location { name: None, source: None, of, alias: None }
            }
            14 => {
                let name = Some(self.attr_id(data)?);
                Attr::Location { name, source: None, of: vec![self.attr_id(data)?], alias: None }
            }
            15 => somewhere(),
            17 => {
                let element = self.type_id(data)?;
                let count = data.varint()?;
                let bytes = self.dense_array_bytes(element, count, data.blob()?)?;
                Attr::DenseArray { ty: element, bytes }
            }
            18 => {
                let ty = self.type_id(data)?;
                Attr::Dense(self.module.dense(ty, data.blob()?)?)
            }
            22 => {
                self.attr_id(data)?;
                // A file and the lines and columns of a range, as many as the first number says.
                while !data.is_empty() {
                    data.varint()?;
                }
                somewhere()
            }
            _ => return Ok(None),
        }))
    }

    /// Validates and returns little-endian bytes for `count` elements of `DenseArrayAttr` type `element`.
    fn dense_array_bytes(&self, element: TypeId, count: u64, bytes: &[u8]) -> Result<Vec<u8>, Malformed> {
        let name = self.element(element)?;
        let width = element_bits(name).map_or(0, |bits| bits.div_ceil(8) as usize);
        if width == 0 || width > 8 || Some(bytes.len() as u64) != count.checked_mul(width as u64) {
            return Err(Malformed::new(format!("{} bytes hold {count} numbers of type {name}", bytes.len())));
        }
        Ok(bytes.to_vec())
    }

    fn sdy_attr(&mut self, code: u64, data: &mut Cursor<'a>) -> Result<Option<Attr>, Malformed> {
        Ok(Some(match code {
            0 | 7 | 11 | 12 | 14 | 16 | 18 => Attr::Array(self.attr_ids(data)?),
            1 => Attr::MeshAxis { name: self.string(data)?.into(), size: data.signed()? },
            2 => Attr::Mesh { axes: self.attr_ids(data)?, device_ids: data.list(Cursor::signed)? },
            3 => Attr::SubAxis { pre_size: data.signed()?, size: data.signed()? },
            4 => Attr::Axis { name: self.string(data)?.into(), sub: self.optional_attr(data)? },
            5 => {
                let axes = self.attr_ids(data)?;
                let closed = data.byte()? != 0;
                let (priority, present) = data.flagged()?;
                Attr::Dimension { axes, closed, priority: present.then_some(priority) }
            }
            6 | 15 => Attr::Sharding {
                mesh: self.attr_id(data)?,
                dims: self.attr_ids(data)?,
                replicated: self.attr_ids(data)?,
                unreduced: if code == 15 { self.attr_ids(data)? } else { Vec::new() },
            },
            _ => return Ok(None),
        }))
    }

    /// The properties of an operation, by the names its dialect gives them.
    fn properties(&self, dialect: &str, name: &str, at: u64) -> Result<Vec<(String, usize)>, Malformed> {
        let mut data = entry(&self.properties, at, "properties")?;
        let mut found = Vec::new();
        let stored: &[(&str, bool)] = match (dialect, name) {
            ("vhlo", name) => {
                let stored = vhlo::properties(name);
                let stored = stored.ok_or_else(|| Malformed::new(format!("vhlo.{name} has unknown properties")))?;
                for name in stored {
                    found.push(((*name).into(), self.attr_id(&mut data)?));
                }
                &[]
            }
            ("builtin", "module") => &[("sym_name", true), ("sym_visibility", true)],
            ("sdy", "mesh") => &[("mesh", false), ("sym_name", false)],
            ("sdy", "sharding_constraint" | "reshard") => &[("sharding", false)],
            ("sdy", "data_flow_edge") => &[("sharding", true)],
            ("sdy", "propagation_barrier") => &[("allowed_direction", false)],
            ("sdy", "constant") => &[("value", false)],
            ("sdy", "manual_computation") => {
                &[("in_shardings", false), ("manual_axes", false), ("out_shardings", false)]
            }
            _ => return Err(Malformed::new(format!("{dialect}.{name} has unknown properties"))),
        };
        for (name, optional) in stored {
            let attr = if *optional { self.optional_attr(&mut data)? } else { Some(self.attr_id(&mut data)?) };
            found.extend(attr.map(|attr| ((*name).into(), attr)));
        }
        self.exhausted(&data, "an operation's properties").map(|()| found)
    }

    /// The named attributes of a dictionary.
    fn dictionary(&self, at: usize) -> Result<Vec<(String, usize)>, Malformed> {
        match &self.module.attrs[at] {
            Attr::Dict(pairs) => Ok(pairs.clone()),
            _ => Err(Malformed::new("an operation's attributes are no dictionary")),
        }
    }

    /// One operation inside operation `around`, without what is in its regions: how many it has, and whether they see
    /// what is around them.
    fn op(
        &mut self,
        input: &mut Cursor<'a>,
        scope: &[Option<ValueId>],
        around: usize,
    ) -> Result<(Op, usize, bool), Malformed> {
        let (dialect, name, known) = entry(&self.op_names, input.varint()?, "operation name")?;
        let mask = input.byte()?;
        let location = Some(self.attr_id(input)?);
        let mut attrs = Vec::new();
        if mask & has::ATTRS != 0 {
            attrs = self.dictionary(self.attr_id(input)?)?;
        }
        if mask & has::PROPERTIES != 0 {
            let at = input.varint()?;
            attrs.extend(if known {
                self.properties(dialect, name, at)?
            } else {
                self.dictionary(self.known_attr(at)?)?
            });
        }
        let mut results = Vec::new();
        if mask & has::RESULTS != 0 {
            results = input.list(|input| self.type_id(input))?;
        }
        let mut operands = Vec::new();
        if mask & has::OPERANDS != 0 {
            operands = input.list(|input| {
                let at = input.varint()?;
                entry(scope, at, "value")?.ok_or_else(|| Malformed::new(format!("value {at} has no definition yet")))
            })?;
        }
        if mask & has::SUCCESSORS != 0 {
            input.list(Cursor::varint)?;
            return Err(Malformed::new(format!("{dialect}.{name} branches between blocks")));
        }
        if mask & has::USE_LISTS != 0 {
            use_lists(input, results.len())?;
        }
        let (regions, isolated) = if mask & has::REGIONS != 0 { input.flagged()? } else { (0, false) };
        // Every region takes at least a byte.
        let regions = usize::try_from(regions).ok().filter(|regions| isolated || *regions <= input.len());
        let regions = regions.ok_or_else(|| Malformed::new("an operation has more regions than bytes"))?;
        let results = results.into_iter().map(|ty| self.define(ty)).collect();
        let name = match dialect {
            "vhlo" => {
                let (name, _) = vhlo::unversioned(name)
                    .ok_or_else(|| Malformed::new(format!("vhlo.{name} has no version")))?;
                let of_function = self.module.ops.get(around).is_some_and(|op| op.name == "func.func");
                match name {
                    "func" | "call" => format!("func.{name}"),
                    "return" if of_function => "func.return".into(),
                    _ => format!("stablehlo.{name}"),
                }
            }
            _ => format!("{dialect}.{name}"),
        };
        Ok((Op { name, attrs, operands, results, regions: Vec::new(), location }, regions, isolated))
    }

    fn define(&mut self, ty: TypeId) -> ValueId {
        self.module.values.push(ty);
        self.module.values.len() - 1
    }

    fn ir(&mut self, data: Cursor<'a>) -> Result<(), Malformed> {
        // The module is the content of a block that is in no operation.
        self.module.blocks.push(Block::default());
        let mut inputs = vec![data];
        let count = self.block_header(&mut inputs[0], &mut Vec::new(), &mut 0, 0)?;
        let mut scopes: Vec<Vec<Option<ValueId>>> = vec![Vec::new()];
        let mut open = vec![Open {
            own: None,
            op: usize::MAX,
            regions_left: 0,
            blocks: Vec::new().into_iter(),
            block: Some((0, count)),
            outer: 0,
            next: 0,
            isolated: false,
        }];
        while let Some(region) = open.last_mut() {
            if let Some(own) = region.own.take() {
                inputs.push(own);
            }
            let input = inputs.last_mut().ok_or_else(|| Malformed::new("the bytecode ends early"))?;
            let scope = scopes.last_mut().ok_or_else(|| Malformed::new("a region ends twice"))?;
            match &mut region.block {
                Some((block, left)) if *left > 0 => {
                    *left -= 1;
                    let around = region.op;
                    let (op, regions, isolated) = self.op(input, scope, around)?;
                    // Values that no region counts, those of the module's own block, have no number.
                    if open.len() > 1 {
                        let region = open.last_mut().ok_or_else(|| Malformed::new("a region ends twice"))?;
                        for value in &op.results {
                            let slot = scope.get_mut(region.next);
                            *slot.ok_or_else(|| Malformed::new("a region defines more values than it says"))? =
                                Some(*value);
                            region.next += 1;
                        }
                    }
                    let block = match &open.last().ok_or_else(|| Malformed::new("a region ends twice"))?.block {
                        Some((block, _)) => *block,
                        None => 0,
                    };
                    self.module.ops.push(op);
                    let op = self.module.ops.len() - 1;
                    self.module.blocks[block].ops.push(op);
                    if regions == 0 {
                        continue;
                    }
                    let own = if isolated {
                        let (id, data) = section(input)?;
                        if id != section::IR {
                            return Err(Malformed::new("a region is in a section that is not for operations"));
                        }
                        if regions > data.len() {
                            return Err(Malformed::new("an operation has more regions than bytes"));
                        }
                        scopes.push(Vec::new());
                        Some(data)
                    } else {
                        None
                    };
                    let blocks = Vec::new().into_iter();
                    open.push(Open { own, op, regions_left: regions, blocks, block: None, outer: 0, next: 0, isolated });
                }
                Some(_) => {
                    region.block = None;
                    if let Some(block) = region.blocks.next() {
                        let count = self.block_header(input, scope, &mut region.next, block)?;
                        region.block = Some((block, count));
                    } else {
                        scope.truncate(region.outer);
                    }
                }
                None if region.regions_left > 0 => {
                    region.regions_left -= 1;
                    let n_blocks = input.varint()?;
                    let mut blocks = Vec::new();
                    if n_blocks > 0 {
                        // Every value takes at least a byte where it is defined, and so does every block.
                        let n_values = input.varint()?;
                        if n_values.max(n_blocks) > input.len() as u64 {
                            return Err(Malformed::new("a region has more blocks or values than bytes"));
                        }
                        (region.outer, region.next) = (scope.len(), scope.len());
                        scope.resize(scope.len() + n_values as usize, None);
                        for _ in 0..n_blocks {
                            self.module.blocks.push(Block::default());
                            blocks.push(self.module.blocks.len() - 1);
                        }
                    }
                    self.module.ops[region.op].regions.push(blocks.clone());
                    region.blocks = blocks.into_iter();
                    if let Some(block) = region.blocks.next() {
                        let count = self.block_header(input, scope, &mut region.next, block)?;
                        region.block = Some((block, count));
                    }
                }
                None => {
                    if region.isolated {
                        scopes.pop();
                        inputs.pop();
                    }
                    open.pop();
                }
            }
        }
        self.module.top = std::mem::take(&mut self.module.blocks[0].ops);
        Ok(())
    }

    /// The arguments of `block`, which get their numbers in `scope` from `next` on; the number of its operations.
    fn block_header(
        &mut self,
        input: &mut Cursor<'a>,
        scope: &mut [Option<ValueId>],
        next: &mut usize,
        block: BlockId,
    ) -> Result<u64, Malformed> {
        let (n_ops, has_args) = input.flagged()?;
        if !has_args {
            return Ok(n_ops);
        }
        let types = input.list(|input| {
            if self.version >= version::ELIDED_LOCATIONS {
                let (ty, located) = input.flagged()?;
                if located {
                    self.attr_id(input)?;
                }
                entry(&self.module.types, ty, "type").map(|_| ty as usize)
            } else {
                let ty = self.type_id(input)?;
                self.attr_id(input).map(|_| ty)
            }
        })?;
        for ty in &types {
            let value = self.define(*ty);
            let slot = scope.get_mut(*next);
            *slot.ok_or_else(|| Malformed::new("a region defines more values than it says"))? = Some(value);
            *next += 1;
            self.module.blocks[block].args.push(value);
        }
        if self.version >= version::USE_LISTS && input.byte()? != 0 {
            use_lists(input, types.len())?;
        }
        Ok(n_ops)
    }
}

/// Skips the order in which `values` values list their uses, which means nothing.
fn use_lists(input: &mut Cursor<'_>, values: usize) -> Result<(), Malformed> {
    let count = if values > 1 { input.varint()? } else { 1 };
    for _ in 0..count {
        if values > 1 {
            input.varint()?;
        }
        let (uses, _) = input.flagged()?;
        for _ in 0..uses {
            input.varint()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// MLIR `builtin` dialect bytecode encodes `BoolAttr` as `IntegerAttr` (code 8) of type `i1`.
    /// Decoding `i1` integers as `Attr::Bool` ensures `jax.buffer_donor` and composite boolean
    /// attributes match text parsing instead of arriving as `Attr::Integer`.
    #[test]
    fn builtin_i1_integer_attr_decodes_as_bool() {
        let mut reader = Reader {
            version: version::NEWEST,
            strings: Vec::new(),
            dialects: Vec::new(),
            op_names: Vec::new(),
            properties: Vec::new(),
            named: Vec::new(),
            module: Module {
                types: vec![Type::Element("i1".into()), Type::Element("i32".into())],
                ..Module::default()
            },
        };
        // MLIR prefix-varint encodes `n` as `(n << 1) | 1` for 1-byte values:
        // type_id 0 (`i1`) -> 0x01, type_id 1 (`i32`) -> 0x03, signed 7 (zigzag 14) -> 0x1d.
        let mut data_true = Cursor::new(&[0x01u8, 1u8]);
        assert_eq!(reader.builtin_attr(0, 8, &mut data_true).unwrap(), Some(Attr::Bool(true)));
        let mut data_false = Cursor::new(&[0x01u8, 0u8]);
        assert_eq!(reader.builtin_attr(1, 8, &mut data_false).unwrap(), Some(Attr::Bool(false)));
        let mut data_invalid_i1 = Cursor::new(&[0x01u8, 2u8]);
        assert!(reader.builtin_attr(2, 8, &mut data_invalid_i1).is_err());
        let mut data_i32 = Cursor::new(&[0x03u8, 0x1du8]);
        assert_eq!(
            reader.builtin_attr(3, 8, &mut data_i32).unwrap(),
            Some(Attr::Integer { ty: 1, value: 7 })
        );
    }

    #[test]
    fn sdy_reshard_and_constant_bytecode_properties_decode() {
        let reader = Reader {
            version: version::NEWEST,
            strings: Vec::new(),
            dialects: Vec::new(),
            op_names: Vec::new(),
            // AttrId 0 -> prefix-varint 0x01, AttrId 1 -> prefix-varint 0x03.
            // Optional flagged attr: absent -> (0 << 1) | 1 = 0x01; present id 1 -> (((1 << 1) | 1) << 1) | 1 = 0x07.
            properties: vec![
                Cursor::new(&[0x01u8]),
                Cursor::new(&[0x03u8]),
                Cursor::new(&[0x01u8]),
                Cursor::new(&[0x07u8]),
            ],
            named: Vec::new(),
            module: Module {
                attrs: vec![Attr::Unit, Attr::Unit],
                ..Module::default()
            },
        };
        assert_eq!(reader.properties("sdy", "reshard", 0).unwrap(), vec![("sharding".into(), 0)]);
        assert_eq!(reader.properties("sdy", "constant", 1).unwrap(), vec![("value".into(), 1)]);
        assert_eq!(reader.properties("sdy", "data_flow_edge", 2).unwrap(), Vec::<(String, usize)>::new());
        assert_eq!(reader.properties("sdy", "data_flow_edge", 3).unwrap(), vec![("sharding".into(), 1)]);
        assert_eq!(reader.properties("sdy", "propagation_barrier", 0).unwrap(), vec![("allowed_direction".into(), 0)]);
    }
}
