//! Reads MLIR modules, from bytecode or from text in the generic form, into one tree of operations.
//!
//! Neither reader knows what an operation means: [`crate::program`] gives it one. Both keep operations,
//! blocks, types and attributes in flat lists that refer to each other by number, and neither calls itself
//! for what is nested, so no input can exhaust the stack.

mod bytecode;
mod cursor;
mod text;
mod vhlo;

use std::fmt;

pub(crate) use text::parse_attr;

/// Reads a module in either form.
pub(crate) fn module(code: &[u8]) -> Result<Module, Malformed> {
    if code.starts_with(bytecode::MAGIC) {
        return bytecode::read(code);
    }
    let text = std::str::from_utf8(code)
        .map_err(|_| Malformed::new("the module is neither MLIR bytecode nor UTF-8 text"))?;
    text::read(text)
}

/// Why a module could not be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Malformed(String);

impl Malformed {
    pub(crate) fn new(what: impl Into<String>) -> Self {
        Self(what.into())
    }
}

impl fmt::Display for Malformed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Malformed {}

pub(crate) type TypeId = usize;
pub(crate) type AttrId = usize;
pub(crate) type ValueId = usize;
pub(crate) type OpId = usize;
pub(crate) type BlockId = usize;

/// Named attributes on an operation, a dictionary or a tensor.
pub(crate) fn field(fields: &[(String, AttrId)], name: &str) -> Option<AttrId> {
    fields.iter().find(|(key, _)| key == name).map(|(_, id)| *id)
}

#[derive(Debug, Default)]
pub(crate) struct Module {
    pub(crate) types: Vec<Type>,
    pub(crate) attrs: Vec<Attr>,
    pub(crate) ops: Vec<Op>,
    pub(crate) blocks: Vec<Block>,
    /// The type of each value.
    pub(crate) values: Vec<TypeId>,
    /// The operations that are in no other.
    pub(crate) top: Vec<OpId>,
}

#[derive(Debug, Default)]
pub(crate) struct Block {
    pub(crate) args: Vec<ValueId>,
    pub(crate) ops: Vec<OpId>,
}

#[derive(Debug)]
pub(crate) struct Op {
    /// With its dialect, and without a VHLO version: `stablehlo.add`, `func.func`.
    pub(crate) name: String,
    /// Properties and discardable attributes alike. A StableHLO attribute that is a struct of others, as
    /// `dot_dimension_numbers` is, is given as those others.
    pub(crate) attrs: Vec<(String, AttrId)>,
    pub(crate) operands: Vec<ValueId>,
    pub(crate) results: Vec<ValueId>,
    pub(crate) regions: Vec<Vec<BlockId>>,
    /// Where it came from, a [`Attr::Location`], where the module says.
    pub(crate) location: Option<AttrId>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Type {
    /// A scalar or element type, by its MLIR name: `f32`, `i1`, `ui8`, `complex<f32>`.
    Element(String),
    Tensor {
        /// `None` where the extent is dynamic.
        dims: Vec<Option<u64>>,
        element: TypeId,
        /// Optional per-axis upper bounds for bounded-dynamic dimensions (`#stablehlo.bounds<...>` /
        /// `#vhlo.type_extensions_v1<bounds = [...]>`): `Some(bound)` for a bounded dynamic axis,
        /// `None` for a static axis; empty when no bounds encoding is attached.
        bounds: Vec<Option<u64>>,
        /// Whether it carries a tensor encoding attribute.
        encoded: bool,
    },
    Function { inputs: Vec<TypeId>, results: Vec<TypeId> },
    Tuple(Vec<TypeId>),
    /// Anything else, by its name.
    Other(String),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Attr {
    Unit,
    Bool(bool),
    Integer { ty: TypeId, value: i64 },
    /// The bits of a float of type `ty`.
    Float { ty: TypeId, bits: u64 },
    String(String),
    /// A symbol, and those nested in it.
    Symbol(Vec<String>),
    /// A case of an enumeration, as StableHLO spells it.
    Case(String),
    Type(TypeId),
    Array(Vec<AttrId>),
    Dict(Vec<(String, AttrId)>),
    /// `array<T: ...>` dense typed array with element type `ty` and little-endian element bytes.
    DenseArray { ty: TypeId, bytes: Vec<u8> },
    /// `#stablehlo.output_operand_alias<output_tuple_indices = [...], operand_index = N, operand_tuple_indices = [...]>`
    OutputOperandAlias {
        output_tuple_indices: Vec<i64>,
        operand_index: i64,
        operand_tuple_indices: Vec<i64>,
    },
    Dense(Dense),
    Mesh { axes: Vec<AttrId>, device_ids: Vec<i64> },
    MeshAxis { name: String, size: i64 },
    SubAxis { pre_size: i64, size: i64 },
    Axis { name: String, sub: Option<AttrId> },
    Dimension { axes: Vec<AttrId>, closed: bool, priority: Option<u64> },
    Sharding { mesh: AttrId, dims: Vec<AttrId>, replicated: Vec<AttrId>, unreduced: Vec<AttrId> },
    /// Where something came from: the name it was given, the file and line of its source, the places it is of (a
    /// call's callee, then its caller; the parts of a fused one), or, in text, the alias of one.
    Location { name: Option<AttrId>, source: Option<(AttrId, u64)>, of: Vec<AttrId>, alias: Option<String> },
    /// `#stablehlo.bounds<...>` / `#stablehlo.type_extensions<bounds = [...]>` / `#vhlo.type_extensions_v1`.
    Bounds(Vec<Option<u64>>),
    /// Anything else, by its name.
    Other(String),
}

/// Constant elements, little endian and in row-major order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Dense {
    pub(crate) ty: TypeId,
    /// One element where all are the same, or all of them. Elements narrower than a byte take one each.
    pub(crate) bytes: Vec<u8>,
    pub(crate) splat: bool,
}

/// The size in bits of an element type, by its MLIR name; `None` where that is no number type.
pub(crate) fn element_bits(name: &str) -> Option<u32> {
    if let Some(part) = name.strip_prefix("complex<").and_then(|rest| rest.strip_suffix('>')) {
        return matches!(part, "f32" | "f64").then(|| element_bits(part).map(|bits| 2 * bits))?;
    }
    if name == "index" {
        return Some(64);
    }
    let digits = name.trim_start_matches(|c: char| c.is_ascii_lowercase());
    let kind = &name[..name.len() - digits.len()];
    // `f8E4M3FN` is 8 bits wide.
    let width: String = digits.chars().take_while(char::is_ascii_digit).collect();
    let bits: u32 = width.parse().ok()?;
    match kind {
        "i" | "si" | "ui" => (1..=64).contains(&bits).then_some(bits),
        "f" => matches!(bits, 4 | 6 | 8 | 16 | 32 | 64).then_some(bits),
        "bf" => (bits == 16).then_some(bits),
        _ => (name == "tf32").then_some(32),
    }
}

impl Module {
    /// The name that the location `at` gives where it was made, as JAX writes its name stack: its own, or the first that
    /// a place it is of gives, a call's callee before its caller.
    pub(crate) fn location_name(&self, at: AttrId) -> Option<&str> {
        self.located(at, |attr| match attr {
            Attr::Location { name: Some(name), .. } => match &self.attrs[*name] {
                Attr::String(name) => Some(name.as_str()),
                _ => None,
            },
            _ => None,
        })
    }

    /// The file and line of the source that the location `at` names, the first that a place it is of names.
    pub(crate) fn location_source(&self, at: AttrId) -> Option<(&str, u64)> {
        self.located(at, |attr| match attr {
            Attr::Location { source: Some((file, line)), .. } => match &self.attrs[*file] {
                Attr::String(file) => Some((file.as_str(), *line)),
                _ => None,
            },
            _ => None,
        })
    }

    /// What `found` finds of the location `at`, or of the first place it is of where it finds anything.
    fn located<'m, T>(&'m self, at: AttrId, found: impl Fn(&'m Attr) -> Option<T>) -> Option<T> {
        let mut open = vec![at];
        // A location is of others, never of itself: but for a malformed module, each is looked at once.
        let mut seen = vec![false; self.attrs.len()];
        while let Some(at) = open.pop() {
            if std::mem::replace(seen.get_mut(at)?, true) {
                continue;
            }
            let attr = &self.attrs[at];
            if let Some(found) = found(attr) {
                return Some(found);
            }
            if let Attr::Location { of, .. } = attr {
                open.extend(of.iter().rev());
            }
        }
        None
    }

    /// Unpacks what a dense attribute stores of elements of type `ty`: one bit each for `i1`, in either of the
    /// two ways that was ever written, and bytes for everything else.
    fn dense(&self, ty: TypeId, stored: &[u8]) -> Result<Dense, Malformed> {
        let Type::Tensor { dims, element, .. } = &self.types[ty] else {
            return Err(Malformed::new("constant elements are not of a tensor type"));
        };
        let Type::Element(name) = &self.types[*element] else {
            return Err(Malformed::new("constant elements are not numbers"));
        };
        let count = dims.iter().try_fold(1u64, |n, dim| n.checked_mul((*dim)?));
        let count = count.ok_or_else(|| Malformed::new("constant elements have no fixed number"))?;
        let bits = element_bits(name)
            .ok_or_else(|| Malformed::new(format!("constant elements are of type {name}")))?;
        let width = u64::from(bits.div_ceil(8));
        let len = stored.len() as u64;
        if name == "i1" && count > 0 {
            if stored == [0xff] {
                return Ok(Dense { ty, bytes: vec![1], splat: true });
            }
            if len == count.div_ceil(8) && len != count {
                let bits = (0..count as usize).map(|i| stored[i / 8] >> (i % 8) & 1).collect();
                return Ok(Dense { ty, bytes: bits, splat: false });
            }
        }
        if Some(len) == count.checked_mul(width) {
            Ok(Dense { ty, bytes: stored.to_vec(), splat: false })
        } else if len == width && count > 0 {
            Ok(Dense { ty, bytes: stored.to_vec(), splat: true })
        } else {
            Err(Malformed::new(format!("{len} bytes hold {count} constant elements of type {name}")))
        }
    }
}

/// Normalizes a scalar integer attribute: in MLIR `builtin` IR and bytecode, `BoolAttr` is an
/// `IntegerAttr` of type `i1`, so valid `i1` values (`0` or `1`) decode as `Attr::Bool` while
/// out-of-range bits are rejected as malformed.
pub(super) fn scalar_integer(element: &str, ty: TypeId, value: i64) -> Result<Attr, Malformed> {
    if element == "i1" {
        match value {
            0 => Ok(Attr::Bool(false)),
            1 => Ok(Attr::Bool(true)),
            _ => Err(Malformed::new(format!("i1 attribute value {value} is not 0 or 1"))),
        }
    } else {
        Ok(Attr::Integer { ty, value })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn element_types_have_their_size() {
        let sizes = [
            ("i1", 1), ("i8", 8), ("ui4", 4), ("si64", 64), ("bf16", 16), ("f16", 16), ("f64", 64), ("tf32", 32),
            ("f8E4M3B11FNUZ", 8), ("f6E2M3FN", 6), ("complex<f32>", 64), ("complex<f64>", 128),
        ];
        for (name, bits) in sizes {
            assert_eq!(element_bits(name), Some(bits), "{name}");
        }
        for name in ["", "i", "i0", "i65", "f", "f12", "none", "complex<i32>", "complex<complex<f32>>", "bf32"] {
            assert_eq!(element_bits(name), None, "{name}");
        }
    }

    /// Modules that JAX exported, in every form it can write them, say the same.
    #[test]
    fn every_form_of_a_module_reads_the_same() {
        for name in crate::fixtures::NAMES {
            let text = module(&crate::fixtures::read(&format!("{name}.generic.mlir"))).expect(name);
            let shape = |module: &Module| -> Vec<(String, usize, usize, Vec<usize>)> {
                // Writing bytecode leaves one of several equal constants.
                let left_out = ["builtin.unrealized_conversion_cast", "stablehlo.constant"];
                let shown = module.ops.iter().filter(|op| !left_out.contains(&op.name.as_str()));
                let mut ops: Vec<_> = shown
                    .map(|op| {
                        let blocks = op.regions.iter().map(Vec::len).collect();
                        (op.name.clone(), op.operands.len(), op.results.len(), blocks)
                    })
                    .collect();
                ops.sort();
                ops
            };
            for version in ["1.27.3", "1.13.0", "1.9.0"] {
                let file = format!("{name}.{version}.mixed.mlirbc");
                let bytecode = module(&crate::fixtures::read(&file)).expect(&file);
                assert_eq!(shape(&bytecode), shape(&text), "{file}");
            }
        }
    }

    /// Whatever is done to a module, reading it ends in a module or an error.
    #[test]
    fn damaged_modules_never_panic() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let files: Vec<String> = crate::fixtures::NAMES
            .iter()
            .flat_map(|name| [format!("{name}.1.27.3.mixed.mlirbc"), format!("{name}.generic.mlir")])
            .collect();
        let next = AtomicUsize::new(0);
        let workers = std::thread::available_parallelism().map_or(1, std::num::NonZero::get).min(files.len());
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let files = &files;
                    let next = &next;
                    scope.spawn(move || {
                        while let Some(file) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                            let whole = crate::fixtures::read(file);
                            for end in 0..whole.len() {
                                let _ = module(&whole[..end]);
                            }
                            for at in 0..whole.len() {
                                for change in [0x00, 0x01, 0x7f, 0x80, 0xff] {
                                    let mut damaged = whole.clone();
                                    damaged[at] ^= change;
                                    let _ = module(&damaged);
                                    damaged[at] = change;
                                    let _ = module(&damaged);
                                }
                            }
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().expect("damaged_modules_never_panic worker panicked");
            }
        });
    }

    /// Scalar `i1` attributes (`1 : i1`, `0 : i1`) normalize through `scalar_integer` identically
    /// in text and bytecode so `jax.buffer_donor = 1 : i1` and composite boolean attributes parse
    /// as booleans while out-of-range `i1` values (`2 : i1`) are rejected.
    #[test]
    fn scalar_i1_attrs_drive_donor_and_composite_bools_and_reject_invalid_bits() {
        let mlir = r#"
"builtin.module"() <{sym_name = "jit_i1_bool"}> ({
  "func.func"() <{arg_attrs = [{jax.buffer_donor = 1 : i1}, {jax.buffer_donor = 0 : i1}], function_type = (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>, sym_name = "main", sym_visibility = "public"}> ({
  ^bb0(%a: tensor<4xf32>, %b: tensor<4xf32>):
    %y = "stablehlo.composite"(%a, %b) <{composite_attributes = {accurate = 1 : i1, flag = 0 : i1}, decomposition = @comp, name = "rime.test_i1", version = 1 : i32}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%y) : (tensor<4xf32>) -> ()
  }) : () -> ()
  "func.func"() <{function_type = (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>, sym_name = "comp", sym_visibility = "private"}> ({
  ^bb0(%a: tensor<4xf32>, %b: tensor<4xf32>):
    %y = "stablehlo.add"(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    "func.return"(%y) : (tensor<4xf32>) -> ()
  }) : () -> ()
}) {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} : () -> ()
"#;
        let program = crate::program::Program::read(mlir.as_bytes()).expect("i1 bool attrs parse");
        assert!(program.main().params[0].donor, "jax.buffer_donor = 1 : i1 must enable donor");
        assert!(!program.main().params[1].donor, "jax.buffer_donor = 0 : i1 must not enable donor");
        let comp = program.bodies[program.main().body]
            .nodes
            .iter()
            .find_map(|n| match &n.op {
                crate::program::Op::Composite(c) => Some(c),
                _ => None,
            })
            .expect("composite node");
        assert!(comp.attrs.contains(&("accurate".to_owned(), crate::program::Setting::Bool(true))));
        assert!(comp.attrs.contains(&("flag".to_owned(), crate::program::Setting::Bool(false))));

        let bad = mlir.replace("jax.buffer_donor = 1 : i1", "jax.buffer_donor = 2 : i1");
        assert!(crate::program::Program::read(bad.as_bytes()).is_err(), "2 : i1 must be rejected");
    }
}
