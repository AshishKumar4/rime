//! A name for what a program computes: the same for two programs that differ only in what their values, functions
//! and source lines are called.

use std::collections::HashMap;

use rime_canon::framing::DigestWriter;

use crate::compile::Target;
use crate::options::Options;
use crate::program::{Composite, Gather, Literal, Op, Program, Setting, Shape, Value};

/// Writes a program down with its bodies and values numbered in the order `main` comes to them. Constants are
/// numbered by what they are, wherever and however often they are defined, and values that are others by another name
/// have the number of those.
struct Writer<'p> {
    program: &'p Program,
    out: DigestWriter,
    constants: HashMap<Value, &'p Literal>,
    literals: HashMap<(&'p Literal, &'p Shape), u64>,
    same: HashMap<Value, Value>,
    values: HashMap<Value, u64>,
    /// Bodies in that order, with how many are written.
    bodies: Vec<usize>,
}

pub(crate) fn fingerprint(program: &Program, options: &Options, target: &Target) -> [u8; 32] {
    let mut out = DigestWriter::new(b"rime.pjrt.program.v3");
    out.write_str(env!("CARGO_PKG_VERSION"));
    out.write_u32(options.replicas);
    out.write_u32(options.partitions);
    let ranks = if options.devices.is_empty() { &target.devices } else { &options.devices };
    let selected = ranks.iter().take(options.replicas.saturating_mul(options.partitions) as usize);
    out.write_u64(selected.len() as u64);
    selected.clone().for_each(|device| out.write_i64(*device));
    out.write_str(&format!("{:?} {:?}", options.inputs, options.outputs));
    out.write_bool(options.deterministic);
    if !options.argument_layouts.is_empty() || !options.result_layouts.is_empty() || options.tupled_arguments {
        out.write_str(&format!(
            "{:?} {:?} {}",
            options.argument_layouts, options.result_layouts, options.tupled_arguments
        ));
    }
    out.write_bool(target.device.is_some());
    if let Some(device) = &target.device {
        out.write_str(target.sku().as_deref().unwrap_or_default());
        // Process-local context IDs partition in-memory caches only.
        // Executable identity follows the measured rates themselves.
        if let Some(profile) = rime_facts::quote::PlanningContext::current().profile() {
            out.write_str("node-silicon");
            out.write_str(profile.sku());
            for rate in [
                profile.measured_clock_mhz(), profile.dram_scale(), profile.l2_scale(),
                profile.tensor_scale(), profile.launch_gap_seconds(),
            ] {
                out.write_u64(rate.to_bits());
            }
        }
        out.write_u16(device.sm_major);
        out.write_u16(device.sm_minor);
        out.write_str(&format!("{:?}", device.arch_suffix));
        out.write_u32(device.sm_count);
        out.write_u32(device.clock_mhz);
        out.write_u32(device.smem_per_block_optin);
        out.write_u64(device.l2_bytes);
        out.write_u16(device.driver_ptx_major);
        out.write_u16(device.driver_ptx_minor);
        for a in selected.clone() {
            for b in selected.clone() {
                out.write_bool(target.peers.contains(&(*a, *b)));
            }
        }
    }
    let main = program.main();
    out.write_u64(main.params.len() as u64);
    for param in &main.params {
        out.write_u64(param.alias.map_or(0, |result| result as u64 + 1));
        out.write_u64(u64::from(param.donor));
        out.write_str(&format!("{:?}", param.sharding));
        out.write_str(param.space.name());
    }
    out.write_str(&format!("{:?}", main.results));
    main.spaces.iter().for_each(|space| out.write_str(space.name()));
    // What exchanges are priced by.
    out.write_str(&format!("{:?}", program.links));
    if !program.dynamic_inputs.is_empty() || !program.output_dims.is_empty() {
        out.write_str(&format!("{:?} {:?}", program.dynamic_inputs, program.output_dims));
    }
    let nodes = program.bodies.iter().flat_map(|body| &body.nodes);
    let mut writer = Writer {
        program,
        out,
        constants: nodes.filter_map(|node| Some((*node.results.first()?, constant(&node.op)?))).collect(),
        literals: HashMap::new(),
        same: HashMap::new(),
        values: HashMap::new(),
        bodies: vec![main.body],
    };
    let mut next = 0;
    while let Some(body) = writer.bodies.get(next).copied() {
        writer.body(body);
        next += 1;
    }
    writer.out.finalize().0
}

const fn constant(op: &Op) -> Option<&Literal> {
    if let Op::Constant(literal) = op { Some(literal) } else { None }
}

impl Writer<'_> {
    fn numbers(&mut self, numbers: impl ExactSizeIterator<Item = u64>) {
        self.out.write_u64(numbers.len() as u64);
        numbers.for_each(|number| self.out.write_u64(number));
    }

    fn shape(&mut self, shape: &Shape) {
        self.out.write_u32(shape.element.code() as u32);
        self.numbers(shape.dims.iter().copied());
    }

    fn values(&mut self, values: &[Value]) {
        self.out.write_u64(values.len() as u64);
        for value in values {
            let value = *self.same.get(value).unwrap_or(value);
            let literal = self.constants.get(&value).copied();
            self.out.write_bool(literal.is_some());
            if let Some(literal) = literal {
                let shape = &self.program.values[value];
                let new = self.literals.len() as u64;
                let number = *self.literals.entry((literal, shape)).or_insert(new);
                self.out.write_u64(number);
                if number == new {
                    self.shape(shape);
                    self.out.write_bool(literal.splat);
                    self.out.write_bytes(&literal.bytes);
                }
                if self.program.no_fusion.contains(&value) {
                    self.out.write_str("no_fusion");
                }
                continue;
            }
            let new = self.values.len() as u64;
            let number = *self.values.entry(value).or_insert(new);
            self.out.write_u64(number);
            if number == new {
                self.shape(&self.program.values[value]);
            }
        }
    }

    /// The number of `body`, to be written after those before it.
    fn inner(&mut self, body: usize) {
        let at = self.bodies.iter().position(|known| *known == body);
        let at = at.unwrap_or_else(|| {
            self.bodies.push(body);
            self.bodies.len() - 1
        });
        self.out.write_u64(at as u64);
    }

    fn body(&mut self, body: usize) {
        let body = &self.program.bodies[body];
        self.values(&body.args);
        let nodes = || body.nodes.iter().filter(|node| !matches!(node.op, Op::Constant(_) | Op::Same));
        self.out.write_u64(nodes().count() as u64);
        for node in body.nodes.iter().filter(|node| matches!(node.op, Op::Same)) {
            for (result, operand) in node.results.iter().zip(&node.operands) {
                self.same.insert(*result, self.same.get(operand).copied().unwrap_or(*operand));
            }
        }
        for node in nodes() {
            self.values(&node.operands);
            if self.program.is_no_fusion(node) {
                self.out.write_str("no_fusion");
            }
            self.op(&node.op);
            self.values(&node.results);
        }
        self.values(&body.results);
    }

    fn op(&mut self, op: &Op) {
        let dims = |dims: &[usize]| -> Vec<u64> { dims.iter().map(|dim| *dim as u64).collect() };
        let program = self.program;
        match op {
            Op::Constant(_) => self.out.write_str("constant"),
            Op::Iota { dim } => {
                self.out.write_str("iota");
                self.out.write_u64(*dim as u64);
            }
            Op::Unary(op) => self.out.write_str(&format!("unary {op:?}")),
            Op::Binary(op) => self.out.write_str(&format!("binary {op:?}")),
            Op::Compare(op) => self.out.write_str(&format!("compare {op:?}")),
            Op::Select => self.out.write_str("select"),
            Op::Clamp => self.out.write_str("clamp"),
            Op::Fma => self.out.write_str("fma"),
            Op::Convert => self.out.write_str("convert"),
            Op::Bitcast => self.out.write_str("bitcast"),
            Op::BitcastBytes => self.out.write_str("bitcast_bytes"),
            Op::Reshape => self.out.write_str("reshape"),
            Op::DynamicSlice => self.out.write_str("dynamic slice"),
            Op::DynamicUpdateSlice => self.out.write_str("dynamic update slice"),
            Op::Same => self.out.write_str("same"),
            Op::Barrier => self.out.write_str("barrier"),
            Op::Grouped(kind) => self.out.write_str(&format!("grouped {kind:?}")),
            Op::Place(space) => self.out.write_str(&format!("place in {}", space.name())),
            Op::PartitionId => self.out.write_str("partition id"),
            Op::ReplicaId => self.out.write_str("replica id"),
            Op::DynamicDim { slot, bound } => {
                self.out.write_str("dynamic dim");
                self.out.write_u64(*slot as u64);
                self.out.write_u64(*bound);
            }
            Op::Work(field) => self.out.write_str(&format!("dynamic work {field:?}")),
            Op::After => self.out.write_str("after"),
            Op::Send { channel } | Op::Recv { channel } => {
                self.out.write_str(if matches!(op, Op::Send { .. }) { "send" } else { "recv" });
                self.out.write_u64(*channel as u64);
            }
            // What these hold has no names of values or functions in it. Those of meshes are part of what they say.
            Op::Constrain(sharding) => self.out.write_str(&format!("constrain {sharding:?}")),
            Op::PropagationBarrier { forward, backward } => {
                self.out.write_str(&format!("prop_barrier {forward} {backward}"))
            }
            Op::Exchange(exchange) => self.out.write_str(&format!("{exchange:?}")),
            Op::Manual { body, inputs, outputs, manual } => {
                self.out.write_str(&format!("manual {inputs:?} {outputs:?} {manual:?}"));
                self.inner(*body);
            }
            Op::Broadcast { dims: to } => {
                self.out.write_str("broadcast");
                self.numbers(dims(to).into_iter());
            }
            Op::Transpose { dims: from } => {
                self.out.write_str("transpose");
                self.numbers(dims(from).into_iter());
            }
            Op::Reverse { dims: over } => {
                self.out.write_str("reverse");
                self.numbers(dims(over).into_iter());
            }
            Op::Slice { start, stride } => {
                self.out.write_str("slice");
                self.numbers(start.iter().copied());
                self.numbers(stride.iter().copied());
            }
            Op::Concatenate { dim } => {
                self.out.write_str("concatenate");
                self.out.write_u64(*dim as u64);
            }
            Op::Pad { low, interior } => {
                self.out.write_str("pad");
                self.numbers(low.iter().map(|low| *low as u64));
                self.numbers(interior.iter().copied());
            }
            Op::Gather(Gather { from, starts }) => {
                let place = |dim: Option<usize>| dim.map_or(u64::MAX, |dim| dim as u64);
                self.out.write_str("gather");
                let parts = from.iter().flat_map(|along| [place(along.start), place(along.at), along.size]);
                self.numbers(parts.collect::<Vec<_>>().into_iter());
                self.numbers(starts.iter().map(|dim| place(*dim)));
            }
            Op::Order(op) => self.out.write_str(&format!("order {op:?}")),
            // It has no names of values in it either.
            Op::Scatter(scatter) => self.out.write_str(&format!("{scatter:?}")),
            Op::Sort { dim, body } => {
                self.out.write_str("sort");
                self.out.write_u64(*dim as u64);
                self.inner(*body);
            }
            Op::Merge { body, pass } => {
                self.out.write_str("merge");
                self.numbers([pass.from, pass.to, pass.keep].into_iter());
                self.inner(*body);
            }
            Op::Dot(dot) => {
                self.out.write_str(if dot.tf32 { "dot tf32" } else { "dot" });
                self.out.write_str(dot.accumulator.map_or("", |ty| ty.name()));
                for pairs in [&dot.batch, &dot.contract] {
                    let flat: Vec<u64> = pairs.iter().flat_map(|(a, b)| [*a as u64, *b as u64]).collect();
                    self.numbers(flat.into_iter());
                }
            }
            Op::Reduce { dims: over, body } => {
                self.out.write_str("reduce");
                self.numbers(dims(over).into_iter());
                self.inner(*body);
            }
            Op::While { condition, body } => {
                self.out.write_str("while");
                self.inner(*condition);
                self.inner(*body);
            }
            Op::Case { bodies } => {
                self.out.write_str("case");
                self.out.write_u64(bodies.len() as u64);
                bodies.iter().for_each(|body| self.inner(*body));
            }
            Op::Call { function } => {
                self.out.write_str("call");
                self.inner(program.functions[*function].body);
            }
            Op::Composite(Composite { name, version, attrs, function }) => {
                self.out.write_str("composite");
                self.out.write_str(name);
                self.out.write_u32(*version);
                self.out.write_u64(attrs.len() as u64);
                for (name, setting) in attrs {
                    self.out.write_str(name);
                    self.setting(setting);
                }
                self.inner(program.functions[*function].body);
            }
            Op::CustomCall(call) => {
                self.out.write_str("custom_call");
                self.out.write_str(&call.target);
                self.out.write_u32(call.api_version);
                self.out.write_bool(call.has_side_effect);
                self.custom_config(&call.config);
                self.out.write_u64(call.aliases.len() as u64);
                for &(r, o) in &call.aliases {
                    self.out.write_u64(r as u64);
                    self.out.write_u64(o as u64);
                }
                if !call.operand_logical_dims.is_empty() || !call.result_logical_dims.is_empty() {
                    self.out.write_str(&format!("{:?} {:?}", call.operand_logical_dims, call.result_logical_dims));
                }
            }
            Op::Region(region) => self.out.write_str(&format!("{region:?}")),
            Op::Unknown(name) => {
                self.out.write_str("unknown");
                self.out.write_str(name);
            }
        }
    }

    fn custom_config(&mut self, config: &crate::program::CustomConfig) {
        match config {
            crate::program::CustomConfig::Opaque(bytes) => {
                self.out.write_u8(0);
                self.out.write_bytes(bytes);
            }
            crate::program::CustomConfig::Attrs(attrs) => {
                self.out.write_u8(1);
                self.out.write_u64(attrs.len() as u64);
                for (name, val) in attrs {
                    self.out.write_str(name);
                    self.ffi_attr(val);
                }
            }
        }
    }

    fn ffi_attr(&mut self, attr: &crate::program::FfiAttr) {
        match attr {
            crate::program::FfiAttr::Scalar { element, bytes } => {
                self.out.write_u8(0);
                self.out.write_i64(i64::from(element.code()));
                self.out.write_bytes(bytes);
            }
            crate::program::FfiAttr::Array { element, count, bytes } => {
                self.out.write_u8(1);
                self.out.write_i64(i64::from(element.code()));
                self.out.write_u64(*count as u64);
                self.out.write_bytes(bytes);
            }
            crate::program::FfiAttr::String(val) => {
                self.out.write_u8(2);
                self.out.write_str(val);
            }
            crate::program::FfiAttr::Dict(entries) => {
                self.out.write_u8(3);
                self.out.write_u64(entries.len() as u64);
                for (name, val) in entries {
                    self.out.write_str(name);
                    self.ffi_attr(val);
                }
            }
        }
    }

    fn setting(&mut self, setting: &Setting) {
        match setting {
            Setting::Bool(val) => {
                self.out.write_u8(0);
                self.out.write_bool(*val);
            }
            Setting::Integer(val) => {
                self.out.write_u8(1);
                self.out.write_i64(*val);
            }
            Setting::Float(val) => {
                self.out.write_u8(2);
                self.out.write_u64(val.to_bits());
            }
            Setting::Text(val) => {
                self.out.write_u8(3);
                self.out.write_str(val);
            }
            Setting::Integers(vals) => {
                self.out.write_u8(4);
                self.numbers(vals.iter().map(|val| *val as u64));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    fn of(code: &[u8]) -> [u8; 32] {
        fingerprint(&Program::read(code).expect("a program"), &Options::default(), &Target::default())
    }

    #[test]
    fn names_and_forms_do_not_matter_and_everything_else_does() {
        let mut seen = std::collections::BTreeSet::new();
        // What is not supported has no meaning to be the same.
        for name in fixtures::NAMES.iter().filter(|name| **name != "manual") {
            let text = of(&fixtures::read(&format!("{name}.generic.mlir")));
            let bytecode = of(&fixtures::read(&format!("{name}.1.27.3.mixed.mlirbc")));
            assert_eq!(text, bytecode, "{name}");
            assert!(seen.insert(text), "{name}");
        }
        let text = String::from_utf8(fixtures::read("mlp.generic.mlir")).expect("text");
        let renamed = text.replace("%arg0", "%weights").replace("jit_mlp", "other");
        assert_ne!(renamed, text);
        assert_eq!(of(renamed.as_bytes()), of(text.as_bytes()));
        assert_ne!(of(text.replace("stablehlo.tanh", "stablehlo.sine").as_bytes()), of(text.as_bytes()));
        assert_ne!(of(text.replace("8xf32", "9xf32").replace("8x2x", "9x2x").as_bytes()), of(text.as_bytes()));
    }
}
