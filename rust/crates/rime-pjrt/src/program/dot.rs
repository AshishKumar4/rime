//! StableHLO dot_general, including v3's additional operands. Scale
//! blocks belong to the stored shape. Only contracting dimensions
//! see the shape after structured sparsity is expanded.

use super::{Attr, AttrId, Builder, Class, Element, Error, Maker, Node, Op, OpId, Shape, Type, Value, invalid};
use crate::composed::dot::{Arithmetic, Block, Operand, Rounded, Scaling, Sparse};

type Fields<'a> = &'a [(String, AttrId)];

fn field(fields: Fields<'_>, name: &str) -> Option<AttrId> {
    fields.iter().find(|(key, _)| key == name).map(|(_, value)| *value)
}

/// A reference in either configuration consumes exactly one additional
/// operand position. Two positions can name the same SSA value.
struct Extra<'a> {
    builder: &'a Builder,
    op: OpId,
    remaining: Vec<Option<Value>>,
}

impl<'a> Extra<'a> {
    fn entries(&self, name: &str) -> Result<[Option<Fields<'a>>; 2], Error> {
        let Some(attr) = self.builder.attr(self.op, name) else { return Ok([None; 2]) };
        let fields = match &self.builder.module.attrs[attr] {
            Attr::Type(ty) if matches!(&self.builder.module.types[*ty], Type::Other(t) if t == "none") => return Ok([None; 2]),
            Attr::Dict(fields) if !fields.is_empty() => fields,
            _ => return self.builder.unfit(self.op, name),
        };
        let mut entries = [None; 2];
        for (key, id) in fields {
            let slot = match key.as_str() {
                "lhs" => 0,
                "rhs" => 1,
                _ => return self.builder.unfit(self.op, name),
            };
            let Attr::Dict(part) = &self.builder.module.attrs[*id] else { return self.builder.unfit(self.op, name) };
            if entries[slot].replace(part.as_slice()).is_some() {
                return self.builder.unfit(self.op, name);
            }
        }
        Ok(entries)
    }

    fn integer(&self, fields: Fields<'_>, name: &str) -> Result<u64, Error> {
        match field(fields, name).map(|id| &self.builder.module.attrs[id]) {
            Some(Attr::Integer { value, .. }) if *value >= 0 => Ok(*value as u64),
            _ => self.builder.unfit(self.op, name),
        }
    }

    fn claim(&mut self, fields: Fields<'_>, name: &str) -> Result<Value, Error> {
        let at = self.integer(fields, name)? as usize;
        at.checked_sub(2).and_then(|at| self.remaining.get_mut(at)).and_then(Option::take)
            .ok_or_else(|| Error::invalid(format!("dot_general {name} must name a distinct extra operand, got {at}")))
    }

    fn scaling(&mut self, fields: Fields<'_>, stored: &Shape) -> Result<Scaling, Error> {
        let scale = self.claim(fields, "scale_idx")?;
        let zero = field(fields, "zero_idx").map(|_| self.claim(fields, "zero_idx")).transpose()?;
        let shapes = &self.builder.values;
        let dims = &shapes[scale].dims;
        if dims.len() != stored.dims.len() || zero.is_some_and(|z| shapes[z].dims != *dims) {
            return self.builder.unfit(self.op, "scale and zero point shapes");
        }
        let list = |name| {
            let Some(id) = field(fields, name) else { return Ok(Vec::new()) };
            let items = self.builder.listed(id).filter(|v| v.is_empty() || v.len() == dims.len());
            items.map_or_else(|| self.builder.unfit(self.op, name), Ok)
        };
        let (sizes, strides, steps) = (list("block_sizes")?, list("strides")?, list("steps")?);
        if strides.len() != steps.len() {
            return self.builder.unfit(self.op, "block scaling strides and steps");
        }
        let mut blocks = Vec::with_capacity(dims.len());
        for (dim, (&elements, &factors)) in stored.dims.iter().zip(dims).enumerate() {
            let size = match sizes.get(dim) {
                Some(&n) if n > 0 && elements.div_ceil(n as u64) <= factors => n as u64,
                None if elements == 0 => 1,
                None if factors > 0 && elements.is_multiple_of(factors) => elements / factors,
                _ => return self.builder.unfit(self.op, "block scaling shape"),
            };
            let stride = strides.get(dim).copied().unwrap_or(1);
            let (lanes, step) = if stride > 1 {
                let step = steps[dim];
                if step <= 0 || stride % step != 0 || !size.is_multiple_of(step as u64) {
                    return self.builder.unfit(self.op, "block scaling step");
                }
                (stride as u64 / step as u64, step as u64)
            } else {
                (1, size)
            };
            let count = elements.div_ceil(size);
            // A strided block fills complete superblocks, including
            // when stride == step. Avoid multiplying sizes from the IR.
            if stride > 1 && (!elements.is_multiple_of(size) || !count.is_multiple_of(lanes)) {
                return self.builder.unfit(self.op, "block scaling stride");
            }
            blocks.push(Block { count, lanes, size, step });
        }
        // The spec defines scaling before DotAlgorithm rounding, without
        // a storage round trip. Evaluate it in at least f32, retaining f64.
        let types = [Some(stored.element), Some(shapes[scale].element), zero.map(|z| shapes[z].element)];
        let mut element = Element::F32;
        for ty in types.into_iter().flatten() {
            if ty == Element::F64 {
                element = ty;
            } else if !(ty.is_number() || ty == Element::F8E8M0FNU) || matches!(ty.class(), Class::Pred | Class::Complex) {
                return self.builder.unfit(self.op, "block scaling type");
            }
        }
        Ok(Scaling { scale, zero, blocks, element })
    }

    fn sparse(&mut self, fields: Fields<'_>, stored: &Shape, contracting: &str) -> Result<Sparse, Error> {
        let positions = self.claim(fields, "idx")?;
        let dim = self.integer(fields, "dimension")? as usize;
        let width = self.integer(fields, "block_size")?;
        let stride = self.integer(fields, "stride")?;
        let axes = self.builder.dims(self.op, contracting, stored.dims.len())?;
        if self.integer(fields, "num_non_zero")? != 1 || width <= 1 || stride == 0 || !axes.contains(&dim)
            || !stored.dims[dim].is_multiple_of(stride) || stored.dims[dim].checked_mul(width).is_none()
        {
            return self.builder.unfit(self.op, "structured sparsity");
        }
        let metadata = &self.builder.values[positions];
        if !metadata.element.is_integer() || metadata.dims != stored.dims {
            return self.builder.unfit(self.op, "sparsity indices");
        }
        Ok(Sparse { positions, dim, width, stride })
    }
}

impl Builder {
    pub(super) fn dot_general(&mut self, op: OpId, inputs: &[Value], result: Value) -> Result<Vec<Node>, Error> {
        let mut extra = Extra { builder: self, op, remaining: inputs[2..].iter().copied().map(Some).collect() };
        let scaling = extra.entries("block_scaling_config")?;
        let sparse = extra.entries("sparsity_config")?;
        let mut sides = [Operand::default(), Operand::default()];
        for (side, contracting) in ["lhs_contracting_dimensions", "rhs_contracting_dimensions"].into_iter().enumerate() {
            let stored = &self.values[inputs[side]];
            sides[side].scaling = scaling[side].map(|fields| extra.scaling(fields, stored)).transpose()?;
            sides[side].sparse = sparse[side].map(|fields| extra.sparse(fields, stored, contracting)).transpose()?;
        }
        if extra.remaining.iter().any(Option::is_some) {
            return self.unfit(op, "unreferenced extra operands");
        }
        let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes: Vec::new() };
        let scaling = sides.iter().filter_map(|s| s.scaling.as_ref().map(|s| s.element))
            .max_by_key(|ty| ty.width());
        let operands = [0, 1].map(|i| maker.effective(inputs[i], &sides[i], scaling));
        let mut nodes = maker.nodes;
        let [a, b] = operands.map(|v| &self.values[v]);
        let to = &self.values[result];
        let Some(mut dot) = self.product(op, a, b, to)? else {
            return invalid("stablehlo.dot_general does not make its result of its effective operands");
        };
        if [a, b, to].iter().any(|shape| !shape.element.is_number()) {
            return self.unfit(op, "dot element type");
        }
        let arithmetic = if let Some(arithmetic) = self.arithmetic(op)? {
            dot.tf32 = arithmetic.rounded == [Rounded::Tf32; 2];
            dot.accumulator = Some(arithmetic.sum);
            arithmetic
        } else if a.element == b.element && to.element.holds(a.element) {
            nodes.push(Node { op: Op::Dot(dot), operands: operands.to_vec(), results: vec![result], captures: Vec::new() });
            return Ok(nodes);
        } else {
            let sum = [to.element, a.element, b.element, Element::F32, Element::F64]
                .into_iter().find(|sum| sum.holds(a.element) && sum.holds(b.element));
            let Some(sum) = sum else { return self.unfit(op, "dot without a common accumulator") };
            Arithmetic { rounded: [Rounded::To(sum); 2], sum, components: [1; 2], products: 1 }
        };
        let mut maker = Maker { values: &mut self.values, bodies: &mut self.bodies, nodes };
        maker.product(&dot, operands, &arithmetic, result);
        Ok(maker.nodes)
    }

    /// What `op` says of how to round the operands of a product and sum their products (StableHLO's `DotAlgorithm`,
    /// whose fields VHLO gives one by one and text as an `algorithm` of them); `None` where it says nothing.
    fn arithmetic(&self, op: OpId) -> Result<Option<Arithmetic>, Error> {
        let fields = match self.attr(op, "algorithm").map(|attr| &self.module.attrs[attr]) {
            Some(Attr::Dict(fields)) => fields,
            Some(_) => return self.unfit(op, "algorithm"),
            None => &self.module.ops[op].attrs,
        };
        let field = |name: &str| field(fields, name).map(|id| &self.module.attrs[id]);
        // VHLO has a type that is none where nothing is said.
        let element = |name: &str| match field(name) {
            Some(Attr::Type(ty)) => match &self.module.types[*ty] {
                Type::Element(element) => Ok(Some(element.as_str())),
                Type::Other(name) if name == "none" => Ok(None),
                _ => self.unfit(op, name),
            },
            None => Ok(None),
            Some(_) => self.unfit(op, name),
        };
        let Some(sum) = element("accumulation_type")? else {
            if self.attr(op, "algorithm").is_some() || element("lhs_precision_type")?.is_some()
                || element("rhs_precision_type")?.is_some()
            {
                return self.unfit(op, "incomplete dot algorithm");
            }
            return Ok(None);
        };
        if let Some(precision) = self.attr(op, "precision_config") {
            let default = |id: &AttrId| {
                matches!(&self.module.attrs[*id], Attr::Case(level) | Attr::String(level) if level == "DEFAULT")
            };
            if !matches!(&self.module.attrs[precision], Attr::Array(levels) if levels.iter().all(default)) {
                return self.unfit(op, "non-default precision with a dot algorithm");
            }
        }
        let float = |name| Element::from_name(name).filter(|ty| ty.class() == Class::Float && ty.is_number());
        let rounded = |name: &str| match element(name)? {
            Some("tf32") => Ok(Rounded::Tf32),
            Some(element) => float(element).map_or_else(|| self.unfit(op, name), |element| Ok(Rounded::To(element))),
            None => self.unfit(op, name),
        };
        let count = |name: &str| match field(name) {
            Some(Attr::Integer { value, .. }) => u32::try_from(*value).ok().filter(|count| *count > 0).map_or_else(|| self.unfit(op, name), Ok),
            _ => self.unfit(op, name),
        };
        let Some(sum) = float(sum) else {
            return self.unfit(op, "accumulation_type");
        };
        let mut components = [count("lhs_component_count")?, count("rhs_component_count")?];
        let products = count("num_primitive_operations")?;
        // XLA presets encode only the operation count (both component
        // counts are one). Explicit StableHLO decompositions need not
        // be square, e.g. a two-part left times a one-part right.
        if components == [1; 2] {
            let root = products.isqrt();
            components = [root + u32::from(root * root != products); 2];
        } else if u64::from(products) > u64::from(components[0]) * u64::from(components[1]) {
            return self.unfit(op, "dot product count exceeds the component grid");
        }
        let rounded = [rounded("lhs_precision_type")?, rounded("rhs_precision_type")?];
        Ok(Some(Arithmetic { rounded, sum, components, products }))
    }
}

#[cfg(test)]
mod tests {
    use crate::compile::{Target, compile};
    use crate::fuse::tests::{B200, run};
    use crate::options::Options;
    use crate::program::Program;

    fn floats(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|n| n.to_le_bytes()).collect()
    }

    fn check(program: Program, inputs: Vec<Vec<u8>>, expected: &[f32]) {
        let inputs = vec![inputs];
        for device in [None, Some(B200)] {
            let target = Target { device, devices: vec![0], ..Target::default() };
            let compiled = compile(program.clone(), &Options::default(), &target).unwrap();
            let actual = run(&compiled, &inputs);
            assert_eq!(actual, [vec![floats(expected)]], "{device:?}");
        }
    }

    #[test]
    fn interleaved_scales_precede_sparse_expansion() {
        // Two batches. The left has four factors per row, each covering
        // a pair at distance two. Groups of two sparse positions also
        // interleave. The right has a partial last block and padding.
        let source = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<2x8xf32>, tensor<2x16xf32>,
            tensor<2x8xi16>, tensor<1x4xf32>, tensor<1x4xf32>, tensor<2x4xf8E8M0FNU>) -> tensor<2xf32>}> ({
          ^bb0(%a: tensor<2x8xf32>, %b: tensor<2x16xf32>, %t: tensor<2x8xi16>,
              %z: tensor<1x4xf32>, %s: tensor<1x4xf32>, %u: tensor<2x4xf8E8M0FNU>):
            %r = "stablehlo.dot_general"(%a, %b, %t, %z, %s, %u) <{
              dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0],
                lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1]>,
              block_scaling_config = #stablehlo.block_scaling_config<
                lhs = <scale_idx = 4, zero_idx = 3, strides = [0, 2], steps = [0, 1]>,
                rhs = <scale_idx = 5, block_sizes = [1, 6]>>,
              sparsity_config = #stablehlo.sparsity_config<
                lhs = <num_non_zero = 1, block_size = 2, dimension = 1, stride = 2, idx = 2>>
            }> : (tensor<2x8xf32>, tensor<2x16xf32>, tensor<2x8xi16>, tensor<1x4xf32>, tensor<1x4xf32>,
              tensor<2x4xf8E8M0FNU>) -> tensor<2xf32>
            "func.return"(%r) : (tensor<2xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let a: Vec<_> = (0..16).map(|n| n as f32 + 1.).collect();
        let b: Vec<_> = (0..32).map(|n| (n * 7 % 17) as f32).collect();
        let pos = [0i16, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0];
        let (z, s) = ([2., 1., 3., 4.], [3., 2., 4., -1.]);
        let u = [127u8, 126, 129, 255, 128, 127, 125, 255];
        let want = [0, 1].map(|batch| {
            let mut row = [0.; 16];
            for (i, block) in [0, 1, 0, 1, 2, 3, 2, 3].into_iter().enumerate() {
                let at = 8 * batch + i;
                row[i / 2 * 4 + i % 2 + 2 * pos[at] as usize] = (a[at] - z[block]) * s[block];
            }
            (0..16).map(|i| row[i] * b[16 * batch + i] * 2f32.powi(i32::from(u[4 * batch + i / 6]) - 127)).sum()
        });
        let inputs = vec![floats(&a), floats(&b), pos.into_iter().flat_map(i16::to_le_bytes).collect(),
                          floats(&z), floats(&s), u.to_vec()];
        check(Program::read(source.as_bytes()).unwrap(), inputs, &want);
        for (field, bad) in [("scale_idx = 5", "scale_idx = 3"), ("steps = [0, 1]", "steps = [0, 3]"),
                             ("stride = 2", "stride = 3"), ("dimension = 1,", "dimension = 0,")] {
            assert!(Program::read(source.replace(field, bad).as_bytes()).is_err());
        }
    }

    #[test]
    fn one_sided_block_scaling_multiplies_signed_values_as_floats() {
        let source = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<2xi4>, tensor<2xi4>, tensor<1xf32>) -> tensor<f32>}> ({
          ^bb0(%a: tensor<2xi4>, %b: tensor<2xi4>, %s: tensor<1xf32>):
            %r = "stablehlo.dot_general"(%a, %b, %s) <{
              dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0]>,
              block_scaling_config = #stablehlo.block_scaling_config<rhs = <scale_idx = 2>>
            }> : (tensor<2xi4>, tensor<2xi4>, tensor<1xf32>) -> tensor<f32>
            "func.return"(%r) : (tensor<f32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        // The low nibble of 14 is -2.
        check(Program::read(source.as_bytes()).unwrap(), vec![vec![14, 4], vec![3, 5], floats(&[0.5])], &[7.]);
    }

    #[test]
    fn explicit_accumulation_rounds_each_sum_before_result_conversion() {
        // The product of these two numbers is slightly above 1.109375.
        // Accumulating wide and rounding once instead gives 3.34375.
        for (input, sum, a, want) in [
            ("bf16", "bf16", 135. / 128., 3.328125),
            ("f8E4M3FN", "f32", 1.125, 3.796875),
        ] {
            let source = format!(r#""builtin.module"() ({{
              "func.func"() <{{sym_name = "main", function_type = (tensor<3xf32>) -> tensor<f32>}}> ({{
              ^bb0(%a: tensor<3xf32>):
                %r = "stablehlo.dot_general"(%a, %a) <{{
                  dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0]>,
                  algorithm = #stablehlo.dot_algorithm<lhs_precision_type = {input}, rhs_precision_type = {input},
                    accumulation_type = {sum}, lhs_component_count = 1, rhs_component_count = 1,
                    num_primitive_operations = 1, allow_imprecise_accumulation = false>
                }}> : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
                "func.return"(%r) : (tensor<f32>) -> ()
              }}) : () -> ()
            }}) : () -> ()"#);
            check(Program::read(source.as_bytes()).unwrap(), vec![floats(&[a; 3])], &[want]);
        }
    }

    #[test]
    fn asymmetric_dot_components_keep_only_the_requested_residuals() {
        let source = r#""builtin.module"() ({
          "func.func"() <{sym_name = "main", function_type = (tensor<1xf32>, tensor<1xf32>) -> tensor<f32>}> ({
          ^bb0(%a: tensor<1xf32>, %b: tensor<1xf32>):
            %r = "stablehlo.dot_general"(%a, %b) <{
              dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0]>,
              algorithm = #stablehlo.dot_algorithm<lhs_precision_type = bf16, rhs_precision_type = bf16,
                accumulation_type = f32, lhs_component_count = 2, rhs_component_count = 1,
                num_primitive_operations = 2, allow_imprecise_accumulation = false>
            }> : (tensor<1xf32>, tensor<1xf32>) -> tensor<f32>
            "func.return"(%r) : (tensor<f32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let (a, b) = (1. + 1. / 512., 2. + 1. / 512.);
        check(Program::read(source.as_bytes()).unwrap(), vec![floats(&[a]), floats(&[b])], &[a * 2.]);
    }
}
