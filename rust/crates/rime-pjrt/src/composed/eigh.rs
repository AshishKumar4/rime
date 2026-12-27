//! The Eigh custom call of openxla/xla's eigh_expander.cc, on the
//! existing reductions, views and device loops. A cyclic Jacobi sweep
//! rotates disjoint pairs at once. With an even number of columns, fixing
//! column zero and rotating the rest visits each pair exactly once.

use super::{Along, Binary, Body, Class, Compare, Element, Gather, Maker, Node, Op, Shape, Unary, Value};

pub(crate) struct Eigen {
    lower: bool,
    sort: bool,
    sweeps: u64,
    tolerance: f64,
}

impl Eigen {
    /// XLA's four comma-separated fields in backend_config.
    pub(crate) fn read(config: &str) -> Option<Self> {
        let mut fields = config.split(',').map(str::trim);
        let flag = |s| match s { "0" => Some(false), "1" => Some(true), _ => None };
        let lower = flag(fields.next()?)?;
        let sort = flag(fields.next()?)?;
        let sweeps = fields.next()?.parse().ok()?;
        let tolerance: f64 = fields.next()?.parse().ok()?;
        (fields.next().is_none() && tolerance.is_finite() && tolerance >= 0.0)
            .then_some(Self { lower, sort, sweeps, tolerance })
    }
}

impl Maker<'_> {
    pub(crate) fn eigh(&mut self, config: Eigen, matrix: Value, results: [Value; 2]) {
        let Shape { element, mut dims } = self.shape(matrix);
        let (row, col) = (dims.len() - 2, dims.len() - 1);
        let n = dims[col];
        if n < 2 || dims.contains(&0) {
            let vectors = self.all(element, &dims, 1);
            let real = self.convert(matrix, element.part());
            self.all_become(&[vectors, real], &results);
            return;
        }
        let element = if element.bytes() < 4 { Element::F32 } else { element };
        let matrix = self.convert(matrix, element);
        let index = if i32::try_from(n).is_ok() { Element::S32 } else { Element::S64 };
        let [i, j] = [row, col].map(|axis| self.iota(index, &dims, axis));
        let triangle = self.compare(if config.lower { Compare::Ge } else { Compare::Le }, i, j);
        let mut order: Vec<_> = (0..dims.len()).collect();
        order.swap(row, col);
        let other = self.transpose(matrix, order);
        let other = self.conjugate(other);
        let mut a = self.select(triangle, matrix, other);
        if element.class() == Class::Complex {
            let real = self.convert(a, element.part());
            let real = self.convert(real, element);
            let diagonal = self.compare(Compare::Eq, i, j);
            a = self.select(diagonal, real, a);
        }

        // Normalize independently per matrix before squaring any entry.
        let real = element.part();
        let magnitude = self.op(Op::Unary(Unary::Abs), &[a], real, &dims);
        let scale = self.matrix_reduce(magnitude, Binary::Maximum);
        let zero = self.all(real, &dims[..row], 0);
        let one = self.all(real, &dims[..row], 1);
        let empty = self.compare(Compare::Eq, scale, zero);
        let scale = self.select(empty, one, scale);
        let batch: Vec<_> = (0..row).collect();
        let divisor = self.op(Op::Broadcast { dims: batch.clone() }, &[scale], real, &dims);
        a = self.real_ratio(a, divisor);

        // An odd matrix receives a zero row and column. Every rotation
        // involving that column is the identity, including at zero eigenvalues.
        let even = n.next_multiple_of(2);
        if even != n {
            dims[row] = even;
            dims[col] = even;
            let zero = self.all(element, &[], 0);
            let pad = Op::Pad { low: vec![0; dims.len()], interior: vec![0; dims.len()] };
            a = self.op(pad, &[a, zero], element, &dims);
        }
        let [i, j] = [row, col].map(|axis| self.iota(index, &dims, axis));
        let diagonal = self.compare(Compare::Eq, i, j);
        let vectors = self.convert(diagonal, element);
        let last = self.all(index, &dims, even as i64 - 1);
        let paired = self.binary(Binary::Subtract, last, j);
        let opposite = self.compare(Compare::Eq, i, paired);
        let positions = self.iota(index, &[even, 1], 0);
        let pairs = self.concatenate(&[positions, positions], 1);
        let stop = |maker: &mut Maker<'_>, more, state: &[Value]| {
            let matrix = state[0];
            let magnitude = maker.op(Op::Unary(Unary::Abs), &[matrix], real, &dims);
            let squares = maker.binary(Binary::Multiply, magnitude, magnitude);
            let total = maker.matrix_reduce(squares, Binary::Add);
            let small = maker.by_float(Binary::Multiply, total, config.tolerance * config.tolerance);
            let zero = maker.all(real, &dims, 0);
            let off = maker.select(diagonal, zero, squares);
            let off = maker.matrix_reduce(off, Binary::Add);
            let mut active = maker.compare(Compare::Gt, off, small);
            if row > 0 {
                let init = maker.all(Element::Pred, &[], 0);
                let body = maker.combiner(Element::Pred, Binary::Or);
                active = maker.op(Op::Reduce { dims: batch.clone(), body }, &[active, init], Element::Pred, &[]);
            }
            maker.binary(Binary::And, more, active)
        };
        let output = self.while_counted(config.sweeps, &[a, vectors], stop, |maker, _, state| {
            maker.counted(even - 1, state, |maker, _, state| {
                let (a, v) = (state[0], state[1]);
                let diag = maker.diagonal(a, pairs);
                let diag = maker.convert(diag, real);
                let [x, y] = maker.ends_of_pair(diag, row);
                let reflected = maker.op(Op::Reverse { dims: vec![col] }, &[a], element, &dims);
                let cross = maker.diagonal(reflected, pairs);
                let off = maker.slice(cross, row, (0, even / 2));
                let (c, s, rotated) = maker.rotation(x, y, off);
                let conj = maker.conjugate(s);
                let right = maker.mix_columns(a, col, c, s, conj);
                let both = maker.mix_columns(right, row, c, conj, s);
                let vectors = maker.mix_columns(v, col, c, s, conj);
                // Write the two new diagonal entries analytically and
                // annihilate each off-diagonal pair exactly.
                let rotated = maker.convert(rotated, element);
                let diag = maker.op(Op::Broadcast { dims: (0..col).collect() }, &[rotated], element, &dims);
                let both = maker.select(diagonal, diag, both);
                let zero = maker.all(element, &dims, 0);
                let both = maker.select(opposite, zero, both);
                let both = maker.rotate_ring(both, row);
                vec![maker.rotate_ring(both, col), maker.rotate_ring(vectors, col)]
            })
        });
        let values = self.diagonal(output[0], pairs);
        let values = self.convert(values, real);
        let values = self.slice(values, row, (0, n));
        let scale = self.op(Op::Broadcast { dims: batch }, &[scale], real, &self.shape(values).dims);
        let values = self.binary(Binary::Multiply, values, scale);
        let vectors = self.slice(output[1], row, (0, n));
        let vectors = self.slice(vectors, col, (0, n));
        let result = if config.sort { self.sorted_pairs(vectors, values, index) } else { [vectors, values] };
        self.all_become(&result, &results);
    }

    fn matrix_reduce(&mut self, a: Value, by: Binary) -> Value {
        let Shape { element, dims } = self.shape(a);
        let row = dims.len() - 2;
        let zero = self.all(element, &[], 0);
        let body = self.combiner(element, by);
        self.op(Op::Reduce { dims: vec![row, row + 1], body }, &[a, zero], element, &dims[..row])
    }

    /// Divide a complex tensor by real scalars without squaring them.
    fn real_ratio(&mut self, a: Value, divisor: Value) -> Value {
        let Shape { element, dims } = self.shape(a);
        if element.class() != Class::Complex { return self.binary(Binary::Divide, a, divisor); }
        let parts = [Unary::Real, Unary::Imag].map(|part| {
            let lane = self.op(Op::Unary(part), &[a], element.part(), &dims);
            self.binary(Binary::Divide, lane, divisor)
        });
        self.op(Op::Binary(Binary::Complex), &parts, element, &dims)
    }

    fn diagonal(&mut self, matrix: Value, pairs: Value) -> Value {
        let Shape { element, dims } = self.shape(matrix);
        let row = dims.len() - 2;
        let mut from: Vec<_> = dims[..row].iter().enumerate()
            .map(|(i, &size)| Along { start: None, at: Some(i), size }).collect();
        from.extend([0, 1].map(|i| Along { start: Some(i), at: None, size: 1 }));
        let op = Op::Gather(Gather { from, starts: vec![Some(row), None] });
        self.op(op, &[matrix, pairs], element, &dims[..row + 1])
    }

    /// Pair the first with the last, the second with the penultimate, etc.
    fn ends_of_pair(&mut self, x: Value, axis: usize) -> [Value; 2] {
        let n = self.values[x].dims[axis];
        let first = self.slice(x, axis, (0, n / 2));
        let last = self.slice(x, axis, (n / 2, n));
        let last = self.like(Op::Reverse { dims: vec![axis] }, &[last]);
        [first, last]
    }

    fn join_pair(&mut self, first: Value, last: Value, axis: usize) -> Value {
        let last = self.like(Op::Reverse { dims: vec![axis] }, &[last]);
        self.concatenate(&[first, last], axis)
    }

    /// For [x b; conj(b) y], use the smaller tangent of a diagonalizing
    /// rotation. Its sign follows y - x. Absorb the phase into the sine.
    fn rotation(&mut self, x: Value, y: Value, b: Value) -> (Value, Value, Value) {
        let Shape { element, dims } = self.shape(b);
        let real = element.part();
        let delta = self.binary(Binary::Subtract, y, x);
        let abs = self.op(Op::Unary(Unary::Abs), &[b], real, &dims);
        let twice = self.by(Binary::Multiply, abs, 2);
        let square = self.binary(Binary::Multiply, twice, twice);
        let diagonal = self.binary(Binary::Multiply, delta, delta);
        let sum = self.binary(Binary::Add, diagonal, square);
        let length = self.unary(Unary::Sqrt, sum);
        let zero = self.all(real, &dims, 0);
        let negative = self.compare(Compare::Lt, delta, zero);
        let minus = self.unary(Unary::Negate, length);
        let signed = self.select(negative, minus, length);
        let denom = self.binary(Binary::Add, delta, signed);
        let one = self.all(real, &dims, 1);
        let missing = self.compare(Compare::Eq, denom, zero);
        let denom = self.select(missing, one, denom);
        let tangent = self.binary(Binary::Divide, twice, denom);
        let shift = self.binary(Binary::Multiply, tangent, abs);
        let first = self.binary(Binary::Subtract, x, shift);
        let last = self.binary(Binary::Add, y, shift);
        let values = self.join_pair(first, last, dims.len() - 1);
        let square = self.binary(Binary::Multiply, tangent, tangent);
        let norm = self.binary(Binary::Add, square, one);
        let cosine = self.unary(Unary::Rsqrt, norm);
        let scale = self.by(Binary::Multiply, cosine, 2);
        let scale = self.convert(scale, element);
        let conj = self.conjugate(b);
        let phase = self.real_ratio(conj, denom);
        let sine = self.binary(Binary::Multiply, phase, scale);
        (self.convert(cosine, element), sine, values)
    }

    fn mix_columns(&mut self, a: Value, axis: usize, c: Value, s: Value, conj: Value) -> Value {
        let [first, last] = self.ends_of_pair(a, axis);
        let Shape { element, dims } = self.shape(first);
        let mut along: Vec<_> = (0..dims.len() - 2).collect();
        along.push(axis);
        let [c, s, conj] = [c, s, conj].map(|v| {
            self.op(Op::Broadcast { dims: along.clone() }, &[v], element, &dims)
        });
        let p = self.binary(Binary::Multiply, c, first);
        let q = self.binary(Binary::Multiply, s, last);
        let r = self.binary(Binary::Multiply, conj, first);
        let t = self.binary(Binary::Multiply, c, last);
        let left = self.binary(Binary::Subtract, p, q);
        let right = self.binary(Binary::Add, r, t);
        self.join_pair(left, right, axis)
    }

    fn rotate_ring(&mut self, value: Value, axis: usize) -> Value {
        let n = self.values[value].dims[axis];
        if n == 2 { return value; }
        let first = self.slice(value, axis, (0, 1));
        let last = self.slice(value, axis, (n - 1, n));
        let middle = self.slice(value, axis, (1, n - 1));
        self.concatenate(&[first, last, middle], axis)
    }

    fn sorted_pairs(&mut self, vectors: Value, values: Value, index: Element) -> [Value; 2] {
        let Shape { element, dims } = self.shape(values);
        let row = dims.len() - 1;
        let order = self.iota(index, &dims, row);
        let args = [element, element, index, index].map(|ty| self.value(ty, &[]));
        let mut inside = Maker { values: self.values, bodies: self.bodies, nodes: Vec::new() };
        let less = inside.compare(Compare::Lt, args[0], args[1]);
        let nodes = inside.nodes;
        let body = self.bodies.len();
        self.bodies.push(Body { args: args.to_vec(), nodes, results: vec![less] });
        let [w, indices] = [element, index].map(|ty| self.value(ty, &dims));
        self.nodes.push(Node {
            op: Op::Sort { dim: row, body }, operands: vec![values, order], results: vec![w, indices], captures: Vec::new(),
        });

        let dims = self.shape(vectors).dims;
        let columns = (0..row).chain([row + 1]).collect();
        let places = self.op(Op::Broadcast { dims: columns }, &[indices], index, &dims);
        [self.along(vectors, row + 1, places), w]
    }
}
