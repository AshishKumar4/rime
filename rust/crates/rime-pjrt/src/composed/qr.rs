//! XLA's Qr and ProductOfElementaryHouseholderReflectors custom calls.
//! The compact representation is LAPACK's xGEQRF. Each column stores
//! one reflector below the diagonal, with a separate scalar tau. The
//! two consumers apply the same rank-one update in opposite orders.

use super::{Binary, Class, Compare, Element, Maker, Op, Shape, Unary, Value};

impl Maker<'_> {
    /// Replace the first j entries of the column by zeros, and entry j
    /// by the implicit one of the Householder vector.
    fn reflector(&mut self, x: Value, below: Value, diagonal: Value) -> Value {
        let Shape { element, dims } = self.shape(x);
        let zero = self.all(element, &dims, 0);
        let one = self.all(element, &dims, 1);
        let tail = self.select(below, x, zero);
        self.select(diagonal, one, tail)
    }

    /// (I - tau v vᴴ) A. No materialized square reflector.
    fn reflect(&mut self, a: Value, v: Value, tau: Value) -> Value {
        let Shape { element, dims } = self.shape(a);
        let row = dims.len() - 2;
        let adjoint = self.conjugate(v);
        let projected = self.products_row(adjoint, a);
        let tau = self.leading(tau, &self.shape(projected).dims);
        let projection = self.binary(Binary::Multiply, tau, projected);
        let along = (0..row).chain([row + 1]).collect();
        let projection = self.op(Op::Broadcast { dims: along }, &[projection], element, &dims);
        let column = self.leading(v, &dims);
        let correction = self.binary(Binary::Multiply, column, projection);
        self.binary(Binary::Subtract, a, correction)
    }

    /// Choose beta with the opposite sign to Re(alpha) so that the
    /// divisor alpha - beta cannot cancel. For complex x, Hᴴ x = beta eⱼ
    /// with beta real, so an imaginary diagonal needs a rotation too.
    fn house(&mut self, x: Value, j: Value, below: Value, diagonal: Value) -> (Value, Value, Value) {
        let Shape { element, dims } = self.shape(x);
        let row = dims.len() - 1;
        let batch = &dims[..row];
        let real = element.part();
        let zero = self.all(element, &dims, 0);
        let tail = self.select(below, x, zero);
        let active = self.select(diagonal, x, tail);
        let (scaled, scale) = self.scaled_by_max(active, row);
        let alpha = self.line(scaled, row, j);
        let re = self.convert(alpha, real);
        let squares = self.conjugate(scaled);
        let squares = self.binary(Binary::Multiply, scaled, squares);
        let squares = self.convert(squares, real);
        let none = self.all(real, &dims, 0);
        let tail = self.select(below, squares, none);
        let sigma = self.reduce_tail(tail, row, Binary::Add);
        let zero = self.all(real, batch, 0);
        let mut trivial = self.compare(Compare::Eq, sigma, zero);
        let mut norm = sigma;
        if element.class() == Class::Complex {
            let imag = self.op(Op::Unary(Unary::Imag), &[alpha], real, batch);
            let on_axis = self.compare(Compare::Eq, imag, zero);
            trivial = self.binary(Binary::And, trivial, on_axis);
            let square = self.binary(Binary::Multiply, imag, imag);
            norm = self.binary(Binary::Add, norm, square);
        }
        let square = self.binary(Binary::Multiply, re, re);
        let norm = self.binary(Binary::Add, norm, square);
        let norm = self.unary(Unary::Sqrt, norm);
        let negative = self.compare(Compare::Lt, re, zero);
        let minus = self.unary(Unary::Negate, norm);
        let beta = self.select(negative, norm, minus);
        let one = self.all(real, batch, 1);
        let beta = self.select(trivial, one, beta);
        let signed = self.convert(beta, element);
        let diff = self.binary(Binary::Subtract, signed, alpha);
        let tau = self.real_ratio(diff, beta);
        let zero = self.all(element, batch, 0);
        let tau = self.select(trivial, zero, tau);
        let diff = self.unary(Unary::Negate, diff);
        let one = self.all(element, batch, 1);
        let divisor = self.select(trivial, one, diff);
        let divisor = self.leading(divisor, &dims);
        let v = self.binary(Binary::Divide, scaled, divisor);
        let v = self.reflector(v, below, diagonal);
        let beta = self.binary(Binary::Multiply, beta, scale);
        let beta = self.convert(beta, element);
        let original = self.line(x, row, j);
        let beta = self.select(trivial, original, beta);
        (v, tau, beta)
    }

    /// Packed QR for both tall and wide batches. Only columns strictly
    /// to the right receive Hᴴ. Earlier columns already hold reflectors.
    pub(crate) fn qr(&mut self, a: Value, results: [Value; 2]) {
        let a = self.factor_input(a);
        let Shape { element, dims } = self.shape(a);
        let (row, col) = (dims.len() - 2, dims.len() - 1);
        let k = dims[row].min(dims[col]);
        let index = Self::index_type(dims[row].max(dims[col]));
        let rows = self.iota(index, &dims[..col], row);
        let cols = self.iota(index, &dims, col);
        let zeros = self.all(element, &self.shape(results[1]).dims, 0);
        let packed = self.counted(k, &[a, zeros], |maker, j, state| {
            let (matrix, taus) = (state[0], state[1]);
            let column = maker.line(matrix, col, j);
            let pos = maker.convert(j, index);
            let at = maker.spread(pos, &dims[..col]);
            let below = maker.compare(Compare::Gt, rows, at);
            let diagonal = maker.compare(Compare::Eq, rows, at);
            let (v, tau, beta) = maker.house(column, j, below, diagonal);
            let previous = maker.select(below, v, column);
            let beta = maker.leading(beta, &dims[..col]);
            let packed = maker.select(diagonal, beta, previous);
            let conjugate = maker.conjugate(tau);
            let changed = maker.reflect(matrix, v, conjugate);
            let at = maker.spread(pos, &dims);
            let later = maker.compare(Compare::Gt, cols, at);
            let matrix = maker.select(later, changed, matrix);
            vec![maker.put_line(matrix, col, j, packed), maker.put_line(taus, row, j, tau)]
        });
        self.all_become(&packed, &results);
    }

    /// The first n columns of H₀ H₁ … Hₖ₋₁, including the identity for
    /// an empty list of reflectors. Neither R nor padding contributes.
    pub(crate) fn householder_product(&mut self, matrix: Value, taus: Value, result: Value) {
        let matrix = self.factor_input(matrix);
        let taus = self.factor_input(taus);
        let Shape { element, dims } = self.shape(matrix);
        let (row, col) = (dims.len() - 2, dims.len() - 1);
        let k = self.values[taus].dims[row];
        let index = Self::index_type(dims[row]);
        let [rows, cols] = [row, col].map(|d| self.iota(index, &dims, d));
        let identity = self.compare(Compare::Eq, rows, cols);
        let identity = self.convert(identity, element);
        let rows = self.iota(index, &dims[..col], row);
        let product = self.counted(k, &[identity], |maker, count, state| {
            let last = maker.all(maker.values[count].element, &[], (k - 1) as i64);
            let j = maker.binary(Binary::Subtract, last, count);
            let column = maker.line(matrix, col, j);
            let tau = maker.line(taus, row, j);
            let pos = maker.convert(j, index);
            let at = maker.spread(pos, &dims[..col]);
            let below = maker.compare(Compare::Gt, rows, at);
            let diagonal = maker.compare(Compare::Eq, rows, at);
            let v = maker.reflector(column, below, diagonal);
            vec![maker.reflect(state[0], v, tau)]
        });
        self.all_become(&product, &[result]);
    }
}
