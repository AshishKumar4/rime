//! Where an element is in a tensor, as a function of a loop's counters.
//!
//! Broadcasts, transposes, slices and reshapes only change where elements are read, so a fused loop has them all in
//! its [`Index`]es. An index is a sum of multiples, simplified with what is known of each counter's range: that is
//! what shows that an index moves by one element with a counter, and so that a vector can be loaded there.

/// A sum of multiples of [`Atom`]s and a constant. It is never negative where it is used.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Index {
    /// Each atom once, sorted by [`Atom`], with a factor that is not 0.
    pub(super) terms: Vec<(Atom, i64)>,
    pub(super) constant: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Atom {
    /// A counter of the loop.
    Dim(usize),
    /// What a [`Node::Start`](super::Node::Start) computes, which is no more than this.
    Start(usize, u64),
    Div(Box<Index>, u64),
    Mod(Box<Index>, u64),
}

impl Index {
    pub fn constant(constant: i64) -> Self {
        Self { terms: Vec::new(), constant }
    }

    /// The counter of dimension `dim`.
    pub fn dim(dim: usize) -> Self {
        Self { terms: vec![(Atom::Dim(dim), 1)], constant: 0 }
    }

    /// What node `node`, a `Start` of at most `max`, computes.
    pub fn start(node: usize, max: u64) -> Self {
        if max == 0 { Self::default() } else { Self { terms: vec![(Atom::Start(node, max), 1)], constant: 0 } }
    }

    /// Where the element at `at` of a tensor of `dims` is among all of them, row after row.
    pub fn ravel(at: &[Self], dims: &[u64]) -> Self {
        at.iter().zip(dims).fold(Self::default(), |nth, (at, size)| nth.times(*size as i64).plus(at))
    }

    /// Distance from `start` when every counter and dynamic start moves the two indices together.
    pub fn offset_from(&self, start: &Self) -> Option<u64> {
        if self.terms != start.terms {
            return None;
        }
        self.constant.checked_sub(start.constant)?.try_into().ok()
    }

    /// The same index on this iteration space, where a singleton counter can only be zero.
    /// A reshape may already have dropped it from one side of an otherwise contiguous copy.
    pub fn over(&self, extents: &[u64]) -> Self {
        self.with_dims(&|dim| if extents[dim] == 1 { Self::default() } else { Self::dim(dim) }, extents)
    }

    /// Where in a tensor of `dims` element number `self` is. None of `dims` is 0.
    pub fn unravel(&self, dims: &[u64], extents: &[u64]) -> Vec<Self> {
        let mut inner: u64 = dims.iter().product();
        let of = |(dim, size): (usize, &u64)| {
            inner /= size;
            let at = self.clone().div(inner, extents);
            if dim == 0 { at } else { at.rem(*size, extents) }
        };
        dims.iter().enumerate().map(of).collect()
    }

    pub fn plus(mut self, other: &Self) -> Self {
        self.constant += other.constant;
        other.terms.iter().for_each(|(atom, by)| self.add(atom, *by));
        self.joined()
    }

    pub fn times(mut self, by: i64) -> Self {
        if by == 0 {
            return Self::default();
        }
        self.constant *= by;
        self.terms.iter_mut().for_each(|(_, factor)| *factor *= by);
        self
    }

    pub(super) fn add(&mut self, atom: &Atom, by: i64) {
        if by == 0 {
            return;
        }
        match self.terms.binary_search_by(|(known, _)| known.cmp(atom)) {
            Ok(at) => {
                self.terms[at].1 += by;
                if self.terms[at].1 == 0 {
                    self.terms.remove(at);
                }
            }
            Err(at) => self.terms.insert(at, (atom.clone(), by)),
        }
    }

    /// `n * (x / n) + x % n` is `x`.
    fn joined(mut self) -> Self {
        loop {
            let pair = self.terms.iter().enumerate().find_map(|(low, (atom, by))| {
                let Atom::Mod(of, n) = atom else {
                    return None;
                };
                let whole = (Atom::Div(of.clone(), *n), by.checked_mul(*n as i64)?);
                self.terms.iter().position(|term| *term == whole).map(|high| (low, high, (**of).clone().times(*by)))
            });
            let Some((low, high, whole)) = pair else {
                return self;
            };
            self.terms.remove(low.max(high));
            self.terms.remove(low.min(high));
            self.constant += whole.constant;
            whole.terms.iter().for_each(|(atom, by)| self.add(atom, *by));
        }
    }

    /// What it is where the counters are at `at`, and each start is as `start` says.
    pub fn value(&self, at: &[u64], start: &impl Fn(usize) -> i64) -> i64 {
        let atom = |atom: &Atom| match atom {
            Atom::Dim(dim) => at[*dim] as i64,
            Atom::Start(node, _) => start(*node),
            Atom::Div(of, n) => of.value(at, start).div_euclid(*n as i64),
            Atom::Mod(of, n) => of.value(at, start).rem_euclid(*n as i64),
        };
        self.terms.iter().map(|(of, by)| atom(of) * by).sum::<i64>() + self.constant
    }

    /// If `self` is `Dim(dim) + constant` (unit stride along one counter), returns `(dim, constant)`.
    pub fn dim_offset(&self) -> Option<(usize, i64)> {
        match self.terms.as_slice() {
            [(Atom::Dim(dim), 1)] => Some((*dim, self.constant)),
            _ => None,
        }
    }

    /// The least and the most it can be in a loop of `extents`.
    pub fn bounds(&self, extents: &[u64]) -> (i128, i128) {
        let mut bounds = (i128::from(self.constant), i128::from(self.constant));
        for (atom, by) in &self.terms {
            let most = match atom {
                Atom::Dim(dim) => i128::from(extents[*dim]) - 1,
                Atom::Start(_, most) => i128::from(*most),
                Atom::Div(of, n) => of.bounds(extents).1 / i128::from(*n),
                Atom::Mod(of, n) => of.bounds(extents).1.min(i128::from(*n) - 1),
            };
            let by = i128::from(*by);
            bounds = (bounds.0 + (by * most).min(0), bounds.1 + (by * most).max(0));
        }
        bounds
    }

    /// Whether nothing that it divides is ever below zero in a loop of `extents`, which may be another than it was made
    /// for: the registers it is worked out in have no sign.
    pub(super) fn divides_no_debts(&self, extents: &[u64]) -> bool {
        self.terms.iter().all(|(atom, _)| match atom {
            Atom::Dim(_) | Atom::Start(..) => true,
            Atom::Div(of, _) | Atom::Mod(of, _) => of.divides_no_debts(extents) && of.bounds(extents).0 >= 0,
        })
    }

    /// The largest number that comes up in working it out.
    pub(super) fn largest(&self, extents: &[u64]) -> i128 {
        let inside = self.terms.iter().map(|(atom, _)| match atom {
            Atom::Dim(dim) => i128::from(extents[*dim]),
            Atom::Start(_, most) => i128::from(*most),
            Atom::Div(of, n) | Atom::Mod(of, n) => of.largest(extents).max(i128::from(*n)),
        });
        // Each term by itself, whatever others take away from it.
        let sum = self.terms.iter().map(|(atom, by)| {
            let alone = Self { terms: vec![(atom.clone(), by.abs())], constant: 0 };
            alone.bounds(extents).1
        });
        inside.max().unwrap_or(0).max(sum.sum::<i128>() + i128::from(self.constant).abs())
    }

    /// Itself as `n * whole + rest`, where `rest` is never negative and has none of what `n` divides.
    fn split(self, n: u64, extents: &[u64]) -> (Self, Self) {
        let by = n as i64;
        let (whole, rest): (Vec<_>, Vec<_>) = self.terms.into_iter().partition(|(_, factor)| factor % by == 0);
        let whole = whole.into_iter().map(|(atom, factor)| (atom, factor / by)).collect();
        let mut whole = Self { terms: whole, constant: self.constant.div_euclid(by) };
        let mut rest = Self { terms: rest, constant: self.constant.rem_euclid(by) };
        let least = rest.bounds(extents).0;
        if least < 0 {
            let more = (-least).div_euclid(i128::from(n)) as i64 + 1;
            whole.constant -= more;
            rest.constant += more * by;
        }
        (whole, rest)
    }

    /// Itself as `by * whole + rest`, where `by` divides `n` and `rest` is at least 0 and below `by`: then only `whole`
    /// matters to how often `n` goes into it. The largest such `by`, which may be 1.
    fn scaled(self, n: u64, extents: &[u64]) -> (u64, Self, Self) {
        let mut factors: Vec<u64> = self.terms.iter().map(|(_, factor)| factor.unsigned_abs()).collect();
        factors.sort_unstable();
        // Those of the largest terms, whose common divisors with `n` are the more the fewer there are.
        let mut by = n;
        for factor in factors.into_iter().rev() {
            by = common(by, factor);
            let (whole, rest) = self.clone().split(by, extents);
            if rest.bounds(extents).1 < i128::from(by) {
                return (by, whole, rest);
            }
        }
        (1, self, Self::default())
    }

    /// Itself divided by `n`, rounded down.
    pub fn div(self, n: u64, extents: &[u64]) -> Self {
        let (whole, rest) = self.split(n, extents);
        if rest.bounds(extents).1 < i128::from(n) {
            return whole;
        }
        let (by, rest, _) = rest.scaled(n, extents);
        whole.plus(&Self { terms: vec![(Atom::Div(Box::new(rest), n / by), 1)], constant: 0 })
    }

    /// What is left of it after dividing by `n`.
    pub fn rem(self, n: u64, extents: &[u64]) -> Self {
        let (_, rest) = self.split(n, extents);
        if rest.bounds(extents).1 < i128::from(n) {
            return rest;
        }
        let (by, whole, rest) = rest.scaled(n, extents);
        rest.plus(&Self { terms: vec![(Atom::Mod(Box::new(whole), n / by), by as i64)], constant: 0 })
    }

    /// The factor of counter `dim`, if that is all it depends on it by.
    pub(super) fn factor(&self, dim: usize) -> Option<i64> {
        let deeper = |atom: &Atom| match atom {
            Atom::Dim(_) | Atom::Start(..) => false,
            Atom::Div(of, _) | Atom::Mod(of, _) => of.depends(&|atom| *atom == Atom::Dim(dim)),
        };
        if self.terms.iter().any(|(atom, _)| deeper(atom)) {
            return None;
        }
        let own = self.terms.iter().find(|(atom, _)| *atom == Atom::Dim(dim));
        Some(own.map_or(0, |(_, by)| *by))
    }

    /// Longest fold axis `(inner_dim, width)` selected after `Part::simplify` coalesces every
    /// adjacent fold group that all `accesses` step through as one (matching
    /// `write::shared_fold_axis`).
    pub fn shared_fold_extent(offset: usize, dims: &[u64], accesses: &[Self]) -> Option<(usize, u64)> {
        let mut groups: Vec<(usize, u64)> = Vec::new();
        for (i, &extent) in dims.iter().enumerate().filter(|(_, e)| **e > 1) {
            let dim = offset + i;
            let joins = groups.last().is_some_and(|&(outer, _)| {
                accesses.iter().all(|at| at.is_one(outer, dim, extent))
            });
            if joins {
                let last = groups.last_mut().expect("nonempty group");
                last.0 = dim;
                last.1 = last.1.checked_mul(extent)?;
            } else {
                groups.push((dim, extent));
            }
        }
        groups.into_iter().max_by_key(|&(_, extent)| extent)
    }

    /// Width of the warp-shared fold axis selected after `Part::simplify` coalesces every
    /// adjacent fold group that all `accesses` step through as one, returning `Some(width)` only
    /// when the chosen (longest, innermost on ties — matching `write::shared_fold_axis`) group
    /// has unit stride (`factor == Some(1)`) in `self`.
    pub fn shared_fold_unit_width(&self, offset: usize, dims: &[u64], accesses: &[Self]) -> Option<u64> {
        let (inner_dim, width) = Self::shared_fold_extent(offset, dims, accesses)?;
        (self.factor(inner_dim) == Some(1)).then_some(width)
    }

    /// Width of the unit-stride output run after the neighbouring
    /// dimensions of `dims` that all accesses count together coalesce.
    /// A batch dimension separated by the reduction is not part of a row.
    pub fn row_width(&self, dims: &[u64], accesses: &[Self]) -> Option<u64> {
        let mut varying = (0..dims.len()).rev().filter(|&dim| dims[dim] > 1);
        let mut inner = varying.next()?;
        if self.factor(inner) != Some(1) { return None; }
        let mut width = dims[inner];
        for outer in varying {
            if !accesses.iter().all(|at| at.is_one(outer, inner, dims[inner])) { break; }
            width = width.checked_mul(dims[outer])?;
            inner = outer;
        }
        Some(width)
    }

    /// Whether any atom in it is one that `is`.
    pub(super) fn depends(&self, is: &impl Fn(&Atom) -> bool) -> bool {
        self.terms.iter().any(|(atom, _)| {
            is(atom)
                || match atom {
                    Atom::Dim(_) | Atom::Start(..) => false,
                    Atom::Div(of, _) | Atom::Mod(of, _) => of.depends(is),
                }
        })
    }

    /// Itself with each counter replaced as `to` says, in a loop that then has other `extents`.
    pub fn with_dims(&self, to: &impl Fn(usize) -> Self, extents: &[u64]) -> Self {
        let mut found = Self::constant(self.constant);
        for (atom, by) in &self.terms {
            let new = match atom {
                Atom::Dim(dim) => to(*dim),
                Atom::Start(..) => Self { terms: vec![(atom.clone(), 1)], constant: 0 },
                Atom::Div(of, n) => of.with_dims(to, extents).div(*n, extents),
                Atom::Mod(of, n) => of.with_dims(to, extents).rem(*n, extents),
            };
            found = found.plus(&new.times(*by));
        }
        found
    }

    /// The nodes whose starts it has.
    pub fn starts(&self) -> Vec<usize> {
        let of = |(atom, _): &(Atom, i64)| match atom {
            Atom::Dim(_) => Vec::new(),
            Atom::Start(node, _) => vec![*node],
            Atom::Div(of, _) | Atom::Mod(of, _) => of.starts(),
        };
        self.terms.iter().flat_map(of).collect()
    }

    /// The counters it moves with but for those of the starts it has.
    pub fn counters(&self) -> Vec<usize> {
        let of = |(atom, _): &(Atom, i64)| match atom {
            Atom::Dim(dim) => vec![*dim],
            Atom::Start(..) => Vec::new(),
            Atom::Div(of, _) | Atom::Mod(of, _) => of.counters(),
        };
        self.terms.iter().flat_map(of).collect()
    }

    /// Itself with the start of each node as that of the node `to` says.
    pub fn with_starts(&self, to: &impl Fn(usize) -> usize) -> Self {
        self.renamed(&|dim| dim, to)
    }

    /// Itself with each counter the one `to` says, in a loop whose counters are numbered anew.
    pub fn with_counters(&self, to: &impl Fn(usize) -> usize) -> Self {
        self.renamed(to, &|node| node)
    }

    fn renamed(&self, dims: &impl Fn(usize) -> usize, starts: &impl Fn(usize) -> usize) -> Self {
        let inside = |of: &Self| Box::new(of.renamed(dims, starts));
        let of = |(atom, by): &(Atom, i64)| {
            let atom = match atom {
                Atom::Dim(dim) => Atom::Dim(dims(*dim)),
                Atom::Start(node, most) => Atom::Start(starts(*node), *most),
                Atom::Div(of, n) => Atom::Div(inside(of), *n),
                Atom::Mod(of, n) => Atom::Mod(inside(of), *n),
            };
            (atom, *by)
        };
        // Two atoms may be one now.
        let terms = self.terms.iter().map(of);
        let mut found = Self::constant(self.constant);
        terms.for_each(|(atom, by)| found.add(&atom, by));
        found.joined()
    }

    /// Whether counters `outer` and `inner`, the second of `extent` steps, move it as one counter would that counts
    /// through all of the second for each step of the first.
    pub(super) fn is_one(&self, outer: usize, inner: usize, extent: u64) -> bool {
        let by = |dim| self.terms.iter().find(|(atom, _)| *atom == Atom::Dim(dim)).map_or(0, |(_, by)| *by);
        let deeper = |atom: &Atom| match atom {
            Atom::Dim(_) | Atom::Start(..) => true,
            Atom::Div(of, _) | Atom::Mod(of, _) => of.is_one(outer, inner, extent),
        };
        by(inner).checked_mul(extent as i64) == Some(by(outer)) && self.terms.iter().all(|(atom, _)| deeper(atom))
    }
    /// Shifts every [`Atom::Start`] node index inside `self` by `delta`.
    pub(super) fn shift_starts(&mut self, delta: usize) {
        if delta == 0 {
            return;
        }
        for (atom, _) in &mut self.terms {
            match atom {
                Atom::Dim(_) => {}
                Atom::Start(node, _) => *node += delta,
                Atom::Div(of, _) | Atom::Mod(of, _) => of.shift_starts(delta),
            }
        }
    }

    /// Same affine terms with top-level `constant` cleared, for structural matching.
    pub(super) fn without_constant(&self) -> Self {
        Self { terms: self.terms.clone(), constant: 0 }
    }

    /// Whether `self` (over `ext_a`) and `other` (over `ext_b`) can never evaluate to the same
    /// linear element index for any valid counters or starts, proved via range or modular residue
    /// disjointness (e.g. two halves `[0..64)` and `[64..128)` of a strided `[B, H, 128]` tensor).
    pub(super) fn disjoint(&self, ext_a: &[u64], other: &Self, ext_b: &[u64]) -> bool {
        let (lo_a, hi_a) = self.bounds(ext_a);
        let (lo_b, hi_b) = other.bounds(ext_b);
        if hi_a < lo_b || hi_b < lo_a {
            return true;
        }
        let remainder = |idx: &Self, m: i64| Self {
            terms: idx.terms.iter().filter(|(_, by)| by % m != 0).cloned().collect(),
            constant: idx.constant.rem_euclid(m),
        };
        let moduli = self
            .terms
            .iter()
            .chain(&other.terms)
            .filter_map(|(_, by)| i64::try_from(by.unsigned_abs()).ok().filter(|&m| m > 1));
        for m in moduli {
            let (ra_lo, ra_hi) = remainder(self, m).bounds(ext_a);
            let (rb_lo, rb_hi) = remainder(other, m).bounds(ext_b);
            let m128 = i128::from(m);
            if ra_lo >= 0 && ra_hi < m128 && rb_lo >= 0 && rb_hi < m128 && (ra_hi < rb_lo || rb_hi < ra_lo) {
                return true;
            }
        }
        false
    }
}

/// The greatest common divisor.
pub(super) fn common(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { common(b, a % b) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value of `index`, which has no starts, where the counters are at `at`.
    fn value(index: &Index, at: &[u64]) -> i64 {
        index.value(at, &|_| unreachable!("these have none"))
    }

    fn everywhere(extents: &[u64], mut check: impl FnMut(&[u64])) {
        let count: u64 = extents.iter().product();
        for nth in 0..count {
            let mut left = nth;
            let mut at = vec![0; extents.len()];
            for (dim, extent) in extents.iter().enumerate().rev() {
                at[dim] = left % extent;
                left /= extent;
            }
            check(&at);
        }
    }

    #[test]
    fn reshaping_there_and_back_is_nothing() {
        let extents = [4, 6, 5];
        let own: Vec<Index> = (0..3).map(Index::dim).collect();
        for others in [&[120][..], &[24, 5], &[2, 2, 30], &[8, 15], &[5, 24], &[3, 40]] {
            let there = Index::ravel(&own, &extents).unravel(others, &extents);
            everywhere(&extents, |at| {
                let nth = value(&Index::ravel(&own, &extents), at);
                let mut inner = 120;
                for (index, size) in there.iter().zip(others) {
                    inner /= size;
                    assert_eq!(value(index, at), nth / inner as i64 % *size as i64, "{others:?} {at:?}");
                }
            });
            let back = Index::ravel(&there, others).unravel(&extents, &extents);
            assert_eq!(back, own, "{others:?}");
        }
    }

    #[test]
    fn dividing_what_goes_backwards_rounds_down() {
        let extents = [7, 3];
        // 20, 19, ..., in steps of 3 and 1.
        let index = Index::constant(20).plus(&Index::dim(0).times(-3)).plus(&Index::dim(1).times(-1));
        for n in [1, 2, 3, 4, 7, 21, 40] {
            let (whole, rest) = (index.clone().div(n, &extents), index.clone().rem(n, &extents));
            everywhere(&extents, |at| {
                assert_eq!(value(&whole, at), value(&index, at) / n as i64);
                assert_eq!(value(&rest, at), value(&index, at) % n as i64);
            });
        }
    }

    #[test]
    fn counters_that_move_as_one_are_known() {
        let row = Index::dim(0).times(6).plus(&Index::dim(1));
        assert!(row.is_one(0, 1, 6));
        assert!(!row.is_one(0, 1, 5));
        assert!(Index::constant(3).is_one(0, 1, 6));
        assert!(!Index::dim(1).is_one(0, 1, 6));
        assert_eq!(row.factor(1), Some(1));
        assert_eq!(row.clone().rem(4, &[4, 6]).factor(1), None);
        assert_eq!(row.with_dims(&|dim| if dim == 0 { Index::default() } else { Index::dim(0) }, &[24]), Index::dim(0));
    }
}
