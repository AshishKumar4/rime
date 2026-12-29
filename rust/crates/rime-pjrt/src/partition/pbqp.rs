//! Choices that cost something each, and something for every pair of them that meets, at the least cost in total.
//!
//! What has one neighbour or two is decided for every choice of those and goes away, which loses nothing. Where only
//! more connected ones are left, the one with the most neighbours takes what is best if all others follow it.

use std::collections::{BTreeMap, BTreeSet};

/// Flat row-major pairwise cost matrix: entry `(row, col)` sits at `row * cols + col`
/// (or transposed when viewed from the higher-numbered endpoint).
#[derive(Clone, Debug, Default)]
struct Costs {
    rows: usize,
    cols: usize,
    transposed: bool,
    data: Vec<f64>,
}

impl Costs {
    fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, transposed: false, data: vec![0.0; rows * cols] }
    }

    #[inline]
    fn at(&self, row: usize, col: usize) -> f64 {
        if self.transposed {
            self.data[col * self.cols + row]
        } else {
            self.data[row * self.cols + col]
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct Choices {
    /// Flat per-node own costs; node `i`'s choices occupy `own_offsets[i]..own_offsets[i + 1]`.
    own_offsets: Vec<usize>,
    own_costs: Vec<f64>,
    /// Only genuine multi-choice pairs (`rows >= 2 && cols >= 2`) live in `pairs`.
    pairs: BTreeMap<(usize, usize), Costs>,
}

impl Choices {
    pub(super) fn add(&mut self, own: impl IntoIterator<Item = f64>) -> usize {
        if self.own_offsets.is_empty() {
            self.own_offsets.push(0);
        }
        let id = self.own_offsets.len() - 1;
        self.own_costs.extend(own);
        self.own_offsets.push(self.own_costs.len());
        id
    }

    #[inline]
    fn count(&self) -> usize {
        self.own_offsets.len().saturating_sub(1)
    }

    #[inline]
    fn len_of(&self, one: usize) -> usize {
        self.own_offsets[one + 1] - self.own_offsets[one]
    }

    #[inline]
    fn own(&self, one: usize) -> &[f64] {
        &self.own_costs[self.own_offsets[one]..self.own_offsets[one + 1]]
    }

    #[inline]
    fn own_mut(&mut self, one: usize) -> &mut [f64] {
        let lo = self.own_offsets[one];
        let hi = self.own_offsets[one + 1];
        &mut self.own_costs[lo..hi]
    }

    /// Adds to what `one` costs for each of its choices.
    pub(super) fn cost(&mut self, one: usize, of: impl Fn(usize) -> f64) {
        self.own_mut(one).iter_mut().enumerate().for_each(|(choice, cost)| *cost += of(choice));
    }

    /// Adds what each choice of `a` costs together with each of `b`, another.
    pub(super) fn pair(&mut self, a: usize, b: usize, of: impl Fn(usize, usize) -> f64) {
        let (len_a, len_b) = (self.len_of(a), self.len_of(b));
        if len_a == 1 {
            self.cost(b, |col| of(0, col));
            return;
        }
        if len_b == 1 {
            self.cost(a, |row| of(row, 0));
            return;
        }
        let (low, high) = (a.min(b), a.max(b));
        let (rows, cols) = (self.len_of(low), self.len_of(high));
        let costs = self.pairs.entry((low, high)).or_insert_with(|| Costs::zeros(rows, cols));
        for row in 0..rows {
            let base = row * cols;
            for col in 0..cols {
                costs.data[base + col] += if a == low { of(row, col) } else { of(col, row) };
            }
        }
    }

    /// What `taken` costs.
    pub(super) fn total(&self, taken: &[usize]) -> f64 {
        let own: f64 = (0..self.count()).map(|i| self.own(i)[taken[i]]).sum();
        own + self.pairs.iter().map(|((a, b), costs)| costs.at(taken[*a], taken[*b])).sum::<f64>()
    }

    /// Solves and returns `(taken, total_cost)` without cloning when no multi-choice pairs remain.
    pub(super) fn solve_and_total(&self) -> (Vec<usize>, f64) {
        if self.pairs.is_empty() {
            let taken: Vec<usize> = (0..self.count()).map(|i| lowest(self.own(i), |_| 0.0)).collect();
            let total = self.total(&taken);
            return (taken, total);
        }
        let (taken, _) = self.clone().solve();
        let total = self.total(&taken);
        (taken, total)
    }

    /// A choice for each, and whether none is cheaper for certain. Of those that cost the same, the first.
    pub(super) fn solve(mut self) -> (Vec<usize>, bool) {
        let count = self.count();
        self.part();
        let mut near: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); count];
        for (a, b) in self.pairs.keys() {
            near[*a].insert(*b);
            near[*b].insert(*a);
        }
        let mut degrees: Vec<usize> = near.iter().map(BTreeSet::len).collect();
        let mut taken = vec![0; count];
        let mut left: BTreeSet<(usize, usize)> = BTreeSet::new();
        for (one, &deg) in degrees.iter().enumerate() {
            if deg == 0 {
                taken[one] = lowest(self.own(one), |_| 0.0);
            } else {
                left.insert((deg, one));
            }
        }
        let mut gone = Vec::with_capacity(left.len());
        let mut certain = true;
        while let Some((degree, one)) = left.pop_first() {
            let mut one = one;
            if degree > 2 {
                left.insert((degree, one));
                let Some((_, most)) = left.pop_last() else {
                    break;
                };
                one = most;
                certain = false;
            }
            let around: Vec<(usize, Costs)> =
                near[one].iter().map(|other| (*other, self.take(one, *other))).collect();
            let own = self.own(one).to_vec();
            match &around[..] {
                [] => {}
                [(other, costs)] => {
                    self.cost(*other, |choice| least(&own, |own| costs.at(own, choice)));
                }
                [(a, by_a), (b, by_b)] => {
                    if near[*a].insert(*b) {
                        near[*b].insert(*a);
                    }
                    self.pair(*a, *b, |of_a, of_b| least(&own, |own| by_a.at(own, of_a) + by_b.at(own, of_b)));
                }
                _ => {
                    let follows = |choice: usize| -> f64 {
                        around
                            .iter()
                            .map(|(other, costs)| least(self.own(*other), |theirs| costs.at(choice, theirs)))
                            .sum()
                    };
                    let best = lowest(&own, follows);
                    for (other, costs) in &around {
                        self.cost(*other, |choice| costs.at(best, choice));
                    }
                    let slot = self.own_mut(one);
                    slot.fill(f64::INFINITY);
                    slot[best] = own[best];
                }
            }
            for (other, _) in &around {
                near[*other].remove(&one);
                left.remove(&(degrees[*other], *other));
                degrees[*other] = near[*other].len();
                left.insert((degrees[*other], *other));
            }
            gone.push((one, around));
        }
        for (one, around) in gone.into_iter().rev() {
            taken[one] = lowest(self.own(one), |own| {
                around.iter().map(|(other, costs)| costs.at(own, taken[*other])).sum()
            });
        }
        (taken, certain)
    }

    /// Takes out the pairs whose cost is a sum of what each costs. Every stored pair has at least
    /// two choices on both sides (`pair` folds singleton endpoints directly into `own`).
    fn part(&mut self) {
        for ((a, b), costs) in std::mem::take(&mut self.pairs) {
            let first = costs.at(0, 0);
            let sum = |row: usize, column: usize| costs.at(row, 0) + (costs.at(0, column) - first);
            let apart = (1..costs.rows).all(|row| {
                (0..costs.cols).all(|column| costs.at(row, column) == sum(row, column))
            });
            if apart {
                self.cost(a, |row| costs.at(row, 0));
                self.cost(b, |column| costs.at(0, column) - first);
            } else {
                self.pairs.insert((a, b), costs);
            }
        }
    }

    /// Takes out what `one` and `other` cost together, by the choice of `one` first.
    fn take(&mut self, one: usize, other: usize) -> Costs {
        let mut costs = self
            .pairs
            .remove(&(one.min(other), one.max(other)))
            .expect("neighbor edge present in pairs");
        if one > other {
            costs.transposed = true;
        }
        costs
    }
}

/// The least that any choice costs by itself and by `more`.
fn least(own: &[f64], more: impl Fn(usize) -> f64) -> f64 {
    own.iter().enumerate().map(|(choice, cost)| cost + more(choice)).fold(f64::INFINITY, f64::min)
}

/// The first choice that costs that.
fn lowest(own: &[f64], more: impl Fn(usize) -> f64) -> usize {
    let (mut best_idx, mut best_cost) = (0usize, f64::INFINITY);
    for (choice, &cost) in own.iter().enumerate() {
        let total = cost + more(choice);
        if total < best_cost {
            best_cost = total;
            best_idx = choice;
        }
    }
    best_idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_cheaper_where_it_says_so() {
        let mut state = 7u64;
        let mut below = |limit: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as usize % limit
        };
        let (mut certain, mut best) = (0, 0);
        for _ in 0..2000 {
            let count = 1 + below(6);
            let mut choices = Choices::default();
            let sizes: Vec<usize> = (0..count).map(|_| 1 + below(3)).collect();
            let mut orig_own: Vec<Vec<f64>> = Vec::with_capacity(count);
            for &size in &sizes {
                let own: Vec<f64> =
                    (0..size).map(|nth| if nth > 0 && below(5) == 0 { f64::INFINITY } else { below(9) as f64 }).collect();
                choices.add(own.iter().copied());
                orig_own.push(own);
            }
            let mut orig_pairs: Vec<(usize, usize, Vec<f64>)> = Vec::new();
            for _ in 0..below(2 * count) {
                let (a, b) = (below(count), below(count));
                if a != b {
                    let (rows, cols) = (sizes[a], sizes[b]);
                    let matrix: Vec<f64> = (0..rows * cols).map(|_| below(9) as f64).collect();
                    choices.pair(a, b, |ra, cb| matrix[ra * cols + cb]);
                    orig_pairs.push((a, b, matrix));
                }
            }
            let oracle_total = |taken: &[usize]| -> f64 {
                let own: f64 = orig_own.iter().zip(taken).map(|(o, &c)| o[c]).sum();
                let pairs: f64 = orig_pairs
                    .iter()
                    .map(|(a, b, m)| m[taken[*a] * sizes[*b] + taken[*b]])
                    .sum();
                own + pairs
            };
            let mut every = vec![Vec::new()];
            for size in &sizes {
                every = every.iter().flat_map(|taken: &Vec<usize>| {
                    (0..*size).map(|choice| [&taken[..], &[choice]].concat()).collect::<Vec<_>>()
                }).collect();
            }
            let least = every.iter().map(|taken| oracle_total(taken)).fold(f64::INFINITY, f64::min);
            let (taken, is_certain) = choices.clone().solve();
            let cost = oracle_total(&taken);
            assert_eq!(choices.total(&taken), cost, "Choices::total diverged from independent oracle");
            assert_eq!(choices.solve_and_total(), (taken.clone(), cost));
            assert!(cost.is_finite() && cost >= least && (!is_certain || cost == least), "{cost} {least} {choices:?}");
            certain += usize::from(is_certain);
            best += usize::from(cost == least);
        }
        // It is no use if it seldom is sure, or seldom right where it is not.
        assert!(certain > 1500 && best > 1900, "{certain} {best}");

        // Explicit asymmetric reversed-endpoint (`a > b`, `len_a != len_b`), repeated singleton
        // edges, and singleton + `INFINITY` witnesses checked against independent hand totals.
        let mut asym = Choices::default();
        let n0 = asym.add([0.0, 0.0]); // 2 choices
        let n1 = asym.add([0.0, 0.0, 0.0]); // 3 choices
        let n2 = asym.add([1.0]); // singleton
        // Reversed asymmetric pair (n1=3 > n0=2): minimum is (n1=2, n0=1) -> cost 1.0.
        let m10 = [
            10.0, 9.0, // n1 = 0, n0 = 0..2
            8.0, 7.0,  // n1 = 1, n0 = 0..2
            6.0, 1.0,  // n1 = 2, n0 = 0..2
        ];
        asym.pair(n1, n0, |r1, c0| m10[r1 * 2 + c0]);
        // Repeated singleton edges on n2 (both directions) plus INFINITY on n0=0.
        asym.pair(n2, n0, |_, c0| if c0 == 0 { f64::INFINITY } else { 2.0 });
        asym.pair(n0, n2, |c0, _| if c0 == 1 { 3.0 } else { 0.0 });
        asym.pair(n1, n2, |r1, _| [5.0, 4.0, 0.5][r1]);
        // Expected optimum: n0=1, n1=2, n2=0 => own(1.0) + m10(1.0) + 2.0 + 3.0 + 0.5 = 7.5.
        assert_eq!(asym.solve_and_total(), (vec![1, 2, 0], 7.5));
    }
}
