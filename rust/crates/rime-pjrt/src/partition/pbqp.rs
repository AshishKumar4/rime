//! Choices that cost something each, and something for every pair of them that meets, at the least cost in total.
//!
//! What has one neighbour or two is decided for every choice of those and goes away, which loses nothing. Where only
//! more connected ones are left, the one with the most neighbours takes what is best if all others follow it.

use std::collections::{BTreeMap, BTreeSet};

/// Costs of pairs: by the choice of the one with the lower number, then by that of the other.
type Costs = Vec<Vec<f64>>;

#[derive(Clone, Debug, Default)]
pub(super) struct Choices {
    /// For each, what each of its choices costs by itself. None has no choice, and each has one that can be taken.
    own: Vec<Vec<f64>>,
    pairs: BTreeMap<(usize, usize), Costs>,
}

impl Choices {
    pub(super) fn add(&mut self, own: Vec<f64>) -> usize {
        self.own.push(own);
        self.own.len() - 1
    }

    /// Adds to what `one` costs for each of its choices.
    pub(super) fn cost(&mut self, one: usize, of: impl Fn(usize) -> f64) {
        self.own[one].iter_mut().enumerate().for_each(|(choice, cost)| *cost += of(choice));
    }

    /// Adds what each choice of `a` costs together with each of `b`, another.
    pub(super) fn pair(&mut self, a: usize, b: usize, of: impl Fn(usize, usize) -> f64) {
        let (low, high) = (a.min(b), a.max(b));
        let (rows, columns) = (self.own[low].len(), self.own[high].len());
        let costs = self.pairs.entry((low, high)).or_insert_with(|| vec![vec![0.0; columns]; rows]);
        for (row, costs) in costs.iter_mut().enumerate() {
            for (column, cost) in costs.iter_mut().enumerate() {
                *cost += if a == low { of(row, column) } else { of(column, row) };
            }
        }
    }

    /// What `taken` costs.
    pub(super) fn total(&self, taken: &[usize]) -> f64 {
        let own: f64 = self.own.iter().zip(taken).map(|(own, choice)| own[*choice]).sum();
        own + self.pairs.iter().map(|((a, b), costs)| costs[taken[*a]][taken[*b]]).sum::<f64>()
    }

    /// A choice for each, and whether none is cheaper for certain. Of those that cost the same, the first.
    pub(super) fn solve(mut self) -> (Vec<usize>, bool) {
        let count = self.own.len();
        self.part();
        let mut near: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); count];
        for (a, b) in self.pairs.keys() {
            near[*a].insert(*b);
            near[*b].insert(*a);
        }
        let mut degrees: Vec<usize> = near.iter().map(BTreeSet::len).collect();
        let mut left: BTreeSet<(usize, usize)> = degrees.iter().copied().zip(0..).collect();
        let mut gone = Vec::with_capacity(count);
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
            let own = self.own[one].clone();
            match &around[..] {
                [] => {}
                [(other, costs)] => {
                    self.cost(*other, |choice| least(&own, |own| costs[own][choice]));
                }
                [(a, by_a), (b, by_b)] => {
                    if near[*a].insert(*b) {
                        near[*b].insert(*a);
                    }
                    self.pair(*a, *b, |of_a, of_b| least(&own, |own| by_a[own][of_a] + by_b[own][of_b]));
                }
                _ => {
                    let follows = |choice: usize| -> f64 {
                        around.iter().map(|(other, costs)| least(&self.own[*other], |theirs| costs[choice][theirs])).sum()
                    };
                    let best = lowest(&own, follows);
                    for (other, costs) in &around {
                        self.cost(*other, |choice| costs[best][choice]);
                    }
                    self.own[one] = vec![f64::INFINITY; own.len()];
                    self.own[one][best] = own[best];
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
        let mut taken = vec![0; count];
        for (one, around) in gone.into_iter().rev() {
            taken[one] = lowest(&self.own[one], |own| around.iter().map(|(other, costs)| costs[own][taken[*other]]).sum());
        }
        (taken, certain)
    }

    /// Takes out the pairs whose cost is a sum of what each costs, as it is where one has no other choice.
    fn part(&mut self) {
        for ((a, b), costs) in std::mem::take(&mut self.pairs) {
            let first = costs[0][0];
            let sum = |row: usize, column: usize| costs[row][0] + (costs[0][column] - first);
            let apart = costs.iter().enumerate().all(|(row, costs)| {
                costs.iter().enumerate().all(|(column, cost)| costs.len() == 1 || row == 0 || *cost == sum(row, column))
            });
            if apart {
                self.cost(a, |row| costs[row][0]);
                self.cost(b, |column| costs[0][column] - first);
            } else {
                self.pairs.insert((a, b), costs);
            }
        }
    }

    /// Takes out what `one` and `other` cost together, by the choice of `one` first.
    fn take(&mut self, one: usize, other: usize) -> Costs {
        let costs = self.pairs.remove(&(one.min(other), one.max(other))).unwrap_or_default();
        if one < other {
            return costs;
        }
        (0..self.own[one].len()).map(|own| costs.iter().map(|row| row[own]).collect()).collect()
    }
}

/// The least that any choice costs by itself and by `more`.
fn least(own: &[f64], more: impl Fn(usize) -> f64) -> f64 {
    own.iter().enumerate().map(|(choice, cost)| cost + more(choice)).fold(f64::INFINITY, f64::min)
}

/// The first choice that costs that.
fn lowest(own: &[f64], more: impl Fn(usize) -> f64) -> usize {
    let costs: Vec<f64> = own.iter().enumerate().map(|(choice, cost)| cost + more(choice)).collect();
    let least = costs.iter().copied().fold(f64::INFINITY, f64::min);
    costs.iter().position(|cost| *cost == least).unwrap_or_default()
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
            for size in &sizes {
                let own = (0..*size).map(|nth| if nth > 0 && below(5) == 0 { f64::INFINITY } else { below(9) as f64 });
                choices.add(own.collect());
            }
            for _ in 0..below(2 * count) {
                let (a, b) = (below(count), below(count));
                if a != b {
                    let costs: Vec<f64> = (0..9).map(|_| below(9) as f64).collect();
                    choices.pair(a, b, |a, b| costs[3 * a + b]);
                }
            }
            let mut every = vec![Vec::new()];
            for size in &sizes {
                every = every.iter().flat_map(|taken: &Vec<usize>| {
                    (0..*size).map(|choice| [&taken[..], &[choice]].concat()).collect::<Vec<_>>()
                }).collect();
            }
            let least = every.iter().map(|taken| choices.total(taken)).fold(f64::INFINITY, f64::min);
            let (taken, is_certain) = choices.clone().solve();
            let cost = choices.total(&taken);
            assert!(cost.is_finite() && cost >= least && (!is_certain || cost == least), "{cost} {least} {choices:?}");
            certain += usize::from(is_certain);
            best += usize::from(cost == least);
        }
        // It is no use if it seldom is sure, or seldom right where it is not.
        assert!(certain > 1500 && best > 1900, "{certain} {best}");
    }
}
