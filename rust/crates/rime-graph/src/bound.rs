use std::collections::BTreeMap;

/// The heaviest set of `tensors` no two of which can share memory, each listed with its weight.
///
/// Bit `b` of `after[a]` says every use of `a` is over before `b` starts. That is a partial order, and the sets
/// wanted are those with no two in order. By Dilworth's theorem with weights, the heaviest weighs what
/// all the tensors do less the most that can be matched along the order, each tensor matched at most its
/// weight on either side; and what a largest matching leaves unreached is such a set.
pub(crate) fn heaviest_together(
    tensors: &[(usize, u64)],
    after: &[Vec<u64>],
) -> Vec<(usize, u64)> {
    let mut matching = Matching {
        after,
        first: tensors.iter().map(|&(_, weight)| weight).collect(),
        next: tensors.iter().map(|&(_, weight)| weight).collect(),
        matched: vec![BTreeMap::new(); tensors.len()],
    };
    loop {
        let levels = matching.levels();
        if !levels.open {
            let kept = |i: &usize| levels.first[*i].is_some() && levels.next[*i].is_none();
            return (0..tensors.len())
                .filter(kept)
                .map(|i| tensors[i])
                .collect();
        }
        let mut tried = vec![0; tensors.len()];
        for i in 0..tensors.len() {
            let sent = matching.send(&levels, &mut tried, i, matching.first[i]);
            matching.first[i] -= sent;
        }
    }
}

/// Dinic's maximum flow from each tensor as the first of a pair to each as the next.
struct Matching<'a> {
    /// The tensors that can follow each.
    after: &'a [Vec<u64>],
    /// The weight each has left as the first of a pair, and as the next.
    first: Vec<u64>,
    next: Vec<u64>,
    /// What each, as the next of a pair, is matched with, and by how much.
    matched: Vec<BTreeMap<usize, u64>>,
}

/// How many steps each tensor is, on either side, from one with weight left as the first of a pair.
struct Levels {
    first: Vec<Option<usize>>,
    next: Vec<Option<usize>>,
    /// Whether some way leads to one with weight left as the next.
    open: bool,
}

impl Matching<'_> {
    fn levels(&self) -> Levels {
        let count = self.after.len();
        let mut levels = Levels {
            first: vec![None; count],
            next: vec![None; count],
            open: false,
        };
        let mut reached: Vec<usize> = (0..count).filter(|&i| self.first[i] > 0).collect();
        for &i in &reached {
            levels.first[i] = Some(0);
        }
        let mut level = 0;
        let mut seen = vec![0u64; count.div_ceil(64)];
        while !reached.is_empty() {
            let mut further = Vec::new();
            for &a in &reached {
                for (word, (&all, seen)) in self.after[a].iter().zip(&mut seen).enumerate() {
                    let mut fresh = all & !*seen;
                    *seen |= all;
                    while fresh != 0 {
                        let b = word * 64 + fresh.trailing_zeros() as usize;
                        fresh &= fresh - 1;
                        levels.next[b] = Some(level + 1);
                        levels.open |= self.next[b] > 0;
                        for &back in self.matched[b].keys() {
                            if levels.first[back].is_none() {
                                levels.first[back] = Some(level + 2);
                                further.push(back);
                            }
                        }
                    }
                }
            }
            reached = further;
            level += 2;
        }
        levels
    }

    /// Matches up to `want` more of `a`, along shortest ways only, and returns how much it did.
    fn send(&mut self, levels: &Levels, tried: &mut [usize], a: usize, want: u64) -> u64 {
        let mut sent = 0;
        while sent < want {
            let Some(b) = crate::plan::next_bit(&self.after[a], tried[a], false) else { break };
            tried[a] = b;
            if levels.next[b] == levels.first[a].map(|level| level + 1) {
                let mut more = self.next[b].min(want - sent);
                self.next[b] -= more;
                // Matching `b` with `a` instead frees whoever it was matched with to go elsewhere.
                let others: Vec<usize> = self.matched[b].keys().copied().collect();
                for other in others {
                    if levels.first[other] == levels.next[b].map(|level| level + 1) {
                        let limit = self.matched[b][&other].min(want - sent - more);
                        let freed = self.send(levels, tried, other, limit);
                        more += freed;
                        let left = self.matched[b][&other] - freed;
                        if left == 0 {
                            self.matched[b].remove(&other);
                        } else {
                            self.matched[b].insert(other, left);
                        }
                    }
                }
                if more > 0 {
                    *self.matched[b].entry(a).or_insert(0) += more;
                    sent += more;
                }
            }
            if sent < want {
                tried[a] += 1;
            }
        }
        sent
    }
}
