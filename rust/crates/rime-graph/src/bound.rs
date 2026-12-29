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
    let first_word: Vec<usize> = after
        .iter()
        .map(|row| row.iter().position(|&w| w != 0).unwrap_or(row.len()))
        .collect();
    let mut matching = Matching {
        after,
        first_word,
        first: tensors.iter().map(|&(_, weight)| weight).collect(),
        next: tensors.iter().map(|&(_, weight)| weight).collect(),
        matched: vec![Vec::new(); tensors.len()],
    };
    let mut tried = vec![0usize; tensors.len()];
    loop {
        let levels = matching.levels();
        if !levels.open {
            let kept = |i: &usize| levels.first[*i].is_some() && levels.next[*i].is_none();
            return (0..tensors.len())
                .filter(kept)
                .map(|i| tensors[i])
                .collect();
        }
        for (slot, &word) in tried.iter_mut().zip(&matching.first_word) {
            *slot = word * 64;
        }
        for i in 0..tensors.len() {
            let want = matching.first[i];
            if want > 0 {
                let sent = matching.send(&levels, &mut tried, i, want);
                matching.first[i] -= sent;
            }
        }
    }
}

/// Dinic's maximum flow from each tensor as the first of a pair to each as the next.
struct Matching<'a> {
    /// The tensors that can follow each.
    after: &'a [Vec<u64>],
    /// First non-zero word index in `after[a]` (skips zero prefixes in both BFS and DFS).
    first_word: Vec<usize>,
    /// The weight each has left as the first of a pair, and as the next.
    first: Vec<u64>,
    next: Vec<u64>,
    /// What each, as the next of a pair, is matched with, and by how much.
    matched: Vec<Vec<(usize, u64)>>,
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
                let start = self.first_word[a];
                for (offset, (&all, seen)) in self.after[a][start..].iter().zip(&mut seen[start..]).enumerate() {
                    let mut fresh = all & !*seen;
                    *seen |= all;
                    let word = start + offset;
                    while fresh != 0 {
                        let b = word * 64 + fresh.trailing_zeros() as usize;
                        fresh &= fresh - 1;
                        levels.next[b] = Some(level + 1);
                        levels.open |= self.next[b] > 0;
                        for &(back, _) in &self.matched[b] {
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
                // Strict level monotonicity (`L+3 > L+1`) ensures recursive sends never revisit `b`.
                let mut idx = 0;
                while idx < self.matched[b].len() {
                    let need = want - sent - more;
                    if need == 0 {
                        break;
                    }
                    let (other, cap) = self.matched[b][idx];
                    if levels.first[other] == levels.next[b].map(|level| level + 1) {
                        let limit = cap.min(need);
                        let freed = self.send(levels, tried, other, limit);
                        more += freed;
                        let left = cap - freed;
                        if left == 0 {
                            self.matched[b].swap_remove(idx);
                            continue;
                        }
                        self.matched[b][idx].1 = left;
                    }
                    idx += 1;
                }
                if more > 0 {
                    // Parallel residual entries avoid O(degree) scans on high-fan-in sinks;
                    // `levels` deduplicates visited left vertices and `send` drains all entries.
                    self.matched[b].push((a, more));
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
