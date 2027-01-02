//! Symbolic ownership of logical output tiles, K intervals and ordered
//! reduction slots. No worker or tile list is allocated during planning.

/// Scheduling partition strategy mapping logical `(group, tile)` K-reductions onto persistent
/// physical workers (CTAs or 2-CTA pairs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkPartitionMode {
    /// Ordinary data-parallel assignment: each `(group, tile)` runs its full `[0, k_steps)` on
    /// one worker with zero reduction scratch.
    DataParallel,
    /// Uniform split-K: every `(group, tile)` splits `[0, k_steps)` across `splits` workers.
    EqualSplitK { splits: u32 },
    /// Balanced tail (Stream-K / last-full-wave-plus-remainder): the first `full_wave_tiles`
    /// tiles run data-parallel with zero scratch, and the remaining `tail_tiles` divide their
    /// combined `tail_tiles * k_steps` work into contiguous balanced ranges
    /// `floor(i * T / P) .. floor((i + 1) * T / P)` across `split_workers` workers.
    BalancedTail {
        full_wave_tiles: u32,
        tail_tiles: u32,
        split_workers: u32,
    },
}

/// Equal K ranges used by resident work, split products, and
/// pricing. A complete issue group cannot straddle contributors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitSteps {
    base: u32,
    extra: u32,
    parts: u32,
}

impl SplitSteps {
    pub fn new(steps: u32, parts: u32) -> Option<Self> {
        (parts != 0).then(|| Self::partition(steps, parts))
    }

    fn partition(steps: u32, parts: u32) -> Self {
        Self { base: steps / parts, extra: steps % parts, parts }
    }

    pub fn interval(self, slot: u32) -> Option<std::ops::Range<u32>> {
        if slot >= self.parts { return None; }
        let lo = slot * self.base + slot.min(self.extra);
        Some(lo..lo + self.base + u32::from(slot < self.extra))
    }

    /// Longest walk through worker-strided, tile-major contributions.
    /// Empty planes consume no steps when a fixed split graph replays
    /// a smaller K dimension.
    pub fn longest_worker_steps(self, tiles: u32, workers: u32) -> u64 {
        let waves = |worker: u32| worker_waves(u64::from(tiles) * u64::from(self.parts), workers.into(), worker.into());
        if self.extra == 0 {
            return waves(0) * u64::from(self.base);
        }
        // Split zero gets the first extra step of each tile.
        // Count visits to the extra-step prefix as a difference
        // of two arithmetic floor sums over the worker stride.
        let s = u64::from(self.parts);
        let extra = u64::from(self.extra);
        let stride = u64::from(workers) % s;
        let base = u64::from(self.base);
        (0..workers.min(self.parts)).map(|worker| {
            let n = waves(worker);
            let offset = u64::from(worker);
            let short = floor_sum(n, s, stride, offset + s - extra)
                - floor_sum(n, s, stride, offset);
            n * base + (n - short as u64)
        }).max().unwrap_or(0)
    }

    pub fn complete_groups(self, width: std::num::NonZeroU32) -> u32 {
        let size = width.get();
        self.parts * (self.base / size) + if self.base % size == size - 1 { self.extra } else { 0 }
    }
}

/// A single contiguous contribution. Scratch addresses depend only
/// on the logical contribution, never on arrival order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileWorkItem {
    pub group: u32,
    pub logical_tile: u32,
    pub k_start: u32,
    pub k_count: u32,
    pub contributor_slot: u32,
    pub total_contributors: u32,
    pub partial_slot: Option<u64>,
}

impl TileWorkItem {
    pub const fn owns_epilogue(self) -> bool {
        self.total_contributors != 0 && self.contributor_slot == self.total_contributors - 1
    }

    /// All partial slots in mathematical K order for the one owner of
    /// the final store. Empty work and unsplit tiles do not read scratch.
    pub fn reduction_slots(self) -> Option<std::ops::Range<u64>> {
        let end = self.partial_slot?.checked_add(1)?;
        if !self.owns_epilogue() { return None; }
        Some(end.checked_sub(u64::from(self.total_contributors))?..end)
    }

    pub const fn is_split(self) -> bool {
        self.total_contributors > 1
    }
}

/// Number of waves assigned to this worker. The runtime and the
/// verifier use the same exclusive upper bound, including zero work.
pub const fn worker_waves(tiles: u64, workers: u64, worker: u64) -> u64 {
    if worker >= workers || worker >= tiles {
        0
    } else {
        1 + (tiles - 1 - worker) / workers
    }
}

/// Check a physical allocation by its exclusive end. This also checks
/// clipped K ranges before they become executable work.
pub const fn contains_interval(capacity: u64, start: u64, end: u64) -> bool {
    start < end && end <= capacity
}

/// Disjoint half-open physical intervals may be live at the same
/// execution point. Intersecting intervals require lifetime analysis.
pub const fn disjoint(a0: u64, a1: u64, b0: u64, b1: u64) -> bool {
    a1 <= b0 || b1 <= a0
}

/// Physical workers are clusters. Each iteration projects one
/// cluster-sized tile onto a logical two-dimensional grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PersistentGrid {
    pub op: usize,
    pub tiles: [u32; 2],
    pub cluster: [u32; 2],
    pub group_x: u32,
    pub domain: WorkDomain,
}

impl PersistentGrid {
    pub fn new(
        op: usize, tiles: [u32; 2], group_x: u32, steps: u64,
        grid: [u32; 3], cluster: [u32; 3], unit_ctas: u32,
    ) -> Result<Self, &'static str> {
        let [x, y, z] = cluster;
        if tiles.contains(&0) || group_x == 0 || x == 0 || y == 0 || z != 1
            || grid[1] != y || grid[2] != 1 || !grid[0].is_multiple_of(x)
            || x.checked_mul(y) != Some(unit_ctas)
        {
            return Err("invalid persistent cluster geometry");
        }
        let steps = u32::try_from(steps).map_err(|_| "K depth exceeds the ring cursor")?;
        let domain = WorkDomain::new(tiles[1], tiles[0], steps, grid[0] / x, WorkPartitionMode::DataParallel)?;
        if tiles[0].checked_mul(x).is_none() || tiles[1].checked_mul(y).is_none()
            || domain.longest_worker_steps() > u64::from(u32::MAX)
        {
            return Err("persistent grid or per-worker ring cursor overflow");
        }
        Ok(Self { op, tiles, cluster: [x, y], group_x, domain })
    }

    pub fn logical_grid(self) -> [u32; 3] {
        [self.tiles[0] * self.cluster[0], self.tiles[1] * self.cluster[1], 1]
    }
}

/// The prefix and its remaining work are both expressed in units of
/// logical tiles. An item below the prefix consumes all of K. The tail
/// is one contiguous stream split at complete, integer K steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkDomain {
    tiles: u32,
    group_size: u32,
    steps: u32,
    workers: u32,
    mode: WorkPartitionMode,
}

impl WorkDomain {
    pub fn new(
        groups: u32, group_size: u32, steps: u32, workers: u32, mode: WorkPartitionMode,
    ) -> Result<Self, &'static str> {
        let tiles = groups.checked_mul(group_size).ok_or("logical tile count overflow")?;
        if workers == 0 || steps == 0 {
            return Err("a work domain needs resident workers and positive K depth");
        }
        match mode {
            WorkPartitionMode::EqualSplitK { splits } if splits == 0 || splits > steps =>
                return Err("each split needs at least one complete step"),
            WorkPartitionMode::BalancedTail { full_wave_tiles, tail_tiles, split_workers }
                if full_wave_tiles.checked_add(tail_tiles) != Some(tiles)
                    || !full_wave_tiles.is_multiple_of(workers)
                    || !(1..=workers).contains(&split_workers)
                    || u64::from(split_workers) > u64::from(tail_tiles) * u64::from(steps) =>
                return Err("the stream must follow integral waves and give each participant work"),
            _ => {}
        }
        Ok(Self { tiles, group_size, steps, workers, mode })
    }

    pub const fn tiles(self) -> u32 { self.tiles }
    pub const fn workers(self) -> u32 { self.workers }
    pub const fn steps(self) -> u32 { self.steps }
    pub const fn mode(self) -> WorkPartitionMode { self.mode }

    /// Restrict a capacity schedule to a replay. Logical tile ids keep
    /// their original meaning when the last group shrinks.
    pub fn active(self, limit: u32) -> Self {
        let tiles = self.tiles.min(limit);
        let mode = match self.mode {
            WorkPartitionMode::BalancedTail { full_wave_tiles, split_workers, .. } if tiles > full_wave_tiles => {
                let tail_tiles = tiles - full_wave_tiles;
                WorkPartitionMode::BalancedTail {
                    full_wave_tiles, tail_tiles, split_workers: split_workers.min(tail_tiles.saturating_mul(self.steps)),
                }
            }
            WorkPartitionMode::BalancedTail { .. } => WorkPartitionMode::DataParallel,
            other => other,
        };
        Self { tiles, mode, ..self }
    }

    /// Resolve fresh steering state on every replay, including a zero
    /// prefix. External stage and auxiliary capacities come from the
    /// same header as the kernel's byte offsets.
    pub fn replay(
        self, launch: crate::dynamic_work::WorkLaunch, header: &crate::dynamic_work::DynamicWorkHeader,
        rows: &[crate::dynamic_work::RowKv], stages: &[u32], aux: &[u32],
    ) -> Option<Self> {
        if !header.validate() { return None; }
        let size = launch.source.read(header, rows, stages, aux)?;
        Some(self.active(size.div_ceil(launch.units_per_tile.get())))
    }

    /// Exclusive bound on the ordered partial array. For a balanced
    /// tail, tile t and stream worker w use index t+w, monotone in K.
    /// Each distinct contribution crosses at least one such boundary.
    pub fn partial_slots(self) -> u64 {
        match self.mode {
            WorkPartitionMode::EqualSplitK { splits } if splits > 1 => u64::from(self.tiles) * u64::from(splits),
            WorkPartitionMode::BalancedTail { tail_tiles, split_workers, .. } if split_workers > 1 =>
                u64::from(tail_tiles) + u64::from(split_workers) - 1,
            _ => 0,
        }
    }

    /// Boundary i of P equal intervals in [0, total). Widen before
    /// multiplying since total can already be a product of two u32s.
    fn boundary(total: u64, i: u32, p: u32) -> u64 {
        (u128::from(total) * u128::from(i) / u128::from(p)) as u64
    }

    fn prefix(self) -> (u32, u32) {
        match self.mode {
            WorkPartitionMode::DataParallel => (self.tiles, 1),
            WorkPartitionMode::EqualSplitK { splits } => (self.tiles, splits),
            WorkPartitionMode::BalancedTail { full_wave_tiles, .. } => (full_wave_tiles, 1),
        }
    }

    pub fn prefix_waves(self, worker: u32) -> u64 {
        let (tiles, splits) = self.prefix();
        worker_waves(u64::from(tiles) * u64::from(splits), self.workers.into(), worker.into())
    }

    /// Random access to any worker's wave. Runtime and memory are
    /// constant even when the capacity spans billions of tiles.
    pub fn item(self, worker: u32, wave: u64) -> Option<TileWorkItem> {
        if worker >= self.workers { return None; }
        let k = u64::from(self.steps);
        let prefix = self.prefix_waves(worker);
        let (linear, lo, hi, slot, contributors, address) = if wave < prefix {
            let ordinal = wave * u64::from(self.workers) + u64::from(worker);
            let splits = self.prefix().1;
            let slot = (ordinal % u64::from(splits)) as u32;
            let interval = SplitSteps::partition(self.steps, splits).interval(slot)?;
            ((ordinal / u64::from(splits)) as u32, u64::from(interval.start), u64::from(interval.end),
             slot, splits, ordinal)
        } else {
            let WorkPartitionMode::BalancedTail { full_wave_tiles, tail_tiles, split_workers } = self.mode else {
                return None;
            };
            if worker >= split_workers { return None; }
            let work = u64::from(tail_tiles) * k;
            let first = Self::boundary(work, worker, split_workers);
            let end = Self::boundary(work, worker + 1, split_workers);
            let tile = (first / k).checked_add(wave - prefix)?;
            if tile > (end - 1) / k { return None; }
            let start = tile * k;
            // Inverse of floor(i*T/P) for an individual step x:
            // ceil((x+1)*P/T)-1, including an uneven final tile.
            let owner = |x: u64| ((u128::from(x + 1) * u128::from(split_workers) - 1) / u128::from(work)) as u32;
            let base = owner(start);
            (full_wave_tiles + tile as u32, first.saturating_sub(start), (end - start).min(k),
             worker - base, owner(start + k - 1) - base + 1, tile + u64::from(worker))
        };
        if !contains_interval(k, lo, hi) { return None; }
        Some(TileWorkItem {
            group: linear / self.group_size, logical_tile: linear % self.group_size,
            k_start: lo as u32, k_count: (hi - lo) as u32, contributor_slot: slot,
            total_contributors: contributors, partial_slot: (contributors > 1).then_some(address),
        })
    }

    pub fn longest_worker_steps(self) -> u64 {
        match self.mode {
            WorkPartitionMode::DataParallel => self.prefix_waves(0) * u64::from(self.steps),
            WorkPartitionMode::BalancedTail { full_wave_tiles, tail_tiles, split_workers } =>
                u64::from(full_wave_tiles / self.workers) * u64::from(self.steps)
                    + (u64::from(tail_tiles) * u64::from(self.steps)).div_ceil(u64::from(split_workers)),
            WorkPartitionMode::EqualSplitK { splits } =>
                SplitSteps::partition(self.steps, splits).longest_worker_steps(self.tiles, self.workers),
        }
    }
}

/// Sum floor((a*i + b)/m) over 0..n by exchanging the two axes
/// of the integer lattice. Only the Euclidean remainders are visited.
fn floor_sum(n: u64, m: u64, a: u64, b: u64) -> u128 {
    let (mut n, mut m, mut a, mut b) = (u128::from(n), u128::from(m), u128::from(a), u128::from(b));
    let mut sum = 0;
    while n > 0 {
        sum += n * (n - 1) / 2 * (a / m) + n * (b / m);
        a %= m;
        b %= m;
        let top = a * n + b;
        if top < m { break; }
        n = top / m;
        b = top % m;
        std::mem::swap(&mut m, &mut a);
    }
    sum
}

/// Enumerates the canonical non-dominated persistent work partition candidates for pricing
/// (`DataParallel`, `BalancedTail` over the final partial wave, CUTLASS last-full-wave-plus-remainder
/// `BalancedTail`, and bounded `EqualSplitK` when `total_tiles < resident_workers`).
pub fn persistent_work_candidates(
    groups: u32,
    tiles_per_group: u32,
    k_steps: u32,
    resident_workers: u32,
    min_k_steps_per_split: u32,
) -> Vec<WorkPartitionMode> {
    let mut out = vec![WorkPartitionMode::DataParallel];
    let Some(total_tiles) = groups.checked_mul(tiles_per_group) else {
        return out;
    };
    if total_tiles == 0 || k_steps == 0 || resident_workers <= 1 {
        return out;
    }
    let min_k = min_k_steps_per_split.max(1);
    let rem = total_tiles % resident_workers;
    if rem > 0 && u64::from(rem) * u64::from(k_steps) >= u64::from(resident_workers) * u64::from(min_k) {
        let full = total_tiles - rem;
        out.push(WorkPartitionMode::BalancedTail {
            full_wave_tiles: full,
            tail_tiles: rem,
            split_workers: resident_workers,
        });
        if full >= resident_workers {
            let folded_tail = rem + resident_workers;
            let folded_full = total_tiles - folded_tail;
            out.push(WorkPartitionMode::BalancedTail {
                full_wave_tiles: folded_full,
                tail_tiles: folded_tail,
                split_workers: resident_workers,
            });
        }
    }
    if total_tiles < resident_workers {
        let max_splits = (resident_workers / total_tiles).min(k_steps / min_k);
        let mut s = 2u32;
        while s <= max_splits {
            out.push(WorkPartitionMode::EqualSplitK { splits: s });
            let Some(next) = s.checked_mul(2) else { break };
            s = next;
        }
    }
    out
}
