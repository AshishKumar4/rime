//! The work a launch does, counted as its clusters run (`#![forbid(unsafe_code)]`).
//!
//! What nvgpu-lean counts of a launch on its interpreter (`NV.Bounds.Work`, which `NV.Bounds.launchBound` charges the
//! part's capacities for): the distinct global bytes it reads and writes, those it reads before writing them (what may
//! come from DRAM), the shared-memory bytes the threads and the asynchronous agents move (including `tcgen05.cp`
//! scale-factor copies at 512 B/CTA matching `NV.Async.Tcgen05.Cp.op` and `NV.Bounds.Count.add`), the bytes tensor
//! copies read, and the tensor cores' multiply-adds by the width of their inputs. The work is the program's own: padded
//! tiles' products and every byte it moves count.
//!
//! Beside it, what Little's law asks of the plain global loads (`ld.global`): each 32-byte sector one of them is the
//! first of the launch to read leaves an L2 slice for its SM, and its warp holds the load in flight until it reads what
//! the load brings. So the sectors plain loads read first, and the most sectors one CTA's warps have in flight, bound
//! how fast the loads can go whatever the memory's bandwidth.

use std::collections::{BTreeMap, BTreeSet};

use super::BUFFER_SHIFT;
use super::values::{LANES, lanes};

/// What a launch did (`NV.Bounds.Work`), and what its plain loads keep in flight.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmittedWork {
    /// Distinct global bytes read, and written.
    pub read_bytes: u64,
    pub write_bytes: u64,
    /// Distinct global bytes read before the launch wrote them: what may come from DRAM.
    pub dram_candidates: u64,
    pub shared_bytes: u64,
    /// The global bytes tensor copies read.
    pub tma_bytes: u64,
    /// Multiply-adds by the bits of an input element.
    pub macs: BTreeMap<u32, u64>,
    /// Of the 4-bit multiply-adds, those issued at depth 96.
    pub macs_4_k96: u64,
    /// The 32-byte sectors a plain global load is the first of the launch to read.
    pub load_sectors: u64,
    /// The most sectors of plain global loads one CTA has in flight: over its warps, the most each issued that it had
    /// not read the results of.
    pub load_sectors_in_flight: u64,
    /// The global bytes stores carry into shared memory through registers inside loops, each a load's value as it came
    /// from rows `cp.async` can copy: bytes registers hold a lane's few of at a time, where an asynchronous copy (TMA
    /// from Hopper on) keeps many in flight and leaves the registers to the products (row 20063).
    pub staged_bytes: u64,
}

/// Single shared-memory request-accounting model matching `NV.Bounds.Count.add` (`space == 1`)
/// in `nvgpu-lean` across thread loads/stores/atomics, `ldmatrix`/`stmatrix`, `wgmma`/`tcgen05.mma`,
/// `tcgen05.cp` (`32x128b.warpx4` 512 B/CTA), and TMA bulk/tensor copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SharedRequest {
    Lanes { bytes_per_lane: u32, active_lanes: u32 },
    Matrix8x8 { matrices: u32 },
    TensorOperands { span_bytes: u64, ctas: u32 },
    Tcgen05ScaleCopy { bytes_per_cta: u64, ctas: u32 },
    BulkCopy { bytes: u64, ctas: u32 },
}

impl SharedRequest {
    /// Shared-memory bytes moved by one execution of this request across its participating lanes/CTAs.
    pub(crate) const fn bytes(self) -> u64 {
        match self {
            Self::Lanes { bytes_per_lane, active_lanes } => {
                (bytes_per_lane as u64) * (active_lanes as u64)
            }
            Self::Matrix8x8 { matrices } => 128 * (matrices as u64),
            Self::TensorOperands { span_bytes, ctas } => span_bytes * (ctas as u64),
            Self::Tcgen05ScaleCopy { bytes_per_cta, ctas } => bytes_per_cta * (ctas as u64),
            Self::BulkCopy { bytes, ctas } => bytes * (ctas as u64),
        }
    }
}

/// How a request touches global memory (`NV.Bounds.Count.add`): an atomic reads what it changes; a reduction, like a
/// store, only writes; a plain load is a thread's own, an asynchronous copy's an agent's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Global {
    Load,
    Copy,
    Store,
    Atomic,
}

/// Where a tensor map's elements lie in its buffer (`TmaTiledSpec`): `dims` elements along each dimension, innermost
/// first, each step along dimension `i > 0` `strides[i - 1]` bytes on, a copy taking a box of `counts` elements at
/// coordinates whose elements past `dims` it fills rather than reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MapGeometry {
    pub(crate) buffer: usize,
    pub(crate) rank: usize,
    pub(crate) dims: [u64; 5],
    strides: [u64; 4],
    counts: [u32; 5],
    steps: [u32; 5],
    global_bits: u64,
    shared_unit: (u32, u32),
}

impl MapGeometry {
    pub(crate) fn new(buffer: usize, spec: &crate::codegen::tma::TmaTiledSpec) -> Result<Self, String> {
        let rank = spec.rank as usize;
        let traversal = crate::codegen::tma::transfer(spec.data_type, spec.interleave, rank, spec.box_dim, spec.element_stride)
            .map_err(|e| format!("tensor map traversal: {e:?}"))?;
        Ok(Self {
            buffer, rank, dims: spec.global_dim, strides: spec.global_stride_bytes,
            counts: traversal.counts, steps: traversal.steps, global_bits: spec.data_type.global_bits(),
            shared_unit: spec.data_type.shared_unit(),
        })
    }

    /// Visit packed global spans, returning the corresponding shared
    /// bytes after clipping. Padding belongs only to the shared side.
    pub(crate) fn visit_spans(
        self, coords: &[i64], mut visit: impl FnMut(std::ops::Range<u64>),
    ) -> Result<u64, String> {
        if coords.len() != self.rank {
            return Err("tensor map coordinate rank mismatch".into());
        }
        let rows: u64 = self.counts[1..self.rank].iter().copied().map(u64::from).product();
        let column = |index: u32| coords[0] + i64::from(index) * i64::from(self.steps[0]);
        let last = self.dims[0] as i64;
        let mut shared = 0;
        let (elements, bytes) = self.shared_unit;
        'rows: for nth in 0..rows {
            let (mut place, mut left) = (0u64, nth);
            for (axis, &start) in coords.iter().enumerate().skip(1) {
                let size = u64::from(self.counts[axis]);
                let at = start + (left % size) as i64 * i64::from(self.steps[axis]);
                left /= size;
                if at < 0 || at as u64 >= self.dims[axis] {
                    continue 'rows;
                }
                place = (at as u64).checked_mul(self.strides[axis - 1])
                    .and_then(|off| place.checked_add(off)).ok_or("tensor map row address overflow")?;
            }
            let first_byte = |c: i64| c as u64 * self.global_bits / 8;
            let after = |c: i64| (c as u64 * self.global_bits).div_ceil(8);
            let offset = |byte: u64| place.checked_add(byte).ok_or("tensor map element address overflow");
            let mut live = 0;
            if self.steps[0] == 1 {
                let first = column(0).max(0);
                let end = column(self.counts[0]).min(last);
                if first < end {
                    live = (end - first) as u32;
                    visit(offset(first_byte(first))?..offset(after(end))?);
                }
            } else {
                // Adjacent packed fields can share a byte. Count that
                // byte once even if both fields were selected.
                let mut cursor = 0;
                for i in 0..self.counts[0] {
                    let col = column(i);
                    if (0..last).contains(&col) {
                        live += 1;
                        let first = cursor.max(first_byte(col));
                        cursor = after(col + 1);
                        if first < cursor { visit(offset(first)?..offset(cursor)?); }
                    }
                }
            }
            shared += u64::from(live.div_ceil(elements) * bytes);
        }
        Ok(shared)
    }
}

/// Bits of one page of byte sets, a byte each.
const PAGE_WORDS: usize = 64;
const PAGE_BYTES: u64 = PAGE_WORDS as u64 * 64;
/// What one L2 trip brings an SM.
pub(crate) const SECTOR_BYTES: u64 = 32;
const PAGE_SECTORS: usize = (PAGE_BYTES / SECTOR_BYTES) as usize;

/// The bytes of one page that the launch read and wrote, and its sectors read.
#[derive(Debug, Clone)]
struct Page {
    read: [u64; PAGE_WORDS],
    written: [u64; PAGE_WORDS],
    sectors: [u64; PAGE_SECTORS / 64],
}

/// A warp's plain global loads in flight: sectors by the load, their sum, and the most that sum came to.
#[derive(Debug, Default)]
struct Flight {
    loads: BTreeMap<usize, u64>,
    sectors: u64,
    most: u64,
}

/// The counting of one launch's work, its clusters one after another.
#[derive(Debug, Default)]
pub(crate) struct Tally {
    work: EmittedWork,
    /// Of the cluster running, by CTA and warp.
    flights: BTreeMap<(usize, usize), Flight>,
    /// By buffer and page.
    pages: BTreeMap<(usize, u64), Box<Page>>,
    /// By the index of the parameter that is the map.
    maps: BTreeMap<usize, MapGeometry>,
}

impl Tally {
    pub(crate) fn new(maps: BTreeMap<usize, MapGeometry>) -> Self {
        Self { maps, ..Self::default() }
    }

    pub(crate) fn work(self) -> EmittedWork {
        self.work
    }

    /// `bytes` at global address `at` are requested.
    pub(crate) fn global(&mut self, at: u64, bytes: u64, how: Global) {
        let Some(buffer) = (at >> BUFFER_SHIFT).checked_sub(1) else { return };
        let offset = at & ((1 << BUFFER_SHIFT) - 1);
        self.span(buffer as usize, offset..offset + bytes, how);
    }

    /// The lanes of `mask` request `bytes` each at the addresses `at` has for them.
    pub(crate) fn requests(&mut self, mask: u32, at: &[u64; LANES], bytes: u64, how: Global) {
        for lane in lanes(mask) {
            self.global(at[lane], bytes, how);
        }
    }

    /// Warp `warp` loads `bytes` a lane at the addresses `at` from the load at `pc`, whose sectors go in flight.
    pub(crate) fn plain_load(&mut self, warp: (usize, usize), pc: usize, at: &[u64], bytes: u64) {
        let sectors: BTreeSet<u64> =
            at.iter().flat_map(|at| at / SECTOR_BYTES..(at + bytes).div_ceil(SECTOR_BYTES)).collect();
        for at in at {
            self.global(*at, bytes, Global::Load);
        }
        let flight = self.flights.entry(warp).or_default();
        *flight.loads.entry(pc).or_default() += sectors.len() as u64;
        flight.sectors += sectors.len() as u64;
        flight.most = flight.most.max(flight.sectors);
    }

    /// Warp `warp` reads what the load at `pc` brought: every issue of it has landed.
    pub(crate) fn load_read(&mut self, warp: (usize, usize), pc: usize) {
        if let Some(flight) = self.flights.get_mut(&warp)
            && let Some(sectors) = flight.loads.remove(&pc)
        {
            flight.sectors -= sectors;
        }
    }

    /// The cluster ran: each of its CTAs had at most its warps' most in flight at once.
    pub(crate) fn cluster_ran(&mut self) {
        let mut ctas: BTreeMap<usize, u64> = BTreeMap::new();
        for ((c, _), flight) in std::mem::take(&mut self.flights) {
            *ctas.entry(c).or_default() += flight.most;
        }
        let most = ctas.into_values().max().unwrap_or(0);
        self.work.load_sectors_in_flight = self.work.load_sectors_in_flight.max(most);
    }

    fn span(&mut self, buffer: usize, span: std::ops::Range<u64>, how: Global) {
        let reads = matches!(how, Global::Load | Global::Copy | Global::Atomic);
        let writes = matches!(how, Global::Store | Global::Atomic);
        let mut at = span.start;
        while at < span.end {
            let page = self.pages.entry((buffer, at / PAGE_BYTES)).or_insert_with(|| {
                Box::new(Page { read: [0; PAGE_WORDS], written: [0; PAGE_WORDS], sectors: [0; PAGE_SECTORS / 64] })
            });
            let end = span.end.min((at / PAGE_BYTES + 1) * PAGE_BYTES);
            if reads {
                for sector in (at % PAGE_BYTES) / SECTOR_BYTES..((end - 1) % PAGE_BYTES) / SECTOR_BYTES + 1 {
                    let (word, bit) = (sector as usize / 64, sector % 64);
                    if page.sectors[word] >> bit & 1 == 0 && how == Global::Load {
                        self.work.load_sectors += 1;
                    }
                    page.sectors[word] |= 1 << bit;
                }
            }
            while at < end {
                let bit = at % 64;
                let count = (64 - bit).min(end - at);
                let bits = (u64::MAX >> (64 - count)) << bit;
                let word = (at / 64) as usize % PAGE_WORDS;
                if reads {
                    let fresh = bits & !page.read[word];
                    self.work.read_bytes += u64::from(fresh.count_ones());
                    self.work.dram_candidates += u64::from((fresh & !page.written[word]).count_ones());
                    page.read[word] |= bits;
                }
                if writes {
                    self.work.write_bytes += u64::from((bits & !page.written[word]).count_ones());
                    page.written[word] |= bits;
                }
                at += count;
            }
        }
    }

    pub(crate) fn record_shared(&mut self, request: SharedRequest) {
        self.work.shared_bytes += request.bytes();
    }

    pub(crate) fn staged(&mut self, bytes: u64) {
        self.work.staged_bytes += bytes;
    }

    pub(crate) fn products(&mut self, bits: u32, k: u32, macs: u64) {
        *self.work.macs.entry(bits).or_default() += macs;
        if (bits, k) == (4, 96) {
            self.work.macs_4_k96 += macs;
        }
    }

    /// A TMA box of the map of parameter `param` at `coords`: loaded (`Global::Copy`, replicated
    /// into `target_ctas` destination CTAs on multicast), stored (`Global::Store`), or added into
    /// (`Global::Atomic`).
    pub(crate) fn tensor_copy(
        &mut self,
        param: usize,
        coords: &[i64],
        box_bytes: u64,
        target_ctas: u32,
        how: Global,
    ) -> Result<(), String> {
        // Loads zero-fill OOB pieces into shared memory across every target CTA (`NV.Async.loadCopy`);
        // stores and reductions filter OOB pieces before reading shared memory (`NV.Async.storeCopy`).
        if matches!(how, Global::Copy) {
            self.record_shared(SharedRequest::BulkCopy { bytes: box_bytes, ctas: target_ctas });
        }
        let map = self.maps.get(&param).ok_or_else(|| format!("parameter {param} is no tensor map the launch knows"))?;
        let map = *map;
        let in_bounds_bytes = map.visit_spans(coords, |span| {
            self.work.tma_bytes += span.end - span.start;
            self.span(map.buffer, span, how);
        })?;
        if !matches!(how, Global::Copy) && in_bounds_bytes > 0 {
            self.record_shared(SharedRequest::BulkCopy { bytes: in_bounds_bytes, ctas: 1 });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_fp6_store_accounts_global_bits_and_shared_bytes_independently() {
        use crate::codegen::tma::{derive_tma_2d_plan, TmaDataType};
        let spec = derive_tma_2d_plan(2, 128, true, 2, 128,
            TmaDataType::U6x16Align16B, rime_facts::TargetSm::Sm100a).unwrap().spec;
        let map = MapGeometry::new(0, &spec).unwrap();
        for (coord, global, shared) in [([0,0], 192, 256), ([0,1], 96, 128),
                                       ([64,1], 48, 64), ([-32,1], 72, 96), ([0,2], 0, 0)] {
            let mut tally = Tally::new(BTreeMap::from([(0, map)]));
            tally.tensor_copy(0, &coord, 256, 1, Global::Store).unwrap();
            let work = tally.work();
            assert_eq!((work.tma_bytes, work.shared_bytes), (global, shared));
        }
    }

    #[test]
    fn packed_map_spans_clip_in_global_bytes() {
        use crate::codegen::tma::{derive_tma_2d_plan, TmaDataType};
        for (dtype, width) in [(TmaDataType::U4x16Align16B, 64u64), (TmaDataType::U6x16Align16B, 96)] {
            let mut spec = derive_tma_2d_plan(3, 128, true, 2, 128, dtype, rime_facts::TargetSm::Sm100a).unwrap().spec;
            spec.element_stride[0] = 2;
            let map = MapGeometry::new(0, &spec).unwrap();
            let mut spans = Vec::new();
            map.visit_spans(&[0, 1], |range| spans.push(range)).unwrap();
            assert_eq!(spans, [width..2 * width, 2 * width..3 * width]);
            spans.clear();
            map.visit_spans(&[64, 2], |range| spans.push(range)).unwrap();
            assert_eq!(spans.first(), Some(&(2 * width + width / 2..3 * width)));
            assert_eq!(spans.len(), 1);
        }
    }

    #[test]
    fn tensor_traversal_uses_absolute_coordinates_and_clips_each_dimension() {
        let map = MapGeometry {
            buffer: 0, rank: 3, dims: [16, 7, 4, 1, 1], strides: [64, 448, 0, 0],
            counts: [4, 3, 2, 1, 1], steps: [2, 3, 2, 1, 1], global_bits: 32, shared_unit: (1, 4),
        };
        let mut addresses = Vec::new();
        map.visit_spans(&[-1, 2, 1], |range| addresses.push(range)).unwrap();
        let mut expected = Vec::new();
        for z in [1, 3] {
            for y in [2, 5] {
                for x in [1, 3, 5] {
                    let start = z * 448 + y * 64 + x * 4;
                    expected.push(start..start + 4);
                }
            }
        }
        assert_eq!(addresses, expected);
    }
}
