//! The work a launch does, counted as its clusters run (`#![forbid(unsafe_code)]`).
//!
//! What nvgpu-lean counts of a launch on its interpreter (`NV.Bounds.Work`, which `NV.Bounds.launchBound` charges the
//! part's capacities for): the distinct global bytes it reads and writes, those it reads before writing them (what may
//! come from DRAM), the shared-memory bytes the threads and the asynchronous agents move, the bytes tensor copies read,
//! and the tensor cores' multiply-adds by the width of their inputs. The work is the program's own: padded tiles'
//! products and every byte it moves count.
//!
//! Each count is of what the machine sees move, so it is at most what nvgpu-lean counts and the bound it gives holds:
//! the shared bytes `tcgen05.cp` moves into tensor memory are not counted.

use std::collections::BTreeMap;

use super::values::{LANES, lanes};
use super::BUFFER_SHIFT;

/// What a launch did (`NV.Bounds.Work`).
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
}

/// Where a tensor map's elements lie in its buffer (`TmaTiledSpec`): `dims` elements along each dimension, innermost
/// first, each step along dimension `i > 0` `strides[i - 1]` bytes on, a copy taking a box of `boxes` elements at
/// coordinates whose elements past `dims` it fills rather than reads.
#[derive(Debug, Clone)]
pub(crate) struct MapGeometry {
    pub(crate) buffer: usize,
    pub(crate) rank: usize,
    pub(crate) dims: [u64; 5],
    pub(crate) strides: [u64; 4],
    pub(crate) boxes: [u32; 5],
    pub(crate) element_bytes: u64,
}

/// Bits of one page of byte sets, a byte each.
const PAGE_WORDS: usize = 64;
const PAGE_BYTES: u64 = PAGE_WORDS as u64 * 64;

/// The bytes of one page that the launch read and wrote.
#[derive(Debug, Clone)]
struct Page {
    read: [u64; PAGE_WORDS],
    written: [u64; PAGE_WORDS],
}

/// The counting of one launch's work, its clusters one after another.
#[derive(Debug, Default)]
pub(crate) struct Tally {
    work: EmittedWork,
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

    /// `bytes` at global address `at` are read, written, or both, as a lane's request does.
    pub(crate) fn global(&mut self, at: u64, bytes: u64, (reads, writes): (bool, bool)) {
        let Some(buffer) = (at >> BUFFER_SHIFT).checked_sub(1) else { return };
        let offset = at & ((1 << BUFFER_SHIFT) - 1);
        self.span(buffer as usize, offset..offset + bytes, (reads, writes));
    }

    /// The lanes of `mask` request `bytes` each at the addresses `at` has for them.
    pub(crate) fn requests(&mut self, mask: u32, at: &[u64; LANES], bytes: u64, access: (bool, bool)) {
        for lane in lanes(mask) {
            self.global(at[lane], bytes, access);
        }
    }

    fn span(&mut self, buffer: usize, span: std::ops::Range<u64>, (reads, writes): (bool, bool)) {
        let mut at = span.start;
        while at < span.end {
            let page = self.pages.entry((buffer, at / PAGE_BYTES)).or_insert_with(|| {
                Box::new(Page { read: [0; PAGE_WORDS], written: [0; PAGE_WORDS] })
            });
            let end = span.end.min((at / PAGE_BYTES + 1) * PAGE_BYTES);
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

    pub(crate) fn shared(&mut self, bytes: u64) {
        self.work.shared_bytes += bytes;
    }

    pub(crate) fn products(&mut self, bits: u32, macs: u64) {
        *self.work.macs.entry(bits).or_default() += macs;
    }

    /// A tensor copy through map `param` of the box at `coords`, innermost first, which brings `box_bytes` to shared
    /// memory: each of its rows within the map's dimensions is read.
    pub(crate) fn tensor_copy(&mut self, param: usize, coords: &[i64], box_bytes: u64) -> Result<(), String> {
        self.work.shared_bytes += box_bytes;
        let map = self.maps.get(&param).ok_or_else(|| format!("parameter {param} is no tensor map the launch knows"))?.clone();
        // The row's elements within the innermost dimension.
        let first = coords[0].max(0);
        let last = (coords[0] + i64::from(map.boxes[0])).min(map.dims[0] as i64);
        if first >= last {
            return Ok(());
        }
        let row = (first as u64 * map.element_bytes)..(last as u64 * map.element_bytes);
        // Per outer dimension: the box's extent, where it starts, the step between its elements, and its extent.
        let outer: Vec<(u64, i64, u64, u64)> = (1..map.rank)
            .map(|dim| (u64::from(map.boxes[dim]), coords[dim], map.strides[dim - 1], map.dims[dim]))
            .collect();
        let rows: u64 = outer.iter().map(|(size, ..)| size).product();
        for nth in 0..rows {
            let (mut place, mut left, mut inside) = (0, nth, true);
            for &(size, start, stride, extent) in &outer {
                let at = start + (left % size) as i64;
                left /= size;
                match u64::try_from(at).ok().filter(|at| *at < extent) {
                    Some(at) => place += at * stride,
                    None => inside = false,
                }
            }
            if inside {
                self.work.tma_bytes += row.end - row.start;
                self.span(map.buffer, place + row.start..place + row.end, (true, false));
            }
        }
        Ok(())
    }
}
