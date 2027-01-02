//! Checked physical layout of one logical PJRT shape. Offsets are relative
//! to the allocation's lowest byte. A signed stride may put element zero
//! above it. Tiles split trailing physical axes, outer coordinates first.

mod transfer;
pub use transfer::{LayoutKernels, LayoutTransfer};

use crate::abi::pjrt_abi;
use crate::options;
use crate::program::Shape;
use crate::Error;

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Layout {
    pub order: Option<Vec<usize>>,
    pub strides: Vec<i64>,
    pub tile_dims: Vec<i64>,
    pub tile_sizes: Vec<usize>,
    pub(crate) physical: Vec<u64>,
    tile_bounds: Vec<u64>,
    element_bits: u32,
    tail_alignment: u64,
    span: Option<usize>,
    pub origin: usize,
}

/// The live rectangle of a bounded tensor in physical order. Source and
/// destination have the same minor-to-major order, but independent bounds.
/// The inner contiguous dimensions collapse into one run per outer index.
pub struct ActiveRuns {
    axes: Vec<Axis>,
    length: usize,
    next: Option<(usize, usize)>,
    bytes: usize,
}

struct Axis {
    index: usize,
    live: usize,
    source: usize,
    target: usize,
}

impl ActiveRuns {
    pub fn destination_bytes(&self) -> usize { self.bytes }
}

impl Iterator for ActiveRuns {
    type Item = (usize, usize, usize);

    fn next(&mut self) -> Option<Self::Item> {
        let (from, to) = self.next.take()?;
        let (mut src, mut dst) = (from, to);
        for axis in &mut self.axes {
            if axis.index + 1 < axis.live {
                axis.index += 1;
                self.next = Some((src + axis.source, dst + axis.target));
                break;
            }
            src -= axis.index * axis.source;
            dst -= axis.index * axis.target;
            axis.index = 0;
        }
        Some((from, to, self.length))
    }
}

impl Layout {
    /// Called after the live extents have been checked against both shapes.
    pub fn active_runs(&self, src: &Shape, dst: &Shape, live: &[u64]) -> ActiveRuns {
        let mut runs = ActiveRuns { axes: Vec::new(), length: src.element.bytes(), next: None, bytes: dst.bytes() };
        if live.contains(&0) { return runs; }
        runs.next = Some((0, 0));
        let (mut source, mut target) = (runs.length, runs.length);
        for i in 0..live.len() {
            let d = self.order.as_ref().map_or(live.len() - 1 - i, |order| order[i]);
            let n = live[d] as usize;
            if runs.length == source && source == target {
                runs.length *= n;
            } else if n > 1 {
                runs.axes.push(Axis { index: 0, live: n, source, target });
            }
            source *= src.dims[d] as usize;
            target *= dst.dims[d] as usize;
        }
        runs
    }

    pub fn dense(order: Option<Vec<usize>>) -> Self {
        Self { order: order.filter(|p| !options::is_canonical_minor_to_major(p)), ..Self::default() }
    }

    pub fn strided(shape: &Shape, strides: &[i64]) -> Result<Self, Error> {
        let dims = &shape.dims;
        let span = pjrt_abi::validate_strided_span(shape.element.bytes(), dims, strides).map_err(|e| {
            Error::invalid(format!("strides {strides:?} for {dims:?}: {e:?}"))
        })?;
        if span.empty {
            return Ok(Self::default());
        }
        let mut order = Vec::with_capacity(dims.len());
        let mut next = shape.element.bytes() as i64;
        loop {
            let follows = |d: &usize| strides[*d] == next && !order.contains(d);
            let Some(d) = (0..dims.len()).filter(follows).min_by_key(|&d| dims[d]) else { break };
            order.push(d);
            next *= dims[d] as i64;
        }
        if dims.iter().enumerate().all(|(d, &n)| n == 1 || order.contains(&d)) {
            for d in (0..dims.len()).rev() {
                if !order.contains(&d) { order.push(d); }
            }
            return Ok(Self::dense(Some(order)));
        }
        Ok(Self {
            strides: strides.to_vec(),
            span: Some(span.total_bytes),
            origin: span.min_offset.unsigned_abs() as usize,
            ..Self::default()
        })
    }

    /// A source can broadcast a byte range. Every destination must have
    /// disjoint element intervals. Two indices overlap iff a nonzero
    /// difference vector gives an absolute offset below the element size.
    pub fn destination(shape: &Shape, strides: &[i64]) -> Result<Self, Error> {
        let layout = Self::strided(shape, strides)?;
        if layout.strides.is_empty() { return Ok(layout); }
        let overlap = || Error::invalid("overlapping destination byte strides");
        if layout.bytes(shape) < shape.bytes() { return Err(overlap()); }
        let mut axes: Vec<_> = strides.iter().zip(&shape.dims)
            .filter(|&(_, &n)| n > 1)
            .map(|(&s, &n)| (i128::from(s.unsigned_abs()), i128::from(n - 1)))
            .collect();
        axes.sort_unstable();
        let width = shape.element.bytes() as i128;
        let mut span = width;
        let mut separated = true;
        for &(stride, limit) in &axes {
            if stride < width { return Err(overlap()); }
            separated &= stride >= span;
            span += stride * limit;
        }
        // Only interleaved axes need the exact search. Prune an entire
        // branch when all smaller strides together cannot reach zero.
        fn aliases(axes: &[(i128, i128)], span: i128, delta: i128, moved: bool) -> bool {
            let Some((&(s, n), rest)) = axes.split_last() else { return moved };
            let reach = span - s * n;
            let start = (delta - reach).div_euclid(s) + 1;
            let end = (delta + reach - 1).div_euclid(s);
            (start.max(if moved { -n } else { 0 })..=end.min(n))
                .any(|i| aliases(rest, reach, delta - s * i, moved || i != 0))
        }
        if !separated && aliases(&axes, span, 0, false) { return Err(overlap()); }
        Ok(layout)
    }

    pub fn tiled(shape: &Shape, order: &[i64], sizes: &[usize], tiles: &[i64]) -> Result<Self, Error> {
        let mut layout = Self::dense(options::validate_minor_to_major(order, shape.dims.len())?);
        if sizes.is_empty() { return Ok(layout); }
        let mut physical: Vec<_> = order.iter().rev().map(|&d| shape.dims[d as usize]).collect();
        let mut remaining = tiles;
        for &rank in sizes {
            if rank == 0 || rank > physical.len() || rank > remaining.len() {
                return Err(Error::invalid("invalid tile rank"));
            }
            let (tile, rest) = remaining.split_at(rank);
            remaining = rest;
            let first = physical.len() - rank;
            for (i, &size) in tile.iter().enumerate() {
                if size <= 0 { return Err(Error::invalid("nonpositive tile dimension")); }
                layout.tile_bounds.push(physical[first + i]);
                physical[first + i] = physical[first + i].div_ceil(size as u64);
                physical.push(size as u64);
            }
        }
        let bytes = physical.iter().try_fold(shape.element.bytes() as u64, |a, &n| a.checked_mul(n))
            .filter(|&n| n <= isize::MAX as u64)
            .ok_or_else(|| Error::invalid("tiled buffer exceeds address space"))?;
        layout.tile_dims = tiles.to_vec();
        layout.tile_sizes = sizes.to_vec();
        layout.physical = physical;
        layout.span = Some(bytes as usize);
        Ok(layout)
    }

    /// Restore the pre-tile dimensions in reverse order. Interleaving
    /// each quotient with its remainder makes their merge a reshape.
    pub(crate) fn untile(&self) -> impl Iterator<Item = &[u64]> {
        let mut at = self.tile_bounds.len();
        self.tile_sizes.iter().rev().map(move |&rank| {
            at -= rank;
            &self.tile_bounds[at..at + rank]
        })
    }

    pub fn bytes(&self, shape: &Shape) -> usize {
        self.span.unwrap_or_else(|| shape.bytes())
    }

    pub fn dense_storage(&self) -> bool { self.span.is_none() }

    pub fn packed(mut self, shape: &Shape, bits: u32, align: u64) -> Result<Self, Error> {
        self.element_bits = bits;
        if align > 1 { self.tail_alignment = align; }
        let bytes = shape.element.bytes();
        let full = bytes as u32 * 8;
        let bits = if bits == 0 { full } else { bits };
        if bits != full && (bits != shape.element.width() || bits >= 8 || !8u32.is_multiple_of(bits)) {
            return Err(Error::invalid(format!("{} cannot be stored in {bits} bits", shape.element)));
        }
        if bits == full && (align == 1 || bytes == 0) { return Ok(self); }
        let count = (self.bytes(shape) / bytes) as u64;
        let padded = count.checked_next_multiple_of(align)
            .and_then(|n| n.checked_mul(u64::from(bits)))
            .ok_or_else(|| Error::invalid("packed storage span overflow"))?;
        self.span = Some(padded.div_ceil(8) as usize);
        Ok(self)
    }

    pub fn is_packed(&self) -> bool { (1..8).contains(&self.element_bits) }

    /// XLA LayoutProto and Layout::Print describe compact minor-to-major
    /// dimensions with optional tiles. PJRT's raw byte strides can encode
    /// strictly more placements than either representation.
    pub fn xla(&self, space: crate::program::Space) -> Result<options::BoundaryLayout, Error> {
        if !self.strides.is_empty() {
            return Err(Error::unimplemented(format!(
                "XLA layout cannot encode byte strides {:?}. Use PJRT_Buffer_GetMemoryLayout", self.strides,
            )));
        }
        let mut dims = self.tile_dims.iter().copied();
        let tiles = self.tile_sizes.iter().map(|&size| dims.by_ref().take(size).collect()).collect();
        Ok(options::BoundaryLayout {
            order: self.order.clone(),
            tiles,
            element_bits: self.element_bits,
            tail_alignment: self.tail_alignment,
            space: (space == crate::program::Space::PinnedHost).then_some(space),
        })
    }

    /// Sub-byte elements are low-bit first. Computation uses one
    /// byte per element, preserving all payload bits.
    pub fn convert(&self, dst: &Self, shape: &Shape, data: &[u8], result: &mut [u8]) {
        self.runs(dst, shape, |from, to, n| {
            if !self.is_packed() && !dst.is_packed() {
                result[to..to + n].copy_from_slice(&data[from..from + n]);
                return;
            }
            for i in 0..n {
                let value = if !self.is_packed() {
                    data[from + i]
                } else {
                    let bit = (from + i) * self.element_bits as usize;
                    (data[bit / 8] >> (bit % 8)) & ((1 << self.element_bits) - 1)
                };
                if !dst.is_packed() {
                    result[to + i] = value;
                } else {
                    let bit = (to + i) * dst.element_bits as usize;
                    let mask = ((1u8 << dst.element_bits) - 1) << (bit % 8);
                    let slot = &mut result[bit / 8];
                    *slot = (*slot & !mask) | ((value << (bit % 8)) & mask);
                }
            }
        });
    }

    /// Split the suffix named by each tile into outer and inner
    /// coordinates. Host offsets and symbolic kernel indices use the
    /// same physical extents and axis order.
    fn physical_coords<C: Clone>(
        &self, index: &[C], scratch: &mut Vec<C>, split: impl Fn(C, u64) -> (C, C),
    ) {
        scratch.clear();
        match &self.order {
            None => scratch.extend_from_slice(index),
            Some(order) => scratch.extend(order.iter().rev().map(|&d| index[d].clone())),
        }
        let mut tiles = self.tile_dims.iter();
        for &n in &self.tile_sizes {
            for d in scratch.len() - n..scratch.len() {
                let (outer, inner) = split(scratch[d].clone(), *tiles.next().unwrap() as u64);
                scratch[d] = outer;
                scratch.push(inner);
            }
        }
    }

    fn offset(&self, shape: &Shape, index: &[u64], scratch: &mut Vec<u64>) -> usize {
        if !self.strides.is_empty() {
            let delta: i64 = index.iter().zip(&self.strides).map(|(&n, &s)| n as i64 * s).sum();
            return (self.origin as i64 + delta) as usize;
        }
        if self.tile_sizes.is_empty() {
            let linear = |acc, d: usize| acc * shape.dims[d] + index[d];
            let i = match &self.order {
                Some(order) => order.iter().rev().copied().fold(0, linear),
                None => (0..index.len()).fold(0, linear),
            };
            return i as usize * shape.element.bytes();
        }
        self.physical_coords(index, scratch, |i, n| (i / n, i % n));
        let i = scratch.iter().zip(&self.physical).fold(0, |acc, (&c, &extent)| acc * extent + c);
        i as usize * shape.element.bytes()
    }

    /// Visit maximal contiguous runs without retaining an entry per element.
    pub fn runs(&self, dst: &Self, shape: &Shape, mut copy: impl FnMut(usize, usize, usize)) {
        if shape.dims.contains(&0) { return; }
        if self == dst && self.dense_storage() {
            copy(0, 0, shape.bytes());
            return;
        }
        let mut index = vec![0; shape.dims.len()];
        let mut scratch = Vec::with_capacity(self.physical.len().max(dst.physical.len()));
        let bytes = shape.element.bytes();
        let (mut src, mut to, mut len) = (0, 0, 0);
        loop {
            let from = self.offset(shape, &index, &mut scratch);
            let into = dst.offset(shape, &index, &mut scratch);
            if from != src + len || into != to + len {
                if len > 0 { copy(src, to, len); }
                (src, to, len) = (from, into, 0);
            }
            len += bytes;
            let Some(d) = (0..index.len()).rev().find(|&d| index[d] + 1 < shape.dims[d]) else { break };
            index[d] += 1;
            index[d + 1..].fill(0);
        }
        copy(src, to, len);
    }
}
