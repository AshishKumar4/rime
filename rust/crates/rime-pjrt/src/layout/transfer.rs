//! Address calculations for an execution boundary. One issuing thread
//! owns an entire destination word, including all packed elements in it.
//! The only direction with arbitrary byte strides is into a dense input.

use rime_xla::loops::{Binary, Buffer, Compare, Index, Loops, Node, Part, Store, Ty};

use super::Layout;
use crate::program::Shape;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LayoutTransfer {
    pub(crate) shape: Shape,
    pub(crate) source: Layout,
    pub(crate) target: Layout,
}

fn axis(layout: &Layout, i: usize, rank: usize) -> usize {
    let j = rank - i - 1;
    layout.order.as_ref().map_or(i, |order| order[j])
}

pub type LayoutKernels<K> = rime_ptx::codegen::cache::Cache<(LayoutTransfer, Ty), K, crate::Error>;

impl LayoutTransfer {
    pub(crate) fn new(shape: Shape, source: Layout, target: Layout) -> Result<Self, crate::Error> {
        // The destination word owns every byte, including physical tile padding.
        // Strided destinations have no general inverse and may share bytes.
        if !target.strides.is_empty() {
            return Err(crate::Error::invalid("an executable destination requires a physical word order"));
        }
        Ok(Self { shape, source, target })
    }

    pub fn bytes(&self) -> usize { self.target.bytes(&self.shape) }

    /// Use the largest naturally aligned scalar that divides the element
    /// and every stride. Loops can coalesce consecutive words into vectors.
    pub fn word(&self, source: u64, target: u64) -> Ty {
        let mut multiple = source | target | self.shape.element.bytes() as u64;
        for &stride in &self.source.strides { multiple |= stride.unsigned_abs(); }
        match multiple.trailing_zeros() {
            0 => Ty::U8,
            1 => Ty::U16,
            2 => Ty::U32,
            _ => Ty::U64,
        }
    }

    /// Invert tiling from the innermost tile out. Every split can pad
    /// a different partial tile. Remember each bound before recombining
    /// its digits, so nested padding cannot wrap onto a live element.
    fn logical(&self, element: Index, grid: &[u64]) -> (Vec<Index>, Vec<(Index, u64)>) {
        let layout = &self.target;
        let rank = self.shape.dims.len();
        let mut bounds = Vec::new();
        let mut require = |index: &Index, n: u64| {
            if index.bounds(grid).1 >= i128::from(n) { bounds.push((index.clone(), n)); }
        };
        let dims = if layout.tile_sizes.is_empty() {
            (0..rank).map(|i| self.shape.dims[axis(layout, i, rank)]).collect()
        } else {
            layout.physical.clone()
        };
        require(&element, dims.iter().product());
        let mut coords = element.unravel(&dims, grid);
        let mut first = layout.tile_dims.len();
        for bounds in layout.untile() {
            let k = bounds.len();
            first -= k;
            let tile = coords.split_off(coords.len() - k);
            let begin = coords.len() - k;
            for (i, inner) in tile.iter().enumerate() {
                let outer = &mut coords[begin + i];
                *outer = outer.clone().times(layout.tile_dims[first + i]).plus(inner);
                require(outer, bounds[i]);
            }
        }
        let mut logical = vec![Index::default(); rank];
        for (i, coord) in coords.into_iter().enumerate() {
            logical[axis(layout, i, rank)] = coord;
        }
        (logical, bounds)
    }

    /// One linear source slot. For strided layouts this is already a
    /// word offset. For the other layouts it is the unpacked element.
    fn source_slot(&self, logical: &[Index], grid: &[u64], word: u64) -> Index {
        let layout = &self.source;
        if !layout.strides.is_empty() {
            let origin = Index::constant((layout.origin as u64 / word) as i64);
            return logical.iter().zip(&layout.strides).fold(origin, |at, (index, stride)| {
                at.plus(&index.clone().times(*stride / word as i64))
            });
        }
        let mut coords = Vec::with_capacity(layout.physical.len().max(logical.len()));
        layout.physical_coords(logical, &mut coords, |x, n| (x.clone().div(n, grid), x.rem(n, grid)));
        if layout.tile_sizes.is_empty() {
            let dims: Vec<_> = (0..logical.len()).map(|i| self.shape.dims[axis(layout, i, logical.len())]).collect();
            return Index::ravel(&coords, &dims);
        }
        Index::ravel(&coords, &layout.physical)
    }

    /// All transfers use the normal checked loop emitter. No host-side
    /// offset arrays or per-element driver copies are needed.
    pub fn loops(&self, ty: Ty) -> Loops {
        let word = ty.bytes();
        let words = self.shape.element.bytes() as u64 / word;
        let input = Buffer { ty, count: self.source.bytes(&self.shape) as u64 / word };
        let output = Buffer { ty, count: self.bytes() as u64 / word };
        let grid = [output.count];
        let mut nodes = Vec::new();
        let mut push = |node| { nodes.push(node); nodes.len() - 1 };
        let out = Index::dim(0);
        let bits = u64::from(self.target.element_bits);
        let lanes = if self.target.is_packed() { 8 / bits } else { 1 };
        let mut result = None;
        for lane in 0..lanes {
            let slot = out.clone().div(words, &grid).times(lanes as i64).plus(&Index::constant(lane as i64));
            let (coords, bounds) = self.logical(slot, &grid);
            let source = self.source_slot(&coords, &grid, word);
            let mut at = if self.source.is_packed() {
                source.clone().div(8 / u64::from(self.source.element_bits), &grid)
            } else if self.source.strides.is_empty() {
                source.clone().times(words as i64)
            } else { source.clone() };
            if words > 1 { at = at.plus(&out.clone().rem(words, &grid)); }
            if !bounds.is_empty() {
                // Even if a padded lane's load is speculated it stays
                // within the input. The predicate below supplies zero.
                let raw = push(Node::Count(at));
                let most = input.count - 1;
                at = Index::start(push(Node::Start { of: raw, most }), most);
            }
            let mut value = push(Node::Load { input: 0, at });
            if self.source.is_packed() {
                let n = u64::from(self.source.element_bits);
                let pos = push(Node::Count(source.rem(8 / n, &grid).times(n as i64)));
                let shift = push(Node::Convert(Ty::U32, pos));
                value = push(Node::Convert(Ty::U32, value));
                value = push(Node::Binary(Binary::ShiftRightLogical, value, shift));
                let mask = push(Node::Const(Ty::U32, (1 << n) - 1));
                value = push(Node::Binary(Binary::And, value, mask));
                value = push(Node::Convert(Ty::U8, value));
            }
            for (coordinate, limit) in bounds {
                let at = push(Node::Count(coordinate));
                let extent = push(Node::Const(Ty::S64, limit));
                let fits = push(Node::Compare(Compare::Lt, at, extent));
                let zero = push(Node::Const(ty, 0));
                value = push(Node::Select(fits, value, zero));
            }
            if lanes > 1 {
                let mask = push(Node::Const(Ty::U32, (1 << bits) - 1));
                value = push(Node::Convert(Ty::U32, value));
                value = push(Node::Binary(Binary::And, value, mask));
                if let Some(previous) = result {
                    let shift = push(Node::Const(Ty::U32, lane * bits));
                    value = push(Node::Binary(Binary::ShiftLeft, value, shift));
                    value = push(Node::Binary(Binary::Or, previous, value));
                }
            }
            result = Some(value);
        }
        let mut value = result.unwrap();
        if lanes > 1 { value = push(Node::Convert(Ty::U8, value)); }
        Loops {
            inputs: vec![input], outputs: vec![output], in_place: vec![], scalars: vec![],
            parts: vec![Part { dims: grid.to_vec(), nodes, fold: None, stores: vec![Store::new(0, out, value)] }],
        }
    }
}
