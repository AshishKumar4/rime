//! Scatters whose updates are combined in one order, as runs that are to agree to the bit need (XLA's
//! `xla_gpu_deterministic_ops`). A scatter's kernel puts each update where it goes as its thread comes to it, so updates
//! that go to one place are combined in whatever order their threads end, and a float's sum differs from run to run.
//!
//! So, as XLA's `ScatterDeterminismExpander` has it, the updates are put in the order of the places they go, those that
//! go to one place in the order they are given (a stable sort); those of one place are combined with each other, the
//! earlier first, in rounds that each combine what lies a power of two apart (a scan); and the last of each place, all of
//! them combined, is combined with what is there and put there: one update a place, which no other update meets.
//!
//! A window that is wider than one element along a dimension its start places goes as that many updates, one an element
//! there: rows that go to places apart along those dimensions then meet nowhere, as their windows along the others are
//! the same.

use crate::number::Element;
use crate::program::{Along, Binary, Body, Compare, Gather, Node, Op, Scatter, Shape, Value};

use super::Maker;

/// Where an update goes along a dimension of the operand: by the number of its start there, or, along a batch's, where
/// the update is along the dimension of its own that the batch pairs it with, by its place among those its starts are
/// along.
#[derive(Clone, Copy)]
enum Place {
    Start(usize),
    Own(usize),
}

/// How updates combined `by` this, of `element`, are to be put in one order: not at all, where they come to the same in
/// any; by combining those of a place with each other first, where that comes to what combining them one by one with
/// what is there does; or in a counted loop when the combiner is order-sensitive.
enum Combined {
    InAnyOrder,
    WithEachOther,
    OneByOne,
}

const fn combined(by: Option<Binary>, element: Element) -> Combined {
    match by {
        Some(Binary::Maximum | Binary::Minimum | Binary::And | Binary::Or | Binary::Xor) => Combined::InAnyOrder,
        Some(Binary::Add | Binary::Multiply | Binary::Subtract) if element.is_integer() => Combined::InAnyOrder,
        // What takes the place of what is there, the last of a place; or what is added up, or multiplied.
        None | Some(Binary::Add | Binary::Multiply) => Combined::WithEachOther,
        Some(_) => Combined::OneByOne,
    }
}

pub(crate) const fn ordered_fold(op: Binary, element: Element) -> bool {
    matches!(combined(Some(op), element), Combined::OneByOne)
}

impl Maker<'_> {
    fn row_at(&mut self, value: Value, index: Value) -> Value {
        let Shape { element, mut dims } = self.shape(value);
        dims[0] = 1;
        let zero = self.all(self.values[index].element, &[], 0);
        let mut args = vec![value, index];
        args.resize(1 + dims.len(), zero);
        self.op(Op::DynamicSlice, &args, element, &dims)
    }

    /// Has what `node`, a scatter, computes be its updates that go to one place combined in the order they are given;
    /// whether it is. It is not where they come to the same in any order, or no two go to one place.
    pub(super) fn orderly(&mut self, scatter: &Scatter, node: &Node) -> bool {
        let [into, starts, updates] = node.operands[..] else {
            return false;
        };
        let (whole, given) = (self.shape(into), self.shape(updates));
        if whole.count() == 0 || given.count() == 0 {
            self.becomes(into, node.results[0]);
            return true;
        }
        if scatter.unique {
            return false;
        }
        match combined(scatter.by, whole.element) {
            Combined::InAnyOrder => return false,
            Combined::WithEachOther | Combined::OneByOne => {}
        }
        // The dimensions of the updates that their starts are along, in the starts' order; the operand's that each
        // update has one place along, by a start or by being of a batch, and of those the ones a window is wide along;
        // and the rest of the operand's.
        let placed: Vec<usize> = scatter.starts.iter().flatten().copied().collect();
        let place = |dim: usize| match scatter.to[dim] {
            Along { start: Some(nth), .. } => Some(Place::Start(nth)),
            Along { start: None, at: Some(at), .. } => placed.iter().position(|own| *own == at).map(Place::Own),
            Along { start: None, at: None, .. } => None,
        };
        let indexed: Vec<(usize, Place)> =
            (0..whole.dims.len()).filter_map(|dim| place(dim).map(|place| (dim, place))).collect();
        let wide: Vec<usize> = (indexed.iter())
            .filter(|(dim, place)| matches!(place, Place::Start(_)) && scatter.to[*dim].at.is_some())
            .map(|(dim, _)| *dim)
            .collect();
        let rest: Vec<usize> = (0..whole.dims.len()).filter(|dim| place(*dim).is_none()).collect();
        let sizes: Vec<u64> = placed.iter().map(|dim| given.dims[*dim]).collect();
        let count: u64 = sizes.iter().product();
        let spread: Vec<u64> = wide.iter().map(|dim| scatter.to[*dim].size).collect();
        let rows = count * spread.iter().product::<u64>();
        let sequential = scatter.by.is_some_and(|by| ordered_fold(by, given.element));
        if rows == 1 && !sequential {
            return false;
        }
        // The updates as rows: those of each update along the dimensions its start places, one after another, each the
        // rest of its window.
        let at = |dims: &[usize]| -> Vec<usize> { dims.iter().filter_map(|dim| scatter.to[*dim].at).collect() };
        let (wide_at, rest_at) = (at(&wide), at(&rest));
        let window: Vec<u64> = rest_at.iter().map(|dim| given.dims[*dim]).collect();
        let row_dims = [&[rows][..], &window].concat();
        let in_rows = self.transpose(updates, [&placed[..], &wide_at, &rest_at].concat());
        let in_rows = self.reshape(in_rows, &row_dims);

        // An empty index vector puts every row at the origin. Reduce that window once, without sorting or
        // manufacturing an index to send the other rows out of bounds.
        if indexed.is_empty() {
            let dims: Vec<_> = scatter.to.iter().map(|along| along.size).collect();
            if let Some(by) = scatter.by.filter(|_| sequential) {
                let mut old = into;
                for (dim, &size) in dims.iter().enumerate() { old = self.slice(old, dim, (0, size)); }
                let row = self.counted(rows, &[old], |b, i, acc| {
                    let update = b.row_at(in_rows, i);
                    let update = b.reshape(update, &dims);
                    vec![b.binary(by, acc[0], update)]
                })[0];
                let output = if dims == whole.dims { row } else {
                    let zero = self.all(Element::S64, &[], 0);
                    let operands = [&[into, row][..], &vec![zero; dims.len()]].concat();
                    self.like(Op::DynamicUpdateSlice, &operands)
                };
                self.becomes(output, node.results[0]);
                return true;
            }
            let row = match scatter.by {
                None => self.slice(in_rows, 0, (rows - 1, rows)),
                Some(by) => {
                    let body = self.combiner(given.element, by);
                    let init = self.all(given.element, &[], i64::from(by == Binary::Multiply));
                    self.op(Op::Reduce { dims: vec![0], body }, &[in_rows, init], given.element, &window)
                }
            };
            let mut row = self.reshape(row, &dims);
            if let Some(by) = scatter.by {
                let mut old = into;
                for (dim, &size) in dims.iter().enumerate() {
                    old = self.slice(old, dim, (0, size));
                }
                row = self.binary(by, old, row);
            }
            if dims != whole.dims {
                let zero = self.all(Element::S64, &[], 0);
                let operands = [&[into, row][..], &vec![zero; dims.len()]].concat();
                row = self.like(Op::DynamicUpdateSlice, &operands);
            }
            self.becomes(row, node.results[0]);
            return true;
        }

        // Where each row goes, as one number over the dimensions a start places, which orders places as the operand
        // does; past all of them where its window is not inside as a whole, and so goes nowhere.
        let Shape { dims: start_dims, .. } = self.shape(starts);
        let vector = scatter.starts.iter().position(Option::is_none);
        let numbers = vector.map_or(1, |dim| start_dims[dim]);
        let start_order = (0..start_dims.len()).filter(|dim| Some(*dim) != vector).chain(vector).collect();
        let starts = self.transpose(starts, start_order);
        let starts = self.reshape(starts, &[count, numbers]);
        let starts = self.convert(starts, Element::S64);
        let places: u64 = indexed.iter().map(|(dim, _)| whole.dims[*dim]).product();
        let per_row = [&[count][..], &spread].concat();
        let (mut key, mut inside) = (self.all(Element::S64, &per_row, 0), self.all(Element::Pred, &[count], 1));
        let mut stride = places;
        for (dim, place) in &indexed {
            let size = scatter.to[*dim].size;
            stride /= whole.dims[*dim];
            let at = match *place {
                Place::Start(nth) => self.slice(starts, 1, (nth as u64, nth as u64 + 1)),
                Place::Own(nth) => self.iota(Element::S64, &sizes, nth),
            };
            let at = self.reshape(at, &[count]);
            let (low, high) = (self.all(Element::S64, &[count], 0), self.all(Element::S64, &[count], (whole.dims[*dim] - size) as i64));
            let (above, below) = (self.compare(Compare::Ge, at, low), self.compare(Compare::Le, at, high));
            let fits = self.binary(Binary::And, above, below);
            inside = self.binary(Binary::And, inside, fits);
            let mut at = self.op(Op::Broadcast { dims: vec![0] }, &[at], Element::S64, &per_row);
            if let Some(nth) = wide.iter().position(|wide| wide == dim) {
                let along = self.iota(Element::S64, &per_row, 1 + nth);
                at = self.binary(Binary::Add, at, along);
            }
            let at = self.by(Binary::Multiply, at, stride as i64);
            key = self.binary(Binary::Add, key, at);
        }
        let inside = self.op(Op::Broadcast { dims: vec![0] }, &[inside], Element::Pred, &per_row);
        let nowhere = self.all(Element::S64, &per_row, places as i64);
        let key = self.select(inside, key, nowhere);
        let key = self.reshape(key, &[rows]);
        let mut to = scatter.to.clone();
        for (nth, (dim, _)) in indexed.iter().enumerate() {
            to[*dim] = Along { start: Some(nth), at: None, size: 1 };
        }
        let windowed = rest.iter().filter(|dim| scatter.to[**dim].at.is_some());
        windowed.enumerate().for_each(|(nth, dim)| to[*dim].at = Some(1 + nth));
        let starts_are = vec![Some(0), None];
        let coordinates = |b: &mut Maker<'_>, key| {
            let mut stride = places;
            let mut along = Vec::with_capacity(indexed.len());
            for (nth, (dim, _)) in indexed.iter().enumerate() {
                stride /= whole.dims[*dim];
                let at = b.by(Binary::Divide, key, stride as i64);
                let at = if nth == 0 { at } else { b.by(Binary::Remainder, at, whole.dims[*dim] as i64) };
                along.push(b.reshape(at, &[rows, 1]));
            }
            b.concatenate(&along, 1)
        };
        if sequential {
            // For a non-associative combiner each window consumes the
            // immediately preceding result. Its row still runs in parallel.
            let addresses = coordinates(self, key);
            let op = Op::Scatter(Scatter { unique: true, to, starts: starts_are, by: scatter.by });
            let output = self.counted(rows, &[into], |b, i, state| {
                let pos = b.row_at(addresses, i);
                let row = b.row_at(in_rows, i);
                vec![b.like(op, &[state[0], pos, row])]
            })[0];
            self.becomes(output, node.results[0]);
            return true;
        }
        let key_element = if places < i32::MAX as u64 { Element::S32 } else { Element::S64 };
        let key = self.convert(key, key_element);

        // The rows in the order of where they go, those of one place in the order they are given.
        let place = if rows <= i32::MAX as u64 { Element::S32 } else { Element::S64 };
        let given_at = self.iota(place, &[rows], 0);
        let [one, other] = [(); 2].map(|()| self.value(key_element, &[]));
        let [first, second] = [(); 2].map(|()| self.value(place, &[]));
        let before = self.value(Element::Pred, &[]);
        let compares = Node { op: Op::Compare(Compare::Lt), operands: vec![one, other], results: vec![before], captures: Vec::new() };
        self.bodies.push(Body { args: vec![one, other, first, second], nodes: vec![compares], results: vec![before] });
        let less = self.bodies.len() - 1;
        let (sorted, from) = (self.value(key_element, &[rows]), self.value(place, &[rows]));
        let sort = Op::Sort { dim: 0, body: less };
        self.nodes.push(Node { op: sort, operands: vec![key, given_at], results: vec![sorted, from], captures: Vec::new() });
        let key = sorted;
        let mut rows_from = vec![Along { start: Some(0), at: None, size: 1 }];
        rows_from.extend(window.iter().enumerate().map(|(nth, size)| Along { start: None, at: Some(1 + nth), size: *size }));
        let element = given.element;
        let gather = Op::Gather(Gather { from: rows_from, starts: vec![Some(0)] });
        let mut combined = self.op(gather, &[in_rows, from], element, &row_dims);

        // Each row combined with those before it that go to the same place, in rounds of rows a power of two apart.
        if let Some(by) = scatter.by {
            let mut apart = 1;
            while apart < rows {
                let none = self.all(key_element, &[apart], -1);
                let earlier_key = self.slice(key, 0, (0, rows - apart));
                let earlier_key = self.concatenate(&[none, earlier_key], 0);
                let same = self.compare(Compare::Eq, key, earlier_key);
                let same = self.op(Op::Broadcast { dims: vec![0] }, &[same], Element::Pred, &row_dims);
                let filler = self.all(element, &[&[apart][..], &window].concat(), 0);
                let earlier = self.slice(combined, 0, (0, rows - apart));
                let earlier = self.concatenate(&[filler, earlier], 0);
                let both = self.binary(by, earlier, combined);
                combined = self.select(same, both, combined);
                apart *= 2;
            }
        }
        // The last row of a place has all of its rows; the others go nowhere.
        let none = self.all(key_element, &[1], -1);
        let later_key = self.slice(key, 0, (1, rows));
        let later_key = self.concatenate(&[later_key, none], 0);
        let last = self.compare(Compare::Ne, key, later_key);
        let nowhere = self.all(key_element, &[rows], places as i64);
        let key = self.select(last, key, nowhere);
        let key = self.convert(key, Element::S64);

        let starts = coordinates(self, key);
        let updates = match scatter.by {
            Some(by) => {
                let there = Op::Gather(Gather { from: to.clone(), starts: starts_are.clone() });
                let there = self.op(there, &[into, starts], element, &row_dims);
                self.binary(by, there, combined)
            }
            None => combined,
        };
        let put = Op::Scatter(Scatter { unique: true, to, starts: starts_are, by: None });
        let found = self.like(put, &[into, starts, updates]);
        self.becomes(found, node.results[0]);
        true
    }
}
