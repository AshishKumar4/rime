//! Hierarchical and flat CuTe Layout Algebra (`Shape`, `Stride`, `Layout`, `coalesce`,
//! `compose`, `complement`, `logical_divide`, `logical_product`, `zipped_divide`).
//!
//! Mathematical model:
//! A layout `L = (S, D)` maps natural coordinates in `[0, size(S))` (ordered colexicographically,
//! i.e. mode 0 fastest-varying, matching CuTe) to integer memory offsets via:
//! `L(i) = sum_k ((i / prod_{j<k} S_j) % S_k) * D_k`.
//!
//! All flat-layout algebra functions live on [`FlatLayout`] with simple loops and checked
//! arithmetic so Charon/Aeneas extracts them directly into Lean 4 without recursive enum overhead.

/// Errors produced by layout construction and algebraic transformations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutError {
    /// A shape mode had extent 0 (layouts require strictly positive extents).
    ZeroExtent,
    /// Shape and stride trees were not congruent (different rank or nested structure).
    CongruenceMismatch,
    /// Integer arithmetic overflowed `u64`.
    Overflow,
    /// Mode stride / extent was not divisible as required by exact layout composition.
    IndivisibleCompose,
    /// Complement cotarget was smaller than the layout's cosize or could not factor the stride gap.
    InvalidComplement,
    /// Coordinate or index exceeded the layout domain.
    OutOfBounds,
}

/// One flat layout mode `(shape, stride)` with `shape >= 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Mode {
    pub shape: u64,
    pub stride: u64,
}

impl Mode {
    #[inline]
    pub const fn new(shape: u64, stride: u64) -> Result<Self, LayoutError> {
        if shape == 0 {
            Err(LayoutError::ZeroExtent)
        } else {
            Ok(Self { shape, stride })
        }
    }

    #[inline]
    pub const fn span(self) -> Option<u64> {
        let Some(last) = self.shape.checked_sub(1) else {
            return None;
        };
        last.checked_mul(self.stride)
    }
}

/// Flat colexicographical layout `[(shape_0, stride_0), ...]` (mode 0 fastest-varying).
///
/// Forms the Aeneas-extractable algebraic core beneath hierarchical [`Layout`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FlatLayout {
    pub modes: Vec<Mode>,
}

/// The per-digit extent reached jointly by all factors of a composition.
struct Digits {
    used: Vec<u64>,
    carry: bool,
}

impl FlatLayout {
    /// A layout with no active modes denotes the scalar domain.
    pub fn new(mut modes: Vec<Mode>) -> Result<Self, LayoutError> {
        let mut i = 0;
        while i < modes.len() && modes[i].shape != 0 { i += 1; }
        if i != modes.len() { return Err(LayoutError::ZeroExtent); }
        if modes.is_empty() { modes.push(Mode { shape: 1, stride: 0 }); }
        Ok(Self { modes })
    }

    /// Mode zero varies fastest.
    pub fn compact_col_major(shapes: &[u64]) -> Result<Self, LayoutError> {
        Self::compact(shapes, false)
    }

    /// The last mode varies fastest.
    pub fn compact_row_major(shapes: &[u64]) -> Result<Self, LayoutError> {
        Self::compact(shapes, true)
    }

    fn compact(shapes: &[u64], row_major: bool) -> Result<Self, LayoutError> {
        if shapes.is_empty() { return Self::new(Vec::new()); }
        let mut modes = vec![Mode { shape: 1, stride: 0 }; shapes.len()];
        let mut i = 0;
        let mut stride = 1u64;
        let mut error = None;
        while i < shapes.len() && error.is_none() {
            let at = if row_major { shapes.len() - 1 - i } else { i };
            let shape = shapes[at];
            modes[at] = Mode { shape, stride };
            match stride.checked_mul(shape) {
                Some(0) => error = Some(LayoutError::ZeroExtent),
                Some(next) => stride = next,
                None => error = Some(LayoutError::Overflow),
            }
            i += 1;
        }
        match error { Some(why) => Err(why), None => Ok(Self { modes }) }
    }

    /// Number of points in the coordinate domain.
    pub fn size(&self) -> Result<u64, LayoutError> {
        let mut i = 0;
        let mut size = 1u64;
        let mut valid = true;
        while i < self.modes.len() && valid {
            match size.checked_mul(self.modes[i].shape) {
                Some(product) => size = product,
                None => valid = false,
            }
            i += 1;
        }
        if valid { Ok(size) } else { Err(LayoutError::Overflow) }
    }

    fn add_offset(at: u64, coordinate: u64, stride: u64) -> Option<u64> {
        match coordinate.checked_mul(stride) {
            Some(delta) => at.checked_add(delta),
            None => None,
        }
    }

    /// One beyond the largest offset.
    pub fn cosize(&self) -> Result<u64, LayoutError> {
        let mut i = 0;
        let mut size = 1u64;
        let mut valid = true;
        while i < self.modes.len() && valid {
            let mode = self.modes[i];
            let sum = match mode.span() {
                Some(bytes) => size.checked_add(bytes),
                None => None,
            };
            match sum {
                Some(next) => size = next,
                None => valid = false,
            }
            i += 1;
        }
        if valid { Ok(size) } else { Err(LayoutError::Overflow) }
    }

    /// Evaluate a colexicographic flat index. CuTe leaves the final
    /// digit open so a composition can extend the outermost mode.
    pub fn crd2idx(&self, idx: u64) -> Result<u64, LayoutError> {
        self.offset(idx, None)
    }

    /// Evaluate one coordinate per mode.
    pub fn eval_coords(&self, coords: &[u64]) -> Result<u64, LayoutError> {
        if coords.len() != self.modes.len() { return Err(LayoutError::CongruenceMismatch); }
        self.offset(0, Some(coords))
    }

    fn offset(&self, mut idx: u64, coords: Option<&[u64]>) -> Result<u64, LayoutError> {
        let mut at = 0u64;
        let mut i = 0;
        let mut error = None;
        while i < self.modes.len() && error.is_none() {
            let mode = self.modes[i];
            if mode.shape == 0 {
                error = Some(LayoutError::ZeroExtent);
            } else {
                let coordinate = match coords {
                    Some(values) => values[i],
                    None if i + 1 == self.modes.len() => idx,
                    None => {
                        let digit = idx % mode.shape;
                        idx /= mode.shape;
                        digit
                    }
                };
                if coords.is_some() && coordinate >= mode.shape {
                    error = Some(LayoutError::OutOfBounds);
                } else {
                    match Self::add_offset(at, coordinate, mode.stride) {
                        Some(next) => at = next,
                        None => error = Some(LayoutError::Overflow),
                    }
                }
            }
            i += 1;
        }
        match error { Some(why) => Err(why), None => Ok(at) }
    }

    /// Decomposes flat index `idx` into its colexicographical natural coordinates (mode 0 fastest).
    pub fn idx2crd(&self, mut idx: u64) -> Result<Vec<u64>, LayoutError> {
        let mut coords = Vec::with_capacity(self.modes.len());
        let mut i = 0;
        let mut error = None;
        while i < self.modes.len() && error.is_none() {
            let m = self.modes[i];
            if m.shape == 0 {
                error = Some(LayoutError::ZeroExtent);
            } else {
                coords.push(if i + 1 == self.modes.len() { idx } else { idx % m.shape });
                idx /= m.shape;
            }
            i += 1;
        }
        match error { Some(why) => Err(why), None => Ok(coords) }
    }

    /// Decomposes a row-major flat index `idx` into per-mode coordinates (last mode fastest,
    /// inverse of [`Self::compact_row_major`] followed by [`Self::eval_coords`]).
    pub fn row_major_idx2crd(&self, mut idx: u64) -> Result<Vec<u64>, LayoutError> {
        let mut coords = vec![0u64; self.modes.len()];
        let mut i = self.modes.len();
        let mut error = None;
        while i > 0 && error.is_none() {
            i -= 1;
            let m = self.modes[i];
            if m.shape == 0 {
                error = Some(LayoutError::ZeroExtent);
            } else {
                let digit = idx % m.shape;
                coords[i] = digit;
                idx /= m.shape;
            }
        }
        match error { Some(why) => Err(why), None => Ok(coords) }
    }

    /// Projects this layout onto the ordered subset of mode indices `axes` (CuTe `select<I...>`).
    pub fn select(&self, axes: &[usize]) -> Result<Self, LayoutError> {
        let mut modes = Vec::with_capacity(axes.len());
        let mut i = 0;
        let mut error = None;
        while i < axes.len() && error.is_none() {
            let axis = axes[i];
            if axis >= self.modes.len() {
                error = Some(LayoutError::OutOfBounds);
            } else {
                modes.push(self.modes[axis]);
            }
            i += 1;
        }
        match error { Some(why) => Err(why), None => Self::new(modes) }
    }

    /// Precomputes an allocation-free reusable projection from a row-major flat rank in `self`
    /// onto the ordered subset `axes` (`0..prod_{a in axes} shape[a]`).
    ///
    /// Requires `self` to carry row-major strides (as built by [`Self::compact_row_major`]);
    /// builds once and calls [`AxisProjection::project`] with zero heap allocations per rank.
    pub fn row_major_projection(&self, axes: &[usize]) -> Result<AxisProjection, LayoutError> {
        // Compute compact row-major source strides from `self.modes[k].shape` so any layout with
        // valid shapes can project row-major ranks cleanly.
        let mut src_strides = vec![1u64; self.modes.len()];
        let mut stride: u64 = 1;
        let mut k = self.modes.len();
        let mut error = None;
        while k > 0 && error.is_none() {
            k -= 1;
            let s = self.modes[k].shape;
            if s == 0 {
                error = Some(LayoutError::ZeroExtent);
            } else {
                src_strides[k] = stride;
                match stride.checked_mul(s) {
                    Some(next) => stride = next,
                    None => error = Some(LayoutError::Overflow),
                }
            }
        }
        if let Some(why) = error {
            return Err(why);
        }
        let mut dst_strides = vec![1u64; axes.len()];
        let mut dst_size: u64 = 1;
        let mut j = axes.len();
        while j > 0 && error.is_none() {
            j -= 1;
            let axis = axes[j];
            if axis >= self.modes.len() {
                error = Some(LayoutError::OutOfBounds);
            } else {
                dst_strides[j] = dst_size;
                match dst_size.checked_mul(self.modes[axis].shape) {
                    Some(next) => dst_size = next,
                    None => error = Some(LayoutError::Overflow),
                }
            }
        }
        if let Some(why) = error {
            return Err(why);
        }
        let mut entries = Vec::with_capacity(axes.len());
        let mut i = 0;
        while i < axes.len() {
            let axis = axes[i];
            entries.push(ProjectionAxis {
                src_stride: src_strides[axis],
                shape: self.modes[axis].shape,
                dst_stride: dst_strides[i],
            });
            i += 1;
        }
        Ok(AxisProjection {
            axes: entries,
            codomain_size: dst_size,
        })
    }

    /// The active modes in increasing stride order. Unit axes do not
    /// move. Broadcast axes come first and occupy no additional space.
    fn ordered_modes(&self) -> Result<Vec<Mode>, LayoutError> {
        let mut active = Vec::with_capacity(self.modes.len());
        let mut i = 0;
        while i < self.modes.len() && self.modes[i].shape > 0 {
            let mode = self.modes[i];
            if mode.shape > 1 { Self::insert_mode(&mut active, mode); }
            i += 1;
        }
        if i == self.modes.len() { Ok(active) } else { Err(LayoutError::ZeroExtent) }
    }

    fn insert_mode(active: &mut Vec<Mode>, mode: Mode) {
        let mut at = active.len();
        active.push(mode);
        while at > 0 && active[at - 1].stride > mode.stride {
            active[at] = active[at - 1];
            at -= 1;
        }
        active[at] = mode;
    }

    /// Returns `Some(base_stride)` if the image of `self` is a single contiguous strided slice
    /// `{0, base_stride, 2*base_stride, ..., (size - 1)*base_stride}` (order-independent across
    /// row-major, column-major, or permuted compact modes), or `None` if gaps or broadcasts exist.
    pub fn contiguous_stride(&self) -> Result<Option<u64>, LayoutError> {
        let active = self.ordered_modes()?;
        if active.is_empty() { return Ok(Some(1)); }
        let base = active[0].stride;
        if base == 0 { return Ok(None); }
        let mut expected = base;
        let mut k = 0;
        let mut overflow = false;
        while k < active.len() && !overflow && active[k].stride == expected {
            match expected.checked_mul(active[k].shape) {
                Some(next) => expected = next,
                None => overflow = true,
            }
            k += 1;
        }
        if overflow { return Err(LayoutError::Overflow); }
        if k == active.len() { Ok(Some(base)) } else { Ok(None) }
    }

    /// Whether the layout covers a single unit-stride contiguous slice `0..size()`.
    pub fn is_contiguous(&self) -> Result<bool, LayoutError> {
        Ok(self.contiguous_stride()? == Some(1))
    }

    /// Coalesces adjacent contiguous modes and drops trivial size-1 modes while preserving
    /// `crd2idx(i)` pointwise for every `i in 0..size()`.
    pub fn coalesce(&self) -> Result<Self, LayoutError> {
        self.coalesced(false)
    }

    /// A singleton in the open position still determines the
    /// distance between repetitions of the entire layout.
    fn coalesced(&self, open: bool) -> Result<Self, LayoutError> {
        let mut out: Vec<Mode> = Vec::with_capacity(self.modes.len());
        let mut i = 0;
        let mut error = None;
        while i < self.modes.len() && error.is_none() {
            let m = self.modes[i];
            if m.shape == 0 {
                error = Some(LayoutError::ZeroExtent);
            } else if m.shape > 1 || (open && i + 1 == self.modes.len()) {
                let end = out.len();
                if end > 0 && out[end - 1].shape.checked_mul(out[end - 1].stride) == Some(m.stride) {
                    match out[end - 1].shape.checked_mul(m.shape) {
                        Some(size) => out[end - 1].shape = size,
                        None => error = Some(LayoutError::Overflow),
                    }
                } else {
                    out.push(m);
                }
            }
            i += 1;
        }
        if let Some(why) = error { return Err(why); }
        if out.is_empty() {
            out.push(Mode { shape: 1, stride: 0 });
        }
        Ok(Self { modes: out })
    }

    /// CuTe complement `complement(self, cotarget)`: returns a layout whose image is disjoint from
    /// `self`'s image (at offset 0) and whose combined `(self, complement)` covers `[0, cotarget)`
    /// cleanly (coalesced).
    pub fn complement(&self, cotarget: u64) -> Result<Self, LayoutError> {
        if cotarget == 0 {
            return Err(LayoutError::InvalidComplement);
        }
        let active = self.ordered_modes()?;
        let mut comp: Vec<Mode> = Vec::with_capacity(active.len() + 1);
        let mut current_stride: u64 = 1;
        let mut k = 0;
        let mut error = None;
        while k < active.len() && error.is_none() {
            let m = active[k];
            if m.stride > 0 {
                if !m.stride.is_multiple_of(current_stride) {
                    error = Some(LayoutError::InvalidComplement);
                } else {
                    let gap = m.stride / current_stride;
                    if gap > 1 { comp.push(Mode { shape: gap, stride: current_stride }); }
                    match m.stride.checked_mul(m.shape) {
                        Some(next) => current_stride = next,
                        None => error = Some(LayoutError::Overflow),
                    }
                }
            }
            k += 1;
        }
        if let Some(why) = error { return Err(why); }
        if cotarget > current_stride {
            let tail = cotarget.div_ceil(current_stride);
            if tail > 1 {
                comp.push(Mode {
                    shape: tail,
                    stride: current_stride,
                });
            }
        }
        if comp.is_empty() {
            comp.push(Mode { shape: 1, stride: 0 });
        }
        Self { modes: comp }.coalesce()
    }

    fn digits(&self) -> Digits {
        Digits { used: vec![0; self.modes.len()], carry: false }
    }

    /// Consecutive steps add the digits of the stride up to at
    /// least the first carry. A coalesced radix ends where the
    /// sampled offset first differs from the affine progression.
    fn first_run(&self, mode: Mode) -> Result<Mode, LayoutError> {
        let stride = self.crd2idx(mode.stride)?;
        let mut shape = mode.shape;
        let mut step = mode.stride;
        let mut i = 0;
        while i + 1 < self.modes.len() && step != 0 {
            let radix = self.modes[i].shape;
            let digit = step % radix;
            step /= radix;
            if digit != 0 {
                let run = radix.div_ceil(digit);
                if run < shape { shape = run; }
            }
            i += 1;
        }
        let mut overflow = false;
        // Simultaneous carries can cancel. The first *change* in the
        // sampled step determines the run boundary, not the first wrap
        // of an individual digit.
        let mut linear = true;
        while shape < mode.shape && linear && !overflow {
            match (shape.checked_mul(mode.stride), shape.checked_mul(stride)) {
                (Some(at), Some(expected)) => match self.crd2idx(at) {
                    Ok(actual) if expected == actual => shape += 1,
                    Ok(_) => linear = false,
                    Err(_) => overflow = true,
                },
                _ => overflow = true,
            }
        }
        if overflow { return Err(LayoutError::Overflow); }
        if !mode.shape.is_multiple_of(shape) { return Err(LayoutError::IndivisibleCompose); }
        Ok(Mode { shape, stride })
    }

    /// When digit ranges do not cross a boundary the components
    /// are additive by construction. Only overlapping ones need a
    /// joint check of the actual offset changes.
    fn occupy(&self, mode: Mode, digits: &mut Digits) {
        let mut step = mode.stride;
        let mut i = 0;
        while i + 1 < self.modes.len() && step != 0 && !digits.carry {
            let radix = self.modes[i].shape;
            let digit = step % radix;
            step /= radix;
            match Self::add_offset(digits.used[i], mode.shape - 1, digit) {
                Some(end) if end < radix => digits.used[i] = end,
                _ => digits.carry = true,
            }
            i += 1;
        }
    }

    fn compose_mode(&self, mut mode: Mode, digits: &mut Digits, out: &mut Vec<Mode>) -> Result<(), LayoutError> {
        if mode.shape == 0 { return Err(LayoutError::ZeroExtent); }
        let mut error = None;
        while mode.shape > 1 && error.is_none() {
            match self.first_run(mode) {
                Err(why) => error = Some(why),
                Ok(run) => {
                    self.occupy(Mode { shape: run.shape, stride: mode.stride }, digits);
                    out.push(run);
                    mode.shape /= run.shape;
                    if mode.shape > 1 {
                        match mode.stride.checked_mul(run.shape) {
                            Some(stride) => mode.stride = stride,
                            None => error = Some(LayoutError::Overflow),
                        }
                    }
                }
            }
        }
        match error { Some(why) => Err(why), None => Ok(()) }
    }

    fn compose_axes(&self, rhs: &Self, digits: &mut Digits) -> Result<Self, LayoutError> {
        let mut out = Vec::new();
        let mut i = 0;
        let mut error = None;
        while i < rhs.modes.len() && error.is_none() {
            if let Err(why) = self.compose_mode(rhs.modes[i], digits, &mut out) { error = Some(why); }
            i += 1;
        }
        if let Some(why) = error { return Err(why); }
        Self { modes: out }.coalesce()
    }

    fn matches_composition(&self, rhs: &Self, candidate: &Self) -> Result<(), LayoutError> {
        let count = rhs.size()?;
        let mut i = 0;
        let mut error = None;
        while i < count && error.is_none() {
            match rhs.crd2idx(i) {
                Err(why) => error = Some(why),
                Ok(at) => match (self.crd2idx(at), candidate.crd2idx(i)) {
                    (Err(why), _) | (_, Err(why)) => error = Some(why),
                    (Ok(actual), Ok(result)) => {
                        if actual != result { error = Some(LayoutError::IndivisibleCompose); }
                    }
                },
            }
            i += 1;
        }
        match error { Some(why) => Err(why), None => Ok(()) }
    }

    /// CuTe composition with the first mode varying fastest.
    pub fn compose(&self, rhs: &Self) -> Result<Self, LayoutError> {
        let base = self.coalesced(true)?;
        let mut digits = base.digits();
        let result = base.compose_axes(rhs, &mut digits)?;
        if digits.carry { base.matches_composition(rhs, &result)?; }
        Ok(result)
    }

    pub(crate) fn beside(&self, other: &Self) -> Self {
        let mut modes = self.modes.clone();
        modes.extend_from_slice(&other.modes);
        Self { modes }
    }

    /// Compose both halves of a divide against the same digit spans.
    pub fn logical_divide(&self, tiler: &Self) -> Result<(Self, Self), LayoutError> {
        let base = self.coalesced(true)?;
        let comp = tiler.complement(base.size()?)?;
        let mut digits = base.digits();
        let tile = base.compose_axes(tiler, &mut digits)?;
        let rest = base.compose_axes(&comp, &mut digits)?;
        if digits.carry { base.matches_composition(&tiler.beside(&comp), &tile.beside(&rest))?; }
        Ok((tile, rest))
    }

    /// CuTe logical product `A * B = (A, complement(A, size(A) * cosize(B)) ∘ B)`.
    pub fn logical_product(&self, tiler: &Self) -> Result<(Self, Self), LayoutError> {
        let a_size = self.size()?;
        let b_cosize = tiler.cosize()?;
        let cotarget = a_size.checked_mul(b_cosize).ok_or(LayoutError::Overflow)?;
        let comp = self.complement(cotarget)?;
        let rep = comp.compose(tiler)?;
        Ok((self.clone(), rep))
    }

    /// Is the distance between some pair of offsets of the first
    /// `end` modes exactly `distance`? Bound the last coordinate
    /// difference by the span of all remaining modes. Both signs of
    /// that difference are possible. No coordinate array is needed.
    fn reaches(modes: &[Mode], end: usize, span: u64, distance: u64) -> bool {
        if distance == 0 { return true; }
        if end == 0 || distance > span { return false; }
        let next = end - 1;
        let mode = modes[next];
        if next == 0 { return distance.is_multiple_of(mode.stride); }
        let rest = span - (mode.shape - 1) * mode.stride;
        let low = distance.saturating_sub(rest).div_ceil(mode.stride);
        let high = (distance.saturating_add(rest) / mode.stride).min(mode.shape - 1);
        Self::reaches_range(modes, next, rest, distance, low, high)
    }

    fn reaches_range(modes: &[Mode], next: usize, rest: u64, distance: u64, low: u64, high: u64) -> bool {
        if low > high { return false; }
        if low < high {
            let middle = low + (high - low) / 2;
            return Self::reaches_range(modes, next, rest, distance, low, middle)
                || Self::reaches_range(modes, next, rest, distance, middle + 1, high);
        }
        let offset = low * modes[next].stride;
        Self::reaches(modes, next, rest, distance.abs_diff(offset))
            || (offset > 0 && offset <= rest && distance <= rest - offset
                && Self::reaches(modes, next, rest, distance + offset))
    }

    /// Two coordinates collide exactly when their last differing mode
    /// can be cancelled by differences in the lower modes. For a tiled
    /// layout the stride usually exceeds the entire preceding span.
    pub fn is_injective(&self) -> Result<bool, LayoutError> {
        let active = self.ordered_modes()?;
        let mut span = 0u64;
        let mut i = 0;
        let mut injective = true;
        let mut overflow = false;
        while i < active.len() && injective && !overflow {
            let mode = active[i];
            if mode.stride == 0 || (mode.stride <= span && Self::overlaps(&active, i, span)) {
                injective = false;
            } else {
                match Self::add_offset(span, mode.shape - 1, mode.stride) {
                    Some(next) => span = next,
                    None => overflow = true,
                }
            }
            i += 1;
        }
        if overflow { Err(LayoutError::Overflow) } else { Ok(injective) }
    }

    fn overlaps(modes: &[Mode], at: usize, span: u64) -> bool {
        let mode = modes[at];
        let last = (span / mode.stride).min(mode.shape - 1);
        // In two dimensions the first shared offset is the least
        // common multiple of the strides. Compare its factors so the
        // offset itself need never be represented.
        if at == 1 {
            let first = modes[0].stride;
            return first / Self::gcd(first, mode.stride) <= last;
        }
        let mut delta = 1;
        let mut found = false;
        while delta <= last && !found {
            found = Self::reaches(modes, at, span, delta * mode.stride);
            delta += 1;
        }
        found
    }

    fn gcd(mut a: u64, mut b: u64) -> u64 {
        while b != 0 {
            let remainder = a % b;
            a = b;
            b = remainder;
        }
        a
    }

    /// A permutation of compact modes covers every offset once.
    pub fn is_bijective(&self) -> Result<bool, LayoutError> {
        self.is_contiguous()
    }
}

/// One precomputed axis entry for allocation-free [`AxisProjection`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProjectionAxis {
    pub src_stride: u64,
    pub shape: u64,
    pub dst_stride: u64,
}

/// Reusable, allocation-free projection of a row-major flat rank onto an ordered subset of axes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AxisProjection {
    pub axes: Vec<ProjectionAxis>,
    pub codomain_size: u64,
}

impl AxisProjection {
    /// Projects one row-major flat `rank` onto the selected axes with zero heap allocations.
    #[inline]
    pub fn project(&self, rank: u64) -> u64 {
        let mut out: u64 = 0;
        let mut i = 0;
        while i < self.axes.len() {
            let a = self.axes[i];
            let coord = (rank / a.src_stride) % a.shape;
            out += coord * a.dst_stride;
            i += 1;
        }
        out
    }

    /// Number of distinct projected indices (`prod_{a in axes} shape[a]`, 1 for empty axis list).
    #[inline]
    pub const fn size(&self) -> u64 {
        self.codomain_size
    }
}

/// Hierarchical integer tuple (`Shape` or `Stride`), matching CuTe's nested tuple grammar.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IntTuple {
    Leaf(u64),
    Tuple(Vec<IntTuple>),
}

impl IntTuple {
    pub fn leaf(v: u64) -> Self {
        Self::Leaf(v)
    }

    pub fn tuple(items: Vec<IntTuple>) -> Self {
        Self::Tuple(items)
    }

    fn push_pair(mut items: Vec<IntTuple>, a: IntTuple, b: IntTuple) -> Vec<IntTuple> {
        items.push(a);
        items.push(b);
        items
    }

    pub fn pair(a: IntTuple, b: IntTuple) -> Self {
        Self::Tuple(Self::push_pair(Vec::with_capacity(2), a, b))
    }

    /// Builds a 1-level tuple of leaf values.
    pub fn leaves(values: &[u64]) -> Self {
        let mut items = Vec::with_capacity(values.len());
        let mut i = 0usize;
        while i < values.len() {
            items.push(Self::Leaf(values[i]));
            i += 1;
        }
        Self::Tuple(items)
    }

    /// Top-level rank (1 for a leaf, `items.len()` for a tuple).
    pub fn rank(&self) -> usize {
        match self {
            Self::Leaf(_) => 1,
            Self::Tuple(v) => v.len(),
        }
    }

    fn depth_range(items: &[Self], lo: usize, hi: usize) -> usize {
        let len = hi - lo;
        if len == 0 {
            return 0;
        }
        if len == 1 {
            return items[lo].depth();
        }
        let mid = lo + len / 2;
        let a = Self::depth_range(items, lo, mid);
        let b = Self::depth_range(items, mid, hi);
        if a > b { a } else { b }
    }

    /// Nesting depth (0 for a leaf, `1 + max child depth` for a tuple).
    pub fn depth(&self) -> usize {
        match self {
            Self::Leaf(_) => 0,
            Self::Tuple(v) => 1 + Self::depth_range(v, 0, v.len()),
        }
    }

    fn clone_range(items: &[Self], lo: usize, hi: usize, out: &mut Vec<Self>) {
        let len = hi - lo;
        if len == 0 {
            return;
        }
        if len == 1 {
            out.push(items[lo].clone_tree());
            return;
        }
        let mid = lo + len / 2;
        Self::clone_range(items, lo, mid, out);
        Self::clone_range(items, mid, hi, out);
    }

    fn clone_tree(&self) -> Self {
        match self {
            Self::Leaf(v) => Self::Leaf(*v),
            Self::Tuple(items) => {
                let mut out = Vec::with_capacity(items.len());
                Self::clone_range(items, 0, items.len(), &mut out);
                Self::Tuple(out)
            }
        }
    }

    fn size_range(items: &[Self], lo: usize, hi: usize, acc: u64) -> Result<u64, LayoutError> {
        let len = hi - lo;
        if len == 0 {
            return Ok(acc);
        }
        if len == 1 {
            let sub = items[lo].size()?;
            return acc.checked_mul(sub).ok_or(LayoutError::Overflow);
        }
        let mid = lo + len / 2;
        let acc = Self::size_range(items, lo, mid, acc)?;
        Self::size_range(items, mid, hi, acc)
    }

    /// Product of all leaf values.
    pub fn size(&self) -> Result<u64, LayoutError> {
        match self {
            Self::Leaf(v) => Ok(*v),
            Self::Tuple(v) => Self::size_range(v, 0, v.len(), 1),
        }
    }

    fn is_congruent_range(a: &[Self], b: &[Self], lo: usize, hi: usize) -> bool {
        let len = hi - lo;
        if len == 0 {
            return true;
        }
        if len == 1 {
            return a[lo].is_congruent(&b[lo]);
        }
        let mid = lo + len / 2;
        Self::is_congruent_range(a, b, lo, mid) && Self::is_congruent_range(a, b, mid, hi)
    }

    /// Whether two `IntTuple` trees have identical nesting structure.
    pub fn is_congruent(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Leaf(_), Self::Leaf(_)) => true,
            (Self::Tuple(a), Self::Tuple(b)) => {
                a.len() == b.len() && Self::is_congruent_range(a, b, 0, a.len())
            }
            _ => false,
        }
    }

    fn flatten_range(items: &[Self], lo: usize, hi: usize, out: &mut Vec<u64>) {
        let len = hi - lo;
        if len == 0 {
            return;
        }
        if len == 1 {
            items[lo].flatten(out);
            return;
        }
        let mid = lo + len / 2;
        Self::flatten_range(items, lo, mid, out);
        Self::flatten_range(items, mid, hi, out);
    }

    /// Flattens leaves in colexicographical left-to-right order.
    pub fn flatten(&self, out: &mut Vec<u64>) {
        match self {
            Self::Leaf(v) => out.push(*v),
            Self::Tuple(items) => Self::flatten_range(items, 0, items.len(), out),
        }
    }
}

/// Hierarchical CuTe `Layout = (Shape, Stride)` with congruent shape and stride trees.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Layout {
    pub shape: IntTuple,
    pub stride: IntTuple,
}

impl Layout {
    /// Constructs a validated hierarchical layout from congruent `shape` and `stride` trees.
    pub fn new(shape: IntTuple, stride: IntTuple) -> Result<Self, LayoutError> {
        if !shape.is_congruent(&stride) {
            return Err(LayoutError::CongruenceMismatch);
        }
        let mut s_flat = Vec::new();
        shape.flatten(&mut s_flat);
        let mut has_zero = false;
        let mut i = 0usize;
        while !has_zero && i < s_flat.len() {
            if s_flat[i] == 0 {
                has_zero = true;
            }
            i += 1;
        }
        if has_zero {
            return Err(LayoutError::ZeroExtent);
        }
        Ok(Self { shape, stride })
    }

    /// Constructs a 1-level column-major layout from flat extents.
    pub fn col_major(extents: &[u64]) -> Result<Self, LayoutError> {
        Self::from_flat(&FlatLayout::compact_col_major(extents)?)
    }

    /// Constructs a 1-level row-major layout from flat extents.
    pub fn row_major(extents: &[u64]) -> Result<Self, LayoutError> {
        Self::from_flat(&FlatLayout::compact_row_major(extents)?)
    }

    /// Lifts a [`FlatLayout`] to a [`Layout`].
    pub fn from_flat(flat: &FlatLayout) -> Result<Self, LayoutError> {
        if flat.modes.len() == 1 {
            Self::new(
                IntTuple::Leaf(flat.modes[0].shape),
                IntTuple::Leaf(flat.modes[0].stride),
            )
        } else {
            let mut shapes = Vec::with_capacity(flat.modes.len());
            let mut strides = Vec::with_capacity(flat.modes.len());
            let mut i = 0usize;
            while i < flat.modes.len() {
                shapes.push(IntTuple::Leaf(flat.modes[i].shape));
                strides.push(IntTuple::Leaf(flat.modes[i].stride));
                i += 1;
            }
            Self::new(IntTuple::Tuple(shapes), IntTuple::Tuple(strides))
        }
    }

    fn check_congruent(&self) -> Result<(), LayoutError> {
        if !self.shape.is_congruent(&self.stride) {
            return Err(LayoutError::CongruenceMismatch);
        }
        Ok(())
    }

    /// Flattens this hierarchical layout into its equivalent [`FlatLayout`].
    pub fn flatten(&self) -> Result<FlatLayout, LayoutError> {
        self.check_congruent()?;
        let mut s = Vec::new();
        let mut d = Vec::new();
        self.shape.flatten(&mut s);
        self.stride.flatten(&mut d);
        let mut modes = Vec::with_capacity(s.len());
        let mut i = 0usize;
        while i < s.len() {
            modes.push(Mode { shape: s[i], stride: d[i] });
            i += 1;
        }
        FlatLayout::new(modes)
    }

    /// Extracts top-level sub-layout `mode_idx`.
    pub fn mode(&self, mode_idx: usize) -> Result<Self, LayoutError> {
        self.check_congruent()?;
        match (&self.shape, &self.stride) {
            (IntTuple::Tuple(sv), IntTuple::Tuple(dv)) => {
                if mode_idx >= sv.len() {
                    return Err(LayoutError::OutOfBounds);
                }
                Self::new(sv[mode_idx].clone_tree(), dv[mode_idx].clone_tree())
            }
            (IntTuple::Leaf(s), IntTuple::Leaf(d)) => {
                if mode_idx == 0 {
                    Self::new(IntTuple::Leaf(*s), IntTuple::Leaf(*d))
                } else {
                    Err(LayoutError::OutOfBounds)
                }
            }
            _ => Err(LayoutError::CongruenceMismatch),
        }
    }

    /// Projects this hierarchical layout onto the ordered subset of top-level modes `axes`.
    pub fn select(&self, axes: &[usize]) -> Result<Self, LayoutError> {
        self.check_congruent()?;
        if axes.is_empty() {
            return Self::new(IntTuple::Leaf(1), IntTuple::Leaf(0));
        }
        if axes.len() == 1 {
            return self.mode(axes[0]);
        }
        let mut out_s = Vec::with_capacity(axes.len());
        let mut out_d = Vec::with_capacity(axes.len());
        let mut err: Option<LayoutError> = None;
        let mut i = 0usize;
        while err.is_none() && i < axes.len() {
            match self.mode(axes[i]) {
                Ok(sub) => {
                    out_s.push(sub.shape);
                    out_d.push(sub.stride);
                }
                Err(e) => err = Some(e),
            }
            i += 1;
        }
        if let Some(e) = err {
            return Err(e);
        }
        Self::new(IntTuple::Tuple(out_s), IntTuple::Tuple(out_d))
    }

    /// Top-level rank.
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// Domain size.
    pub fn size(&self) -> Result<u64, LayoutError> {
        self.shape.size()
    }

    /// Codomain extent.
    pub fn cosize(&self) -> Result<u64, LayoutError> {
        self.flatten()?.cosize()
    }

    /// Evaluates the layout at 1D flat domain index `idx`.
    pub fn crd2idx(&self, idx: u64) -> Result<u64, LayoutError> {
        self.flatten()?.crd2idx(idx)
    }

    fn eval_mode_step(&self, i: usize, c: u64, off: u64) -> Result<u64, LayoutError> {
        let sub = self.mode(i)?;
        if c >= sub.size()? {
            return Err(LayoutError::OutOfBounds);
        }
        let part = sub.crd2idx(c)?;
        off.checked_add(part).ok_or(LayoutError::Overflow)
    }

    /// Evaluates the layout at top-level mode coordinates (each coordinate may be a flat index into
    /// its sub-layout).
    pub fn eval_modes(&self, coords: &[u64]) -> Result<u64, LayoutError> {
        self.check_congruent()?;
        if coords.len() != self.rank() {
            return Err(LayoutError::CongruenceMismatch);
        }
        let mut off: u64 = 0;
        let mut err: Option<LayoutError> = None;
        let mut i = 0usize;
        while err.is_none() && i < coords.len() {
            match self.eval_mode_step(i, coords[i], off) {
                Ok(next) => off = next,
                Err(e) => err = Some(e),
            }
            i += 1;
        }
        match err {
            Some(e) => Err(e),
            None => Ok(off),
        }
    }

    /// Coalesces the entire layout into its minimal flat form.
    pub fn coalesce(&self) -> Result<Self, LayoutError> {
        Self::from_flat(&self.flatten()?.coalesce()?)
    }

    fn compose_mode_step(
        a_flat: &FlatLayout,
        s: &IntTuple,
        d: &IntTuple,
        digits: &mut Digits,
    ) -> Result<Self, LayoutError> {
        let sub_rhs = Self::new(s.clone_tree(), d.clone_tree())?;
        Self::from_flat(&a_flat.compose_axes(&sub_rhs.flatten()?, digits)?)
    }

    /// Composes `self ∘ rhs` (preserving top-level tuple structure of `rhs` when mode-wise).
    pub fn compose(&self, rhs: &Self) -> Result<Self, LayoutError> {
        self.check_congruent()?;
        rhs.check_congruent()?;
        let a_flat = self.flatten()?;
        match (&rhs.shape, &rhs.stride) {
            (IntTuple::Tuple(rs), IntTuple::Tuple(rd)) => {
                let a_flat = a_flat.coalesced(true)?;
                let mut digits = a_flat.digits();
                let mut out_s = Vec::with_capacity(rs.len());
                let mut out_d = Vec::with_capacity(rd.len());
                let mut err: Option<LayoutError> = None;
                let mut i = 0usize;
                while err.is_none() && i < rs.len() {
                    match Self::compose_mode_step(&a_flat, &rs[i], &rd[i], &mut digits) {
                        Ok(sub_res) => {
                            out_s.push(sub_res.shape);
                            out_d.push(sub_res.stride);
                        }
                        Err(e) => err = Some(e),
                    }
                    i += 1;
                }
                if let Some(e) = err {
                    return Err(e);
                }
                let result = Self::new(IntTuple::Tuple(out_s), IntTuple::Tuple(out_d))?;
                if digits.carry {
                    a_flat.matches_composition(&rhs.flatten()?, &result.flatten()?)?;
                }
                Ok(result)
            }
            _ => Self::from_flat(&a_flat.compose(&rhs.flatten()?)?),
        }
    }

    /// CuTe complement `complement(self, cotarget)`.
    pub fn complement(&self, cotarget: u64) -> Result<Self, LayoutError> {
        Self::from_flat(&self.flatten()?.complement(cotarget)?)
    }

    fn divide_layouts(a: &Self, t: &Self) -> Result<(Self, Self), LayoutError> {
        let (tile, rest) = a.flatten()?.logical_divide(&t.flatten()?)?;
        let tile_l = Self::from_flat(&tile)?;
        let rest_l = Self::from_flat(&rest)?;
        Ok((tile_l, rest_l))
    }

    fn divide_mode_step(
        asv: &[IntTuple],
        adv: &[IntTuple],
        tsv: &[IntTuple],
        tdv: &[IntTuple],
        i: usize,
    ) -> Result<(Self, Self), LayoutError> {
        let sub_a = Self::new(asv[i].clone_tree(), adv[i].clone_tree())?;
        let sub_t = Self::new(tsv[i].clone_tree(), tdv[i].clone_tree())?;
        Self::divide_layouts(&sub_a, &sub_t)
    }

    /// CuTe logical divide `self / tiler`: returns a 2-mode layout `(tile, rest)` when `tiler` is
    /// a single layout, or mode-wise `((tile_0, rest_0), (tile_1, rest_1), ...)` when both `self`
    /// and `tiler` are tuples of matching rank.
    pub fn logical_divide(&self, tiler: &Self) -> Result<Self, LayoutError> {
        self.check_congruent()?;
        tiler.check_congruent()?;
        if let (IntTuple::Tuple(asv), IntTuple::Tuple(adv), IntTuple::Tuple(tsv), IntTuple::Tuple(tdv)) =
            (&self.shape, &self.stride, &tiler.shape, &tiler.stride)
        {
            if asv.len() == tsv.len() {
                let mut out_s = Vec::with_capacity(asv.len());
                let mut out_d = Vec::with_capacity(asv.len());
                let mut err: Option<LayoutError> = None;
                let mut i = 0usize;
                while err.is_none() && i < asv.len() {
                    match Self::divide_mode_step(asv, adv, tsv, tdv, i) {
                        Ok((tile_l, rest_l)) => {
                            out_s.push(IntTuple::pair(tile_l.shape, rest_l.shape));
                            out_d.push(IntTuple::pair(tile_l.stride, rest_l.stride));
                        }
                        Err(e) => err = Some(e),
                    }
                    i += 1;
                }
                if let Some(e) = err {
                    return Err(e);
                }
                return Self::new(IntTuple::Tuple(out_s), IntTuple::Tuple(out_d));
            }
        }
        let (tile_l, rest_l) = Self::divide_layouts(self, tiler)?;
        Self::new(
            IntTuple::pair(tile_l.shape, rest_l.shape),
            IntTuple::pair(tile_l.stride, rest_l.stride),
        )
    }

    fn zipped_divide_step(&self, i: usize, tiler: &Self) -> Result<(Self, Self), LayoutError> {
        let sub = self.mode(i)?;
        Self::divide_layouts(&sub, tiler)
    }

    /// CuTe zipped divide: partitions each mode `k` by `tilers[k]` and groups all tile modes into
    /// mode 0 and all rest modes into mode 1: `((tile_0, ..., tile_{r-1}), (rest_0, ..., rest_{r-1}))`.
    pub fn zipped_divide(&self, tilers: &[Layout]) -> Result<Self, LayoutError> {
        self.check_congruent()?;
        if tilers.len() != self.rank() {
            return Err(LayoutError::CongruenceMismatch);
        }
        let mut tile_s = Vec::with_capacity(tilers.len());
        let mut tile_d = Vec::with_capacity(tilers.len());
        let mut rest_s = Vec::with_capacity(tilers.len());
        let mut rest_d = Vec::with_capacity(tilers.len());
        let mut err: Option<LayoutError> = None;
        let mut i = 0usize;
        while err.is_none() && i < tilers.len() {
            match self.zipped_divide_step(i, &tilers[i]) {
                Ok((tl, rl)) => {
                    tile_s.push(tl.shape);
                    tile_d.push(tl.stride);
                    rest_s.push(rl.shape);
                    rest_d.push(rl.stride);
                }
                Err(e) => err = Some(e),
            }
            i += 1;
        }
        if let Some(e) = err {
            return Err(e);
        }
        Self::new(
            IntTuple::pair(IntTuple::Tuple(tile_s), IntTuple::Tuple(rest_s)),
            IntTuple::pair(IntTuple::Tuple(tile_d), IntTuple::Tuple(rest_d)),
        )
    }

    /// CuTe logical product `self * tiler` returning 2-mode layout `(tile, repetition)`.
    pub fn logical_product(&self, tiler: &Self) -> Result<Self, LayoutError> {
        self.check_congruent()?;
        tiler.check_congruent()?;
        let (base, rep) = self.flatten()?.logical_product(&tiler.flatten()?)?;
        let base_l = Self::from_flat(&base)?;
        let rep_l = Self::from_flat(&rep)?;
        Self::new(
            IntTuple::pair(base_l.shape, rep_l.shape),
            IntTuple::pair(base_l.stride, rep_l.stride),
        )
    }

    /// Returns `Some(base_stride)` if the flattened image is a single contiguous strided slice.
    pub fn contiguous_stride(&self) -> Result<Option<u64>, LayoutError> {
        self.flatten()?.contiguous_stride()
    }

    /// Whether the flattened layout covers a unit-stride contiguous slice `0..size()`.
    pub fn is_contiguous(&self) -> Result<bool, LayoutError> {
        self.flatten()?.is_contiguous()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinct_coordinates_of_interleaved_modes() {
        use std::collections::BTreeSet;

        // Overlapping stride intervals can still address distinct
        // elements. A third axis can also create a collision between
        // two otherwise disjoint residue classes.
        for a in 0..=7 {
            for b in 0..=7 {
                for c in 0..=7 {
                    let layout = FlatLayout::new(vec![
                        Mode { shape: 3, stride: a },
                        Mode { shape: 2, stride: b },
                        Mode { shape: 3, stride: c },
                    ]).unwrap();
                    let offsets: BTreeSet<_> = (0..18).map(|i| layout.crd2idx(i).unwrap()).collect();
                    assert_eq!(layout.is_injective().unwrap(), offsets.len() == 18, "{layout:?}");
                    assert_eq!(layout.is_bijective().unwrap(), offsets.iter().copied().eq(0..18), "{layout:?}");
                }
            }
        }
    }

    #[test]
    fn coalesce_preserves_crd2idx_pointwise() {
        let layout = FlatLayout::new(vec![
            Mode { shape: 4, stride: 1 },
            Mode { shape: 1, stride: 99 },
            Mode { shape: 8, stride: 4 },
            Mode { shape: 2, stride: 64 },
            Mode { shape: 3, stride: 128 },
        ])
        .unwrap();
        let coal = layout.coalesce().unwrap();
        assert_eq!(
            coal.modes,
            vec![
                Mode { shape: 32, stride: 1 },
                Mode { shape: 6, stride: 64 },
            ]
        );
        let n = layout.size().unwrap();
        assert_eq!(coal.size().unwrap(), n);
        for i in 0..n {
            assert_eq!(layout.crd2idx(i).unwrap(), coal.crd2idx(i).unwrap(), "at {i}");
        }
    }

    #[test]
    fn compose_matches_pointwise_application_on_2d_tiles() {
        // 16x32 row-major matrix: shape (16, 32), stride (32, 1)
        let mat = FlatLayout::compact_row_major(&[16, 32]).unwrap();
        // Strided 4x8 sub-tile sampling every 2nd row and every 4th col:
        // flat domain index of (r, c) in mat is `r + 16*c` (colex):
        let sub = FlatLayout::new(vec![
            Mode { shape: 4, stride: 2 },
            Mode { shape: 8, stride: 64 },
        ])
        .unwrap();
        let comp = mat.compose(&sub).unwrap();
        for i in 0..sub.size().unwrap() {
            let lhs = comp.crd2idx(i).unwrap();
            let rhs = mat.crd2idx(sub.crd2idx(i).unwrap()).unwrap();
            assert_eq!(lhs, rhs, "compose mismatch at {i}");
        }
    }

    #[test]
    fn composition_carries_across_tuple_axes() {
        let base = FlatLayout::new(vec![Mode { shape: 6, stride: 1 }, Mode { shape: 2, stride: 8 }]).unwrap();
        let b = FlatLayout::new(vec![Mode { shape: 3, stride: 2 }, Mode { shape: 2, stride: 3 }]).unwrap();
        let nested = Layout::from_flat(&base).unwrap();
        assert_eq!(base.compose(&b), Err(LayoutError::IndivisibleCompose));
        assert_eq!(nested.compose(&Layout::from_flat(&b).unwrap()), Err(LayoutError::IndivisibleCompose));
        let interleaved = FlatLayout::new(vec![
            Mode { shape: 2, stride: 1 }, Mode { shape: 2, stride: 3 }, Mode { shape: 2, stride: 5 },
        ]).unwrap();
        for modes in [
            vec![Mode { shape: 2, stride: 1 }, Mode { shape: 2, stride: 3 }],
            vec![Mode { shape: 3, stride: 3 }],
        ] {
            let sample = FlatLayout::new(modes).unwrap();
            let output = interleaved.compose(&sample).unwrap();
            for i in 0..sample.size().unwrap() {
                assert_eq!(output.crd2idx(i), interleaved.crd2idx(sample.crd2idx(i).unwrap()));
            }
        }
        let padded = FlatLayout::new(vec![Mode { shape: 6, stride: 1 }, Mode { shape: 1, stride: 8 }]).unwrap();
        let outer = FlatLayout::new(vec![Mode { shape: 2, stride: 6 }]).unwrap();
        assert_eq!(padded.compose(&outer).unwrap().crd2idx(1), padded.crd2idx(6));
        let block = FlatLayout::compact_col_major(&[4]).unwrap();
        assert_eq!(padded.logical_divide(&block), Err(LayoutError::IndivisibleCompose));
        let rows = FlatLayout::compact_col_major(&[12]).unwrap();
        let (tile, rest) = padded.logical_divide(&rows).unwrap();
        for i in 0..12 {
            let joint = tile.crd2idx(i).unwrap() + rest.crd2idx(0).unwrap();
            assert_eq!(joint, padded.crd2idx(i).unwrap());
        }
        for step in 1..12 {
            let samples = FlatLayout::new(vec![Mode { shape: 2, stride: step }]).unwrap();
            let selected = base.compose(&samples).unwrap();
            assert_eq!(selected.crd2idx(1), base.crd2idx(step));
        }
        for a in 1..6 {
            for b in 1..=11 - a {
                let sample = FlatLayout::new(vec![Mode { shape: 2, stride: a }, Mode { shape: 2, stride: b }]).unwrap();
                let sum = base.crd2idx(a).unwrap() + base.crd2idx(b).unwrap();
                let result = base.compose(&sample);
                if sum == base.crd2idx(a + b).unwrap() {
                    let composition = result.unwrap();
                    for index in 0..4 {
                        assert_eq!(composition.crd2idx(index), base.crd2idx(sample.crd2idx(index).unwrap()));
                    }
                } else {
                    assert_eq!(result, Err(LayoutError::IndivisibleCompose));
                }
            }
        }
    }

    #[test]
    fn complement_and_logical_divide_partition_domain_bijectively() {
        let mat = Layout::row_major(&[64, 128]).unwrap();
        let tiler_m = Layout::col_major(&[16]).unwrap();
        let tiler_n = Layout::col_major(&[32]).unwrap();
        let zipped = mat.zipped_divide(&[tiler_m, tiler_n]).unwrap();
        assert_eq!(zipped.size().unwrap(), 64 * 128);
        let tile_layout = zipped.mode(0).unwrap();
        let rest_layout = zipped.mode(1).unwrap();
        assert_eq!(tile_layout.size().unwrap(), 16 * 32);
        assert_eq!(rest_layout.size().unwrap(), 4 * 4);
        // Verify every tile coordinate `(tm, tn)` and block coordinate `(bm, bn)` maps to the exact
        // `(bm*16 + tm, bn*32 + tn)` element of `mat`.
        for bm in 0..4u64 {
            for bn in 0..4u64 {
                for tm in 0..16u64 {
                    for tn in 0..32u64 {
                        let got = tile_layout.eval_modes(&[tm, tn]).unwrap()
                            + rest_layout.eval_modes(&[bm, bn]).unwrap();
                        let exp = mat.eval_modes(&[bm * 16 + tm, bn * 32 + tn]).unwrap();
                        assert_eq!(got, exp);
                    }
                }
            }
        }
    }

    #[test]
    fn logical_product_replicates_tile_without_overlap() {
        let tile = Layout::col_major(&[4, 8]).unwrap();
        let grid = Layout::row_major(&[2, 3]).unwrap();
        let prod = tile.logical_product(&grid).unwrap();
        let flat = prod.flatten().unwrap();
        assert_eq!(flat.size().unwrap(), 4 * 8 * 2 * 3);
        assert!(flat.is_bijective().unwrap());
    }

    #[test]
    fn axis_projection_and_contiguous_stride_match_mesh_and_slice_semantics() {
        let mesh = FlatLayout::compact_row_major(&[2, 4, 3]).unwrap();
        assert!(mesh.is_contiguous().unwrap());
        assert_eq!(mesh.contiguous_stride().unwrap(), Some(1));
        assert_eq!(FlatLayout::compact_row_major(&[]).unwrap().size().unwrap(), 1);
        assert_eq!(FlatLayout::compact_row_major(&[2, 0, 3]), Err(LayoutError::ZeroExtent));

        let proj = mesh.row_major_projection(&[2, 0]).unwrap();
        assert_eq!(proj.size(), 6);
        for d0 in 0..2u64 {
            for d1 in 0..4u64 {
                for d2 in 0..3u64 {
                    let rank = mesh.eval_coords(&[d0, d1, d2]).unwrap();
                    assert_eq!(mesh.row_major_idx2crd(rank).unwrap(), vec![d0, d1, d2]);
                    assert_eq!(proj.project(rank), d2 * 2 + d0);
                }
            }
        }
        // Trailing slice (axes [1, 2]) is unit-stride contiguous; skipping middle axis ([0, 2]) is not.
        let tail = mesh.select(&[1, 2]).unwrap();
        assert!(tail.is_contiguous().unwrap());
        let gapped = mesh.select(&[0, 2]).unwrap();
        assert!(!gapped.is_contiguous().unwrap());
        assert_eq!(gapped.contiguous_stride().unwrap(), None);
        // Uniformly strided slice (axis [1], stride 3) reports base stride 3.
        let strided = mesh.select(&[1]).unwrap();
        assert_eq!(strided.contiguous_stride().unwrap(), Some(3));
        assert!(!strided.is_contiguous().unwrap());
    }

    #[test]
    fn wide_int_tuple_uses_logarithmic_depth_and_preserves_left_first_overflow() {
        let wide_a = IntTuple::Tuple(vec![IntTuple::Leaf(1); 16_384]);
        let wide_b = IntTuple::Tuple(vec![IntTuple::Leaf(1); 16_384]);
        assert!(wide_a.is_congruent(&wide_b));
        assert_eq!(wide_a.size().unwrap(), 1);
        let mut flat = Vec::new();
        wide_a.flatten(&mut flat);
        assert_eq!(flat.len(), 16_384);
        assert!(flat.iter().all(|&x| x == 1));
        // Left-first checked accumulation overflows before encountering a trailing zero.
        let left_ovf = IntTuple::Tuple(vec![
            IntTuple::Leaf(u64::MAX),
            IntTuple::Leaf(2),
            IntTuple::Leaf(0),
        ]);
        assert_eq!(left_ovf.size(), Err(LayoutError::Overflow));
        assert_eq!(wide_a.depth(), 1);
    }

    #[test]
    fn hierarchical_ops_reject_incongruent_and_zero_extent_layouts() {
        let valid = Layout::col_major(&[4, 8]).unwrap();
        let scalar = Layout::col_major(&[2]).unwrap();
        let flat8 = Layout::col_major(&[8]).unwrap();
        let bad_rhs = Layout {
            shape: IntTuple::pair(IntTuple::Leaf(2), IntTuple::Leaf(4)),
            stride: IntTuple::Tuple(vec![IntTuple::Leaf(1)]),
        };
        assert_eq!(valid.compose(&bad_rhs), Err(LayoutError::CongruenceMismatch));
        assert_eq!(valid.logical_divide(&bad_rhs), Err(LayoutError::CongruenceMismatch));
        assert_eq!(bad_rhs.logical_divide(&valid), Err(LayoutError::CongruenceMismatch));
        assert_eq!(bad_rhs.mode(0), Err(LayoutError::CongruenceMismatch));

        // Mixed Tuple/Leaf with equal flattened leaf counts must fail congruence before flattening.
        let mixed = Layout {
            shape: IntTuple::pair(IntTuple::Leaf(2), IntTuple::Tuple(vec![])),
            stride: IntTuple::Leaf(1),
        };
        assert_eq!(flat8.compose(&mixed), Err(LayoutError::CongruenceMismatch));
        assert_eq!(mixed.compose(&scalar), Err(LayoutError::CongruenceMismatch));
        assert_eq!(mixed.logical_divide(&scalar), Err(LayoutError::CongruenceMismatch));
        assert_eq!(flat8.logical_divide(&mixed), Err(LayoutError::CongruenceMismatch));
        assert_eq!(mixed.flatten(), Err(LayoutError::CongruenceMismatch));

        // Unequal-length Tuple with equal flattened leaf counts must also fail under a scalar tiler.
        let unequal_same_leaves = Layout {
            shape: IntTuple::pair(IntTuple::Leaf(4), IntTuple::Tuple(vec![])),
            stride: IntTuple::Tuple(vec![IntTuple::Leaf(1)]),
        };
        assert_eq!(
            unequal_same_leaves.logical_divide(&scalar),
            Err(LayoutError::CongruenceMismatch),
        );

        // Empty-rank incongruent layouts must fail even with empty coord/tiler/axes slices.
        let empty_mixed = Layout {
            shape: IntTuple::Tuple(vec![]),
            stride: IntTuple::Leaf(1),
        };
        assert_eq!(empty_mixed.eval_modes(&[]), Err(LayoutError::CongruenceMismatch));
        assert_eq!(empty_mixed.zipped_divide(&[]), Err(LayoutError::CongruenceMismatch));
        assert_eq!(empty_mixed.select(&[]), Err(LayoutError::CongruenceMismatch));

        // Valid empty-rank congruent layouts remain accepted and preserve rank 0.
        let empty_ok = Layout::new(IntTuple::Tuple(vec![]), IntTuple::Tuple(vec![])).unwrap();
        assert_eq!(empty_ok.eval_modes(&[]), Ok(0));
        assert_eq!(flat8.compose(&empty_ok), Ok(empty_ok.clone()));
        assert_eq!(empty_ok.zipped_divide(&[]).unwrap().rank(), 2);

        // Nested sibling incongruence must fail mode(0) as well.
        let nested_bad = Layout {
            shape: IntTuple::pair(IntTuple::Leaf(4), IntTuple::Tuple(vec![IntTuple::Leaf(2)])),
            stride: IntTuple::pair(IntTuple::Leaf(1), IntTuple::Leaf(1)),
        };
        assert_eq!(nested_bad.mode(0), Err(LayoutError::CongruenceMismatch));

        let zero_leaf = Layout {
            shape: IntTuple::Leaf(0),
            stride: IntTuple::Leaf(1),
        };
        assert_eq!(zero_leaf.mode(0), Err(LayoutError::ZeroExtent));
    }
}
