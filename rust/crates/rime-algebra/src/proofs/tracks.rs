//! Stateful SSA-var trackers for multi-op structural invariants (`NormTrack`, `SoftmaxTrack`).

use super::{
    Apart, DtypeInfo, Magnitude, NOWHERE, ProofError, UNIT, aligned_unit_axes, held_apart,
    move_kept_checked,
};

fn contains_axis(axes: &[usize], axis: usize) -> bool {
    for &ax in axes {
        if ax == axis {
            return true;
        }
    }
    false
}

fn is_axis_subset(sub: &[usize], sup: &[usize]) -> bool {
    for &ax in sub {
        if !contains_axis(sup, ax) {
            return false;
        }
    }
    true
}

fn ensure_slot<T: Clone>(slots: &mut Vec<Option<T>>, idx: usize) -> Result<(), ProofError> {
    let needed = idx.checked_add(1).ok_or(ProofError::ArithmeticOverflow)?;
    if needed > slots.len() {
        slots
            .try_reserve(needed - slots.len())
            .map_err(|_| ProofError::ArithmeticOverflow)?;
        slots.resize(needed, None);
    }
    Ok(())
}

fn validate_axes(in_rank: usize, axes: &[usize]) -> Result<(), ProofError> {
    for &ax in axes {
        if ax >= in_rank {
            return Err(ProofError::InvalidShape("reduction axis out of range for rank"));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeptRef {
    Inline { axes: [Option<usize>; 8], len: u8 },
    Spill { start: usize, len: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SqSumEntry {
    root: usize,
    kept: KeptRef,
    floored: bool,
    minexp: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NormEntry {
    root: usize,
    kept: KeptRef,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SoftmaxMaxEntry {
    root: usize,
    kept: Vec<Option<usize>>,
}

/// Verified L2-norm denominator tracker (`sum(x^2, axes) + eps`, `eps > 0`) using dense
/// SSA-var-indexed tables and inline stack-allocated kept-axis arrays for rank <= 8 (with
/// automatic spill pool for rank > 8; pure safe sequential Rust, Aeneas-extractable).
#[derive(Debug, Clone, Default)]
pub struct NormTrack {
    origin: Vec<Option<usize>>,
    squared: Vec<Option<(usize, i64)>>,
    sq_sum: Vec<Option<SqSumEntry>>,
    inv_norm: Vec<Option<NormEntry>>,
    pos_norm: Vec<Option<NormEntry>>,
    kept_pool: Vec<Option<usize>>,
}

fn slices_eq_i64(a: &[i64], b: &[i64]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0usize;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn broadcast_kept_inline(
    kept: &[Option<usize>],
    in_shape: &[i64],
    out_shape: &[i64],
    dims: &[usize],
    out: &mut [Option<usize>; 8],
) -> Result<(), ProofError> {
    let out_rank = out_shape.len();
    if kept.len() != in_shape.len() || dims.len() != in_shape.len() {
        return Err(ProofError::InvalidBroadcastDims(
            "broadcast_kept requires kept.len() == in_shape.len() == dims.len()",
        ));
    }
    let mut i = 0usize;
    while i < in_shape.len() {
        if in_shape[i] < 0 {
            return Err(ProofError::InvalidShape(
                "broadcast_kept requires non-negative shape extents",
            ));
        }
        i += 1;
    }
    let mut j = 0usize;
    while j < out_rank {
        if out_shape[j] < 0 {
            return Err(ProofError::InvalidShape(
                "broadcast_kept requires non-negative shape extents",
            ));
        }
        out[j] = None;
        j += 1;
    }
    let mut seen = [false; 8];
    let mut in_ax = 0usize;
    while in_ax < dims.len() {
        let out_ax = dims[in_ax];
        if out_ax >= out_rank {
            return Err(ProofError::InvalidBroadcastDims(
                "broadcast dimension index out of range for out_shape",
            ));
        }
        if seen[out_ax] {
            return Err(ProofError::InvalidBroadcastDims(
                "duplicate output axis in broadcast dimensions",
            ));
        }
        seen[out_ax] = true;
        if in_shape[in_ax] == out_shape[out_ax] {
            out[out_ax] = kept[in_ax];
        }
        in_ax += 1;
    }
    Ok(())
}

impl NormTrack {
    /// Pre-sizes all SSA-var tables for `num_vars` slots so repeated provenance recording avoids
    /// incremental reallocation.
    pub fn with_capacity(num_vars: usize) -> Self {
        Self {
            origin: vec![None; num_vars],
            squared: vec![None; num_vars],
            sq_sum: vec![None; num_vars],
            inv_norm: vec![None; num_vars],
            pos_norm: vec![None; num_vars],
            kept_pool: Vec::new(),
        }
    }

    fn canon(&self, var: usize) -> usize {
        if let Some(Some(root)) = self.origin.get(var) {
            *root
        } else {
            var
        }
    }

    fn kept_slice<'a>(&'a self, kept: &'a KeptRef) -> &'a [Option<usize>] {
        match kept {
            KeptRef::Inline { axes, len } => &axes[..(*len as usize)],
            KeptRef::Spill { start, len } => &self.kept_pool[*start..*start + *len],
        }
    }

    fn store_kept(&mut self, slice: &[Option<usize>]) -> KeptRef {
        if slice.len() <= 8 {
            let mut axes = [None; 8];
            let mut i = 0usize;
            while i < slice.len() {
                axes[i] = slice[i];
                i += 1;
            }
            KeptRef::Inline {
                axes,
                len: slice.len() as u8,
            }
        } else {
            let start = self.kept_pool.len();
            self.kept_pool.extend_from_slice(slice);
            KeptRef::Spill {
                start,
                len: slice.len(),
            }
        }
    }

    fn copy_kept_from(&mut self, src: &Self, kept: KeptRef) -> KeptRef {
        match kept {
            KeptRef::Inline { .. } => kept,
            KeptRef::Spill { start, len } => {
                let dst_start = self.kept_pool.len();
                self.kept_pool
                    .extend_from_slice(&src.kept_pool[start..start + len]);
                KeptRef::Spill {
                    start: dst_start,
                    len,
                }
            }
        }
    }

    fn move_kept_ref(
        &mut self,
        kept: KeptRef,
        in_shape: &[i64],
        out_shape: &[i64],
        broadcast_dims: Option<&[usize]>,
    ) -> Result<Option<KeptRef>, ProofError> {
        let kept_len = match kept {
            KeptRef::Inline { len, .. } => len as usize,
            KeptRef::Spill { len, .. } => len,
        };
        if kept_len != in_shape.len() {
            return Ok(None);
        }
        if let Some(dims) = broadcast_dims
            && out_shape.len() <= 8
        {
            let mut buf = [None; 8];
            let src_slice: &[Option<usize>] = match &kept {
                KeptRef::Inline { axes, len } => &axes[..(*len as usize)],
                KeptRef::Spill { start, len } => &self.kept_pool[*start..*start + *len],
            };
            broadcast_kept_inline(src_slice, in_shape, out_shape, dims, &mut buf)?;
            return Ok(Some(KeptRef::Inline {
                axes: buf,
                len: out_shape.len() as u8,
            }));
        }
        let moved = {
            let src_slice = self.kept_slice(&kept);
            move_kept_checked(src_slice, in_shape, out_shape, broadcast_dims)?
        };
        Ok(moved.map(|v| self.store_kept(&v)))
    }

    pub fn record_lossless_cast(&mut self, src: usize, out: usize) -> Result<(), ProofError> {
        let root = self.canon(src);
        ensure_slot(&mut self.origin, out)?;
        self.origin[out] = Some(root);
        if let Some(Some(entry)) = self.sq_sum.get(src).copied() {
            ensure_slot(&mut self.sq_sum, out)?;
            self.sq_sum[out] = Some(entry);
        }
        if let Some(Some(entry)) = self.inv_norm.get(src).copied() {
            ensure_slot(&mut self.inv_norm, out)?;
            self.inv_norm[out] = Some(entry);
        }
        if let Some(Some(entry)) = self.pos_norm.get(src).copied() {
            ensure_slot(&mut self.pos_norm, out)?;
            self.pos_norm[out] = Some(entry);
        }
        Ok(())
    }

    pub fn record_square(
        &mut self,
        src: usize,
        out: usize,
        minexp: i64,
        src_finite: bool,
    ) -> Result<(), ProofError> {
        if !src_finite {
            return Ok(());
        }
        let root = self.canon(src);
        ensure_slot(&mut self.squared, out)?;
        self.squared[out] = Some((root, minexp));
        Ok(())
    }

    pub fn record_reduce_sum(
        &mut self,
        src: usize,
        out: usize,
        in_rank: usize,
        axes: &[usize],
        out_minexp: i64,
    ) -> Result<(), ProofError> {
        validate_axes(in_rank, axes)?;
        if let Some(Some((root, sq_minexp))) = self.squared.get(src).copied() {
            let kept = if in_rank <= 8 {
                let mut buf = [None; 8];
                let mut kept_len = 0usize;
                let mut ax = 0usize;
                while ax < in_rank {
                    if !contains_axis(axes, ax) {
                        buf[kept_len] = Some(ax);
                        kept_len += 1;
                    }
                    ax += 1;
                }
                KeptRef::Inline {
                    axes: buf,
                    len: kept_len as u8,
                }
            } else {
                let start = self.kept_pool.len();
                let mut kept_len = 0usize;
                for ax in 0..in_rank {
                    if !contains_axis(axes, ax) {
                        self.kept_pool.push(Some(ax));
                        kept_len += 1;
                    }
                }
                KeptRef::Spill {
                    start,
                    len: kept_len,
                }
            };
            ensure_slot(&mut self.sq_sum, out)?;
            self.sq_sum[out] = Some(SqSumEntry {
                root,
                kept,
                floored: false,
                minexp: if sq_minexp > out_minexp {
                    sq_minexp
                } else {
                    out_minexp
                },
            });
        }
        Ok(())
    }

    pub fn propagate_layout(
        &mut self,
        src: usize,
        out: usize,
        in_shape: &[i64],
        out_shape: &[i64],
        broadcast_dims: Option<&[usize]>,
    ) -> Result<(), ProofError> {
        if in_shape.iter().any(|&d| d < 0) || out_shape.iter().any(|&d| d < 0) {
            return Err(ProofError::InvalidShape("negative shape extent"));
        }
        if let Some(dims) = broadcast_dims {
            if dims.len() != in_shape.len() {
                return Err(ProofError::InvalidBroadcastDims(
                    "broadcast_dims length must match in_shape",
                ));
            }
            for &ax in dims {
                if ax >= out_shape.len() {
                    return Err(ProofError::InvalidBroadcastDims(
                        "broadcast dimension out of range",
                    ));
                }
            }
        }
        if let Some(Some(entry)) = self.sq_sum.get(src).copied()
            && let Some(kept) = self.move_kept_ref(entry.kept, in_shape, out_shape, broadcast_dims)?
        {
            ensure_slot(&mut self.sq_sum, out)?;
            self.sq_sum[out] = Some(SqSumEntry {
                root: entry.root,
                kept,
                floored: entry.floored,
                minexp: entry.minexp,
            });
        }
        if let Some(Some(entry)) = self.inv_norm.get(src).copied()
            && let Some(kept) = self.move_kept_ref(entry.kept, in_shape, out_shape, broadcast_dims)?
        {
            ensure_slot(&mut self.inv_norm, out)?;
            self.inv_norm[out] = Some(NormEntry {
                root: entry.root,
                kept,
            });
        }
        if let Some(Some(entry)) = self.pos_norm.get(src).copied()
            && let Some(kept) = self.move_kept_ref(entry.kept, in_shape, out_shape, broadcast_dims)?
        {
            ensure_slot(&mut self.pos_norm, out)?;
            self.pos_norm[out] = Some(NormEntry {
                root: entry.root,
                kept,
            });
        }
        Ok(())
    }

    pub fn record_add_or_max(
        &mut self,
        is_max: bool,
        cand: usize,
        other_apart: Apart,
        out: usize,
    ) -> Result<(), ProofError> {
        other_apart.validated()?;
        if !other_apart.number || other_apart.sign <= 0 {
            return Ok(());
        }
        if let Some(Some(entry)) = self.sq_sum.get(cand).copied() {
            let above_ok = match other_apart.above() {
                Some(a) => a >= entry.minexp,
                None => false,
            };
            ensure_slot(&mut self.sq_sum, out)?;
            self.sq_sum[out] = Some(SqSumEntry {
                floored: entry.floored || above_ok,
                ..entry
            });
        }
        if is_max && let Some(Some(pos)) = self.pos_norm.get(cand).copied() {
            ensure_slot(&mut self.pos_norm, out)?;
            self.pos_norm[out] = Some(pos);
        }
        Ok(())
    }

    pub fn record_root(&mut self, is_rsqrt: bool, src: usize, out: usize) -> Result<(), ProofError> {
        if let Some(Some(entry)) = self.sq_sum.get(src).copied()
            && entry.floored
        {
            let norm = NormEntry {
                root: entry.root,
                kept: entry.kept,
            };
            if is_rsqrt {
                ensure_slot(&mut self.inv_norm, out)?;
                self.inv_norm[out] = Some(norm);
            } else {
                ensure_slot(&mut self.pos_norm, out)?;
                self.pos_norm[out] = Some(norm);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn check_unit_scale(
        &self,
        is_mul: bool,
        scaled: usize,
        scaled_shape: &[i64],
        scaled_finite: bool,
        divisor: usize,
        out_shape: &[i64],
        out_dtype: DtypeInfo,
    ) -> Option<(Magnitude, Apart)> {
        if !scaled_finite {
            return None;
        }
        let entry = if is_mul {
            self.inv_norm.get(divisor)?.as_ref()?
        } else {
            self.pos_norm.get(divisor)?.as_ref()?
        };
        let kept = self.kept_slice(&entry.kept);
        if self.canon(scaled) != entry.root
            || !slices_eq_i64(scaled_shape, out_shape)
            || !aligned_unit_axes(kept, out_shape.len())
        {
            return None;
        }
        let last = matches!(kept.last(), Some(None));
        Some((
            UNIT + 1,
            held_apart(
                Apart {
                    floor: None,
                    sign: 0,
                    number: true,
                    finite: true,
                    unit_norm: last,
                    dyadic_scale: false,
                    nonzero_floor: None,
                },
                Some(out_dtype),
            ),
        ))
    }

    /// Maps tracked norm provenance into a peeled call body (`_NormTrack.child`).
    pub fn child(&self, pairs: &[(usize, usize)]) -> Result<Self, ProofError> {
        let mut by_origin: Vec<(usize, usize)> = Vec::new();
        for &(outer, inner) in pairs {
            let root = self.canon(outer);
            let mut found = false;
            for &(r, _) in &by_origin {
                if r == root {
                    found = true;
                    break;
                }
            }
            if !found {
                by_origin.push((root, inner));
            }
        }
        let lookup_origin = |root: usize| -> Option<usize> {
            for &(r, inner) in &by_origin {
                if r == root {
                    return Some(inner);
                }
            }
            None
        };
        let mut out = Self::default();
        for &(outer, inner) in pairs {
            if let Some(Some((root, minexp))) = self.squared.get(outer).copied()
                && let Some(mapped_root) = lookup_origin(root)
            {
                ensure_slot(&mut out.squared, inner)?;
                out.squared[inner] = Some((mapped_root, minexp));
            }
            if let Some(Some(entry)) = self.sq_sum.get(outer).copied()
                && let Some(mapped_root) = lookup_origin(entry.root)
            {
                let kept = out.copy_kept_from(self, entry.kept);
                ensure_slot(&mut out.sq_sum, inner)?;
                out.sq_sum[inner] = Some(SqSumEntry {
                    root: mapped_root,
                    kept,
                    ..entry
                });
            }
            if let Some(Some(entry)) = self.inv_norm.get(outer).copied()
                && let Some(mapped_root) = lookup_origin(entry.root)
            {
                let kept = out.copy_kept_from(self, entry.kept);
                ensure_slot(&mut out.inv_norm, inner)?;
                out.inv_norm[inner] = Some(NormEntry {
                    root: mapped_root,
                    kept,
                });
            }
            if let Some(Some(entry)) = self.pos_norm.get(outer).copied()
                && let Some(mapped_root) = lookup_origin(entry.root)
            {
                let kept = out.copy_kept_from(self, entry.kept);
                ensure_slot(&mut out.pos_norm, inner)?;
                out.pos_norm[inner] = Some(NormEntry {
                    root: mapped_root,
                    kept,
                });
            }
        }
        Ok(out)
    }
}

/// Verified max-shifted softmax tracker (`reduce_max -> sub -> exp/exp2 -> reduce_sum`) using
/// dense SSA-var-indexed tables (pure safe sequential Rust, Aeneas-extractable).
#[derive(Debug, Clone, Default)]
pub struct SoftmaxTrack {
    origin: Vec<Option<usize>>,
    max_of: Vec<Option<SoftmaxMaxEntry>>,
    nonpos_max: Vec<Option<Vec<usize>>>,
    unit_exp: Vec<Option<Vec<usize>>>,
    neg_inf: Vec<bool>,
    zero: Vec<bool>,
}

impl SoftmaxTrack {
    fn canon(&self, var: usize) -> usize {
        if let Some(Some(root)) = self.origin.get(var) {
            *root
        } else {
            var
        }
    }

    pub fn mark_neg_inf(&mut self, var: usize) -> Result<(), ProofError> {
        let needed = var.checked_add(1).ok_or(ProofError::ArithmeticOverflow)?;
        if needed > self.neg_inf.len() {
            self.neg_inf
                .try_reserve(needed - self.neg_inf.len())
                .map_err(|_| ProofError::ArithmeticOverflow)?;
            self.neg_inf.resize(needed, false);
        }
        self.neg_inf[var] = true;
        Ok(())
    }

    pub fn is_neg_inf(&self, var: usize) -> bool {
        self.neg_inf.get(var).copied().unwrap_or(false)
    }

    pub fn mark_zero(&mut self, var: usize) -> Result<(), ProofError> {
        let needed = var.checked_add(1).ok_or(ProofError::ArithmeticOverflow)?;
        if needed > self.zero.len() {
            self.zero
                .try_reserve(needed - self.zero.len())
                .map_err(|_| ProofError::ArithmeticOverflow)?;
            self.zero.resize(needed, false);
        }
        self.zero[var] = true;
        Ok(())
    }

    pub fn is_zero(&self, var: usize) -> bool {
        self.zero.get(var).copied().unwrap_or(false)
    }

    /// Selecting between zero and a `nonpos_max` term (every element `<= 0` with at least one
    /// zero along the reduced axes) preserves `nonpos_max` for any boolean mask.
    pub fn record_select_zero(&mut self, src: usize, out: usize) -> Result<(), ProofError> {
        if let Some(Some(entry)) = self.nonpos_max.get(src).cloned() {
            ensure_slot(&mut self.nonpos_max, out)?;
            self.nonpos_max[out] = Some(entry);
        }
        Ok(())
    }

    pub fn passthrough(&mut self, src: usize, out: usize) -> Result<(), ProofError> {
        let root = self.canon(src);
        ensure_slot(&mut self.origin, out)?;
        self.origin[out] = Some(root);
        if let Some(Some(entry)) = self.max_of.get(src).cloned() {
            ensure_slot(&mut self.max_of, out)?;
            self.max_of[out] = Some(entry);
        }
        if let Some(Some(entry)) = self.nonpos_max.get(src).cloned() {
            ensure_slot(&mut self.nonpos_max, out)?;
            self.nonpos_max[out] = Some(entry);
        }
        if let Some(Some(entry)) = self.unit_exp.get(src).cloned() {
            ensure_slot(&mut self.unit_exp, out)?;
            self.unit_exp[out] = Some(entry);
        }
        if self.is_neg_inf(src) {
            self.mark_neg_inf(out)?;
        }
        if self.is_zero(src) {
            self.mark_zero(out)?;
        }
        Ok(())
    }

    pub fn record_reduce_max(
        &mut self,
        src: usize,
        out: usize,
        in_rank: usize,
        axes: &[usize],
    ) -> Result<(), ProofError> {
        validate_axes(in_rank, axes)?;
        let mut kept = Vec::new();
        for ax in 0..in_rank {
            if !contains_axis(axes, ax) {
                kept.push(Some(ax));
            }
        }
        let root = self.canon(src);
        ensure_slot(&mut self.max_of, out)?;
        self.max_of[out] = Some(SoftmaxMaxEntry { root, kept });
        Ok(())
    }

    pub fn record_max_with_neg_inf(&mut self, cand: usize, out: usize) -> Result<(), ProofError> {
        if let Some(Some(entry)) = self.max_of.get(cand).cloned() {
            ensure_slot(&mut self.max_of, out)?;
            self.max_of[out] = Some(entry);
        }
        Ok(())
    }

    pub fn propagate_layout(
        &mut self,
        src: usize,
        out: usize,
        in_shape: &[i64],
        out_shape: &[i64],
        broadcast_dims: Option<&[usize]>,
    ) -> Result<(), ProofError> {
        if in_shape.iter().any(|&d| d < 0) || out_shape.iter().any(|&d| d < 0) {
            return Err(ProofError::InvalidShape("negative shape extent"));
        }
        if let Some(dims) = broadcast_dims {
            if dims.len() != in_shape.len() {
                return Err(ProofError::InvalidBroadcastDims(
                    "broadcast_dims length must match in_shape",
                ));
            }
            for &ax in dims {
                if ax >= out_shape.len() {
                    return Err(ProofError::InvalidBroadcastDims(
                        "broadcast dimension out of range",
                    ));
                }
            }
        }
        if let Some(Some(entry)) = self.max_of.get(src).cloned()
            && entry.kept.len() == in_shape.len()
            && let Some(moved) = move_kept_checked(&entry.kept, in_shape, out_shape, broadcast_dims)?
        {
            ensure_slot(&mut self.max_of, out)?;
            self.max_of[out] = Some(SoftmaxMaxEntry {
                root: entry.root,
                kept: moved,
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_sub(
        &mut self,
        left: usize,
        left_shape: &[i64],
        right: usize,
        out: usize,
        out_shape: &[i64],
        out_dtype: DtypeInfo,
        bound: Option<Magnitude>,
        proved: Apart,
    ) -> Result<(Option<Magnitude>, Apart), ProofError> {
        if let Some(Some(entry)) = self.max_of.get(right).cloned()
            && self.canon(left) == entry.root
            && left_shape == out_shape
            && aligned_unit_axes(&entry.kept, out_shape.len())
        {
            let mut red = Vec::new();
            for (ax, k) in entry.kept.iter().enumerate() {
                if k.is_none() {
                    red.push(ax);
                }
            }
            ensure_slot(&mut self.nonpos_max, out)?;
            self.nonpos_max[out] = Some(red);
            let refined = held_apart(
                Apart {
                    floor: proved.floor,
                    sign: -1,
                    number: true,
                    finite: proved.finite,
                    ..NOWHERE
                },
                Some(out_dtype),
            );
            return Ok((if refined.finite { bound } else { None }, refined));
        }
        Ok((bound, proved))
    }

    pub fn record_exp(&mut self, src: usize, out: usize) -> Result<(), ProofError> {
        if let Some(Some(red)) = self.nonpos_max.get(src).cloned() {
            ensure_slot(&mut self.unit_exp, out)?;
            self.unit_exp[out] = Some(red);
        }
        Ok(())
    }

    pub fn step_reduce_sum(
        &self,
        src: usize,
        axes: &[usize],
        out_dtype: DtypeInfo,
        bound: Option<Magnitude>,
        proved: Apart,
    ) -> (Option<Magnitude>, Apart) {
        if let Some(Some(red)) = self.unit_exp.get(src)
            && is_axis_subset(red, axes)
        {
            let floor = match proved.floor {
                Some(f) if f > 0 => Some(f),
                _ => Some(0),
            };
            let refined = held_apart(
                Apart {
                    floor,
                    sign: 1,
                    number: true,
                    finite: proved.finite,
                    ..NOWHERE
                },
                Some(out_dtype),
            );
            return (if refined.finite { bound } else { None }, refined);
        }
        (bound, proved)
    }

    /// Maps tracked softmax provenance into a peeled call body (`_SoftmaxTrack.child`).
    pub fn child(&self, pairs: &[(usize, usize)]) -> Result<Self, ProofError> {
        let mut by_origin: Vec<(usize, usize)> = Vec::new();
        for &(outer, inner) in pairs {
            let root = self.canon(outer);
            let mut found = false;
            for &(r, _) in &by_origin {
                if r == root {
                    found = true;
                    break;
                }
            }
            if !found {
                by_origin.push((root, inner));
            }
        }
        let lookup_origin = |root: usize| -> Option<usize> {
            for &(r, inner) in &by_origin {
                if r == root {
                    return Some(inner);
                }
            }
            None
        };
        let mut out = Self::default();
        for &(outer, inner) in pairs {
            if let Some(Some(entry)) = self.max_of.get(outer).cloned()
                && let Some(mapped_root) = lookup_origin(entry.root)
            {
                ensure_slot(&mut out.max_of, inner)?;
                out.max_of[inner] = Some(SoftmaxMaxEntry {
                    root: mapped_root,
                    ..entry
                });
            }
            if let Some(Some(entry)) = self.nonpos_max.get(outer).cloned() {
                ensure_slot(&mut out.nonpos_max, inner)?;
                out.nonpos_max[inner] = Some(entry);
            }
            if let Some(Some(entry)) = self.unit_exp.get(outer).cloned() {
                ensure_slot(&mut out.unit_exp, inner)?;
                out.unit_exp[inner] = Some(entry);
            }
            if self.is_neg_inf(outer) {
                out.mark_neg_inf(inner)?;
            }
            if self.is_zero(outer) {
                out.mark_zero(inner)?;
            }
        }
        Ok(out)
    }
}
