//! Formally verified (Verus unbounded SMT) CUDA driver & PJRT-boundary safety checks for
//! `rime-pjrt-cuda`.
//!
//! Compiled directly by Cargo (under `#[cfg(not(verus_keep_ghost))]`) AND verified directly by
//! Verus (`rust/verus/rime_pjrt_cuda_abi.rs`, under `#[cfg(verus_keep_ghost)]`) with zero shadow
//! models, zero `external_body` functions, and zero `assume_specification` declarations.
//!
//! Owns:
//! 1. CUDA 12.8+ driver floor admission and monotone PTX ISA ceiling mapping
//!    (`check_driver_floor_ok`, `driver_ptx_for_cuda_version`).
//! 2. Foreign device buffer span validation (`validate_foreign_device_span`) guarding
//!    `RawDeviceBuffer::foreign` / `Tensor::from_storage`.
//! 3. Multi-rank NCCL communicator ID slice bounds (`comm_id_byte_range`).
//! 4. Typed collective element-count divisibility (`collective_element_count`) and checked
//!    ragged all-to-all row byte-stride arithmetic (`checked_row_bytes`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(not(verus_keep_ghost))]
macro_rules! proof {
    ($($tt:tt)*) => {};
}

#[cfg(verus_keep_ghost)]
vstd::prelude::verus! {
    /// Minimum CUDA driver version supported by `rime_cuda` (CUDA 12.8 / NVIDIA driver 570+).
    pub spec const SPEC_MIN_CUDA_DRIVER_VERSION: i32 = 12_080;

    /// Mathematical specification of `driver_ptx_for_cuda_version`.
    pub open spec fn ptx_version_spec(version: int) -> (int, int) {
        if version < SPEC_MIN_CUDA_DRIVER_VERSION as int {
            (8, 7)
        } else {
            let major = version / 1000;
            let minor = (version % 1000) / 10;
            if major == 12 {
                if minor == 8 { (8, 7) } else { (8, 8) }
            } else if major == 13 {
                (9, minor)
            } else {
                (10, 0)
            }
        }
    }

    /// Lexicographic ordering on `(major, minor)` PTX ISA versions.
    pub open spec fn ptx_le(a: (int, int), b: (int, int)) -> bool {
        a.0 < b.0 || (a.0 == b.0 && a.1 <= b.1)
    }

    /// Product of every dimension in `dims` (1 for an empty slice).
    pub open spec fn dims_product_spec(dims: Seq<u64>) -> nat
        decreases dims.len(),
    {
        if dims.len() == 0 {
            1nat
        } else {
            (dims.last() as nat) * dims_product_spec(dims.drop_last())
        }
    }

    proof fn lemma_product_zero_if_contains_zero(dims: Seq<u64>, z: int)
        requires
            0 <= z < dims.len(),
            dims[z] == 0,
        ensures
            dims_product_spec(dims) == 0,
        decreases dims.len(),
    {
        if z == dims.len() - 1 {
            assert(dims.last() == 0u64);
        } else {
            lemma_product_zero_if_contains_zero(dims.drop_last(), z);
            assert((dims.last() as nat) * 0nat == 0nat);
        }
    }

    proof fn lemma_product_prefix_le(dims: Seq<u64>, n: int)
        requires
            0 <= n <= dims.len(),
            forall|i: int| 0 <= i < dims.len() ==> dims[i] > 0,
        ensures
            dims_product_spec(dims.take(n)) <= dims_product_spec(dims),
        decreases dims.len() - n,
    {
        if n < dims.len() {
            let p_n = dims_product_spec(dims.take(n));
            let d = dims[n] as nat;
            assert(dims.take(n + 1).drop_last() =~= dims.take(n));
            assert(dims.take(n + 1).last() == dims[n]);
            assert(dims_product_spec(dims.take(n + 1)) == d * p_n);
            assert(p_n <= d * p_n) by (nonlinear_arith)
                requires
                    d >= 1,
            ;
            lemma_product_prefix_le(dims, n + 1);
        } else {
            assert(dims.take(n) =~= dims);
        }
    }

    proof fn lemma_mul_le_monotone(a: nat, b: nat, c: nat)
        requires
            a <= b,
        ensures
            a * c <= b * c,
    {
        assert(a * c <= b * c) by (nonlinear_arith)
            requires
                a <= b,
        ;
    }

    proof fn lemma_comm_range_within_count(nth: nat, count: nat, id_bytes: nat)
        requires
            nth < count,
            id_bytes > 0,
        ensures
            nth * id_bytes + id_bytes <= count * id_bytes,
    {
        assert(nth * id_bytes + id_bytes == (nth + 1) * id_bytes) by (nonlinear_arith);
        lemma_mul_le_monotone(nth + 1, count, id_bytes);
    }

    /// Monotonicity of PTX ISA mapping for all supported CUDA 12.8+ driver versions.
    pub proof fn lemma_ptx_version_monotone(v1: int, v2: int)
        requires
            SPEC_MIN_CUDA_DRIVER_VERSION as int <= v1 <= v2,
        ensures
            ptx_le((8, 7), ptx_version_spec(v1)),
            ptx_le(ptx_version_spec(v1), ptx_version_spec(v2)),
    {
        let m1 = v1 / 1000;
        let m2 = v2 / 1000;
        assert(12 <= m1 && m1 <= m2);
        if m1 == m2 {
            let r1 = v1 % 1000;
            let r2 = v2 % 1000;
            assert(v1 == m1 * 1000 + r1 && v2 == m2 * 1000 + r2);
            assert(r1 <= r2);
            assert(r1 / 10 <= r2 / 10);
        }
    }
}

/// Returns the minimum CUDA driver version supported by `rime_cuda` (`12_080`, CUDA 12.8 /
/// NVIDIA driver 570+).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(returns SPEC_MIN_CUDA_DRIVER_VERSION))]
#[inline]
pub const fn min_cuda_driver_version() -> i32 {
    12_080
}

/// Returns whether `version` satisfies the minimum CUDA 12.8 (`12_080`) driver floor.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret => ensures ret <==> version >= SPEC_MIN_CUDA_DRIVER_VERSION
))]
pub const fn check_driver_floor_ok(version: i32) -> bool {
    version >= min_cuda_driver_version()
}

/// Maps a live CUDA 12.8+ driver version (`cuDriverGetVersion`: `major * 1000 + minor * 10`) to
/// its maximum supported PTX ISA (`12.8 -> 8.7`, `12.9 -> 8.8`, `13.x -> 9.x`, `14+ -> 10.0`).
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret => ensures
        (ret.0 as int, ret.1 as int) == ptx_version_spec(version as int),
        version >= SPEC_MIN_CUDA_DRIVER_VERSION ==> ptx_le((8, 7), (ret.0 as int, ret.1 as int)),
))]
pub const fn driver_ptx_for_cuda_version(version: i32) -> (u16, u16) {
    if version < min_cuda_driver_version() {
        return (8, 7);
    }
    let major = version / 1000;
    let minor = ((version % 1000) / 10) as u16;
    if major == 12 {
        if minor == 8 { (8, 7) } else { (8, 8) }
    } else if major == 13 {
        (9, minor)
    } else {
        (10, 0)
    }
}

/// Validates caller-supplied foreign GPU device span arithmetic `(address, bytes)` before wrapping
/// it in `RawDeviceBuffer::foreign` / `Tensor::from_storage`: empty spans wrap no allocation, while
/// non-empty spans require a non-null device pointer whose end does not wrap past `u64::MAX`.
/// Allocation validity, initialization, aliasing, and cross-stream ownership remain caller
/// obligations per `Tensor::from_storage`.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret => ensures
        bytes == 0 ==> ret,
        bytes > 0 ==> (ret <==> address != 0 && (address as nat) + (bytes as nat) <= u64::MAX as nat),
))]
pub const fn validate_foreign_device_span(address: u64, bytes: usize) -> bool {
    if bytes == 0 {
        return true;
    }
    if address == 0 {
        return false;
    }
    let bytes_u64 = bytes as u64;
    address.checked_add(bytes_u64).is_some()
}

/// Computes the checked half-open byte slice `[start, end)` of communicator `nth` of `count`
/// inside a gathered `total_bytes`-byte peer ID buffer where each ID occupies `id_bytes` bytes.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret => ensures
        match ret {
            Some((start, end)) => {
                id_bytes > 0
                    && nth < count
                    && (count as nat) * (id_bytes as nat) <= total_bytes as nat
                    && start as nat == (nth as nat) * (id_bytes as nat)
                    && end as nat == (start as nat) + (id_bytes as nat)
                    && end <= total_bytes
            }
            None => {
                id_bytes == 0
                    || nth >= count
                    || (count as nat) * (id_bytes as nat) > total_bytes as nat
            }
        }
))]
pub const fn comm_id_byte_range(
    nth: usize,
    count: usize,
    total_bytes: usize,
    id_bytes: usize,
) -> Option<(usize, usize)> {
    if id_bytes == 0 || nth >= count {
        return None;
    }
    let needed = match count.checked_mul(id_bytes) {
        Some(n) => n,
        None => return None,
    };
    if needed > total_bytes {
        return None;
    }
    proof! {
        lemma_comm_range_within_count(nth as nat, count as nat, id_bytes as nat);
    }
    let start = match nth.checked_mul(id_bytes) {
        Some(s) => s,
        None => return None,
    };
    let end = match start.checked_add(id_bytes) {
        Some(e) => e,
        None => return None,
    };
    Some((start, end))
}

/// Computes the exact element count for a collective buffer of `tensor_bytes` bytes and element
/// width `elem_bytes`, refusing zero widths and non-multiple byte lengths instead of truncating.
// Verus models `%` directly and its bundled rustc predates stabilized `u64::is_multiple_of`.
#[allow(clippy::manual_is_multiple_of)]
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret => ensures
        match ret {
            Some(count) => {
                elem_bytes > 0
                    && (tensor_bytes as nat) % (elem_bytes as nat) == 0
                    && (count as nat) * (elem_bytes as nat) == tensor_bytes as nat
            }
            None => elem_bytes == 0 || (tensor_bytes as nat) % (elem_bytes as nat) != 0,
        }
))]
pub const fn collective_element_count(tensor_bytes: u64, elem_bytes: u64) -> Option<u64> {
    if elem_bytes == 0 || tensor_bytes % elem_bytes != 0 {
        return None;
    }
    let count = tensor_bytes / elem_bytes;
    proof! {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
            tensor_bytes as int,
            elem_bytes as int,
        );
        assert((count as nat) * (elem_bytes as nat) == (elem_bytes as nat) * (count as nat))
            by (nonlinear_arith);
    }
    Some(count)
}

/// Computes `product(dims) * elem_bytes` without overflow for ragged all-to-all row strides.
#[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
    ret => ensures
        match ret {
            Some(total) => {
                elem_bytes > 0
                    && total as nat == dims_product_spec(dims@) * (elem_bytes as nat)
            }
            None => {
                elem_bytes == 0
                    || dims_product_spec(dims@) * (elem_bytes as nat) > u64::MAX as nat
            }
        }
))]
pub fn checked_row_bytes(dims: &[u64], elem_bytes: u64) -> Option<u64> {
    if elem_bytes == 0 {
        return None;
    }
    let mut i: usize = 0;
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            elem_bytes > 0,
            0 <= i <= dims.len(),
            forall|k: int| 0 <= k < i ==> dims@[k] > 0,
        decreases dims.len() - i,
    ))]
    while i < dims.len() {
        if dims[i] == 0 {
            proof! {
                lemma_product_zero_if_contains_zero(dims@, i as int);
                assert(dims_product_spec(dims@) * (elem_bytes as nat) == 0nat) by (nonlinear_arith)
                    requires
                        dims_product_spec(dims@) == 0nat,
                ;
            }
            return Some(0);
        }
        i += 1;
    }
    let mut acc: u64 = elem_bytes;
    let mut j: usize = 0;
    proof! {
        assert(dims@.take(0).len() == 0);
        assert(dims_product_spec(dims@.take(0)) == 1nat);
        assert(1nat * (elem_bytes as nat) == elem_bytes as nat) by (nonlinear_arith);
    }
    #[cfg_attr(verus_keep_ghost, vstd::prelude::verus_spec(
        invariant
            elem_bytes > 0,
            0 <= j <= dims.len(),
            forall|k: int| 0 <= k < dims.len() ==> dims@[k] > 0,
            acc as nat == dims_product_spec(dims@.take(j as int)) * (elem_bytes as nat),
        decreases dims.len() - j,
    ))]
    while j < dims.len() {
        let d = dims[j];
        let limit = u64::MAX / d;
        proof! {
            assert(dims@.take((j + 1) as int).drop_last() =~= dims@.take(j as int));
            assert(dims@.take((j + 1) as int).last() == d);
            let p_j = dims_product_spec(dims@.take(j as int));
            let p_next = dims_product_spec(dims@.take((j + 1) as int));
            assert(p_next == (d as nat) * p_j);
            assert((acc as nat) * (d as nat) == p_next * (elem_bytes as nat)) by (nonlinear_arith)
                requires
                    acc as nat == p_j * (elem_bytes as nat),
                    p_next == (d as nat) * p_j,
            ;
            lemma_product_prefix_le(dims@, (j + 1) as int);
            lemma_mul_le_monotone(p_next, dims_product_spec(dims@), elem_bytes as nat);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(u64::MAX as int, d as int);
            assert(
                (acc > limit ==> (acc as nat) * (d as nat) > u64::MAX as nat)
                    && (acc <= limit ==> (acc as nat) * (d as nat) <= u64::MAX as nat)
            ) by (nonlinear_arith)
                requires
                    d > 0,
                    u64::MAX as int == (d as int) * (limit as int) + (u64::MAX as int) % (d as int),
                    0 <= (u64::MAX as int) % (d as int) < d as int,
            ;
        }
        if acc > limit {
            return None;
        }
        acc *= d;
        j += 1;
    }
    proof! {
        assert(dims@.take(dims.len() as int) =~= dims@);
    }
    Some(acc)
}
