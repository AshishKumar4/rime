#![feature(proc_macro_hygiene)]

//! Unbounded Verus SMT verification harness for `rime-pjrt-cuda`'s production CUDA driver and
//! PJRT-boundary safety checks (`rust/crates/rime-pjrt-cuda/src/cuda_abi.rs`).
//!
//! Includes `rust/crates/rime-pjrt-cuda/src/cuda_abi.rs` directly via `#[path]` (zero shadow
//! model, zero `external_body`, zero `assume_specification`) and proves unboundedly:
//! 1. CUDA 12.8+ driver floor admission (`check_driver_floor_ok`) and exact, monotone PTX ISA
//!    ceiling mapping (`driver_ptx_for_cuda_version`).
//! 2. Foreign CUDA device buffer span non-null and non-wraparound safety
//!    (`validate_foreign_device_span`).
//! 3. Multi-rank NCCL communicator ID slice indexing bounds and pairwise disjointness
//!    (`comm_id_byte_range`), typed collective element-count exact divisibility
//!    (`collective_element_count`), and overflow-free ragged all-to-all row stride calculation
//!    (`checked_row_bytes`).

#[path = "../crates/rime-pjrt-cuda/src/cuda_abi.rs"]
pub mod cuda_abi;

use vstd::prelude::*;

use cuda_abi::*;

verus! {

/// Proves CUDA 12.8 floor admission, exact PTX ISA ceiling mapping, and global monotonicity across
/// all supported driver versions.
fn verify_driver_floor_and_ptx_monotonicity(v1: i32, v2: i32) {
    let floor = min_cuda_driver_version();
    assert(floor == SPEC_MIN_CUDA_DRIVER_VERSION);
    let ok1 = check_driver_floor_ok(v1);
    assert(ok1 <==> v1 >= SPEC_MIN_CUDA_DRIVER_VERSION);
    let below = check_driver_floor_ok(12_070);
    assert(!below);
    let at_floor = check_driver_floor_ok(12_080);
    assert(at_floor);

    let p1 = driver_ptx_for_cuda_version(v1);
    let p2 = driver_ptx_for_cuda_version(v2);
    if v1 >= SPEC_MIN_CUDA_DRIVER_VERSION && v1 <= v2 {
        proof {
            lemma_ptx_version_monotone(v1 as int, v2 as int);
        }
        assert(ptx_le((8, 7), (p1.0 as int, p1.1 as int)));
        assert(ptx_le((p1.0 as int, p1.1 as int), (p2.0 as int, p2.1 as int)));
    }
    let p_128 = driver_ptx_for_cuda_version(12_080);
    assert(p_128 == (8u16, 7u16));
    let p_129 = driver_ptx_for_cuda_version(12_090);
    assert(p_129 == (8u16, 8u16));
    let p_130 = driver_ptx_for_cuda_version(13_000);
    assert(p_130 == (9u16, 0u16));
    let p_134 = driver_ptx_for_cuda_version(13_040);
    assert(p_134 == (9u16, 4u16));
    let p_140 = driver_ptx_for_cuda_version(14_000);
    assert(p_140 == (10u16, 0u16));
}

/// Proves foreign CUDA device buffer span arithmetic validation accepts zero-byte views and
/// rejects null or wrapping non-empty spans.
fn verify_foreign_device_span(address: u64, bytes: usize) {
    let ok = validate_foreign_device_span(address, bytes);
    if bytes == 0 {
        assert(ok);
    } else {
        assert(ok <==> address != 0 && (address as nat) + (bytes as nat) <= u64::MAX as nat);
    }
    let empty_null = validate_foreign_device_span(0, 0);
    assert(empty_null);
    let nonempty_null = validate_foreign_device_span(0, 16);
    assert(!nonempty_null);
    let wrap_span = validate_foreign_device_span(u64::MAX - 7, 16);
    assert(!wrap_span);
    let max_span = validate_foreign_device_span(u64::MAX - 15, 15);
    assert(max_span);
}

/// Proves communicator ID slice bounds + pairwise disjointness across distinct communicator
/// indices, exact collective element divisibility, and overflow-free ragged row byte strides.
fn verify_comm_ranges_collective_counts_and_row_bytes(
    nth1: usize,
    nth2: usize,
    count: usize,
    total_bytes: usize,
    id_bytes: usize,
    tensor_bytes: u64,
    elem_bytes: u64,
    dims: &[u64],
) {
    let r1 = comm_id_byte_range(nth1, count, total_bytes, id_bytes);
    let r2 = comm_id_byte_range(nth2, count, total_bytes, id_bytes);
    if let (Some((s1, e1)), Some((s2, e2))) = (r1, r2) {
        assert(e1 <= total_bytes && e2 <= total_bytes);
        if nth1 < nth2 {
            proof {
                assert((nth1 as nat) * (id_bytes as nat) + (id_bytes as nat) == ((nth1 + 1) as nat) * (id_bytes as nat))
                    by (nonlinear_arith);
                assert(((nth1 + 1) as nat) * (id_bytes as nat) <= (nth2 as nat) * (id_bytes as nat))
                    by (nonlinear_arith)
                    requires
                        nth1 < nth2,
                ;
            }
            assert(e1 <= s2);
        }
    }
    let truncated_comm = comm_id_byte_range(0, 2, 128, 128);
    assert(truncated_comm.is_none());
    let second_comm = comm_id_byte_range(1, 2, 256, 128);
    assert(second_comm == Some((128usize, 256usize)));

    let elems = collective_element_count(tensor_bytes, elem_bytes);
    match elems {
        Some(n) => {
            assert(elem_bytes > 0);
            assert((n as nat) * (elem_bytes as nat) == tensor_bytes as nat);
        }
        None => {
            assert(elem_bytes == 0 || (tensor_bytes as nat) % (elem_bytes as nat) != 0);
        }
    }
    let exact_elems = collective_element_count(12, 4);
    assert(exact_elems == Some(3u64));
    let indiv_elems = collective_element_count(10, 4);
    assert(indiv_elems.is_none());
    let zero_w = collective_element_count(16, 0);
    assert(zero_w.is_none());

    let stride = checked_row_bytes(dims, elem_bytes);
    match stride {
        Some(total) => {
            assert(elem_bytes > 0);
            assert(total as nat == dims_product_spec(dims@) * (elem_bytes as nat));
        }
        None => {
            assert(
                elem_bytes == 0
                    || dims_product_spec(dims@) * (elem_bytes as nat) > u64::MAX as nat
            );
        }
    }
}

} // verus!

fn main() {}
