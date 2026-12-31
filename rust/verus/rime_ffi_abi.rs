#![feature(proc_macro_hygiene)]

//! Unbounded Verus SMT verification harness for `rime-ffi`'s production `unsafe` XLA FFI v0.5
//! boundary (`rust/crates/rime-ffi/src/ffi_abi.rs` + shared `rust/crates/rime-ffi/src/abi_primitives.rs`).
//!
//! Includes `rust/crates/rime-ffi/src/ffi_abi.rs` directly via `#[path]` (zero shadow model) and
//! proves unbounded launch-geometry packing (including target cluster support, CTA limits, and
//! grid divisibility), exact flag-derived arity & 64-bit BF16 GEMM shape/donation validation,
//! shared CUDA/CPU buffer slice overflow/alignment/disjointness & in-bounds transposed indexing,
//! paired single-command `RECORD` lifecycle & pointer-array byte-extent bounds, exact extension
//! version pinning, wire-derived attribute byte ceilings, and provenance-preserving lifetime-bound
//! raw byte-span borrowing.

#[path = "../crates/rime-ffi/src/ffi_abi.rs"]
pub mod ffi_abi;

use vstd::prelude::*;

use ffi_abi::*;

verus! {

/// Proves launch-dim validation and packing across legal CUDA grids, 2D `grid.z == 1` enforcement,
/// block thread caps, target cluster support & CTA limits, exact grid divisibility, and cluster
/// `(0,0,0)` / `(1,1,1)` collapse.
fn verify_launch_dims_bounds_and_cluster_collapse(
    grid: [u32; 3],
    block: [u32; 3],
    cluster: [u32; 3],
    require_z1: bool,
    max_cluster_ctas: u32,
) {
    let res = validate_and_pack_launch_dims(grid, block, cluster, require_z1, max_cluster_ctas);
    match res {
        Ok(p) => {
            assert(1 <= p.grid[0] && p.grid[0] <= i32::MAX);
            assert(1 <= p.grid[1] && p.grid[1] <= SPEC_CUDA_MAX_GRID_Y as i32);
            assert(1 <= p.grid[2] && p.grid[2] <= SPEC_CUDA_MAX_GRID_Z as i32);
            assert(!require_z1 || p.grid[2] == 1);
            assert((p.block[0] as int) * (p.block[1] as int) * (p.block[2] as int) <= 1024);
            assert(
                (p.cluster[0] == 0 && p.cluster[1] == 0 && p.cluster[2] == 0)
                    || (p.cluster[0] >= 1 && p.cluster[1] >= 1 && p.cluster[2] >= 1
                        && max_cluster_ctas > 1
                        && (p.cluster[0] as int) * (p.cluster[1] as int) * (p.cluster[2] as int)
                            <= max_cluster_ctas as int
                        && grid[0] % cluster[0] == 0
                        && grid[1] % cluster[1] == 0
                        && grid[2] % cluster[2] == 0)
            );
        }
        Err(_) => {
            assert(!valid_launch_geometry_spec(grid, block, cluster, require_z1, max_cluster_ctas));
        }
    }

    // Concrete witness: sm_80 (max_cluster_ctas = 1) accepts trivial 1x1x1 (collapsed to 0) and
    // rejects non-trivial cluster (2, 1, 1) even on divisible grid (4, 1, 1).
    let trivial_sm80 = validate_and_pack_launch_dims([1, 65_535, 1], [16, 16, 1], [1, 1, 1], true, 1);
    match trivial_sm80 {
        Ok(p) => {
            assert(p.grid[0] == 1 && p.grid[1] == 65_535 && p.grid[2] == 1);
            assert(p.block[0] == 16 && p.block[1] == 16 && p.block[2] == 1);
            assert(p.cluster[0] == 0 && p.cluster[1] == 0 && p.cluster[2] == 0);
        }
        Err(_) => {
            assert(false);
        }
    }
    let bad_sm80_cluster = validate_and_pack_launch_dims([4, 1, 1], [16, 16, 1], [2, 1, 1], true, 1);
    assert(bad_sm80_cluster.is_err());

    // Concrete witness: sm_90a (max_cluster_ctas = 8) rejects non-divisible grid (3, 1, 1) with
    // cluster (2, 1, 1) and over-limit cluster (16, 1, 1), and accepts divisible (4, 2, 1) / (2, 2, 1).
    let bad_div = validate_and_pack_launch_dims([3, 1, 1], [16, 16, 1], [2, 1, 1], true, 8);
    assert(bad_div.is_err());
    let bad_limit = validate_and_pack_launch_dims([16, 1, 1], [16, 16, 1], [16, 1, 1], true, 8);
    assert(bad_limit.is_err());
    assert(
        (2int * 2int * 1int == 4int)
            && (4u32 % 2u32 == 0u32)
            && (2u32 % 2u32 == 0u32)
            && (1u32 % 1u32 == 0u32)
            && (16int * 16int * 1int == 256int)
    ) by (nonlinear_arith);
    let ok_cluster = validate_and_pack_launch_dims([4, 2, 1], [16, 16, 1], [2, 2, 1], true, 8);
    match ok_cluster {
        Ok(p) => {
            assert(p.cluster[0] == 2 && p.cluster[1] == 2 && p.cluster[2] == 1);
        }
        Err(_) => {
            assert(false);
        }
    }

    // Concrete witness: 2D leaf rejects `grid.z == 2` and partial-zero cluster.
    let bad_z = validate_and_pack_launch_dims([1, 1, 2], [16, 16, 1], [0, 0, 0], true, 8);
    assert(bad_z.is_err());
    let bad_cluster = validate_and_pack_launch_dims([2, 1, 1], [16, 16, 1], [2, 0, 1], true, 8);
    assert(bad_cluster.is_err());
}

/// Proves exact flag-derived arity enforcement, rejection of unknown/specialized-only flag bits,
/// 64-bit GEMM dimension preservation (`>= 2^32` without truncation), transpose stride consistency,
/// and donated in-place C metadata + pointer-alias enforcement.
fn verify_gemm_64bit_geometry_and_donation_checks(input: &GemmBufferCheckInput) {
    if let Ok(g) = validate_gemm_geometry(input) {
        assert((input.flags & !SPEC_RUNTIME_ALLOWED_FLAGS) == 0);
        assert(input.expected_rets == 1 && input.n_rets == 1);
        assert(g.m as int == input.a_dims[0] as int);
        assert(g.k as int == input.a_dims[1] as int);
        assert(g.k as int == input.b_dims[0] as int);
        assert(g.n as int == input.b_dims[1] as int);
        assert(g.m as int == input.c_dims[0] as int);
        assert(g.n as int == input.c_dims[1] as int);
        if (input.flags & flag_accumulate_inplace()) != 0 {
            assert(input.expected_args == 3 && input.n_args == 3);
            assert(input.c_in_present && input.c_in_data_matches_c_out);
            assert(input.c_in_dtype == SPEC_XLA_FFI_DTYPE_BF16 && input.c_in_rank == 2);
            assert(input.c_in_dims[0] == input.c_dims[0] && input.c_in_dims[1] == input.c_dims[1]);
        } else {
            assert(input.expected_args == 2 && input.n_args == 2);
        }
    }

    // Concrete witnesses: 64-bit K = 2^32 + 7 preserves full 64-bit stride; unaliased donation,
    // extra ignored operands (3 args without accumulate, 4 args with it), and specialized-only
    // flag bit 8 (`FLAG_ACCUMULATE_BF16_ROUNDED`) are all rejected.
    assert((0u32 & !7u32) == 0u32
        && (0u32 & 1u32) == 0u32
        && (0u32 & 2u32) == 0u32
        && (0u32 & 4u32) == 0u32
        && (1u32 & !7u32) == 0u32
        && (1u32 & 1u32) == 1u32
        && (8u32 & !7u32) != 0u32) by (bit_vector);

    let extra_no_acc = validate_gemm_descriptor_arity_and_flags(0, 3, 1);
    assert(extra_no_acc.is_err());
    let extra_with_acc = validate_gemm_descriptor_arity_and_flags(flag_accumulate_inplace(), 4, 1);
    assert(extra_with_acc.is_err());
    let bad_flag_bit = validate_gemm_descriptor_arity_and_flags(8, 2, 1);
    assert(bad_flag_bit.is_err());

    let big_k: i64 = 4_294_967_303i64;
    let wide = GemmBufferCheckInput {
        n_args: 2,
        n_rets: 1,
        expected_args: 2,
        expected_rets: 1,
        flags: 0,
        a_dtype: xla_ffi_dtype_bf16(),
        b_dtype: xla_ffi_dtype_bf16(),
        c_dtype: xla_ffi_dtype_bf16(),
        a_rank: 2,
        b_rank: 2,
        c_rank: 2,
        a_dims: [1, big_k],
        b_dims: [big_k, 1],
        c_dims: [1, 1],
        c_in_present: false,
        c_in_dtype: 0,
        c_in_rank: 0,
        c_in_dims: [0, 0],
        c_in_data_matches_c_out: false,
    };
    match validate_gemm_geometry(&wide) {
        Ok(g) => {
            assert(g.k == big_k as u64 && g.lda == big_k as u64 && g.ldb == 1 && g.ldc == 1);
        }
        Err(_) => {
            assert(false);
        }
    }
    let bad_donate = GemmBufferCheckInput {
        n_args: 3,
        n_rets: 1,
        expected_args: 3,
        expected_rets: 1,
        flags: flag_accumulate_inplace(),
        a_dtype: xla_ffi_dtype_bf16(),
        b_dtype: xla_ffi_dtype_bf16(),
        c_dtype: xla_ffi_dtype_bf16(),
        a_rank: 2,
        b_rank: 2,
        c_rank: 2,
        a_dims: [2, 2],
        b_dims: [2, 2],
        c_dims: [2, 2],
        c_in_present: true,
        c_in_dtype: xla_ffi_dtype_bf16(),
        c_in_rank: 2,
        c_in_dims: [2, 2],
        c_in_data_matches_c_out: false,
    };
    let bad_donate_res = validate_gemm_geometry(&bad_donate);
    assert(bad_donate_res.is_err());
}

/// Proves shared CUDA & CPU GEMM buffer slice validation prevents aliasing between writable `C`
/// and inputs `A`/`B`, rejects misaligned/null non-empty buffers and overflow, and accepts null
/// empty buffers safely.
fn verify_gemm_buffer_slice_disjointness_and_empty_null_safety(
    geom: &VerifiedGemmGeometry,
    a_addr: usize,
    b_addr: usize,
    c_addr: usize,
) {
    if let Ok(plan) = validate_gemm_buffer_slices(geom, a_addr, b_addr, c_addr) {
        assert(plan.a_len as int == (plan.m as int) * (plan.k as int));
        assert(plan.b_len as int == (plan.k as int) * (plan.n as int));
        assert(plan.c_len as int == (plan.m as int) * (plan.n as int));
        assert(byte_ranges_disjoint_spec(a_addr as int, plan.a_len * 2, c_addr as int, plan.c_len * 2));
        assert(byte_ranges_disjoint_spec(b_addr as int, plan.b_len * 2, c_addr as int, plan.c_len * 2));
        if plan.c_len > 0 {
            assert(c_addr != 0 && c_addr % 2 == 0);
        }
    }

    // Concrete witness: overlapping A and C are rejected; empty K=0 with null A/B is accepted.
    let small = VerifiedGemmGeometry {
        m: 2,
        n: 2,
        k: 2,
        lda: 2,
        ldb: 2,
        ldc: 2,
        flags: 0,
    };
    let overlap_res = validate_gemm_buffer_slices(&small, 0x1000, 0x2000, 0x1004);
    assert(overlap_res.is_err());
    let disjoint_res = validate_gemm_buffer_slices(&small, 0x1000, 0x2000, 0x3000);
    assert(disjoint_res.is_ok());
    proof {
        lemma_byte_ranges_disjoint_no_overlap(0x1000int, 8int, 0x3000int, 8int, 0x1004int);
    }

    let empty_k = VerifiedGemmGeometry {
        m: 2,
        n: 2,
        k: 0,
        lda: 0,
        ldb: 2,
        ldc: 2,
        flags: 0,
    };
    let empty_res = validate_gemm_buffer_slices(&empty_k, 0, 0, 0x3000);
    assert(empty_res.is_ok());
}

/// Proves all four transpose combinations index strictly inside `[0, a_len)`, `[0, b_len)`, and
/// `[0, c_len)` without arithmetic overflow for any validated `GemmBufferSlicePlan`.
fn verify_gemm_index_in_bounds_all_transpose_modes(
    geom: &VerifiedGemmGeometry,
    a_addr: usize,
    b_addr: usize,
    c_addr: usize,
    row: usize,
    col: usize,
    kk: usize,
    trans_a: bool,
    trans_b: bool,
) {
    if let Ok(plan) = validate_gemm_buffer_slices(geom, a_addr, b_addr, c_addr) {
        if row < plan.m && col < plan.n {
            let c_idx = gemm_c_index(row, col, plan.m, plan.n);
            assert(c_idx < plan.c_len);
            if kk < plan.k {
                let a_idx = gemm_a_index(row, kk, plan.m, plan.k, trans_a);
                let b_idx = gemm_b_index(kk, col, plan.k, plan.n, trans_b);
                assert(a_idx < plan.a_len);
                assert(b_idx < plan.b_len);
            }
        }
    }
}

/// Proves `RECORD` action classification, paired single-command `CREATE -> UPDATE` slot identity
/// with pointer-array byte-extent bounds, rejection of multi-command drift (`count=1` on CREATE,
/// `count=2` on UPDATE), and exact extension major.minor version matching.
fn verify_record_slots_and_extension_version_pin(
    action: i32,
    has_cmds: bool,
    has_num: bool,
    cur: i64,
    max_cmds: i64,
    cmd_sz: usize,
    maj: i32,
    min: i32,
    exp_maj: i32,
    exp_min: i32,
) {
    let act = validate_record_action(action);
    assert(act.is_ok() <==> (action == 0 || action == 1));

    // Paired CREATE -> UPDATE lifecycle invariant: UPDATE always reads the exact slot written by CREATE.
    if let Ok((create_slot, next_count)) =
        validate_record_create_slot(has_cmds, has_num, cur, max_cmds, cmd_sz)
    {
        assert(has_cmds && has_num && cur == 0 && max_cmds >= 1);
        assert(create_slot == 0usize && next_count == 1i64 && next_count <= max_cmds);
        assert((create_slot as int + 1) * (cmd_sz as int) <= isize::MAX as int);
        let paired_update =
            validate_record_update_slot(has_cmds, has_num, next_count, max_cmds, cmd_sz);
        match paired_update {
            Ok(update_slot) => {
                assert(update_slot == create_slot);
                assert((update_slot as int + 1) * (cmd_sz as int) <= isize::MAX as int);
            }
            Err(_) => {
                assert(false);
            }
        }
    }

    // Concrete witnesses: CREATE with count=1/max=2 and UPDATE with count=2/max=2 are rejected.
    let bad_create_second = validate_record_create_slot(true, true, 1, 2, 8);
    assert(bad_create_second.is_err());
    let bad_update_two = validate_record_update_slot(true, true, 2, 2, 8);
    assert(bad_update_two.is_err());
    let bad_update_empty = validate_record_update_slot(true, true, 0, 2, 8);
    assert(bad_update_empty.is_err());

    let ver = check_extension_version(maj, min, exp_maj, exp_min);
    assert(ver.is_ok() <==> (maj == exp_maj && min == exp_min));
}

/// Proves TMA raw encode array/alignment invariants before `unsafe cuTensorMapEncodeTiled`,
/// negative-count rejection & pointer-table byte-extent bounds on `XLA_FFI_CallFrame`, and
/// exact runtime `XLA_FFI_Buffer` rank/dim validation against `BufferContract`.
fn verify_tma_encode_and_callframe_bounds(
    rank: u32,
    global_addr: u64,
    req_align: u64,
    global_dims: &[u64; 5],
    global_strides: &[u64; 4],
    box_dims: &[u32; 5],
    elem_strides: &[u32; 5],
    args_size: i64,
    rets_size: i64,
    expected_args: usize,
    expected_rets: usize,
    arg_contracts_len: usize,
    ret_contracts_len: usize,
    args_ptr_nonnull: bool,
    rets_ptr_nonnull: bool,
    ptr_size: usize,
    actual_rank: i64,
    expected_rank: u8,
    actual_dims: &[i64],
    expected_dims: &[u64],
) {
    let tma_ok = validate_tma_raw_encode_bounds(
        rank,
        global_addr,
        req_align,
        global_dims,
        global_strides,
        box_dims,
        elem_strides,
    );
    if tma_ok {
        assert(1 <= rank && rank <= 5);
        assert(req_align >= 16 && global_addr != 0 && global_addr % req_align == 0);
        assert(forall|d: int| 0 <= d < rank as int ==> (
            1 <= global_dims[d] && global_dims[d] <= SPEC_TMA_MAX_GLOBAL_DIM
                && 1 <= box_dims[d] && box_dims[d] <= SPEC_TMA_MAX_BOX_DIM
                && 1 <= elem_strides[d] && elem_strides[d] <= SPEC_TMA_MAX_ELEMENT_STRIDE
        ));
        assert(forall|s: int| 0 <= s < (rank as int) - 1 ==> (
            1 <= global_strides[s] && global_strides[s] < SPEC_TMA_MAX_STRIDE_BYTES
                && global_strides[s] % req_align == 0
        ));
    }
    let bad_tma_rank = validate_tma_raw_encode_bounds(
        6,
        0x1000,
        16,
        &[16, 16, 1, 1, 1],
        &[32, 0, 0, 0],
        &[16, 16, 1, 1, 1],
        &[1, 1, 1, 1, 1],
    );
    assert(!bad_tma_rank);
    let bad_tma_align = validate_tma_raw_encode_bounds(
        2,
        0x1008,
        16,
        &[16, 16, 1, 1, 1],
        &[32, 0, 0, 0],
        &[16, 16, 1, 1, 1],
        &[1, 1, 1, 1, 1],
    );
    assert(!bad_tma_align);

    let cf = validate_ffi_callframe_arity_and_tables(
        args_size,
        rets_size,
        expected_args,
        expected_rets,
        arg_contracts_len,
        ret_contracts_len,
        args_ptr_nonnull,
        rets_ptr_nonnull,
        ptr_size,
    );
    if let Some((na, nr)) = cf {
        assert(args_size >= 0 && rets_size >= 0);
        assert(na == expected_args && nr == expected_rets);
        assert(na == arg_contracts_len && nr == ret_contracts_len);
        assert(na == 0 || args_ptr_nonnull);
        assert(nr == 0 || rets_ptr_nonnull);
        assert((na as int) * (ptr_size as int) <= isize::MAX as int);
        assert((nr as int) * (ptr_size as int) <= isize::MAX as int);
    }
    // Concrete witness: negative args.size is rejected even when expected_args == 0.
    let neg_args = validate_ffi_callframe_arity_and_tables(-1, 0, 0, 0, 0, 0, true, true, 8);
    assert(neg_args.is_none());

    let dims_ok = validate_ffi_buffer_contract_dims(actual_rank, expected_rank, actual_dims, expected_dims);
    assert(dims_ok <==> valid_ffi_buffer_dims_spec(actual_rank, expected_rank, actual_dims@, expected_dims@));
}

} // verus!

/// Proves wire-derived `LaunchDescriptor` raw/hex ceilings (`<= isize::MAX`), defensive raw
/// byte-span cases (null+empty -> `&[]`, null+nonempty -> `Err`, oversize -> `Err`), and concrete
/// non-empty provenance-preserving lifetime-bound `RawSlicePerm<'a>` borrowing via shared
/// `abi_primitives`.
#[verus_spec]
pub fn verify_raw_byte_span_defensive_and_nonempty_borrowed<'a>(input: &'a [u8]) {
    proof_decl! {
        let tracked no_perm: Option<RawSlicePerm<'_>> = None;
    }
    let null_ptr: *const u8 = core::ptr::null();
    let max_raw = launch_desc_max_raw_bytes();
    let max_hex = launch_desc_max_hex_bytes();
    proof! {
        assert(max_raw <= isize::MAX as usize);
        assert(max_hex <= isize::MAX as usize);
    }

    // Null pointer with zero length safely returns `&[]` without touching `null_ptr`.
    let empty = unsafe {
        proof_with!(Tracked(&no_perm));
        read_raw_byte_slice(null_ptr, 0, max_raw, core::marker::PhantomData)
    };
    proof! {
        assert(match empty { Ok(s) => s@.len() == 0, Err(_) => false });
    }

    // Null pointer with non-zero length is rejected.
    let bad_null = unsafe {
        proof_with!(Tracked(&no_perm));
        read_raw_byte_slice(null_ptr, 8, max_raw, core::marker::PhantomData)
    };
    proof! {
        assert(bad_null.is_err());
    }

    // Oversized length (above derived hex ceiling) is rejected whenever representable in `usize`.
    if max_hex < usize::MAX {
        let bad_len = unsafe {
            proof_with!(Tracked(&no_perm));
            read_raw_byte_slice(
                null_ptr,
                max_hex + 1,
                max_hex,
                core::marker::PhantomData,
            )
        };
        proof! {
            assert(bad_len.is_err());
        }
    }

    // Concrete non-empty borrowed slice round-trips exact byte sequence under provenance-preserving
    // `RawSlicePerm<'a>` from shared `abi_primitives`.
    if input.len() > 0 && input.len() <= max_raw {
        proof_decl! {
            let tracked mut perm_opt: Option<RawSlicePerm<'a>> = None;
        }
        let (ptr, len) = {
            proof_with!(Tracked(&mut perm_opt));
            borrow_raw_slice(input)
        };
        let borrowed = unsafe {
            proof_with!(Tracked(&perm_opt));
            read_raw_byte_slice(ptr, len, max_raw, core::marker::PhantomData)
        };
        proof! {
            assert(match borrowed {
                Ok(s) => s@ == input@,
                Err(_) => false,
            });
        }
    }
}

fn main() {}
