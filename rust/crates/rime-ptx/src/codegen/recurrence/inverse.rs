//! Block forward substitution shared by the standalone triangular solve and the fused WY kernel.

use crate::codegen::ir::{PtxRegDecl, PtxType};

/// A column of a diagonal block lives in registers, as in FLA's 16-row subchunk solve.
const SOLVE_BLOCK: u32 = 16;

pub(super) fn registers() -> [PtxRegDecl; 4] {
    [
        PtxRegDecl::named(PtxType::Pred, &["%p_inv_live", "%p_inv_test"]),
        PtxRegDecl::named(PtxType::U32, &[
            "%r_inv_first", "%r_inv_k", "%r_inv_idx", "%r_inv_off", "%r_inv_ptr", "%r_inv_col",
        ]),
        PtxRegDecl::named(PtxType::F32, &["%f_inv_a", "%f_inv_t", "%f_inv_sum"]),
        PtxRegDecl::bank(PtxType::F32, "%f_tcol", SOLVE_BLOCK),
    ]
}

/// Invert `I + A` in place over the strictly lower fp32 matrix at `a_addr`. Each caller assigns a
/// warpgroup to a chunk of 64 or 128 rows. On Hopper's split pipeline `tid` and `bar` are local to
/// the consumers. Publish the complete lower triangle, including the unit diagonal.
///
/// First solve all diagonal blocks in parallel. Thread j keeps its column in registers. In each
/// subsequent block row i, form M = A[i, :i] T[:i, :i] and replace A[i, :i] by -T[i,i] M. Each
/// block row needs a barrier before overwriting A and another before the next row can read T.
pub(super) fn emit(body: &mut Vec<String>, c: u32, a_addr: &str, tid: &str, bar: &str) {
    let b = SOLVE_BLOCK;
    let held: [String; SOLVE_BLOCK as usize] = std::array::from_fn(|r| format!("%f_tcol{r}"));
    body.push(bar.into());
    let row = c * 4;
    // The diagonal blocks: thread `tid < c` the column `tid` of its block (`%r_inv_first` the block's first row, `%r_inv_k` the
    // column within it).
    body.push(format!("setp.lt.u32 %p_inv_live, {tid}, {c};"));
    body.push("@!%p_inv_live bra L_INV_DIAG_W;".into());
    body.push(format!("and.b32 %r_inv_first, {tid}, 0x{:X};", !(b - 1)));
    body.push(format!("and.b32 %r_inv_k, {tid}, {};", b - 1));
    body.push(format!("mul.lo.u32 %r_inv_idx, %r_inv_first, {};", (c + 1) * 4));
    body.push(format!("add.u32 %r_inv_ptr, {a_addr}, %r_inv_idx;"));
    for (k, value) in held.iter().enumerate() {
        body.push(format!("setp.eq.u32 %p_inv_test, %r_inv_k, {k};"));
        body.push(format!("selp.f32 {value}, 0f3F800000, 0f00000000, %p_inv_test;"));
    }
    for r in 1..b {
        for k in 0..r {
            body.push(format!("ld.shared.f32 %f_inv_a, [%r_inv_ptr + {}];", r * row + k * 4));
            body.push(if k == 0 {
                format!("mul.f32 %f_inv_sum, %f_inv_a, {};", held[0])
            } else {
                format!("fma.rn.f32 %f_inv_sum, %f_inv_a, {}, %f_inv_sum;", held[k as usize])
            });
        }
        body.push("neg.f32 %f_inv_sum, %f_inv_sum;".into());
        body.push(format!("setp.lt.u32 %p_inv_test, %r_inv_k, {r};"));
        body.push(format!("selp.f32 {0}, %f_inv_sum, {0}, %p_inv_test;", held[r as usize]));
    }
    body.push("L_INV_DIAG_W:".into());
    // Written once every thread of the block has read the rows it replaces.
    body.push(bar.into());
    body.push("@!%p_inv_live bra L_INV_DIAG_S;".into());
    body.push(format!("mad.lo.u32 %r_inv_idx, %r_inv_first, {c}, {tid};"));
    body.push("shl.b32 %r_inv_off, %r_inv_idx, 2;".into());
    body.push(format!("add.u32 %r_inv_col, {a_addr}, %r_inv_off;"));
    for (r, value) in held.iter().enumerate() {
        body.push(format!("st.shared.f32 [%r_inv_col + {}], {value};", r as u32 * row));
    }
    body.push("L_INV_DIAG_S:".into());
    body.push(bar.into());
    // Each later block row `first..first + b`, thread `tid < first` its column of the rows above.
    for first in (b..c).step_by(b as usize) {
        let tag = format!("L_INV{first}");
        body.push(format!("setp.lt.u32 %p_inv_live, {tid}, {first};"));
        body.push(format!("@!%p_inv_live bra {tag}_W;"));
        // `M`'s column from `A`'s, the term of `T_jj`'s unit diagonal (`k = j`).
        body.push(format!("add.u32 %r_inv_idx, {tid}, {};", first * c));
        body.push("shl.b32 %r_inv_off, %r_inv_idx, 2;".into());
        body.push(format!("add.u32 %r_inv_col, {a_addr}, %r_inv_off;"));
        for (r, value) in held.iter().enumerate() {
            body.push(format!("ld.shared.f32 {value}, [%r_inv_col + {}];", r as u32 * row));
        }
        // Then `A[first + r, k] T[k, j]` for every `j < k < first`.
        body.push(format!("add.u32 %r_inv_k, {tid}, 1;"));
        body.push(format!("{tag}_K:"));
        body.push(format!("setp.ge.u32 %p_inv_test, %r_inv_k, {first};"));
        body.push(format!("@%p_inv_test bra {tag}_W;"));
        body.push(format!("mad.lo.u32 %r_inv_idx, %r_inv_k, {c}, {tid};"));
        body.push("shl.b32 %r_inv_off, %r_inv_idx, 2;".into());
        body.push(format!("add.u32 %r_inv_ptr, {a_addr}, %r_inv_off;"));
        body.push("ld.shared.f32 %f_inv_t, [%r_inv_ptr];".into());
        body.push(format!("add.u32 %r_inv_idx, %r_inv_k, {};", first * c));
        body.push("shl.b32 %r_inv_off, %r_inv_idx, 2;".into());
        body.push(format!("add.u32 %r_inv_ptr, {a_addr}, %r_inv_off;"));
        for (r, value) in held.iter().enumerate() {
            body.push(format!("ld.shared.f32 %f_inv_a, [%r_inv_ptr + {}];", r as u32 * row));
            body.push(format!("fma.rn.f32 {value}, %f_inv_a, %f_inv_t, {value};"));
        }
        body.push("add.u32 %r_inv_k, %r_inv_k, 1;".into());
        body.push(format!("bra {tag}_K;"));
        body.push(format!("{tag}_W:"));
        // `T_ij = -T_ii M_ij` once every thread has read the block row it replaces: from the last row up, so each
        // row reads `M`'s rows above it as they were.
        body.push(bar.into());
        body.push(format!("@!%p_inv_live bra {tag}_S;"));
        for r in (0..b).rev() {
            body.push(format!("mov.f32 %f_inv_sum, {};", held[r as usize]));
            for k in 0..r {
                let at = (first + r) * row + (first + k) * 4;
                body.push(format!("ld.shared.f32 %f_inv_a, [{a_addr} + {at}];"));
                body.push(format!("fma.rn.f32 %f_inv_sum, %f_inv_a, {}, %f_inv_sum;", held[k as usize]));
            }
            body.push(format!("neg.f32 {}, %f_inv_sum;", held[r as usize]));
        }
        for (r, value) in held.iter().enumerate() {
            body.push(format!("st.shared.f32 [%r_inv_col + {}], {value};", r as u32 * row));
        }
        body.push(format!("{tag}_S:"));
        body.push(bar.into());
    }
}
