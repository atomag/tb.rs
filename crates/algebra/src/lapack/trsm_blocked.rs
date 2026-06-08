use crate::{Error, Real, Result};
use ndarray::{ArrayView2, ArrayViewMut2};

pub(crate) const TRSM_KC: usize = 32;
pub(crate) const TRSM_NC: usize = 48;
pub(crate) const TRSM_MC: usize = 64;
pub(crate) const TRSM_MR: usize = 4;
pub(crate) const TRSM_NR: usize = 4;
#[cfg(test)]
pub(crate) const TRSM_ROW_BLOCK: usize = TRSM_KC;
#[cfg(test)]
pub(crate) const TRSM_RHS_BLOCK: usize = TRSM_NC;

pub(crate) struct TrsmBlockedScratch {
    pack_a: Box<[Real]>,
    pack_b: Box<[Real]>,
    diag_inv: Box<[Real]>,
}

impl TrsmBlockedScratch {
    pub(crate) fn new() -> Self {
        Self {
            pack_a: vec![0.0; TRSM_MC * TRSM_KC].into_boxed_slice(),
            pack_b: vec![0.0; TRSM_KC * TRSM_NC].into_boxed_slice(),
            diag_inv: vec![0.0; TRSM_KC].into_boxed_slice(),
        }
    }
}

#[cfg(test)]
pub(crate) use crate::lapack::tests::count_allocations as test_count_allocations;

pub(crate) fn solve_left_upper_nonunit_packed_in_place_with_scratch(
    triangular: ArrayView2<'_, Real>,
    rhs: ArrayViewMut2<'_, Real>,
    transposed: bool,
    diag_inv: Option<&[Real]>,
    scratch: &mut TrsmBlockedScratch,
) -> Result<()> {
    if triangular.nrows() != triangular.ncols() {
        return Err(Error::InvalidInput(
            "trsm: triangular matrix must be square".to_string(),
        ));
    }
    if rhs.nrows() != triangular.nrows() {
        return Err(Error::InvalidInput(
            "trsm: rhs row count does not match matrix size".to_string(),
        ));
    }
    if let Some(diag_inv) = diag_inv {
        if diag_inv.len() != triangular.nrows() {
            return Err(Error::InvalidInput(
                "trsm: diagonal inverse length does not match matrix size".to_string(),
            ));
        }
    }

    let n = triangular.nrows();
    let nrhs = rhs.ncols();
    if n == 0 || nrhs == 0 {
        return Ok(());
    }

    let tri_strides = triangular.strides();
    let rhs_strides = rhs.strides();
    let tri_ptr = triangular.as_ptr();
    let rhs_ptr = rhs.as_ptr() as *mut Real;

    unsafe {
        if transposed {
            solve_left_upper_transpose_nonunit_packed(
                tri_ptr,
                tri_strides[0],
                tri_strides[1],
                rhs_ptr,
                rhs_strides[0],
                rhs_strides[1],
                n,
                nrhs,
                diag_inv,
                scratch,
            )
        } else {
            solve_left_upper_nontranspose_nonunit_packed(
                tri_ptr,
                tri_strides[0],
                tri_strides[1],
                rhs_ptr,
                rhs_strides[0],
                rhs_strides[1],
                n,
                nrhs,
                diag_inv,
                scratch,
            )
        }
    }
}

#[inline]
unsafe fn read_elem(
    ptr: *const Real,
    row_stride: isize,
    col_stride: isize,
    row: usize,
    col: usize,
) -> Real {
    *ptr.offset(row as isize * row_stride + col as isize * col_stride)
}

#[inline]
unsafe fn write_elem(
    ptr: *mut Real,
    row_stride: isize,
    col_stride: isize,
    row: usize,
    col: usize,
    value: Real,
) {
    *ptr.offset(row as isize * row_stride + col as isize * col_stride) = value;
}

fn diagonal_inverse_block(
    triangular_ptr: *const Real,
    tri_row_stride: isize,
    tri_col_stride: isize,
    block_start: usize,
    block_len: usize,
    diag_inv: Option<&[Real]>,
    out: &mut [Real],
) -> Result<()> {
    for offset in 0..block_len {
        let row = block_start + offset;
        let inverse = if let Some(diag_inv) = diag_inv {
            let inverse = diag_inv[row];
            if inverse == 0.0 {
                return Err(Error::Numerical(
                    "trsm: singular triangular matrix".to_string(),
                ));
            }
            inverse
        } else {
            let diag =
                unsafe { read_elem(triangular_ptr, tri_row_stride, tri_col_stride, row, row) };
            if diag == 0.0 {
                return Err(Error::Numerical(
                    "trsm: singular triangular matrix".to_string(),
                ));
            }
            1.0 / diag
        };
        out[offset] = inverse;
    }
    Ok(())
}

unsafe fn solve_left_upper_nontranspose_nonunit_packed(
    triangular_ptr: *const Real,
    tri_row_stride: isize,
    tri_col_stride: isize,
    rhs_ptr: *mut Real,
    rhs_row_stride: isize,
    rhs_col_stride: isize,
    n: usize,
    nrhs: usize,
    diag_inv: Option<&[Real]>,
    scratch: &mut TrsmBlockedScratch,
) -> Result<()> {
    for col_start in (0..nrhs).step_by(TRSM_NC) {
        let nc = (nrhs - col_start).min(TRSM_NC);
        let mut row_end = n;
        while row_end > 0 {
            let kb = row_end.min(TRSM_KC);
            let row_start = row_end - kb;
            diagonal_inverse_block(
                triangular_ptr,
                tri_row_stride,
                tri_col_stride,
                row_start,
                kb,
                diag_inv,
                &mut scratch.diag_inv[..kb],
            )?;
            solve_upper_diagonal_block_nontranspose(
                triangular_ptr,
                tri_row_stride,
                tri_col_stride,
                rhs_ptr,
                rhs_row_stride,
                rhs_col_stride,
                row_start,
                kb,
                col_start,
                nc,
                &scratch.diag_inv[..kb],
            );
            pack_rhs_block(
                rhs_ptr,
                rhs_row_stride,
                rhs_col_stride,
                row_start,
                kb,
                col_start,
                nc,
                &mut scratch.pack_b,
            );

            let mut panel_row = 0usize;
            while panel_row < row_start {
                let mc = (row_start - panel_row).min(TRSM_MC);
                pack_upper_panel_nontranspose(
                    triangular_ptr,
                    tri_row_stride,
                    tri_col_stride,
                    panel_row,
                    mc,
                    row_start,
                    kb,
                    &mut scratch.pack_a,
                );
                gemm_sub_packed(
                    rhs_ptr,
                    rhs_row_stride,
                    rhs_col_stride,
                    panel_row,
                    mc,
                    col_start,
                    nc,
                    kb,
                    &scratch.pack_a,
                    &scratch.pack_b,
                );
                panel_row += mc;
            }

            row_end = row_start;
        }
    }

    Ok(())
}

unsafe fn solve_left_upper_transpose_nonunit_packed(
    triangular_ptr: *const Real,
    tri_row_stride: isize,
    tri_col_stride: isize,
    rhs_ptr: *mut Real,
    rhs_row_stride: isize,
    rhs_col_stride: isize,
    n: usize,
    nrhs: usize,
    diag_inv: Option<&[Real]>,
    scratch: &mut TrsmBlockedScratch,
) -> Result<()> {
    for col_start in (0..nrhs).step_by(TRSM_NC) {
        let nc = (nrhs - col_start).min(TRSM_NC);
        let mut row_start = 0usize;
        while row_start < n {
            let kb = (n - row_start).min(TRSM_KC);
            diagonal_inverse_block(
                triangular_ptr,
                tri_row_stride,
                tri_col_stride,
                row_start,
                kb,
                diag_inv,
                &mut scratch.diag_inv[..kb],
            )?;
            solve_upper_diagonal_block_transpose(
                triangular_ptr,
                tri_row_stride,
                tri_col_stride,
                rhs_ptr,
                rhs_row_stride,
                rhs_col_stride,
                row_start,
                kb,
                col_start,
                nc,
                &scratch.diag_inv[..kb],
            );
            pack_rhs_block(
                rhs_ptr,
                rhs_row_stride,
                rhs_col_stride,
                row_start,
                kb,
                col_start,
                nc,
                &mut scratch.pack_b,
            );

            let mut panel_row = row_start + kb;
            while panel_row < n {
                let mc = (n - panel_row).min(TRSM_MC);
                pack_upper_panel_transpose(
                    triangular_ptr,
                    tri_row_stride,
                    tri_col_stride,
                    panel_row,
                    mc,
                    row_start,
                    kb,
                    &mut scratch.pack_a,
                );
                gemm_sub_packed(
                    rhs_ptr,
                    rhs_row_stride,
                    rhs_col_stride,
                    panel_row,
                    mc,
                    col_start,
                    nc,
                    kb,
                    &scratch.pack_a,
                    &scratch.pack_b,
                );
                panel_row += mc;
            }

            row_start += kb;
        }
    }

    Ok(())
}

unsafe fn solve_upper_diagonal_block_nontranspose(
    triangular_ptr: *const Real,
    tri_row_stride: isize,
    tri_col_stride: isize,
    rhs_ptr: *mut Real,
    rhs_row_stride: isize,
    rhs_col_stride: isize,
    row_start: usize,
    kb: usize,
    col_start: usize,
    nc: usize,
    diag_inv: &[Real],
) {
    if rhs_col_stride == 1 {
        solve_upper_diagonal_block_nontranspose_contiguous_rhs(
            triangular_ptr,
            tri_row_stride,
            tri_col_stride,
            rhs_ptr,
            rhs_row_stride,
            row_start,
            kb,
            col_start,
            nc,
            diag_inv,
        );
        return;
    }

    for row_rev in 0..kb {
        let row_off = kb - 1 - row_rev;
        let row = row_start + row_off;
        let scale = diag_inv[row_off];
        for col_off in 0..nc {
            let col = col_start + col_off;
            let mut value = read_elem(rhs_ptr, rhs_row_stride, rhs_col_stride, row, col);
            for k_off in (row_off + 1)..kb {
                let k = row_start + k_off;
                value -= read_elem(triangular_ptr, tri_row_stride, tri_col_stride, row, k)
                    * read_elem(rhs_ptr, rhs_row_stride, rhs_col_stride, k, col);
            }
            write_elem(
                rhs_ptr,
                rhs_row_stride,
                rhs_col_stride,
                row,
                col,
                value * scale,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn solve_upper_diagonal_block_nontranspose_contiguous_rhs(
    triangular_ptr: *const Real,
    tri_row_stride: isize,
    tri_col_stride: isize,
    rhs_ptr: *mut Real,
    rhs_row_stride: isize,
    row_start: usize,
    kb: usize,
    col_start: usize,
    nc: usize,
    diag_inv: &[Real],
) {
    for row_rev in 0..kb {
        let row_off = kb - 1 - row_rev;
        let row = row_start + row_off;
        let scale = diag_inv[row_off];
        let row_ptr = rhs_ptr.offset(row as isize * rhs_row_stride + col_start as isize);

        let mut col_off = 0usize;
        while col_off + 4 <= nc {
            let mut value0 = *row_ptr.add(col_off);
            let mut value1 = *row_ptr.add(col_off + 1);
            let mut value2 = *row_ptr.add(col_off + 2);
            let mut value3 = *row_ptr.add(col_off + 3);

            for k_off in (row_off + 1)..kb {
                let k = row_start + k_off;
                let tri = read_elem(triangular_ptr, tri_row_stride, tri_col_stride, row, k);
                let rhs_k = rhs_ptr.offset(k as isize * rhs_row_stride + col_start as isize);
                value0 -= tri * *rhs_k.add(col_off);
                value1 -= tri * *rhs_k.add(col_off + 1);
                value2 -= tri * *rhs_k.add(col_off + 2);
                value3 -= tri * *rhs_k.add(col_off + 3);
            }

            *row_ptr.add(col_off) = value0 * scale;
            *row_ptr.add(col_off + 1) = value1 * scale;
            *row_ptr.add(col_off + 2) = value2 * scale;
            *row_ptr.add(col_off + 3) = value3 * scale;
            col_off += 4;
        }

        while col_off < nc {
            let mut value = *row_ptr.add(col_off);
            for k_off in (row_off + 1)..kb {
                let k = row_start + k_off;
                value -= read_elem(triangular_ptr, tri_row_stride, tri_col_stride, row, k)
                    * *rhs_ptr.offset(k as isize * rhs_row_stride + (col_start + col_off) as isize);
            }
            *row_ptr.add(col_off) = value * scale;
            col_off += 1;
        }
    }
}

unsafe fn solve_upper_diagonal_block_transpose(
    triangular_ptr: *const Real,
    tri_row_stride: isize,
    tri_col_stride: isize,
    rhs_ptr: *mut Real,
    rhs_row_stride: isize,
    rhs_col_stride: isize,
    row_start: usize,
    kb: usize,
    col_start: usize,
    nc: usize,
    diag_inv: &[Real],
) {
    if rhs_col_stride == 1 {
        solve_upper_diagonal_block_transpose_contiguous_rhs(
            triangular_ptr,
            tri_row_stride,
            tri_col_stride,
            rhs_ptr,
            rhs_row_stride,
            row_start,
            kb,
            col_start,
            nc,
            diag_inv,
        );
        return;
    }

    for row_off in 0..kb {
        let row = row_start + row_off;
        let scale = diag_inv[row_off];
        for col_off in 0..nc {
            let col = col_start + col_off;
            let mut value = read_elem(rhs_ptr, rhs_row_stride, rhs_col_stride, row, col);
            for k_off in 0..row_off {
                let k = row_start + k_off;
                value -= read_elem(triangular_ptr, tri_row_stride, tri_col_stride, k, row)
                    * read_elem(rhs_ptr, rhs_row_stride, rhs_col_stride, k, col);
            }
            write_elem(
                rhs_ptr,
                rhs_row_stride,
                rhs_col_stride,
                row,
                col,
                value * scale,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn solve_upper_diagonal_block_transpose_contiguous_rhs(
    triangular_ptr: *const Real,
    tri_row_stride: isize,
    tri_col_stride: isize,
    rhs_ptr: *mut Real,
    rhs_row_stride: isize,
    row_start: usize,
    kb: usize,
    col_start: usize,
    nc: usize,
    diag_inv: &[Real],
) {
    for row_off in 0..kb {
        let row = row_start + row_off;
        let scale = diag_inv[row_off];
        let row_ptr = rhs_ptr.offset(row as isize * rhs_row_stride + col_start as isize);

        let mut col_off = 0usize;
        while col_off + 4 <= nc {
            let mut value0 = *row_ptr.add(col_off);
            let mut value1 = *row_ptr.add(col_off + 1);
            let mut value2 = *row_ptr.add(col_off + 2);
            let mut value3 = *row_ptr.add(col_off + 3);

            for k_off in 0..row_off {
                let k = row_start + k_off;
                let tri = read_elem(triangular_ptr, tri_row_stride, tri_col_stride, k, row);
                let rhs_k = rhs_ptr.offset(k as isize * rhs_row_stride + col_start as isize);
                value0 -= tri * *rhs_k.add(col_off);
                value1 -= tri * *rhs_k.add(col_off + 1);
                value2 -= tri * *rhs_k.add(col_off + 2);
                value3 -= tri * *rhs_k.add(col_off + 3);
            }

            *row_ptr.add(col_off) = value0 * scale;
            *row_ptr.add(col_off + 1) = value1 * scale;
            *row_ptr.add(col_off + 2) = value2 * scale;
            *row_ptr.add(col_off + 3) = value3 * scale;
            col_off += 4;
        }

        while col_off < nc {
            let mut value = *row_ptr.add(col_off);
            for k_off in 0..row_off {
                let k = row_start + k_off;
                value -= read_elem(triangular_ptr, tri_row_stride, tri_col_stride, k, row)
                    * *rhs_ptr.offset(k as isize * rhs_row_stride + (col_start + col_off) as isize);
            }
            *row_ptr.add(col_off) = value * scale;
            col_off += 1;
        }
    }
}

unsafe fn pack_rhs_block(
    rhs_ptr: *mut Real,
    rhs_row_stride: isize,
    rhs_col_stride: isize,
    row_start: usize,
    kb: usize,
    col_start: usize,
    nc: usize,
    pack_b: &mut [Real],
) {
    for k_off in 0..kb {
        let row = row_start + k_off;
        for col_off in 0..nc {
            pack_b[k_off * TRSM_NC + col_off] = read_elem(
                rhs_ptr,
                rhs_row_stride,
                rhs_col_stride,
                row,
                col_start + col_off,
            );
        }
    }
}

unsafe fn pack_upper_panel_nontranspose(
    triangular_ptr: *const Real,
    tri_row_stride: isize,
    tri_col_stride: isize,
    row_start: usize,
    mc: usize,
    solved_start: usize,
    kb: usize,
    pack_a: &mut [Real],
) {
    for row_off in 0..mc {
        let row = row_start + row_off;
        for k_off in 0..kb {
            pack_a[row_off * TRSM_KC + k_off] = read_elem(
                triangular_ptr,
                tri_row_stride,
                tri_col_stride,
                row,
                solved_start + k_off,
            );
        }
    }
}

unsafe fn pack_upper_panel_transpose(
    triangular_ptr: *const Real,
    tri_row_stride: isize,
    tri_col_stride: isize,
    row_start: usize,
    mc: usize,
    solved_start: usize,
    kb: usize,
    pack_a: &mut [Real],
) {
    for row_off in 0..mc {
        let row = row_start + row_off;
        for k_off in 0..kb {
            pack_a[row_off * TRSM_KC + k_off] = read_elem(
                triangular_ptr,
                tri_row_stride,
                tri_col_stride,
                solved_start + k_off,
                row,
            );
        }
    }
}

unsafe fn gemm_sub_packed(
    rhs_ptr: *mut Real,
    rhs_row_stride: isize,
    rhs_col_stride: isize,
    row_start: usize,
    mc: usize,
    col_start: usize,
    nc: usize,
    kc: usize,
    pack_a: &[Real],
    pack_b: &[Real],
) {
    for i0 in (0..mc).step_by(TRSM_MR) {
        let mr = (mc - i0).min(TRSM_MR);
        for j0 in (0..nc).step_by(TRSM_NR) {
            let nr = (nc - j0).min(TRSM_NR);
            if mr == 4 && nr == 4 {
                gemm_sub_packed_4x4(
                    rhs_ptr,
                    rhs_row_stride,
                    rhs_col_stride,
                    row_start + i0,
                    col_start + j0,
                    kc,
                    &pack_a[i0 * TRSM_KC..],
                    &pack_b[j0..],
                );
                continue;
            }

            let mut accum = [0.0; TRSM_MR * TRSM_NR];

            for p in 0..kc {
                let b_base = p * TRSM_NC + j0;
                for i in 0..mr {
                    let a = pack_a[(i0 + i) * TRSM_KC + p];
                    for j in 0..nr {
                        accum[i * TRSM_NR + j] += a * pack_b[b_base + j];
                    }
                }
            }

            for i in 0..mr {
                let row = row_start + i0 + i;
                if rhs_col_stride == 1 {
                    let c_row =
                        rhs_ptr.offset(row as isize * rhs_row_stride + (col_start + j0) as isize);
                    for j in 0..nr {
                        *c_row.add(j) -= accum[i * TRSM_NR + j];
                    }
                } else {
                    for j in 0..nr {
                        let col = col_start + j0 + j;
                        let slot = rhs_ptr
                            .offset(row as isize * rhs_row_stride + col as isize * rhs_col_stride);
                        *slot -= accum[i * TRSM_NR + j];
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gemm_sub_packed_4x4(
    rhs_ptr: *mut Real,
    rhs_row_stride: isize,
    rhs_col_stride: isize,
    row_start: usize,
    col_start: usize,
    kc: usize,
    pack_a: &[Real],
    pack_b: &[Real],
) {
    let mut c00 = 0.0;
    let mut c01 = 0.0;
    let mut c02 = 0.0;
    let mut c03 = 0.0;
    let mut c10 = 0.0;
    let mut c11 = 0.0;
    let mut c12 = 0.0;
    let mut c13 = 0.0;
    let mut c20 = 0.0;
    let mut c21 = 0.0;
    let mut c22 = 0.0;
    let mut c23 = 0.0;
    let mut c30 = 0.0;
    let mut c31 = 0.0;
    let mut c32 = 0.0;
    let mut c33 = 0.0;

    for p in 0..kc {
        let b_base = p * TRSM_NC;
        let b0 = pack_b[b_base];
        let b1 = pack_b[b_base + 1];
        let b2 = pack_b[b_base + 2];
        let b3 = pack_b[b_base + 3];

        let a0 = pack_a[p];
        let a1 = pack_a[TRSM_KC + p];
        let a2 = pack_a[2 * TRSM_KC + p];
        let a3 = pack_a[3 * TRSM_KC + p];

        c00 += a0 * b0;
        c01 += a0 * b1;
        c02 += a0 * b2;
        c03 += a0 * b3;
        c10 += a1 * b0;
        c11 += a1 * b1;
        c12 += a1 * b2;
        c13 += a1 * b3;
        c20 += a2 * b0;
        c21 += a2 * b1;
        c22 += a2 * b2;
        c23 += a2 * b3;
        c30 += a3 * b0;
        c31 += a3 * b1;
        c32 += a3 * b2;
        c33 += a3 * b3;
    }

    if rhs_col_stride == 1 {
        let row0 = rhs_ptr.offset(row_start as isize * rhs_row_stride + col_start as isize);
        *row0 -= c00;
        *row0.add(1) -= c01;
        *row0.add(2) -= c02;
        *row0.add(3) -= c03;

        let row1 = rhs_ptr.offset((row_start + 1) as isize * rhs_row_stride + col_start as isize);
        *row1 -= c10;
        *row1.add(1) -= c11;
        *row1.add(2) -= c12;
        *row1.add(3) -= c13;

        let row2 = rhs_ptr.offset((row_start + 2) as isize * rhs_row_stride + col_start as isize);
        *row2 -= c20;
        *row2.add(1) -= c21;
        *row2.add(2) -= c22;
        *row2.add(3) -= c23;

        let row3 = rhs_ptr.offset((row_start + 3) as isize * rhs_row_stride + col_start as isize);
        *row3 -= c30;
        *row3.add(1) -= c31;
        *row3.add(2) -= c32;
        *row3.add(3) -= c33;
    } else {
        write_gemm_accum_4(
            rhs_ptr,
            rhs_row_stride,
            rhs_col_stride,
            row_start,
            col_start,
            c00,
            c01,
            c02,
            c03,
        );
        write_gemm_accum_4(
            rhs_ptr,
            rhs_row_stride,
            rhs_col_stride,
            row_start + 1,
            col_start,
            c10,
            c11,
            c12,
            c13,
        );
        write_gemm_accum_4(
            rhs_ptr,
            rhs_row_stride,
            rhs_col_stride,
            row_start + 2,
            col_start,
            c20,
            c21,
            c22,
            c23,
        );
        write_gemm_accum_4(
            rhs_ptr,
            rhs_row_stride,
            rhs_col_stride,
            row_start + 3,
            col_start,
            c30,
            c31,
            c32,
            c33,
        );
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn write_gemm_accum_4(
    rhs_ptr: *mut Real,
    rhs_row_stride: isize,
    rhs_col_stride: isize,
    row: usize,
    col: usize,
    c0: Real,
    c1: Real,
    c2: Real,
    c3: Real,
) {
    *rhs_ptr.offset(row as isize * rhs_row_stride + col as isize * rhs_col_stride) -= c0;
    *rhs_ptr.offset(row as isize * rhs_row_stride + (col + 1) as isize * rhs_col_stride) -= c1;
    *rhs_ptr.offset(row as isize * rhs_row_stride + (col + 2) as isize * rhs_col_stride) -= c2;
    *rhs_ptr.offset(row as isize * rhs_row_stride + (col + 3) as isize * rhs_col_stride) -= c3;
}

#[cfg(test)]
mod tests {
    use super::{
        solve_left_upper_nonunit_packed_in_place_with_scratch, test_count_allocations,
        TrsmBlockedScratch, TRSM_NC, TRSM_RHS_BLOCK, TRSM_ROW_BLOCK,
    };
    use crate::lapack::solve_left_triangular_in_place;
    use crate::Real;
    use ndarray::Array2;

    fn upper_triangular_factor(n: usize) -> Array2<Real> {
        let mut upper = Array2::zeros((n, n));
        for i in 0..n {
            for j in i..n {
                upper[[i, j]] = if i == j {
                    1.2 + 0.05 * i as Real
                } else {
                    (((i + 3) * (j + 5)) as Real).sin() * 0.03
                };
            }
        }
        upper
    }

    fn dense_rhs(n: usize, nrhs: usize) -> Array2<Real> {
        Array2::from_shape_fn((n, nrhs), |(i, j)| {
            (((i + 2) * (j + 7)) as Real).cos() * 0.2 + 0.01 * (i + j) as Real
        })
    }

    #[test]
    fn blocked_trsm_matches_scalar_upper_no_transpose() {
        for &(n, nrhs) in &[
            (7usize, 5usize),
            (TRSM_ROW_BLOCK, 9),
            (TRSM_ROW_BLOCK + 1, TRSM_RHS_BLOCK),
            (2 * TRSM_ROW_BLOCK + 3, TRSM_RHS_BLOCK + 1),
        ] {
            let upper = upper_triangular_factor(n);
            let mut expected = dense_rhs(n, nrhs);
            let mut actual = expected.clone();
            let diag_inv = (0..n).map(|i| 1.0 / upper[[i, i]]).collect::<Vec<_>>();
            let mut scratch = TrsmBlockedScratch::new();

            solve_left_triangular_in_place(&upper, expected.view_mut(), true, false).unwrap();
            solve_left_upper_nonunit_packed_in_place_with_scratch(
                upper.view(),
                actual.view_mut(),
                false,
                Some(&diag_inv),
                &mut scratch,
            )
            .unwrap();

            for i in 0..n {
                for j in 0..nrhs {
                    assert!(
                        (actual[[i, j]] - expected[[i, j]]).abs() < 1.0e-12,
                        "no-transpose mismatch at ({i},{j}) for n={n}, nrhs={nrhs}: {} vs {}",
                        actual[[i, j]],
                        expected[[i, j]]
                    );
                }
            }
        }
    }

    #[test]
    fn blocked_trsm_matches_scalar_upper_transpose() {
        for &(n, nrhs) in &[
            (6usize, 4usize),
            (TRSM_ROW_BLOCK, TRSM_RHS_BLOCK + 3),
            (TRSM_ROW_BLOCK + 1, 11),
            (2 * TRSM_ROW_BLOCK + 5, TRSM_RHS_BLOCK),
        ] {
            let upper = upper_triangular_factor(n);
            let mut expected = dense_rhs(n, nrhs);
            let mut actual = expected.clone();
            let mut scratch = TrsmBlockedScratch::new();

            solve_left_triangular_in_place(&upper, expected.view_mut(), true, true).unwrap();
            solve_left_upper_nonunit_packed_in_place_with_scratch(
                upper.view(),
                actual.view_mut(),
                true,
                None,
                &mut scratch,
            )
            .unwrap();

            for i in 0..n {
                for j in 0..nrhs {
                    assert!(
                        (actual[[i, j]] - expected[[i, j]]).abs() < 1.0e-12,
                        "transpose mismatch at ({i},{j}) for n={n}, nrhs={nrhs}: {} vs {}",
                        actual[[i, j]],
                        expected[[i, j]]
                    );
                }
            }
        }
    }

    #[test]
    fn blocked_trsm_rejects_singular_diagonal() {
        let mut upper = upper_triangular_factor(5);
        upper[[3, 3]] = 0.0;
        let mut rhs = dense_rhs(5, 3);
        let mut scratch = TrsmBlockedScratch::new();
        let err = solve_left_upper_nonunit_packed_in_place_with_scratch(
            upper.view(),
            rhs.view_mut(),
            false,
            None,
            &mut scratch,
        )
        .unwrap_err();
        assert!(err.to_string().contains("singular triangular matrix"));
    }

    #[test]
    fn packed_trsm_matches_scalar_on_padded_rhs_view() {
        let n = TRSM_ROW_BLOCK + 5;
        let nrhs = TRSM_NC + 3;
        let upper = upper_triangular_factor(n);
        let diag_inv = (0..n).map(|i| 1.0 / upper[[i, i]]).collect::<Vec<_>>();
        let mut expected_storage = Array2::zeros((n, nrhs + 2));
        let mut actual_storage = Array2::zeros((n, nrhs + 2));
        let rhs = dense_rhs(n, nrhs);
        expected_storage
            .slice_mut(ndarray::s![.., 1..(nrhs + 1)])
            .assign(&rhs);
        actual_storage
            .slice_mut(ndarray::s![.., 1..(nrhs + 1)])
            .assign(&rhs);

        solve_left_triangular_in_place(
            &upper,
            expected_storage.slice_mut(ndarray::s![.., 1..(nrhs + 1)]),
            true,
            false,
        )
        .unwrap();

        let mut scratch = TrsmBlockedScratch::new();
        solve_left_upper_nonunit_packed_in_place_with_scratch(
            upper.view(),
            actual_storage.slice_mut(ndarray::s![.., 1..(nrhs + 1)]),
            false,
            Some(&diag_inv),
            &mut scratch,
        )
        .unwrap();

        for i in 0..n {
            for j in 0..nrhs {
                assert!(
                    (actual_storage[[i, j + 1]] - expected_storage[[i, j + 1]]).abs() < 1.0e-12,
                    "packed padded mismatch at ({i},{j})"
                );
            }
        }
    }

    #[test]
    fn packed_trsm_matches_scalar_on_padded_upper_and_transpose() {
        let n = TRSM_ROW_BLOCK + 3;
        let nrhs = TRSM_RHS_BLOCK + 5;
        let upper = upper_triangular_factor(n);
        let mut padded_upper = Array2::zeros((n + 4, n + 4));
        padded_upper
            .slice_mut(ndarray::s![2..(n + 2), 1..(n + 1)])
            .assign(&upper);
        let mut expected_storage = Array2::zeros((n, nrhs + 3));
        let mut actual_storage = Array2::zeros((n, nrhs + 3));
        let rhs = dense_rhs(n, nrhs);
        expected_storage
            .slice_mut(ndarray::s![.., 2..(nrhs + 2)])
            .assign(&rhs);
        actual_storage
            .slice_mut(ndarray::s![.., 2..(nrhs + 2)])
            .assign(&rhs);

        solve_left_triangular_in_place(
            &upper,
            expected_storage.slice_mut(ndarray::s![.., 2..(nrhs + 2)]),
            true,
            true,
        )
        .unwrap();

        let mut scratch = TrsmBlockedScratch::new();
        solve_left_upper_nonunit_packed_in_place_with_scratch(
            padded_upper.slice(ndarray::s![2..(n + 2), 1..(n + 1)]),
            actual_storage.slice_mut(ndarray::s![.., 2..(nrhs + 2)]),
            true,
            None,
            &mut scratch,
        )
        .unwrap();

        for i in 0..n {
            for j in 0..nrhs {
                assert!(
                    (actual_storage[[i, j + 2]] - expected_storage[[i, j + 2]]).abs() < 1.0e-12,
                    "packed transpose mismatch at ({i},{j})"
                );
            }
        }
    }

    #[test]
    fn packed_trsm_with_scratch_does_not_allocate() {
        let n = TRSM_ROW_BLOCK + 7;
        let nrhs = TRSM_RHS_BLOCK + 9;
        let upper = upper_triangular_factor(n);
        let diag_inv = (0..n).map(|i| 1.0 / upper[[i, i]]).collect::<Vec<_>>();
        let mut rhs = dense_rhs(n, nrhs);
        let mut scratch = TrsmBlockedScratch::new();

        let (allocations, ()) = test_count_allocations(|| {
            solve_left_upper_nonunit_packed_in_place_with_scratch(
                upper.view(),
                rhs.view_mut(),
                false,
                Some(&diag_inv),
                &mut scratch,
            )
            .unwrap();
        });

        assert_eq!(
            allocations, 0,
            "packed trsm should not allocate in the hot path"
        );
    }
}
