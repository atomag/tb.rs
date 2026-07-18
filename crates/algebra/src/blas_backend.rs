use crate::blas::MixedGemmF32Scratch;
use crate::{Error, Real, Result};
use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, ArrayView2, ArrayViewMut2};
use std::simd::num::SimdFloat;
use std::simd::Simd;

type F64x4 = Simd<Real, 4>;
type F32x4 = Simd<f32, 4>;

const LANES: usize = 4;
const MIXED_ROW_TILE: usize = 12;
const MIXED_DEPTH_CHUNK: usize = 4096;
const ZERO: Real = 0.0;
const ONE: Real = 1.0;

pub(crate) fn dgemm(
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    beta: Real,
    mut c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();
    if b.nrows() != k || c.nrows() != m || c.ncols() != n {
        return Err(Error::InvalidInput(
            "DGEMM backend: matrix dimensions are inconsistent".to_string(),
        ));
    }

    if m == 0 || n == 0 || ((alpha == ZERO || k == 0) && beta == ONE) {
        return Ok(());
    }

    if alpha == ZERO || k == 0 {
        scale_matrix(c.view_mut(), beta);
        return Ok(());
    }

    // Use the same pure-Rust blocked GEMM kernel on native and WASM.
    general_mat_mul(alpha, &a, &b, beta, &mut c);
    Ok(())
}

pub(crate) fn mixed_gemm_f32_chunked(
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    scratch: &mut MixedGemmF32Scratch,
) -> Result<Array2<Real>> {
    let m = a.nrows();
    let depth = a.ncols();
    let n = b.ncols();
    if b.nrows() != depth {
        return Err(Error::InvalidInput(
            "mixed GEMM backend: matrix dimensions are inconsistent".to_string(),
        ));
    }

    let padded_n = n
        .checked_add(LANES - 1)
        .map(|value| value / LANES * LANES)
        .ok_or_else(|| Error::InvalidInput("mixed GEMM padded width overflow".to_string()))?;
    let padded_m = m
        .checked_add(MIXED_ROW_TILE - 1)
        .map(|value| value / MIXED_ROW_TILE * MIXED_ROW_TILE)
        .ok_or_else(|| Error::InvalidInput("mixed GEMM padded height overflow".to_string()))?;
    let lhs_len = padded_m
        .checked_mul(depth)
        .ok_or_else(|| Error::InvalidInput("mixed GEMM lhs size overflow".to_string()))?;
    let rhs_len = depth
        .checked_mul(padded_n)
        .ok_or_else(|| Error::InvalidInput("mixed GEMM rhs size overflow".to_string()))?;
    scratch.lhs.resize(lhs_len, 0.0);
    scratch.lhs.fill(0.0);
    scratch.rhs_padded.resize(rhs_len, 0.0);
    scratch.rhs_padded.fill(0.0);

    for row in 0..m {
        for col in 0..depth {
            scratch.lhs[row * depth + col] = mixed_f32_input(a[[row, col]], "lhs", row, col)?;
        }
    }
    for row in 0..depth {
        for col in 0..n {
            scratch.rhs_padded[row * padded_n + col] =
                mixed_f32_input(b[[row, col]], "rhs", row, col)?;
        }
    }

    let mut output = Array2::<Real>::zeros((m, n));
    for row in (0..padded_m).step_by(MIXED_ROW_TILE) {
        for col in (0..n).step_by(LANES) {
            let mut widened = [[0.0; LANES]; MIXED_ROW_TILE];
            for chunk_start in (0..depth).step_by(MIXED_DEPTH_CHUNK) {
                let chunk_end = (chunk_start + MIXED_DEPTH_CHUNK).min(depth);
                let mut partial = [F32x4::splat(0.0); MIXED_ROW_TILE];
                for inner in chunk_start..chunk_end {
                    let rhs_offset = inner * padded_n + col;
                    let rhs = F32x4::from_array([
                        scratch.rhs_padded[rhs_offset],
                        scratch.rhs_padded[rhs_offset + 1],
                        scratch.rhs_padded[rhs_offset + 2],
                        scratch.rhs_padded[rhs_offset + 3],
                    ]);
                    for tile_row in 0..MIXED_ROW_TILE {
                        partial[tile_row] +=
                            F32x4::splat(scratch.lhs[(row + tile_row) * depth + inner]) * rhs;
                    }
                }
                for tile_row in 0..MIXED_ROW_TILE {
                    for (target, value) in widened[tile_row]
                        .iter_mut()
                        .zip(partial[tile_row].to_array())
                    {
                        *target += value as Real;
                    }
                }
            }
            for tile_row in 0..(m - row).min(MIXED_ROW_TILE) {
                for lane in 0..(n - col).min(LANES) {
                    let value = widened[tile_row][lane];
                    if !value.is_finite() {
                        return Err(Error::Numerical(format!(
                            "mixed GEMM output ({},{}) is not finite: {value}",
                            row + tile_row,
                            col + lane
                        )));
                    }
                    output[[row + tile_row, col + lane]] = value;
                }
            }
        }
    }
    Ok(output)
}

fn mixed_f32_input(value: Real, side: &str, row: usize, col: usize) -> Result<f32> {
    let narrowed = value as f32;
    if !value.is_finite() || !narrowed.is_finite() {
        return Err(Error::Numerical(format!(
            "mixed GEMM {side} input ({row},{col}) cannot be represented as finite f32: {value}"
        )));
    }
    Ok(narrowed)
}

pub(crate) fn syrk(
    upper: bool,
    transposed: bool,
    alpha: Real,
    a: ArrayView2<'_, Real>,
    beta: Real,
    mut c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let (n, k) = if transposed {
        (a.ncols(), a.nrows())
    } else {
        (a.nrows(), a.ncols())
    };
    if c.nrows() != n || c.ncols() != n {
        return Err(Error::InvalidInput(
            "SYRK backend: matrix dimensions are inconsistent".to_string(),
        ));
    }

    if n == 0 || ((alpha == ZERO || k == 0) && beta == ONE) {
        return Ok(());
    }

    for row in 0..n {
        let (start_col, end_col) = if upper { (row, n) } else { (0, row + 1) };
        for col in start_col..end_col {
            let update = if alpha == ZERO || k == 0 {
                ZERO
            } else if transposed {
                dot_columns(a.view(), row, a.view(), col, k)
            } else {
                dot_rows(a.view(), row, a.view(), col, k)
            };
            c[[row, col]] = if beta == ZERO {
                alpha * update
            } else {
                beta * c[[row, col]] + alpha * update
            };
        }
    }

    Ok(())
}

pub(crate) fn syr2k(
    upper: bool,
    transposed: bool,
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    beta: Real,
    mut c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let (n, k) = if transposed {
        (a.ncols(), a.nrows())
    } else {
        (a.nrows(), a.ncols())
    };
    if b.dim() != a.dim() || c.nrows() != n || c.ncols() != n {
        return Err(Error::InvalidInput(
            "SYR2K backend: matrix dimensions are inconsistent".to_string(),
        ));
    }

    if n == 0 || ((alpha == ZERO || k == 0) && beta == ONE) {
        return Ok(());
    }

    for row in 0..n {
        let (start_col, end_col) = if upper { (row, n) } else { (0, row + 1) };
        for col in start_col..end_col {
            let update = if alpha == ZERO || k == 0 {
                ZERO
            } else if transposed {
                dot_columns(a.view(), row, b.view(), col, k)
                    + dot_columns(b.view(), row, a.view(), col, k)
            } else {
                dot_rows(a.view(), row, b.view(), col, k)
                    + dot_rows(b.view(), row, a.view(), col, k)
            };
            c[[row, col]] = if beta == ZERO {
                alpha * update
            } else {
                beta * c[[row, col]] + alpha * update
            };
        }
    }

    Ok(())
}

pub(crate) fn trmm(
    side_left: bool,
    upper: bool,
    transposed: bool,
    unit_diag: bool,
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    if a.nrows() != a.ncols() {
        return Err(Error::InvalidInput(
            "TRMM backend: triangular matrix must be square".to_string(),
        ));
    }
    let n = a.nrows();
    if (side_left && b.nrows() != n) || (!side_left && b.ncols() != n) {
        return Err(Error::InvalidInput(
            "TRMM backend: matrix dimensions are inconsistent".to_string(),
        ));
    }

    let mut out = Array2::<Real>::zeros(b.dim());
    if alpha == ZERO || b.is_empty() {
        return Ok(out);
    }

    let alpha_vec = F64x4::splat(alpha);
    if side_left {
        let m = b.nrows();
        let cols = b.ncols();
        for row in 0..m {
            let mut col = 0usize;
            while col + LANES <= cols {
                let mut acc = F64x4::splat(ZERO);
                for depth in 0..m {
                    let value =
                        triangular_entry(a.view(), row, depth, upper, transposed, unit_diag);
                    if value != ZERO {
                        acc += F64x4::splat(value) * load4(b.view(), depth, col);
                    }
                }
                store4(out.view_mut(), row, col, alpha_vec * acc);
                col += LANES;
            }
            while col < cols {
                let mut sum = ZERO;
                for depth in 0..m {
                    let value =
                        triangular_entry(a.view(), row, depth, upper, transposed, unit_diag);
                    if value != ZERO {
                        sum += value * b[[depth, col]];
                    }
                }
                out[[row, col]] = alpha * sum;
                col += 1;
            }
        }
    } else {
        let rows = b.nrows();
        for row in 0..rows {
            for col in 0..n {
                let mut sum = ZERO;
                for depth in 0..n {
                    let value =
                        triangular_entry(a.view(), depth, col, upper, transposed, unit_diag);
                    if value != ZERO {
                        sum += b[[row, depth]] * value;
                    }
                }
                out[[row, col]] = alpha * sum;
            }
        }
    }

    Ok(out)
}

pub(crate) fn gemv(
    alpha: Real,
    a: ArrayView2<'_, Real>,
    x: &[Real],
    beta: Real,
    y: &mut [Real],
) -> Result<()> {
    let m = a.nrows();
    let n = a.ncols();
    if x.len() < n || y.len() < m {
        return Err(Error::InvalidInput(
            "DGEMV backend: vector dimensions are inconsistent".to_string(),
        ));
    }

    if m == 0 || ((alpha == ZERO || n == 0) && beta == ONE) {
        return Ok(());
    }

    if alpha == ZERO || n == 0 {
        scale_vector(&mut y[..m], beta);
        return Ok(());
    }

    for (row, y_value) in y.iter_mut().take(m).enumerate() {
        let sum = dot_row(a.view(), row, &x[..n]);
        *y_value = if beta == ZERO {
            alpha * sum
        } else {
            beta * *y_value + alpha * sum
        };
    }
    Ok(())
}

pub(crate) fn gemv_trans(
    alpha: Real,
    a: ArrayView2<'_, Real>,
    x: &[Real],
    beta: Real,
    y: &mut [Real],
) -> Result<()> {
    let m = a.nrows();
    let n = a.ncols();
    if x.len() < m || y.len() < n {
        return Err(Error::InvalidInput(
            "DGEMV backend: vector dimensions are inconsistent".to_string(),
        ));
    }

    if n == 0 || ((alpha == ZERO || m == 0) && beta == ONE) {
        return Ok(());
    }

    scale_vector(&mut y[..n], beta);
    if alpha == ZERO || m == 0 {
        return Ok(());
    }

    for (row, &x_value) in x.iter().take(m).enumerate() {
        let scale = alpha * x_value;
        if scale != ZERO {
            axpy_row(scale, a.view(), row, &mut y[..n]);
        }
    }
    Ok(())
}

pub(crate) fn symv(
    upper: bool,
    alpha: Real,
    a: ArrayView2<'_, Real>,
    x: &[Real],
    beta: Real,
    y: &mut [Real],
) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n || x.len() < n || y.len() < n {
        return Err(Error::InvalidInput(
            "DSYMV backend: matrix and vector dimensions are inconsistent".to_string(),
        ));
    }

    if n == 0 || ((alpha == ZERO) && (beta == ONE)) {
        return Ok(());
    }

    scale_vector(&mut y[..n], beta);
    if alpha == ZERO {
        return Ok(());
    }

    if upper {
        for col in 0..n {
            let temp1 = alpha * x[col];
            let mut temp2 = ZERO;
            let mut row = 0usize;
            while row + LANES <= col {
                let values = load_column4(a.view(), row, col);
                let updated =
                    F64x4::from_slice(&y[row..row + LANES]) + F64x4::splat(temp1) * values;
                updated.copy_to_slice(&mut y[row..row + LANES]);
                for lane in 0..LANES {
                    temp2 += a[[row + lane, col]] * x[row + lane];
                }
                row += LANES;
            }
            while row < col {
                y[row] += temp1 * a[[row, col]];
                temp2 += a[[row, col]] * x[row];
                row += 1;
            }
            y[col] += temp1 * a[[col, col]] + alpha * temp2;
        }
    } else {
        for col in 0..n {
            let temp1 = alpha * x[col];
            let mut temp2 = ZERO;
            y[col] += temp1 * a[[col, col]];
            let mut row = col + 1;
            while row + LANES <= n {
                let values = load_column4(a.view(), row, col);
                let updated =
                    F64x4::from_slice(&y[row..row + LANES]) + F64x4::splat(temp1) * values;
                updated.copy_to_slice(&mut y[row..row + LANES]);
                for lane in 0..LANES {
                    temp2 += a[[row + lane, col]] * x[row + lane];
                }
                row += LANES;
            }
            while row < n {
                y[row] += temp1 * a[[row, col]];
                temp2 += a[[row, col]] * x[row];
                row += 1;
            }
            y[col] += alpha * temp2;
        }
    }

    Ok(())
}

pub(crate) fn dot_contiguous(lhs: &[Real], rhs: &[Real]) -> Real {
    debug_assert_eq!(lhs.len(), rhs.len());
    let mut sum = F64x4::splat(ZERO);
    let mut idx = 0usize;
    while idx + LANES <= lhs.len() {
        sum +=
            F64x4::from_slice(&lhs[idx..idx + LANES]) * F64x4::from_slice(&rhs[idx..idx + LANES]);
        idx += LANES;
    }
    let mut out = sum.reduce_sum();
    while idx < lhs.len() {
        out += lhs[idx] * rhs[idx];
        idx += 1;
    }
    out
}

fn scale_vector(values: &mut [Real], beta: Real) {
    if beta == ZERO {
        values.fill(ZERO);
        return;
    }
    if beta == ONE {
        return;
    }

    let beta_vec = F64x4::splat(beta);
    let mut idx = 0usize;
    while idx + LANES <= values.len() {
        let updated = beta_vec * F64x4::from_slice(&values[idx..idx + LANES]);
        updated.copy_to_slice(&mut values[idx..idx + LANES]);
        idx += LANES;
    }
    while idx < values.len() {
        values[idx] *= beta;
        idx += 1;
    }
}

fn dot_rows(
    a: ArrayView2<'_, Real>,
    row_a: usize,
    b: ArrayView2<'_, Real>,
    row_b: usize,
    len: usize,
) -> Real {
    let a_strides = a.strides();
    let b_strides = b.strides();
    unsafe {
        dot_strided(
            a.as_ptr().offset((row_a as isize) * a_strides[0]),
            a_strides[1],
            b.as_ptr().offset((row_b as isize) * b_strides[0]),
            b_strides[1],
            len,
        )
    }
}

fn dot_columns(
    a: ArrayView2<'_, Real>,
    col_a: usize,
    b: ArrayView2<'_, Real>,
    col_b: usize,
    len: usize,
) -> Real {
    let a_strides = a.strides();
    let b_strides = b.strides();
    unsafe {
        dot_strided(
            a.as_ptr().offset((col_a as isize) * a_strides[1]),
            a_strides[0],
            b.as_ptr().offset((col_b as isize) * b_strides[1]),
            b_strides[0],
            len,
        )
    }
}

unsafe fn dot_strided(
    lhs: *const Real,
    lhs_stride: isize,
    rhs: *const Real,
    rhs_stride: isize,
    len: usize,
) -> Real {
    if lhs_stride == 1 && rhs_stride == 1 {
        let lhs_slice = unsafe { std::slice::from_raw_parts(lhs, len) };
        let rhs_slice = unsafe { std::slice::from_raw_parts(rhs, len) };
        return dot_contiguous(lhs_slice, rhs_slice);
    }

    let mut sum = F64x4::splat(ZERO);
    let mut idx = 0usize;
    while idx + LANES <= len {
        let base = idx as isize;
        let lhs_values = F64x4::from_array(unsafe {
            [
                *lhs.offset(base * lhs_stride),
                *lhs.offset((base + 1) * lhs_stride),
                *lhs.offset((base + 2) * lhs_stride),
                *lhs.offset((base + 3) * lhs_stride),
            ]
        });
        let rhs_values = F64x4::from_array(unsafe {
            [
                *rhs.offset(base * rhs_stride),
                *rhs.offset((base + 1) * rhs_stride),
                *rhs.offset((base + 2) * rhs_stride),
                *rhs.offset((base + 3) * rhs_stride),
            ]
        });
        sum += lhs_values * rhs_values;
        idx += LANES;
    }

    let mut out = sum.reduce_sum();
    while idx < len {
        let offset = idx as isize;
        out += unsafe { *lhs.offset(offset * lhs_stride) * *rhs.offset(offset * rhs_stride) };
        idx += 1;
    }
    out
}

fn triangular_entry(
    matrix: ArrayView2<'_, Real>,
    row: usize,
    col: usize,
    upper: bool,
    transposed: bool,
    unit_diag: bool,
) -> Real {
    if row == col && unit_diag {
        return ONE;
    }

    let (src_row, src_col) = if transposed { (col, row) } else { (row, col) };
    if (upper && src_row <= src_col) || (!upper && src_row >= src_col) {
        matrix[[src_row, src_col]]
    } else {
        ZERO
    }
}

fn scale_matrix(mut matrix: ArrayViewMut2<'_, Real>, beta: Real) {
    if beta == ZERO {
        matrix.fill(ZERO);
    } else if beta != ONE {
        for value in matrix.iter_mut() {
            *value *= beta;
        }
    }
}

fn dot_row(a: ArrayView2<'_, Real>, row: usize, x: &[Real]) -> Real {
    let n = x.len();
    let row_stride = a.strides()[0];
    let col_stride = a.strides()[1];
    if col_stride == 1 {
        unsafe {
            let row_ptr = a.as_ptr().offset((row as isize) * row_stride);
            let row_slice = std::slice::from_raw_parts(row_ptr, n);
            return dot_contiguous(row_slice, x);
        }
    }

    let mut sum = F64x4::splat(ZERO);
    let mut col = 0usize;
    while col + LANES <= n {
        let values = F64x4::from_array([
            a[[row, col]],
            a[[row, col + 1]],
            a[[row, col + 2]],
            a[[row, col + 3]],
        ]);
        sum += values * F64x4::from_slice(&x[col..col + LANES]);
        col += LANES;
    }
    let mut out = sum.reduce_sum();
    while col < n {
        out += a[[row, col]] * x[col];
        col += 1;
    }
    out
}

fn axpy_row(alpha: Real, a: ArrayView2<'_, Real>, row: usize, y: &mut [Real]) {
    let n = y.len();
    let row_stride = a.strides()[0];
    let col_stride = a.strides()[1];
    let alpha_vec = F64x4::splat(alpha);
    if col_stride == 1 {
        unsafe {
            let row_ptr = a.as_ptr().offset((row as isize) * row_stride);
            let row_slice = std::slice::from_raw_parts(row_ptr, n);
            let mut col = 0usize;
            while col + LANES <= n {
                let updated = F64x4::from_slice(&y[col..col + LANES])
                    + alpha_vec * F64x4::from_slice(&row_slice[col..col + LANES]);
                updated.copy_to_slice(&mut y[col..col + LANES]);
                col += LANES;
            }
            while col < n {
                y[col] += alpha * row_slice[col];
                col += 1;
            }
        }
        return;
    }

    let mut col = 0usize;
    while col + LANES <= n {
        let values = F64x4::from_array([
            a[[row, col]],
            a[[row, col + 1]],
            a[[row, col + 2]],
            a[[row, col + 3]],
        ]);
        let updated = F64x4::from_slice(&y[col..col + LANES]) + alpha_vec * values;
        updated.copy_to_slice(&mut y[col..col + LANES]);
        col += LANES;
    }
    while col < n {
        y[col] += alpha * a[[row, col]];
        col += 1;
    }
}

fn load4(matrix: ArrayView2<'_, Real>, row: usize, col: usize) -> F64x4 {
    let row_stride = matrix.strides()[0];
    let col_stride = matrix.strides()[1];
    unsafe {
        let ptr = matrix
            .as_ptr()
            .offset((row as isize) * row_stride + (col as isize) * col_stride);
        if col_stride == 1 {
            F64x4::from_slice(std::slice::from_raw_parts(ptr, LANES))
        } else {
            F64x4::from_array([
                *ptr,
                *ptr.offset(col_stride),
                *ptr.offset(2 * col_stride),
                *ptr.offset(3 * col_stride),
            ])
        }
    }
}

fn load_column4(matrix: ArrayView2<'_, Real>, row: usize, col: usize) -> F64x4 {
    let row_stride = matrix.strides()[0];
    let col_stride = matrix.strides()[1];
    unsafe {
        let ptr = matrix
            .as_ptr()
            .offset((row as isize) * row_stride + (col as isize) * col_stride);
        if row_stride == 1 {
            F64x4::from_slice(std::slice::from_raw_parts(ptr, LANES))
        } else {
            F64x4::from_array([
                *ptr,
                *ptr.offset(row_stride),
                *ptr.offset(2 * row_stride),
                *ptr.offset(3 * row_stride),
            ])
        }
    }
}

fn store4(mut matrix: ArrayViewMut2<'_, Real>, row: usize, col: usize, values: F64x4) {
    let row_stride = matrix.strides()[0];
    let col_stride = matrix.strides()[1];
    unsafe {
        let ptr = matrix
            .as_mut_ptr()
            .offset((row as isize) * row_stride + (col as isize) * col_stride);
        if col_stride == 1 {
            values.copy_to_slice(std::slice::from_raw_parts_mut(ptr, LANES));
        } else {
            let lanes = values.to_array();
            *ptr = lanes[0];
            *ptr.offset(col_stride) = lanes[1];
            *ptr.offset(2 * col_stride) = lanes[2];
            *ptr.offset(3 * col_stride) = lanes[3];
        }
    }
}
