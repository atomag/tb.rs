//! Dense Cholesky factorization with the triangular inverse, and Gram
//! re-orthonormalization: a recursive GEMM formulation on `TB_THREADS`
//! workers, whose products run on the platform BLAS. Matrices are row-major
//! `ndarray` arrays.

use crate::{Error, Real, Result};
use ndarray::{Array2, ArrayViewMut2};
#[cfg(test)]
use ndarray::ArrayView2;

/// `S = Uᵀ U`: overwrite the symmetric positive definite matrix, read from
/// its upper triangle, with the upper Cholesky factor `U` and zero the strict
/// lower triangle.
pub(crate) fn cholesky_upper_in_place(matrix: &mut Array2<Real>) -> Result<()> {
    let n = matrix.nrows();
    if matrix.ncols() != n || !matrix.is_standard_layout() {
        return Err(Error::InvalidInput(
            "potrf: matrix must be square and row-major".to_string(),
        ));
    }
    backend::cholesky_upper(matrix.view_mut())?;
    zero_strict_lower(matrix);
    Ok(())
}

/// `x = U⁻¹` for the upper triangular `u`; the strict lower triangle of `x`
/// is zero.
#[cfg(test)]
pub(crate) fn invert_upper_into(u: ArrayView2<'_, Real>, x: &mut Array2<Real>) -> Result<()> {
    let n = u.nrows();
    if u.ncols() != n || x.dim() != (n, n) || !x.is_standard_layout() {
        return Err(Error::InvalidInput(
            "trtri: matrices must be square and row-major".to_string(),
        ));
    }
    backend::invert_upper_into(u, x)?;
    zero_strict_lower(x);
    Ok(())
}

/// `S = Uᵀ U` in place (as [`cholesky_upper_in_place`]) and `x = U⁻¹`.
pub(crate) fn factor_and_invert_upper(matrix: &mut Array2<Real>, x: &mut Array2<Real>) -> Result<()> {
    let n = matrix.nrows();
    if matrix.ncols() != n
        || !matrix.is_standard_layout()
        || x.dim() != (n, n)
        || !x.is_standard_layout()
    {
        return Err(Error::InvalidInput(
            "potrf/trtri: matrices must be square and row-major".to_string(),
        ));
    }
    backend::factor_and_invert_upper(matrix.view_mut(), x.view_mut())?;
    zero_strict_lower(matrix);
    zero_strict_lower(x);
    Ok(())
}

/// `b ← b L⁻ᵀ` with `gram = L Lᵀ`, read from the lower triangle of the
/// row-major `gram` (overwritten with factors): `b`'s columns become
/// orthonormal when `gram = bᵀ b`. `scratch` is resized as needed.
pub(crate) fn orthonormalize_right(
    gram: &mut Array2<Real>,
    b: ArrayViewMut2<'_, Real>,
    scratch: &mut Array2<Real>,
) -> Result<()> {
    let k = gram.nrows();
    if gram.ncols() != k || b.ncols() != k || !gram.is_standard_layout() {
        return Err(Error::InvalidInput(
            "orthonormalize: Gram matrix must be square, row-major and match b".to_string(),
        ));
    }
    backend::orthonormalize_right(gram, b, scratch)
}

fn zero_strict_lower(matrix: &mut Array2<Real>) {
    for (row, mut values) in matrix.rows_mut().into_iter().enumerate() {
        values
            .iter_mut()
            .take(row)
            .for_each(|value| *value = 0.0);
    }
}

mod backend {
    //! Recursive Cholesky factor and inverse on GEMMs. Splitting
    //! `S = [[S11, S12], [., S22]]` gives `U11, X11` recursively,
    //! `U12 = X11ᵀ S12`, `U22, X22` from `S22 - U12ᵀ U12`, and
    //! `X12 = -X11 U12 X22`. The triangular products and the symmetric
    //! update recurse the same way, so the work is `2/3 n^3`, as for separate
    //! triangular kernels. Each product splits its free dimension once over
    //! `TB_THREADS` workers, which then recurse serially: one wakeup per
    //! product instead of a parallel region per GEMM. faer's threaded Cholesky
    //! and inverse collapsed on a loaded 64-core host (n = 2772, 16 threads:
    //! 1.3-1.8 s against 0.56 s on one). On an M4 Max this version matches
    //! faer's Cholesky plus inverse at 1, 4 and 16 threads (n = 2772: 280,
    //! 92 and 57-78 ms against 270, 90 and 60-73 ms).

    use crate::blas_backend::dgemm;
    use crate::lapack::factor_lower;
    use crate::parallel::{parallel_for, thread_count};
    use crate::{Error, Real, Result};
    use ndarray::{s, Array2, ArrayView2, ArrayViewMut2, Axis};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    /// Order at which the factorization switches to faer's serial kernels.
    const LEAF: usize = 128;
    /// Triangle order at which triangular products become dense GEMMs.
    const TRI_LEAF: usize = 128;
    /// Multiply-adds each worker of a triangular product must be given.
    const MIN_WORK_PER_THREAD: usize = 4_000_000;

    pub(super) fn factor_and_invert_upper(
        a: ArrayViewMut2<'_, Real>,
        x: ArrayViewMut2<'_, Real>,
    ) -> Result<()> {
        factor_and_invert(a, x)
    }

    /// The row-major lower triangle of `gram` is the upper triangle of its
    /// transposed view: `gram = Uᵀ U` there with `U = Lᵀ`, and
    /// `b L⁻ᵀ = b U⁻¹`.
    pub(super) fn orthonormalize_right(
        gram: &mut Array2<Real>,
        b: ArrayViewMut2<'_, Real>,
        scratch: &mut Array2<Real>,
    ) -> Result<()> {
        let k = gram.nrows();
        if scratch.dim() != (k, k) {
            *scratch = Array2::zeros((k, k));
        }
        factor_and_invert(gram.view_mut().reversed_axes(), scratch.view_mut())?;
        trmm_right_upper(b, scratch.view())
    }

    /// Upper triangle of `s` ← `U`, `x ← U⁻¹` with a zero strict lower
    /// triangle. The strict lower triangle of `s` is left undefined.
    pub(super) fn factor_and_invert(
        mut s: ArrayViewMut2<'_, Real>,
        mut x: ArrayViewMut2<'_, Real>,
    ) -> Result<()> {
        let n = s.nrows();
        if n <= LEAF {
            cholesky_upper(s.view_mut())?;
            invert_upper_view(s.view(), x, faer::Par::Seq);
            return Ok(());
        }
        let n1 = n / 2;
        let (s_top, s_bottom) = s.view_mut().split_at(Axis(0), n1);
        let (s11, mut s12) = s_top.split_at(Axis(1), n1);
        let (_, mut s22) = s_bottom.split_at(Axis(1), n1);
        let (x_top, x_bottom) = x.view_mut().split_at(Axis(0), n1);
        let (mut x11, mut x12) = x_top.split_at(Axis(1), n1);
        let (mut x21, mut x22) = x_bottom.split_at(Axis(1), n1);
        factor_and_invert(s11, x11.view_mut())?;
        trmm_left_upper_transposed(x11.view(), s12.view_mut())?;
        syrk_upper_sub(s12.view(), s22.view_mut())?;
        factor_and_invert(s22, x22.view_mut())?;
        x12.assign(&s12);
        trmm_right_upper(x12.view_mut(), x22.view())?;
        trmm_left_upper(x11.view(), x12.view_mut())?;
        x12.mapv_inplace(|value| -value);
        x21.fill(0.0);
        Ok(())
    }

    /// Workers for a triangular product of order `m` on `k` free vectors.
    fn product_workers(m: usize, k: usize) -> usize {
        let work = m.saturating_mul(m).saturating_mul(k) / 2;
        thread_count(k, work, MIN_WORK_PER_THREAD).max(1)
    }

    /// `b ← tᵀ b` for the upper triangular `t` (zero below its diagonal).
    fn trmm_left_upper_transposed(t: ArrayView2<'_, Real>, b: ArrayViewMut2<'_, Real>) -> Result<()> {
        let k = b.ncols();
        let chunk = k.div_ceil(product_workers(t.nrows(), k));
        chunked(b, Axis(1), chunk, |b| left_transposed_serial(t, b))
    }

    fn left_transposed_serial(t: ArrayView2<'_, Real>, mut b: ArrayViewMut2<'_, Real>) -> Result<()> {
        let m = t.nrows();
        if m <= TRI_LEAF {
            return dense_left(t.t(), b);
        }
        let m1 = m / 2;
        let (p, q, r) = (t.slice(s![..m1, ..m1]), t.slice(s![..m1, m1..]), t.slice(s![m1.., m1..]));
        let (top, mut bottom) = b.view_mut().split_at(Axis(0), m1);
        left_transposed_serial(r, bottom.view_mut())?;
        dgemm(1.0, q.t(), top.view(), 1.0, bottom)?;
        left_transposed_serial(p, top)
    }

    /// `b ← t b` for the upper triangular `t` (zero below its diagonal).
    fn trmm_left_upper(t: ArrayView2<'_, Real>, b: ArrayViewMut2<'_, Real>) -> Result<()> {
        let k = b.ncols();
        let chunk = k.div_ceil(product_workers(t.nrows(), k));
        chunked(b, Axis(1), chunk, |b| left_serial(t, b))
    }

    fn left_serial(t: ArrayView2<'_, Real>, mut b: ArrayViewMut2<'_, Real>) -> Result<()> {
        let m = t.nrows();
        if m <= TRI_LEAF {
            return dense_left(t, b);
        }
        let m1 = m / 2;
        let (p, q, r) = (t.slice(s![..m1, ..m1]), t.slice(s![..m1, m1..]), t.slice(s![m1.., m1..]));
        let (mut top, bottom) = b.view_mut().split_at(Axis(0), m1);
        left_serial(p, top.view_mut())?;
        dgemm(1.0, q, bottom.view(), 1.0, top)?;
        left_serial(r, bottom)
    }

    /// `b ← b t` for the upper triangular `t` (zero below its diagonal).
    fn trmm_right_upper(b: ArrayViewMut2<'_, Real>, t: ArrayView2<'_, Real>) -> Result<()> {
        let k = b.nrows();
        let chunk = k.div_ceil(product_workers(t.nrows(), k));
        chunked(b, Axis(0), chunk, |b| right_serial(b, t))
    }

    fn right_serial(mut b: ArrayViewMut2<'_, Real>, t: ArrayView2<'_, Real>) -> Result<()> {
        let m = t.nrows();
        if m <= TRI_LEAF {
            let copy = b.to_owned();
            return dgemm(1.0, copy.view(), t, 0.0, b);
        }
        let m1 = m / 2;
        let (p, q, r) = (t.slice(s![..m1, ..m1]), t.slice(s![..m1, m1..]), t.slice(s![m1.., m1..]));
        let (left, mut right) = b.view_mut().split_at(Axis(1), m1);
        right_serial(right.view_mut(), r)?;
        dgemm(1.0, left.view(), q, 1.0, right)?;
        right_serial(left, p)
    }

    /// `b ← t b` for a small dense `t`.
    fn dense_left(t: ArrayView2<'_, Real>, b: ArrayViewMut2<'_, Real>) -> Result<()> {
        let copy = b.to_owned();
        dgemm(1.0, t, copy.view(), 0.0, b)
    }

    /// Upper triangle of `c` ← `c - aᵀ a`, split over workers into column
    /// blocks of equal triangle area: block `[j0, j1)` takes the rectangle
    /// above `j0` and recurses on its diagonal block.
    fn syrk_upper_sub(a: ArrayView2<'_, Real>, c: ArrayViewMut2<'_, Real>) -> Result<()> {
        let m = c.nrows();
        let workers = product_workers(m, a.nrows());
        if workers == 1 {
            return syrk_serial(a, c);
        }
        let bounds: Vec<usize> = (0..=workers)
            .map(|p| ((m as f64) * (p as f64 / workers as f64).sqrt()).round() as usize)
            .collect();
        let mut blocks = Vec::with_capacity(workers);
        let mut rest = c;
        for p in 0..workers {
            let (block, tail) = rest.split_at(Axis(1), bounds[p + 1] - bounds[p]);
            blocks.push(Mutex::new(block));
            rest = tail;
        }
        let failed = AtomicBool::new(false);
        parallel_for(workers, |p| {
            let (j0, j1) = (bounds[p], bounds[p + 1]);
            let mut block = blocks[p].lock().expect("column block lock");
            let (above, diagonal) = block.view_mut().split_at(Axis(0), j0);
            let (diagonal, _) = diagonal.split_at(Axis(0), j1 - j0);
            let right = a.slice(s![.., j0..j1]);
            let done = dgemm(-1.0, a.slice(s![.., ..j0]).t(), right, 1.0, above)
                .and_then(|()| syrk_serial(right, diagonal));
            if done.is_err() {
                failed.store(true, Ordering::Relaxed);
            }
        });
        if failed.into_inner() {
            return Err(Error::Numerical("symmetric update: GEMM failed".to_string()));
        }
        Ok(())
    }

    /// Diagonal leaf blocks are updated whole.
    fn syrk_serial(a: ArrayView2<'_, Real>, c: ArrayViewMut2<'_, Real>) -> Result<()> {
        let m = c.nrows();
        if m <= TRI_LEAF {
            return dgemm(-1.0, a.t(), a, 1.0, c);
        }
        let m1 = m / 2;
        let (c_top, c_bottom) = c.split_at(Axis(0), m1);
        let (c11, c12) = c_top.split_at(Axis(1), m1);
        let (_, c22) = c_bottom.split_at(Axis(1), m1);
        let (left, right) = (a.slice(s![.., ..m1]), a.slice(s![.., m1..]));
        syrk_serial(left, c11)?;
        dgemm(-1.0, left.t(), right, 1.0, c12)?;
        syrk_serial(right, c22)
    }

    /// Run `work` on chunks of `b` along `axis`, one `TB_THREADS` worker per
    /// chunk.
    fn chunked<F>(mut b: ArrayViewMut2<'_, Real>, axis: Axis, chunk: usize, work: F) -> Result<()>
    where
        F: Fn(ArrayViewMut2<'_, Real>) -> Result<()> + Sync,
    {
        if chunk == 0 {
            return Ok(());
        }
        if b.len_of(axis) <= chunk {
            return work(b);
        }
        let chunks: Vec<Mutex<ArrayViewMut2<'_, Real>>> =
            b.axis_chunks_iter_mut(axis, chunk).map(Mutex::new).collect();
        let failed = AtomicBool::new(false);
        parallel_for(chunks.len(), |index| {
            let mut chunk = chunks[index].lock().expect("chunk lock");
            if work(chunk.view_mut()).is_err() {
                failed.store(true, Ordering::Relaxed);
            }
        });
        if failed.into_inner() {
            return Err(Error::Numerical("triangular product: GEMM failed".to_string()));
        }
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn recursive_factor_and_inverse_match_the_triangular_kernels() -> Result<()> {
        let n = 517;
        let s = Array2::from_shape_fn((n, n), |(i, j)| 0.7_f64.powi(i.abs_diff(j) as i32));
        let (mut u, mut x) = (s.clone(), Array2::zeros((n, n)));
        factor_and_invert(u.view_mut(), x.view_mut())?;
        let (mut u_ref, mut x_ref) = (s.clone(), Array2::zeros((n, n)));
        cholesky_upper(u_ref.view_mut())?;
        invert_upper_view(u_ref.view(), x_ref.view_mut(), faer::Par::Seq);
        for i in 0..n {
            for j in i..n {
                assert!((u[[i, j]] - u_ref[[i, j]]).abs() < 1e-12, "U({i},{j})");
                assert!((x[[i, j]] - x_ref[[i, j]]).abs() < 1e-10, "X({i},{j})");
            }
            for j in 0..i {
                assert_eq!(x[[i, j]], 0.0);
            }
        }
        Ok(())
    }

    /// `x = u⁻¹` for the upper triangle of `u`; faer reads only that triangle.
    fn invert_upper_view(u: ArrayView2<'_, Real>, mut x: ArrayViewMut2<'_, Real>, par: faer::Par) {
        let n = u.nrows();
        x.fill(0.0);
        let (us, xs) = (u.strides().to_vec(), x.strides().to_vec());
        // SAFETY: the views supply valid extents and strides; `x` is distinct
        // from `u` and uniquely borrowed.
        unsafe {
            faer::linalg::triangular_inverse::invert_upper_triangular(
                faer::MatMut::from_raw_parts_mut(x.as_mut_ptr(), n, n, xs[0], xs[1]),
                faer::MatRef::from_raw_parts(u.as_ptr(), n, n, us[0], us[1]),
                par,
            );
        }
    }

    /// The transposed view's lower triangle is this matrix's upper one.
    pub(super) fn cholesky_upper(a: ArrayViewMut2<'_, Real>) -> Result<()> {
        factor_lower(a.reversed_axes()).map_err(|error| match error {
            Error::Numerical(detail) => {
                Error::Numerical(format!("potrf: overlap matrix is not SPD ({detail})"))
            }
            other => other,
        })
    }

    #[cfg(test)]
    pub(super) fn invert_upper_into(u: ArrayView2<'_, Real>, x: &mut Array2<Real>) -> Result<()> {
        let n = u.nrows();
        let par = crate::lapack::faer_par(n, n.saturating_mul(n).saturating_mul(n) / 3);
        invert_upper_view(u, x.view_mut(), par);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factor_and_inverse_reproduce_the_overlap() -> Result<()> {
        let n = 37;
        let mut s = Array2::from_shape_fn((n, n), |(i, j)| {
            let d = i.abs_diff(j) as Real;
            if i == j { 1.0 } else { 0.3 / (1.0 + d * d) }
        });
        let original = s.clone();
        cholesky_upper_in_place(&mut s)?;
        assert!((0..n).all(|i| (0..i).all(|j| s[[i, j]] == 0.0)));
        let rebuilt = s.t().dot(&s);
        let error = (&rebuilt - &original).iter().fold(0.0 as Real, |m, v| m.max(v.abs()));
        assert!(error < 1e-14, "max |UᵀU - S| = {error:e}");

        let mut x = Array2::zeros((n, n));
        invert_upper_into(s.view(), &mut x)?;
        let identity = s.dot(&x);
        let error = (&identity - &Array2::<Real>::eye(n))
            .iter()
            .fold(0.0 as Real, |m, v| m.max(v.abs()));
        assert!(error < 1e-13, "max |U X - I| = {error:e}");

        let mut indefinite = original.clone();
        indefinite[[5, 5]] = -1.0;
        assert!(cholesky_upper_in_place(&mut indefinite).is_err());
        Ok(())
    }

    #[test]
    fn orthonormalize_right_orthonormalizes_a_column_block() -> Result<()> {
        let (n, k) = (420, 301);
        let mut wide = Array2::from_shape_fn((n, k + 50), |(i, j)| {
            ((i * 37 + j * 101) % 89) as Real / 89.0 - 0.5 + if i == j { 2.0 } else { 0.0 }
        });
        let mut block = wide.slice_mut(ndarray::s![.., 7..7 + k]);
        // Lower triangle only: the upper one is garbage the solver must ignore.
        let mut gram = block.t().dot(&block);
        for i in 0..k {
            for j in i + 1..k {
                gram[[i, j]] = Real::NAN;
            }
        }
        let mut scratch = Array2::zeros((0, 0));
        orthonormalize_right(&mut gram, block.view_mut(), &mut scratch)?;
        let identity = block.t().dot(&block);
        let error = (&identity - &Array2::<Real>::eye(k))
            .iter()
            .fold(0.0 as Real, |m, v| m.max(v.abs()));
        assert!(error < 1e-12, "max |BᵀB - I| = {error:e}");
        let untouched = wide.slice(ndarray::s![.., ..7]);
        assert!(untouched.iter().all(|v| v.abs() < 3.0));
        Ok(())
    }
}

#[cfg(test)]
mod timing_tests {
    use super::*;
    use crate::timing::Timer;

    #[test]
    #[ignore = "timing harness"]
    fn factor_timing() -> Result<()> {
        let n: usize = std::env::var("FACTOR_TIMING_N").ok().and_then(|v| v.parse().ok()).unwrap_or(2772);
        let overlap = Array2::from_shape_fn((n, n), |(i, j)| 0.6_f64.powi(i.abs_diff(j) as i32));
        let mut x = Array2::zeros((n, n));
        for _ in 0..3 {
            let mut u = overlap.clone();
            let started = Timer::start();
            cholesky_upper_in_place(&mut u)?;
            let chol = started.elapsed_ms();
            let started = Timer::start();
            invert_upper_into(u.view(), &mut x)?;
            let inverse = started.elapsed_ms();
            let recursive = {
                let mut u = overlap.clone();
                let started = Timer::start();
                backend::factor_and_invert(u.view_mut(), x.view_mut())?;
                started.elapsed_ms()
            };
            eprintln!(
                "FACTOR n={n} cholesky_ms={chol:.1} inverse_ms={inverse:.1} recursive_gemm_ms={recursive:.1}"
            );
        }
        Ok(())
    }
}
