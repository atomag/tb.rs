//! Blocked reduction of a symmetric matrix to tridiagonal form and the
//! blocked back-transformation of its eigenvectors.
//!
//! The matrix is the lower triangle of a column-major `n x n` buffer (the
//! upper triangle of the row-major array the eigensolver receives). The
//! blocked prefix uses `dlatrd` panels. Each symmetric matrix-vector product
//! reads the trailing triangle in fixed column chunks of equal area, one
//! per worker. Each panel applies one rank-`2 NB` update to that triangle.
//! The final block uses `dsytd2` with an immediate rank-2 update per reflector.
//!
//! The reflectors are stored as LAPACK stores them: `v_j` has a unit at row
//! `j + 1` and `A(j + 2.., j)` below it. `apply_q` forms `Q Z` with
//! `dlarft`/`dlarfb` blocks of `BACK_NB` reflectors.

use super::dlarfg::dlarfg;
use crate::blas_backend::dgemm;
use crate::parallel::{parallel_for, thread_count};
use crate::{Real, Result};
use faer::linalg::matmul::triangular::{matmul, BlockStructure};
use faer::Accum;
use ndarray::{ArrayView2, ArrayViewMut2, ShapeBuilder};

/// Panel width of the reduction.
const NB: usize = 32;
/// Maximum order of the unblocked reduction.
const NX: usize = 128;
/// Reflectors per block of the back-transformation.
const BACK_NB: usize = 128;
const VENDOR_BLAS: bool = cfg!(any(
    feature = "system-openblas",
    all(target_os = "macos", not(feature = "portable-math"))
));
/// Trailing-triangle elements per worker of the symmetric product. A chunk
/// of this size streams in about 10 us, the cost of waking a worker.
const SYMV_MIN_WORK_PER_THREAD: usize = 256 * 1024;
/// Back-transformation flops per worker; each takes a column chunk of `Z`.
const BACK_MIN_WORK_PER_THREAD: usize = 16_000_000;

pub(crate) struct Tridiagonalizer {
    tau: Vec<Real>,
    /// Panel `W`, `m x NB` column-major.
    w: Vec<Real>,
    /// `[V2 W2 V2]` for the trailing update, `m2 x 3 NB` column-major.
    u: Vec<Real>,
    /// One symmetric-product accumulator of length `n` per extra worker,
    /// and each worker's partial panel dot products.
    acc: Vec<Real>,
    dots: Vec<Real>,
    /// Only vendor GEMM needs an explicit unit lower triangle for each block.
    v: Vec<Real>,
    /// Upper triangular factors for `apply_q`.
    t: Vec<Real>,
    gram: Vec<Real>,
    /// Per-worker `Vᵀ Z` and `T Vᵀ Z`.
    vz: Vec<Real>,
}

/// Raw output pointer shared with the symmetric-product workers; each
/// writes a disjoint range.
#[derive(Clone, Copy)]
struct SharedMut(*mut Real);
// SAFETY: every worker dereferences a distinct, in-bounds range.
unsafe impl Send for SharedMut {}
unsafe impl Sync for SharedMut {}

impl SharedMut {
    fn ptr(self) -> *mut Real {
        self.0
    }
}

impl Tridiagonalizer {
    pub(crate) fn new() -> Self {
        Self {
            tau: Vec::new(),
            w: Vec::new(),
            u: Vec::new(),
            acc: Vec::new(),
            dots: Vec::new(),
            v: Vec::new(),
            t: Vec::new(),
            gram: Vec::new(),
            vz: Vec::new(),
        }
    }

    /// Reduce the lower triangle of the column-major `a` (`n x n`) to the
    /// tridiagonal `d`, `e`; the reflectors stay below the subdiagonal.
    pub(crate) fn reduce(&mut self, a: &mut [Real], n: usize, d: &mut Vec<Real>, e: &mut Vec<Real>) {
        assert_eq!(a.len(), n * n, "tridiagonal reduction: buffer is not n x n");
        d.clear();
        d.resize(n, 0.0);
        e.clear();
        e.resize(n.saturating_sub(1), 0.0);
        self.tau.clear();
        self.tau.resize(n.saturating_sub(1), 0.0);
        if n == 0 {
            return;
        }
        let mut o = 0;
        while o + NX < n {
            self.panel(a, n, o, e);
            self.trailing_update(a, n, o);
            o += NB;
        }
        // The final block needs only one update vector. The diagonal
        // remains in A until all reflectors have been applied.
        for g in o..n - 1 {
            let c0 = g + 1;
            let (left, right) = a.split_at_mut(c0 * n);
            let v = &mut left[g * n + c0..];
            let tau = make_reflector(v, &mut e[g]);
            self.tau[g] = tau;
            if tau == 0.0 {
                continue;
            }
            let w = &mut d[c0..];
            w.fill(0.0);
            symv_columns(right, n, c0, 0, v.len(), v, w);
            finish_w(tau, v, w);
            for (j, column) in right.chunks_exact_mut(n).enumerate() {
                update_column(&mut column[c0 + j..], &v[j..], &w[j..]);
            }
        }
        for j in 0..n {
            d[j] = a[j * n + j];
            if j + 1 < n {
                a[j * n + j + 1] = e[j];
            }
        }
    }

    /// `dlatrd`: reduce columns `o..o + NB` of the trailing block `[o, n)`
    /// and leave `W` such that the block's update is `V Wᵀ + W Vᵀ`.
    fn panel(&mut self, a: &mut [Real], n: usize, o: usize, e: &mut [Real]) {
        let m = n - o;
        self.w.clear();
        self.w.resize(m * NB, 0.0);
        let w = &mut self.w;
        for i in 0..NB {
            let g = o + i;
            if i > 0 {
                // A(g.., g) -= V(g.., ..i) W(i, ..i)ᵀ + W(i.., ..i) V(g, ..i)ᵀ
                let (left, right) = a.split_at_mut(g * n);
                let column = &mut right[g..n];
                for j in 0..i {
                    let v_col = &left[(o + j) * n + g..(o + j) * n + n];
                    let w_col = &w[j * m + i..(j + 1) * m];
                    update_column(column, v_col, w_col);
                }
            }
            let (left, right) = a.split_at_mut((g + 1) * n);
            let tau = make_reflector(&mut left[g * n + g + 1..], &mut e[g]);
            self.tau[g] = tau;
            let left = &*left;
            let v = &left[g * n + g + 1..(g + 1) * n];
            let (w_done, w_rest) = w.split_at_mut(i * m);
            let y = &mut w_rest[i + 1..m];
            // t = [Wᵀ v, Vᵀ v] over the panel's earlier columns, computed
            // alongside the symmetric product.
            let mut t = [0.0 as Real; 2 * NB];
            let panel = PanelColumns {
                w: w_done,
                w_start: i + 1,
                ldw: m,
                v: left,
                v_start: o * n + g + 1,
                ldv: n,
                count: i,
            };
            symv_lower(right, n, g + 1, v, y, &panel, &mut t[..2 * i], &mut self.acc, &mut self.dots);
            // y -= V (Wᵀ v) + W (Vᵀ v).
            for j in 0..i {
                axpy(-t[j], &left[(o + j) * n + g + 1..(o + j) * n + n], y);
                axpy(-t[i + j], &w_done[j * m + i + 1..(j + 1) * m], y);
            }
            finish_w(tau, v, y);
        }
    }

    /// `A(o+NB.., o+NB..) -= V2 W2ᵀ + W2 V2ᵀ`, lower triangle, as one
    /// triangular product of `[V2 W2]` and `[W2 V2]ᵀ`.
    fn trailing_update(&mut self, a: &mut [Real], n: usize, o: usize) {
        let m = n - o;
        let m2 = m - NB;
        let start = o + NB;
        self.u.clear();
        self.u.resize(m2 * 3 * NB, 0.0);
        for j in 0..NB {
            let v_col = &a[(o + j) * n + start..(o + j) * n + n];
            self.u[j * m2..(j + 1) * m2].copy_from_slice(v_col);
            self.u[(2 * NB + j) * m2..(2 * NB + j + 1) * m2].copy_from_slice(v_col);
            self.u[(NB + j) * m2..(NB + j + 1) * m2].copy_from_slice(&self.w[j * m + NB..(j + 1) * m]);
        }
        #[cfg(any(
            feature = "system-openblas",
            all(
                target_os = "macos",
                not(feature = "portable-math"),
                not(feature = "system-openblas")
            )
        ))]
        {
            // Vendor BLAS: `A22 -= V2 W2ᵀ + W2 V2ᵀ` is one `dsyr2k` on the
            // lower triangle, half the work of the general product.
            // SAFETY: `self.u` holds V2 in its first NB columns and W2 in the
            // next NB (leading dimension m2 >= m2); the destination is the
            // in-bounds trailing block of `a` (column stride n) and does not
            // overlap `self.u`.
            let done = unsafe {
                crate::blas_backend::dsyr2k_lower_col_major(
                    m2,
                    NB,
                    -1.0,
                    self.u.as_ptr(),
                    m2,
                    self.u.as_ptr().add(NB * m2),
                    m2,
                    a.as_mut_ptr().add(start * n + start),
                    n,
                )
            };
            if done.is_ok() {
                return;
            }
        }
        let par = super::faer_par(m2, m2.saturating_mul(m2).saturating_mul(2 * NB));
        // SAFETY: the destination is the in-bounds trailing block of `a`
        // (column stride n); the operands live in `self.u`.
        unsafe {
            let dst = faer::MatMut::from_raw_parts_mut(
                a.as_mut_ptr().add(start * n + start),
                m2,
                m2,
                1,
                n as isize,
            );
            let lhs = faer::MatRef::from_raw_parts(self.u.as_ptr(), m2, 2 * NB, 1, m2 as isize);
            let rhs = faer::MatRef::from_raw_parts(
                self.u.as_ptr().add(NB * m2),
                m2,
                2 * NB,
                1,
                m2 as isize,
            );
            faer::linalg::matmul::triangular::matmul(
                dst,
                faer::linalg::matmul::triangular::BlockStructure::TriangularLower,
                faer::Accum::Add,
                lhs,
                faer::linalg::matmul::triangular::BlockStructure::Rectangular,
                rhs.transpose(),
                faer::linalg::matmul::triangular::BlockStructure::Rectangular,
                -1.0,
                par,
            );
        }
    }

    /// `z ← Q z` for the `n x k` row-major `z` (row stride `ldz`), with
    /// `Q = H_0 H_1 ... H_{n-2}` from the last `reduce` of `a`. Each block of
    /// `BACK_NB` reflectors is `I - V T Vᵀ`. `V` has a unit lower
    /// triangle on top of a rectangle read in place from `a`. Columns of `z`
    /// are independent, so each worker applies every block to its own
    /// column chunk with serial GEMMs.
    pub(crate) fn apply_q(&mut self, a: &[Real], n: usize, z: &mut [Real], k: usize, ldz: usize) -> Result<()> {
        use BlockStructure::{
            Rectangular, StrictTriangularUpper, TriangularUpper, UnitTriangularLower, UnitTriangularUpper,
        };

        if n < 2 || k == 0 {
            return Ok(());
        }
        assert!(z.len() >= (n - 1) * ldz + k, "apply_q: z is too short");
        let reflectors = n - 1;
        let blocks = reflectors.div_ceil(BACK_NB);
        let square = BACK_NB * BACK_NB;
        if VENDOR_BLAS {
            self.v.clear();
            self.v.resize(blocks * square, 0.0);
            for block in 0..blocks {
                let j0 = block * BACK_NB;
                let kb = BACK_NB.min(reflectors - j0);
                let top = &mut self.v[block * square..block * square + kb * kb];
                for jj in 0..kb {
                    let column = &mut top[jj * kb..(jj + 1) * kb];
                    column[jj] = 1.0;
                    let j = j0 + jj;
                    column[jj + 1..].copy_from_slice(&a[j * n + j + 2..j * n + j0 + kb + 1]);
                }
            }
        }
        let tops = &self.v;
        let top_rows = |j0: usize, kb: usize| {
            // The block diagonal holds e in a. Only the strict lower triangle belongs to V.
            let (data, stride) = if VENDOR_BLAS {
                (&tops[j0 * BACK_NB..], kb)
            } else {
                (&a[j0 * n + j0 + 1..], n)
            };
            ArrayView2::from_shape((kb, kb).strides((1, stride)), &data[..(kb - 1) * stride + kb])
                .expect("reflector block lies inside its storage")
        };
        self.t.clear();
        self.t.resize(blocks * square, 0.0);
        self.gram.clear();
        self.gram.resize(square, 0.0);
        for block in 0..blocks {
            let (j0, kb) = (block * BACK_NB, BACK_NB.min(reflectors - block * BACK_NB));
            let top = top_rows(j0, kb);
            let mut gram = ArrayViewMut2::from_shape((kb, kb), &mut self.gram[..kb * kb]).expect("sized above");
            block_product(
                (gram.view_mut(), StrictTriangularUpper), Accum::Replace,
                (top.t(), UnitTriangularUpper), (top, UnitTriangularLower), 1.0,
            )?;
            if let Some(bottom) = bottom_rows(a, n, j0, kb) {
                block_product(
                    (gram.view_mut(), StrictTriangularUpper), Accum::Add,
                    (bottom.t(), Rectangular), (bottom, Rectangular), 1.0,
                )?;
            }
            // dlarft (forward, columnwise): T(..j, j) = -tau_j T(..j, ..j) G(..j, j).
            let t = &mut self.t[block * square..block * square + kb * kb];
            for jj in 0..kb {
                let tau = self.tau[j0 + jj];
                for r in 0..jj {
                    let mut sum = 0.0;
                    for c in r..jj {
                        sum += t[r * kb + c] * gram[[c, jj]];
                    }
                    t[r * kb + jj] = -tau * sum;
                }
                t[jj * kb + jj] = tau;
            }
        }

        let workers = thread_count(k, 2 * n * n * k, BACK_MIN_WORK_PER_THREAD);
        let chunk = k.div_ceil(workers);
        let scratch_len = 2 * BACK_NB * chunk;
        self.vz.clear();
        self.vz.resize(workers * scratch_len, 0.0);
        let z_ptr = SharedMut(z.as_mut_ptr());
        let scratch_ptr = SharedMut(self.vz.as_mut_ptr());
        let factors = &self.t;
        let failed = std::sync::atomic::AtomicBool::new(false);
        parallel_for(workers, |p| {
            let (c0, c1) = ((p * chunk).min(k), ((p + 1) * chunk).min(k));
            let kc = c1 - c0;
            if kc == 0 {
                return;
            }
            // SAFETY: worker p owns columns c0..c1 of z and its scratch slot.
            let scratch = unsafe {
                std::slice::from_raw_parts_mut(scratch_ptr.ptr().add(p * scratch_len), scratch_len)
            };
            let (vz, tvz) = scratch.split_at_mut(BACK_NB * chunk);
            for block in (0..blocks).rev() {
                let (j0, kb) = (block * BACK_NB, BACK_NB.min(reflectors - block * BACK_NB));
                let top = top_rows(j0, kb);
                let t = ArrayView2::from_shape((kb, kb), &factors[block * square..block * square + kb * kb])
                    .expect("sized above");
                let bottom = bottom_rows(a, n, j0, kb);
                // SAFETY: rows j0+1.. of columns c0..c1, inside z and owned by
                // this worker.
                let (mut z_top, z_bottom) = unsafe {
                    let base = z_ptr.ptr().add((j0 + 1) * ldz + c0);
                    let z_top = ArrayViewMut2::from_shape_ptr((kb, kc).strides((ldz, 1)), base);
                    let below = n - j0 - 1 - kb;
                    let z_bottom = (below > 0).then(|| {
                        ArrayViewMut2::from_shape_ptr((below, kc).strides((ldz, 1)), base.add(kb * ldz))
                    });
                    (z_top, z_bottom)
                };
                let mut vz = ArrayViewMut2::from_shape((kb, kc), &mut vz[..kb * kc]).expect("sized above");
                let mut tvz = ArrayViewMut2::from_shape((kb, kc), &mut tvz[..kb * kc]).expect("sized above");
                let result = (|| -> Result<()> {
                    block_product(
                        (vz.view_mut(), Rectangular), Accum::Replace,
                        (top.t(), UnitTriangularUpper), (z_top.view(), Rectangular), 1.0,
                    )?;
                    if let (Some(bottom), Some(z_bottom)) = (bottom, z_bottom.as_ref()) {
                        dgemm(1.0, bottom.t(), z_bottom.view(), 1.0, vz.view_mut())?;
                    }
                    block_product(
                        (tvz.view_mut(), Rectangular), Accum::Replace,
                        (t, TriangularUpper), (vz.view(), Rectangular), 1.0,
                    )?;
                    block_product(
                        (z_top.view_mut(), Rectangular), Accum::Add,
                        (top, UnitTriangularLower), (tvz.view(), Rectangular), -1.0,
                    )?;
                    if let (Some(bottom), Some(mut z_bottom)) = (bottom, z_bottom) {
                        dgemm(-1.0, bottom, tvz.view(), 1.0, z_bottom.view_mut())?;
                    }
                    Ok(())
                })();
                if result.is_err() {
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
            }
        });
        if failed.into_inner() {
            return Err(crate::Error::Numerical("apply_q: GEMM failed".to_string()));
        }
        Ok(())
    }
}

/// Save the subdiagonal in `e` until the reduction restores it in `a`.
fn make_reflector(v: &mut [Real], e: &mut Real) -> Real {
    let len = v.len();
    let (alpha, x) = v.split_first_mut().expect("reflector has a head");
    let tau = dlarfg(len, alpha, x, 1);
    *e = *alpha;
    *alpha = 1.0;
    tau
}

/// Form `w = y - (tau / 2) (vᵀ y) v` from `A v`, where `y = tau A v`.
fn finish_w(tau: Real, v: &[Real], w: &mut [Real]) {
    w.iter_mut().for_each(|value| *value *= tau);
    let alpha = -0.5 * tau * dot(w, v);
    axpy(alpha, v, w);
}

/// Subtract one column of `v wᵀ + w vᵀ`. All slices start at the diagonal row.
fn update_column(column: &mut [Real], v: &[Real], w: &[Real]) {
    let (vj, wj) = (v[0], w[0]);
    for ((out, vi), wi) in column.iter_mut().zip(v).zip(w) {
        *out -= vi * wj + wi * vj;
    }
}

/// Vendor GEMM uses explicit triangles. Faer reads only the specified parts.
fn block_product(
    (mut dst, output): (ArrayViewMut2<'_, Real>, BlockStructure),
    accum: Accum,
    (lhs, left): (ArrayView2<'_, Real>, BlockStructure),
    (rhs, right): (ArrayView2<'_, Real>, BlockStructure),
    alpha: Real,
) -> Result<()> {
    if VENDOR_BLAS {
        let beta = match accum {
            Accum::Replace => 0.0,
            Accum::Add => 1.0,
        };
        return dgemm(alpha, lhs, rhs, beta, dst);
    }
    fn input(view: ArrayView2<'_, Real>) -> faer::MatRef<'_, Real> {
        let (m, n) = view.dim();
        // SAFETY: The view validates the extent and both strides for its lifetime.
        unsafe { faer::MatRef::from_raw_parts(view.as_ptr(), m, n, view.strides()[0], view.strides()[1]) }
    }
    let (m, n) = dst.dim();
    let par = faer::Par::Seq;
    #[cfg(all(
        not(feature = "system-openblas"),
        any(not(target_os = "macos"), feature = "portable-math")
    ))]
    let par = if output == BlockStructure::StrictTriangularUpper {
        // Only Gram products run outside the column workers.
        crate::blas_backend::faer_triangular_dgemm_par(m, n, lhs.ncols())
    } else {
        par
    };
    let (rs, cs) = (dst.strides()[0], dst.strides()[1]);
    // SAFETY: The mutable view grants exclusive access to these strided elements.
    let dst = unsafe { faer::MatMut::from_raw_parts_mut(dst.as_mut_ptr(), m, n, rs, cs) };
    matmul(dst, output, accum, input(lhs), left, input(rhs), right, alpha, par);
    Ok(())
}

/// Rows `j0 + kb + 1..n` of reflector columns `j0..j0 + kb`, in place in the
/// column-major `a`; `None` when the block reaches the last row.
fn bottom_rows(a: &[Real], n: usize, j0: usize, kb: usize) -> Option<ArrayView2<'_, Real>> {
    let rows = n - j0 - kb - 1;
    (rows > 0).then(|| {
        let start = j0 * n + j0 + kb + 1;
        ArrayView2::from_shape((rows, kb).strides((1, n)), &a[start..start + (kb - 1) * n + rows])
            .expect("block lies inside a")
    })
}

/// Earlier panel columns `W(.., j)` and `V(.., j)`, `j < count`, over the
/// rows of the current trailing block: column `j` of `w` starts at
/// `w_start + j ldw`, of `v` at `v_start + j ldv`.
struct PanelColumns<'a> {
    w: &'a [Real],
    w_start: usize,
    ldw: usize,
    v: &'a [Real],
    v_start: usize,
    ldv: usize,
    count: usize,
}

impl PanelColumns<'_> {
    /// `t[j] += W(rows, j)ᵀ x(rows)`, `t[count + j] += V(rows, j)ᵀ x(rows)`.
    fn dots(&self, rows: std::ops::Range<usize>, x: &[Real], t: &mut [Real]) {
        let x = &x[rows.clone()];
        for j in 0..self.count {
            let w = self.w_start + j * self.ldw;
            let v = self.v_start + j * self.ldv;
            t[j] = dot(&self.w[w + rows.start..w + rows.end], x);
            t[self.count + j] = dot(&self.v[v + rows.start..v + rows.end], x);
        }
    }
}

/// `y = A x` for the trailing block `[c0, n)` of the lower triangle held in
/// `a`, whose column `c0` starts at `a[0]` (column stride `n`), and the panel
/// dot products `t` with the same `x`.
#[allow(clippy::too_many_arguments)]
fn symv_lower(
    a: &[Real],
    n: usize,
    c0: usize,
    x: &[Real],
    y: &mut [Real],
    panel: &PanelColumns<'_>,
    t: &mut [Real],
    acc: &mut Vec<Real>,
    dots: &mut Vec<Real>,
) {
    let m = n - c0;
    debug_assert_eq!(x.len(), m);
    debug_assert_eq!(y.len(), m);
    // Column c of the block starts at a[c * n + c0 + c] (its diagonal).
    let workers = thread_count(m, m * m / 2, SYMV_MIN_WORK_PER_THREAD);
    y.fill(0.0);
    if workers <= 1 {
        symv_columns(a, n, c0, 0, m, x, y);
        panel.dots(0..m, x, t);
        return;
    }
    // Chunk p covers columns [b_p, b_{p+1}) with equal triangle area, and
    // the same rows of the panel dot products.
    let bounds: Vec<usize> = (0..=workers)
        .map(|p| {
            let left = 1.0 - p as f64 / workers as f64;
            m - (m as f64 * left.sqrt()).round() as usize
        })
        .collect();
    acc.clear();
    acc.resize(workers * m, 0.0);
    let stride = t.len();
    dots.clear();
    dots.resize(workers * stride, 0.0);
    let y_ptr = SharedMut(y.as_mut_ptr());
    let acc_ptr = SharedMut(acc.as_mut_ptr());
    let dots_ptr = SharedMut(dots.as_mut_ptr());
    parallel_for(workers, |p| {
        let (lo, hi) = (bounds[p], bounds[p + 1]);
        if lo == hi {
            return;
        }
        // SAFETY: worker 0 owns y; worker p > 0 owns acc[p m .. p m + m - lo];
        // worker p owns dots[p stride .. (p + 1) stride].
        let (out, partial) = unsafe {
            let out = if p == 0 {
                std::slice::from_raw_parts_mut(y_ptr.ptr(), m)
            } else {
                std::slice::from_raw_parts_mut(acc_ptr.ptr().add(p * m), m - lo)
            };
            (out, std::slice::from_raw_parts_mut(dots_ptr.ptr().add(p * stride), stride))
        };
        symv_columns(a, n, c0, lo, hi, x, out);
        panel.dots(lo..hi, x, partial);
    });
    t.fill(0.0);
    for p in 0..workers {
        let lo = bounds[p];
        if lo == bounds[p + 1] {
            continue;
        }
        for (total, value) in t.iter_mut().zip(&dots[p * stride..(p + 1) * stride]) {
            *total += value;
        }
        if p > 0 {
            let part = &acc[p * m..p * m + m - lo];
            for (out, value) in y[lo..].iter_mut().zip(part) {
                *out += value;
            }
        }
    }
}

/// Columns `lo..hi` of the block product, accumulated into `out`, which
/// starts at row `lo`.
fn symv_columns(a: &[Real], n: usize, c0: usize, lo: usize, hi: usize, x: &[Real], out: &mut [Real]) {
    let m = n - c0;
    let column = |c: usize| &a[c * n + c0 + c..c * n + n];
    let mut c = lo;
    while c + 1 < hi {
        let (col0, col1) = (column(c), column(c + 1));
        let (x0, x1) = (x[c], x[c + 1]);
        let a10 = col0[1];
        let base = c - lo;
        out[base + 1] += a10 * x0;
        let (s0, s1) = dot2_axpy2(&col0[2..], &col1[1..], &x[c + 2..m], &mut out[base + 2..], x0, x1);
        out[base] += col0[0] * x0 + a10 * x1 + s0;
        out[base + 1] += col1[0] * x1 + s1;
        c += 2;
    }
    if c < hi {
        let col0 = column(c);
        let x0 = x[c];
        let base = c - lo;
        let mut sum = col0[0] * x0;
        for ((value, xr), out) in col0[1..].iter().zip(&x[c + 1..m]).zip(&mut out[base + 1..]) {
            sum += value * xr;
            *out += value * x0;
        }
        out[base] += sum;
    }
}

/// Two columns of the symmetric product over the same rows: their dot
/// products with `x` and `y += a0 x0 + a1 x1`. Fused multiply-adds where the
/// target has them (always on aarch64, detected at run time on x86-64).
#[inline]
fn dot2_axpy2(a0: &[Real], a1: &[Real], x: &[Real], y: &mut [Real], x0: Real, x1: Real) -> (Real, Real) {
    #[cfg(target_arch = "x86_64")]
    {
        if fma_available() {
            // SAFETY: the CPU supports AVX2 and FMA.
            return unsafe { dot2_axpy2_fma(a0, a1, x, y, x0, x1) };
        }
        dot2_axpy2_impl::<false>(a0, a1, x, y, x0, x1)
    }
    #[cfg(target_arch = "aarch64")]
    {
        dot2_axpy2_impl::<true>(a0, a1, x, y, x0, x1)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        dot2_axpy2_impl::<false>(a0, a1, x, y, x0, x1)
    }
}

#[cfg(target_arch = "x86_64")]
fn fma_available() -> bool {
    use std::sync::OnceLock;
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot2_axpy2_fma(a0: &[Real], a1: &[Real], x: &[Real], y: &mut [Real], x0: Real, x1: Real) -> (Real, Real) {
    dot2_axpy2_impl::<true>(a0, a1, x, y, x0, x1)
}

#[inline(always)]
fn fmadd<const FUSED: bool>(a: Real, b: Real, c: Real) -> Real {
    if FUSED { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
fn dot2_axpy2_impl<const FUSED: bool>(
    a0: &[Real],
    a1: &[Real],
    x: &[Real],
    y: &mut [Real],
    x0: Real,
    x1: Real,
) -> (Real, Real) {
    const LANES: usize = 8;
    let len = a0.len();
    let (a0, a1, x, y) = (&a0[..len], &a1[..len], &x[..len], &mut y[..len]);
    let (a0c, a0r) = a0.as_chunks::<LANES>();
    let (a1c, a1r) = a1.as_chunks::<LANES>();
    let (xc, xr) = x.as_chunks::<LANES>();
    let (yc, yr) = y.as_chunks_mut::<LANES>();
    let (mut s0, mut s1) = ([0.0 as Real; LANES], [0.0 as Real; LANES]);
    for (((a0, a1), x), y) in a0c.iter().zip(a1c).zip(xc).zip(yc) {
        for lane in 0..LANES {
            s0[lane] = fmadd::<FUSED>(a0[lane], x[lane], s0[lane]);
            s1[lane] = fmadd::<FUSED>(a1[lane], x[lane], s1[lane]);
            y[lane] = fmadd::<FUSED>(a1[lane], x1, fmadd::<FUSED>(a0[lane], x0, y[lane]));
        }
    }
    let reduce = |s: [Real; LANES]| {
        ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))
    };
    let (mut sum0, mut sum1) = (reduce(s0), reduce(s1));
    for (((a0, a1), x), y) in a0r.iter().zip(a1r).zip(xr).zip(yr) {
        sum0 += a0 * x;
        sum1 += a1 * x;
        *y += a0 * x0 + a1 * x1;
    }
    (sum0, sum1)
}

#[inline]
fn dot(a: &[Real], b: &[Real]) -> Real {
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b[..a.len()].as_chunks::<4>();
    let mut sums = [0.0 as Real; 4];
    for (a, b) in ac.iter().zip(bc) {
        for lane in 0..4 {
            sums[lane] += a[lane] * b[lane];
        }
    }
    let mut sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    for (a, b) in ar.iter().zip(br) {
        sum += a * b;
    }
    sum
}

#[inline]
fn axpy(alpha: Real, x: &[Real], y: &mut [Real]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += alpha * x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lapack::dsterf::dsterf;

    fn symmetric(n: usize) -> Vec<Real> {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut a = vec![0.0; n * n];
        for j in 0..n {
            for i in j..n {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let value = (state >> 11) as Real / (1u64 << 53) as Real - 0.5
                    + if i == j { 4.0 * i as Real / n as Real } else { 0.0 };
                a[j * n + i] = value;
                a[i * n + j] = value;
            }
        }
        a
    }

    #[test]
    fn reduction_and_back_transformation_diagonalize_the_matrix() -> Result<()> {
        let mut tridiag = Tridiagonalizer::new();
        let (mut d, mut e) = (Vec::new(), Vec::new());

        // A zero tail and a length-one column both give identity reflectors.
        let unused = Real::MAX;
        let original = [1.0, -2.0, 0.0, unused, 3.0, 4.0, unused, unused, 5.0];
        let mut a = original;
        tridiag.reduce(&mut a, 3, &mut d, &mut e);
        assert_eq!(tridiag.tau, [0.0, 0.0]);
        assert_eq!(d, [1.0, 3.0, 5.0]);
        assert_eq!(e, [-2.0, 4.0]);
        assert_eq!(a, original);

        tridiag.reduce(&mut [], 0, &mut d, &mut e);
        assert!(d.is_empty() && e.is_empty() && tridiag.tau.is_empty());

        for n in [1, 2, 7, 130, 300, 1100] {
            let original = symmetric(n);
            let mut a = original.clone();
            tridiag.reduce(&mut a, n, &mut d, &mut e);

            // Eigenvectors of the tridiagonal matrix by dense reference:
            // T = Qᵀ A Q, so A (Q s) = λ (Q s) for any eigenpair (λ, s) of T.
            let mut t = ndarray::Array2::<Real>::zeros((n, n));
            for i in 0..n {
                t[[i, i]] = d[i];
                if i + 1 < n {
                    t[[i, i + 1]] = e[i];
                    t[[i + 1, i]] = e[i];
                }
            }
            // Q columns: apply Q to the identity.
            let mut q = vec![0.0; n * n];
            for i in 0..n {
                q[i * n + i] = 1.0;
            }
            tridiag.apply_q(&a, n, &mut q, n, n)?;
            let q = ndarray::Array2::from_shape_vec((n, n), q).unwrap();
            let a_dense = ndarray::Array2::from_shape_vec((n, n), original.clone()).unwrap();
            let reduced = q.t().dot(&a_dense).dot(&q);
            let error = (&reduced - &t).iter().fold(0.0 as Real, |m, v| m.max(v.abs()));
            assert!(error < 1e-11 * n.max(1) as Real, "n={n}: max |QᵀAQ - T| = {error:e}");
            let orth = (&q.t().dot(&q) - &ndarray::Array2::<Real>::eye(n))
                .iter()
                .fold(0.0 as Real, |m, v| m.max(v.abs()));
            assert!(orth < 1e-12 * n.max(1) as Real, "n={n}: orthogonality {orth:e}");

            let mut values = d.clone();
            dsterf(&mut values, &mut e.clone())?;
            let trace: Real = (0..n).map(|i| original[i * n + i]).sum();
            let sum: Real = values.iter().sum();
            assert!((trace - sum).abs() < 1e-10 * n as Real);
        }
        Ok(())
    }
}
