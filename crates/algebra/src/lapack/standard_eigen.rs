//! Standard stage of the prepared SYGVD solve: every eigenvalue of the reduced
//! symmetric matrix and the eigenvectors of the lowest `count` of them.
//!
//! One path on every target: the blocked reduction of [`super::tridiag_lower`]
//! (`dlatrd` panels whose symmetric products only read the trailing matrix,
//! split over `TB_THREADS` workers, plus one rank-2k update per panel on the
//! platform BLAS), this crate's divide and conquer limited to the requested
//! columns, and a blocked Householder application parallel over eigenvector
//! columns. Timed on the 792- and 2772-AO g-xTB pencils (M4 Max, 2026-12-07;
//! n = 2772, 1554 vectors) against faer's fused reduction at 1 / 4 / 16
//! threads: 0.83-1.04 / 0.66 / 0.30-0.32 s against 1.24 / 0.68 / 0.44 s. The
//! Accelerate LAPACK route (`dsytrd` + `dstedc` + `dormtr`) that this path
//! replaced took about 0.9 s at every thread count and did not scale.
//!
//! The input is the upper triangle of a row-major `n x n` array, which is the
//! lower triangle of the column-major matrix both backends read. The array is
//! overwritten with Householder reflectors. The eigenvectors land in
//! caller-lent storage, described by the returned [`Eigenvectors`].

use crate::{Error, Real, Result};
use ndarray::{Array2, ArrayView2, ShapeBuilder};

#[path = "standard_eigen/portable.rs"]
mod backend;

/// Layout of the eigenvectors left in the lent storage: column `j < count` of
/// an `n`-row matrix with the given element strides.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Eigenvectors {
    pub(crate) count: usize,
    row_stride: usize,
    col_stride: usize,
}

impl Eigenvectors {
    pub(crate) fn view<'a>(&self, n: usize, storage: &'a [Real]) -> ArrayView2<'a, Real> {
        ArrayView2::from_shape(
            (n, self.count).strides((self.row_stride, self.col_stride)),
            storage,
        )
        .expect("eigenvector layout fits its storage")
    }
}

pub(crate) struct StandardEigenScratch {
    d: Vec<Real>,
    e: Vec<Real>,
    backend: backend::Workspace,
}

impl StandardEigenScratch {
    pub(crate) fn new() -> Self {
        Self {
            d: Vec::new(),
            e: Vec::new(),
            backend: backend::Workspace::new(),
        }
    }
}

/// All eigenvalues of the symmetric matrix held in the upper triangle of `a`
/// (ascending, into `w[..n]`) and the eigenvectors of the lowest
/// `vector_limit` (all when `None`), raised to what `selector` asks for once
/// it has seen the eigenvalues.
pub(crate) fn solve(
    a: &mut Array2<Real>,
    w: &mut [Real],
    vector_limit: Option<usize>,
    selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
    vectors: &mut Vec<Real>,
    scratch: &mut StandardEigenScratch,
) -> Result<Eigenvectors> {
    let n = a.nrows();
    if a.ncols() != n || w.len() < n {
        return Err(Error::InvalidInput(
            "standard eigensolve: matrix must be square and W must hold N values".to_string(),
        ));
    }
    if !a.is_standard_layout() {
        return Err(Error::InvalidInput(
            "standard eigensolve: matrix must be row-major contiguous".to_string(),
        ));
    }
    let requested = vector_limit.unwrap_or(n).min(n);
    if n <= 1 {
        if n == 1 {
            w[0] = a[[0, 0]];
        }
        let mut count = requested;
        if let Some(selector) = selector {
            count = selector(&w[..n], count).clamp(count, n);
        }
        vectors.clear();
        vectors.resize(n, 1.0);
        return Ok(Eigenvectors {
            count,
            row_stride: 1,
            col_stride: 1,
        });
    }
    let StandardEigenScratch { d, e, backend } = scratch;
    backend::solve(a, w, requested, selector, vectors, d, e, backend)
}
