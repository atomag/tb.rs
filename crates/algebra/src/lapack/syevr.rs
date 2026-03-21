//! LAPACK-flavoured `dsyevr` workspace and wrapper.

use crate::{Error, Real, Result};
use ndarray::{s, Array1, Array2};

use super::cubecl_backend;

const DEFAULT_BLOCK_SIZE: usize = 32;

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Jobz {
    NoVecs,
    Vecs,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum RangeRequest {
    All,
    Value { vl: Real, vu: Real },
    Index { il: usize, iu: usize },
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Uplo {
    Upper,
    Lower,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SupportComputation {
    Enabled,
    Disabled,
}

pub(crate) struct SyevrResult {
    pub(crate) m: usize,
    pub(crate) eigenvalues: Array1<Real>,
    pub(crate) eigenvectors: Array2<Real>,
    #[allow(dead_code)]
    pub(crate) isuppz: Vec<i32>,
}

pub(crate) struct SyevrWorkspace {
    n: usize,
    work: Vec<Real>,
    iwork: Vec<i32>,
    isuppz: Vec<i32>,
    matrix_work: Array2<Real>, // Working copy for non-hot-path (preserves input matrix)
    diagonal: Vec<Real>,
    off_diagonal: Vec<Real>,
    tau: Vec<Real>,
    sytrd_work: Vec<Real>, // Consolidated workspace for sytrd (was: tail + v + y)
    runtime: cubecl_backend::SymmetricEigenRuntime,
}

impl SyevrWorkspace {
    pub(crate) fn new(n: usize) -> Result<Self> {
        let mut workspace = Self {
            n: 0,
            work: Vec::new(),
            iwork: Vec::new(),
            isuppz: Vec::new(),
            matrix_work: Array2::zeros((0, 0)),
            diagonal: Vec::new(),
            off_diagonal: Vec::new(),
            tau: Vec::new(),
            sytrd_work: Vec::new(),
            runtime: cubecl_backend::SymmetricEigenRuntime::new()?,
        };
        workspace.ensure_capacity(n);
        Ok(workspace)
    }

    pub(crate) fn ensure_capacity(&mut self, n: usize) {
        self.n = n;
        let lwork = query_lwork(n, 'U');
        if self.work.len() < lwork {
            self.work.resize(lwork, 0.0);
        }

        let liwork = query_liwork(n);
        if self.iwork.len() < liwork {
            self.iwork.resize(liwork, 0);
        }

        let isuppz_len = 2 * n;
        if self.isuppz.len() < isuppz_len {
            self.isuppz.resize(isuppz_len, 0);
        }
        if self.matrix_work.dim() != (n, n) {
            self.matrix_work = Array2::zeros((n, n));
        }
        if self.diagonal.len() < n {
            self.diagonal.resize(n, 0.0);
        }
        let off_len = n.saturating_sub(1);
        if self.off_diagonal.len() < off_len {
            self.off_diagonal.resize(off_len, 0.0);
        }
        if self.tau.len() < off_len {
            self.tau.resize(off_len, 0.0);
        }
        // Consolidated workspace: tail (n-1) + v (n) + y (n) = 3n - 1
        let sytrd_len = 3 * n;
        if self.sytrd_work.len() < sytrd_len {
            self.sytrd_work.resize(sytrd_len, 0.0);
        }
    }

    pub(crate) fn solve(
        &mut self,
        matrix: &mut Array2<Real>,
        jobz: Jobz,
        range: RangeRequest,
        uplo: Uplo,
        abstol: Real,
        support: SupportComputation,
    ) -> Result<SyevrResult> {
        self.solve_with_options(matrix, jobz, range, uplo, abstol, support, true)
    }

    fn solve_with_options(
        &mut self,
        matrix: &mut Array2<Real>,
        jobz: Jobz,
        range: RangeRequest,
        uplo: Uplo,
        abstol: Real,
        support: SupportComputation,
        writeback_tridiagonal: bool,
    ) -> Result<SyevrResult> {
        let n = matrix.nrows();
        if n != matrix.ncols() {
            return Err(Error::InvalidInput(
                "syevr: matrix must be square".to_string(),
            ));
        }
        self.ensure_capacity(n);
        let full_range = matches!(range, RangeRequest::All);

        let hot_in_place_upper = !writeback_tridiagonal
            && full_range
            && matches!(jobz, Jobz::Vecs)
            && matches!(uplo, Uplo::Upper)
            && matches!(support, SupportComputation::Disabled);

        let n_minus_1 = n.saturating_sub(1);

        let (diagonal, off_diagonal, tau) = (
            &mut self.diagonal[..n],
            &mut self.off_diagonal[..n_minus_1],
            &mut self.tau[..n_minus_1],
        );

        if hot_in_place_upper {
            // Hot path: work in-place on input matrix
            mirror_upper_to_lower_in_place(matrix);
            super::dsytrd::dsytrd_lower(matrix, diagonal, off_diagonal, tau, &mut self.work)?;

            let solved = self.runtime.tridiagonal_eigensystem(
                diagonal,
                off_diagonal,
                true, // Vecs
                abstol,
                false, // Disabled
            )?;
            let cubecl_backend::TridiagonalEigenOutput {
                eigenvalues: solved_eigenvalues,
                eigenvectors: solved_eigenvectors,
                isuppz: solved_isuppz,
                work_matrix: _,
            } = solved;

            let mut vectors = solved_eigenvectors;
            super::dormtr::dormtr_left_lower_no_trans(matrix, tau, &mut vectors)?;

            return self.finalize_result(
                n,
                solved_eigenvalues,
                vectors,
                solved_isuppz,
                true,  // full_range
                true,  // jobz = Vecs
                false, // support = Disabled
            );
        }

        // Non-hot path: copy to workspace to preserve input matrix
        copy_active_triangle_to_full_symmetric(matrix, &mut self.matrix_work, uplo);

        super::dsytrd::dsytrd_lower(
            &mut self.matrix_work,
            diagonal,
            off_diagonal,
            tau,
            &mut self.work,
        )?;

        let solved = self.runtime.tridiagonal_eigensystem(
            diagonal,
            off_diagonal,
            matches!(jobz, Jobz::Vecs),
            abstol,
            matches!(support, SupportComputation::Enabled),
        )?;
        let cubecl_backend::TridiagonalEigenOutput {
            eigenvalues: solved_eigenvalues,
            eigenvectors: solved_eigenvectors,
            isuppz: solved_isuppz,
            work_matrix: _,
        } = solved;

        let transformed_vectors = if matches!(jobz, Jobz::Vecs) {
            let mut vectors = solved_eigenvectors;
            super::dormtr::dormtr_left_lower_no_trans(&self.matrix_work, tau, &mut vectors)?;
            vectors
        } else {
            Array2::zeros((n, 0))
        };
        if writeback_tridiagonal {
            // Build tridiagonal work matrix on demand (only needed for writeback)
            let solved_work_matrix =
                cubecl_backend::build_tridiagonal_work_matrix(diagonal, off_diagonal);
            write_tridiagonal_to_active_triangle(matrix, &solved_work_matrix, uplo);
        }

        self.work[0] = query_lwork(
            n,
            match uplo {
                Uplo::Upper => 'U',
                Uplo::Lower => 'L',
            },
        ) as Real;
        self.iwork[0] = query_liwork(n) as i32;
        self.isuppz.fill(0);

        if full_range {
            let m = solved_eigenvalues.len();
            let (eigenvectors, isuppz) = if matches!(jobz, Jobz::Vecs) {
                let isuppz = if matches!(support, SupportComputation::Enabled) {
                    // Write directly to workspace, avoiding intermediate allocation
                    let isuppz_slice = &mut self.isuppz[..(2 * m)];
                    for col in 0..m {
                        if 2 * col + 1 < solved_isuppz.len() {
                            isuppz_slice[2 * col] = solved_isuppz[2 * col];
                            isuppz_slice[2 * col + 1] = solved_isuppz[2 * col + 1];
                        } else {
                            isuppz_slice[2 * col] = 1;
                            isuppz_slice[2 * col + 1] = n as i32;
                        }
                    }
                    isuppz_slice.to_vec()
                } else {
                    Vec::new()
                };
                (transformed_vectors, isuppz)
            } else {
                (Array2::zeros((n, 0)), Vec::new())
            };

            return Ok(SyevrResult {
                m,
                eigenvalues: solved_eigenvalues,
                eigenvectors,
                isuppz,
            });
        }

        if let RangeRequest::Index { il, iu } = range {
            if il == 0 || iu == 0 || il > iu || iu > solved_eigenvalues.len() {
                return Err(Error::InvalidInput(
                    "syevr: range='I' requires 1 <= il <= iu <= n".to_string(),
                ));
            }
            let start = il - 1;
            let end = iu;
            let m = end - start;
            let eigenvalues = solved_eigenvalues.slice(s![start..end]).to_owned();

            let (eigenvectors, isuppz) = if matches!(jobz, Jobz::Vecs) {
                let eigenvectors = transformed_vectors.slice(s![.., start..end]).to_owned();
                let isuppz = if matches!(support, SupportComputation::Enabled) {
                    // Write directly to workspace, avoiding intermediate allocation
                    let isuppz_slice = &mut self.isuppz[..(2 * m)];
                    if solved_isuppz.len() >= 2 * end {
                        isuppz_slice.copy_from_slice(&solved_isuppz[(2 * start)..(2 * end)]);
                    } else {
                        for col in 0..m {
                            isuppz_slice[2 * col] = 1;
                            isuppz_slice[2 * col + 1] = n as i32;
                        }
                    }
                    isuppz_slice.to_vec()
                } else {
                    Vec::new()
                };
                (eigenvectors, isuppz)
            } else {
                (Array2::zeros((n, 0)), Vec::new())
            };

            return Ok(SyevrResult {
                m,
                eigenvalues,
                eigenvectors,
                isuppz,
            });
        }

        let indices = select_indices(solved_eigenvalues.as_slice().unwrap(), range)?;
        let m = indices.len();

        let mut eigenvalues = Vec::with_capacity(m);
        for &index in &indices {
            eigenvalues.push(solved_eigenvalues[index]);
        }

        let (eigenvectors, isuppz) = if matches!(jobz, Jobz::Vecs) {
            let mut eigenvectors = Array2::zeros((n, m));
            for (col, &source) in indices.iter().enumerate() {
                eigenvectors
                    .column_mut(col)
                    .assign(&transformed_vectors.column(source));
            }
            let isuppz = if matches!(support, SupportComputation::Enabled) {
                // Write directly to workspace, avoiding intermediate allocation
                let isuppz_slice = &mut self.isuppz[..(2 * m)];
                for (col, &source) in indices.iter().enumerate() {
                    if 2 * source + 1 < solved_isuppz.len() {
                        isuppz_slice[2 * col] = solved_isuppz[2 * source];
                        isuppz_slice[2 * col + 1] = solved_isuppz[2 * source + 1];
                    } else {
                        isuppz_slice[2 * col] = 1;
                        isuppz_slice[2 * col + 1] = n as i32;
                    }
                }
                isuppz_slice.to_vec()
            } else {
                Vec::new()
            };
            (eigenvectors, isuppz)
        } else {
            (Array2::zeros((n, 0)), Vec::new())
        };

        Ok(SyevrResult {
            m,
            eigenvalues: Array1::from_vec(eigenvalues),
            eigenvectors,
            isuppz,
        })
    }

    fn finalize_result(
        &mut self,
        n: usize,
        eigenvalues: Array1<Real>,
        eigenvectors: Array2<Real>,
        solved_isuppz: Vec<i32>,
        full_range: bool,
        has_vectors: bool,
        has_support: bool,
    ) -> Result<SyevrResult> {
        self.work[0] = query_lwork(n, 'U') as Real;
        self.iwork[0] = query_liwork(n) as i32;
        self.isuppz.fill(0);

        if full_range {
            let m = eigenvalues.len();
            let isuppz = if has_vectors && has_support {
                let isuppz_slice = &mut self.isuppz[..(2 * m)];
                for col in 0..m {
                    if 2 * col + 1 < solved_isuppz.len() {
                        isuppz_slice[2 * col] = solved_isuppz[2 * col];
                        isuppz_slice[2 * col + 1] = solved_isuppz[2 * col + 1];
                    } else {
                        isuppz_slice[2 * col] = 1;
                        isuppz_slice[2 * col + 1] = n as i32;
                    }
                }
                isuppz_slice.to_vec()
            } else {
                Vec::new()
            };

            return Ok(SyevrResult {
                m,
                eigenvalues,
                eigenvectors,
                isuppz,
            });
        }

        // For non-full range, we shouldn't reach here in the hot path
        Err(Error::InvalidInput(
            "finalize_result: non-full range not supported in hot path".to_string(),
        ))
    }

    pub(crate) fn solve_upper_all_vectors(
        &mut self,
        matrix: &mut Array2<Real>,
        abstol: Real,
    ) -> Result<SyevrResult> {
        self.solve_with_options(
            matrix,
            Jobz::Vecs,
            RangeRequest::All,
            Uplo::Upper,
            abstol,
            SupportComputation::Enabled,
            true,
        )
    }

    pub(crate) fn solve_upper_all_vectors_fast(
        &mut self,
        matrix: &mut Array2<Real>,
        abstol: Real,
    ) -> Result<SyevrResult> {
        self.solve_with_options(
            matrix,
            Jobz::Vecs,
            RangeRequest::All,
            Uplo::Upper,
            abstol,
            SupportComputation::Disabled,
            true,
        )
    }

    pub(crate) fn solve_upper_all_vectors_fast_no_writeback(
        &mut self,
        matrix: &mut Array2<Real>,
        abstol: Real,
    ) -> Result<SyevrResult> {
        self.solve_with_options(
            matrix,
            Jobz::Vecs,
            RangeRequest::All,
            Uplo::Upper,
            abstol,
            SupportComputation::Disabled,
            false,
        )
    }

    #[cfg(test)]
    pub(crate) fn work_len(&self) -> usize {
        self.work.len()
    }

    #[cfg(test)]
    pub(crate) fn iwork_len(&self) -> usize {
        self.iwork.len()
    }

    #[cfg(test)]
    pub(crate) fn isuppz_len(&self) -> usize {
        self.isuppz.len()
    }
}

fn mirror_upper_to_lower_in_place(matrix: &mut Array2<Real>) {
    let n = matrix.nrows();
    for j in 0..n {
        for i in (j + 1)..n {
            matrix[[i, j]] = matrix[[j, i]];
        }
    }
}

fn mirror_lower_to_upper_in_place(matrix: &mut Array2<Real>) {
    let n = matrix.nrows();
    for i in 0..n {
        for j in 0..i {
            matrix[[j, i]] = matrix[[i, j]];
        }
    }
}

fn copy_active_triangle_to_full_symmetric(
    source: &Array2<Real>,
    target: &mut Array2<Real>,
    uplo: Uplo,
) {
    let n = source.nrows();
    debug_assert_eq!(source.dim(), target.dim());
    match uplo {
        Uplo::Upper => {
            for i in 0..n {
                for j in i..n {
                    target[[i, j]] = source[[i, j]];
                    target[[j, i]] = source[[i, j]];
                }
            }
        }
        Uplo::Lower => {
            for i in 0..n {
                for j in 0..=i {
                    target[[i, j]] = source[[i, j]];
                    target[[j, i]] = source[[i, j]];
                }
            }
        }
    }
}

fn write_tridiagonal_to_active_triangle(
    target: &mut Array2<Real>,
    source: &Array2<Real>,
    uplo: Uplo,
) {
    debug_assert_eq!(target.dim(), source.dim());
    let n = target.nrows();
    match uplo {
        Uplo::Upper => {
            for j in 0..n {
                for i in 0..=j {
                    target[[i, j]] = 0.0;
                }
            }
            for j in 0..n {
                target[[j, j]] = source[[j, j]];
                if j > 0 {
                    target[[j - 1, j]] = source[[j - 1, j]];
                }
            }
        }
        Uplo::Lower => {
            for i in 0..n {
                for j in 0..=i {
                    target[[i, j]] = 0.0;
                }
            }
            for i in 0..n {
                target[[i, i]] = source[[i, i]];
                if i + 1 < n {
                    target[[i + 1, i]] = source[[i + 1, i]];
                }
            }
        }
    }
}

fn stable_norm(values: &[Real]) -> Real {
    values
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt()
}

fn larfg(alpha: Real, x: &mut [Real]) -> (Real, Real) {
    let xnorm = stable_norm(x);
    if xnorm <= f64::MIN_POSITIVE {
        return (0.0, alpha);
    }
    let beta = if alpha >= 0.0 {
        -(alpha * alpha + xnorm * xnorm).sqrt()
    } else {
        (alpha * alpha + xnorm * xnorm).sqrt()
    };
    let tau = (beta - alpha) / beta;
    let scale = 1.0 / (alpha - beta);
    for value in x.iter_mut() {
        *value *= scale;
    }
    (tau, beta)
}

fn sytrd_lower_in_place(
    matrix: &mut Array2<Real>,
    diagonal: &mut [Real],
    off_diagonal: &mut [Real],
    tau: &mut [Real],
    tail_work: &mut [Real],
    v_work: &mut [Real],
    y_work: &mut [Real],
) -> Result<()> {
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(Error::InvalidInput(
            "sytrd: matrix must be square".to_string(),
        ));
    }
    if diagonal.len() < n
        || off_diagonal.len() + 1 < n
        || tau.len() + 1 < n
        || tail_work.len() < n.saturating_sub(1)
        || v_work.len() < n
        || y_work.len() < n
    {
        return Err(Error::InvalidInput(
            "sytrd: workspace dimensions do not match matrix size".to_string(),
        ));
    }
    if n == 0 {
        return Ok(());
    }

    for i in 0..(n - 1) {
        let p = i + 1;
        let tail_len = n - p - 1;
        let alpha = matrix[[p, i]];
        let tail = &mut tail_work[..tail_len];
        for (offset, row) in ((p + 1)..n).enumerate() {
            tail[offset] = matrix[[row, i]];
        }
        let (tau_i, beta) = larfg(alpha, tail);
        tau[i] = tau_i;
        off_diagonal[i] = beta;

        if tau_i != 0.0 {
            matrix[[p, i]] = 1.0;
            for (offset, row) in ((p + 1)..n).enumerate() {
                matrix[[row, i]] = tail[offset];
            }

            let m = n - p;
            let v = &mut v_work[..m];
            v.fill(0.0);
            v[0] = 1.0;
            for offset in 1..m {
                v[offset] = tail[offset - 1];
            }

            let y = &mut y_work[..m];
            y.fill(0.0);
            for row in 0..m {
                let rr = p + row;
                let mut sum = 0.0;
                for col in 0..m {
                    let cc = p + col;
                    sum += matrix[[rr, cc]] * v[col];
                }
                y[row] = tau_i * sum;
            }

            let correction = -0.5
                * tau_i
                * v.iter()
                    .zip(y.iter())
                    .map(|(lhs, rhs)| lhs * rhs)
                    .sum::<Real>();
            for row in 0..m {
                y[row] += correction * v[row];
            }

            for row in 0..m {
                let rr = p + row;
                for col in row..m {
                    let cc = p + col;
                    let updated = matrix[[rr, cc]] - v[row] * y[col] - y[row] * v[col];
                    matrix[[rr, cc]] = updated;
                    matrix[[cc, rr]] = updated;
                }
            }

            matrix[[p, i]] = beta;
            for (offset, row) in ((p + 1)..n).enumerate() {
                matrix[[row, i]] = tail[offset];
            }
        } else {
            matrix[[p, i]] = beta;
        }
        diagonal[i] = matrix[[i, i]];
    }
    diagonal[n - 1] = matrix[[n - 1, n - 1]];
    Ok(())
}

fn ormtr_left_lower_no_trans_in_place(
    packed_reflectors: &Array2<Real>,
    tau: &[Real],
    vectors: &mut Array2<Real>,
) -> Result<()> {
    let n = packed_reflectors.nrows();
    if n != packed_reflectors.ncols() || vectors.nrows() != n {
        return Err(Error::InvalidInput(
            "ormtr: matrix dimensions do not match".to_string(),
        ));
    }
    if tau.len() + 1 < n {
        return Err(Error::InvalidInput(
            "ormtr: tau length does not match matrix size".to_string(),
        ));
    }

    for i_rev in 0..n.saturating_sub(1) {
        let i = n - 2 - i_rev;
        let tau_i = tau[i];
        if tau_i == 0.0 {
            continue;
        }
        let p = i + 1;
        let reflector_len = n - p;
        for col in 0..vectors.ncols() {
            let mut dot = vectors[[p, col]];
            for offset in 1..reflector_len {
                dot += packed_reflectors[[p + offset, i]] * vectors[[p + offset, col]];
            }
            let scaled = tau_i * dot;
            vectors[[p, col]] -= scaled;
            for offset in 1..reflector_len {
                vectors[[p + offset, col]] -= packed_reflectors[[p + offset, i]] * scaled;
            }
        }
    }

    Ok(())
}

fn select_indices(eigenvalues: &[Real], range: RangeRequest) -> Result<Vec<usize>> {
    match range {
        RangeRequest::All => Ok((0..eigenvalues.len()).collect()),
        RangeRequest::Value { vl, vu } => {
            if vl >= vu {
                return Err(Error::InvalidInput(
                    "syevr: range='V' requires vl < vu".to_string(),
                ));
            }
            Ok(eigenvalues
                .iter()
                .enumerate()
                .filter_map(|(index, &value)| (value > vl && value <= vu).then_some(index))
                .collect())
        }
        RangeRequest::Index { il, iu } => {
            if il == 0 || iu == 0 || il > iu || iu > eigenvalues.len() {
                return Err(Error::InvalidInput(
                    "syevr: range='I' requires 1 <= il <= iu <= n".to_string(),
                ));
            }
            Ok(((il - 1)..iu).collect())
        }
    }
}

pub(crate) fn solve_all_eigenpairs_upper(
    matrix: &Array2<Real>,
    abstol: Real,
    workspace: &mut SyevrWorkspace,
) -> Result<SyevrResult> {
    let mut copied = matrix.to_owned();
    workspace.solve_upper_all_vectors(&mut copied, abstol)
}

pub(crate) fn query_lwork(n: usize, _uplo: char) -> usize {
    let nb = DEFAULT_BLOCK_SIZE;
    usize::max(1, usize::max(26 * n, (nb + 1) * n))
}

pub(crate) fn query_liwork(n: usize) -> usize {
    usize::max(1, 10 * n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lapack::{dorm2r, dormtr, dsytd2};
    use ndarray::array;

    #[test]
    fn test_query_workspace_matches_tblite_formula_shape() {
        let n = 7usize;
        assert_eq!(query_liwork(n), 70);
        assert_eq!(query_lwork(n, 'U'), 231);
    }

    #[test]
    fn test_workspace_allocates_tblite_style_buffers() {
        let workspace = SyevrWorkspace::new(5).unwrap();
        assert_eq!(workspace.work_len(), query_lwork(5, 'U'));
        assert_eq!(workspace.iwork_len(), query_liwork(5));
        assert_eq!(workspace.isuppz_len(), 10);
    }

    #[test]
    fn test_syevr_uses_upper_triangle_only() {
        let dirty = array![[2.0, 0.1], [999.0, 3.0]];
        let clean = array![[2.0, 0.1], [0.1, 3.0]];
        let mut workspace = SyevrWorkspace::new(2).unwrap();

        let solved_dirty = solve_all_eigenpairs_upper(&dirty, 0.0, &mut workspace).unwrap();
        let solved_clean = solve_all_eigenpairs_upper(&clean, 0.0, &mut workspace).unwrap();

        for i in 0..2 {
            assert!((solved_dirty.eigenvalues[i] - solved_clean.eigenvalues[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn test_syevr_index_selection() {
        let matrix = array![[1.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 2.0]];
        let mut workspace = SyevrWorkspace::new(3).unwrap();
        let mut matrix = matrix;
        let solved = workspace
            .solve(
                &mut matrix,
                Jobz::Vecs,
                RangeRequest::Index { il: 2, iu: 3 },
                Uplo::Upper,
                0.0,
                SupportComputation::Enabled,
            )
            .unwrap();
        assert_eq!(solved.m, 2);
        assert!(
            (solved.eigenvalues[0] - 2.0).abs() < 1e-12,
            "selected eigenvalues = {:?}",
            solved.eigenvalues
        );
        assert!(
            (solved.eigenvalues[1] - 3.0).abs() < 1e-12,
            "selected eigenvalues = {:?}",
            solved.eigenvalues
        );
        assert_eq!(solved.isuppz.len(), 4);
    }

    #[test]
    fn test_syevr_fast_mode_skips_support_intervals() {
        let mut matrix = array![[2.0, 0.1], [0.1, 3.0]];
        let mut workspace = SyevrWorkspace::new(2).unwrap();
        let solved = workspace
            .solve(
                &mut matrix,
                Jobz::Vecs,
                RangeRequest::All,
                Uplo::Upper,
                0.0,
                SupportComputation::Disabled,
            )
            .unwrap();
        assert!(solved.isuppz.is_empty());
    }

    #[test]
    fn test_syevr_overwrites_upper_triangle_only() {
        let mut matrix = array![[4.0, 0.6, -0.3], [900.0, 5.0, 0.4], [901.0, 902.0, 6.0]];
        let lower_before = [matrix[[1, 0]], matrix[[2, 0]], matrix[[2, 1]]];

        let mut workspace = SyevrWorkspace::new(3).unwrap();
        workspace
            .solve(
                &mut matrix,
                Jobz::NoVecs,
                RangeRequest::All,
                Uplo::Upper,
                0.0,
                SupportComputation::Enabled,
            )
            .unwrap();

        assert_eq!(matrix[[1, 0]], lower_before[0]);
        assert_eq!(matrix[[2, 0]], lower_before[1]);
        assert_eq!(matrix[[2, 1]], lower_before[2]);
        assert_eq!(matrix[[0, 2]], 0.0);
    }

    #[test]
    fn test_syevr_overwrites_lower_triangle_only() {
        let mut matrix = array![[4.0, 700.0, 701.0], [0.6, 5.0, 702.0], [-0.3, 0.4, 6.0]];
        let upper_before = [matrix[[0, 1]], matrix[[0, 2]], matrix[[1, 2]]];

        let mut workspace = SyevrWorkspace::new(3).unwrap();
        workspace
            .solve(
                &mut matrix,
                Jobz::NoVecs,
                RangeRequest::All,
                Uplo::Lower,
                0.0,
                SupportComputation::Enabled,
            )
            .unwrap();

        assert_eq!(matrix[[0, 1]], upper_before[0]);
        assert_eq!(matrix[[0, 2]], upper_before[1]);
        assert_eq!(matrix[[1, 2]], upper_before[2]);
        assert_eq!(matrix[[2, 0]], 0.0);
    }

    #[test]
    fn test_syevr_large_matrix_eigenpairs_have_small_residual() {
        let n = 40usize;
        let mut matrix = Array2::zeros((n, n));
        for i in 0..n {
            for j in i..n {
                let value = if i == j {
                    8.0 + 0.37 * i as Real
                } else {
                    (((i + 1) * (j + 3)) as Real).sin() * 0.08
                        + (((i + j + 5) as Real) * 0.11).cos() * 0.05
                };
                matrix[[i, j]] = value;
                matrix[[j, i]] = value;
            }
        }
        let reference = matrix.clone();
        let mut workspace = SyevrWorkspace::new(n).unwrap();
        let solved = workspace
            .solve(
                &mut matrix,
                Jobz::Vecs,
                RangeRequest::All,
                Uplo::Upper,
                0.0,
                SupportComputation::Enabled,
            )
            .unwrap();

        let lambda = Array2::from_diag(&solved.eigenvalues);
        let residual = reference.dot(&solved.eigenvectors) - solved.eigenvectors.dot(&lambda);
        let residual_norm = residual.iter().map(|v| v * v).sum::<Real>().sqrt();
        let reference_norm = reference.iter().map(|v| v * v).sum::<Real>().sqrt();
        let rel_residual = residual_norm / reference_norm.max(1.0);

        let gram = solved.eigenvectors.t().dot(&solved.eigenvectors);
        let mut ortho_err = 0.0;
        for i in 0..n {
            for j in 0..n {
                let target = if i == j { 1.0 } else { 0.0 };
                ortho_err += (gram[[i, j]] - target).abs();
            }
        }

        assert!(
            rel_residual < 1e-8,
            "relative residual too large: {rel_residual:.3e}"
        );
        assert!(
            ortho_err < 1e-7,
            "orthogonality error too large: {ortho_err:.3e}"
        );
    }

    #[test]
    fn test_dormtr_matches_legacy_reflector_application() {
        let n = 40usize;
        let cols = 6usize;
        let mut matrix = Array2::zeros((n, n));
        for i in 0..n {
            for j in i..n {
                let value = if i == j {
                    4.0 + 0.1 * i as Real
                } else {
                    (((i + 1) * (j + 4)) as Real).cos() * 0.05
                };
                matrix[[i, j]] = value;
                matrix[[j, i]] = value;
            }
        }
        let mut reduced = matrix;
        let mut d = vec![0.0; n];
        let mut e = vec![0.0; n.saturating_sub(1)];
        let mut tau = vec![0.0; n.saturating_sub(1)];
        dsytd2::dsytd2_lower_from(&mut reduced, 0, &mut d, &mut e, &mut tau).unwrap();

        let mut legacy_vectors = Array2::zeros((n, cols));
        let mut blocked_vectors = Array2::zeros((n, cols));
        for row in 0..n {
            for col in 0..cols {
                let value = (((row + 3) * (col + 2)) as Real * 0.17).sin();
                legacy_vectors[[row, col]] = value;
                blocked_vectors[[row, col]] = value;
            }
        }
        dorm2r::dorm2r(
            'L',
            'N',
            reduced.slice(s![1.., ..(n - 1)]),
            &tau,
            legacy_vectors.slice_mut(s![1.., ..]),
        )
        .unwrap();
        dormtr::dormtr_left_lower_no_trans(&reduced, &tau, &mut blocked_vectors).unwrap();

        for row in 0..n {
            for col in 0..cols {
                assert!(
                    (legacy_vectors[[row, col]] - blocked_vectors[[row, col]]).abs() < 1e-10,
                    "vector mismatch at ({row},{col}): {} vs {}",
                    legacy_vectors[[row, col]],
                    blocked_vectors[[row, col]]
                );
            }
        }
    }

    #[test]
    fn test_dsytrd_and_dormtr_reconstruct_reduced_generalized_case() {
        use crate::lapack::{cholesky_upper_in_place, reduce_generalized_to_standard};

        let n = 12usize;
        let mut h = Array2::zeros((n, n));
        let mut s = Array2::zeros((n, n));

        for i in 0..n {
            for j in i..n {
                let hval = if i == j {
                    5.0 + 0.23 * i as Real
                } else {
                    (((i + 1) * (j + 2)) as Real).sin() * 0.07
                        + (((i + j + 4) as Real) * 0.13).cos() * 0.03
                };
                h[[i, j]] = hval;
                h[[j, i]] = hval;

                let sval = if i == j {
                    1.5 + 0.04 * i as Real
                } else {
                    (((i + 3) * (j + 1)) as Real).cos() * 0.01
                };
                s[[i, j]] = sval;
                s[[j, i]] = sval;
            }
        }

        let mut u = s.clone();
        cholesky_upper_in_place(&mut u).unwrap();
        let reduced = reduce_generalized_to_standard(&h, &u).unwrap();

        let mut trd = reduced.clone();
        let mut d = vec![0.0; n];
        let mut e = vec![0.0; n - 1];
        let mut tau = vec![0.0; n - 1];
        let mut work = vec![0.0; n * 32];
        super::super::dsytrd::dsytrd_lower(&mut trd, &mut d, &mut e, &mut tau, &mut work).unwrap();

        let mut q = Array2::<Real>::eye(n);
        dormtr::dormtr_left_lower_no_trans(&trd, &tau, &mut q).unwrap();

        let mut t = Array2::<Real>::zeros((n, n));
        for i in 0..n {
            t[[i, i]] = d[i];
            if i + 1 < n {
                t[[i + 1, i]] = e[i];
                t[[i, i + 1]] = e[i];
            }
        }

        let reconstructed = q.dot(&t).dot(&q.t().to_owned());
        let diff = &reconstructed - &reduced;
        let rel = diff.iter().map(|v| v * v).sum::<Real>().sqrt()
            / reduced.iter().map(|v| v * v).sum::<Real>().sqrt().max(1.0);

        assert!(
            rel < 1.0e-8,
            "reduction/backtransform reconstruction too large: {rel:.3e}"
        );
    }

    #[test]
    fn test_dsytd2_and_dormtr_reconstruct_reduced_generalized_case() {
        use crate::lapack::{cholesky_upper_in_place, reduce_generalized_to_standard};

        let n = 12usize;
        let mut h = Array2::zeros((n, n));
        let mut s = Array2::zeros((n, n));

        for i in 0..n {
            for j in i..n {
                let hval = if i == j {
                    5.0 + 0.23 * i as Real
                } else {
                    (((i + 1) * (j + 2)) as Real).sin() * 0.07
                        + (((i + j + 4) as Real) * 0.13).cos() * 0.03
                };
                h[[i, j]] = hval;
                h[[j, i]] = hval;

                let sval = if i == j {
                    1.5 + 0.04 * i as Real
                } else {
                    (((i + 3) * (j + 1)) as Real).cos() * 0.01
                };
                s[[i, j]] = sval;
                s[[j, i]] = sval;
            }
        }

        let mut u = s.clone();
        cholesky_upper_in_place(&mut u).unwrap();
        let reduced = reduce_generalized_to_standard(&h, &u).unwrap();

        let mut trd = reduced.clone();
        let mut d = vec![0.0; n];
        let mut e = vec![0.0; n - 1];
        let mut tau = vec![0.0; n - 1];
        dsytd2::dsytd2_lower_from(&mut trd, 0, &mut d, &mut e, &mut tau).unwrap();

        let mut q = Array2::<Real>::eye(n);
        dormtr::dormtr_left_lower_no_trans(&trd, &tau, &mut q).unwrap();

        let mut t = Array2::<Real>::zeros((n, n));
        for i in 0..n {
            t[[i, i]] = d[i];
            if i + 1 < n {
                t[[i + 1, i]] = e[i];
                t[[i, i + 1]] = e[i];
            }
        }

        let reconstructed = q.dot(&t).dot(&q.t().to_owned());
        let diff = &reconstructed - &reduced;
        let rel = diff.iter().map(|v| v * v).sum::<Real>().sqrt()
            / reduced.iter().map(|v| v * v).sum::<Real>().sqrt().max(1.0);

        assert!(
            rel < 1.0e-8,
            "unblocked reduction/backtransform reconstruction too large: {rel:.3e}"
        );
    }

    #[cfg(all(target_os = "macos", feature = "accelerate-eigensolver"))]
    #[test]
    fn test_accelerate_matches_pure_rust_dense_symmetric_case() {
        let n = 16usize;
        let mut matrix = Array2::zeros((n, n));
        for i in 0..n {
            for j in i..n {
                let value = if i == j {
                    3.0 + 0.19 * i as Real
                } else {
                    (((i + 2) * (j + 5)) as Real).sin() * 0.09
                        + (((i + j + 3) as Real) * 0.07).cos() * 0.04
                };
                matrix[[i, j]] = value;
                matrix[[j, i]] = value;
            }
        }

        let (pure_vals, pure_vecs) =
            super::super::symmetric_eigenpairs_upper_pure_rust(&matrix).unwrap();
        let (accelerate_vals, accelerate_vecs) =
            super::super::accelerate::symmetric_eigenpairs_upper_accelerate(&matrix).unwrap();

        let eval_diff = (&pure_vals - &accelerate_vals)
            .iter()
            .map(|value| value.abs())
            .fold(0.0, Real::max);
        let pure_vecs_abs = pure_vecs.mapv(Real::abs);
        let accelerate_vecs_abs = accelerate_vecs.mapv(Real::abs);
        let vec_diff = (&pure_vecs_abs - &accelerate_vecs_abs)
            .iter()
            .map(|value| value.abs())
            .fold(0.0, Real::max);

        assert!(
            eval_diff < 1.0e-10,
            "eigenvalue drift too large: {eval_diff:.3e}"
        );
        assert!(
            vec_diff < 1.0e-8,
            "eigenvector drift too large: {vec_diff:.3e}"
        );
    }
}
