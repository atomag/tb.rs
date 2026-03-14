//! LAPACK-flavoured `dsyevr` workspace and wrapper.

use crate::{Error, Real, Result};
use ndarray::{Array1, Array2};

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
    runtime: cubecl_backend::SymmetricEigenRuntime,
}

impl SyevrWorkspace {
    pub(crate) fn new(n: usize) -> Result<Self> {
        let mut workspace = Self {
            n: 0,
            work: Vec::new(),
            iwork: Vec::new(),
            isuppz: Vec::new(),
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
    }

    pub(crate) fn solve(
        &mut self,
        matrix: &mut Array2<Real>,
        jobz: Jobz,
        range: RangeRequest,
        uplo: Uplo,
        abstol: Real,
    ) -> Result<SyevrResult> {
        let n = matrix.nrows();
        if n != matrix.ncols() {
            return Err(Error::InvalidInput(
                "syevr: matrix must be square".to_string(),
            ));
        }
        self.ensure_capacity(n);

        let solver_matrix = symmetric_from_triangle(matrix, uplo);
        let solved = self.runtime.symmetric_eigensystem(
            &solver_matrix,
            matches!(jobz, Jobz::Vecs),
            abstol,
        )?;
        overwrite_active_triangle(matrix, &solved.work_matrix, uplo);
        let indices = select_indices(solved.eigenvalues.as_slice().unwrap(), range)?;
        let m = indices.len();

        self.work[0] = query_lwork(
            n,
            match uplo {
                Uplo::Upper => 'U',
                Uplo::Lower => 'L',
            },
        ) as Real;
        self.iwork[0] = query_liwork(n) as i32;
        self.isuppz.fill(0);

        let mut eigenvalues = Vec::with_capacity(m);
        for &index in &indices {
            eigenvalues.push(solved.eigenvalues[index]);
        }

        let (eigenvectors, isuppz) = if matches!(jobz, Jobz::Vecs) {
            let mut eigenvectors = Array2::zeros((n, m));
            let mut isuppz = vec![0; 2 * m];
            for (col, &source) in indices.iter().enumerate() {
                eigenvectors
                    .column_mut(col)
                    .assign(&solved.eigenvectors.column(source));
                if 2 * source + 1 < solved.isuppz.len() {
                    isuppz[2 * col] = solved.isuppz[2 * source];
                    isuppz[2 * col + 1] = solved.isuppz[2 * source + 1];
                } else {
                    isuppz[2 * col] = 1;
                    isuppz[2 * col + 1] = n as i32;
                }
            }
            self.isuppz[..(2 * m)].copy_from_slice(&isuppz);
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

    pub(crate) fn solve_upper_all_vectors(
        &mut self,
        matrix: &mut Array2<Real>,
        abstol: Real,
    ) -> Result<SyevrResult> {
        self.solve(matrix, Jobz::Vecs, RangeRequest::All, Uplo::Upper, abstol)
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

fn symmetric_from_triangle(matrix: &Array2<Real>, uplo: Uplo) -> Array2<Real> {
    let n = matrix.nrows();
    let mut out = matrix.to_owned();
    match uplo {
        Uplo::Upper => {
            for j in 0..n {
                for i in (j + 1)..n {
                    out[[i, j]] = out[[j, i]];
                }
            }
        }
        Uplo::Lower => {
            for i in 0..n {
                for j in (i + 1)..n {
                    out[[i, j]] = out[[j, i]];
                }
            }
        }
    }
    out
}

fn overwrite_active_triangle(target: &mut Array2<Real>, source: &Array2<Real>, uplo: Uplo) {
    debug_assert_eq!(target.dim(), source.dim());
    let n = target.nrows();
    match uplo {
        Uplo::Upper => {
            for j in 0..n {
                for i in 0..=j {
                    target[[i, j]] = source[[i, j]];
                }
            }
        }
        Uplo::Lower => {
            for i in 0..n {
                for j in 0..=i {
                    target[[i, j]] = source[[i, j]];
                }
            }
        }
    }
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
            )
            .unwrap();
        assert_eq!(solved.m, 2);
        assert!((solved.eigenvalues[0] - 2.0).abs() < 1e-12);
        assert!((solved.eigenvalues[1] - 3.0).abs() < 1e-12);
        assert_eq!(solved.isuppz.len(), 4);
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
            )
            .unwrap();

        assert_eq!(matrix[[0, 1]], upper_before[0]);
        assert_eq!(matrix[[0, 2]], upper_before[1]);
        assert_eq!(matrix[[1, 2]], upper_before[2]);
        assert_eq!(matrix[[2, 0]], 0.0);
    }
}
