use crate::{Error, Real, Result};
use ndarray::{s, Array1, Array2};

use super::{
    dlamch_safe_min, reduce_generalized_to_standard, solve_left_triangular, symmetric_from_upper,
};

pub(crate) struct SygvrSolver {
    n: usize,
    bmat: Array2<Real>,
    chole: Vec<Real>,
    syevr: super::syevr::SyevrWorkspace,
}

impl SygvrSolver {
    pub(crate) fn new(n: usize) -> Result<Self> {
        let mut solver = Self {
            n: 0,
            bmat: Array2::zeros((0, 0)),
            chole: Vec::new(),
            syevr: super::syevr::SyevrWorkspace::new(n)?,
        };
        solver.ensure_capacity(n);
        Ok(solver)
    }

    pub(crate) fn solve(
        &mut self,
        hamiltonian: &Array2<Real>,
        overlap: &Array2<Real>,
    ) -> Result<(Array1<Real>, Array2<Real>)> {
        validate_inputs(hamiltonian, overlap)?;
        let n = hamiltonian.nrows();
        self.ensure_capacity(n);

        let mut hmat = symmetric_from_upper(hamiltonian);
        let smat = symmetric_from_upper(overlap);
        let (eigenvalues, m) = self.solve_in_place(&mut hmat, &smat)?;

        if eigenvalues.iter().any(|value| !value.is_finite())
            || hmat.iter().any(|value| !value.is_finite())
        {
            return Err(Error::Numerical(
                "generalized_eigenvalue: non-finite solution encountered".to_string(),
            ));
        }

        if m < n {
            hmat.slice_mut(s![.., m..]).fill(0.0);
        }

        Ok((eigenvalues, hmat))
    }

    fn ensure_capacity(&mut self, n: usize) {
        self.n = n;
        if self.bmat.dim() != (n, n) {
            self.bmat = Array2::zeros((n, n));
        }
        if self.chole.len() != n {
            self.chole.resize(n, 0.0);
        }
        self.syevr.ensure_capacity(n);
    }

    fn solve_in_place(
        &mut self,
        hmat: &mut Array2<Real>,
        smat: &Array2<Real>,
    ) -> Result<(Array1<Real>, usize)> {
        self.bmat.assign(smat);
        super::cholesky_upper_in_place(&mut self.bmat)?;

        let reduced = reduce_generalized_to_standard(hmat, &self.bmat)?;
        hmat.assign(&reduced);

        for i in 0..self.n {
            self.chole[i] = self.bmat[[i, i]];
        }
        copy_cholesky_to_other_triangle(hmat, &self.bmat);

        let solved = self
            .syevr
            .solve_upper_all_vectors(hmat, dlamch_safe_min())?;

        let reduced_eigenvalues = solved.eigenvalues.slice(s![..solved.m]).to_owned();
        let reduced_vectors = solved.eigenvectors.slice(s![.., ..solved.m]).to_owned();
        if std::env::var("CTB_DEBUG_PROJECTOR").is_ok() {
            // Match Fortran `sygvr`: snapshot `hmat` immediately after `syevr`,
            // before restoring the Cholesky diagonal and before the backtransform.
            super::store_last_sygvr_reduced_solution(hmat, &reduced_eigenvalues, &reduced_vectors);
        }

        for i in 0..self.n {
            hmat[[i, i]] = self.chole[i];
        }
        // Match tblite's `sygvr` backtransform dataflow: after staging `U^T` into the
        // opposite triangle of `hmat`, solve with the lower-triangular view and `trans='T'`.
        let coeffs = solve_left_triangular(hmat, &reduced_vectors, false, true)?;

        hmat.fill(0.0);
        hmat.slice_mut(s![.., ..solved.m]).assign(&coeffs);

        Ok((solved.eigenvalues, solved.m))
    }
}

fn validate_inputs(hamiltonian: &Array2<Real>, overlap: &Array2<Real>) -> Result<()> {
    if hamiltonian.nrows() != hamiltonian.ncols() || overlap.nrows() != overlap.ncols() {
        return Err(Error::InvalidInput(
            "generalized_eigenvalue: input matrices must be square".to_string(),
        ));
    }
    if hamiltonian.nrows() != overlap.nrows() {
        return Err(Error::InvalidInput(
            "generalized_eigenvalue: Hamiltonian and overlap matrix dimensions mismatch"
                .to_string(),
        ));
    }
    Ok(())
}

fn copy_cholesky_to_other_triangle(target: &mut Array2<Real>, upper_factor: &Array2<Real>) {
    let n = upper_factor.nrows();
    for j in 0..n {
        for i in (j + 1)..n {
            target[[i, j]] = upper_factor[[j, i]];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_sygvr_reuses_tblite_style_workspace() {
        let solver = SygvrSolver::new(4).unwrap();
        assert_eq!(solver.bmat.dim(), (4, 4));
        assert_eq!(solver.chole.len(), 4);
    }

    #[test]
    fn test_sygvr_uses_upper_triangle_inputs() {
        let h_dirty = array![[1.0, 0.5], [999.0, 2.0]];
        let s_dirty = array![[1.0, 0.2], [999.0, 1.0]];
        let h_clean = array![[1.0, 0.5], [0.5, 2.0]];
        let s_clean = array![[1.0, 0.2], [0.2, 1.0]];

        let mut solver = SygvrSolver::new(2).unwrap();
        let (vals_dirty, vecs_dirty) = solver.solve(&h_dirty, &s_dirty).unwrap();
        let (vals_clean, vecs_clean) = solver.solve(&h_clean, &s_clean).unwrap();

        for i in 0..2 {
            assert!((vals_dirty[i] - vals_clean[i]).abs() < 1e-12);
        }
        for i in 0..2 {
            for j in 0..2 {
                assert!((vecs_dirty[[i, j]].abs() - vecs_clean[[i, j]].abs()).abs() < 1e-10);
            }
        }
    }
}
