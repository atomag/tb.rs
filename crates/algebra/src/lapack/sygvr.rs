use crate::{Error, Real, Result};
use ndarray::{s, Array1, Array2};

use super::{
    copy_symmetric_from_upper_into, dlamch_safe_min, reduce_generalized_to_standard_in_place,
    solve_left_triangular_in_place,
};

pub(crate) struct SygvrSolver {
    n: usize,
    hmat: Array2<Real>,
    bmat: Array2<Real>,
    chole: Vec<Real>,
    syevr: super::syevr::SyevrWorkspace,
}

impl SygvrSolver {
    pub(crate) fn new(n: usize) -> Result<Self> {
        let mut solver = Self {
            n: 0,
            hmat: Array2::zeros((0, 0)),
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

        copy_symmetric_from_upper_into(hamiltonian, &mut self.hmat);
        copy_symmetric_from_upper_into(overlap, &mut self.bmat);
        let (eigenvalues, m) = self.solve_in_place()?;

        if eigenvalues.iter().any(|value| !value.is_finite())
            || self.hmat.iter().any(|value| !value.is_finite())
        {
            return Err(Error::Numerical(
                "generalized_eigenvalue: non-finite solution encountered".to_string(),
            ));
        }

        if m < n {
            self.hmat.slice_mut(s![.., m..]).fill(0.0);
        }

        Ok((eigenvalues, self.hmat.clone()))
    }

    fn ensure_capacity(&mut self, n: usize) {
        self.n = n;
        if self.hmat.dim() != (n, n) {
            self.hmat = Array2::zeros((n, n));
        }
        if self.bmat.dim() != (n, n) {
            self.bmat = Array2::zeros((n, n));
        }
        if self.chole.len() != n {
            self.chole.resize(n, 0.0);
        }
        self.syevr.ensure_capacity(n);
    }

    fn solve_in_place(&mut self) -> Result<(Array1<Real>, usize)> {
        super::cholesky_upper_in_place(&mut self.bmat)?;

        reduce_generalized_to_standard_in_place(&mut self.hmat, &self.bmat)?;

        for i in 0..self.n {
            self.chole[i] = self.bmat[[i, i]];
        }

        let solved = {
            let hmat = &mut self.hmat;
            self.syevr
                .solve_upper_all_vectors_fast(hmat, dlamch_safe_min())?
        };

        let reduced_eigenvalues = solved.eigenvalues.slice(s![..solved.m]).to_owned();
        let reduced_vectors = solved.eigenvectors.slice(s![.., ..solved.m]).to_owned();
        if std::env::var("CTB_DEBUG_PROJECTOR").is_ok() {
            // Match Fortran `sygvr`: snapshot `hmat` immediately after `syevr`,
            // before restoring the Cholesky diagonal and before the backtransform.
            super::store_last_sygvr_reduced_solution(
                &self.hmat,
                &reduced_eigenvalues,
                &reduced_vectors,
            );
        }

        self.hmat.fill(0.0);
        self.hmat
            .slice_mut(s![.., ..solved.m])
            .assign(&reduced_vectors);
        solve_left_triangular_in_place(
            &self.bmat,
            self.hmat.slice_mut(s![.., ..solved.m]),
            true,
            false,
        )?;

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

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_sygvr_reuses_tblite_style_workspace() {
        let solver = SygvrSolver::new(4).unwrap();
        assert_eq!(solver.hmat.dim(), (4, 4));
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
