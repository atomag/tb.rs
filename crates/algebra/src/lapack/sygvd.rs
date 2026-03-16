use crate::{Error, Real, Result};
use nalgebra::SymmetricEigen;
use ndarray::{s, Array1, Array2};

use super::{
    cholesky_upper_in_place, copy_symmetric_from_upper_into,
    reduce_generalized_to_standard_in_place, solve_left_triangular_in_place, to_array2, to_matrix,
};

pub(crate) struct SygvdSolver {
    n: usize,
    hmat: Array2<Real>,
    bmat: Array2<Real>,
    sort_order: Vec<usize>,
    sort_perm: Vec<usize>,
}

impl SygvdSolver {
    pub(crate) fn new(n: usize) -> Result<Self> {
        let mut solver = Self {
            n: 0,
            hmat: Array2::zeros((0, 0)),
            bmat: Array2::zeros((0, 0)),
            sort_order: Vec::new(),
            sort_perm: Vec::new(),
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
        if self.sort_order.len() < n {
            self.sort_order.resize(n, 0);
        }
        if self.sort_perm.len() < n {
            self.sort_perm.resize(n, 0);
        }
    }

    fn sort_eigendecomposition_in_place(
        &mut self,
        eigenvalues: &mut Array1<Real>,
        eigenvectors: &mut Array2<Real>,
    ) {
        let n = eigenvalues.len();
        if n <= 1 {
            return;
        }

        for (i, slot) in self.sort_order[..n].iter_mut().enumerate() {
            *slot = i;
        }
        self.sort_order[..n].sort_by(|&lhs, &rhs| eigenvalues[lhs].total_cmp(&eigenvalues[rhs]));

        for (new_idx, &old_idx) in self.sort_order[..n].iter().enumerate() {
            self.sort_perm[old_idx] = new_idx;
        }

        for i in 0..n {
            while self.sort_perm[i] != i {
                let j = self.sort_perm[i];
                if let Some(values) = eigenvalues.as_slice_mut() {
                    values.swap(i, j);
                } else {
                    let tmp = eigenvalues[i];
                    eigenvalues[i] = eigenvalues[j];
                    eigenvalues[j] = tmp;
                }
                for row in 0..eigenvectors.nrows() {
                    let tmp = eigenvectors[[row, i]];
                    eigenvectors[[row, i]] = eigenvectors[[row, j]];
                    eigenvectors[[row, j]] = tmp;
                }
                self.sort_perm.swap(i, j);
            }
        }
    }

    fn solve_in_place(&mut self) -> Result<(Array1<Real>, usize)> {
        cholesky_upper_in_place(&mut self.bmat)?;
        reduce_generalized_to_standard_in_place(&mut self.hmat, &self.bmat)?;

        let reduced = SymmetricEigen::new(to_matrix(&self.hmat));
        let mut eigenvalues = Array1::from_iter(reduced.eigenvalues.iter().copied());
        let mut eigenvectors = to_array2(reduced.eigenvectors);
        self.sort_eigendecomposition_in_place(&mut eigenvalues, &mut eigenvectors);

        self.hmat
            .slice_mut(s![.., ..self.n])
            .assign(&eigenvectors.slice(s![.., ..self.n]));
        solve_left_triangular_in_place(&self.bmat, self.hmat.view_mut(), true, false)?;

        Ok((eigenvalues, self.n))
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
    fn test_sygvd_reuses_workspace() {
        let solver = SygvdSolver::new(4).unwrap();
        assert_eq!(solver.hmat.dim(), (4, 4));
        assert_eq!(solver.bmat.dim(), (4, 4));
        assert_eq!(solver.sort_order.len(), 4);
        assert_eq!(solver.sort_perm.len(), 4);
    }

    #[test]
    fn test_sygvd_uses_upper_triangle_inputs() {
        let h_dirty = array![[1.0, 0.5], [999.0, 2.0]];
        let s_dirty = array![[1.0, 0.2], [999.0, 1.0]];
        let h_clean = array![[1.0, 0.5], [0.5, 2.0]];
        let s_clean = array![[1.0, 0.2], [0.2, 1.0]];

        let mut solver = SygvdSolver::new(2).unwrap();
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
