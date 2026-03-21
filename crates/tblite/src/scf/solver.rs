use crate::error::Error;
use crate::lapack::{
    GeneralizedEigenAlgorithm, GeneralizedEigenSolver as LapackGeneralizedEigenSolver,
};
use ndarray::{Array1, Array2};

pub type Result<T> = std::result::Result<T, Error>;

pub struct GeneralizedEigenSolver {
    inner: LapackGeneralizedEigenSolver,
}

/// Solve generalized eigenvalue problem H*C = S*C*E
///
/// Returns: (eigenvalues, eigenvectors)
/// - eigenvalues: sorted in ascending order
/// - eigenvectors: columns are eigenvectors, normalized such that C^T * S * C = I
pub fn solve_generalized_eigenvalue(
    hamiltonian: &Array2<f64>,
    overlap: &Array2<f64>,
) -> Result<(Array1<f64>, Array2<f64>)> {
    let (eigs, coeffs) = crate::lapack::solve_generalized_eigenvalue(hamiltonian, overlap)?;

    if std::env::var("CTB_DEBUG_SOLVER").is_ok() {
        let ortho_err = check_orthonormality(&coeffs, overlap);
        let residual = check_generalized_residual(hamiltonian, overlap, &coeffs, &eigs);
        let first_eval = eigs.get(0).copied().unwrap_or(0.0);
        eprintln!(
            "DBG_SCF_SOLVER alg=sygvr ortho={:.12e} residual={:.12e} eval1={:.12e} n={}",
            ortho_err,
            residual,
            first_eval,
            coeffs.nrows()
        );
    }
    Ok((eigs, coeffs))
}

impl GeneralizedEigenSolver {
    pub fn new(n: usize) -> Result<Self> {
        Ok(Self {
            inner: LapackGeneralizedEigenSolver::new(n, GeneralizedEigenAlgorithm::Sygvr)?,
        })
    }

    pub fn solve(
        &mut self,
        hamiltonian: &Array2<f64>,
        overlap: &Array2<f64>,
    ) -> Result<(Array1<f64>, Array2<f64>)> {
        let (eigs, coeffs) = self.inner.solve(hamiltonian, overlap)?;

        if std::env::var("CTB_DEBUG_SOLVER").is_ok() {
            let ortho_err = check_orthonormality(&coeffs, overlap);
            let residual = check_generalized_residual(hamiltonian, overlap, &coeffs, &eigs);
            let first_eval = eigs.get(0).copied().unwrap_or(0.0);
            eprintln!(
                "DBG_SCF_SOLVER alg=sygvr ortho={:.12e} residual={:.12e} eval1={:.12e} n={}",
                ortho_err,
                residual,
                first_eval,
                coeffs.nrows()
            );
        }
        Ok((eigs, coeffs))
    }

    pub fn solve_into(
        &mut self,
        hamiltonian: &Array2<f64>,
        overlap: &Array2<f64>,
        eigenvalues: &mut Array1<f64>,
        eigenvectors: &mut Array2<f64>,
    ) -> Result<()> {
        self.inner
            .solve_into(hamiltonian, overlap, eigenvalues, eigenvectors)?;

        if std::env::var("CTB_DEBUG_SOLVER").is_ok() {
            let ortho_err = check_orthonormality(eigenvectors, overlap);
            let residual =
                check_generalized_residual(hamiltonian, overlap, eigenvectors, eigenvalues);
            let first_eval = eigenvalues.get(0).copied().unwrap_or(0.0);
            eprintln!(
                "DBG_SCF_SOLVER alg=sygvr ortho={:.12e} residual={:.12e} eval1={:.12e} n={}",
                ortho_err,
                residual,
                first_eval,
                eigenvectors.nrows()
            );
        }
        Ok(())
    }

    pub fn prepare_overlap(&mut self, overlap: &Array2<f64>) -> Result<()> {
        self.inner.prepare_overlap(overlap)?;
        Ok(())
    }

    pub fn solve_into_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<f64>,
        overlap: &Array2<f64>,
        eigenvalues: &mut Array1<f64>,
        eigenvectors: &mut Array2<f64>,
    ) -> Result<()> {
        self.inner
            .solve_into_prepared_in_place(hamiltonian, eigenvalues, eigenvectors)?;

        if std::env::var("CTB_DEBUG_SOLVER").is_ok() {
            let ortho_err = check_orthonormality(eigenvectors, overlap);
            let residual =
                check_generalized_residual(hamiltonian, overlap, eigenvectors, eigenvalues);
            let first_eval = eigenvalues.get(0).copied().unwrap_or(0.0);
            eprintln!(
                "DBG_SCF_SOLVER alg=sygvr ortho={:.12e} residual={:.12e} eval1={:.12e} n={}",
                ortho_err,
                residual,
                first_eval,
                eigenvectors.nrows()
            );
        }
        Ok(())
    }

    pub fn solve_values_into_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<f64>,
        overlap: &Array2<f64>,
        eigenvalues: &mut Array1<f64>,
    ) -> Result<()> {
        let hamiltonian_before = if std::env::var("CTB_DEBUG_SOLVER").is_ok() {
            Some(hamiltonian.clone())
        } else {
            None
        };
        self.inner
            .solve_values_into_prepared_in_place(hamiltonian, eigenvalues)?;

        if std::env::var("CTB_DEBUG_SOLVER").is_ok() {
            let ortho_err = check_orthonormality(hamiltonian, overlap);
            let residual = hamiltonian_before
                .as_ref()
                .map(|h_before| {
                    check_generalized_residual(h_before, overlap, hamiltonian, eigenvalues)
                })
                .unwrap_or(0.0);
            let first_eval = eigenvalues.get(0).copied().unwrap_or(0.0);
            eprintln!(
                "DBG_SCF_SOLVER alg=sygvr ortho={:.12e} residual={:.12e} eval1={:.12e} n={}",
                ortho_err,
                residual,
                first_eval,
                hamiltonian.nrows()
            );
        }
        Ok(())
    }
}

/// Check orthonormality of MO coefficients
/// C^T * S * C should be identity
pub fn check_orthonormality(coeffs: &Array2<f64>, overlap: &Array2<f64>) -> f64 {
    let ct_s_c = coeffs.t().dot(overlap).dot(coeffs);
    let identity: Array2<f64> = Array2::eye(ct_s_c.nrows());
    (ct_s_c - identity).mapv(|x| x.abs()).sum()
}

pub fn check_generalized_residual(
    hamiltonian: &Array2<f64>,
    overlap: &Array2<f64>,
    coeffs: &Array2<f64>,
    eigenvalues: &Array1<f64>,
) -> f64 {
    let hc = hamiltonian.dot(coeffs);
    let mut ce = coeffs.clone();
    let ncols = ce.ncols().min(eigenvalues.len());
    for col in 0..ncols {
        let eval = eigenvalues[col];
        for row in 0..ce.nrows() {
            ce[[row, col]] *= eval;
        }
    }
    let sce = overlap.dot(&ce);
    (hc - sce).mapv(|x| x.abs()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_solve_generalized_eigenvalue() {
        // Simple 2x2 test case
        let h = array![[1.0, 0.5], [0.5, 2.0]];
        let s = array![[1.0, 0.2], [0.2, 1.0]];

        let (eigvals, eigvecs) = solve_generalized_eigenvalue(&h, &s).unwrap();

        // Check eigenvalues are sorted
        assert!(eigvals[0] < eigvals[1]);

        // Check orthonormality
        let ortho = check_orthonormality(&eigvecs, &s);
        assert!(ortho < 1e-10, "Orthonormality check failed: {}", ortho);
    }

    #[test]
    fn test_solve_generalized_eigenvalue_rejects_indefinite_overlap() {
        let h = array![[0.9, 0.2], [0.2, 1.4]];
        let s = array![[1.0, 1.000000000001], [1.000000000001, 1.0]];

        let error = solve_generalized_eigenvalue(&h, &s).unwrap_err();
        assert!(
            error.to_string().contains("SPD"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn test_solve_generalized_eigenvalue_uses_upper_triangle() {
        let h = array![[1.0, 0.5], [1234.0, 2.0]];
        let s = array![[1.0, 0.2], [9999.0, 1.0]];

        let (eigvals, eigvecs) = solve_generalized_eigenvalue(&h, &s).unwrap();
        assert!(eigvals[0] < eigvals[1]);

        let s_sym = array![[1.0, 0.2], [0.2, 1.0]];
        let ortho = check_orthonormality(&eigvecs, &s_sym);
        assert!(
            ortho < 1e-8,
            "upper-triangle orthonormality check failed: {}",
            ortho
        );
    }

    #[test]
    fn test_orthonormality() {
        // Test with identity overlap (should be orthonormal)
        let coeffs = array![[1.0, 0.0], [0.0, 1.0]];
        let s = Array2::eye(2);

        let ortho = check_orthonormality(&coeffs, &s);
        assert!(ortho < 1e-10);
    }
}
