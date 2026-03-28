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
    use crate::basis::BasisSet;
    use crate::lapack::{solve_generalized_eigenvalue_sygvd, solve_generalized_eigenvalue_sygvr};
    use crate::scf::fock::build_fock_matrix;
    use crate::scf::geometry::build_scf_geometry_cache;
    use crate::scf::guess::{initial_guess_sad, reference_electron_count};
    use crate::scf::spin::validate_spin_occupation_model;
    use crate::xtb::h0::CoreHamiltonian;
    use mctc::io::{read_structure, CoordinateUnit};
    use ndarray::array;
    use std::path::PathBuf;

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

    #[test]
    fn test_tio2_first_step_prepared_solver_matches_direct_solver() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        let overlap = &geometry.integrals.overlap;
        let fock = build_fock_matrix(
            &h0,
            &geometry.h0_matrix,
            &wfn,
            overlap,
            &structure,
            &basis,
            &geometry.integrals,
        )
        .unwrap();

        let (vals_direct_gvr, vecs_direct_gvr) =
            solve_generalized_eigenvalue_sygvr(&fock, overlap).unwrap();
        let (vals_direct_gvd, vecs_direct_gvd) =
            solve_generalized_eigenvalue_sygvd(&fock, overlap).unwrap();

        let mut prepared_solver = GeneralizedEigenSolver::new(overlap.nrows()).unwrap();
        prepared_solver.prepare_overlap(overlap).unwrap();
        let mut fock_prepared = fock.clone();
        let mut vals_prepared = Array1::zeros(fock.nrows());
        prepared_solver
            .solve_values_into_prepared_in_place(&mut fock_prepared, overlap, &mut vals_prepared)
            .unwrap();

        let eval_diff_gvr = vals_direct_gvr
            .iter()
            .zip(vals_prepared.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let eval_diff_gvd = vals_direct_gvd
            .iter()
            .zip(vals_prepared.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        let vec_diff_gvr = (&vecs_direct_gvr.mapv(f64::abs) - &fock_prepared.mapv(f64::abs))
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);
        let vec_diff_gvd = (&vecs_direct_gvd.mapv(f64::abs) - &fock_prepared.mapv(f64::abs))
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);

        assert!(
            eval_diff_gvr < 1.0e-8,
            "prepared solver eigenvalues drift from direct sygvr: {eval_diff_gvr:e}"
        );
        assert!(
            vec_diff_gvr < 1.0e-6,
            "prepared solver eigenvectors drift from direct sygvr: {vec_diff_gvr:e}"
        );
        assert!(
            eval_diff_gvd < 1.0e-8,
            "prepared solver eigenvalues drift from sygvd: {eval_diff_gvd:e}"
        );
        assert!(
            vec_diff_gvd < 1.0e-6,
            "prepared solver eigenvectors drift from sygvd: {vec_diff_gvd:e}"
        );
    }
}
