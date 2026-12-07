use crate::error::Error;
use crate::lapack::{
    GeneralizedEigenAlgorithm, GeneralizedEigenSolver as LapackGeneralizedEigenSolver,
};
use ndarray::{Array1, Array2};

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum ScfEigensolver {
    Sygvr,
    #[default]
    Sygvd,
}

impl ScfEigensolver {
    fn algorithm(self) -> GeneralizedEigenAlgorithm {
        match self {
            Self::Sygvr => GeneralizedEigenAlgorithm::Sygvr,
            Self::Sygvd => GeneralizedEigenAlgorithm::Sygvd,
        }
    }

    fn debug_name(self) -> &'static str {
        match self {
            Self::Sygvr => "sygvr",
            Self::Sygvd => "sygvd",
        }
    }

    pub(crate) fn supports_index_range(self, enabled: bool) -> bool {
        enabled && matches!(self, Self::Sygvr | Self::Sygvd)
    }

    pub(crate) fn index_range_is_profitable(self, iu: usize, ncols: usize) -> bool {
        match self {
            Self::Sygvr => iu < ncols && iu.saturating_mul(4) <= ncols.saturating_mul(3),
            Self::Sygvd => iu < ncols,
        }
    }

    pub(crate) fn thermal_vector_frontier(self) -> usize {
        match self {
            Self::Sygvr => 16,
            Self::Sygvd => 8,
        }
    }
}

pub struct GeneralizedEigenSolver {
    algorithm: ScfEigensolver,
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
    solve_generalized_eigenvalue_with_solver(hamiltonian, overlap, ScfEigensolver::default())
}

pub fn solve_generalized_eigenvalue_with_solver(
    hamiltonian: &Array2<f64>,
    overlap: &Array2<f64>,
    solver: ScfEigensolver,
) -> Result<(Array1<f64>, Array2<f64>)> {
    let (eigs, coeffs) = crate::lapack::solve_generalized_eigenvalue_with_algorithm(
        hamiltonian,
        overlap,
        solver.algorithm(),
    )?;

    debug_solver_report_if_requested(solver, hamiltonian, overlap, &coeffs, &eigs);
    Ok((eigs, coeffs))
}

impl GeneralizedEigenSolver {
    /// Share the immutable prepared overlap; iterative solve work remains private.
    pub(crate) fn fork_prepared(&self) -> Result<Self> {
        Ok(Self {
            algorithm: self.algorithm,
            inner: self.inner.fork_prepared()?,
        })
    }

    pub(crate) fn release_preparation_storage(&mut self) -> Result<()> {
        self.inner.release_preparation_storage()
    }

    pub fn new(n: usize) -> Result<Self> {
        Self::with_algorithm(n, ScfEigensolver::default())
    }

    pub fn with_algorithm(n: usize, algorithm: ScfEigensolver) -> Result<Self> {
        Ok(Self {
            algorithm,
            inner: LapackGeneralizedEigenSolver::new(n, algorithm.algorithm())?,
        })
    }

    pub fn solve(
        &mut self,
        hamiltonian: &Array2<f64>,
        overlap: &Array2<f64>,
    ) -> Result<(Array1<f64>, Array2<f64>)> {
        let (eigs, coeffs) = self.inner.solve(hamiltonian, overlap)?;

        debug_solver_report_if_requested(self.algorithm, hamiltonian, overlap, &coeffs, &eigs);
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

        debug_solver_report_if_requested(
            self.algorithm,
            hamiltonian,
            overlap,
            eigenvectors,
            eigenvalues,
        );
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
        let hamiltonian_before = solver_debug_enabled().then(|| hamiltonian.clone());
        self.inner
            .solve_into_prepared_in_place(hamiltonian, eigenvalues, eigenvectors)?;

        if let Some(hamiltonian_before) = hamiltonian_before.as_ref() {
            print_solver_debug_report(
                self.algorithm,
                hamiltonian_before,
                overlap,
                eigenvectors,
                eigenvalues,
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
        let hamiltonian_before = solver_debug_enabled().then(|| hamiltonian.clone());
        self.inner
            .solve_values_into_prepared_in_place(hamiltonian, eigenvalues)?;

        if let Some(hamiltonian_before) = hamiltonian_before.as_ref() {
            print_solver_debug_report(
                self.algorithm,
                hamiltonian_before,
                overlap,
                hamiltonian,
                eigenvalues,
            );
        }
        Ok(())
    }

    pub fn solve_values_up_to_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<f64>,
        overlap: &Array2<f64>,
        eigenvalues: &mut Array1<f64>,
        iu: usize,
    ) -> Result<()> {
        let hamiltonian_before = solver_debug_enabled().then(|| hamiltonian.clone());
        self.inner
            .solve_values_up_to_prepared_in_place(hamiltonian, eigenvalues, iu)?;

        if let Some(hamiltonian_before) = hamiltonian_before.as_ref() {
            print_solver_debug_report(
                self.algorithm,
                hamiltonian_before,
                overlap,
                hamiltonian,
                eigenvalues,
            );
        }
        Ok(())
    }

    pub fn solve_values_up_to_selected_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<f64>,
        overlap: &Array2<f64>,
        eigenvalues: &mut Array1<f64>,
        iu: usize,
        vector_selector: &mut dyn FnMut(&[f64], usize) -> usize,
    ) -> Result<usize> {
        let hamiltonian_before = solver_debug_enabled().then(|| hamiltonian.clone());
        let accepted = self.inner.solve_values_up_to_selected_prepared_in_place(
            hamiltonian,
            eigenvalues,
            iu,
            vector_selector,
        )?;

        if let Some(hamiltonian_before) = hamiltonian_before.as_ref() {
            print_solver_debug_report(
                self.algorithm,
                hamiltonian_before,
                overlap,
                hamiltonian,
                eigenvalues,
            );
        }
        Ok(accepted)
    }

    pub(crate) fn solve_standard_values_into_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<f64>,
        eigenvalues: &mut Array1<f64>,
    ) -> Result<()> {
        self.inner
            .solve_standard_values_into_prepared_in_place(hamiltonian, eigenvalues)?;
        Ok(())
    }
}

fn solver_debug_enabled() -> bool {
    diagnostic_env_var_os!("TB_DEBUG_SOLVER").is_some()
}

fn debug_solver_report_if_requested(
    algorithm: ScfEigensolver,
    hamiltonian: &Array2<f64>,
    overlap: &Array2<f64>,
    coeffs: &Array2<f64>,
    eigenvalues: &Array1<f64>,
) {
    if solver_debug_enabled() {
        print_solver_debug_report(algorithm, hamiltonian, overlap, coeffs, eigenvalues);
    }
}

fn print_solver_debug_report(
    algorithm: ScfEigensolver,
    hamiltonian: &Array2<f64>,
    overlap: &Array2<f64>,
    coeffs: &Array2<f64>,
    eigenvalues: &Array1<f64>,
) {
    let ortho_err = check_orthonormality(coeffs, overlap);
    let residual = check_generalized_residual(hamiltonian, overlap, coeffs, eigenvalues);
    let first_eval = eigenvalues.get(0).copied().unwrap_or(0.0);
    eprintln!(
        "DBG_SCF_SOLVER alg={} ortho={:.12e} residual={:.12e} eval1={:.12e} n={}",
        algorithm.debug_name(),
        ortho_err,
        residual,
        first_eval,
        coeffs.nrows()
    );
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
    assert_eq!(
        coeffs.ncols(),
        eigenvalues.len(),
        "generalized residual eigenvalue count mismatch"
    );
    let hc = hamiltonian.dot(coeffs);
    let mut sce = overlap.dot(coeffs);
    for col in 0..sce.ncols() {
        let eval = eigenvalues[col];
        for row in 0..sce.nrows() {
            sce[[row, col]] *= eval;
        }
    }
    (hc - sce).mapv(|x| x.abs()).sum()
}

#[cfg(test)]
mod tests {
    #![allow(dead_code)]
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
    fn test_solve_generalized_eigenvalue_orthonormal_sorted_from_upper_triangle() {
        {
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
        {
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
    fn test_tio2_prepared_solvers_match_direct_and_ignore_dirty_lower_triangle() {
        {
            let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            path.push("../../tests/parity_systems/TiO2_rutile.poscar");
            let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
            let basis = BasisSet::new_gfn2(&structure).unwrap();
            let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
            let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).unwrap();
            let geometry = geometry.as_problem();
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

            let mut prepared_solver =
                GeneralizedEigenSolver::with_algorithm(overlap.nrows(), ScfEigensolver::Sygvr).unwrap();
            prepared_solver.prepare_overlap(overlap).unwrap();
            let mut fock_prepared = fock.clone();
            let mut vals_prepared = Array1::zeros(fock.nrows());
            prepared_solver
                .solve_values_into_prepared_in_place(&mut fock_prepared, overlap, &mut vals_prepared)
                .unwrap();

            let mut prepared_solver_gvd =
                GeneralizedEigenSolver::with_algorithm(overlap.nrows(), ScfEigensolver::Sygvd).unwrap();
            prepared_solver_gvd.prepare_overlap(overlap).unwrap();
            let mut fock_prepared_gvd = fock.clone();
            let mut vals_prepared_gvd = Array1::zeros(fock.nrows());
            prepared_solver_gvd
                .solve_values_into_prepared_in_place(
                    &mut fock_prepared_gvd,
                    overlap,
                    &mut vals_prepared_gvd,
                )
                .unwrap();

            let eval_diff_gvr = vals_direct_gvr
                .iter()
                .zip(vals_prepared.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let eval_diff_gvd = vals_direct_gvd
                .iter()
                .zip(vals_prepared_gvd.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);

            let vec_diff_gvr = (&vecs_direct_gvr.mapv(f64::abs) - &fock_prepared.mapv(f64::abs))
                .iter()
                .map(|x| x.abs())
                .fold(0.0_f64, f64::max);
            let vec_diff_gvd = (&vecs_direct_gvd.mapv(f64::abs) - &fock_prepared_gvd.mapv(f64::abs))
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
        {
            let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            path.push("../../tests/parity_systems/TiO2_rutile.poscar");
            let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
            let basis = BasisSet::new_gfn2(&structure).unwrap();
            let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
            let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).unwrap();
            let geometry = geometry.as_problem();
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

            let mut clean_solver = GeneralizedEigenSolver::new(overlap.nrows()).unwrap();
            clean_solver.prepare_overlap(overlap).unwrap();
            let mut clean = fock.clone();
            let mut clean_vals = Array1::zeros(fock.nrows());
            clean_solver
                .solve_values_into_prepared_in_place(&mut clean, overlap, &mut clean_vals)
                .unwrap();

            let mut dirty = fock.clone();
            for col in 0..dirty.ncols() {
                for row in (col + 1)..dirty.nrows() {
                    dirty[[row, col]] = 10_000.0 + 17.0 * row as f64 + 29.0 * col as f64;
                }
            }
            let mut dirty_solver = GeneralizedEigenSolver::new(overlap.nrows()).unwrap();
            dirty_solver.prepare_overlap(overlap).unwrap();
            let mut dirty_vals = Array1::zeros(fock.nrows());
            dirty_solver
                .solve_values_into_prepared_in_place(&mut dirty, overlap, &mut dirty_vals)
                .unwrap();

            let eval_diff = clean_vals
                .iter()
                .zip(dirty_vals.iter())
                .map(|(lhs, rhs)| (lhs - rhs).abs())
                .fold(0.0_f64, f64::max);
            let vec_diff = (&clean.mapv(f64::abs) - &dirty.mapv(f64::abs))
                .iter()
                .map(|value| value.abs())
                .fold(0.0_f64, f64::max);

            assert!(
                eval_diff < 1.0e-8,
                "dirty lower triangle changed prepared eigenvalues: {eval_diff:e}"
            );
            assert!(
                vec_diff < 1.0e-6,
                "dirty lower triangle changed prepared eigenvectors: {vec_diff:e}"
            );
        }
    }
}
