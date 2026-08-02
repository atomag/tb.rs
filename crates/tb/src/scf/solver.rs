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

    pub(crate) fn supports_index_range(self) -> bool {
        matches!(self, Self::Sygvr | Self::Sygvd)
            && std::env::var_os("TB_DISABLE_RANGE_I_SCF").is_none()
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

    pub(crate) fn reduce_prepared_symmetric_in_place(
        &mut self,
        matrix: &mut Array2<f64>,
    ) -> Result<()> {
        self.inner.reduce_prepared_symmetric_in_place(matrix)?;
        Ok(())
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

    pub(crate) fn solve_standard_values_up_to_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<f64>,
        eigenvalues: &mut Array1<f64>,
        iu: usize,
    ) -> Result<()> {
        self.inner
            .solve_standard_values_up_to_prepared_in_place(hamiltonian, eigenvalues, iu)?;
        Ok(())
    }

    pub(crate) fn solve_standard_values_up_to_selected_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<f64>,
        eigenvalues: &mut Array1<f64>,
        iu: usize,
        vector_selector: &mut dyn FnMut(&[f64], usize) -> usize,
    ) -> Result<usize> {
        self.inner
            .solve_standard_values_up_to_selected_prepared_in_place(
                hamiltonian,
                eigenvalues,
                iu,
                vector_selector,
            )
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
    use super::*;
    use crate::basis::BasisSet;
    use crate::lapack::{solve_generalized_eigenvalue_sygvd, solve_generalized_eigenvalue_sygvr};
    use crate::scf::fock::build_fock_matrix;
    use crate::scf::geometry::build_scf_geometry_cache;
    use crate::scf::guess::{initial_guess_sad, reference_electron_count};
    use crate::scf::spin::validate_spin_occupation_model;
    use crate::xtb::h0::CoreHamiltonian;
    use mctc::io::{read_structure, CoordinateUnit};
    use ndarray::{array, ArrayView1};
    use serde::{Deserialize, Serialize};
    use std::fs;
    use std::path::PathBuf;

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct MatrixFixture {
        rows: usize,
        cols: usize,
        data: Vec<f64>,
    }

    impl MatrixFixture {
        fn to_array2(&self) -> Array2<f64> {
            Array2::from_shape_vec((self.rows, self.cols), self.data.clone())
                .expect("fixture matrix shape must be valid")
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct CeCl3SolverFixture {
        structure_path: String,
        iteration: usize,
        spin: usize,
        overlap: MatrixFixture,
        fock: MatrixFixture,
        occupations: Vec<f64>,
        reference_eigenvalues: Vec<f64>,
        reference_density: MatrixFixture,
        reference_orbital_index: usize,
        reference_orbital_projector: MatrixFixture,
    }

    fn reconstruct_density(coeff: &Array2<f64>, occupations: &[f64]) -> Array2<f64> {
        let mut scaled = coeff.clone();
        for col in 0..scaled.ncols().min(occupations.len()) {
            let occupation = occupations[col];
            for row in 0..scaled.nrows() {
                scaled[[row, col]] *= occupation;
            }
        }
        scaled.dot(&coeff.t())
    }

    fn orbital_projector(coeff: ArrayView1<'_, f64>) -> Array2<f64> {
        let n = coeff.len();
        Array2::from_shape_fn((n, n), |(row, col)| coeff[row] * coeff[col])
    }

    fn max_abs_diff(lhs: &Array2<f64>, rhs: &Array2<f64>) -> f64 {
        lhs.iter()
            .zip(rhs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
    }

    fn solver_fixture_path(name: &str) -> PathBuf {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/solver_fixtures");
        path.push(name);
        path
    }

    fn load_solver_fixture(name: &str) -> CeCl3SolverFixture {
        let fixture_path = solver_fixture_path(name);
        serde_json::from_str(
            &fs::read_to_string(&fixture_path).expect("solver fixture must be readable"),
        )
        .expect("solver fixture must deserialize")
    }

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
    fn test_generalized_residual_matches_explicit_scaled_coefficients() {
        let hamiltonian = array![[1.0, 0.4, 0.1], [0.4, 2.0, 0.3], [0.1, 0.3, 1.5]];
        let overlap = array![[1.0, 0.2, 0.0], [0.2, 1.0, 0.1], [0.0, 0.1, 1.0]];
        let coeffs = array![[0.7, 0.1, 0.2], [0.2, 0.8, 0.3], [0.1, 0.4, 0.9]];
        let eigenvalues = array![0.5, 1.2, 2.1];

        let residual = check_generalized_residual(&hamiltonian, &overlap, &coeffs, &eigenvalues);

        let mut scaled_coeffs = coeffs.clone();
        for col in 0..scaled_coeffs.ncols() {
            for row in 0..scaled_coeffs.nrows() {
                scaled_coeffs[[row, col]] *= eigenvalues[col];
            }
        }
        let expected = (hamiltonian.dot(&coeffs) - overlap.dot(&scaled_coeffs))
            .mapv(f64::abs)
            .sum();

        assert!((residual - expected).abs() < 1.0e-14);
    }

    #[test]
    fn test_tio2_first_step_prepared_solver_matches_direct_solver() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).unwrap();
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

    #[test]
    fn test_prepared_solver_ignores_dirty_lower_triangle() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).unwrap();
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

    fn assert_cecl3_saved_pair_matches_reference_for_both_rust_solvers(name: &str) {
        let fixture = load_solver_fixture(name);
        let overlap = fixture.overlap.to_array2();
        let reference_fock = fixture.fock.to_array2();
        let reference_density = fixture.reference_density.to_array2();
        let reference_projector = fixture.reference_orbital_projector.to_array2();
        let reference_eigenvalues = Array1::from_vec(fixture.reference_eigenvalues.clone());

        let mut coeff_sygvr = reference_fock.clone();
        let mut eval_sygvr = Array1::zeros(reference_eigenvalues.len());
        let mut solver_sygvr =
            GeneralizedEigenSolver::with_algorithm(overlap.nrows(), ScfEigensolver::Sygvr).unwrap();
        solver_sygvr.prepare_overlap(&overlap).unwrap();
        solver_sygvr
            .solve_values_into_prepared_in_place(&mut coeff_sygvr, &overlap, &mut eval_sygvr)
            .unwrap();

        let mut coeff_sygvd = reference_fock.clone();
        let mut eval_sygvd = Array1::zeros(reference_eigenvalues.len());
        let mut solver_sygvd =
            GeneralizedEigenSolver::with_algorithm(overlap.nrows(), ScfEigensolver::Sygvd).unwrap();
        solver_sygvd.prepare_overlap(&overlap).unwrap();
        solver_sygvd
            .solve_values_into_prepared_in_place(&mut coeff_sygvd, &overlap, &mut eval_sygvd)
            .unwrap();

        let density_sygvr = reconstruct_density(&coeff_sygvr, &fixture.occupations);
        let density_sygvd = reconstruct_density(&coeff_sygvd, &fixture.occupations);

        let projector_sygvr =
            orbital_projector(coeff_sygvr.column(fixture.reference_orbital_index));
        let projector_sygvd =
            orbital_projector(coeff_sygvd.column(fixture.reference_orbital_index));

        let density_sygvr_max = max_abs_diff(&density_sygvr, &reference_density);
        let density_sygvd_max = max_abs_diff(&density_sygvd, &reference_density);
        let projector_sygvr_max = max_abs_diff(&projector_sygvr, &reference_projector);
        let projector_sygvd_max = max_abs_diff(&projector_sygvd, &reference_projector);
        let eval_sygvr_max = eval_sygvr
            .iter()
            .zip(reference_eigenvalues.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f64, f64::max);
        let eval_sygvd_max = eval_sygvd
            .iter()
            .zip(reference_eigenvalues.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f64, f64::max);

        assert!(
            eval_sygvr_max < 1.0e-10,
            "saved-pair sygvr eigenvalues drift too much: {eval_sygvr_max:e}"
        );
        assert!(
            eval_sygvd_max < 1.0e-10,
            "saved-pair sygvd eigenvalues drift too much: {eval_sygvd_max:e}"
        );
        assert!(
            density_sygvd_max < 1.0e-10,
            "saved-pair sygvd density drift too much: {density_sygvd_max:e}"
        );
        assert!(
            projector_sygvd_max < 1.0e-10,
            "saved-pair sygvd orbital projector drift too much: {projector_sygvd_max:e}"
        );
        assert!(
            density_sygvr_max < 1.0e-10,
            "saved-pair sygvr density drift too much: {density_sygvr_max:e}"
        );
        assert!(
            projector_sygvr_max < 1.0e-10,
            "saved-pair sygvr projector drift too much: {projector_sygvr_max:e}"
        );
        assert!(
            (density_sygvd_max - density_sygvr_max).abs() < 1.0e-12,
            "saved-pair density drift mismatch between sygvd and sygvr: sygvd={density_sygvd_max:e}, sygvr={density_sygvr_max:e}"
        );
        assert!(
            (projector_sygvd_max - projector_sygvr_max).abs() < 1.0e-12,
            "saved-pair projector drift mismatch between sygvd and sygvr: sygvd={projector_sygvd_max:e}, sygvr={projector_sygvr_max:e}"
        );
    }

    fn assert_cecl3_saved_pair_partial_solver_matches_full_density(
        name: &str,
        solver: ScfEigensolver,
    ) {
        let fixture = load_solver_fixture(name);
        let overlap = fixture.overlap.to_array2();
        let reference_fock = fixture.fock.to_array2();
        let n = overlap.nrows();
        let active = fixture
            .occupations
            .iter()
            .rposition(|&occ| occ.abs() > 1.0e-12)
            .map(|idx| idx + 1)
            .unwrap_or(1);
        let iu = active.saturating_add(16).min(n);

        let mut full_coeff = reference_fock.clone();
        let mut full_eval = Array1::zeros(n);
        let mut full_solver = GeneralizedEigenSolver::with_algorithm(n, solver).unwrap();
        full_solver.prepare_overlap(&overlap).unwrap();
        full_solver
            .solve_values_into_prepared_in_place(&mut full_coeff, &overlap, &mut full_eval)
            .unwrap();

        let mut partial_coeff = reference_fock.clone();
        let mut partial_eval = Array1::zeros(n);
        let mut partial_solver = GeneralizedEigenSolver::with_algorithm(n, solver).unwrap();
        partial_solver.prepare_overlap(&overlap).unwrap();
        partial_solver
            .solve_values_up_to_prepared_in_place(
                &mut partial_coeff,
                &overlap,
                &mut partial_eval,
                iu,
            )
            .unwrap();

        let full_density = reconstruct_density(&full_coeff, &fixture.occupations);
        let partial_density = reconstruct_density(&partial_coeff, &fixture.occupations);
        let density_diff = max_abs_diff(&full_density, &partial_density);
        let eval_diff = full_eval
            .iter()
            .take(iu)
            .zip(partial_eval.iter().take(iu))
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f64, f64::max);

        assert!(
            eval_diff < 1.0e-10,
            "partial saved-pair eigenvalue drift too large for {name}: {eval_diff:e}"
        );
        assert!(
            density_diff < 1.0e-10,
            "partial saved-pair density drift too large for {solver:?} {name}: {density_diff:e}"
        );
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: saved-pair eigensolver recovery audit; run with --features binary-audit-tests
    fn test_cecl3_iter8_saved_pair_matches_reference_for_both_rust_solvers() {
        assert_cecl3_saved_pair_matches_reference_for_both_rust_solvers("cecl3_iter8_spin0.json");
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: saved-pair eigensolver recovery audit; run with --features binary-audit-tests
    fn test_cecl3_branch_window_saved_pairs_match_reference_for_both_rust_solvers() {
        assert_cecl3_saved_pair_matches_reference_for_both_rust_solvers("cecl3_iter64_spin0.json");
        assert_cecl3_saved_pair_matches_reference_for_both_rust_solvers("cecl3_iter65_spin0.json");
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: saved-pair eigensolver recovery audit; run with --features binary-audit-tests
    fn test_cecl3_saved_pair_partial_sygvr_matches_full_density() {
        assert_cecl3_saved_pair_partial_solver_matches_full_density(
            "cecl3_iter8_spin0.json",
            ScfEigensolver::Sygvr,
        );
        assert_cecl3_saved_pair_partial_solver_matches_full_density(
            "cecl3_iter64_spin0.json",
            ScfEigensolver::Sygvr,
        );
        assert_cecl3_saved_pair_partial_solver_matches_full_density(
            "cecl3_iter65_spin0.json",
            ScfEigensolver::Sygvr,
        );
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: saved-pair eigensolver recovery audit; run with --features binary-audit-tests
    fn test_cecl3_saved_pair_partial_sygvd_matches_full_density() {
        assert_cecl3_saved_pair_partial_solver_matches_full_density(
            "cecl3_iter8_spin0.json",
            ScfEigensolver::Sygvd,
        );
        assert_cecl3_saved_pair_partial_solver_matches_full_density(
            "cecl3_iter64_spin0.json",
            ScfEigensolver::Sygvd,
        );
        assert_cecl3_saved_pair_partial_solver_matches_full_density(
            "cecl3_iter65_spin0.json",
            ScfEigensolver::Sygvd,
        );
    }
}
