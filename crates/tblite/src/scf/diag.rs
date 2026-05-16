//! Diagonalization-based electronic solvers
//!
//! Reference: tblite/src/tblite/scf/diag.f90

use crate::error::{Error, Result};
use crate::wavefunction::fermi::get_fermi_filling;
use ndarray::{Array1, Array2, Array3, Axis};

/// Check if a debug environment variable is enabled
fn debug_env_enabled(name: &str) -> bool {
    std::env::var(name).is_ok()
}

/// Debug print a matrix as a single line
#[allow(dead_code)]
fn debug_print_matrix_line(prefix: &str, iter: usize, spin: usize, matrix: &Array2<f64>) {
    let rows = matrix.nrows();
    let cols = matrix.ncols();
    let data: Vec<String> = matrix.iter().map(|x| format!("{:E}", x)).collect();
    eprintln!(
        "{} iter={} spin={} rows={} cols={} data={}",
        prefix,
        iter,
        spin,
        rows,
        cols,
        data.join(",")
    );
}

/// Compute the density matrix from coefficients and occupation numbers
///
/// P = C * diag(focc) * C^T
///
/// This is equivalent to the Fortran's `get_density_matrix` routine.
pub fn get_density_matrix(focc: &Array1<f64>, coeff: &Array2<f64>, pmat: &mut Array2<f64>) {
    // Scratch = coeff * diag(focc)
    // For each column j, scratch(:, j) = coeff(:, j) * focc(j)
    let nao = coeff.nrows();
    let norb = coeff.ncols();

    let mut scratch = Array2::zeros((nao, norb));
    for j in 0..norb {
        let f = focc[j];
        for i in 0..nao {
            scratch[[i, j]] = coeff[[i, j]] * f;
        }
    }

    // pmat = scratch * coeff^T = coeff * diag(focc) * coeff^T
    *pmat = scratch.dot(&coeff.t());
}

/// Trait for diagonalization-based electronic solvers
///
/// This is the Rust equivalent of the Fortran `diag_solver_type`, which extends
/// `solver_type` with diagonalization-based solving capabilities.
pub trait DiagSolver {
    /// Electronic temperature (kt)
    fn kt(&self) -> f64;

    /// Number of electrons per spin channel
    fn nel(&self) -> &[f64];

    /// Solve the generalized eigenvalue problem H*C = S*C*E
    ///
    /// On input, `hmat` contains the Hamiltonian matrix.
    /// On output, `hmat` contains the eigenvectors and `eval` contains the eigenvalues.
    fn solve(
        &mut self,
        hmat: &mut Array2<f64>,
        smat: &Array2<f64>,
        eval: &mut Array1<f64>,
    ) -> Result<()>;

    /// Build the density matrix from the Hamiltonian, overlap, eigenvalues, and occupations
    ///
    /// # Arguments
    /// * `smat` - Overlap matrix (nao x nao)
    /// * `hmat` - Hamiltonian matrix, contains eigenvectors on output (nao x nao x nspin)
    /// * `eval` - Eigenvalues (norb x nspin)
    /// * `focc` - Occupation numbers (norb x nspin)
    /// * `density` - Density matrix output (nao x nao x nspin)
    fn get_density(
        &mut self,
        smat: &Array2<f64>,
        hmat: &mut Array3<f64>,
        eval: &mut Array2<f64>,
        _focc: &mut Array2<f64>,
        density: &mut Array3<f64>,
    ) -> Result<()> {
        let nspin_hmat = hmat.dim().2;
        let nspin_eval = eval.dim().1;
        let nspin_density = density.dim().2;
        let nspin = nspin_hmat.min(nspin_eval).min(nspin_density);

        static DEBUG_DENSITY_CALL_COUNT: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        let debug_iter =
            DEBUG_DENSITY_CALL_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        match nspin {
            1 => {
                // Restricted case: nspin=1 but focc may have 2 columns
                // We treat this as a combined alpha+beta calculation
                let hmat_slice = hmat.index_axis(Axis(2), 0).to_owned();
                if debug_env_enabled("TBLITE_DEBUG_FOCK_ARRAYS") {
                    debug_print_matrix_line("DBG_SCF_FOCK_FULL", debug_iter, 0, &hmat_slice);
                }

                // Solve for this spin channel
                let mut hmat_to_solve = hmat_slice;
                let mut eval_slice = eval.index_axis(Axis(1), 0).to_owned();
                self.solve(&mut hmat_to_solve, smat, &mut eval_slice)?;

                if debug_env_enabled("TBLITE_DEBUG_COEFF_ARRAYS") {
                    debug_print_matrix_line("DBG_SCF_COEFF_FULL", debug_iter, 0, &hmat_to_solve);
                }

                // Get Fermi filling for both spin channels and combine
                let nel = self.nel();
                let kt = self.kt();

                let (_, focc1, _) = get_fermi_filling(nel[0], kt, &eval_slice);
                let (_, focc2, _) = get_fermi_filling(nel[1], kt, &eval_slice);

                // Combine occupations (restricted calculation)
                let focc_combined = &focc1 + &focc2;
                let mut density_slice =
                    Array2::zeros((hmat_to_solve.nrows(), hmat_to_solve.ncols()));
                get_density_matrix(&focc_combined, &hmat_to_solve, &mut density_slice);

                // Write back to density
                let mut density_out = density.index_axis_mut(Axis(2), 0);
                density_out.assign(&density_slice);

                // Write back eigenvectors
                let mut hmat_out = hmat.index_axis_mut(Axis(2), 0);
                hmat_out.assign(&hmat_to_solve);
                let mut eval_out = eval.index_axis_mut(Axis(1), 0);
                eval_out.assign(&eval_slice);
            }
            2 => {
                // Unrestricted case: treat each spin channel separately
                for spin in 0..2 {
                    let mut hmat_slice = hmat.index_axis(Axis(2), spin).to_owned();

                    if debug_env_enabled("TBLITE_DEBUG_FOCK_ARRAYS") {
                        debug_print_matrix_line("DBG_SCF_FOCK_FULL", debug_iter, spin, &hmat_slice);
                    }

                    // hmat is doubled for unrestricted calculations
                    hmat_slice *= 2.0;

                    let mut eval_slice = eval.index_axis(Axis(1), spin).to_owned();
                    self.solve(&mut hmat_slice, smat, &mut eval_slice)?;

                    if debug_env_enabled("TBLITE_DEBUG_COEFF_ARRAYS") {
                        debug_print_matrix_line(
                            "DBG_SCF_COEFF_FULL",
                            debug_iter,
                            spin,
                            &hmat_slice,
                        );
                    }

                    // Get Fermi filling for this spin channel
                    let nel = self.nel();
                    let kt = self.kt();
                    let (_, focc_spin, _) = get_fermi_filling(nel[spin], kt, &eval_slice);

                    let mut density_slice = Array2::zeros((hmat_slice.nrows(), hmat_slice.ncols()));
                    get_density_matrix(&focc_spin, &hmat_slice, &mut density_slice);

                    // Write back to density
                    let mut density_out = density.index_axis_mut(Axis(2), spin);
                    density_out.assign(&density_slice);

                    // Write back eigenvectors and eigenvalues
                    let mut hmat_out = hmat.index_axis_mut(Axis(2), spin);
                    hmat_out.assign(&hmat_slice);
                    let mut eval_out = eval.index_axis_mut(Axis(1), spin);
                    eval_out.assign(&eval_slice);
                }
            }
            _ => {
                return Err(Error::Numerical(format!(
                    "get_density: invalid nspin {} (expected 1 or 2)",
                    nspin
                )));
            }
        }
        Ok(())
    }

    /// Build the weighted density matrix (occupation × eigenvalue weighting)
    ///
    /// # Arguments
    /// * `smat` - Overlap matrix (nao x nao)
    /// * `hmat` - Hamiltonian matrix containing eigenvectors (nao x nao x nspin)
    /// * `eval` - Eigenvalues (norb x nspin)
    /// * `focc` - Occupation numbers (norb x nspin)
    /// * `density` - Weighted density matrix output (nao x nao x nspin)
    fn get_wdensity(
        &mut self,
        _smat: &Array2<f64>,
        hmat: &mut Array3<f64>,
        eval: &Array2<f64>,
        focc: &mut Array2<f64>,
        density: &mut Array3<f64>,
    ) -> Result<()> {
        let nspin = eval.dim().1.min(hmat.dim().2).min(density.dim().2);

        // For restricted calculations (nspin=1 with 2 focc columns),
        // combine focc before weighting
        if nspin == 1 && focc.dim().1 == 2 {
            for i in 0..focc.dim().0 {
                focc[[i, 0]] += focc[[i, 1]];
            }
        }

        for spin in 0..nspin {
            // tmp = focc(:, spin) * eval(:, spin)
            let focc_spin = focc.index_axis(Axis(1), spin);
            let eval_spin = eval.index_axis(Axis(1), spin);
            let tmp = &focc_spin * &eval_spin;

            let coeff = hmat.index_axis(Axis(2), spin).to_owned();
            let mut density_slice = Array2::zeros((coeff.nrows(), coeff.ncols()));
            get_density_matrix(&tmp, &coeff, &mut density_slice);

            let mut density_out = density.index_axis_mut(Axis(2), spin);
            density_out.assign(&density_slice);
        }

        // Restore focc if it was combined
        if nspin == 1 && focc.dim().1 == 2 {
            for i in 0..focc.dim().0 {
                focc[[i, 0]] -= focc[[i, 1]];
            }
        }

        Ok(())
    }

    /// Delete the solver (destructor)
    ///
    /// No specific resources to free in the base implementation.
    fn delete(&mut self) {
        // No-op in base class
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    struct MockDiagSolver {
        kt_val: f64,
        nel_val: Vec<f64>,
    }

    impl MockDiagSolver {
        fn new(nel: &[f64], kt: f64) -> Self {
            Self {
                kt_val: kt,
                nel_val: nel.to_vec(),
            }
        }
    }

    impl DiagSolver for MockDiagSolver {
        fn kt(&self) -> f64 {
            self.kt_val
        }

        fn nel(&self) -> &[f64] {
            &self.nel_val
        }

        fn solve(
            &mut self,
            hmat: &mut Array2<f64>,
            _smat: &Array2<f64>,
            eval: &mut Array1<f64>,
        ) -> Result<()> {
            // Simple mock: just copy hmat to itself (no actual diagonalization)
            // and set eigenvalues to simple values
            let n = hmat.nrows();
            for i in 0..n.min(eval.len()) {
                eval[i] = -0.5 + (i as f64) * 0.1;
            }
            Ok(())
        }
    }

    #[test]
    fn test_get_density_matrix() {
        // Simple 2x2 test case
        let coeff = array![[1.0, 0.0], [0.0, 1.0]];
        let focc = array![1.0, 0.5];
        let mut pmat = Array2::zeros((2, 2));

        get_density_matrix(&focc, &coeff, &mut pmat);

        // P = C * diag(focc) * C^T = diag(focc) since C = I
        assert!((pmat[[0, 0]] - 1.0).abs() < 1e-10);
        assert!((pmat[[1, 1]] - 0.5).abs() < 1e-10);
        assert!((pmat[[0, 1]] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_get_density_matrix_nontrivial() {
        // Test with non-trivial coefficients
        let coeff = array![[0.7071, 0.7071], [0.7071, -0.7071]];
        let focc = array![1.0, 0.0];
        let mut pmat = Array2::zeros((2, 2));

        get_density_matrix(&focc, &coeff, &mut pmat);

        // P = C * diag([1,0]) * C^T should give outer product of first column
        // C(:,1) = [0.7071, 0.7071], so P = [0.5, 0.5; 0.5, 0.5]
        assert!((pmat[[0, 0]] - 0.5).abs() < 1e-4);
        assert!((pmat[[0, 1]] - 0.5).abs() < 1e-4);
        assert!((pmat[[1, 0]] - 0.5).abs() < 1e-4);
        assert!((pmat[[1, 1]] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn test_debug_env_enabled() {
        // This should return false since TBLITE_DEBUG_FOCK_ARRAYS is not set
        assert!(!debug_env_enabled(
            "TBLITE_DEBUG_FOCK_ARRAYS_THIS_SHOULD_NOT_EXIST"
        ));
    }
}
