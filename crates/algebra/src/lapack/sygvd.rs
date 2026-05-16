use std::time::Instant;

use crate::{Error, Real, Result};
use ndarray::{s, Array1, Array2};

use super::{
    cholesky_upper_in_place, copy_symmetric_from_upper_into,
    reduce_generalized_to_standard_in_place,
    trsm_blocked::{solve_left_upper_nonunit_packed_in_place_with_scratch, TrsmBlockedScratch},
};

pub(crate) struct SygvdSolver {
    n: usize,
    hmat: Option<Array2<Real>>,
    bmat: Array2<Real>,
    bmat_diag_inv: Vec<Real>,
    trsm_scratch: TrsmBlockedScratch,
    overlap_prepared: bool,
}

struct SolveResult {
    m: usize,
    eigenvalues: Array1<Real>,
    eigenvectors: Array2<Real>,
}

impl SygvdSolver {
    pub(crate) fn new(n: usize) -> Result<Self> {
        let mut solver = Self {
            n: 0,
            hmat: None,
            bmat: Array2::zeros((0, 0)),
            bmat_diag_inv: Vec::new(),
            trsm_scratch: TrsmBlockedScratch::new(),
            overlap_prepared: false,
        };
        solver.ensure_capacity(n);
        Ok(solver)
    }

    pub(crate) fn prepare_overlap(&mut self, overlap: &Array2<Real>) -> Result<()> {
        if overlap.nrows() != overlap.ncols() {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: overlap matrix must be square".to_string(),
            ));
        }

        let n = overlap.nrows();
        self.ensure_capacity(n);
        copy_symmetric_from_upper_into(overlap, &mut self.bmat);
        cholesky_upper_in_place(&mut self.bmat)?;
        for i in 0..n {
            let diag = self.bmat[[i, i]];
            if diag == 0.0 {
                return Err(Error::Numerical(
                    "generalized_eigenvalue: singular triangular overlap factor".to_string(),
                ));
            }
            self.bmat_diag_inv[i] = 1.0 / diag;
        }
        self.overlap_prepared = true;
        Ok(())
    }

    pub(crate) fn solve(
        &mut self,
        hamiltonian: &Array2<Real>,
        overlap: &Array2<Real>,
    ) -> Result<(Array1<Real>, Array2<Real>)> {
        let n = hamiltonian.nrows();
        let mut eigenvalues = Array1::zeros(n);
        let mut eigenvectors = Array2::zeros((n, n));
        self.solve_into(hamiltonian, overlap, &mut eigenvalues, &mut eigenvectors)?;
        Ok((eigenvalues, eigenvectors))
    }

    pub(crate) fn solve_into(
        &mut self,
        hamiltonian: &Array2<Real>,
        overlap: &Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        eigenvectors_out: &mut Array2<Real>,
    ) -> Result<()> {
        validate_inputs(hamiltonian, overlap)?;
        let n = hamiltonian.nrows();
        self.ensure_capacity(n);

        self.prepare_overlap(overlap)?;
        let (hmat_slot, bmat, bmat_diag_inv, trsm_scratch) = (
            &mut self.hmat,
            &self.bmat,
            &self.bmat_diag_inv,
            &mut self.trsm_scratch,
        );
        if hmat_slot.as_ref().map(Array2::dim) != Some((n, n)) {
            *hmat_slot = Some(Array2::zeros((n, n)));
        }
        let hmat = hmat_slot
            .as_mut()
            .expect("hamiltonian scratch must be initialized");
        copy_symmetric_from_upper_into(hamiltonian, hmat);
        Self::write_solution_from_hamiltonian(
            hmat,
            n,
            bmat,
            bmat_diag_inv,
            trsm_scratch,
            eigenvalues_out,
            eigenvectors_out,
        )
    }

    pub(crate) fn solve_into_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        eigenvectors_out: &mut Array2<Real>,
    ) -> Result<()> {
        if !self.overlap_prepared {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: overlap not prepared; call prepare_overlap first"
                    .to_string(),
            ));
        }
        if hamiltonian.nrows() != hamiltonian.ncols() {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: Hamiltonian matrix must be square".to_string(),
            ));
        }
        if hamiltonian.nrows() != self.n || self.bmat.dim() != (self.n, self.n) {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: Hamiltonian dimension does not match prepared overlap"
                    .to_string(),
            ));
        }

        let n = hamiltonian.nrows();
        let bmat = &self.bmat;
        let bmat_diag_inv = &self.bmat_diag_inv;
        let trsm_scratch = &mut self.trsm_scratch;
        Self::write_solution_from_hamiltonian(
            hamiltonian,
            n,
            bmat,
            bmat_diag_inv,
            trsm_scratch,
            eigenvalues_out,
            eigenvectors_out,
        )
    }

    pub(crate) fn solve_values_into_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
    ) -> Result<()> {
        if !self.overlap_prepared {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: overlap not prepared; call prepare_overlap first"
                    .to_string(),
            ));
        }
        if hamiltonian.nrows() != hamiltonian.ncols() {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: Hamiltonian matrix must be square".to_string(),
            ));
        }
        if hamiltonian.nrows() != self.n || self.bmat.dim() != (self.n, self.n) {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: Hamiltonian dimension does not match prepared overlap"
                    .to_string(),
            ));
        }

        let n = hamiltonian.nrows();
        let bmat = &self.bmat;
        let bmat_diag_inv = &self.bmat_diag_inv;
        let trsm_scratch = &mut self.trsm_scratch;
        Self::write_values_into_hamiltonian(
            hamiltonian,
            n,
            bmat,
            bmat_diag_inv,
            trsm_scratch,
            eigenvalues_out,
        )
    }

    fn ensure_capacity(&mut self, n: usize) {
        let changed_dim = self.n != n;
        self.n = n;
        if self.bmat.dim() != (n, n) {
            self.bmat = Array2::zeros((n, n));
        }
        if self.bmat_diag_inv.len() != n {
            self.bmat_diag_inv.resize(n, 0.0);
        }
        if self.hmat.as_ref().map(Array2::dim) != Some((n, n)) {
            self.hmat = None;
        }
        if changed_dim {
            self.overlap_prepared = false;
        }
    }

    fn write_solution_from_hamiltonian(
        hamiltonian: &mut Array2<Real>,
        n: usize,
        bmat: &Array2<Real>,
        bmat_diag_inv: &[Real],
        trsm_scratch: &mut TrsmBlockedScratch,
        eigenvalues_out: &mut Array1<Real>,
        eigenvectors_out: &mut Array2<Real>,
    ) -> Result<()> {
        let handoff_started = Instant::now();
        let solved =
            Self::solve_hamiltonian_in_place(hamiltonian, bmat, bmat_diag_inv, trsm_scratch)?;
        let SolveResult {
            m,
            eigenvalues,
            eigenvectors,
        } = solved;

        if eigenvalues.iter().any(|value| !value.is_finite())
            || eigenvectors.iter().any(|value| !value.is_finite())
        {
            return Err(Error::Numerical(
                "generalized_eigenvalue: non-finite solution encountered".to_string(),
            ));
        }

        let nvals = eigenvalues.len().min(n);
        if nvals == n {
            *eigenvalues_out = eigenvalues;
        } else {
            if eigenvalues_out.len() != n {
                *eigenvalues_out = Array1::zeros(n);
            }
            eigenvalues_out.fill(0.0);
            eigenvalues_out
                .slice_mut(s![..nvals])
                .assign(&eigenvalues.slice(s![..nvals]));
        }

        let m = m.min(n).min(eigenvectors.ncols());
        if m == n && eigenvectors.dim() == (n, n) {
            *eigenvectors_out = eigenvectors;
        } else {
            if eigenvectors_out.dim() != (n, n) {
                *eigenvectors_out = Array2::zeros((n, n));
            } else if m < n {
                eigenvectors_out.fill(0.0);
            }
            eigenvectors_out
                .slice_mut(s![.., ..m])
                .assign(&eigenvectors.slice(s![.., ..m]));
        }
        if std::env::var("CTB_DEBUG_EIGEN_TIMING").is_ok() {
            eprintln!(
                "DBG_EIGEN_TIMING solver=sygvd phase=handoff mode=solve_into n={} ms={:.3}",
                n,
                1.0e3 * handoff_started.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }

    fn write_values_into_hamiltonian(
        hamiltonian: &mut Array2<Real>,
        n: usize,
        bmat: &Array2<Real>,
        bmat_diag_inv: &[Real],
        trsm_scratch: &mut TrsmBlockedScratch,
        eigenvalues_out: &mut Array1<Real>,
    ) -> Result<()> {
        let handoff_started = Instant::now();
        let solved =
            Self::solve_hamiltonian_in_place(hamiltonian, bmat, bmat_diag_inv, trsm_scratch)?;
        let SolveResult {
            m,
            eigenvalues,
            eigenvectors,
        } = solved;

        if eigenvalues.iter().any(|value| !value.is_finite())
            || eigenvectors.iter().any(|value| !value.is_finite())
        {
            return Err(Error::Numerical(
                "generalized_eigenvalue: non-finite solution encountered".to_string(),
            ));
        }

        let nvals = eigenvalues.len().min(n);
        if nvals == n {
            *eigenvalues_out = eigenvalues;
        } else {
            if eigenvalues_out.len() != n {
                *eigenvalues_out = Array1::zeros(n);
            }
            eigenvalues_out.fill(0.0);
            eigenvalues_out
                .slice_mut(s![..nvals])
                .assign(&eigenvalues.slice(s![..nvals]));
        }

        let m = m.min(n).min(eigenvectors.ncols());
        if m == n && eigenvectors.dim() == (n, n) {
            *hamiltonian = eigenvectors;
        } else {
            if m < n {
                hamiltonian.fill(0.0);
            }
            hamiltonian
                .slice_mut(s![.., ..m])
                .assign(&eigenvectors.slice(s![.., ..m]));
        }
        if std::env::var("CTB_DEBUG_EIGEN_TIMING").is_ok() {
            eprintln!(
                "DBG_EIGEN_TIMING solver=sygvd phase=handoff mode=solve_values n={} ms={:.3}",
                n,
                1.0e3 * handoff_started.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }

    fn solve_hamiltonian_in_place(
        hamiltonian: &mut Array2<Real>,
        bmat: &Array2<Real>,
        bmat_diag_inv: &[Real],
        trsm_scratch: &mut TrsmBlockedScratch,
    ) -> Result<SolveResult> {
        let debug_timing = std::env::var("CTB_DEBUG_EIGEN_TIMING").is_ok();
        let reduce_started = Instant::now();
        reduce_generalized_to_standard_in_place(hamiltonian, bmat)?;
        let reduce_ms = 1.0e3 * reduce_started.elapsed().as_secs_f64();

        let solve_started = Instant::now();
        let (eigenvalues, eigenvectors) = super::symmetric_eigenpairs_upper(hamiltonian)?;
        let mut solved = SolveResult {
            m: eigenvalues.len(),
            eigenvalues,
            eigenvectors,
        };
        let solve_ms = 1.0e3 * solve_started.elapsed().as_secs_f64();

        let backtransform_started = Instant::now();
        solve_left_upper_nonunit_packed_in_place_with_scratch(
            bmat.view(),
            solved.eigenvectors.slice_mut(s![.., ..solved.m]),
            false,
            Some(bmat_diag_inv),
            trsm_scratch,
        )?;
        let backtransform_ms = 1.0e3 * backtransform_started.elapsed().as_secs_f64();
        if debug_timing {
            eprintln!(
                "DBG_EIGEN_TIMING solver=sygvd phase=core n={} reduce_ms={:.3} syevr_ms={:.3} backtransform_ms={:.3}",
                hamiltonian.nrows(),
                reduce_ms,
                solve_ms,
                backtransform_ms
            );
        }
        Ok(solved)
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
    fn test_sygvd_keeps_hamiltonian_scratch_lazy_until_copying_path_is_used() {
        let solver = SygvdSolver::new(4).unwrap();
        assert_eq!(solver.hmat.as_ref().map(Array2::dim), None);
        assert_eq!(solver.bmat.dim(), (4, 4));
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

    #[test]
    fn test_sygvd_prepared_in_place_requires_prepare() {
        let mut solver = SygvdSolver::new(2).unwrap();
        let mut h = array![[1.0, 0.1], [0.1, 2.0]];
        let mut evals = Array1::zeros(2);
        let mut evecs = Array2::zeros((2, 2));
        let err = solver
            .solve_into_prepared_in_place(&mut h, &mut evals, &mut evecs)
            .unwrap_err();
        assert!(err.to_string().contains("overlap not prepared"));
    }

    #[test]
    fn test_sygvd_prepared_in_place_matches_regular_solve() {
        let h = array![[1.0, 0.5], [0.5, 2.0]];
        let s = array![[1.0, 0.2], [0.2, 1.0]];

        let mut baseline = SygvdSolver::new(2).unwrap();
        let (vals_ref, vecs_ref) = baseline.solve(&h, &s).unwrap();

        let mut in_place = SygvdSolver::new(2).unwrap();
        in_place.prepare_overlap(&s).unwrap();
        assert!(in_place.hmat.is_none());
        let mut h_work = h.clone();
        let mut vals = Array1::zeros(2);
        let mut vecs = Array2::zeros((2, 2));
        in_place
            .solve_into_prepared_in_place(&mut h_work, &mut vals, &mut vecs)
            .unwrap();
        assert!(in_place.hmat.is_none());

        for i in 0..2 {
            assert!((vals[i] - vals_ref[i]).abs() < 1e-12);
        }
        for i in 0..2 {
            for j in 0..2 {
                assert!((vecs[[i, j]].abs() - vecs_ref[[i, j]].abs()).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_sygvd_prepared_values_in_place_overwrites_hamiltonian_with_vectors() {
        let h = array![[1.0, 0.5], [0.5, 2.0]];
        let s = array![[1.0, 0.2], [0.2, 1.0]];

        let mut baseline = SygvdSolver::new(2).unwrap();
        let (vals_ref, vecs_ref) = baseline.solve(&h, &s).unwrap();

        let mut in_place = SygvdSolver::new(2).unwrap();
        in_place.prepare_overlap(&s).unwrap();
        assert!(in_place.hmat.is_none());
        let mut h_work = h.clone();
        let mut vals = Array1::zeros(2);
        in_place
            .solve_values_into_prepared_in_place(&mut h_work, &mut vals)
            .unwrap();
        assert!(in_place.hmat.is_none());

        for i in 0..2 {
            assert!((vals[i] - vals_ref[i]).abs() < 1e-12);
        }
        for i in 0..2 {
            for j in 0..2 {
                assert!((h_work[[i, j]].abs() - vecs_ref[[i, j]].abs()).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_sygvd_copying_path_allocates_hamiltonian_scratch_on_demand() {
        let h = array![[1.0, 0.5], [0.5, 2.0]];
        let s = array![[1.0, 0.2], [0.2, 1.0]];
        let mut solver = SygvdSolver::new(2).unwrap();
        assert!(solver.hmat.is_none());
        let _ = solver.solve(&h, &s).unwrap();
        assert_eq!(solver.hmat.as_ref().map(Array2::dim), Some((2, 2)));
    }

    #[test]
    fn test_sygvd_clustered_case_preserves_orthonormality_and_residual() {
        let h = array![
            [1.0000000000, 1.0e-6, 0.0],
            [1.0e-6, 1.0000000001, 0.0],
            [0.0, 0.0, 2.0],
        ];
        let s = array![[1.0, 1.0e-8, 0.0], [1.0e-8, 1.0, 0.0], [0.0, 0.0, 1.0],];

        let mut solver = SygvdSolver::new(3).unwrap();
        let (vals, vecs) = solver.solve(&h, &s).unwrap();

        let ortho = vecs.t().dot(&s).dot(&vecs) - Array2::<f64>::eye(3);
        let ortho_max = ortho.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(
            ortho_max < 1.0e-8,
            "orthonormality max error = {ortho_max:e}"
        );

        let lhs = h.dot(&vecs);
        let mut rhs = s.dot(&vecs);
        for j in 0..rhs.ncols() {
            let eval = vals[j];
            for i in 0..rhs.nrows() {
                rhs[[i, j]] *= eval;
            }
        }
        let residual = lhs - rhs;
        let residual_max = residual.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(
            residual_max < 1.0e-8,
            "residual max error = {residual_max:e}"
        );
    }
}
