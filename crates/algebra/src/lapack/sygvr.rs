#[cfg(test)]
use std::cell::Cell;
use std::time::Instant;

use crate::{Error, Real, Result};
use ndarray::{s, Array1, Array2};

use super::{
    copy_symmetric_from_upper_into,
    dstemr::EigenRange,
    dsyevr::DsyevrScratch,
    reduce_generalized_to_standard_in_place,
    trsm_blocked::{solve_left_upper_nonunit_packed_in_place_with_scratch, TrsmBlockedScratch},
};

#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SygvrStandardStage {
    Dsyevr,
}

#[cfg(test)]
thread_local! {
    static LAST_SYGVR_STANDARD_STAGE: Cell<Option<SygvrStandardStage>> = const { Cell::new(None) };
}

#[cfg(test)]
fn record_sygvr_standard_stage(stage: SygvrStandardStage) {
    LAST_SYGVR_STANDARD_STAGE.with(|slot| slot.set(Some(stage)));
}

#[cfg(test)]
fn reset_last_sygvr_standard_stage_for_tests() {
    LAST_SYGVR_STANDARD_STAGE.with(|slot| slot.set(None));
}

#[cfg(test)]
fn last_sygvr_standard_stage_for_tests() -> Option<SygvrStandardStage> {
    LAST_SYGVR_STANDARD_STAGE.with(Cell::get)
}

pub(crate) struct SygvrSolver {
    n: usize,
    hmat: Option<Array2<Real>>,
    bmat: Array2<Real>,
    bmat_diag_inv: Vec<Real>,
    trsm_scratch: TrsmBlockedScratch,
    dsyevr_scratch: DsyevrScratch,
    overlap_prepared: bool,
}

struct SolveResult {
    m: usize,
    eigenvalues: Array1<Real>,
    eigenvectors: Array2<Real>,
}

impl SygvrSolver {
    pub(crate) fn new(n: usize) -> Result<Self> {
        let mut solver = Self {
            n: 0,
            hmat: None,
            bmat: Array2::zeros((0, 0)),
            bmat_diag_inv: Vec::new(),
            trsm_scratch: TrsmBlockedScratch::new(),
            dsyevr_scratch: DsyevrScratch::new(),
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
        super::cholesky_upper_in_place(&mut self.bmat)?;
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
        let (hmat_slot, bmat, bmat_diag_inv, trsm_scratch, dsyevr_scratch) = (
            &mut self.hmat,
            &self.bmat,
            &self.bmat_diag_inv,
            &mut self.trsm_scratch,
            &mut self.dsyevr_scratch,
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
            dsyevr_scratch,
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
        let dsyevr_scratch = &mut self.dsyevr_scratch;
        Self::write_solution_from_hamiltonian(
            hamiltonian,
            n,
            bmat,
            bmat_diag_inv,
            trsm_scratch,
            dsyevr_scratch,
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
        let dsyevr_scratch = &mut self.dsyevr_scratch;
        Self::write_values_into_hamiltonian(
            hamiltonian,
            n,
            bmat,
            bmat_diag_inv,
            trsm_scratch,
            dsyevr_scratch,
            eigenvalues_out,
            EigenRange::All,
        )
    }

    pub(crate) fn solve_values_up_to_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        iu: usize,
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
        let iu = iu.min(n).max(1);
        let bmat = &self.bmat;
        let bmat_diag_inv = &self.bmat_diag_inv;
        let trsm_scratch = &mut self.trsm_scratch;
        let dsyevr_scratch = &mut self.dsyevr_scratch;
        Self::write_values_into_hamiltonian(
            hamiltonian,
            n,
            bmat,
            bmat_diag_inv,
            trsm_scratch,
            dsyevr_scratch,
            eigenvalues_out,
            EigenRange::Index { il: 1, iu },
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
            self.dsyevr_scratch = DsyevrScratch::new();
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
        dsyevr_scratch: &mut DsyevrScratch,
        eigenvalues_out: &mut Array1<Real>,
        eigenvectors_out: &mut Array2<Real>,
    ) -> Result<()> {
        let handoff_started = Instant::now();
        let solved = Self::solve_hamiltonian_in_place(
            hamiltonian,
            bmat,
            bmat_diag_inv,
            trsm_scratch,
            dsyevr_scratch,
            EigenRange::All,
        )?;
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
        if nvals == n && eigenvalues_out.len() == n {
            eigenvalues_out.assign(&eigenvalues);
        } else if nvals == n {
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
            if eigenvectors_out.dim() == (n, n) {
                eigenvectors_out.assign(&eigenvectors);
            } else {
                *eigenvectors_out = eigenvectors;
            }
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
        if std::env::var("TB_DEBUG_EIGEN_TIMING").is_ok() {
            eprintln!(
                "DBG_EIGEN_TIMING solver=sygvr phase=handoff mode=solve_into n={} ms={:.3}",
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
        dsyevr_scratch: &mut DsyevrScratch,
        eigenvalues_out: &mut Array1<Real>,
        range: EigenRange,
    ) -> Result<()> {
        let handoff_started = Instant::now();
        let solved = Self::solve_hamiltonian_in_place(
            hamiltonian,
            bmat,
            bmat_diag_inv,
            trsm_scratch,
            dsyevr_scratch,
            range,
        )?;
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
        if nvals == n && eigenvalues_out.len() == n {
            eigenvalues_out.assign(&eigenvalues);
        } else if nvals == n {
            *eigenvalues_out = eigenvalues;
        } else {
            if eigenvalues_out.len() != n {
                *eigenvalues_out = Array1::zeros(n);
            }
            let fill_value = if matches!(range, EigenRange::Index { .. }) {
                Real::INFINITY
            } else {
                0.0
            };
            eigenvalues_out.fill(fill_value);
            eigenvalues_out
                .slice_mut(s![..nvals])
                .assign(&eigenvalues.slice(s![..nvals]));
        }

        let m = m.min(n).min(eigenvectors.ncols());
        if m == n && eigenvectors.dim() == (n, n) {
            if hamiltonian.dim() == (n, n) {
                // Reuse existing buffer — avoids alloc/dealloc churn per iteration
                hamiltonian.assign(&eigenvectors);
            } else {
                *hamiltonian = eigenvectors;
            }
        } else {
            if m < n {
                hamiltonian.fill(0.0);
            }
            hamiltonian
                .slice_mut(s![.., ..m])
                .assign(&eigenvectors.slice(s![.., ..m]));
        }
        if std::env::var("TB_DEBUG_EIGEN_TIMING").is_ok() {
            eprintln!(
                "DBG_EIGEN_TIMING solver=sygvr phase=handoff mode=solve_values n={} ms={:.3}",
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
        dsyevr_scratch: &mut DsyevrScratch,
        range: EigenRange,
    ) -> Result<SolveResult> {
        let debug_timing = std::env::var("TB_DEBUG_EIGEN_TIMING").is_ok();
        let reduce_started = Instant::now();
        reduce_generalized_to_standard_in_place(hamiltonian, bmat)?;
        let reduce_ms = 1.0e3 * reduce_started.elapsed().as_secs_f64();

        let projector_debug = std::env::var("TB_DEBUG_PROJECTOR").is_ok();
        let solve_started = Instant::now();
        let reduced_matrix = if projector_debug {
            Some(hamiltonian.clone())
        } else {
            None
        };
        #[cfg(test)]
        record_sygvr_standard_stage(SygvrStandardStage::Dsyevr);
        let (m, eigenvalues, eigenvectors) = super::dsyevr::dsyevr_with_range_and_scratch(
            'V',
            range,
            'U',
            hamiltonian,
            dsyevr_scratch,
        )?;
        let mut solved = SolveResult {
            m,
            eigenvalues,
            eigenvectors,
        };
        let solve_ms = 1.0e3 * solve_started.elapsed().as_secs_f64();
        if projector_debug {
            let reduced_eigenvalues = solved.eigenvalues.slice(s![..solved.m]).to_owned();
            let reduced_vectors = solved.eigenvectors.slice(s![.., ..solved.m]).to_owned();
            super::store_last_sygvr_reduced_solution(
                reduced_matrix.as_ref().expect("reduced matrix snapshot"),
                &reduced_eigenvalues,
                &reduced_vectors,
            );
        }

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
                "DBG_EIGEN_TIMING solver=sygvr phase=core n={} reduce_ms={:.3} syevr_ms={:.3} backtransform_ms={:.3}",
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
    fn test_sygvr_keeps_hamiltonian_scratch_lazy_until_copying_path_is_used() {
        let solver = SygvrSolver::new(4).unwrap();
        assert_eq!(solver.hmat.as_ref().map(Array2::dim), None);
        assert_eq!(solver.bmat.dim(), (4, 4));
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

    #[test]
    fn test_sygvr_prepared_in_place_requires_prepare() {
        let mut solver = SygvrSolver::new(2).unwrap();
        let mut h = array![[1.0, 0.1], [0.1, 2.0]];
        let mut evals = Array1::zeros(2);
        let mut evecs = Array2::zeros((2, 2));
        let err = solver
            .solve_into_prepared_in_place(&mut h, &mut evals, &mut evecs)
            .unwrap_err();
        assert!(err.to_string().contains("overlap not prepared"));
    }

    #[test]
    fn test_sygvr_prepared_values_in_place_overwrites_hamiltonian_with_vectors() {
        let h = array![[1.0, 0.5], [0.5, 2.0]];
        let s = array![[1.0, 0.2], [0.2, 1.0]];

        let mut baseline = SygvrSolver::new(2).unwrap();
        let (vals_ref, vecs_ref) = baseline.solve(&h, &s).unwrap();

        let mut in_place = SygvrSolver::new(2).unwrap();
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
    fn test_sygvr_prepared_values_up_to_writes_selected_vectors_only() {
        let h = array![
            [4.0, 0.4, -0.2, 0.1],
            [0.4, 3.0, 0.3, -0.15],
            [-0.2, 0.3, 2.0, 0.25],
            [0.1, -0.15, 0.25, 1.5],
        ];
        let s = Array2::<Real>::eye(4);

        let mut baseline = SygvrSolver::new(4).unwrap();
        let (vals_ref, vecs_ref) = baseline.solve(&h, &s).unwrap();

        let mut partial = SygvrSolver::new(4).unwrap();
        partial.prepare_overlap(&s).unwrap();
        let mut h_work = h.clone();
        let mut vals = Array1::zeros(4);
        partial
            .solve_values_up_to_prepared_in_place(&mut h_work, &mut vals, 2)
            .unwrap();

        for i in 0..2 {
            assert!((vals[i] - vals_ref[i]).abs() < 1.0e-10);
        }
        assert!(vals[2].is_infinite());
        assert!(vals[3].is_infinite());
        for row in 0..4 {
            for col in 0..2 {
                assert!((h_work[[row, col]].abs() - vecs_ref[[row, col]].abs()).abs() < 1e-8);
            }
            assert_eq!(h_work[[row, 2]], 0.0);
            assert_eq!(h_work[[row, 3]], 0.0);
        }
    }

    #[test]
    fn test_sygvr_prepared_values_up_to_matches_full_generalized_vectors() {
        let h = array![
            [4.0, 0.4, -0.2, 0.1],
            [0.4, 3.0, 0.3, -0.15],
            [-0.2, 0.3, 2.0, 0.25],
            [0.1, -0.15, 0.25, 1.5],
        ];
        let s = array![
            [1.4, 0.08, -0.03, 0.02],
            [0.08, 1.3, 0.04, -0.01],
            [-0.03, 0.04, 1.2, 0.05],
            [0.02, -0.01, 0.05, 1.1],
        ];

        let mut baseline = SygvrSolver::new(4).unwrap();
        let (vals_ref, vecs_ref) = baseline.solve(&h, &s).unwrap();

        let mut partial = SygvrSolver::new(4).unwrap();
        partial.prepare_overlap(&s).unwrap();
        let mut h_work = h.clone();
        let mut vals = Array1::zeros(4);
        partial
            .solve_values_up_to_prepared_in_place(&mut h_work, &mut vals, 3)
            .unwrap();

        for i in 0..3 {
            assert!((vals[i] - vals_ref[i]).abs() < 1.0e-10);
            for row in 0..4 {
                assert!((h_work[[row, i]].abs() - vecs_ref[[row, i]].abs()).abs() < 1.0e-8);
            }
        }
    }

    #[test]
    fn test_sygvr_copying_path_allocates_hamiltonian_scratch_on_demand() {
        let h = array![[1.0, 0.5], [0.5, 2.0]];
        let s = array![[1.0, 0.2], [0.2, 1.0]];
        let mut solver = SygvrSolver::new(2).unwrap();
        assert!(solver.hmat.is_none());
        let _ = solver.solve(&h, &s).unwrap();
        assert_eq!(solver.hmat.as_ref().map(Array2::dim), Some((2, 2)));
    }

    #[test]
    fn test_sygvr_standard_stage_uses_dsyevr_mrrr_path() {
        let h = array![[1.0, 0.5], [0.5, 2.0]];
        let s = array![[1.0, 0.2], [0.2, 1.0]];

        reset_last_sygvr_standard_stage_for_tests();
        let mut solver = SygvrSolver::new(2).unwrap();
        let _ = solver.solve(&h, &s).unwrap();

        assert_eq!(
            last_sygvr_standard_stage_for_tests(),
            Some(SygvrStandardStage::Dsyevr)
        );
    }
}
