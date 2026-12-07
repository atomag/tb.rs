use crate::{timing::Timer, Error, Real, Result};
use ndarray::{s, Array1, Array2};

use super::{
    copy_symmetric_from_upper_into,
    dstemr::EigenRange,
    dsyevr::DsyevrScratch,
    reduce_generalized_to_standard_in_place,
    trsm_blocked::{solve_left_upper_nonunit_packed_in_place_with_scratch, TrsmBlockedScratch},
};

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
        let handoff_started = Timer::start();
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
        if diagnostic_env_var!("TB_DEBUG_EIGEN_TIMING").is_ok() {
            eprintln!(
                "DBG_EIGEN_TIMING solver=sygvr phase=handoff mode=solve_into n={} ms={:.3}",
                n,
                handoff_started.elapsed_ms()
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
        let handoff_started = Timer::start();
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
        if diagnostic_env_var!("TB_DEBUG_EIGEN_TIMING").is_ok() {
            eprintln!(
                "DBG_EIGEN_TIMING solver=sygvr phase=handoff mode=solve_values n={} ms={:.3}",
                n,
                handoff_started.elapsed_ms()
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
        let debug_timing = diagnostic_env_var!("TB_DEBUG_EIGEN_TIMING").is_ok();
        let reduce_started = Timer::start();
        reduce_generalized_to_standard_in_place(hamiltonian, bmat)?;
        let reduce_ms = reduce_started.elapsed_ms();

        let projector_debug = diagnostic_env_var!("TB_DEBUG_PROJECTOR").is_ok();
        let solve_started = Timer::start();
        let reduced_matrix = if projector_debug {
            Some(hamiltonian.clone())
        } else {
            None
        };
        let (m, eigenvalues, eigenvectors) = super::dsyevr::dsyevr_with_range_and_scratch(
            'V',
            range,
            'U',
            hamiltonian,
            dsyevr_scratch,
            usize::MAX,
        )?;
        let mut solved = SolveResult {
            m,
            eigenvalues,
            eigenvectors,
        };
        let solve_ms = solve_started.elapsed_ms();
        if projector_debug {
            let reduced_eigenvalues = solved.eigenvalues.slice(s![..solved.m]).to_owned();
            let reduced_vectors = solved.eigenvectors.slice(s![.., ..solved.m]).to_owned();
            super::store_last_sygvr_reduced_solution(
                reduced_matrix.as_ref().expect("reduced matrix snapshot"),
                &reduced_eigenvalues,
                &reduced_vectors,
            );
        }

        let backtransform_started = Timer::start();
        solve_left_upper_nonunit_packed_in_place_with_scratch(
            bmat.view(),
            solved.eigenvectors.slice_mut(s![.., ..solved.m]),
            false,
            Some(bmat_diag_inv),
            trsm_scratch,
        )?;
        let backtransform_ms = backtransform_started.elapsed_ms();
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
