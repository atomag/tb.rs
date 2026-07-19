#[cfg(test)]
use std::cell::Cell;

use crate::{timing::Timer, Error, Real, Result};
use ndarray::{s, Array1, Array2};

use super::{
    cholesky_lower_in_place, cholesky_upper_in_place, copy_symmetric_from_upper_into,
    dsyevd::DsyevdScratch,
    dsygst::{
        dsygst_itype1_lower_in_place, dsygst_itype1_upper_in_place, dsygst_itype2_3_lower_in_place,
        dsygst_itype2_3_upper_in_place, DsygstScratch,
    },
    dtrmm::dtrmm,
    reduce_generalized_to_standard_in_place_with_scratch, solve_left_triangular_in_place,
    support::{lsame, xerbla},
    trsm_blocked::{solve_left_upper_nonunit_packed_in_place_with_scratch, TrsmBlockedScratch},
};

#[allow(dead_code)]
pub(crate) fn dsygvd(
    itype: i32,
    jobz: char,
    uplo: char,
    a: &mut Array2<Real>,
    b: &mut Array2<Real>,
    w: &mut [Real],
) -> Result<()> {
    let n = a.nrows();
    let wantz = lsame(jobz, 'V');
    let upper = lsame(uplo, 'U');

    let mut info = 0;
    if itype < 1 || itype > 3 {
        info = -1;
    } else if !(wantz || lsame(jobz, 'N')) {
        info = -2;
    } else if !(upper || lsame(uplo, 'L')) {
        info = -3;
    } else if a.ncols() != n || b.nrows() != n || b.ncols() != n {
        info = -6;
    }
    if info != 0 {
        return Err(xerbla("DSYGVD", info));
    }
    if w.len() < n {
        return Err(Error::InvalidInput(format!(
            "DSYGVD: W length {} is less than matrix order {}",
            w.len(),
            n
        )));
    }

    if n == 0 {
        return Ok(());
    }

    if upper {
        cholesky_upper_in_place(b)?;
        if itype == 1 {
            dsygst_itype1_upper_in_place(a, b)?;
        } else {
            dsygst_itype2_3_upper_in_place(a, b)?;
        }
    } else {
        cholesky_lower_in_place(b)?;
        if itype == 1 {
            dsygst_itype1_lower_in_place(a, b)?;
        } else {
            dsygst_itype2_3_lower_in_place(a, b)?;
        }
    }
    super::dsyevd::dsyevd(jobz, uplo, a, w)?;

    if wantz {
        if itype == 1 || itype == 2 {
            if upper {
                let bmat_diag_inv = (0..n).map(|i| 1.0 / b[[i, i]]).collect::<Vec<_>>();
                let mut trsm_scratch = TrsmBlockedScratch::new();
                solve_left_upper_nonunit_packed_in_place_with_scratch(
                    b.view(),
                    a.slice_mut(s![..n, ..n]),
                    false,
                    Some(&bmat_diag_inv),
                    &mut trsm_scratch,
                )?;
            } else {
                solve_left_triangular_in_place(b, a.slice_mut(s![..n, ..n]), false, true)?;
            }
        } else {
            let trans = if upper { 'T' } else { 'N' };
            dtrmm('L', uplo, trans, 'N', n, n, 1.0, b, a)?;
        }
    }

    Ok(())
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SygvdStandardStage {
    Dsyevd,
}

#[cfg(test)]
thread_local! {
    static LAST_SYGVD_STANDARD_STAGE: Cell<Option<SygvdStandardStage>> = const { Cell::new(None) };
}

#[cfg(test)]
fn record_sygvd_standard_stage(stage: SygvdStandardStage) {
    LAST_SYGVD_STANDARD_STAGE.with(|slot| slot.set(Some(stage)));
}

#[cfg(test)]
fn reset_last_sygvd_standard_stage_for_tests() {
    LAST_SYGVD_STANDARD_STAGE.with(|slot| slot.set(None));
}

#[cfg(test)]
fn last_sygvd_standard_stage_for_tests() -> Option<SygvdStandardStage> {
    LAST_SYGVD_STANDARD_STAGE.with(Cell::get)
}

pub(crate) struct SygvdSolver {
    n: usize,
    hmat: Option<Array2<Real>>,
    bmat: Array2<Real>,
    bmat_diag_inv: Vec<Real>,
    dsygst_scratch: DsygstScratch,
    trsm_scratch: TrsmBlockedScratch,
    dsyevd_scratch: DsyevdScratch,
    eigenvalues_work: Vec<Real>,
    overlap_prepared: bool,
}

struct SolveResult {
    vector_count: usize,
}

impl SygvdSolver {
    pub(crate) fn new(n: usize) -> Result<Self> {
        let mut solver = Self {
            n: 0,
            hmat: None,
            bmat: Array2::zeros((0, 0)),
            bmat_diag_inv: Vec::new(),
            dsygst_scratch: DsygstScratch::new(),
            trsm_scratch: TrsmBlockedScratch::new(),
            dsyevd_scratch: DsyevdScratch::new(),
            eigenvalues_work: Vec::new(),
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
        let (
            hmat_slot,
            bmat,
            bmat_diag_inv,
            dsygst_scratch,
            trsm_scratch,
            dsyevd_scratch,
            eigenvalues_work,
        ) = (
            &mut self.hmat,
            &self.bmat,
            &self.bmat_diag_inv,
            &mut self.dsygst_scratch,
            &mut self.trsm_scratch,
            &mut self.dsyevd_scratch,
            &mut self.eigenvalues_work,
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
            dsygst_scratch,
            trsm_scratch,
            dsyevd_scratch,
            eigenvalues_work,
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
        let dsygst_scratch = &mut self.dsygst_scratch;
        let trsm_scratch = &mut self.trsm_scratch;
        let dsyevd_scratch = &mut self.dsyevd_scratch;
        let eigenvalues_work = &mut self.eigenvalues_work;
        Self::write_solution_from_hamiltonian(
            hamiltonian,
            n,
            bmat,
            bmat_diag_inv,
            dsygst_scratch,
            trsm_scratch,
            dsyevd_scratch,
            eigenvalues_work,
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
        let dsygst_scratch = &mut self.dsygst_scratch;
        let trsm_scratch = &mut self.trsm_scratch;
        let dsyevd_scratch = &mut self.dsyevd_scratch;
        let eigenvalues_work = &mut self.eigenvalues_work;
        Self::write_values_into_hamiltonian(
            hamiltonian,
            n,
            bmat,
            bmat_diag_inv,
            dsygst_scratch,
            trsm_scratch,
            dsyevd_scratch,
            eigenvalues_work,
            eigenvalues_out,
            None,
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
        let dsygst_scratch = &mut self.dsygst_scratch;
        let trsm_scratch = &mut self.trsm_scratch;
        let dsyevd_scratch = &mut self.dsyevd_scratch;
        let eigenvalues_work = &mut self.eigenvalues_work;
        Self::write_values_into_hamiltonian(
            hamiltonian,
            n,
            bmat,
            bmat_diag_inv,
            dsygst_scratch,
            trsm_scratch,
            dsyevd_scratch,
            eigenvalues_work,
            eigenvalues_out,
            Some(iu),
        )
    }

    pub(crate) fn solve_values_up_to_selected_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        iu: usize,
        vector_selector: &mut dyn FnMut(&[Real], usize) -> usize,
    ) -> Result<usize> {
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
        let dsygst_scratch = &mut self.dsygst_scratch;
        let trsm_scratch = &mut self.trsm_scratch;
        let dsyevd_scratch = &mut self.dsyevd_scratch;
        let eigenvalues_work = &mut self.eigenvalues_work;
        Self::write_values_into_hamiltonian_dynamic(
            hamiltonian,
            n,
            bmat,
            bmat_diag_inv,
            dsygst_scratch,
            trsm_scratch,
            dsyevd_scratch,
            eigenvalues_work,
            eigenvalues_out,
            Some(iu),
            Some(vector_selector),
        )
    }

    pub(crate) fn reduce_prepared_symmetric_in_place(
        &mut self,
        matrix: &mut Array2<Real>,
    ) -> Result<()> {
        if !self.overlap_prepared {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: overlap not prepared; call prepare_overlap first"
                    .to_string(),
            ));
        }
        if matrix.nrows() != matrix.ncols() {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: matrix must be square".to_string(),
            ));
        }
        if matrix.nrows() != self.n || self.bmat.dim() != (self.n, self.n) {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: matrix dimension does not match prepared overlap"
                    .to_string(),
            ));
        }

        reduce_generalized_to_standard_in_place_with_scratch(
            matrix,
            &self.bmat,
            &mut self.dsygst_scratch,
        )
    }

    pub(crate) fn solve_standard_values_into_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
    ) -> Result<()> {
        self.solve_standard_values_maybe_limited_prepared_in_place(
            hamiltonian,
            eigenvalues_out,
            None,
        )
    }

    pub(crate) fn solve_standard_values_up_to_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        iu: usize,
    ) -> Result<()> {
        let n = hamiltonian.nrows();
        self.solve_standard_values_maybe_limited_prepared_in_place(
            hamiltonian,
            eigenvalues_out,
            Some(iu.min(n).max(1)),
        )
    }

    pub(crate) fn solve_standard_values_up_to_selected_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        iu: usize,
        vector_selector: &mut dyn FnMut(&[Real], usize) -> usize,
    ) -> Result<usize> {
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
        let dsyevd_scratch = &mut self.dsyevd_scratch;
        let eigenvalues_work = &mut self.eigenvalues_work;
        Self::write_standard_values_into_hamiltonian_dynamic(
            hamiltonian,
            n,
            bmat,
            bmat_diag_inv,
            trsm_scratch,
            dsyevd_scratch,
            eigenvalues_work,
            eigenvalues_out,
            Some(iu.min(n).max(1)),
            Some(vector_selector),
        )
    }

    fn solve_standard_values_maybe_limited_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        vector_limit: Option<usize>,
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
        let dsyevd_scratch = &mut self.dsyevd_scratch;
        let eigenvalues_work = &mut self.eigenvalues_work;
        Self::write_standard_values_into_hamiltonian(
            hamiltonian,
            n,
            bmat,
            bmat_diag_inv,
            trsm_scratch,
            dsyevd_scratch,
            eigenvalues_work,
            eigenvalues_out,
            vector_limit,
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
        if self.eigenvalues_work.len() != n {
            self.eigenvalues_work.resize(n, 0.0);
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
        dsygst_scratch: &mut DsygstScratch,
        trsm_scratch: &mut TrsmBlockedScratch,
        dsyevd_scratch: &mut DsyevdScratch,
        eigenvalues_work: &mut Vec<Real>,
        eigenvalues_out: &mut Array1<Real>,
        eigenvectors_out: &mut Array2<Real>,
    ) -> Result<()> {
        let handoff_started = Timer::start();
        let solved = Self::solve_hamiltonian_in_place(
            hamiltonian,
            bmat,
            bmat_diag_inv,
            dsygst_scratch,
            trsm_scratch,
            dsyevd_scratch,
            eigenvalues_work,
            None,
        )?;
        let SolveResult { vector_count } = solved;

        let m = vector_count.min(n).min(hamiltonian.ncols());
        if eigenvalues_work.iter().any(|value| !value.is_finite())
            || !prefix_columns_all_finite(hamiltonian, m)
        {
            return Err(Error::Numerical(
                "generalized_eigenvalue: non-finite solution encountered".to_string(),
            ));
        }

        copy_eigenvalues_out(eigenvalues_work, n, eigenvalues_out);

        if eigenvectors_out.dim() != (n, n) {
            *eigenvectors_out = Array2::zeros((n, n));
        } else if m < n {
            eigenvectors_out.fill(0.0);
        }
        eigenvectors_out
            .slice_mut(s![.., ..m])
            .assign(&hamiltonian.slice(s![.., ..m]));
        if diagnostic_env_var!("TB_DEBUG_EIGEN_TIMING").is_ok() {
            eprintln!(
                "DBG_EIGEN_TIMING solver=sygvd phase=handoff mode=solve_into n={} ms={:.3}",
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
        dsygst_scratch: &mut DsygstScratch,
        trsm_scratch: &mut TrsmBlockedScratch,
        dsyevd_scratch: &mut DsyevdScratch,
        eigenvalues_work: &mut Vec<Real>,
        eigenvalues_out: &mut Array1<Real>,
        vector_limit: Option<usize>,
    ) -> Result<()> {
        Self::write_values_into_hamiltonian_dynamic(
            hamiltonian,
            n,
            bmat,
            bmat_diag_inv,
            dsygst_scratch,
            trsm_scratch,
            dsyevd_scratch,
            eigenvalues_work,
            eigenvalues_out,
            vector_limit,
            None,
        )
        .map(|_| ())
    }

    fn write_values_into_hamiltonian_dynamic(
        hamiltonian: &mut Array2<Real>,
        n: usize,
        bmat: &Array2<Real>,
        bmat_diag_inv: &[Real],
        dsygst_scratch: &mut DsygstScratch,
        trsm_scratch: &mut TrsmBlockedScratch,
        dsyevd_scratch: &mut DsyevdScratch,
        eigenvalues_work: &mut Vec<Real>,
        eigenvalues_out: &mut Array1<Real>,
        vector_limit: Option<usize>,
        vector_selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
    ) -> Result<usize> {
        let handoff_started = Timer::start();
        let solved = Self::solve_hamiltonian_in_place_dynamic(
            hamiltonian,
            bmat,
            bmat_diag_inv,
            dsygst_scratch,
            trsm_scratch,
            dsyevd_scratch,
            eigenvalues_work,
            vector_limit,
            vector_selector,
        )?;
        let SolveResult { vector_count } = solved;

        let m = vector_count.min(n).min(hamiltonian.ncols());
        if eigenvalues_work.iter().any(|value| !value.is_finite())
            || !prefix_columns_all_finite(hamiltonian, m)
        {
            return Err(Error::Numerical(
                "generalized_eigenvalue: non-finite solution encountered".to_string(),
            ));
        }

        copy_eigenvalues_out(eigenvalues_work, n, eigenvalues_out);
        if diagnostic_env_var!("TB_DEBUG_EIGEN_TIMING").is_ok() {
            eprintln!(
                "DBG_EIGEN_TIMING solver=sygvd phase=handoff mode=solve_values n={} vectors={} ms={:.3}",
                n,
                vector_count,
                handoff_started.elapsed_ms()
            );
        }
        Ok(vector_count)
    }

    fn write_standard_values_into_hamiltonian(
        hamiltonian: &mut Array2<Real>,
        n: usize,
        bmat: &Array2<Real>,
        bmat_diag_inv: &[Real],
        trsm_scratch: &mut TrsmBlockedScratch,
        dsyevd_scratch: &mut DsyevdScratch,
        eigenvalues_work: &mut Vec<Real>,
        eigenvalues_out: &mut Array1<Real>,
        vector_limit: Option<usize>,
    ) -> Result<()> {
        Self::write_standard_values_into_hamiltonian_dynamic(
            hamiltonian,
            n,
            bmat,
            bmat_diag_inv,
            trsm_scratch,
            dsyevd_scratch,
            eigenvalues_work,
            eigenvalues_out,
            vector_limit,
            None,
        )
        .map(|_| ())
    }

    fn write_standard_values_into_hamiltonian_dynamic(
        hamiltonian: &mut Array2<Real>,
        n: usize,
        bmat: &Array2<Real>,
        bmat_diag_inv: &[Real],
        trsm_scratch: &mut TrsmBlockedScratch,
        dsyevd_scratch: &mut DsyevdScratch,
        eigenvalues_work: &mut Vec<Real>,
        eigenvalues_out: &mut Array1<Real>,
        vector_limit: Option<usize>,
        vector_selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
    ) -> Result<usize> {
        let handoff_started = Timer::start();
        let solved = Self::solve_standard_hamiltonian_in_place_dynamic(
            hamiltonian,
            bmat,
            bmat_diag_inv,
            trsm_scratch,
            dsyevd_scratch,
            eigenvalues_work,
            vector_limit,
            vector_selector,
        )?;
        let SolveResult { vector_count } = solved;

        let m = vector_count.min(n).min(hamiltonian.ncols());
        if eigenvalues_work.iter().any(|value| !value.is_finite())
            || !prefix_columns_all_finite(hamiltonian, m)
        {
            return Err(Error::Numerical(
                "generalized_eigenvalue: non-finite solution encountered".to_string(),
            ));
        }

        copy_eigenvalues_out(eigenvalues_work, n, eigenvalues_out);
        if diagnostic_env_var!("TB_DEBUG_EIGEN_TIMING").is_ok() {
            eprintln!(
                "DBG_EIGEN_TIMING solver=sygvd phase=handoff mode=solve_standard_values n={} vectors={} ms={:.3}",
                n,
                vector_count,
                handoff_started.elapsed_ms()
            );
        }
        Ok(vector_count)
    }

    fn solve_hamiltonian_in_place(
        hamiltonian: &mut Array2<Real>,
        bmat: &Array2<Real>,
        bmat_diag_inv: &[Real],
        dsygst_scratch: &mut DsygstScratch,
        trsm_scratch: &mut TrsmBlockedScratch,
        dsyevd_scratch: &mut DsyevdScratch,
        eigenvalues_work: &mut Vec<Real>,
        vector_limit: Option<usize>,
    ) -> Result<SolveResult> {
        Self::solve_hamiltonian_in_place_dynamic(
            hamiltonian,
            bmat,
            bmat_diag_inv,
            dsygst_scratch,
            trsm_scratch,
            dsyevd_scratch,
            eigenvalues_work,
            vector_limit,
            None,
        )
    }

    fn solve_hamiltonian_in_place_dynamic(
        hamiltonian: &mut Array2<Real>,
        bmat: &Array2<Real>,
        bmat_diag_inv: &[Real],
        dsygst_scratch: &mut DsygstScratch,
        trsm_scratch: &mut TrsmBlockedScratch,
        dsyevd_scratch: &mut DsyevdScratch,
        eigenvalues_work: &mut Vec<Real>,
        vector_limit: Option<usize>,
        vector_selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
    ) -> Result<SolveResult> {
        let debug_timing = diagnostic_env_var!("TB_DEBUG_EIGEN_TIMING").is_ok();
        let reduce_started = Timer::start();
        reduce_generalized_to_standard_in_place_with_scratch(hamiltonian, bmat, dsygst_scratch)?;
        let reduce_ms = reduce_started.elapsed_ms();

        let solve_started = Timer::start();
        #[cfg(test)]
        record_sygvd_standard_stage(SygvdStandardStage::Dsyevd);
        eigenvalues_work.resize(hamiltonian.nrows(), 0.0);
        let vector_count = super::dsyevd::dsyevd_with_scratch_vector_limit_dynamic(
            'V',
            'U',
            hamiltonian,
            eigenvalues_work,
            dsyevd_scratch,
            vector_limit,
            vector_selector,
        )?;
        let solved = SolveResult { vector_count };
        let solve_ms = solve_started.elapsed_ms();

        let backtransform_started = Timer::start();
        solve_left_upper_nonunit_packed_in_place_with_scratch(
            bmat.view(),
            hamiltonian.slice_mut(s![.., ..solved.vector_count]),
            false,
            Some(bmat_diag_inv),
            trsm_scratch,
        )?;
        let backtransform_ms = backtransform_started.elapsed_ms();
        if debug_timing {
            eprintln!(
                "DBG_EIGEN_TIMING solver=sygvd phase=core n={} reduce_ms={:.3} dsyevd_ms={:.3} backtransform_ms={:.3}",
                hamiltonian.nrows(),
                reduce_ms,
                solve_ms,
                backtransform_ms
            );
        }
        Ok(solved)
    }

    fn solve_standard_hamiltonian_in_place_dynamic(
        hamiltonian: &mut Array2<Real>,
        bmat: &Array2<Real>,
        bmat_diag_inv: &[Real],
        trsm_scratch: &mut TrsmBlockedScratch,
        dsyevd_scratch: &mut DsyevdScratch,
        eigenvalues_work: &mut Vec<Real>,
        vector_limit: Option<usize>,
        vector_selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
    ) -> Result<SolveResult> {
        let debug_timing = diagnostic_env_var!("TB_DEBUG_EIGEN_TIMING").is_ok();
        let solve_started = Timer::start();
        #[cfg(test)]
        record_sygvd_standard_stage(SygvdStandardStage::Dsyevd);
        eigenvalues_work.resize(hamiltonian.nrows(), 0.0);
        let vector_count = super::dsyevd::dsyevd_with_scratch_vector_limit_dynamic(
            'V',
            'U',
            hamiltonian,
            eigenvalues_work,
            dsyevd_scratch,
            vector_limit,
            vector_selector,
        )?;
        let solved = SolveResult { vector_count };
        let solve_ms = solve_started.elapsed_ms();

        let backtransform_started = Timer::start();
        solve_left_upper_nonunit_packed_in_place_with_scratch(
            bmat.view(),
            hamiltonian.slice_mut(s![.., ..solved.vector_count]),
            false,
            Some(bmat_diag_inv),
            trsm_scratch,
        )?;
        let backtransform_ms = backtransform_started.elapsed_ms();
        if debug_timing {
            eprintln!(
                "DBG_EIGEN_TIMING solver=sygvd phase=core_standard n={} dsyevd_ms={:.3} backtransform_ms={:.3}",
                hamiltonian.nrows(),
                solve_ms,
                backtransform_ms
            );
        }
        Ok(solved)
    }
}

fn prefix_columns_all_finite(matrix: &Array2<Real>, cols: usize) -> bool {
    let cols = cols.min(matrix.ncols());
    for row in 0..matrix.nrows() {
        for col in 0..cols {
            if !matrix[[row, col]].is_finite() {
                return false;
            }
        }
    }
    true
}

fn copy_eigenvalues_out(eigenvalues: &[Real], n: usize, eigenvalues_out: &mut Array1<Real>) {
    let nvals = eigenvalues.len().min(n);
    if eigenvalues_out.len() != n {
        *eigenvalues_out = Array1::zeros(n);
    }
    if nvals < n {
        eigenvalues_out.fill(0.0);
    }
    if let Some(out) = eigenvalues_out.as_slice_mut() {
        out[..nvals].copy_from_slice(&eigenvalues[..nvals]);
    } else {
        for (dst, src) in eigenvalues_out
            .slice_mut(s![..nvals])
            .iter_mut()
            .zip(&eigenvalues[..nvals])
        {
            *dst = *src;
        }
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
    fn test_sygvd_prepared_values_up_to_keeps_all_values_and_limits_vectors() {
        let h = array![[1.0, 0.5, 0.1], [0.5, 2.0, 0.2], [0.1, 0.2, 3.0],];
        let s = array![[1.0, 0.2, 0.0], [0.2, 1.0, 0.1], [0.0, 0.1, 1.0],];

        let mut baseline = SygvdSolver::new(3).unwrap();
        let (vals_ref, vecs_ref) = baseline.solve(&h, &s).unwrap();

        let mut in_place = SygvdSolver::new(3).unwrap();
        in_place.prepare_overlap(&s).unwrap();
        let mut h_work = h.clone();
        let mut vals = Array1::zeros(3);
        in_place
            .solve_values_up_to_prepared_in_place(&mut h_work, &mut vals, 2)
            .unwrap();

        for i in 0..3 {
            assert!((vals[i] - vals_ref[i]).abs() < 1e-12);
        }
        for i in 0..3 {
            for j in 0..2 {
                assert!((h_work[[i, j]].abs() - vecs_ref[[i, j]].abs()).abs() < 1e-10);
            }
            assert!(h_work[[i, 2]].abs() < 1e-14);
        }
    }

    #[test]
    fn test_sygvd_prepared_values_up_to_preserves_water_occupied_projector() {
        // Water g-xTB cycle-4 Fock/overlap.  Its standard-form tridiagonal has
        // a numerically deflated block whose fourth eigenvector is occupied.
        // Recovering selected vectors as one unsplit tridiagonal block replaces
        // that orbital and corrupts the AO density while leaving all
        // eigenvalues unchanged.
        let h = array![
            [
                -1.02491710741178643e0,
                7.09269962363531198e-16,
                -5.11239005372017552e-2,
                -2.44267199219299599e-16,
                -5.95525981749701838e-1,
                -5.95525981749701394e-1
            ],
            [
                7.09269962363531198e-16,
                -4.18242335640915286e-1,
                -2.61106810377127084e-16,
                -3.23442246751307000e-15,
                -3.05964088613193574e-1,
                3.05964088613194019e-1
            ],
            [
                -5.11239005372017552e-2,
                -2.61106810377127084e-16,
                -4.21087278931590925e-1,
                4.11201245195291420e-15,
                -2.64891512532193341e-1,
                -2.64891512532193341e-1
            ],
            [
                -2.44267199219299599e-16,
                -3.23442246751307000e-15,
                4.11201245195291420e-15,
                -4.15084535132855148e-1,
                -2.91921440834590043e-16,
                2.40433336666369537e-15
            ],
            [
                -5.95525981749701838e-1,
                -3.05964088613193574e-1,
                -2.64891512532193341e-1,
                -2.91921440834590043e-16,
                -4.79837230036898266e-1,
                -2.61883439802687024e-1
            ],
            [
                -5.95525981749701394e-1,
                3.05964088613194019e-1,
                -2.64891512532193341e-1,
                2.40433336666369537e-15,
                -2.61883439802687024e-1,
                -4.79837230036899154e-1
            ],
        ];
        let s = array![
            [
                1.00000000000000022e0,
                0.0,
                0.0,
                0.0,
                4.78657946399821732e-1,
                4.78657946399821732e-1
            ],
            [
                0.0,
                9.99999999999999889e-1,
                0.0,
                0.0,
                3.64989066019446418e-1,
                -3.64989066019446418e-1
            ],
            [
                0.0,
                0.0,
                9.99999999999999889e-1,
                0.0,
                2.82606701152412543e-1,
                2.82606701152412543e-1
            ],
            [0.0, 0.0, 0.0, 9.99999999999999889e-1, 0.0, 0.0],
            [
                4.78657946399821732e-1,
                3.64989066019446418e-1,
                2.82606701152412543e-1,
                0.0,
                9.99999999999999889e-1,
                2.07113370728639806e-1
            ],
            [
                4.78657946399821732e-1,
                -3.64989066019446418e-1,
                2.82606701152412543e-1,
                0.0,
                2.07113370728639806e-1,
                9.99999999999999889e-1
            ],
        ];

        let mut full_solver = SygvdSolver::new(6).unwrap();
        let (full_values, full_vectors) = full_solver.solve(&h, &s).unwrap();
        let full_projector = full_vectors
            .slice(s![.., ..4])
            .dot(&full_vectors.slice(s![.., ..4]).t());

        let mut limited_solver = SygvdSolver::new(6).unwrap();
        limited_solver.prepare_overlap(&s).unwrap();
        let mut limited_vectors = h.clone();
        let mut limited_values = Array1::zeros(6);
        limited_solver
            .solve_values_up_to_prepared_in_place(&mut limited_vectors, &mut limited_values, 4)
            .unwrap();
        let limited_prefix = limited_vectors.slice(s![.., ..4]);
        let limited_projector = limited_prefix.dot(&limited_prefix.t());
        let projector_error = (&limited_projector - &full_projector)
            .iter()
            .fold(0.0_f64, |maximum, value| maximum.max(value.abs()));
        let value_error = limited_values
            .iter()
            .zip(full_values.iter())
            .fold(0.0_f64, |maximum, (limited, full)| {
                maximum.max((limited - full).abs())
            });

        assert!(value_error < 1.0e-12, "eigenvalue error {value_error:.3e}");
        assert!(
            projector_error < 1.0e-10,
            "occupied projector error {projector_error:.3e}"
        );
    }

    #[test]
    fn test_sygvd_prepared_values_up_to_selected_grows_vector_count() {
        let h = array![
            [1.0, 0.5, 0.1, -0.2],
            [0.5, 2.0, 0.2, 0.1],
            [0.1, 0.2, 3.0, 0.3],
            [-0.2, 0.1, 0.3, 4.0],
        ];
        let s = array![
            [1.0, 0.2, 0.0, 0.0],
            [0.2, 1.0, 0.1, 0.0],
            [0.0, 0.1, 1.0, 0.1],
            [0.0, 0.0, 0.1, 1.0],
        ];

        let mut baseline = SygvdSolver::new(4).unwrap();
        let (vals_ref, vecs_ref) = baseline.solve(&h, &s).unwrap();

        let mut in_place = SygvdSolver::new(4).unwrap();
        in_place.prepare_overlap(&s).unwrap();
        let mut h_work = h.clone();
        let mut vals = Array1::zeros(4);
        let mut selector_calls = 0usize;
        let mut selector = |values: &[Real], initial_limit: usize| {
            selector_calls += 1;
            assert_eq!(initial_limit, 2);
            assert_eq!(values.len(), 4);
            for pair in values.windows(2) {
                assert!(pair[0] <= pair[1]);
            }
            3
        };

        let accepted = in_place
            .solve_values_up_to_selected_prepared_in_place(&mut h_work, &mut vals, 2, &mut selector)
            .unwrap();

        assert_eq!(selector_calls, 1);
        assert_eq!(accepted, 3);
        for i in 0..4 {
            assert!((vals[i] - vals_ref[i]).abs() < 1e-12);
        }
        for i in 0..4 {
            for j in 0..3 {
                assert!((h_work[[i, j]].abs() - vecs_ref[[i, j]].abs()).abs() < 1e-10);
            }
            assert!(h_work[[i, 3]].abs() < 1e-14);
        }
    }

    #[test]
    fn test_sygvd_standard_stage_uses_dsyevd_path() {
        let h = array![[1.0, 0.5], [0.5, 2.0]];
        let s = array![[1.0, 0.2], [0.2, 1.0]];

        reset_last_sygvd_standard_stage_for_tests();
        let mut solver = SygvdSolver::new(2).unwrap();
        let _ = solver.solve(&h, &s).unwrap();

        assert_eq!(
            last_sygvd_standard_stage_for_tests(),
            Some(SygvdStandardStage::Dsyevd)
        );
    }

    #[test]
    fn test_dsygvd_itype1_upper_vectors_matches_solver() {
        let h = array![[1.0, 0.5], [0.5, 2.0]];
        let s = array![[1.0, 0.2], [0.2, 1.0]];
        let mut a = h.clone();
        let mut b = s.clone();
        let mut w = vec![0.0; 2];

        dsygvd(1, 'V', 'U', &mut a, &mut b, &mut w).unwrap();

        let mut solver = SygvdSolver::new(2).unwrap();
        let (expected_w, expected_z) = solver.solve(&h, &s).unwrap();
        for i in 0..2 {
            assert!((w[i] - expected_w[i]).abs() < 1e-12);
        }

        let projector = a.dot(&a.t());
        let expected_projector = expected_z.dot(&expected_z.t());
        let diff = projector - expected_projector;
        assert!(diff.iter().all(|value| value.abs() < 1e-12));
    }

    fn assert_dsygvd_residual(itype: i32, uplo: char) {
        let h = array![[1.3, 0.2, -0.1], [0.2, 2.1, 0.15], [-0.1, 0.15, 1.7],];
        let s = array![[1.5, 0.1, 0.05], [0.1, 1.4, -0.02], [0.05, -0.02, 1.3],];
        let mut a = h.clone();
        let mut b = s.clone();
        let mut w = vec![0.0; 3];

        dsygvd(itype, 'V', uplo, &mut a, &mut b, &mut w).unwrap();

        for pair in w.windows(2) {
            assert!(pair[0] <= pair[1]);
        }

        let (lhs, mut rhs) = match itype {
            1 => (h.dot(&a), s.dot(&a)),
            2 => (h.dot(&s).dot(&a), a.clone()),
            3 => (s.dot(&h).dot(&a), a.clone()),
            _ => unreachable!(),
        };
        for j in 0..rhs.ncols() {
            for i in 0..rhs.nrows() {
                rhs[[i, j]] *= w[j];
            }
        }
        let residual = lhs - rhs;
        let residual_max = residual.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(
            residual_max < 1.0e-9,
            "itype={itype} uplo={uplo} residual max error = {residual_max:e}"
        );
    }

    #[test]
    fn test_dsygvd_itype2_upper_vectors_satisfy_generalized_residual() {
        assert_dsygvd_residual(2, 'U');
    }

    #[test]
    fn test_dsygvd_itype3_upper_vectors_satisfy_generalized_residual() {
        assert_dsygvd_residual(3, 'U');
    }

    #[test]
    fn test_dsygvd_lower_vectors_satisfy_generalized_residuals() {
        assert_dsygvd_residual(1, 'L');
        assert_dsygvd_residual(2, 'L');
        assert_dsygvd_residual(3, 'L');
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
