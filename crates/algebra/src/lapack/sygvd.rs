#[cfg(test)]
use std::cell::Cell;

use crate::{timing::Timer, Error, Real, Result};
use ndarray::{s, Array1, Array2};
use std::sync::Arc;

use super::{
    cholesky_lower_in_place, cholesky_upper_in_place, copy_symmetric_from_upper_into,
    dgemm::dgemm_mat_mul,
    dsyevd::DsyevdScratch,
    dsygst::{
        dsygst_itype1_lower_in_place, dsygst_itype1_upper_in_place, dsygst_itype2_3_lower_in_place,
        dsygst_itype2_3_upper_in_place,
    },
    dtrmm::dtrmm,
    solve_left_triangular_in_place,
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

/// Column/row panel width for the cached-congruence reduction and the
/// cached-inverse back-transform.
///
/// The panels exist to skip the structurally-zero half of the triangular
/// factor, not to schedule anything: a panel of width `NB` starting at index
/// `j0` contracts over `j0 + NB` rows instead of all `n`, which halves the
/// arithmetic against treating `X` as a dense square matrix. Each panel is
/// still one whole GEMM, so the parallelism stays where it already is, inside
/// that GEMM.
///
/// The width only has to be wide enough that a panel is a substantial GEMM and
/// narrow enough that the retained zero triangle (`n^2 * NB` flops) stays
/// small. A release-LTO tournament on 66--396 AO g-xTB systems selected `128`:
/// it preserves the 66/132 AO crossover while reducing 198--396 AO wall time.
/// Correctness does not depend on it, only floating-point reassociation at the
/// boundary.
const CONGRUENCE_PANEL: usize = 128;

/// Cached explicit inverse of the overlap Cholesky factor.
///
/// `dsygst` reduces `H C = S C E` to standard form by a sequence of triangular
/// solves and rank-2k updates against `U` (where `S = U^T U`). Those are
/// inherently serial in the block index and the rank-2k kernel here is a
/// scalar dot-product loop, so the reduction runs at a small fraction of the
/// machine's GEMM rate. Because `S` is fixed for a whole SCF, `X = U^-1` can be
/// formed once per geometry and each iteration's reduction becomes
/// `H' = X^T H X`: two GEMMs on the already-parallel blocked kernel.
///
/// The same `X` turns the eigenvector back-transform `U C = Z` into `C = X Z`,
/// another GEMM in place of a triangular solve.
struct CongruenceCache {
    /// `X = U^-1`, upper triangular, strictly-lower entries held at zero.
    xmat: Array2<Real>,
    /// `X^T`, lower triangular. Materialized so the second product is a plain
    /// GEMM rather than one over a transposed view.
    xtmat: Array2<Real>,
}

/// Mutable storage used by a prepared SYGVD solve.
///
/// This is deliberately separate from the prepared overlap state. Independent
/// pencils solved sequentially can retain their own `X`/`X^T` transforms while
/// sharing one execution workspace.
pub(crate) struct SygvdExecutionWorkspace {
    /// `n x n` intermediate holding `H X`.
    congruence_work: Array2<Real>,
    dsyevd_scratch: DsyevdScratch,
    eigenvalues_work: Vec<Real>,
}

impl SygvdExecutionWorkspace {
    pub(crate) fn new(n: usize) -> Self {
        let mut workspace = Self::empty();
        workspace.ensure_capacity(n);
        workspace
    }

    fn empty() -> Self {
        Self {
            congruence_work: Array2::zeros((0, 0)),
            dsyevd_scratch: DsyevdScratch::new(),
            eigenvalues_work: Vec::new(),
        }
    }

    fn ensure_capacity(&mut self, n: usize) {
        if self.congruence_work.dim() != (n, n) {
            self.congruence_work = Array2::zeros((n, n));
        }
        if self.eigenvalues_work.len() != n {
            self.eigenvalues_work.resize(n, 0.0);
        }
    }

    fn release(&mut self) {
        *self = Self::empty();
    }
}

pub(crate) struct SygvdSolver {
    n: usize,
    hmat: Option<Array2<Real>>,
    bmat: Array2<Real>,
    bmat_diag_inv: Vec<Real>,
    congruence: Arc<CongruenceCache>,
    trsm_scratch: Option<TrsmBlockedScratch>,
    execution_workspace: SygvdExecutionWorkspace,
    overlap_prepared: bool,
    use_faer_standard_eigensolver: bool,
}

pub(super) fn faer_self_adjoint_eigen_into(
    matrix: &mut Array2<Real>,
    eigenvalues: &mut [Real],
) -> Result<usize> {
    let n = matrix.nrows();
    if matrix.ncols() != n || eigenvalues.len() < n {
        return Err(Error::InvalidInput(
            "generalized_eigenvalue: faer workspace shape mismatch".to_string(),
        ));
    }
    if n == 0 {
        return Ok(0);
    }

    use faer::{Mat, Side};
    let input = Mat::<Real>::from_fn(n, n, |row, col| matrix[[row.min(col), row.max(col)]]);
    let decomposition = input.self_adjoint_eigen(Side::Upper).map_err(|error| {
        Error::Numerical(format!(
            "generalized_eigenvalue: faer self-adjoint decomposition failed: {error:?}"
        ))
    })?;
    let diagonal = decomposition.S().column_vector();
    for index in 0..n {
        eigenvalues[index] = diagonal[index];
    }
    let vectors = decomposition.U();
    for row in 0..n {
        for col in 0..n {
            matrix[[row, col]] = vectors[(row, col)];
        }
    }
    Ok(n)
}

/// `a <- X^T a X`, with only the upper triangle of `a` read and written.
///
/// Mirrors the caller's upper triangle into the lower one first, so a dirty
/// lower triangle is ignored exactly as `dsygst` ignores it.
fn reduce_by_congruence(
    a: &mut Array2<Real>,
    cache: &CongruenceCache,
    work: &mut Array2<Real>,
) -> Result<()> {
    let n = a.nrows();
    if n == 0 {
        return Ok(());
    }

    for row in 0..n {
        for col in (row + 1)..n {
            a[[col, row]] = a[[row, col]];
        }
    }

    // work = a * X. Column panel `j0..j1` of X is zero below row `j1`, so the
    // contraction stops there.
    for j0 in (0..n).step_by(CONGRUENCE_PANEL) {
        let j1 = (j0 + CONGRUENCE_PANEL).min(n);
        let (a_view, x_view) = (a.slice(s![.., ..j1]), cache.xmat.slice(s![..j1, j0..j1]));
        dgemm_mat_mul(1.0, a_view, x_view, 0.0, work.slice_mut(s![.., j0..j1]))?;
    }

    // a = X^T * work, upper triangle only. Row panel `i0..i1` of X^T is zero
    // beyond column `i1`, so the contraction stops there as well.
    for i0 in (0..n).step_by(CONGRUENCE_PANEL) {
        let i1 = (i0 + CONGRUENCE_PANEL).min(n);
        let (xt_view, work_view) = (
            cache.xtmat.slice(s![i0..i1, ..i1]),
            work.slice(s![..i1, i0..]),
        );
        dgemm_mat_mul(1.0, xt_view, work_view, 0.0, a.slice_mut(s![i0..i1, i0..]))?;
    }

    Ok(())
}

/// `z <- X z`, the eigenvector back-transform, as a GEMM against the cached
/// inverse instead of a triangular solve against `U`.
fn back_transform_by_inverse(
    z: &mut Array2<Real>,
    cache: &CongruenceCache,
    work: &mut Array2<Real>,
    cols: usize,
) -> Result<()> {
    let n = z.nrows();
    if n == 0 || cols == 0 {
        return Ok(());
    }

    // Row panel `i0..i1` of X is zero left of column `i0`.
    for i0 in (0..n).step_by(CONGRUENCE_PANEL) {
        let i1 = (i0 + CONGRUENCE_PANEL).min(n);
        dgemm_mat_mul(
            1.0,
            cache.xmat.slice(s![i0..i1, i0..]),
            z.slice(s![i0.., ..cols]),
            0.0,
            work.slice_mut(s![i0..i1, ..cols]),
        )?;
    }
    z.slice_mut(s![.., ..cols])
        .assign(&work.slice(s![.., ..cols]));
    Ok(())
}

struct SolveResult {
    vector_count: usize,
}

/// The prepared-overlap state plus every reusable buffer one solve needs.
///
/// Bundling these keeps the reduce / diagonalize / back-transform helpers to a
/// single borrow of the solver rather than seven parallel field borrows.
struct SolveContext<'a> {
    congruence: &'a CongruenceCache,
    workspace: &'a mut SygvdExecutionWorkspace,
    use_faer_standard_eigensolver: bool,
}

impl SolveContext<'_> {
    /// Reduce `H C = S C E` to standard form in place.
    fn reduce(&mut self, hamiltonian: &mut Array2<Real>) -> Result<()> {
        reduce_by_congruence(
            hamiltonian,
            self.congruence,
            &mut self.workspace.congruence_work,
        )
    }

    /// Recover the generalized eigenvectors from the standard-form ones.
    fn back_transform(&mut self, vectors: &mut Array2<Real>, cols: usize) -> Result<()> {
        back_transform_by_inverse(
            vectors,
            self.congruence,
            &mut self.workspace.congruence_work,
            cols,
        )
    }
}

impl SygvdSolver {
    pub(crate) fn new(n: usize) -> Result<Self> {
        let mut solver = Self {
            n: 0,
            hmat: None,
            bmat: Array2::zeros((0, 0)),
            bmat_diag_inv: Vec::new(),
            congruence: Arc::new(CongruenceCache {
                xmat: Array2::zeros((0, 0)),
                xtmat: Array2::zeros((0, 0)),
            }),
            trsm_scratch: Some(TrsmBlockedScratch::new()),
            execution_workspace: SygvdExecutionWorkspace::empty(),
            overlap_prepared: false,
            use_faer_standard_eigensolver: false,
        };
        solver.ensure_capacity(n);
        Ok(solver)
    }

    pub(crate) fn use_faer_standard_eigensolver(&mut self) {
        self.use_faer_standard_eigensolver = true;
    }

    pub(crate) fn prepare_overlap(&mut self, overlap: &Array2<Real>) -> Result<()> {
        if overlap.nrows() != overlap.ncols() {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: overlap matrix must be square".to_string(),
            ));
        }

        let n = overlap.nrows();
        self.overlap_prepared = false;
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
        self.build_congruence_cache(n)?;
        self.overlap_prepared = true;
        Ok(())
    }

    pub(crate) fn prepared_congruence_matrix(&self) -> Result<&Array2<Real>> {
        if !self.overlap_prepared {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: overlap has not been prepared".to_string(),
            ));
        }
        Ok(&self.congruence.xmat)
    }

    /// Form `X = U^-1` once for this overlap.
    ///
    /// Solved panel by panel rather than as one `n`-column triangular solve.
    /// The identity block for columns `j0..j1` is zero below row `j1`, and `U`
    /// is upper triangular, so those columns of `X` are zero below `j1` too and
    /// the panel only needs the leading `j1 x j1` system. That halves the work
    /// against solving the full square right-hand side.
    ///
    /// The whole cost lands once per geometry and is repaid by the first SCF
    /// iteration it serves.
    fn build_congruence_cache(&mut self, n: usize) -> Result<()> {
        // A geometry replacement detaches from the old prepared pencil without
        // copying its AO-square matrices. Existing forks retain their geometry.
        if Arc::get_mut(&mut self.congruence).is_none() {
            self.congruence = Arc::new(CongruenceCache {
                xmat: Array2::zeros((0, 0)),
                xtmat: Array2::zeros((0, 0)),
            });
        }
        let cache = Arc::get_mut(&mut self.congruence).expect("unique preparation owner");
        if cache.xmat.dim() != (n, n) {
            cache.xmat = Array2::zeros((n, n));
            cache.xtmat = Array2::zeros((n, n));
        }
        if n == 0 {
            return Ok(());
        }

        cache.xmat.fill(0.0);
        for i in 0..n {
            cache.xmat[[i, i]] = 1.0;
        }
        for j0 in (0..n).step_by(CONGRUENCE_PANEL) {
            let j1 = (j0 + CONGRUENCE_PANEL).min(n);
            solve_left_upper_nonunit_packed_in_place_with_scratch(
                self.bmat.slice(s![..j1, ..j1]),
                cache.xmat.slice_mut(s![..j1, j0..j1]),
                false,
                Some(&self.bmat_diag_inv[..j1]),
                self.trsm_scratch
                    .get_or_insert_with(TrsmBlockedScratch::new),
            )?;
        }
        for row in 0..n {
            for col in row..n {
                cache.xtmat[[col, row]] = cache.xmat[[row, col]];
            }
        }
        Ok(())
    }

    /// Release setup-only overlap factorization and unused owned solve storage.
    ///
    /// Prepared solves depend only on the retained congruence matrices. Callers
    /// that route those solves through an external workspace do not need to
    /// retain the Cholesky factor, its diagonal reciprocals, TRSM packing
    /// buffers, or this solver's private execution workspace.
    pub(crate) fn release_preparation_storage(&mut self) -> Result<()> {
        if !self.prepared_dimensions_match(self.n) {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: overlap not prepared; call prepare_overlap first"
                    .to_string(),
            ));
        }
        self.bmat = Array2::zeros((0, 0));
        self.bmat_diag_inv = Vec::new();
        self.trsm_scratch = None;
        self.execution_workspace.release();
        Ok(())
    }

    /// Share only the immutable geometry transform. No execution buffer or
    /// Cholesky preparation workspace is cloned or allocated by this operation.
    pub(crate) fn fork_prepared(&self) -> Result<Self> {
        if !self.prepared_dimensions_match(self.n) {
            return Err(Error::InvalidInput(
                "cannot share an unprepared SYGVD pencil".into(),
            ));
        }
        Ok(Self {
            n: self.n,
            hmat: None,
            bmat: Array2::zeros((0, 0)),
            bmat_diag_inv: Vec::new(),
            congruence: Arc::clone(&self.congruence),
            trsm_scratch: None,
            execution_workspace: SygvdExecutionWorkspace::empty(),
            overlap_prepared: true,
            use_faer_standard_eigensolver: self.use_faer_standard_eigensolver,
        })
    }

    fn prepared_dimensions_match(&self, n: usize) -> bool {
        self.overlap_prepared
            && self.n == n
            && self.congruence.xmat.dim() == (n, n)
            && self.congruence.xtmat.dim() == (n, n)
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
        if self.hmat.as_ref().map(Array2::dim) != Some((n, n)) {
            self.hmat = Some(Array2::zeros((n, n)));
        }
        self.execution_workspace.ensure_capacity(n);
        let Self {
            hmat: hmat_slot,
            congruence,
            execution_workspace,
            use_faer_standard_eigensolver,
            ..
        } = self;
        let hmat = hmat_slot
            .as_mut()
            .expect("hamiltonian scratch must be initialized");
        copy_symmetric_from_upper_into(hamiltonian, hmat);
        let mut context = SolveContext {
            congruence,
            workspace: execution_workspace,
            use_faer_standard_eigensolver: *use_faer_standard_eigensolver,
        };
        Self::write_solution_from_hamiltonian(
            hmat,
            n,
            &mut context,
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
        if !self.prepared_dimensions_match(hamiltonian.nrows()) {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: Hamiltonian dimension does not match prepared overlap"
                    .to_string(),
            ));
        }

        let n = hamiltonian.nrows();
        let mut context = self.solve_context();
        Self::write_solution_from_hamiltonian(
            hamiltonian,
            n,
            &mut context,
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
        if !self.prepared_dimensions_match(hamiltonian.nrows()) {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: Hamiltonian dimension does not match prepared overlap"
                    .to_string(),
            ));
        }

        let n = hamiltonian.nrows();
        let mut context = self.solve_context();
        Self::write_values_into_hamiltonian(hamiltonian, n, &mut context, eigenvalues_out, None)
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
        if !self.prepared_dimensions_match(hamiltonian.nrows()) {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: Hamiltonian dimension does not match prepared overlap"
                    .to_string(),
            ));
        }

        let n = hamiltonian.nrows();
        let iu = iu.min(n).max(1);
        let mut context = self.solve_context();
        Self::write_values_into_hamiltonian(hamiltonian, n, &mut context, eigenvalues_out, Some(iu))
    }

    #[cfg(test)]
    pub(crate) fn solve_values_in_range_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        first_vector: usize,
        vector_count: usize,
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
        if !self.prepared_dimensions_match(hamiltonian.nrows()) {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: Hamiltonian dimension does not match prepared overlap"
                    .to_string(),
            ));
        }
        let n = hamiltonian.nrows();
        if first_vector > n || vector_count > n.saturating_sub(first_vector) {
            return Err(Error::InvalidInput(format!(
                "generalized_eigenvalue: vector range [{first_vector}, {}) exceeds order {n}",
                first_vector.saturating_add(vector_count)
            )));
        }
        let mut context = self.solve_context();
        Self::write_values_in_range_into_hamiltonian(
            hamiltonian,
            n,
            &mut context,
            eigenvalues_out,
            first_vector,
            vector_count,
        )
    }

    pub(crate) fn solve_values_up_to_prepared_in_place_with_workspace(
        &self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        iu: usize,
        workspace: &mut SygvdExecutionWorkspace,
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
        if !self.prepared_dimensions_match(hamiltonian.nrows()) {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: Hamiltonian dimension does not match prepared overlap"
                    .to_string(),
            ));
        }

        let n = hamiltonian.nrows();
        workspace.ensure_capacity(n);
        let mut context = SolveContext {
            congruence: &self.congruence,
            workspace,
            use_faer_standard_eigensolver: self.use_faer_standard_eigensolver,
        };
        Self::write_values_into_hamiltonian(
            hamiltonian,
            n,
            &mut context,
            eigenvalues_out,
            Some(iu.min(n).max(1)),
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
        if !self.prepared_dimensions_match(hamiltonian.nrows()) {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: Hamiltonian dimension does not match prepared overlap"
                    .to_string(),
            ));
        }

        let n = hamiltonian.nrows();
        let iu = iu.min(n).max(1);
        let mut context = self.solve_context();
        Self::write_values_into_hamiltonian_dynamic(
            hamiltonian,
            n,
            &mut context,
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
        if !self.prepared_dimensions_match(matrix.nrows()) {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: matrix dimension does not match prepared overlap"
                    .to_string(),
            ));
        }

        self.solve_context().reduce(matrix)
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
        if !self.prepared_dimensions_match(hamiltonian.nrows()) {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: Hamiltonian dimension does not match prepared overlap"
                    .to_string(),
            ));
        }

        let n = hamiltonian.nrows();
        let mut context = self.solve_context();
        Self::write_standard_values_into_hamiltonian_dynamic(
            hamiltonian,
            n,
            &mut context,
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
        if !self.prepared_dimensions_match(hamiltonian.nrows()) {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: Hamiltonian dimension does not match prepared overlap"
                    .to_string(),
            ));
        }

        let n = hamiltonian.nrows();
        let mut context = self.solve_context();
        Self::write_standard_values_into_hamiltonian(
            hamiltonian,
            n,
            &mut context,
            eigenvalues_out,
            vector_limit,
        )
    }

    /// Borrow the prepared state and every scratch buffer as one context.
    fn solve_context(&mut self) -> SolveContext<'_> {
        self.execution_workspace.ensure_capacity(self.n);
        SolveContext {
            congruence: &self.congruence,
            workspace: &mut self.execution_workspace,
            use_faer_standard_eigensolver: self.use_faer_standard_eigensolver,
        }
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
        context: &mut SolveContext<'_>,
        eigenvalues_out: &mut Array1<Real>,
        eigenvectors_out: &mut Array2<Real>,
    ) -> Result<()> {
        let handoff_started = Timer::start();
        let solved = Self::solve_hamiltonian_in_place(hamiltonian, context, None)?;
        let SolveResult { vector_count } = solved;

        let m = vector_count.min(n).min(hamiltonian.ncols());
        if context
            .workspace
            .eigenvalues_work
            .iter()
            .any(|value| !value.is_finite())
            || !prefix_columns_all_finite(hamiltonian, m)
        {
            return Err(Error::Numerical(
                "generalized_eigenvalue: non-finite solution encountered".to_string(),
            ));
        }

        copy_eigenvalues_out(&context.workspace.eigenvalues_work, n, eigenvalues_out);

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
        context: &mut SolveContext<'_>,
        eigenvalues_out: &mut Array1<Real>,
        vector_limit: Option<usize>,
    ) -> Result<()> {
        Self::write_values_into_hamiltonian_dynamic(
            hamiltonian,
            n,
            context,
            eigenvalues_out,
            vector_limit,
            None,
        )
        .map(|_| ())
    }

    fn write_values_into_hamiltonian_dynamic(
        hamiltonian: &mut Array2<Real>,
        n: usize,
        context: &mut SolveContext<'_>,
        eigenvalues_out: &mut Array1<Real>,
        vector_limit: Option<usize>,
        vector_selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
    ) -> Result<usize> {
        let handoff_started = Timer::start();
        let solved = Self::solve_hamiltonian_in_place_dynamic(
            hamiltonian,
            context,
            vector_limit,
            vector_selector,
        )?;
        let SolveResult { vector_count } = solved;

        let m = vector_count.min(n).min(hamiltonian.ncols());
        if context
            .workspace
            .eigenvalues_work
            .iter()
            .any(|value| !value.is_finite())
            || !prefix_columns_all_finite(hamiltonian, m)
        {
            return Err(Error::Numerical(
                "generalized_eigenvalue: non-finite solution encountered".to_string(),
            ));
        }

        copy_eigenvalues_out(&context.workspace.eigenvalues_work, n, eigenvalues_out);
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

    #[cfg(test)]
    fn write_values_in_range_into_hamiltonian(
        hamiltonian: &mut Array2<Real>,
        n: usize,
        context: &mut SolveContext<'_>,
        eigenvalues_out: &mut Array1<Real>,
        first_vector: usize,
        vector_count: usize,
    ) -> Result<usize> {
        let handoff_started = Timer::start();
        let solved = Self::solve_hamiltonian_in_place_range(
            hamiltonian,
            context,
            first_vector,
            vector_count,
        )?;
        let count = solved.vector_count.min(n).min(hamiltonian.ncols());
        if context
            .workspace
            .eigenvalues_work
            .iter()
            .any(|value| !value.is_finite())
            || !prefix_columns_all_finite(hamiltonian, count)
        {
            return Err(Error::Numerical(
                "generalized_eigenvalue: non-finite range solution encountered".to_string(),
            ));
        }
        copy_eigenvalues_out(&context.workspace.eigenvalues_work, n, eigenvalues_out);
        if diagnostic_env_var!("TB_DEBUG_EIGEN_TIMING").is_ok() {
            eprintln!(
                "DBG_EIGEN_TIMING solver=sygvd phase=handoff mode=solve_range n={} first={} vectors={} ms={:.3}",
                n,
                first_vector,
                count,
                handoff_started.elapsed_ms()
            );
        }
        Ok(count)
    }

    fn write_standard_values_into_hamiltonian(
        hamiltonian: &mut Array2<Real>,
        n: usize,
        context: &mut SolveContext<'_>,
        eigenvalues_out: &mut Array1<Real>,
        vector_limit: Option<usize>,
    ) -> Result<()> {
        Self::write_standard_values_into_hamiltonian_dynamic(
            hamiltonian,
            n,
            context,
            eigenvalues_out,
            vector_limit,
            None,
        )
        .map(|_| ())
    }

    fn write_standard_values_into_hamiltonian_dynamic(
        hamiltonian: &mut Array2<Real>,
        n: usize,
        context: &mut SolveContext<'_>,
        eigenvalues_out: &mut Array1<Real>,
        vector_limit: Option<usize>,
        vector_selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
    ) -> Result<usize> {
        let handoff_started = Timer::start();
        let solved = Self::solve_standard_hamiltonian_in_place_dynamic(
            hamiltonian,
            context,
            vector_limit,
            vector_selector,
        )?;
        let SolveResult { vector_count } = solved;

        let m = vector_count.min(n).min(hamiltonian.ncols());
        if context
            .workspace
            .eigenvalues_work
            .iter()
            .any(|value| !value.is_finite())
            || !prefix_columns_all_finite(hamiltonian, m)
        {
            return Err(Error::Numerical(
                "generalized_eigenvalue: non-finite solution encountered".to_string(),
            ));
        }

        copy_eigenvalues_out(&context.workspace.eigenvalues_work, n, eigenvalues_out);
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
        context: &mut SolveContext<'_>,
        vector_limit: Option<usize>,
    ) -> Result<SolveResult> {
        Self::solve_hamiltonian_in_place_dynamic(hamiltonian, context, vector_limit, None)
    }

    fn solve_hamiltonian_in_place_dynamic(
        hamiltonian: &mut Array2<Real>,
        context: &mut SolveContext<'_>,
        vector_limit: Option<usize>,
        vector_selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
    ) -> Result<SolveResult> {
        let debug_timing = diagnostic_env_var!("TB_DEBUG_EIGEN_TIMING").is_ok();
        let reduce_started = Timer::start();
        context.reduce(hamiltonian)?;
        let reduce_ms = reduce_started.elapsed_ms();

        let solve_started = Timer::start();
        #[cfg(test)]
        record_sygvd_standard_stage(SygvdStandardStage::Dsyevd);
        context
            .workspace
            .eigenvalues_work
            .resize(hamiltonian.nrows(), 0.0);
        let eigenvalues = &mut context.workspace.eigenvalues_work;
        // HX is dead after reduction. Large solves lend that allocation to
        // DSYEVD; small solves retain their cache-resident scratch policy.
        let vector_count = if context.use_faer_standard_eigensolver
            && vector_limit.is_none()
            && vector_selector.is_none()
        {
            faer_self_adjoint_eigen_into(hamiltonian, eigenvalues)?
        } else {
            context.workspace.dsyevd_scratch.with_large_vector_buffer(
                &mut context.workspace.congruence_work,
                |scratch| {
                    super::dsyevd::dsyevd_with_scratch_vector_limit_dynamic(
                        'V',
                        'U',
                        hamiltonian,
                        eigenvalues,
                        scratch,
                        vector_limit,
                        vector_selector,
                    )
                },
            )?
        };
        let solved = SolveResult { vector_count };
        let solve_ms = solve_started.elapsed_ms();

        let backtransform_started = Timer::start();
        context.back_transform(hamiltonian, solved.vector_count)?;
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

    #[cfg(test)]
    fn solve_hamiltonian_in_place_range(
        hamiltonian: &mut Array2<Real>,
        context: &mut SolveContext<'_>,
        first_vector: usize,
        vector_count: usize,
    ) -> Result<SolveResult> {
        let debug_timing = diagnostic_env_var!("TB_DEBUG_EIGEN_TIMING").is_ok();
        let reduce_started = Timer::start();
        context.reduce(hamiltonian)?;
        let reduce_ms = reduce_started.elapsed_ms();

        let solve_started = Timer::start();
        #[cfg(test)]
        record_sygvd_standard_stage(SygvdStandardStage::Dsyevd);
        context
            .workspace
            .eigenvalues_work
            .resize(hamiltonian.nrows(), 0.0);
        let eigenvalues = &mut context.workspace.eigenvalues_work;
        let vector_count = context.workspace.dsyevd_scratch.with_large_vector_buffer(
            &mut context.workspace.congruence_work,
            |scratch| {
                super::dsyevd::dsyevd_with_scratch_vector_range(
                    'V',
                    'U',
                    hamiltonian,
                    eigenvalues,
                    scratch,
                    first_vector,
                    vector_count,
                )
            },
        )?;
        let solved = SolveResult { vector_count };
        let solve_ms = solve_started.elapsed_ms();

        let backtransform_started = Timer::start();
        context.back_transform(hamiltonian, solved.vector_count)?;
        let backtransform_ms = backtransform_started.elapsed_ms();
        if debug_timing {
            eprintln!(
                "DBG_EIGEN_TIMING solver=sygvd phase=core_range n={} first={} reduce_ms={:.3} dsyevd_ms={:.3} backtransform_ms={:.3}",
                hamiltonian.nrows(),
                first_vector,
                reduce_ms,
                solve_ms,
                backtransform_ms
            );
        }
        Ok(solved)
    }

    fn solve_standard_hamiltonian_in_place_dynamic(
        hamiltonian: &mut Array2<Real>,
        context: &mut SolveContext<'_>,
        vector_limit: Option<usize>,
        vector_selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
    ) -> Result<SolveResult> {
        let debug_timing = diagnostic_env_var!("TB_DEBUG_EIGEN_TIMING").is_ok();
        let solve_started = Timer::start();
        #[cfg(test)]
        record_sygvd_standard_stage(SygvdStandardStage::Dsyevd);
        context
            .workspace
            .eigenvalues_work
            .resize(hamiltonian.nrows(), 0.0);
        let eigenvalues = &mut context.workspace.eigenvalues_work;
        let vector_count = context.workspace.dsyevd_scratch.with_large_vector_buffer(
            &mut context.workspace.congruence_work,
            |scratch| {
                super::dsyevd::dsyevd_with_scratch_vector_limit_dynamic(
                    'V',
                    'U',
                    hamiltonian,
                    eigenvalues,
                    scratch,
                    vector_limit,
                    vector_selector,
                )
            },
        )?;
        let solved = SolveResult { vector_count };
        let solve_ms = solve_started.elapsed_ms();

        let backtransform_started = Timer::start();
        context.back_transform(hamiltonian, solved.vector_count)?;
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
    use crate::lapack::dsygst::DsygstScratch;
    use crate::lapack::reduce_generalized_to_standard_in_place_with_scratch;
    use ndarray::array;

    fn read_suffix_benchmark_fixture(
        path: &std::path::Path,
    ) -> (Array2<Real>, Array2<Real>, Array1<Real>, [Array1<Real>; 2]) {
        let bytes = std::fs::read(path).expect("read GFN2 suffix benchmark fixture");
        let mut offset = 0usize;
        let take_u64 = |bytes: &[u8], offset: &mut usize| {
            let end = *offset + 8;
            let value = u64::from_le_bytes(bytes[*offset..end].try_into().unwrap());
            *offset = end;
            value
        };
        let take_f64 = |bytes: &[u8], offset: &mut usize| {
            let end = *offset + 8;
            let value = f64::from_le_bytes(bytes[*offset..end].try_into().unwrap());
            *offset = end;
            value
        };
        let n = take_u64(&bytes, &mut offset) as usize;
        let mut read_matrix = || Array2::from_shape_fn((n, n), |_| take_f64(&bytes, &mut offset));
        let overlap = read_matrix();
        let hamiltonian = read_matrix();
        let eigenvalues = Array1::from_shape_fn(n, |_| take_f64(&bytes, &mut offset));
        let alpha = Array1::from_shape_fn(n, |_| take_f64(&bytes, &mut offset));
        let beta = Array1::from_shape_fn(n, |_| take_f64(&bytes, &mut offset));
        assert_eq!(offset, bytes.len());
        (overlap, hamiltonian, eigenvalues, [alpha, beta])
    }

    fn weighted_projector(
        coefficients: ndarray::ArrayView2<'_, Real>,
        weights: &[Real],
    ) -> Array2<Real> {
        let mut scaled = coefficients.to_owned();
        for (column, &weight) in weights.iter().enumerate() {
            for row in 0..scaled.nrows() {
                scaled[[row, column]] *= weight;
            }
        }
        scaled.dot(&coefficients.t())
    }

    #[test]
    #[ignore]
    fn benchmark_gfn2_prefix_vs_complementary_hole_suffix() {
        let path = std::env::var_os("TB_GFN2_SUFFIX_PENCIL")
            .map(std::path::PathBuf::from)
            .expect("TB_GFN2_SUFFIX_PENCIL must name the reconstructed pencil");
        let (overlap, hamiltonian, reference_values, occupations) =
            read_suffix_benchmark_fixture(&path);
        let n = overlap.nrows();
        assert_eq!(n, 660);
        let prefix_count = 392usize;
        let suffix_first = 352usize;
        let suffix_count = n - suffix_first;
        assert_eq!(suffix_count, 308);

        let mut full_solver = SygvdSolver::new(n).unwrap();
        let (full_values, full_vectors) = full_solver.solve(&hamiltonian, &overlap).unwrap();
        let eval_error = full_values
            .iter()
            .zip(reference_values.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, Real::max);
        assert!(
            eval_error < 5.0e-10,
            "fixture eigenvalue error {eval_error:.3e}"
        );

        let combined_occ = (&occupations[0] + &occupations[1]).to_vec();
        let full_density = weighted_projector(full_vectors.view(), &combined_occ);

        let mut prefix_solver = SygvdSolver::new(n).unwrap();
        prefix_solver.prepare_overlap(&overlap).unwrap();
        let mut prefix_matrix = hamiltonian.clone();
        let mut prefix_values = Array1::zeros(n);
        prefix_solver
            .solve_values_up_to_prepared_in_place(
                &mut prefix_matrix,
                &mut prefix_values,
                prefix_count,
            )
            .unwrap();
        let prefix_density = weighted_projector(
            prefix_matrix.slice(s![.., ..prefix_count]),
            &combined_occ[..prefix_count],
        );

        let mut suffix_solver = SygvdSolver::new(n).unwrap();
        suffix_solver.prepare_overlap(&overlap).unwrap();
        let mut suffix_matrix = hamiltonian.clone();
        let mut suffix_values = Array1::zeros(n);
        suffix_solver
            .solve_values_in_range_prepared_in_place(
                &mut suffix_matrix,
                &mut suffix_values,
                suffix_first,
                suffix_count,
            )
            .unwrap();
        let hole_weights = (suffix_first..n)
            .map(|index| 2.0 - combined_occ[index])
            .collect::<Vec<_>>();
        let inverse_overlap = full_vectors.dot(&full_vectors.t());
        let suffix_density = inverse_overlap * 2.0
            - weighted_projector(suffix_matrix.slice(s![.., ..suffix_count]), &hole_weights);
        let prefix_density_error = (&prefix_density - &full_density)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, Real::max);
        let suffix_density_error = (&suffix_density - &full_density)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, Real::max);
        assert!(prefix_density_error < 5.0e-10);
        assert!(suffix_density_error < 5.0e-10);

        let repetitions = std::env::var("TB_SUFFIX_BENCH_REPS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(7)
            .max(1);
        let mut prefix_ms = Vec::with_capacity(repetitions);
        let mut suffix_ms = Vec::with_capacity(repetitions);
        for repetition in 0..repetitions {
            let mut run_prefix = || {
                let mut matrix = hamiltonian.clone();
                let mut values = Array1::zeros(n);
                let started = std::time::Instant::now();
                prefix_solver
                    .solve_values_up_to_prepared_in_place(&mut matrix, &mut values, prefix_count)
                    .unwrap();
                started.elapsed().as_secs_f64() * 1.0e3
            };
            let mut run_suffix = || {
                let mut matrix = hamiltonian.clone();
                let mut values = Array1::zeros(n);
                let started = std::time::Instant::now();
                suffix_solver
                    .solve_values_in_range_prepared_in_place(
                        &mut matrix,
                        &mut values,
                        suffix_first,
                        suffix_count,
                    )
                    .unwrap();
                started.elapsed().as_secs_f64() * 1.0e3
            };
            if repetition % 2 == 0 {
                prefix_ms.push(run_prefix());
                suffix_ms.push(run_suffix());
            } else {
                suffix_ms.push(run_suffix());
                prefix_ms.push(run_prefix());
            }
        }
        prefix_ms.sort_by(f64::total_cmp);
        suffix_ms.sort_by(f64::total_cmp);
        let prefix_median = prefix_ms[prefix_ms.len() / 2];
        let suffix_median = suffix_ms[suffix_ms.len() / 2];
        let prefix_scratch = prefix_solver
            .execution_workspace
            .dsyevd_scratch
            .selected_vector_storage_dim();
        let suffix_scratch = suffix_solver
            .execution_workspace
            .dsyevd_scratch
            .selected_vector_storage_dim();
        println!(
            r#"{{"n":{n},"prefix_count":{prefix_count},"suffix_first":{suffix_first},"suffix_count":{suffix_count},"prefix_median_ms":{prefix_median:.9},"suffix_median_ms":{suffix_median:.9},"gain_ms":{:.9},"speedup":{:.9},"prefix_scratch":[{},{}],"suffix_scratch":[{},{}],"prefix_density_max_abs":{prefix_density_error:.16e},"suffix_density_max_abs":{suffix_density_error:.16e},"eigenvalue_max_abs":{eval_error:.16e}}}"#,
            prefix_median - suffix_median,
            prefix_median / suffix_median,
            prefix_scratch.0,
            prefix_scratch.1,
            suffix_scratch.0,
            suffix_scratch.1,
        );
    }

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
    fn test_sygvd_prepared_suffix_range_matches_full_generalized_projector() {
        let n = 9;
        let overlap = Array2::<Real>::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                1.8 + 0.03 * i as Real
            } else {
                0.04 / (1.0 + i.abs_diff(j) as Real)
            }
        });
        let hamiltonian = Array2::<Real>::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                -1.2 + 0.27 * i as Real
            } else {
                0.08 / (1.0 + i.abs_diff(j) as Real)
            }
        });
        let mut full_solver = SygvdSolver::new(n).unwrap();
        let (full_values, full_vectors) = full_solver.solve(&hamiltonian, &overlap).unwrap();

        let first = 6;
        let count = 3;
        let mut suffix_solver = SygvdSolver::new(n).unwrap();
        suffix_solver.prepare_overlap(&overlap).unwrap();
        let mut packed = hamiltonian.clone();
        let mut suffix_values = Array1::zeros(n);
        let returned = suffix_solver
            .solve_values_in_range_prepared_in_place(&mut packed, &mut suffix_values, first, count)
            .unwrap();
        assert_eq!(returned, count);
        for index in 0..n {
            assert!((suffix_values[index] - full_values[index]).abs() < 1.0e-10);
        }
        let actual = packed.slice(s![.., ..count]);
        let expected = full_vectors.slice(s![.., first..first + count]);
        let error = (actual.dot(&actual.t()) - expected.dot(&expected.t()))
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, Real::max);
        assert!(error < 1.0e-8, "projector error {error:.3e}");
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
    fn test_sygvd_external_workspace_survives_releasing_preparation_storage() {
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
        baseline.prepare_overlap(&s).unwrap();
        let mut expected_vectors = h.clone();
        let mut expected_values = Array1::zeros(4);
        baseline
            .solve_values_up_to_prepared_in_place(&mut expected_vectors, &mut expected_values, 2)
            .unwrap();

        let mut prepared = SygvdSolver::new(4).unwrap();
        prepared.prepare_overlap(&s).unwrap();
        prepared.release_preparation_storage().unwrap();
        assert_eq!(prepared.bmat.dim(), (0, 0));
        assert!(prepared.bmat_diag_inv.is_empty());

        let mut workspace = SygvdExecutionWorkspace::new(4);
        let mut actual_vectors = h;
        let mut actual_values = Array1::zeros(4);
        prepared
            .solve_values_up_to_prepared_in_place_with_workspace(
                &mut actual_vectors,
                &mut actual_values,
                2,
                &mut workspace,
            )
            .unwrap();

        for index in 0..4 {
            assert!((actual_values[index] - expected_values[index]).abs() < 1.0e-12);
        }
        for row in 0..4 {
            for column in 0..2 {
                assert!(
                    (actual_vectors[[row, column]].abs() - expected_vectors[[row, column]].abs())
                        .abs()
                        < 1.0e-10
                );
            }
            assert!(actual_vectors[[row, 2]].abs() < 1.0e-14);
            assert!(actual_vectors[[row, 3]].abs() < 1.0e-14);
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

    fn spd_overlap(n: usize) -> Array2<Real> {
        Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                1.0
            } else {
                0.35 * (-(0.45 * i.abs_diff(j) as Real)).exp()
            }
        })
    }

    fn symmetric_hamiltonian(n: usize) -> Array2<Real> {
        Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                -1.0 + 0.03 * i as Real
            } else {
                let (lo, hi) = (i.min(j) as Real, i.max(j) as Real);
                0.4 * ((0.7 * lo + 0.11 * hi).sin()) / (1.0 + i.abs_diff(j) as Real)
            }
        })
    }

    /// The cached congruence transform must agree with `dsygst` on the upper
    /// triangle it is replacing, across enough panels to exercise the blocking.
    #[test]
    fn test_congruence_reduction_matches_dsygst() {
        for n in [
            1,
            7,
            CONGRUENCE_PANEL,
            CONGRUENCE_PANEL + 5,
            2 * CONGRUENCE_PANEL + 61,
        ] {
            let overlap = spd_overlap(n);
            let hamiltonian = symmetric_hamiltonian(n);

            let mut bmat = Array2::zeros((n, n));
            copy_symmetric_from_upper_into(&overlap, &mut bmat);
            cholesky_upper_in_place(&mut bmat).unwrap();
            let mut expected = Array2::zeros((n, n));
            copy_symmetric_from_upper_into(&hamiltonian, &mut expected);
            let mut dsygst_scratch = DsygstScratch::new();
            reduce_generalized_to_standard_in_place_with_scratch(
                &mut expected,
                &bmat,
                &mut dsygst_scratch,
            )
            .unwrap();

            let mut solver = SygvdSolver::new(n).unwrap();
            solver.prepare_overlap(&overlap).unwrap();
            let mut actual = hamiltonian.clone();
            solver
                .reduce_prepared_symmetric_in_place(&mut actual)
                .unwrap();

            let mut worst = 0.0_f64;
            for row in 0..n {
                for col in row..n {
                    worst = worst.max((actual[[row, col]] - expected[[row, col]]).abs());
                }
            }
            assert!(
                worst < 1.0e-10,
                "n={n} congruence vs dsygst upper triangle: {worst:e}"
            );
        }
    }

    /// The reduction reads only the upper triangle, exactly as `dsygst` does.
    #[test]
    fn test_congruence_reduction_ignores_dirty_lower_triangle() {
        let n = CONGRUENCE_PANEL + 23;
        let overlap = spd_overlap(n);
        let hamiltonian = symmetric_hamiltonian(n);

        let mut solver = SygvdSolver::new(n).unwrap();
        solver.prepare_overlap(&overlap).unwrap();
        let mut clean = hamiltonian.clone();
        solver
            .reduce_prepared_symmetric_in_place(&mut clean)
            .unwrap();

        let mut dirty = hamiltonian;
        for col in 0..n {
            for row in (col + 1)..n {
                dirty[[row, col]] = 1.0e4 + row as Real - col as Real;
            }
        }
        solver
            .reduce_prepared_symmetric_in_place(&mut dirty)
            .unwrap();

        for row in 0..n {
            for col in row..n {
                assert!((clean[[row, col]] - dirty[[row, col]]).abs() < 1.0e-12);
            }
        }
    }

    /// End-to-end: the cached-inverse route still returns `S`-orthonormal
    /// vectors that satisfy the generalized residual, including when only a
    /// prefix of the vectors is requested.
    #[test]
    fn test_congruence_solver_residual_and_orthonormality() {
        let n = CONGRUENCE_PANEL + 41;
        let overlap = spd_overlap(n);
        let hamiltonian = symmetric_hamiltonian(n);

        let mut solver = SygvdSolver::new(n).unwrap();
        let (values, vectors) = solver.solve(&hamiltonian, &overlap).unwrap();

        for pair in values.windows(2) {
            assert!(pair[0] <= pair[1]);
        }

        let ortho = vectors.t().dot(&overlap).dot(&vectors) - Array2::<Real>::eye(n);
        let ortho_max = ortho.iter().map(|v| v.abs()).fold(0.0_f64, Real::max);
        assert!(ortho_max < 1.0e-10, "orthonormality {ortho_max:e}");

        let mut scaled = vectors.clone();
        for col in 0..n {
            let value = values[col];
            for row in 0..n {
                scaled[[row, col]] *= value;
            }
        }
        let residual = hamiltonian.dot(&vectors) - overlap.dot(&scaled);
        let residual_max = residual.iter().map(|v| v.abs()).fold(0.0_f64, Real::max);
        assert!(residual_max < 1.0e-10, "residual {residual_max:e}");

        let limit = n / 2;
        let mut prepared = SygvdSolver::new(n).unwrap();
        prepared.prepare_overlap(&overlap).unwrap();
        let mut limited_vectors = hamiltonian.clone();
        let mut limited_values = Array1::zeros(n);
        prepared
            .solve_values_up_to_prepared_in_place(&mut limited_vectors, &mut limited_values, limit)
            .unwrap();
        let prefix = limited_vectors.slice(s![.., ..limit]);
        let projector_error = (prefix.dot(&prefix.t())
            - vectors
                .slice(s![.., ..limit])
                .dot(&vectors.slice(s![.., ..limit]).t()))
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, Real::max);
        assert!(
            projector_error < 1.0e-9,
            "occupied projector {projector_error:e}"
        );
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

#[cfg(test)]
mod shared_preparation_tests {
    use super::*;

    fn solve(solver: &mut SygvdSolver, h: &Array2<Real>) -> (Array1<Real>, Array2<Real>) {
        let n = h.nrows();
        let mut h = h.clone();
        let mut e = Array1::zeros(n);
        let mut c = Array2::zeros((n, n));
        solver
            .solve_into_prepared_in_place(&mut h, &mut e, &mut c)
            .unwrap();
        (e, c)
    }

    #[test]
    fn shared_prepared_sygvd_concurrent_solves_and_geometry_detachment() {
        let n = 17;
        let overlap = Array2::from_shape_fn((n, n), |(r, c)| {
            if r == c {
                1.3
            } else {
                0.02 / (1 + r.abs_diff(c)) as Real
            }
        });
        let h = Array2::from_shape_fn((n, n), |(r, c)| {
            if r == c {
                0.7 * r as Real + 1.0
            } else {
                0.05 / (1 + r.abs_diff(c)) as Real
            }
        });
        let mut owner = SygvdSolver::new(n).unwrap();
        assert!(owner.fork_prepared().is_err());
        owner.prepare_overlap(&overlap).unwrap();
        owner.release_preparation_storage().unwrap();
        let mut a = owner.fork_prepared().unwrap();
        let mut b = owner.fork_prepared().unwrap();
        assert!(Arc::ptr_eq(&owner.congruence, &a.congruence));
        assert!(Arc::ptr_eq(&owner.congruence, &b.congruence));
        assert_eq!(Arc::strong_count(&owner.congruence), 3);
        let mut reference = SygvdSolver::new(n).unwrap();
        reference.prepare_overlap(&overlap).unwrap();
        let expected = solve(&mut reference, &h);
        let (actual_a, actual_b) = std::thread::scope(|scope| {
            let ta = scope.spawn(|| solve(&mut a, &h));
            let tb = scope.spawn(|| solve(&mut b, &h));
            (ta.join().unwrap(), tb.join().unwrap())
        });
        assert_eq!(actual_a, expected);
        assert_eq!(actual_b, expected);
        assert_ne!(
            a.execution_workspace.congruence_work.as_ptr(),
            b.execution_workspace.congruence_work.as_ptr()
        );
        assert!(a.bmat.is_empty() && b.bmat.is_empty() && owner.bmat.is_empty());
        let (e, c) = &actual_a;
        let residual = h.dot(c) - overlap.dot(c) * e;
        assert!(residual.iter().all(|x| x.abs() < 2e-12));
        let metric = c.t().dot(&overlap.dot(c)) - Array2::<Real>::eye(n);
        assert!(metric.iter().all(|x| x.abs() < 2e-12));
        owner.prepare_overlap(&(&overlap * 1.1)).unwrap();
        assert!(!Arc::ptr_eq(&owner.congruence, &a.congruence));
        assert_eq!(solve(&mut a, &h), expected);
        assert!(owner.prepare_overlap(&(-&overlap)).is_err());
        assert!(owner.fork_prepared().is_err());
        assert_eq!(solve(&mut b, &h), expected);
    }

    #[test]
    #[ignore = "opt-in three-owner versus shared prepared-memory measurement"]
    fn memory345_phase4_prepared_layout() {
        use std::collections::BTreeSet;
        let n = std::env::var("TB_MEMORY_N").map_or(512, |x| x.parse::<usize>().unwrap());
        let independent = std::env::var("TB_MEMORY_LAYOUT").is_ok_and(|x| x == "dense");
        let overlap = Array2::eye(n);
        let started = std::time::Instant::now();
        let mut owner = SygvdSolver::new(n).unwrap();
        owner.prepare_overlap(&overlap).unwrap();
        if !independent {
            owner.release_preparation_storage().unwrap();
        }
        let mut solvers = vec![owner];
        for _ in 0..2 {
            let solver = if independent {
                let mut solver = SygvdSolver::new(n).unwrap();
                solver.prepare_overlap(&overlap).unwrap();
                solver
            } else {
                solvers[0].fork_prepared().unwrap()
            };
            solvers.push(solver);
        }
        let mut allocations = BTreeSet::new();
        let mut transform_bytes = 0;
        for solver in &solvers {
            if allocations.insert(Arc::as_ptr(&solver.congruence) as usize) {
                transform_bytes += (solver.congruence.xmat.len() + solver.congruence.xtmat.len())
                    * size_of::<Real>();
            }
        }
        let setup_bytes: usize = solvers
            .iter()
            .map(|s| s.bmat.len() * size_of::<Real>())
            .sum();
        let expected_owners = if independent { 3 } else { 1 };
        assert_eq!(allocations.len(), expected_owners);
        assert_eq!(transform_bytes, expected_owners * 16 * n * n);
        assert_eq!(setup_bytes, if independent { 24 * n * n } else { 0 });
        let elapsed_s = started.elapsed().as_secs_f64();
        println!("MEMORY345 {{\"phase\":4,\"n\":{n},\"independent\":{independent},\"distinct_transform_owners\":{},\"transform_bytes\":{transform_bytes},\"setup_bytes\":{setup_bytes},\"elapsed_s\":{elapsed_s}}}",allocations.len());
        std::hint::black_box(solvers);
    }

    #[test]
    #[ignore = "opt-in isolated prepared-memory accounting"]
    fn memory345_phase4_prepared_overlap() {
        let n = std::env::var("TB_MEMORY_N").map_or(512, |x| x.parse::<usize>().unwrap());
        let overlap = Array2::eye(n);
        let mut owner = SygvdSolver::new(n).unwrap();
        owner.prepare_overlap(&overlap).unwrap();
        let pair_bytes =
            (owner.congruence.xmat.len() + owner.congruence.xtmat.len()) * size_of::<Real>();
        let setup_bytes = owner.bmat.len() * size_of::<Real>();
        owner.release_preparation_storage().unwrap();
        let a = owner.fork_prepared().unwrap();
        let b = owner.fork_prepared().unwrap();
        assert!(
            Arc::ptr_eq(&owner.congruence, &a.congruence)
                && Arc::ptr_eq(&a.congruence, &b.congruence)
        );
        assert_eq!(pair_bytes, 16 * n * n);
        assert!(owner.bmat.is_empty() && a.bmat.is_empty() && b.bmat.is_empty());
        println!("MEMORY345 {{\"phase\":4,\"n\":{n},\"baseline_transform_bytes\":{},\"actual_transform_bytes\":{pair_bytes},\"saved_transform_bytes\":{},\"baseline_setup_bytes\":{},\"actual_setup_bytes\":0}}",3*pair_bytes,2*pair_bytes,3*setup_bytes);
        std::hint::black_box((owner, a, b));
    }
}
