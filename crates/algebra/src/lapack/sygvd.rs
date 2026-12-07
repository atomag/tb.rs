use crate::{timing::Timer, Error, Real, Result};
use ndarray::{s, Array1, Array2, ArrayView2, ArrayViewMut2};
use std::sync::Arc;

use super::{
    copy_symmetric_from_upper_into,
    dense_factor::factor_and_invert_upper,
    dgemm::dgemm_mat_mul,
    standard_eigen::{self, StandardEigenScratch},
};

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
    /// `n x n` row-major `H X` during the reduction, then the standard-form
    /// eigenvectors until the back-transform reads them.
    congruence_work: Vec<Real>,
    standard: StandardEigenScratch,
    eigenvalues_work: Vec<Real>,
}

impl SygvdExecutionWorkspace {
    pub(crate) fn new(n: usize) -> Self {
        let mut workspace = Self::empty();
        workspace.congruence_work.resize(n * n, 0.0);
        workspace.eigenvalues_work.resize(n, 0.0);
        workspace
    }

    fn empty() -> Self {
        Self {
            congruence_work: Vec::new(),
            standard: StandardEigenScratch::new(),
            eigenvalues_work: Vec::new(),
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
    congruence: Arc<CongruenceCache>,
    execution_workspace: SygvdExecutionWorkspace,
    overlap_prepared: bool,
}

/// `a <- X^T a X`, with only the upper triangle of `a` read and written.
///
/// Mirrors the caller's upper triangle into the lower one first, so a dirty
/// lower triangle is ignored exactly as `dsygst` ignores it.
fn reduce_by_congruence(
    a: &mut Array2<Real>,
    cache: &CongruenceCache,
    work: &mut Vec<Real>,
) -> Result<()> {
    let n = a.nrows();
    if n == 0 {
        return Ok(());
    }

    mirror_upper_to_lower(a);
    if work.len() < n * n {
        work.resize(n * n, 0.0);
    }
    let mut work = ArrayViewMut2::from_shape((n, n), &mut work[..n * n])
        .expect("congruence work holds n x n");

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

/// Copy the upper triangle of a square matrix onto its lower triangle in
/// 32 x 32 tiles, so the transposed writes stay within a few cache lines.
pub(super) fn mirror_upper_to_lower(a: &mut Array2<Real>) {
    const TILE: usize = 32;
    let n = a.nrows();
    let Some(data) = a.as_slice_mut() else {
        for row in 0..n {
            for col in (row + 1)..n {
                a[[col, row]] = a[[row, col]];
            }
        }
        return;
    };
    for i0 in (0..n).step_by(TILE) {
        let i1 = (i0 + TILE).min(n);
        for j0 in (i0..n).step_by(TILE) {
            let j1 = (j0 + TILE).min(n);
            for i in i0..i1 {
                for j in j0.max(i + 1)..j1 {
                    data[j * n + i] = data[i * n + j];
                }
            }
        }
    }
}

/// `target = sourceᵀ` for square row-major arrays, in 32 x 32 tiles.
fn transpose_into(source: &Array2<Real>, target: &mut Array2<Real>) {
    const TILE: usize = 32;
    let n = source.nrows();
    for i0 in (0..n).step_by(TILE) {
        for j0 in (0..n).step_by(TILE) {
            for i in i0..(i0 + TILE).min(n) {
                for j in j0..(j0 + TILE).min(n) {
                    target[[j, i]] = source[[i, j]];
                }
            }
        }
    }
}

/// `c[.., ..count] <- X z`, the eigenvector back-transform, as a GEMM against
/// the cached inverse instead of a triangular solve against `U`. The columns
/// past `count` are zeroed.
fn back_transform_by_inverse(
    c: &mut Array2<Real>,
    cache: &CongruenceCache,
    z: ArrayView2<'_, Real>,
) -> Result<()> {
    let n = c.nrows();
    let count = z.ncols();
    if count > 0 {
        // Row panel `i0..i1` of X is zero left of column `i0`.
        for i0 in (0..n).step_by(CONGRUENCE_PANEL) {
            let i1 = (i0 + CONGRUENCE_PANEL).min(n);
            dgemm_mat_mul(
                1.0,
                cache.xmat.slice(s![i0..i1, i0..]),
                z.slice(s![i0.., ..]),
                0.0,
                c.slice_mut(s![i0..i1, ..count]),
            )?;
        }
    }
    c.slice_mut(s![.., count..]).fill(0.0);
    Ok(())
}

/// The prepared-overlap state plus every reusable buffer one solve needs.
struct SolveContext<'a> {
    congruence: &'a CongruenceCache,
    workspace: &'a mut SygvdExecutionWorkspace,
}

impl SolveContext<'_> {
    /// Reduce (unless `hamiltonian` is already in standard form), solve the
    /// standard problem, and back-transform the selected vectors into the
    /// leading columns of `hamiltonian`. Returns the vector count; all `n`
    /// eigenvalues are left in the workspace.
    fn solve(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        reduce: bool,
        vector_limit: Option<usize>,
        vector_selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
    ) -> Result<usize> {
        let debug_timing = diagnostic_env_var!("TB_DEBUG_EIGEN_TIMING").is_ok();
        let n = hamiltonian.nrows();
        let reduce_started = Timer::start();
        if reduce {
            reduce_by_congruence(
                hamiltonian,
                self.congruence,
                &mut self.workspace.congruence_work,
            )?;
        }
        let reduce_ms = reduce_started.elapsed_ms();

        let workspace = &mut *self.workspace;
        workspace.eigenvalues_work.resize(n, 0.0);
        let solve_started = Timer::start();
        // H X is dead after the reduction; its storage receives the
        // standard-form eigenvectors.
        let vectors = standard_eigen::solve(
            hamiltonian,
            &mut workspace.eigenvalues_work,
            vector_limit,
            vector_selector,
            &mut workspace.congruence_work,
            &mut workspace.standard,
        )?;
        let solve_ms = solve_started.elapsed_ms();

        let backtransform_started = Timer::start();
        back_transform_by_inverse(
            hamiltonian,
            self.congruence,
            vectors.view(n, &workspace.congruence_work),
        )?;
        if debug_timing {
            eprintln!(
                "DBG_EIGEN_TIMING solver=sygvd phase=core n={} vectors={} reduce_ms={:.3} eigen_ms={:.3} backtransform_ms={:.3}",
                n,
                vectors.count,
                reduce_ms,
                solve_ms,
                backtransform_started.elapsed_ms()
            );
        }
        if workspace.eigenvalues_work.iter().any(|value| !value.is_finite()) {
            return Err(Error::Numerical(
                "generalized_eigenvalue: non-finite solution encountered".to_string(),
            ));
        }
        Ok(vectors.count)
    }

    /// [`Self::solve`] plus the eigenvalue copy-out.
    fn solve_values(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        reduce: bool,
        vector_limit: Option<usize>,
        vector_selector: Option<&mut dyn FnMut(&[Real], usize) -> usize>,
        eigenvalues_out: &mut Array1<Real>,
    ) -> Result<usize> {
        let count = self.solve(hamiltonian, reduce, vector_limit, vector_selector)?;
        copy_eigenvalues_out(
            &self.workspace.eigenvalues_work,
            hamiltonian.nrows(),
            eigenvalues_out,
        );
        Ok(count)
    }

    /// Every eigenpair, with the vectors copied out of `hamiltonian`.
    fn solve_all(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        eigenvectors_out: &mut Array2<Real>,
    ) -> Result<()> {
        let n = hamiltonian.nrows();
        let m = self.solve_values(hamiltonian, true, None, None, eigenvalues_out)?;
        if eigenvectors_out.dim() != (n, n) {
            *eigenvectors_out = Array2::zeros((n, n));
        }
        eigenvectors_out.assign(hamiltonian);
        debug_assert_eq!(m, n);
        Ok(())
    }
}

impl SygvdSolver {
    pub(crate) fn new(n: usize) -> Result<Self> {
        let mut solver = Self {
            n: 0,
            hmat: None,
            bmat: Array2::zeros((0, 0)),
            congruence: Arc::new(CongruenceCache {
                xmat: Array2::zeros((0, 0)),
                xtmat: Array2::zeros((0, 0)),
            }),
            execution_workspace: SygvdExecutionWorkspace::empty(),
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
        self.overlap_prepared = false;
        self.ensure_capacity(n);
        copy_symmetric_from_upper_into(overlap, &mut self.bmat);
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

    /// Factor `S = Uᵀ U` in `bmat` and form `X = U^-1` (and `X^T`) once for
    /// this overlap. The cost lands once per geometry.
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
        factor_and_invert_upper(&mut self.bmat, &mut cache.xmat)?;
        transpose_into(&cache.xmat, &mut cache.xtmat);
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
            congruence: Arc::clone(&self.congruence),
            execution_workspace: SygvdExecutionWorkspace::empty(),
            overlap_prepared: true,
        })
    }

    fn prepared_dimensions_match(&self, n: usize) -> bool {
        self.overlap_prepared
            && self.n == n
            && self.congruence.xmat.dim() == (n, n)
            && self.congruence.xtmat.dim() == (n, n)
    }

    /// Validate a prepared solve's matrix against the prepared overlap.
    fn check_prepared(&self, matrix: &Array2<Real>) -> Result<()> {
        if !self.overlap_prepared {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: overlap not prepared; call prepare_overlap first"
                    .to_string(),
            ));
        }
        if matrix.nrows() != matrix.ncols() {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: Hamiltonian matrix must be square".to_string(),
            ));
        }
        if !self.prepared_dimensions_match(matrix.nrows()) {
            return Err(Error::InvalidInput(
                "generalized_eigenvalue: Hamiltonian dimension does not match prepared overlap"
                    .to_string(),
            ));
        }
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
        if self.hmat.as_ref().map(Array2::dim) != Some((n, n)) {
            self.hmat = Some(Array2::zeros((n, n)));
        }
        let Self {
            hmat: hmat_slot,
            congruence,
            execution_workspace,
            ..
        } = self;
        let hmat = hmat_slot
            .as_mut()
            .expect("hamiltonian scratch must be initialized");
        copy_symmetric_from_upper_into(hamiltonian, hmat);
        SolveContext {
            congruence,
            workspace: execution_workspace,
        }
        .solve_all(hmat, eigenvalues_out, eigenvectors_out)
    }

    pub(crate) fn solve_into_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        eigenvectors_out: &mut Array2<Real>,
    ) -> Result<()> {
        self.check_prepared(hamiltonian)?;
        self.solve_context()
            .solve_all(hamiltonian, eigenvalues_out, eigenvectors_out)
    }

    pub(crate) fn solve_values_into_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
    ) -> Result<()> {
        self.check_prepared(hamiltonian)?;
        self.solve_context()
            .solve_values(hamiltonian, true, None, None, eigenvalues_out)
            .map(|_| ())
    }

    pub(crate) fn solve_values_up_to_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        iu: usize,
    ) -> Result<()> {
        self.check_prepared(hamiltonian)?;
        let limit = iu.min(hamiltonian.nrows()).max(1);
        self.solve_context()
            .solve_values(hamiltonian, true, Some(limit), None, eigenvalues_out)
            .map(|_| ())
    }

    pub(crate) fn solve_values_up_to_prepared_in_place_with_workspace(
        &self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        iu: usize,
        workspace: &mut SygvdExecutionWorkspace,
    ) -> Result<()> {
        self.check_prepared(hamiltonian)?;
        let limit = iu.min(hamiltonian.nrows()).max(1);
        SolveContext {
            congruence: &self.congruence,
            workspace,
        }
        .solve_values(hamiltonian, true, Some(limit), None, eigenvalues_out)
        .map(|_| ())
    }

    pub(crate) fn solve_values_up_to_selected_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        iu: usize,
        vector_selector: &mut dyn FnMut(&[Real], usize) -> usize,
    ) -> Result<usize> {
        self.check_prepared(hamiltonian)?;
        let limit = iu.min(hamiltonian.nrows()).max(1);
        self.solve_context().solve_values(
            hamiltonian,
            true,
            Some(limit),
            Some(vector_selector),
            eigenvalues_out,
        )
    }

    pub(crate) fn reduce_prepared_symmetric_in_place(
        &mut self,
        matrix: &mut Array2<Real>,
    ) -> Result<()> {
        self.check_prepared(matrix)?;
        let context = self.solve_context();
        reduce_by_congruence(
            matrix,
            context.congruence,
            &mut context.workspace.congruence_work,
        )
    }

    pub(crate) fn solve_standard_values_into_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
    ) -> Result<()> {
        self.check_prepared(hamiltonian)?;
        self.solve_context()
            .solve_values(hamiltonian, false, None, None, eigenvalues_out)
            .map(|_| ())
    }

    pub(crate) fn solve_standard_values_up_to_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        iu: usize,
    ) -> Result<()> {
        self.check_prepared(hamiltonian)?;
        let limit = iu.min(hamiltonian.nrows()).max(1);
        self.solve_context()
            .solve_values(hamiltonian, false, Some(limit), None, eigenvalues_out)
            .map(|_| ())
    }

    pub(crate) fn solve_standard_values_up_to_selected_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues_out: &mut Array1<Real>,
        iu: usize,
        vector_selector: &mut dyn FnMut(&[Real], usize) -> usize,
    ) -> Result<usize> {
        self.check_prepared(hamiltonian)?;
        let limit = iu.min(hamiltonian.nrows()).max(1);
        self.solve_context().solve_values(
            hamiltonian,
            false,
            Some(limit),
            Some(vector_selector),
            eigenvalues_out,
        )
    }

    /// Borrow the prepared state and every scratch buffer as one context.
    fn solve_context(&mut self) -> SolveContext<'_> {
        SolveContext {
            congruence: &self.congruence,
            workspace: &mut self.execution_workspace,
        }
    }

    fn ensure_capacity(&mut self, n: usize) {
        let changed_dim = self.n != n;
        self.n = n;
        if self.bmat.dim() != (n, n) {
            self.bmat = Array2::zeros((n, n));
        }
        if self.hmat.as_ref().map(Array2::dim) != Some((n, n)) {
            self.hmat = None;
        }
        if changed_dim {
            self.overlap_prepared = false;
        }
    }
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

}
