use crate::{timing::Timer, Error, Real, Result};
use ndarray::{s, Array1, Array2, ArrayView2, ArrayViewMut2};
use std::sync::Arc;

use super::{
    copy_symmetric_from_upper_into,
    dense_factor::factor_and_invert_upper,
    standard_eigen::{self, StandardEigenScratch},
};

/// For fixed overlap `S = Uᵀ U`, reuse `X = U⁻¹` for both `Xᵀ H X` and `C = X Z`.
#[derive(Default)]
struct CongruenceCache {
    /// `X = U^-1`, upper triangular, strictly-lower entries held at zero.
    xmat: Array2<Real>,
    /// Keep contiguous rows of `Xᵀ` for the panel products.
    #[cfg(any(
        not(target_pointer_width = "64"),
        feature = "system-openblas",
        all(target_os = "macos", not(feature = "portable-math"))
    ))]
    xtmat: Array2<Real>,
}

/// Mutable storage used by a prepared SYGVD solve.
///
/// This is deliberately separate from the prepared overlap state. Independent
/// pencils solved sequentially can retain their own transforms while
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

/// Reduce the symmetric matrix in the upper triangle of `a` to `Xᵀ a X`.
/// The lower triangle serves as scratch space.
///
/// For `i <= j`, the sum for entry `(i, j)` uses only `(a X)[k, j]` with
/// `k <= i <= j`. Thus only the upper triangle of the intermediate is needed.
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
    let work = ArrayViewMut2::from_shape((n, n), &mut work[..n * n])
        .expect("congruence work holds n x n");
    transforms::reduce(a, cache, work)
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

/// Back-transform the selected vectors with `X z` and clear the remaining columns.
fn back_transform_by_inverse(
    c: &mut Array2<Real>,
    cache: &CongruenceCache,
    z: ArrayView2<'_, Real>,
) -> Result<()> {
    let count = z.ncols();
    if count > 0 {
        transforms::back_transform(c.slice_mut(s![.., ..count]), cache, z)?;
    }
    c.slice_mut(s![.., count..]).fill(0.0);
    Ok(())
}

// Faer 0.24 computes cubic work in usize inside its triangular kernels.
// Keep the panel products on 32-bit targets to avoid overflow there.
#[cfg(any(
    not(target_pointer_width = "64"),
    feature = "system-openblas",
    all(target_os = "macos", not(feature = "portable-math"))
))]
mod transforms {
    use super::{s, Array2, ArrayView2, ArrayViewMut2, CongruenceCache, Real, Result};
    use crate::lapack::dgemm::dgemm_mat_mul;

    // Keep the panel width selected for 66–396 AO systems.
    const CONGRUENCE_PANEL: usize = 128;

    impl CongruenceCache {
        pub(super) fn update_transpose(&mut self) {
            const TILE: usize = 32;
            let n = self.xmat.nrows();
            if self.xtmat.dim() != (n, n) {
                self.xtmat = Array2::zeros((n, n));
            }
            for i0 in (0..n).step_by(TILE) {
                for j0 in (0..n).step_by(TILE) {
                    for i in i0..(i0 + TILE).min(n) {
                        for j in j0..(j0 + TILE).min(n) {
                            self.xtmat[[j, i]] = self.xmat[[i, j]];
                        }
                    }
                }
            }
        }
    }

    pub(super) fn reduce(
        a: &mut Array2<Real>,
        cache: &CongruenceCache,
        mut work: ArrayViewMut2<'_, Real>,
    ) -> Result<()> {
        let n = a.nrows();
        // The second product reads whole diagonal blocks of H X. Each column
        // panel needs rows through the end of its block and no rows below it.
        for j0 in (0..n).step_by(CONGRUENCE_PANEL) {
            let j1 = (j0 + CONGRUENCE_PANEL).min(n);
            dgemm_mat_mul(
                1.0,
                a.slice(s![..j1, ..j1]),
                cache.xmat.slice(s![..j1, j0..j1]),
                0.0,
                work.slice_mut(s![..j1, j0..j1]),
            )?;
        }
        for i0 in (0..n).step_by(CONGRUENCE_PANEL) {
            let i1 = (i0 + CONGRUENCE_PANEL).min(n);
            dgemm_mat_mul(
                1.0,
                cache.xtmat.slice(s![i0..i1, ..i1]),
                work.slice(s![..i1, i0..]),
                0.0,
                a.slice_mut(s![i0..i1, i0..]),
            )?;
        }
        Ok(())
    }

    pub(super) fn back_transform(
        mut c: ArrayViewMut2<'_, Real>,
        cache: &CongruenceCache,
        z: ArrayView2<'_, Real>,
    ) -> Result<()> {
        let n = c.nrows();
        for i0 in (0..n).step_by(CONGRUENCE_PANEL) {
            let i1 = (i0 + CONGRUENCE_PANEL).min(n);
            dgemm_mat_mul(
                1.0,
                cache.xmat.slice(s![i0..i1, i0..]),
                z.slice(s![i0.., ..]),
                0.0,
                c.slice_mut(s![i0..i1, ..]),
            )?;
        }
        Ok(())
    }
}

#[cfg(all(
    target_pointer_width = "64",
    not(feature = "system-openblas"),
    any(not(target_os = "macos"), feature = "portable-math")
))]
mod transforms {
    use super::{Array2, ArrayView2, ArrayViewMut2, CongruenceCache, Real, Result};
    use crate::blas_backend::faer_triangular_dgemm_par;
    use faer::linalg::matmul::triangular::{
        matmul,
        BlockStructure::{Rectangular, TriangularLower, TriangularUpper},
    };
    use faer::{Accum, MatMut, MatRef};

    fn mat_ref(view: ArrayView2<'_, Real>) -> MatRef<'_, Real> {
        let (rows, cols) = view.dim();
        let (rs, cs) = (view.strides()[0], view.strides()[1]);
        // SAFETY: The ndarray view validates the extent and strides for the same lifetime.
        unsafe { MatRef::from_raw_parts(view.as_ptr(), rows, cols, rs, cs) }
    }

    fn mat_mut(mut view: ArrayViewMut2<'_, Real>) -> MatMut<'_, Real> {
        let (rows, cols) = view.dim();
        let (rs, cs) = (view.strides()[0], view.strides()[1]);
        // SAFETY: The consumed view grants exclusive access to these strided elements.
        unsafe { MatMut::from_raw_parts_mut(view.as_mut_ptr(), rows, cols, rs, cs) }
    }

    pub(super) fn reduce(
        a: &mut Array2<Real>,
        cache: &CongruenceCache,
        mut work: ArrayViewMut2<'_, Real>,
    ) -> Result<()> {
        let n = a.nrows();
        let par = faer_triangular_dgemm_par(n, n, n);
        let x = mat_ref(cache.xmat.view());
        matmul(
            mat_mut(work.view_mut()),
            TriangularUpper,
            Accum::Replace,
            mat_ref(a.view()),
            Rectangular,
            x,
            TriangularUpper,
            1.0,
            par,
        );
        matmul(
            mat_mut(a.view_mut()),
            TriangularUpper,
            Accum::Replace,
            x.transpose(),
            TriangularLower,
            mat_ref(work.view()),
            TriangularUpper,
            1.0,
            par,
        );
        Ok(())
    }

    pub(super) fn back_transform(
        c: ArrayViewMut2<'_, Real>,
        cache: &CongruenceCache,
        z: ArrayView2<'_, Real>,
    ) -> Result<()> {
        let (n, count) = c.dim();
        matmul(
            mat_mut(c),
            Rectangular,
            Accum::Replace,
            mat_ref(cache.xmat.view()),
            TriangularUpper,
            mat_ref(z),
            Rectangular,
            1.0,
            faer_triangular_dgemm_par(n, count, n),
        );
        Ok(())
    }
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
            congruence: Arc::default(),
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

    /// Factor `S = Uᵀ U` in `bmat` and form `X = U⁻¹` once per overlap.
    fn build_congruence_cache(&mut self, n: usize) -> Result<()> {
        // A geometry replacement detaches from the old prepared pencil without
        // copying its AO-square matrices. Existing forks retain their geometry.
        if Arc::get_mut(&mut self.congruence).is_none() {
            self.congruence = Arc::default();
        }
        let cache = Arc::get_mut(&mut self.congruence).expect("unique preparation owner");
        if cache.xmat.dim() != (n, n) {
            cache.xmat = Array2::zeros((n, n));
        }
        if n > 0 {
            factor_and_invert_upper(&mut self.bmat, &mut cache.xmat)?;
        }
        #[cfg(any(
            not(target_pointer_width = "64"),
            feature = "system-openblas",
            all(target_os = "macos", not(feature = "portable-math"))
        ))]
        cache.update_transpose();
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
        #[cfg(any(
            not(target_pointer_width = "64"),
            feature = "system-openblas",
            all(target_os = "macos", not(feature = "portable-math"))
        ))]
        if self.congruence.xtmat.dim() != (n, n) {
            return false;
        }
        self.overlap_prepared && self.n == n && self.congruence.xmat.dim() == (n, n)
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

    #[test]
    fn triangular_transforms_ignore_unused_workspace_and_vector_columns() {
        // Cross a panel boundary with an odd order. Integer data keeps every sum exact.
        let n = 131;
        let xmat = Array2::from_shape_fn((n, n), |(i, j)| {
            if i > j { 0.0 } else if i == j { 2.0 } else { 1.0 }
        });
        let cache = CongruenceCache {
            #[cfg(any(
                not(target_pointer_width = "64"),
                feature = "system-openblas",
                all(target_os = "macos", not(feature = "portable-math"))
            ))]
            xtmat: xmat.t().as_standard_layout().into_owned(),
            xmat,
        };
        let mut h = Array2::from_shape_fn((n, n), |(i, j)| {
            if i > j { Real::NAN } else if i == j { 2.0 } else { 1.0 }
        });
        let mut work = vec![Real::NAN; n * n];
        reduce_by_congruence(&mut h, &cache, &mut work).unwrap();
        // H = I + 11ᵀ. Column j of X sums to j + 2 and has diagonal entry 2.
        for i in 0..n {
            for j in i..n {
                let expected = (i + 2) * (j + 3) + if i == j { 2 } else { 0 };
                assert_eq!(h[[i, j]], expected as Real);
            }
        }

        let mut z = Array2::from_elem((n, n), Real::NAN);
        z.column_mut(0).fill(1.0);
        z.column_mut(1).fill(-2.0);
        back_transform_by_inverse(&mut h, &cache, z.slice(s![.., ..2])).unwrap();
        for i in 0..n {
            let row_sum = (n - i + 1) as Real;
            assert_eq!(h[[i, 0]], row_sum);
            assert_eq!(h[[i, 1]], -2.0 * row_sum);
        }
        assert!(h.slice(s![.., 2..]).iter().all(|&v| v == 0.0));
    }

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
