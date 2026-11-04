//! Lightweight LAPACK-flavoured helper wrappers around `algebra::lapack`.

use crate::error::Result;
use algebra::lapack as algebra_lapack;
use algebra::Error as AlgebraError;
use mctc::env::Real;
use ndarray::{Array1, Array2, Data, Ix1, Ix2};

pub use algebra_lapack::GeneralizedEigenAlgorithm;

pub struct GeneralizedEigenSolver {
    inner: algebra_lapack::GeneralizedEigenSolver,
}

pub struct GeneralizedEigenExecutionWorkspace {
    inner: algebra_lapack::GeneralizedEigenExecutionWorkspace,
}

/// Solve A * x = b for x.
pub fn solve_linear<S1, S2>(
    a: &ndarray::ArrayBase<S1, Ix2>,
    b: &ndarray::ArrayBase<S2, Ix1>,
) -> Result<Array1<Real>>
where
    S1: Data<Elem = Real>,
    S2: Data<Elem = Real>,
{
    algebra_lapack::solve_linear(a, b).map_err(map_error)
}

/// LU factorization wrapper (`getrf`).
pub fn getrf(a: &Array2<Real>) -> Result<(Array2<Real>, Vec<usize>)> {
    algebra_lapack::getrf(a).map_err(map_error)
}

/// Solve `A x = b` using LU factors and pivoting info.
pub fn getrs(a: &Array2<Real>, b: &Array2<Real>, pivot: &Array1<usize>) -> Result<Array2<Real>> {
    algebra_lapack::getrs(a, b, pivot, "N").map_err(map_error)
}

/// Solve a right-transposed LU system `A^T x = b`.
pub fn getrs_t(a: &Array2<Real>, b: &Array2<Real>, pivot: &Array1<usize>) -> Result<Array2<Real>> {
    algebra_lapack::getrs(a, b, pivot, "T").map_err(map_error)
}

/// Invert a matrix from LU data.
pub fn getri(a: &Array2<Real>, pivot: &Array1<usize>) -> Result<Array2<Real>> {
    algebra_lapack::getri(a, pivot).map_err(map_error)
}

/// Invert a square matrix.
pub fn invert(a: &Array2<Real>) -> Result<Array2<Real>> {
    algebra_lapack::invert(a).map_err(map_error)
}

/// Compute symmetric eigenvalues.
pub fn eigenvalues(matrix: &Array2<Real>) -> Result<Array1<Real>> {
    algebra_lapack::eigenvalues(matrix).map_err(map_error)
}

/// Compute symmetric eigenvalues and eigenvectors.
pub fn eigenvalues_eigenvectors(matrix: &Array2<Real>) -> Result<(Array1<Real>, Array2<Real>)> {
    algebra_lapack::eigenvalues_eigenvectors(matrix).map_err(map_error)
}

/// Solve generalized symmetric eigenvalue problems via a fallback pair of calls.
pub fn generalized_eigenvalues(
    hamiltonian: &Array2<Real>,
    overlap: &Array2<Real>,
) -> Result<Array1<Real>> {
    algebra_lapack::generalized_eigenvalues(hamiltonian, overlap).map_err(map_error)
}

/// Solve generalized symmetric eigenvalue problem H*C = S*C*E.
pub fn solve_generalized_eigenvalue(
    hamiltonian: &Array2<Real>,
    overlap: &Array2<Real>,
) -> Result<(Array1<Real>, Array2<Real>)> {
    algebra_lapack::solve_generalized_eigenvalue(hamiltonian, overlap).map_err(map_error)
}

/// Solve generalized symmetric eigenvalue problem with an explicit backend.
pub fn solve_generalized_eigenvalue_with_algorithm(
    hamiltonian: &Array2<Real>,
    overlap: &Array2<Real>,
    algorithm: GeneralizedEigenAlgorithm,
) -> Result<(Array1<Real>, Array2<Real>)> {
    algebra_lapack::solve_generalized_eigenvalue_with_algorithm(hamiltonian, overlap, algorithm)
        .map_err(map_error)
}

/// Explicit `sygvr` wrapper.
pub fn solve_generalized_eigenvalue_sygvr(
    hamiltonian: &Array2<Real>,
    overlap: &Array2<Real>,
) -> Result<(Array1<Real>, Array2<Real>)> {
    algebra_lapack::solve_generalized_eigenvalue_sygvr(hamiltonian, overlap).map_err(map_error)
}

/// Explicit `sygvd` wrapper.
pub fn solve_generalized_eigenvalue_sygvd(
    hamiltonian: &Array2<Real>,
    overlap: &Array2<Real>,
) -> Result<(Array1<Real>, Array2<Real>)> {
    algebra_lapack::solve_generalized_eigenvalue_sygvd(hamiltonian, overlap).map_err(map_error)
}

impl GeneralizedEigenSolver {
    pub fn fork_prepared(&self) -> Result<Self> {
        Ok(Self {
            inner: self.inner.fork_prepared().map_err(map_error)?,
        })
    }

    pub fn new(n: usize, algorithm: GeneralizedEigenAlgorithm) -> Result<Self> {
        Ok(Self {
            inner: algebra_lapack::GeneralizedEigenSolver::new(n, algorithm).map_err(map_error)?,
        })
    }

    pub fn solve(
        &mut self,
        hamiltonian: &Array2<Real>,
        overlap: &Array2<Real>,
    ) -> Result<(Array1<Real>, Array2<Real>)> {
        self.inner.solve(hamiltonian, overlap).map_err(map_error)
    }

    pub fn solve_into(
        &mut self,
        hamiltonian: &Array2<Real>,
        overlap: &Array2<Real>,
        eigenvalues: &mut Array1<Real>,
        eigenvectors: &mut Array2<Real>,
    ) -> Result<()> {
        self.inner
            .solve_into(hamiltonian, overlap, eigenvalues, eigenvectors)
            .map_err(map_error)
    }

    pub fn prepare_overlap(&mut self, overlap: &Array2<Real>) -> Result<()> {
        self.inner.prepare_overlap(overlap).map_err(map_error)
    }

    pub fn release_preparation_storage(&mut self) -> Result<()> {
        self.inner.release_preparation_storage().map_err(map_error)
    }

    pub fn prepared_congruence_matrix(&self) -> Result<&Array2<Real>> {
        self.inner.prepared_congruence_matrix().map_err(map_error)
    }

    pub fn solve_into_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
        eigenvectors: &mut Array2<Real>,
    ) -> Result<()> {
        self.inner
            .solve_into_prepared_in_place(hamiltonian, eigenvalues, eigenvectors)
            .map_err(map_error)
    }

    pub fn solve_values_into_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
    ) -> Result<()> {
        self.inner
            .solve_values_into_prepared_in_place(hamiltonian, eigenvalues)
            .map_err(map_error)
    }

    pub fn solve_values_up_to_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
        iu: usize,
    ) -> Result<()> {
        self.inner
            .solve_values_up_to_prepared_in_place(hamiltonian, eigenvalues, iu)
            .map_err(map_error)
    }

    pub fn solve_values_up_to_prepared_in_place_with_workspace(
        &self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
        iu: usize,
        workspace: &mut GeneralizedEigenExecutionWorkspace,
    ) -> Result<()> {
        self.inner
            .solve_values_up_to_prepared_in_place_with_workspace(
                hamiltonian,
                eigenvalues,
                iu,
                &mut workspace.inner,
            )
            .map_err(map_error)
    }

    pub fn solve_values_up_to_selected_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
        iu: usize,
        vector_selector: &mut dyn FnMut(&[Real], usize) -> usize,
    ) -> Result<usize> {
        self.inner
            .solve_values_up_to_selected_prepared_in_place(
                hamiltonian,
                eigenvalues,
                iu,
                vector_selector,
            )
            .map_err(map_error)
    }

    pub fn reduce_prepared_symmetric_in_place(&mut self, matrix: &mut Array2<Real>) -> Result<()> {
        self.inner
            .reduce_prepared_symmetric_in_place(matrix)
            .map_err(map_error)
    }

    pub fn solve_standard_values_into_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
    ) -> Result<()> {
        self.inner
            .solve_standard_values_into_prepared_in_place(hamiltonian, eigenvalues)
            .map_err(map_error)
    }

    pub fn solve_standard_values_up_to_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
        iu: usize,
    ) -> Result<()> {
        self.inner
            .solve_standard_values_up_to_prepared_in_place(hamiltonian, eigenvalues, iu)
            .map_err(map_error)
    }

    pub fn solve_standard_values_up_to_selected_prepared_in_place(
        &mut self,
        hamiltonian: &mut Array2<Real>,
        eigenvalues: &mut Array1<Real>,
        iu: usize,
        vector_selector: &mut dyn FnMut(&[Real], usize) -> usize,
    ) -> Result<usize> {
        self.inner
            .solve_standard_values_up_to_selected_prepared_in_place(
                hamiltonian,
                eigenvalues,
                iu,
                vector_selector,
            )
            .map_err(map_error)
    }
}

impl GeneralizedEigenExecutionWorkspace {
    pub fn new(n: usize, algorithm: GeneralizedEigenAlgorithm) -> Result<Self> {
        Ok(Self {
            inner: algebra_lapack::GeneralizedEigenExecutionWorkspace::new(n, algorithm)
                .map_err(map_error)?,
        })
    }
}

#[doc(hidden)]
pub fn take_last_sygvr_reduced_solution(
) -> Option<(Array2<Real>, Array1<Real>, Array2<Real>)> {
    algebra_lapack::take_last_sygvr_reduced_solution()
}

fn map_error(error: AlgebraError) -> crate::error::Error {
    crate::error::Error::Numerical(error.to_string())
}
