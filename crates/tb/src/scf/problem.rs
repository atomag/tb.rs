//! Immutable inputs borrowed by one SCF solve.

use crate::electronic::integrals::{
    HamiltonianIntegrals, MullikenProjectionCache, SparseIntegralKernelCache,
};
use mctc::env::Real;
use ndarray::Array2;

/// A cheap view of the prepared AO problem. No matrix storage or reference count
/// is cloned when this value is passed between SCF stages.
#[derive(Clone, Copy)]
pub(crate) struct ScfProblem<'a> {
    pub(crate) integrals: &'a HamiltonianIntegrals,
    pub(crate) h0_matrix: &'a Array2<Real>,
    pub(crate) sparse_kernel_cache: &'a SparseIntegralKernelCache,
    pub(crate) mulliken_projection_cache: &'a MullikenProjectionCache,
}
