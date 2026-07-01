use crate::basis::BasisSet;
use crate::error::Result;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array2, ArrayView1};

/// Inputs shared by dense AO-space SCF Fock contributions.
///
/// g-xTB range-separated Mulliken Fock exchange and onsite exchange are not
/// atom/shell potential shifts: SI Eqs. 151-156 are explicit AO-density
/// contractions. This input keeps those terms on the density/Fock boundary
/// rather than forcing them through `vat`/`vsh`.
#[derive(Clone, Copy)]
pub(crate) struct DenseFockInput<'a> {
    pub structure: &'a Structure,
    pub basis: &'a BasisSet,
    pub overlap: &'a Array2<Real>,
    pub density: &'a [Array2<Real>],
    pub nspin: usize,
    pub charge_shell_charges: Option<ArrayView1<'a, Real>>,
}

/// Density-matrix-dependent dense AO Fock contribution.
///
/// Implementations add directly to the per-spin AO Fock matrices before the
/// generalized eigensolve and provide the matching energy term for the same
/// wavefunction state.
pub(crate) trait DenseFockContribution {
    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<Real>]) -> Result<()>;

    fn energy(&mut self, input: DenseFockInput<'_>) -> Result<Real>;
}
