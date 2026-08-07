use crate::basis::BasisSet;
use crate::error::Result;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array2, ArrayView1};
use std::any::Any;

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

/// Exact logical identity for an energy-to-next-Fock handoff.
///
/// The SCF driver issues this only while it owns an unchanged wavefunction
/// state. Dense contributions may retain expensive computed outputs under the
/// identity without cloning the input matrices merely to compare them later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DenseFockStateGeneration(u64);

impl DenseFockStateGeneration {
    pub(crate) fn new(value: u64) -> Self {
        Self(value)
    }
}

/// Density-matrix-dependent dense AO Fock contribution.
///
/// Implementations add directly to the per-spin AO Fock matrices before the
/// generalized eigensolve and provide the matching energy term for the same
/// wavefunction state.
pub(crate) trait DenseFockContribution: Any {
    fn as_any_mut(&mut self) -> &mut dyn Any;
    /// Select the compact periodic exchange algebra only when the SCF driver
    /// has actually constructed the Reynolds translation-sector solver.
    ///
    /// The default is a no-op for dense contributions without that alternate
    /// algebraic owner.
    fn set_periodic_translation_blocks_active(&mut self, _active: bool) {}

    /// Whether this contribution preserves the exact disconnected AO blocks
    /// defined by the overlap, sparse multipole integrals, and H0 graph.
    ///
    /// Returning `true` permits the SCF driver to use independent generalized
    /// eigensolves for those blocks. Implementations must guarantee that a
    /// block-diagonal density and overlap cannot produce off-block Fock terms.
    fn preserves_exact_scf_blocks(&self) -> bool {
        false
    }

    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<Real>]) -> Result<()>;

    fn energy(&mut self, input: DenseFockInput<'_>) -> Result<Real>;

    /// Add a Fock contribution for a driver-certified wavefunction generation.
    ///
    /// The default ignores the generation. Implementations with an
    /// energy-to-Fock output cache may use it as the exact handoff identity.
    fn add_fock_for_generation(
        &mut self,
        input: DenseFockInput<'_>,
        fock: &mut [Array2<Real>],
        _generation: Option<DenseFockStateGeneration>,
    ) -> Result<()> {
        self.add_fock(input, fock)
    }

    /// Evaluate energy and optionally retain computed outputs for the matching
    /// next Fock build.
    fn energy_for_generation(
        &mut self,
        input: DenseFockInput<'_>,
        _generation: Option<DenseFockStateGeneration>,
    ) -> Result<Real> {
        self.energy(input)
    }

    /// Release energy-to-Fock outputs that cannot be consumed after SCF exits.
    fn clear_transient_cache(&mut self) {}

    /// Return the shell-potential source committed by the most recent Fock build.
    ///
    /// The released g-xTB derivative ladder consumes the source from the final
    /// Fock-producing call, not a reconstruction from the post-solve density.
    /// Contributions without such a handoff keep the default `None` owner.
    fn last_shell_potential_handoff(&self) -> Option<ArrayView1<'_, Real>> {
        None
    }

    /// Add the fixed-density nuclear derivative of this dense AO contribution.
    ///
    /// The ordinary Lagrangian overlap term is handled by the final derivative
    /// ladder through the energy-weighted density matrix. Dense AO terms such as
    /// g-xTB MFX/OFX also have explicit geometry dependence through the overlap
    /// and exchange kernels; implementors add those terms here.
    fn add_gradient_sigma(
        &mut self,
        _input: DenseFockInput<'_>,
        _gradient: &mut Array2<Real>,
        _sigma: &mut Array2<Real>,
    ) -> Result<()> {
        Ok(())
    }
}
