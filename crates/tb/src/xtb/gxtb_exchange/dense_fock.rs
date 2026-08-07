/// AO-gamma backed dense MFX contribution for the SCF dense-Fock hook.
///
/// This is the production boundary for SI Eqs. 151-153. The table-backed
/// constructor builds the AO-expanded `gamma^MFX` matrix with SI Eq. 149; the
/// remaining exchange work is to recover the binary constructor defaults,
/// default `R0_AB` source, and onsite exchange correction.
#[derive(Debug, Clone)]
pub struct GxtbMfxDenseFock {
    gamma: Array2<Real>,
    gradient_parameters: Option<GxtbMfxKernelParameters>,
}

impl GxtbMfxDenseFock {
    pub fn from_ao_gamma(gamma: Array2<Real>) -> Result<Self> {
        if gamma.nrows() == 0 || gamma.nrows() != gamma.ncols() {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX AO gamma must be non-empty and square, got {:?}",
                gamma.dim()
            )));
        }
        Ok(Self {
            gamma,
            gradient_parameters: None,
        })
    }

    /// Build dense Mulliken Fock exchange from the recovered g-xTB shell tables.
    ///
    /// The x86_64 `add_exchange` caller materializes shell hardness and
    /// averaging-exponent arrays before constructing `new_exchange_fock`; this
    /// helper follows that path by expanding those shell parameters to AO-space
    /// through SI Eq. 149, while keeping `R0_AB` and global kernel constants
    /// explicit until the decompiled constructor defaults are fully mapped.
    pub fn from_gxtb_tables(
        structure: &Structure,
        basis: &BasisSet,
        reference_distances: ArrayView2<'_, Real>,
        parameters: GxtbMfxKernelParameters,
    ) -> Result<Self> {
        let gamma =
            gxtb_mfx_ao_gamma_from_tables(structure, basis, reference_distances, parameters)?;
        let mut this = Self::from_ao_gamma(gamma)?;
        this.gradient_parameters = Some(parameters);
        Ok(this)
    }

    /// Build dense Mulliken Fock exchange with recovered g-xTB defaults.
    ///
    /// This is the binary-aligned default route for SI Eq. 149: shell
    /// parameters come from the recovered MFX tables, `R0_AB` comes from the
    /// x64 `add_exchange` reference-distance construction, and global kernel
    /// constants come from `new_exchange_fock` / `get_gmulliken_0d`.
    pub fn from_gxtb_tables_with_gxtb_defaults(
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<Self> {
        let reference_distances = gxtb_mfx_reference_distances_from_tables(structure)?;
        Self::from_gxtb_tables(
            structure,
            basis,
            reference_distances.view(),
            GxtbMfxKernelParameters::gxtb_2025_defaults(),
        )
    }

    pub fn gamma(&self) -> ArrayView2<'_, Real> {
        self.gamma.view()
    }

    fn validate_input(&self, input: DenseFockInput<'_>, fock_len: Option<usize>) -> Result<()> {
        let nao = self.gamma.nrows();
        if input.basis.nao() != nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX gamma has {nao} AOs but basis has {}",
                input.basis.nao()
            )));
        }
        if input.structure.natoms != input.basis.nsh_at.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX structure/basis atom count mismatch: {} atoms, {} basis atom shell counts",
                input.structure.natoms,
                input.basis.nsh_at.len()
            )));
        }
        if input.overlap.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX overlap shape {:?} does not match AO gamma shape {:?}",
                input.overlap.dim(),
                self.gamma.dim()
            )));
        }
        if input.nspin > input.density.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX input requests {} spin channels but only {} density matrices are available",
                input.nspin,
                input.density.len()
            )));
        }
        if let Some(fock_len) = fock_len {
            if input.nspin > fock_len {
                return Err(Error::InvalidInput(format!(
                    "g-xTB MFX input requests {} spin channels but only {fock_len} Fock matrices are available",
                    input.nspin
                )));
            }
        }
        for spin in 0..input.nspin {
            if input.density[spin].dim() != (nao, nao) {
                return Err(Error::InvalidInput(format!(
                    "g-xTB MFX density channel {spin} shape {:?} does not match AO gamma shape {:?}",
                    input.density[spin].dim(),
                    self.gamma.dim()
                )));
            }
        }
        Ok(())
    }
}

impl DenseFockContribution for GxtbMfxDenseFock {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<Real>]) -> Result<()> {
        self.validate_input(input, Some(fock.len()))?;
        for spin in 0..input.nspin {
            if fock[spin].dim() != self.gamma.dim() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB MFX Fock channel {spin} shape {:?} does not match AO gamma shape {:?}",
                    fock[spin].dim(),
                    self.gamma.dim()
                )));
            }
        }

        for spin in 0..input.nspin {
            let delta = mfx_fock_matrix(
                input.overlap.view(),
                input.density[spin].view(),
                self.gamma.view(),
            )?;
            fock[spin] += &delta;
        }
        Ok(())
    }

    fn energy(&mut self, input: DenseFockInput<'_>) -> Result<Real> {
        self.validate_input(input, None)?;
        let mut energy = 0.0;
        for spin in 0..input.nspin {
            let fock = mfx_fock_matrix(
                input.overlap.view(),
                input.density[spin].view(),
                self.gamma.view(),
            )?;
            energy += mfx_energy_from_fock(fock.view(), input.density[spin].view())?;
        }
        Ok(energy)
    }
}

/// Exchange term weights for the current g-xTB dense-Fock runtime.
///
/// MFX and OFX are paper-defined SI Secs. 1.15-1.16 terms. The
/// `recovered_kfock_hadamard` slot names the decompile-backed helper clusters
/// at the same exchange-Fock boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbExchangeTermWeights {
    pub mfx: Real,
    pub ofx: Real,
    pub recovered_kfock_hadamard: Real,
    pub same_center_mfx: Real,
    pub open_shell_same_center_mfx: Real,
}

/// Released `get_kgrad` derivative handoff split.
///
/// The x86 implementation writes the finite shell-gamma/Mulliken and
/// bond-order response through the explicit exchange-gradient target, while
/// its AO-overlap response is returned as a separate matrix and consumed by
/// the downstream overlap/Pulay owner.  The two Cartesian responses below are
/// the exact directional equivalents of those distinct binary destinations.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbReleasedKfockDerivativeSplit {
    pub explicit_mulliken_bocorr_gradient: Array2<Real>,
    pub explicit_mulliken_bocorr_sigma: Array2<Real>,
    pub overlap_handoff_gradient: Array2<Real>,
    pub overlap_handoff_sigma: Array2<Real>,
    /// Symmetric AO adjoint seeded into the released wdensity target before
    /// the downstream H0 derivative traversal.
    pub overlap_handoff_adjoint: Array2<Real>,
}

/// Final-product KFOCK derivative used by normal runtime.
///
/// The direct Cartesian writer owns only the explicit gamma/Mulliken and BO
/// channels. The overlap channel stays as its independently required AO
/// adjoint and is consumed by the downstream H0/Pulay writer.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbReleasedKfockRuntimeDerivative {
    pub explicit_mulliken_bocorr_gradient: Array2<Real>,
    pub explicit_mulliken_bocorr_sigma: Array2<Real>,
    pub overlap_handoff_adjoint: Array2<Real>,
}

/// Exclusive owner of the range-separated dense exchange surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbExchangeOwner {
    /// Paper SI Eq. 153 MFX plus SI Eq. 159 OFX.
    PaperMfxOfx,
    /// Released `get_kfock` cache written through the final worker descriptor.
    ReleasedKfock,
}

/// Runtime-visible exchange term that is implemented or recovered but disabled.
///
/// This is intentionally small metadata, not a replacement for tests. It keeps
/// paper/SI or decompile-backed terms visible at the SCF wiring point when the
/// released binary path has not enabled the contribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbInactiveExchangeTerm {
    pub name: &'static str,
    pub scale: Real,
    pub reason: &'static str,
}

const GXTB_INACTIVE_EXCHANGE_TERMS: [GxtbInactiveExchangeTerm; 1] = [GxtbInactiveExchangeTerm {
    name: "released get_kfock exchange owner",
    scale: 0.0,
    reason: "the explicit paper MFX+OFX diagnostic owner is selected",
}];
const GXTB_NO_INACTIVE_EXCHANGE_TERMS: [GxtbInactiveExchangeTerm; 0] = [];

/// Ownership state for the recovered `get_kfock` Hadamard replay branch.
///
/// This enum reports both active and gated source states. The released default
/// selects the decompile-backed `get_kfock` owner exclusively; the paper
/// SI Eq. 153 MFX plus SI Eq. 155/159 OFX path remains an explicit diagnostic
/// owner selected through term weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbRecoveredKfockSourceOwnership {
    MissingRuntime,
    GatedFixedTensorDiagnostic,
    GatedEq155LiveShellChargeDiagnostic,
    GatedEq156DualDensityDiagnostic,
    ActiveFixedTensorReplay,
    ActiveEq155LiveShellChargeReplay,
    ActiveEq156DualDensityReplay,
}

impl GxtbRecoveredKfockSourceOwnership {
    pub fn label(self) -> &'static str {
        match self {
            Self::MissingRuntime => "missing_runtime",
            Self::GatedFixedTensorDiagnostic => "gated_fixed_tensor_diagnostic",
            Self::GatedEq155LiveShellChargeDiagnostic => "gated_eq155_live_shell_charge_diagnostic",
            Self::GatedEq156DualDensityDiagnostic => "gated_eq156_dual_density_diagnostic",
            Self::ActiveFixedTensorReplay => "active_fixed_tensor_replay",
            Self::ActiveEq155LiveShellChargeReplay => "active_eq155_live_shell_charge_replay",
            Self::ActiveEq156DualDensityReplay => "active_eq156_dual_density_replay",
        }
    }
}

impl GxtbExchangeTermWeights {
    /// Default released-runtime weights for exclusive whole-exchange ownership.
    ///
    /// The released `get_kfock` cache owns the combined MFX/OFX surface. The
    /// paper MFX+OFX path remains available through [`Self::mfx_ofx_only`].
    pub fn binary_parity_defaults() -> Self {
        Self {
            mfx: 0.0,
            ofx: 0.0,
            recovered_kfock_hadamard: GXTB_KFOCK_HADAMARD_GATE,
            same_center_mfx: GXTB_SAME_CENTER_MFX_SCALE_DEFAULT,
            open_shell_same_center_mfx: GXTB_OPEN_SHELL_SAME_CENTER_MFX_SCALE_DEFAULT,
        }
    }

    /// Explicit MFX/OFX-only weights for tests and source diagnostics that do
    /// not carry recovered `get_kfock` runtime state.
    pub fn mfx_ofx_only() -> Self {
        Self {
            mfx: 1.0,
            ofx: 1.0,
            recovered_kfock_hadamard: 0.0,
            same_center_mfx: 1.0,
            open_shell_same_center_mfx: 1.0,
        }
    }

    /// Determine the active exchange owner after validating exclusivity.
    pub fn owner(self) -> Result<Option<GxtbExchangeOwner>> {
        let paper_active = self.mfx != 0.0 || self.ofx != 0.0;
        let released_active = self.recovered_kfock_hadamard != 0.0;
        if paper_active && released_active {
            return Err(Error::InvalidInput(format!(
                "g-xTB exchange ownership is exclusive: paper MFX/OFX weights ({}, {}) cannot be combined with released KFOCK weight {}",
                self.mfx, self.ofx, self.recovered_kfock_hadamard
            )));
        }
        Ok(match (paper_active, released_active) {
            (true, false) => Some(GxtbExchangeOwner::PaperMfxOfx),
            (false, true) => Some(GxtbExchangeOwner::ReleasedKfock),
            (false, false) => None,
            (true, true) => unreachable!(),
        })
    }

    fn validate(self, has_recovered_kfock_runtime: bool) -> Result<()> {
        for (name, value) in [
            ("MFX", self.mfx),
            ("OFX", self.ofx),
            (
                "recovered get_kfock Hadamard",
                self.recovered_kfock_hadamard,
            ),
            ("same-center MFX", self.same_center_mfx),
            (
                "open-shell same-center MFX",
                self.open_shell_same_center_mfx,
            ),
        ] {
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB exchange term weight {name} must be finite, got {value}"
                )));
            }
        }
        self.owner()?;
        if self.recovered_kfock_hadamard != 0.0 && !has_recovered_kfock_runtime {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock Hadamard exchange needs recovered runtime state; got scale {}",
                self.recovered_kfock_hadamard
            )));
        }
        Ok(())
    }
}

fn gxtb_same_center_mfx_scale_for_input(
    input: DenseFockInput<'_>,
    term_weights: GxtbExchangeTermWeights,
) -> Real {
    if input.structure.periodic != PeriodicBoundary::None {
        return 1.0;
    }
    if input.nspin == 2 {
        term_weights.open_shell_same_center_mfx
    } else {
        term_weights.same_center_mfx
    }
}

fn gxtb_center_has_same_center_mfx_tensor(basis: &BasisSet, atom: usize) -> bool {
    let first_shell = basis.ish_at[atom];
    let nshell = basis.nsh_at[atom];
    (first_shell..first_shell + nshell).any(|ish| basis.nao_sh[ish] > 1)
}

fn gxtb_apply_same_center_mfx_scale(
    structure: &Structure,
    basis: &BasisSet,
    fock: &mut Array2<Real>,
    scale: Real,
) -> Result<()> {
    if scale == 1.0 {
        return Ok(());
    }
    if structure.elements.len() != structure.natoms || basis.ao2at.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB same-center MFX scaling needs {} structure elements and {} AO atom mappings, got {} and {}",
            structure.natoms,
            basis.nao,
            structure.elements.len(),
            basis.ao2at.len()
        )));
    }
    if fock.dim() != (basis.nao, basis.nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB same-center MFX scaling needs Fock shape ({},{}), got {:?}",
            basis.nao,
            basis.nao,
            fock.dim()
        )));
    }

    for mu in 0..basis.nao {
        let atom_mu = basis.ao2at[mu];
        if atom_mu >= structure.natoms || !gxtb_center_has_same_center_mfx_tensor(basis, atom_mu) {
            continue;
        }
        for nu in 0..basis.nao {
            if basis.ao2at[nu] == atom_mu {
                fock[[mu, nu]] *= scale;
            }
        }
    }
    Ok(())
}

fn gxtb_scaled_mfx_fock_for_density(
    input: DenseFockInput<'_>,
    gamma: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    term_weights: GxtbExchangeTermWeights,
) -> Result<Array2<Real>> {
    let mut fock = mfx_fock_matrix(input.overlap.view(), density, gamma)?;
    let same_center_scale = gxtb_same_center_mfx_scale_for_input(input, term_weights);
    gxtb_apply_same_center_mfx_scale(input.structure, input.basis, &mut fock, same_center_scale)?;
    Ok(fock)
}

/// Combined dense exchange contribution for the verified g-xTB paper terms.
///
/// This object composes SI Sec. 1.15 MFX and SI Sec. 1.16 OFX as one
/// `DenseFockContribution`. Table-backed production constructors exclusively
/// activate the released live-shell `get_kfock` owner. Paper MFX/OFX and the
/// fixed/Eq.156 KFOCK constructors remain explicit diagnostic APIs.
#[derive(Debug, Clone)]
pub struct GxtbMfxOfxDenseFock {
    storage: GxtbExchangeStorage,
    term_weights: GxtbExchangeTermWeights,
    /// Exact shell source committed by the latest successful `add_fock` call.
    ///
    /// The released post-SCF H0/q-vSZP writers consume this final-cycle source;
    /// rebuilding it from the accepted post-solve density changes the state.
    last_shell_potential_handoff: Option<Array1<Real>>,
    /// The energy evaluation immediately after an eigensolve constructs the
    /// released KFOCK AO cache for the accepted density. The next macrocycle's
    /// Fock build consumes that same density, overlap, and shell-charge source;
    /// retain the cache instead of replaying the full staged product graph.
    released_next_fock_cache: Option<GxtbReleasedNextFockCache>,
}

#[derive(Debug, Clone)]
enum GxtbExchangeStorage {
    /// Explicit diagnostic/replay state may expose both paper matrices and an
    /// optional recovered KFOCK owner.
    Diagnostic {
        mfx: GxtbMfxDenseFock,
        ofx: GxtbOfxDenseFock,
        kfock: Option<GxtbKfockDenseFock>,
    },
    /// Normal released production owns KFOCK exclusively.
    ReleasedProduction { kfock: GxtbKfockDenseFock },
}

#[derive(Debug, Clone)]
struct GxtbReleasedNextFockCache {
    generation: DenseFockStateGeneration,
    ao_caches: Vec<Array2<Real>>,
    scalar_responses: Vec<Array1<Real>>,
}

impl GxtbReleasedNextFockCache {
    fn matches(
        &self,
        generation: Option<DenseFockStateGeneration>,
        input: DenseFockInput<'_>,
    ) -> bool {
        generation == Some(self.generation)
            && self.ao_caches.len() == input.nspin
            && self.scalar_responses.len() == input.nspin
    }
}

impl GxtbMfxOfxDenseFock {
    pub fn new(mfx: GxtbMfxDenseFock, ofx: GxtbOfxDenseFock) -> Result<Self> {
        Self::with_term_weights(mfx, ofx, GxtbExchangeTermWeights::mfx_ofx_only())
    }

    pub fn with_term_weights(
        mfx: GxtbMfxDenseFock,
        ofx: GxtbOfxDenseFock,
        term_weights: GxtbExchangeTermWeights,
    ) -> Result<Self> {
        Self::with_optional_kfock(mfx, ofx, None, term_weights)
    }

    pub fn with_recovered_kfock_runtime(
        mfx: GxtbMfxDenseFock,
        ofx: GxtbOfxDenseFock,
        kfock: GxtbKfockDenseFock,
        term_weights: GxtbExchangeTermWeights,
    ) -> Result<Self> {
        Self::with_optional_kfock(mfx, ofx, Some(kfock), term_weights)
    }

    fn with_optional_kfock(
        mfx: GxtbMfxDenseFock,
        ofx: GxtbOfxDenseFock,
        kfock: Option<GxtbKfockDenseFock>,
        term_weights: GxtbExchangeTermWeights,
    ) -> Result<Self> {
        term_weights.validate(kfock.is_some())?;
        let mfx_nao = mfx.gamma().nrows();
        let ofx_nao = ofx.lambda().nrows();
        if mfx_nao != ofx_nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB combined MFX+OFX exchange needs matching AO dimensions, got MFX {mfx_nao} and OFX {ofx_nao}"
            )));
        }
        Ok(Self {
            storage: GxtbExchangeStorage::Diagnostic { mfx, ofx, kfock },
            term_weights,
            last_shell_potential_handoff: None,
            released_next_fock_cache: None,
        })
    }

    fn uses_released_default_topology(&self) -> bool {
        self.term_weights.mfx == 0.0
            && self.term_weights.ofx == 0.0
            && self.term_weights.recovered_kfock_hadamard == 1.0
    }

    #[cfg(test)]
    pub(crate) fn released_next_fock_cache_len_for_test(&self) -> Option<usize> {
        self.released_next_fock_cache
            .as_ref()
            .map(|cache| cache.ao_caches.len())
    }

    #[cfg(test)]
    pub(crate) fn released_next_fock_identity_matrix_count_for_test(&self) -> Option<usize> {
        self.released_next_fock_cache.as_ref().map(|_| 0)
    }

    /// Build combined dense exchange from explicit MFX and OFX scalar inputs.
    pub fn from_gxtb_tables(
        structure: &Structure,
        basis: &BasisSet,
        reference_distances: ArrayView2<'_, Real>,
        parameters: GxtbMfxKernelParameters,
        fock_exchange_fraction: Real,
    ) -> Result<Self> {
        let mfx =
            GxtbMfxDenseFock::from_gxtb_tables(structure, basis, reference_distances, parameters)?;
        let kfock = GxtbKfockDenseFock::from_gxtb_tables_with_live_shell_charges(structure, basis)?;
        Self::with_optional_kfock(
            mfx,
            GxtbOfxDenseFock::from_gxtb_tables(structure, basis, fock_exchange_fraction)?,
            Some(kfock),
            GxtbExchangeTermWeights::binary_parity_defaults(),
        )
    }

    /// Build combined dense exchange with recovered g-xTB defaults.
    ///
    /// The MFX side uses the recovered `R0_AB` construction and Eq. 149 kernel
    /// defaults; the OFX side uses the recovered one-center table scaled by
    /// `alpha = 0.15`, as in the x64 `add_exchange` constructor.
    pub fn from_gxtb_tables_with_gxtb_defaults(
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<Self> {
        let mfx = GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)?;
        let kfock = GxtbKfockDenseFock::from_gxtb_tables_with_live_shell_charges(structure, basis)?;
        Self::with_optional_kfock(
            mfx,
            GxtbOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)?,
            Some(kfock),
            GxtbExchangeTermWeights::binary_parity_defaults(),
        )
    }

    pub(crate) fn from_gxtb_tables_with_gxtb_production_defaults(
        structure: &Structure,
        basis: &BasisSet,
    ) -> Result<Self> {
        let term_weights = GxtbExchangeTermWeights::binary_parity_defaults();
        term_weights.validate(true)?;
        Ok(Self {
            storage: GxtbExchangeStorage::ReleasedProduction {
                kfock: GxtbKfockDenseFock::from_gxtb_tables_with_live_shell_charges(
                    structure, basis,
                )?,
            },
            term_weights,
            last_shell_potential_handoff: None,
            released_next_fock_cache: None,
        })
    }

    pub fn mfx(&self) -> &GxtbMfxDenseFock {
        match &self.storage {
            GxtbExchangeStorage::Diagnostic { mfx, .. } => mfx,
            GxtbExchangeStorage::ReleasedProduction { .. } => {
                panic!("released production exchange has no inactive MFX matrix")
            }
        }
    }

    pub fn ofx(&self) -> &GxtbOfxDenseFock {
        match &self.storage {
            GxtbExchangeStorage::Diagnostic { ofx, .. } => ofx,
            GxtbExchangeStorage::ReleasedProduction { .. } => {
                panic!("released production exchange has no inactive OFX matrix")
            }
        }
    }

    fn ofx_mut(&mut self) -> &mut GxtbOfxDenseFock {
        match &mut self.storage {
            GxtbExchangeStorage::Diagnostic { ofx, .. } => ofx,
            GxtbExchangeStorage::ReleasedProduction { .. } => {
                panic!("released production exchange has no inactive OFX matrix")
            }
        }
    }

    fn kfock(&self) -> Option<&GxtbKfockDenseFock> {
        match &self.storage {
            GxtbExchangeStorage::Diagnostic { kfock, .. } => kfock.as_ref(),
            GxtbExchangeStorage::ReleasedProduction { kfock } => Some(kfock),
        }
    }

    fn kfock_mut(&mut self) -> Option<&mut GxtbKfockDenseFock> {
        match &mut self.storage {
            GxtbExchangeStorage::Diagnostic { kfock, .. } => kfock.as_mut(),
            GxtbExchangeStorage::ReleasedProduction { kfock } => Some(kfock),
        }
    }

    #[cfg(test)]
    pub(crate) fn inactive_paper_matrix_count_for_test(&self) -> usize {
        match self.storage {
            GxtbExchangeStorage::Diagnostic { .. } => 2,
            GxtbExchangeStorage::ReleasedProduction { .. } => 0,
        }
    }

    pub fn term_weights(&self) -> GxtbExchangeTermWeights {
        self.term_weights
    }

    /// Active exclusive exchange owner for this runtime.
    pub fn exchange_owner(&self) -> Result<Option<GxtbExchangeOwner>> {
        self.term_weights.owner()
    }

    pub fn recovered_kfock_source_ownership(&self) -> GxtbRecoveredKfockSourceOwnership {
        let Some(kfock) = self.kfock() else {
            return GxtbRecoveredKfockSourceOwnership::MissingRuntime;
        };
        let active = self.term_weights.recovered_kfock_hadamard != 0.0;
        match (active, kfock.onecenter_shell_tensor_source_label()) {
            (false, "fixed_onecenter_tensor") => {
                GxtbRecoveredKfockSourceOwnership::GatedFixedTensorDiagnostic
            }
            (false, "eq155_live_shell_charge_scaled") => {
                GxtbRecoveredKfockSourceOwnership::GatedEq155LiveShellChargeDiagnostic
            }
            (false, "eq156_dual_density_charge_source_window") => {
                GxtbRecoveredKfockSourceOwnership::GatedEq156DualDensityDiagnostic
            }
            (true, "fixed_onecenter_tensor") => {
                GxtbRecoveredKfockSourceOwnership::ActiveFixedTensorReplay
            }
            (true, "eq155_live_shell_charge_scaled") => {
                GxtbRecoveredKfockSourceOwnership::ActiveEq155LiveShellChargeReplay
            }
            (true, "eq156_dual_density_charge_source_window") => {
                GxtbRecoveredKfockSourceOwnership::ActiveEq156DualDensityReplay
            }
            _ if active => GxtbRecoveredKfockSourceOwnership::ActiveFixedTensorReplay,
            _ => GxtbRecoveredKfockSourceOwnership::GatedFixedTensorDiagnostic,
        }
    }

    /// Evaluate named MFX/OFX scalar pieces for an explicit AO density.
    ///
    /// This is a diagnostics-only public wrapper around the same internal
    /// dense-Fock input consumed by the SCF driver.  It is intentionally shaped
    /// for binary-restart parity: callers provide the already-built overlap
    /// matrix and density channels, while this method keeps the `DenseFockInput`
    /// type crate-local.
    pub fn component_energy_for_density(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
    ) -> Result<GxtbDenseExchangeEnergy> {
        self.component_energy_for_density_with_shell_charges(
            structure, basis, overlap, density, nspin, None,
        )
    }

    /// Evaluate named MFX/OFX/recovered scalar pieces with live shell charges.
    ///
    /// This is the diagnostics-side equivalent of the SCF dense-Fock hook: the
    /// recovered `get_kfock` branch consumes the charge-channel shell charges
    /// produced from the same density state.
    pub fn component_energy_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
    ) -> Result<GxtbDenseExchangeEnergy> {
        let input = DenseFockInput {
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
        };
        self.component_energy_for_input(input)
    }

    fn component_energy_for_input(
        &mut self,
        input: DenseFockInput<'_>,
    ) -> Result<GxtbDenseExchangeEnergy> {
        let mut e_mfx = 0.0;
        let mut e_mfx_same_center = 0.0;
        let mut e_mfx_offsite = 0.0;
        let mut e_ofx = 0.0;
        let mut e_ofx_offdiagonal_pair = 0.0;
        let mut e_ofx_rotational_shell = 0.0;

        if self.term_weights.mfx != 0.0 || self.term_weights.ofx != 0.0 {
            for spin in 0..input.nspin {
                let density = input.density[spin].view();
                if self.term_weights.mfx != 0.0 {
                    let mfx_fock = gxtb_scaled_mfx_fock_for_density(
                        input,
                        self.mfx().gamma.view(),
                        density,
                        self.term_weights,
                    )?;
                    let mfx_partition = mfx_energy_from_fock_partitioned_by_atom(
                        input.basis,
                        mfx_fock.view(),
                        density,
                    )?;
                    e_mfx += mfx_partition.total;
                    e_mfx_same_center += mfx_partition.same_center;
                    e_mfx_offsite += mfx_partition.offsite;
                }

                if self.term_weights.ofx != 0.0 {
                    let dual_density = ofx_dual_density(input.overlap.view(), density)?;
                    let ofx_assembly = ofx_energy_eq155_assembly(
                        input.basis,
                        dual_density.view(),
                        self.ofx().lambda(),
                    )?;
                    e_ofx += ofx_assembly.total;
                    e_ofx_offdiagonal_pair += ofx_assembly.offdiagonal_pair_energy;
                    e_ofx_rotational_shell += ofx_assembly.rotational_shell_energy;
                }
            }
        }

        let recovered_weight = self.term_weights.recovered_kfock_hadamard;
        let e_recovered =
            recovered_kfock_hadamard_energy(self.kfock_mut(), input, recovered_weight)?;
        let total_without_recovered_kfock =
            self.term_weights.mfx * e_mfx + self.term_weights.ofx * e_ofx;
        let total = total_without_recovered_kfock
            + self.term_weights.recovered_kfock_hadamard * e_recovered;
        Ok(GxtbDenseExchangeEnergy {
            mfx: e_mfx,
            mfx_same_center: e_mfx_same_center,
            mfx_offsite: e_mfx_offsite,
            ofx: e_ofx,
            ofx_offdiagonal_pair: e_ofx_offdiagonal_pair,
            ofx_rotational_shell: e_ofx_rotational_shell,
            same_center_onsite_handoff: e_mfx_same_center + e_ofx,
            recovered_kfock_hadamard: e_recovered,
            total,
            total_without_recovered_kfock,
        })
    }

    /// Exchange branches omitted by this particular object.
    ///
    /// Whole-SCF default constructors and MFX/OFX-only diagnostics both keep the
    /// recovered K-Fock replay branch visible as inactive.  Explicit diagnostic
    /// constructors with nonzero recovered K-Fock weight return an empty list.
    pub fn inactive_exchange_terms(&self) -> &'static [GxtbInactiveExchangeTerm] {
        if self.kfock().is_some() && self.term_weights.recovered_kfock_hadamard != 0.0 {
            &GXTB_NO_INACTIVE_EXCHANGE_TERMS
        } else {
            &GXTB_INACTIVE_EXCHANGE_TERMS
        }
    }

    /// Evaluate the recovered explicit MFX/OFX fixed-density nuclear derivative.
    ///
    /// This public diagnostic mirrors the final-gradient dense-Fock hook for
    /// SI Secs. 1.15-1.16. It intentionally returns only the MFX/OFX paper
    /// terms; the separately recovered `get_kfock` Hadamard clusters are not
    /// part of this derivative surface.
    pub fn mfx_ofx_gradient_sigma_for_density(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
    ) -> Result<(Array2<Real>, Array2<Real>)> {
        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        add_mfx_ofx_gradient_sigma_for_input(
            self.mfx(),
            self.ofx(),
            DenseFockInput {
                structure,
                basis,
                overlap,
                density,
                nspin,
                charge_shell_charges: None,
            },
            &mut gradient,
            &mut sigma,
            self.term_weights.mfx,
            self.term_weights.ofx,
        )?;
        Ok((gradient, sigma))
    }

    /// Evaluate the complete active dense-exchange gradient surface.
    ///
    /// This includes the paper MFX/OFX terms and, when this object carries an
    /// active recovered runtime, the decompile-backed `get_kfock` Hadamard
    /// clusters.  The latter needs the live charge-channel shell charges used by
    /// the SCF dense-Fock hook.
    pub fn exchange_gradient_sigma_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
    ) -> Result<(Array2<Real>, Array2<Real>)> {
        let mut gradient = Array2::zeros((structure.natoms, 3));
        let mut sigma = Array2::zeros((3, 3));
        let input = DenseFockInput {
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
        };
        add_mfx_ofx_gradient_sigma_for_input(
            self.mfx(),
            self.ofx(),
            input,
            &mut gradient,
            &mut sigma,
            self.term_weights.mfx,
            self.term_weights.ofx,
        )?;
        let recovered_weight = self.term_weights.recovered_kfock_hadamard;
        add_recovered_kfock_hadamard_gradient_sigma_for_input(
            self.kfock_mut(),
            input,
            &mut gradient,
            &mut sigma,
            recovered_weight,
        )?;
        Ok((gradient, sigma))
    }

    /// Evaluate the two released `get_kgrad` derivative destinations.
    ///
    /// This API is intentionally restricted to the exclusive released KFOCK
    /// owner. Paper MFX/OFX diagnostics have a different derivative contract
    /// and must not be folded into this handoff.
    pub fn released_kfock_derivative_split_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
    ) -> Result<GxtbReleasedKfockDerivativeSplit> {
        if self.term_weights.mfx != 0.0 || self.term_weights.ofx != 0.0 {
            return Err(Error::InvalidInput(format!(
                "released get_kgrad derivative split requires exclusive KFOCK ownership, got MFX/OFX weights ({}, {})",
                self.term_weights.mfx, self.term_weights.ofx
            )));
        }
        let input = DenseFockInput {
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
        };
        let recovered_weight = self.term_weights.recovered_kfock_hadamard;
        let kfock = self.kfock_mut().ok_or_else(|| {
            Error::InvalidInput(
                "released get_kgrad derivative split is missing recovered KFOCK runtime state"
                    .to_string(),
            )
        })?;
        let collect_timing =
            diagnostic_env_var_os!("TB_DEBUG_GXTB_EXCHANGE_DERIV_TIMING").is_some();
        let total_started = collect_timing.then(crate::time::Instant::now);
        let stage_started = collect_timing.then(crate::time::Instant::now);
        kfock.refresh_live_shell_charge_source_from_input(input, true)?;
        kfock.validate_input(input, None)?;
        let prepared_replays = recovered_kfock_dense_replays_for_input(kfock, input)?;
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=prepare total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        let stage_started = collect_timing.then(crate::time::Instant::now);
        let overlap_handoff_adjoint = recovered_kfock_overlap_handoff_adjoint_for_input(
            kfock,
            input,
            recovered_weight,
            Some(&prepared_replays),
        )?;
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=overlap_adjoint total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        if structure.periodic != PeriodicBoundary::None {
            // The explicit 3D workers do not consume the get_kgrad matrices,
            // but the normal driver retains the overlap matrix in wdensity.
            // Its subsequent orbital DGEMM uses beta=1, so H0 consumes the
            // accumulated AO adjoint.
            return Ok(GxtbReleasedKfockDerivativeSplit {
                explicit_mulliken_bocorr_gradient: Array2::zeros((structure.natoms, 3)),
                explicit_mulliken_bocorr_sigma: Array2::zeros((3, 3)),
                overlap_handoff_gradient: Array2::zeros((structure.natoms, 3)),
                overlap_handoff_sigma: Array2::zeros((3, 3)),
                overlap_handoff_adjoint,
            });
        }
        let stage_started = collect_timing.then(crate::time::Instant::now);
        let (explicit_mulliken_bocorr_gradient, explicit_mulliken_bocorr_sigma) =
            recovered_kfock_hadamard_gradient_sigma_for_prepared_input_channel(
                kfock,
                input,
                recovered_weight,
                GxtbKfockDerivativeChannel::ExplicitMullikenBocorr,
                Some(&prepared_replays),
            )?;
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=explicit total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        let stage_started = collect_timing.then(crate::time::Instant::now);
        let (overlap_handoff_gradient, overlap_handoff_sigma) =
            recovered_kfock_hadamard_gradient_sigma_for_prepared_input_channel(
                kfock,
                input,
                recovered_weight,
                GxtbKfockDerivativeChannel::OverlapHandoff,
                Some(&prepared_replays),
            )?;
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=overlap total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        if let Some(started) = total_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_TIMING total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        Ok(GxtbReleasedKfockDerivativeSplit {
            explicit_mulliken_bocorr_gradient,
            explicit_mulliken_bocorr_sigma,
            overlap_handoff_gradient,
            overlap_handoff_sigma,
            overlap_handoff_adjoint,
        })
    }

    /// Evaluate only the final-product destinations consumed by normal
    /// runtime: the direct explicit writer plus the AO overlap adjoint handed
    /// to the downstream H0/Pulay owner.
    pub fn released_kfock_runtime_derivative_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
    ) -> Result<GxtbReleasedKfockRuntimeDerivative> {
        if self.term_weights.mfx != 0.0 || self.term_weights.ofx != 0.0 {
            return Err(Error::InvalidInput(format!(
                "released get_kgrad runtime derivative requires exclusive KFOCK ownership, got MFX/OFX weights ({}, {})",
                self.term_weights.mfx, self.term_weights.ofx
            )));
        }
        let input = DenseFockInput {
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
        };
        let kfock = self.kfock_mut().ok_or_else(|| {
            Error::InvalidInput(
                "released get_kgrad runtime derivative is missing recovered KFOCK state"
                    .to_string(),
            )
        })?;
        let collect_timing =
            diagnostic_env_var_os!("TB_DEBUG_GXTB_EXCHANGE_DERIV_TIMING").is_some();
        let total_started = collect_timing.then(crate::time::Instant::now);
        kfock.refresh_live_shell_charge_source_from_input(input, true)?;
        kfock.validate_input(input, None)?;
        let stage_started = collect_timing.then(crate::time::Instant::now);
        let prepared_replays = recovered_kfock_compact_gradient_replays_for_input(kfock, input)?;
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=runtime.prepare total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        let stage_started = collect_timing.then(crate::time::Instant::now);
        let overlap_handoff_adjoint = recovered_kfock_overlap_handoff_adjoint_for_compact_input(
            input,
            self.term_weights.recovered_kfock_hadamard,
            &prepared_replays,
        )?;
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=runtime.overlap_adjoint total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        let stage_started = collect_timing.then(crate::time::Instant::now);
        let (explicit_mulliken_bocorr_gradient, explicit_mulliken_bocorr_sigma) =
            if structure.periodic == PeriodicBoundary::None {
                recovered_kfock_explicit_adjoint_gradient_sigma_for_compact_input(
                    input,
                    self.term_weights.recovered_kfock_hadamard,
                    &prepared_replays,
                )?
            } else {
                (Array2::zeros((structure.natoms, 3)), Array2::zeros((3, 3)))
            };
        if let Some(started) = stage_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=runtime.scalar_adjoint_gradient total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        if let Some(started) = total_started {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=explicit_plus_overlap_handoff total_ms={:.3}",
                1.0e3 * started.elapsed().as_secs_f64()
            );
        }
        Ok(GxtbReleasedKfockRuntimeDerivative {
            explicit_mulliken_bocorr_gradient,
            explicit_mulliken_bocorr_sigma,
            overlap_handoff_adjoint,
        })
    }

    /// Directional derivative of the active dense-exchange scalar with respect
    /// to a supplied AO-overlap source derivative.
    ///
    /// This is the q-vSZP basis-response counterpart of the nuclear-gradient
    /// hook: geometry and MFX gamma tables are held fixed, while the overlap
    /// matrix inside MFX, OFX, and the recovered `get_kfock` Hadamard clusters
    /// is differentiated analytically.
    pub(crate) fn overlap_directional_derivative_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
        overlap_derivative: &Array2<Real>,
    ) -> Result<Real> {
        let values = self.overlap_directional_derivatives_for_density_with_shell_charges(
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
            std::slice::from_ref(overlap_derivative),
        )?;
        values.into_iter().next().ok_or_else(|| {
            Error::InvalidInput("g-xTB single overlap derivative returned no value".to_string())
        })
    }

    /// Batched form of the frozen-qsh overlap handoff used by q-vSZP
    /// coefficient response.  Every direction shares the same accepted
    /// density, overlap, shell charges, and dense replay; preparing those
    /// invariants once avoids rebuilding the complete KFOCK state per atom.
    pub(crate) fn overlap_directional_derivatives_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
        overlap_derivatives: &[Array2<Real>],
    ) -> Result<Vec<Real>> {
        let nao = basis.nao();
        if overlap.dim() != (nao, nao)
            || overlap_derivatives
                .iter()
                .any(|derivative| derivative.dim() != (nao, nao))
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB batched exchange overlap derivatives need overlap/dS shape ({nao},{nao})"
            )));
        }
        if density.len() < nspin {
            return Err(Error::InvalidInput(format!(
                "g-xTB batched exchange overlap derivative requested {nspin} spin channels but only {} are available",
                density.len()
            )));
        }
        let input = DenseFockInput {
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
        };
        let prepared_replays = if self.term_weights.recovered_kfock_hadamard != 0.0 {
            let kfock = self.kfock_mut().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB batched overlap derivative is missing recovered KFOCK state".to_string(),
                )
            })?;
            kfock.refresh_live_shell_charge_source_from_input(input, true)?;
            kfock.validate_input(input, None)?;
            Some(recovered_kfock_dense_replays_for_input(kfock, input)?)
        } else {
            None
        };
        let recovered_overlap_adjoint = if self.term_weights.recovered_kfock_hadamard != 0.0 {
            let kfock = self.kfock().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB batched overlap derivative lost recovered KFOCK state".to_string(),
                )
            })?;
            Some(recovered_kfock_overlap_handoff_adjoint_for_input(
                kfock,
                input,
                self.term_weights.recovered_kfock_hadamard,
                prepared_replays.as_deref(),
            )?)
        } else {
            None
        };
        let zero_gamma_derivative = Array2::<Real>::zeros((nao, nao));
        let zero_lambda_derivative = Array2::<Real>::zeros((nao, nao));
        let mut values = Vec::with_capacity(overlap_derivatives.len());

        for overlap_derivative in overlap_derivatives {
            let mut directional_derivative = 0.0;
            for spin in 0..nspin {
                let channel_density = density[spin].view();
                if channel_density.dim() != (nao, nao) {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB batched overlap derivative density channel {spin} has shape {:?}, expected ({nao},{nao})",
                        channel_density.dim()
                    )));
                }
                if self.term_weights.mfx != 0.0 {
                    let derivative = mfx_fock_matrix_eq153_coordinate_derivative(
                        overlap.view(),
                        channel_density,
                        self.mfx().gamma.view(),
                        overlap_derivative.view(),
                        zero_gamma_derivative.view(),
                    )?;
                    directional_derivative += self.term_weights.mfx
                        * mfx_energy_from_fock(derivative.fock_derivative.view(), channel_density)?;
                }
                if self.term_weights.ofx != 0.0 {
                    let dual_density = ofx_dual_density(overlap.view(), channel_density)?;
                    let dual_derivative =
                        ofx_dual_density_derivative(channel_density, overlap_derivative.view())?;
                    directional_derivative += self.term_weights.ofx
                        * ofx_energy_eq155_directional_derivative(
                            basis,
                            dual_density.view(),
                            dual_derivative.view(),
                            self.ofx().lambda(),
                            zero_lambda_derivative.view(),
                        )?;
                }
            }
            if self.term_weights.recovered_kfock_hadamard != 0.0 {
                // The released x86 get_kgrad matrix is the negative
                // overlap-energy adjoint. O11.6 independently gates both its
                // captured matrix and this contraction against the complete
                // forward directional replay at 1e-12.
                directional_derivative -= recovered_overlap_adjoint
                    .as_ref()
                    .expect("prepared recovered overlap adjoint")
                    .iter()
                    .zip(overlap_derivative.iter())
                    .map(|(adjoint, derivative)| adjoint * derivative)
                    .sum::<Real>();
            }
            values.push(directional_derivative);
        }
        Ok(values)
    }

    /// Complete fixed-density exchange overlap derivative.
    ///
    /// The direct released `get_kgrad` overlap destination freezes its live
    /// shell-charge cache.  The complementary `vsh_exchange * dqsh/dS` term
    /// is handed to the finalized H0 potential writer.  This method sums both
    /// destinations for isolated scalar/diagnostic gates; normal runtime keeps
    /// them separate so each writer executes exactly once.
    pub(crate) fn complete_overlap_directional_derivative_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
        overlap_derivative: &Array2<Real>,
    ) -> Result<Real> {
        let sources = self.source_generator_for_density_with_shell_charges(
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
        )?;
        let mut derivative = self.overlap_directional_derivative_for_density_with_shell_charges(
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
            overlap_derivative,
        )?;
        let charge_density = density.iter().take(nspin).fold(
            Array2::<Real>::zeros((basis.nao(), basis.nao())),
            |sum, channel| sum + channel,
        );
        for mu in 0..basis.nao() {
            let shell_potential = sources.vsh_exchange[[basis.ao2sh[mu], 0]];
            for nu in 0..basis.nao() {
                derivative -=
                    shell_potential * charge_density[[mu, nu]] * overlap_derivative[[nu, mu]];
            }
        }
        Ok(derivative)
    }

    /// Evaluate the recovered exchange source generator for explicit density channels.
    ///
    /// The returned object is the binary handoff shape used by the SCF caller:
    /// a shell-potential channel `vsh_exchange` and a dense AO-cache channel
    /// `kao_exchange`.  The MFX and OFX paper/table paths produce the dense
    /// AO source directly; therefore the scalar shell source is exactly zero
    /// for this branch.  A non-zero `vsh_exchange` would belong to a separate
    /// shell-potential exchange branch, not to SI Secs. 1.15-1.16 MFX/OFX.
    pub fn source_generator_for_density(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
    ) -> Result<GxtbExchangeSourceGeneratorOutput> {
        if self.term_weights.recovered_kfock_hadamard != 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB exchange source generator needs charge-channel shell charges for active recovered get_kfock Hadamard scale {}; use source_generator_for_density_with_shell_charges",
                self.term_weights.recovered_kfock_hadamard
            )));
        }
        gxtb_exchange_source_generator_from_ao_tables(
            structure,
            basis,
            overlap,
            density,
            nspin,
            self.mfx().gamma(),
            self.ofx().lambda(),
            self.term_weights,
        )
    }

    /// Evaluate the exchange source generator with the live shell-charge source
    /// required by the active recovered `get_kfock` branch.
    pub fn source_generator_for_density_with_shell_charges(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        overlap: &Array2<Real>,
        density: &[Array2<Real>],
        nspin: usize,
        charge_shell_charges: Option<ArrayView1<'_, Real>>,
    ) -> Result<GxtbExchangeSourceGeneratorOutput> {
        let mut output = gxtb_exchange_source_generator_from_ao_tables(
            structure,
            basis,
            overlap,
            density,
            nspin,
            self.mfx().gamma(),
            self.ofx().lambda(),
            GxtbExchangeTermWeights {
                mfx: self.term_weights.mfx,
                ofx: self.term_weights.ofx,
                recovered_kfock_hadamard: 0.0,
                same_center_mfx: self.term_weights.same_center_mfx,
                open_shell_same_center_mfx: self.term_weights.open_shell_same_center_mfx,
            },
        )?;
        let scale = self.term_weights.recovered_kfock_hadamard;
        if scale == 0.0 {
            return Ok(output);
        }

        let charge_qsh = charge_shell_charges.ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB released exchange scalar response needs charge-channel shell charges"
                    .to_string(),
            )
        })?;
        let scalar_fields =
            gxtb_get_gons_released_cache_fields_from_shell_charges(structure, basis, charge_qsh)?;
        let spin_scale = gxtb_get_kfock_spin_scale(nspin)?;
        let mut scalar_response = Array1::<Real>::zeros(basis.nsh);
        for channel_density in density.iter().take(nspin) {
            scalar_response += &gxtb_get_kfock_scalar_response_replay(
                basis,
                channel_density.view(),
                overlap.view(),
                &scalar_fields,
                spin_scale,
            )?;
        }
        output.vsh_exchange.column_mut(0).assign(&scalar_response);

        let mut recovered = (0..nspin)
            .map(|_| Array2::zeros((basis.nao(), basis.nao())))
            .collect::<Vec<_>>();
        add_scaled_recovered_kfock_hadamard_contribution(
            self.kfock_mut(),
            DenseFockInput {
                structure,
                basis,
                overlap,
                density,
                nspin,
                charge_shell_charges,
            },
            &mut recovered,
            scale,
        )?;
        for spin in 0..nspin {
            output.kao_exchange[spin] += &recovered[spin];
            output.recovered_kfock_hadamard[spin].assign(&recovered[spin]);
        }
        Ok(output)
    }
}

/// Explicit recovered source-generator output for g-xTB exchange.
///
/// `vsh_exchange` is the shell-potential source later converted to an AO scalar
/// Fock shift by `-1/2 S_mu,nu (vsh_sh(mu)+vsh_sh(nu))`.  `kao_exchange` is the
/// dense AO exchange cache added directly to the Hamiltonian.  For the verified
/// SI Secs. 1.15-1.16 branch, all active exchange source is dense AO exchange.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbExchangeSourceGeneratorOutput {
    pub vsh_exchange: Array2<Real>,
    pub kao_exchange: Vec<Array2<Real>>,
    pub mfx_assemblies: Vec<GxtbMfxEq153DenseAssembly>,
    pub ofx_dual_density: Vec<Array2<Real>>,
    pub ofx_assemblies: Vec<GxtbOfxEq159FockAssembly>,
    pub recovered_kfock_hadamard: Vec<Array2<Real>>,
}

/// Build the exchange source generator from recovered g-xTB MFX/OFX tables.
pub fn gxtb_exchange_source_generator_from_gxtb_tables(
    structure: &Structure,
    basis: &BasisSet,
    overlap: &Array2<Real>,
    density: &[Array2<Real>],
    nspin: usize,
) -> Result<GxtbExchangeSourceGeneratorOutput> {
    let mfx = GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)?;
    let ofx = GxtbOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)?;
    gxtb_exchange_source_generator_from_ao_tables(
        structure,
        basis,
        overlap,
        density,
        nspin,
        mfx.gamma(),
        ofx.lambda(),
        GxtbExchangeTermWeights::mfx_ofx_only(),
    )
}

/// Build the exchange source generator from explicit AO-expanded MFX/OFX tables.
pub fn gxtb_exchange_source_generator_from_ao_tables(
    structure: &Structure,
    basis: &BasisSet,
    overlap: &Array2<Real>,
    density: &[Array2<Real>],
    nspin: usize,
    gamma: ArrayView2<'_, Real>,
    lambda: ArrayView2<'_, Real>,
    term_weights: GxtbExchangeTermWeights,
) -> Result<GxtbExchangeSourceGeneratorOutput> {
    term_weights.validate(term_weights.recovered_kfock_hadamard != 0.0)?;
    if term_weights.recovered_kfock_hadamard != 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange source generator does not yet expose recovered get_kfock Hadamard source fields at non-zero scale {}",
            term_weights.recovered_kfock_hadamard
        )));
    }
    let nao = basis.nao();
    if structure.natoms != basis.nsh_at.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange source generator structure/basis atom count mismatch: {} atoms, {} basis atom shell counts",
            structure.natoms,
            basis.nsh_at.len()
        )));
    }
    if nspin > density.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange source generator requested {nspin} spin channels but only {} density matrices were supplied",
            density.len()
        )));
    }
    if overlap.dim() != (nao, nao) || gamma.dim() != (nao, nao) || lambda.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange source generator needs overlap/gamma/lambda shapes ({nao},{nao}), got {:?}, {:?}, {:?}",
            overlap.dim(),
            gamma.dim(),
            lambda.dim()
        )));
    }

    let mut kao_exchange = Vec::with_capacity(nspin);
    let mut mfx_assemblies = Vec::with_capacity(nspin);
    let mut ofx_dual_density_sources = Vec::with_capacity(nspin);
    let mut ofx_assemblies = Vec::with_capacity(nspin);
    let mut recovered_kfock_hadamard = Vec::with_capacity(nspin);

    for spin in 0..nspin {
        if density[spin].dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB exchange source generator density channel {spin} shape {:?} does not match ({nao},{nao})",
                density[spin].dim()
            )));
        }
    }

    // The released binary calls only the exclusive KFOCK owner on the default
    // path (pinned by `released_exchange_call_topology.json`).  Preserve typed
    // zero source channels for downstream consumers without constructing the
    // inactive paper MFX/OFX intermediates.
    if term_weights.mfx == 0.0 && term_weights.ofx == 0.0 {
        return Ok(GxtbExchangeSourceGeneratorOutput {
            vsh_exchange: Array2::zeros((basis.nsh, nspin)),
            kao_exchange: (0..nspin).map(|_| Array2::zeros((nao, nao))).collect(),
            mfx_assemblies: Vec::new(),
            ofx_dual_density: Vec::new(),
            ofx_assemblies: Vec::new(),
            recovered_kfock_hadamard: (0..nspin).map(|_| Array2::zeros((nao, nao))).collect(),
        });
    }

    let source_input = DenseFockInput {
        structure,
        basis,
        overlap,
        density,
        nspin,
        charge_shell_charges: None,
    };
    let same_center_scale = gxtb_same_center_mfx_scale_for_input(source_input, term_weights);

    {
        for spin in 0..nspin {
            let mut mfx =
                mfx_fock_matrix_eq153_assembly(overlap.view(), density[spin].view(), gamma)?;
            gxtb_apply_same_center_mfx_scale(structure, basis, &mut mfx.fock, same_center_scale)?;
            let dual_density = ofx_dual_density(overlap.view(), density[spin].view())?;
            let ofx =
                ofx_fock_matrix_eq159_assembly(basis, overlap.view(), dual_density.view(), lambda)?;

            let mut kao = mfx.fock.mapv(|value| term_weights.mfx * value);
            kao += &ofx.fock.mapv(|value| term_weights.ofx * value);

            mfx_assemblies.push(mfx);
            ofx_dual_density_sources.push(dual_density);
            ofx_assemblies.push(ofx);
            recovered_kfock_hadamard.push(Array2::zeros((nao, nao)));
            kao_exchange.push(kao);
        }
    }

    Ok(GxtbExchangeSourceGeneratorOutput {
        vsh_exchange: Array2::zeros((basis.nsh, nspin)),
        kao_exchange,
        mfx_assemblies,
        ofx_dual_density: ofx_dual_density_sources,
        ofx_assemblies,
        recovered_kfock_hadamard,
    })
}

/// Apply recovered exchange sources to AO Fock matrices.
///
/// This mirrors the binary output-boundary semantics: the shell scalar source
/// contributes through the usual potential path with a minus sign, while the
/// dense AO cache is added directly.
pub fn gxtb_apply_exchange_sources_to_fock(
    basis: &BasisSet,
    overlap: &Array2<Real>,
    sources: &GxtbExchangeSourceGeneratorOutput,
    fock: &mut [Array2<Real>],
    nspin: usize,
) -> Result<()> {
    let nao = basis.nao();
    if nspin > fock.len() || nspin > sources.kao_exchange.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange source application requested {nspin} spin channels but has {} Fock and {} K_AO channels",
            fock.len(),
            sources.kao_exchange.len()
        )));
    }
    if overlap.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange source application overlap shape {:?} does not match ({nao},{nao})",
            overlap.dim()
        )));
    }
    if sources.vsh_exchange.dim() != (basis.nsh, nspin) {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange source application vsh shape {:?} does not match ({},{nspin})",
            sources.vsh_exchange.dim(),
            basis.nsh
        )));
    }

    for spin in 0..nspin {
        if fock[spin].dim() != (nao, nao) || sources.kao_exchange[spin].dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB exchange source application channel {spin} needs Fock/K_AO shape ({nao},{nao}), got {:?} and {:?}",
                fock[spin].dim(),
                sources.kao_exchange[spin].dim()
            )));
        }
        fock[spin] += &sources.kao_exchange[spin];
        for mu in 0..nao {
            let sh_mu = basis.ao2sh[mu];
            for nu in 0..nao {
                let sh_nu = basis.ao2sh[nu];
                fock[spin][[mu, nu]] -= 0.5
                    * overlap[[mu, nu]]
                    * (sources.vsh_exchange[[sh_mu, spin]] + sources.vsh_exchange[[sh_nu, spin]]);
            }
        }
    }
    Ok(())
}

/// Apply charge/magnetization exchange sources to physical alpha/beta Fock
/// matrices.
///
/// The released source boundary stores scalar columns as charge and
/// magnetization. Dense KFOCK matrices are already spin-resolved. Restricted
/// execution therefore uses the charge column directly; unrestricted
/// execution converts the scalar columns by full sum/difference before AO
/// lowering.
pub fn gxtb_apply_exchange_sources_to_spin_fock(
    basis: &BasisSet,
    overlap: &Array2<Real>,
    sources: &GxtbExchangeSourceGeneratorOutput,
    fock: &mut [Array2<Real>],
    nspin: usize,
) -> Result<()> {
    if !(1..=2).contains(&nspin) {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange spin-Fock application needs one or two channels, got {nspin}"
        )));
    }
    let mut converted = sources.clone();
    if nspin == 2 {
        if converted.vsh_exchange.ncols() < 2 {
            return Err(Error::InvalidInput(format!(
                "g-xTB exchange spin-Fock conversion needs charge/magnetization columns, got {:?}",
                converted.vsh_exchange.dim()
            )));
        }
        for shell in 0..basis.nsh {
            let charge = sources.vsh_exchange[[shell, 0]];
            let magnetization = sources.vsh_exchange[[shell, 1]];
            converted.vsh_exchange[[shell, 0]] = charge + magnetization;
            converted.vsh_exchange[[shell, 1]] = charge - magnetization;
        }
    }
    gxtb_apply_exchange_sources_to_fock(basis, overlap, &converted, fock, nspin)
}

fn add_mfx_ofx_gradient_sigma_for_input(
    mfx: &GxtbMfxDenseFock,
    ofx: &GxtbOfxDenseFock,
    input: DenseFockInput<'_>,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
    mfx_scale: Real,
    ofx_scale: Real,
) -> Result<()> {
    if mfx_scale == 0.0 && ofx_scale == 0.0 {
        return Ok(());
    }

    let nat = input.structure.natoms;
    let nao = input.basis.nao();
    if gradient.dim() != (nat, 3) {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX/OFX gradient target has shape {:?}, expected ({nat},3)",
            gradient.dim()
        )));
    }
    if sigma.dim() != (3, 3) {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX/OFX sigma target has shape {:?}, expected (3,3)",
            sigma.dim()
        )));
    }
    if input.structure.periodic != PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "g-xTB MFX/OFX analytical gradients are currently recovered for finite molecules only"
                .to_string(),
        ));
    }
    if input.basis.nsh_at.len() != nat || input.basis.ish_at.len() != nat {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX/OFX structure/basis atom count mismatch: {} atoms, {} shell-count entries, {} shell-offset entries",
            nat,
            input.basis.nsh_at.len(),
            input.basis.ish_at.len()
        )));
    }
    if input.overlap.dim() != (nao, nao)
        || mfx.gamma.dim() != (nao, nao)
        || ofx.lambda().dim() != (nao, nao)
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX/OFX gradient needs overlap/gamma/lambda shapes ({nao},{nao}), got {:?}, {:?}, {:?}",
            input.overlap.dim(),
            mfx.gamma.dim(),
            ofx.lambda().dim()
        )));
    }
    if input.nspin > input.density.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX/OFX gradient requested {} spin channels but only {} density matrices are available",
            input.nspin,
            input.density.len()
        )));
    }
    for spin in 0..input.nspin {
        if input.density[spin].dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX/OFX gradient density channel {spin} has shape {:?}, expected ({nao},{nao})",
                input.density[spin].dim()
            )));
        }
    }

    let gradient_parameters = if mfx_scale == 0.0 {
        GxtbMfxKernelParameters::gxtb_2025_defaults()
    } else {
        mfx.gradient_parameters.ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB MFX gradient needs the table-backed SI Eq. 149 kernel parameters"
                    .to_string(),
            )
        })?
    };
    let reference_distances = if mfx_scale == 0.0 {
        Array2::zeros((nat, nat))
    } else {
        gxtb_mfx_reference_distances_from_tables(input.structure)?
    };

    let mut shell_hubbard = vec![0.0; input.basis.nsh];
    let mut average_exponent = vec![0.0; input.basis.nsh];
    if mfx_scale != 0.0 {
        for ish in 0..input.basis.nsh {
            let iat = input.basis.sh2at[ish];
            let local_shell = ish - input.basis.ish_at[iat];
            let atomic_number = input.structure.elements[iat].atomic_number() as usize;
            shell_hubbard[ish] = gxtb_mfx_shell_hardness(atomic_number, local_shell).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing g-xTB MFX shell hardness for Z={atomic_number}, local shell {local_shell}"
                ))
            })?;
            average_exponent[ish] =
                gxtb_mfx_average_exponent(atomic_number, local_shell).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "missing g-xTB MFX averaging exponent for Z={atomic_number}, local shell {local_shell}"
                    ))
                })?;
        }
    }

    let zero_lambda_derivative = Array2::zeros((nao, nao));

    for iat in 0..nat {
        for jat in 0..iat {
            let vector = [
                input.structure.positions[iat][0] - input.structure.positions[jat][0],
                input.structure.positions[iat][1] - input.structure.positions[jat][1],
                input.structure.positions[iat][2] - input.structure.positions[jat][2],
            ];
            let r2 = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
            if r2 <= 1.0e-24 {
                continue;
            }
            let distance = r2.sqrt();
            let mut pair_derivative = [0.0; 3];

            for direction in 0..3 {
                let overlap_derivative = fixed_basis_overlap_derivative_pair_matrix(
                    input.basis,
                    iat,
                    jat,
                    r2,
                    &vector,
                    direction,
                )?;
                let gamma_derivative = if mfx_scale == 0.0 {
                    Array2::zeros((nao, nao))
                } else {
                    mfx_gamma_derivative_pair_matrix(
                        input.basis,
                        iat,
                        jat,
                        distance,
                        &vector,
                        direction,
                        reference_distances[[iat, jat]],
                        &shell_hubbard,
                        &average_exponent,
                        gradient_parameters,
                    )?
                };

                let mut directional_derivative = 0.0;
                for spin in 0..input.nspin {
                    let density = input.density[spin].view();

                    if mfx_scale != 0.0 {
                        let mfx_derivative = mfx_fock_matrix_eq153_coordinate_derivative(
                            input.overlap.view(),
                            density,
                            mfx.gamma.view(),
                            overlap_derivative.view(),
                            gamma_derivative.view(),
                        )?;
                        directional_derivative += mfx_scale
                            * mfx_energy_from_fock(mfx_derivative.fock_derivative.view(), density)?;
                    }

                    if ofx_scale != 0.0 {
                        let dual_density = ofx_dual_density(input.overlap.view(), density)?;
                        let dual_derivative =
                            ofx_dual_density_derivative(density, overlap_derivative.view())?;
                        directional_derivative += ofx_scale
                            * ofx_energy_eq155_directional_derivative(
                                input.basis,
                                dual_density.view(),
                                dual_derivative.view(),
                                ofx.lambda(),
                                zero_lambda_derivative.view(),
                            )?;
                    }
                }

                pair_derivative[direction] = directional_derivative;
                gradient[[iat, direction]] += directional_derivative;
                gradient[[jat, direction]] -= directional_derivative;
            }

            for alpha in 0..3 {
                for beta in 0..3 {
                    sigma[[alpha, beta]] += 0.5
                        * (vector[alpha] * pair_derivative[beta]
                            + pair_derivative[alpha] * vector[beta]);
                }
            }
        }
    }

    Ok(())
}

fn recovered_kfock_product_source_directional_derivative_from_parameter_tables(
    basis: &BasisSet,
    source_family: &GxtbKfockGeneralSourceProducerSourceFamily,
    source_family_derivative: &GxtbKfockGeneralSourceProducerSourceFamily,
    parameter_table: &GxtbParameterTable,
    parameter_table_derivative: &GxtbParameterTable,
) -> Result<Array2<Real>> {
    let expected = (basis.nsh, basis.nsh);
    if parameter_table.dim() != expected || parameter_table_derivative.dim() != expected {
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock product-source derivative needs parameter tables {:?}, got {:?} and {:?}",
            expected,
            parameter_table.dim(),
            parameter_table_derivative.dim()
        )));
    }
    if source_family.density_overlap_product.dim() != (basis.nao, basis.nao)
        || source_family_derivative.density_overlap_product.dim() != (basis.nao, basis.nao)
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock product-source derivative needs AO source matrices ({},{}), got {:?} and {:?}",
            basis.nao,
            basis.nao,
            source_family.density_overlap_product.dim(),
            source_family_derivative.density_overlap_product.dim()
        )));
    }

    let mut derivative = Array2::<Real>::zeros((basis.nao, basis.nao));
    for col_shell in 0..basis.nsh {
        let col_start = basis.iao_sh[col_shell];
        let col_end = col_start + basis.nao_sh[col_shell];
        for row_shell in 0..basis.nsh {
            let row_start = basis.iao_sh[row_shell];
            let row_end = row_start + basis.nao_sh[row_shell];

            let c_ps = parameter_table.density_overlap_product[[row_shell, col_shell]];
            let c_sps =
                parameter_table.half_overlap_density_overlap_product[[row_shell, col_shell]];
            let c_p = parameter_table.density[[row_shell, col_shell]];
            let dc_ps = parameter_table_derivative.density_overlap_product[[row_shell, col_shell]];
            let dc_sps = parameter_table_derivative.half_overlap_density_overlap_product
                [[row_shell, col_shell]];
            let dc_p = parameter_table_derivative.density[[row_shell, col_shell]];

            for coeff in [c_ps, c_sps, c_p, dc_ps, dc_sps, dc_p] {
                if !coeff.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB recovered get_kfock product-source derivative coefficient ({row_shell},{col_shell}) is invalid: {coeff}"
                    )));
                }
            }

            for mu in row_start..row_end {
                for nu in col_start..col_end {
                    derivative[[mu, nu]] = dc_ps * source_family.density_overlap_product[[mu, nu]]
                        + c_ps * source_family_derivative.density_overlap_product[[mu, nu]]
                        + dc_sps * source_family.half_overlap_density_overlap_product[[mu, nu]]
                        + c_sps
                            * source_family_derivative.half_overlap_density_overlap_product
                                [[mu, nu]]
                        + dc_p * source_family.density[[mu, nu]]
                        + c_p * source_family_derivative.density[[mu, nu]];
                }
            }
        }
    }

    Ok(derivative)
}

fn active_atom_ao_range(basis: &BasisSet, atom: usize) -> Result<(usize, usize)> {
    if atom >= basis.nsh_at.len() || basis.nsh_at[atom] == 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB active derivative atom {atom} has no basis shells"
        )));
    }
    let first_shell = basis.ish_at[atom];
    let last_shell = first_shell + basis.nsh_at[atom] - 1;
    let start = basis.iao_sh[first_shell];
    let end = basis.iao_sh[last_shell] + basis.nao_sh[last_shell];
    Ok((start, end))
}

/// Multiply a geometric source from the left while using its exact atomic
/// support: outside the active atom's AO rows, only active-atom columns can be
/// nonzero. This is the block form of the same dense product.
fn active_atom_source_left_dot(
    source: ArrayView2<'_, Real>,
    rhs: ArrayView2<'_, Real>,
    active_ao_range: Option<(usize, usize)>,
) -> Result<Array2<Real>> {
    if source.nrows() != source.ncols() || source.ncols() != rhs.nrows() {
        return Err(Error::InvalidInput(format!(
            "g-xTB active-source left product shape mismatch: {:?} dot {:?}",
            source.dim(),
            rhs.dim()
        )));
    }
    let Some((start, end)) = active_ao_range else {
        return Ok(source.dot(&rhs));
    };
    let n = source.nrows();
    if start >= end || end > n {
        return Err(Error::InvalidInput(format!(
            "g-xTB active-source AO range {start}..{end} is invalid for {n} AOs"
        )));
    }
    let mut product = Array2::<Real>::zeros((n, rhs.ncols()));
    product
        .slice_mut(s![start..end, ..])
        .assign(&source.slice(s![start..end, ..]).dot(&rhs));
    if start != 0 {
        product.slice_mut(s![..start, ..]).assign(
            &source
                .slice(s![..start, start..end])
                .dot(&rhs.slice(s![start..end, ..])),
        );
    }
    if end != n {
        product.slice_mut(s![end.., ..]).assign(
            &source
                .slice(s![end.., start..end])
                .dot(&rhs.slice(s![start..end, ..])),
        );
    }
    Ok(product)
}

/// Right-product counterpart of `active_atom_source_left_dot`.
fn active_atom_source_right_dot(
    lhs: ArrayView2<'_, Real>,
    source: ArrayView2<'_, Real>,
    active_ao_range: Option<(usize, usize)>,
) -> Result<Array2<Real>> {
    if source.nrows() != source.ncols() || lhs.ncols() != source.nrows() {
        return Err(Error::InvalidInput(format!(
            "g-xTB active-source right product shape mismatch: {:?} dot {:?}",
            lhs.dim(),
            source.dim()
        )));
    }
    let Some((start, end)) = active_ao_range else {
        return Ok(lhs.dot(&source));
    };
    let n = source.nrows();
    if start >= end || end > n {
        return Err(Error::InvalidInput(format!(
            "g-xTB active-source AO range {start}..{end} is invalid for {n} AOs"
        )));
    }
    let mut product = Array2::<Real>::zeros((lhs.nrows(), n));
    product
        .slice_mut(s![.., start..end])
        .assign(&lhs.dot(&source.slice(s![.., start..end])));
    if start != 0 {
        product.slice_mut(s![.., ..start]).assign(
            &lhs.slice(s![.., start..end])
                .dot(&source.slice(s![start..end, ..start])),
        );
    }
    if end != n {
        product.slice_mut(s![.., end..]).assign(
            &lhs.slice(s![.., start..end])
                .dot(&source.slice(s![start..end, end..])),
        );
    }
    Ok(product)
}

fn recovered_kfock_source_stage_overlap_derivative(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    density_overlap: ArrayView2<'_, Real>,
    density_overlap_derivative: Array2<Real>,
    overlap_derivative: ArrayView2<'_, Real>,
    onecenter_shell_tensor: ArrayView3<'_, Real>,
    one_based_column: usize,
) -> Result<GxtbKfockRecoveredSourceStage> {
    let density_overlap_product_derivative =
        &(&density_overlap_derivative * &overlap) + &(&density_overlap * &overlap_derivative);

    let onsite_fx_inputs = GxtbKfockOnsiteFxInputVectors {
        density_column_source: Array1::zeros(basis.nao),
        density_overlap_diagonal_source: gxtb_get_kfock_density_overlap_diagonal_source(
            density_overlap_derivative.view(),
        )?,
        product_row_sum_source: gxtb_get_kfock_product_row_sum_source(
            density_overlap_product_derivative.view(),
        )?,
    };
    let onsite_fx_vectors = gxtb_kfock_onsite_fx_vectors_from_inputs_onecenter_all_atoms(
        &onsite_fx_inputs,
        basis,
        onecenter_shell_tensor,
    )?;

    Ok(GxtbKfockRecoveredSourceStage {
        source_column_count: density.ncols(),
        one_based_column,
        density_overlap_after_line1468: density_overlap_derivative,
        density_overlap_product: density_overlap_product_derivative,
        onsite_fx_inputs,
        onsite_fx_vectors,
    })
}

fn gxtb_kfock_general_source_family_overlap_derivative(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    overlap_derivative: ArrayView2<'_, Real>,
) -> Result<GxtbKfockGeneralSourceProducerSourceFamily> {
    validate_ofx_matrix_inputs(
        basis,
        "g-xTB recovered get_kfock source-family derivative",
        density,
        overlap,
    )?;
    if overlap_derivative.dim() != (basis.nao, basis.nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock source-family derivative needs dS shape ({},{}), got {:?}",
            basis.nao,
            basis.nao,
            overlap_derivative.dim()
        )));
    }

    let density_overlap_product = density.dot(&overlap_derivative);
    let overlap_density_product = overlap.dot(&density);
    let overlap_density_product_derivative = overlap_derivative.dot(&density);
    let half_overlap_density_overlap_product = (&overlap_density_product_derivative.dot(&overlap)
        + &overlap_density_product.dot(&overlap_derivative))
        * 0.5;

    Ok(GxtbKfockGeneralSourceProducerSourceFamily {
        density_overlap_product,
        half_overlap_density_overlap_product,
        density: Array2::<Real>::zeros((basis.nao, basis.nao)),
    })
}

fn zero_gxtb_parameter_table(basis: &BasisSet) -> GxtbParameterTable {
    GxtbParameterTable {
        density_overlap_product: Array2::<Real>::zeros((basis.nsh, basis.nsh)),
        half_overlap_density_overlap_product: Array2::<Real>::zeros((basis.nsh, basis.nsh)),
        density: Array2::<Real>::zeros((basis.nsh, basis.nsh)),
        max_abs_fit_residual: 0.0,
        max_abs_fit_residual_row: 0,
        max_abs_fit_residual_col: 0,
    }
}

fn gxtb_kfock_charge_shell_overlap_directional_derivative(
    input: DenseFockInput<'_>,
    overlap_derivative: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    let nao = input.basis.nao();
    if overlap_derivative.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB live-qsh overlap derivative needs dS shape ({nao},{nao}), got {:?}",
            overlap_derivative.dim()
        )));
    }
    if input.density.len() < input.nspin {
        return Err(Error::InvalidInput(format!(
            "g-xTB live-qsh overlap derivative needs {} density channels, got {}",
            input.nspin,
            input.density.len()
        )));
    }

    let mut derivative = Array1::<Real>::zeros(input.basis.nsh);
    for ao in 0..nao {
        let shell = input.basis.ao2sh[ao];
        for nu in 0..nao {
            let charge_density = input
                .density
                .iter()
                .take(input.nspin)
                .map(|density| density[[ao, nu]])
                .sum::<Real>();
            derivative[shell] -= charge_density * overlap_derivative[[nu, ao]];
        }
    }
    Ok(derivative)
}

fn gxtb_get_gons_live_cache_directional_derivatives_from_fields(
    basis: &BasisSet,
    fields: &GxtbGetGonsReleasedCacheFields,
    shell_charge_derivative: ArrayView1<'_, Real>,
) -> Result<(Array3<Real>, Array2<Real>)> {
    #[cfg(test)]
    note_gxtb_kfock_live_cache_directional_build();
    if shell_charge_derivative.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_gons live derivative needs {} shell-charge derivatives, got {}",
            basis.nsh,
            shell_charge_derivative.len()
        )));
    }
    let (max_local, _, nat) = fields.cache_1a0_charge_scaled_lambda.dim();
    let mut cache_1a0_derivative = Array3::<Real>::zeros((max_local, max_local, nat));
    let mut cache_290_derivative = Array2::<Real>::zeros((max_local, nat));

    for atom in 0..nat {
        let shell_start = basis.ish_at[atom];
        let shell_end = shell_start + basis.nsh_at[atom];
        for local_target in 0..basis.nsh_at[atom] {
            for local_source in 0..basis.nsh_at[atom] {
                let mut value = 0.0;
                for shell in shell_start..shell_end {
                    value += fields.cache_218_charge_derivative
                        [[local_target, local_source, shell]]
                        * shell_charge_derivative[shell];
                }
                cache_1a0_derivative[[local_target, local_source, atom]] = value;
            }
            let mut rotational = 0.0;
            for shell in shell_start..shell_end {
                rotational += fields.cache_2f0_rotational_same_shell_charge_derivative
                    [[local_target, shell]]
                    * shell_charge_derivative[shell];
            }
            cache_290_derivative[[local_target, atom]] = rotational;
        }
    }

    Ok((cache_1a0_derivative, cache_290_derivative))
}

struct GxtbKfockLiveCacheDirectionalDerivatives {
    cache_1a0: Array3<Real>,
    rotational_shell_scales: Array1<Real>,
}

fn prepare_gxtb_kfock_live_cache_directional_derivatives(
    basis: &BasisSet,
    fields: &GxtbGetGonsReleasedCacheFields,
    shell_charge_derivative: ArrayView1<'_, Real>,
) -> Result<GxtbKfockLiveCacheDirectionalDerivatives> {
    let (cache_1a0, cache_290) = gxtb_get_gons_live_cache_directional_derivatives_from_fields(
        basis,
        fields,
        shell_charge_derivative,
    )?;
    let rotational_shell_scales = gxtb_get_gons_cache290_shell_scales(basis, cache_290.view())?;
    Ok(GxtbKfockLiveCacheDirectionalDerivatives {
        cache_1a0,
        rotational_shell_scales,
    })
}

fn gxtb_kfock_invariant_product_source_directional_derivative(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    density_derivative: Option<ArrayView2<'_, Real>>,
    parameter_table: &GxtbParameterTable,
    parameter_table_derivative: &GxtbParameterTable,
    fields: &GxtbGetGonsReleasedCacheFields,
    rotational_shell_scales: ArrayView1<'_, Real>,
    cache_derivatives: Option<&GxtbKfockLiveCacheDirectionalDerivatives>,
) -> Result<Array2<Real>> {
    let mut derivative = Array2::<Real>::zeros((basis.nao, basis.nao));
    if let Some(density_derivative) = density_derivative {
        gxtb_shell_hadamard_add(
            &mut derivative,
            density_derivative,
            basis,
            parameter_table.density.view(),
            1.0,
        )?;
    }
    gxtb_shell_hadamard_add(
        &mut derivative,
        density,
        basis,
        parameter_table_derivative.density.view(),
        1.0,
    )?;
    if let Some(density_derivative) = density_derivative {
        gxtb_onsite_fx_onecenter_tensor_hadamard_add(
            &mut derivative,
            density_derivative,
            basis,
            fields.cache_1a0_charge_scaled_lambda.view(),
            0.5,
        )?;
        gxtb_onsite_ri_hadamard_add(
            &mut derivative,
            density_derivative,
            basis,
            rotational_shell_scales.as_slice().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB invariant derivative cache290 scales must be contiguous".to_string(),
                )
            })?,
            -2.0,
        )?;
    }
    if let Some(cache_derivatives) = cache_derivatives {
        gxtb_onsite_fx_onecenter_tensor_hadamard_add(
            &mut derivative,
            density,
            basis,
            cache_derivatives.cache_1a0.view(),
            0.5,
        )?;
        gxtb_onsite_ri_hadamard_add(
            &mut derivative,
            density,
            basis,
            cache_derivatives
                .rotational_shell_scales
                .as_slice()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB invariant derivative dcache290 scales must be contiguous"
                            .to_string(),
                    )
                })?,
            -2.0,
        )?;
    }
    Ok(derivative)
}

fn gxtb_kfock_cluster1_product_source_directional_derivative(
    basis: &BasisSet,
    overlap_density: ArrayView2<'_, Real>,
    density_overlap: ArrayView2<'_, Real>,
    overlap_density_derivative: ArrayView2<'_, Real>,
    density_overlap_derivative: ArrayView2<'_, Real>,
    atom_bond_order_damping_derivative: ArrayView2<'_, Real>,
    parameter_table: &GxtbParameterTable,
    parameter_table_derivative: &GxtbParameterTable,
    cluster1_scales: &GxtbKfockCluster1ScaleFields,
    fields: &GxtbGetGonsReleasedCacheFields,
    rotational_shell_scales: ArrayView1<'_, Real>,
    cache_derivatives: Option<&GxtbKfockLiveCacheDirectionalDerivatives>,
) -> Result<Array2<Real>> {
    let mut derivative = Array2::<Real>::zeros((basis.nao, basis.nao));

    gxtb_shell_hadamard_add(
        &mut derivative,
        overlap_density_derivative,
        basis,
        parameter_table.density.view(),
        1.0,
    )?;
    gxtb_shell_hadamard_add(
        &mut derivative,
        overlap_density.view(),
        basis,
        parameter_table_derivative.density.view(),
        1.0,
    )?;
    gxtb_atom_hadamard_add(
        &mut derivative,
        overlap_density_derivative,
        basis,
        cluster1_scales.atom_bond_order_damping_matrix.view(),
        -4.0,
    )?;
    gxtb_atom_hadamard_add(
        &mut derivative,
        overlap_density.view(),
        basis,
        atom_bond_order_damping_derivative,
        -4.0,
    )?;
    gxtb_onsite_fx_onecenter_tensor_hadamard_add(
        &mut derivative,
        density_overlap_derivative,
        basis,
        fields.cache_1a0_charge_scaled_lambda.view(),
        0.5,
    )?;
    gxtb_onsite_ri_hadamard_add(
        &mut derivative,
        overlap_density_derivative,
        basis,
        rotational_shell_scales.as_slice().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB cluster1 derivative cache290 scales must be contiguous".to_string(),
            )
        })?,
        -2.0,
    )?;
    if let Some(cache_derivatives) = cache_derivatives {
        gxtb_onsite_fx_onecenter_tensor_hadamard_add(
            &mut derivative,
            density_overlap,
            basis,
            cache_derivatives.cache_1a0.view(),
            0.5,
        )?;
        gxtb_onsite_ri_hadamard_add(
            &mut derivative,
            overlap_density,
            basis,
            cache_derivatives
                .rotational_shell_scales
                .as_slice()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB cluster1 derivative dcache290 scales must be contiguous".to_string(),
                    )
                })?,
            -2.0,
        )?;
    }
    Ok(derivative)
}

fn recovered_live_qsh_kfock_directional_fock_derivative(
    kfock: &GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
    density: ArrayView2<'_, Real>,
    overlap_derivative: ArrayView2<'_, Real>,
    gamma_derivative: ArrayView2<'_, Real>,
    atom_bond_order_damping_derivative: ArrayView2<'_, Real>,
    differentiate_live_shell_charges: bool,
    active_ao_range: Option<(usize, usize)>,
    prepared_replay: Option<&GxtbKfockDenseReplayForDensity>,
) -> Result<Array2<Real>> {
    #[cfg(test)]
    note_gxtb_kfock_directional_fock_replay();
    let shell_charges = kfock.live_shell_charges.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "g-xTB live-qsh KFOCK derivative requires accepted charge shell charges".to_string(),
        )
    })?;
    let owned_replay;
    let replay = if let Some(replay) = prepared_replay {
        replay
    } else {
        owned_replay = kfock.replay_for_density_with_nspin(
            input.structure,
            input.basis,
            input.overlap.view(),
            density,
            input.nspin,
        )?;
        &owned_replay
    };
    let owned_fields;
    let fields = if let Some(fields) = replay.live_cache_fields.as_ref() {
        fields
    } else {
        owned_fields = gxtb_get_gons_released_cache_fields_from_shell_charges(
            input.structure,
            input.basis,
            shell_charges.view(),
        )?;
        &owned_fields
    };
    let cache_derivatives = if differentiate_live_shell_charges {
        let shell_charge_derivative =
            gxtb_kfock_charge_shell_overlap_directional_derivative(input, overlap_derivative)?;
        Some(prepare_gxtb_kfock_live_cache_directional_derivatives(
            input.basis,
            fields,
            shell_charge_derivative.view(),
        )?)
    } else {
        None
    };
    let owned_rotational_shell_scales;
    let rotational_shell_scales = if let Some(scales) = replay.live_rotational_shell_scales.as_ref()
    {
        scales.view()
    } else {
        owned_rotational_shell_scales = gxtb_get_gons_cache290_shell_scales(
            input.basis,
            fields.cache_290_rotational_same_shell_scale.view(),
        )?;
        owned_rotational_shell_scales.view()
    };

    #[cfg(test)]
    note_gxtb_kfock_directional_parameter_table_build();
    let parameter_table_derivative =
        gxtb_kfock_parameter_table_from_ao_gamma(input.basis, gamma_derivative)?;
    let overlap_density_derivative =
        active_atom_source_left_dot(overlap_derivative, density, active_ao_range)?;
    let density_overlap_derivative =
        active_atom_source_right_dot(density, overlap_derivative, active_ao_range)?;

    let mut source_stage_derivative = recovered_kfock_source_stage_overlap_derivative(
        input.basis,
        density,
        input.overlap.view(),
        replay.source_stage.density_overlap_after_line1468.view(),
        density_overlap_derivative,
        overlap_derivative,
        fields.cache_1a0_charge_scaled_lambda.view(),
        replay.source_stage.one_based_column,
    )?;
    if let Some(cache_derivatives) = cache_derivatives.as_ref() {
        let tensor_source_vectors = gxtb_kfock_onsite_fx_vectors_from_inputs_onecenter_all_atoms(
            &replay.source_stage.onsite_fx_inputs,
            input.basis,
            cache_derivatives.cache_1a0.view(),
        )?;
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_density_column += &tensor_source_vectors.onsite_fx_density_column;
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal +=
            &tensor_source_vectors.onsite_fx_density_overlap_diagonal;
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_product_row_sum += &tensor_source_vectors.onsite_fx_product_row_sum;
    }

    let product_source_derivative = gxtb_kfock_invariant_product_source_directional_derivative(
        input.basis,
        density,
        None,
        &replay.parameter_table,
        &parameter_table_derivative,
        fields,
        rotational_shell_scales,
        cache_derivatives.as_ref(),
    )?;

    let overlap_density = replay
        .onsite_ri_bo_sources
        .source_families
        .cluster1_overlap_density
        .view();
    let cluster1_derivative = gxtb_kfock_cluster1_product_source_directional_derivative(
        input.basis,
        overlap_density,
        overlap_density.t(),
        overlap_density_derivative.view(),
        source_stage_derivative
            .density_overlap_after_line1468
            .view(),
        atom_bond_order_damping_derivative,
        &replay.parameter_table,
        &parameter_table_derivative,
        &replay.onsite_ri_bo_sources.cluster1_scale_fields,
        fields,
        rotational_shell_scales,
        cache_derivatives.as_ref(),
    )?;

    let cluster2_density = replay
        .onsite_ri_bo_sources
        .source_families
        .cluster2_overlap_density_overlap
        .view();
    let cluster2_density_derivative =
        (active_atom_source_left_dot(
            overlap_derivative,
            replay.source_stage.density_overlap_after_line1468.view(),
            active_ao_range,
        )? + active_atom_source_right_dot(overlap_density, overlap_derivative, active_ao_range)?)
            * 0.5;
    let cluster2_derivative = gxtb_kfock_invariant_product_source_directional_derivative(
        input.basis,
        cluster2_density,
        Some(cluster2_density_derivative.view()),
        &replay.parameter_table,
        &parameter_table_derivative,
        fields,
        rotational_shell_scales,
        cache_derivatives.as_ref(),
    )?;

    let source_accumulator = &replay.source_accumulator_before_final_overlap;

    let mut source_accumulator_derivative = cluster1_derivative;
    gxtb_get_kfock_apply_symmetric_source_line3211_daxpy_update(
        &mut source_accumulator_derivative,
        overlap_derivative,
        replay
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
    )?;
    gxtb_get_kfock_apply_symmetric_source_line3211_daxpy_update(
        &mut source_accumulator_derivative,
        input.overlap.view(),
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
    )?;
    source_accumulator_derivative += &((active_atom_source_left_dot(
        overlap_derivative,
        replay.dense_exchange_product_source.view(),
        active_ao_range,
    )? + active_atom_source_right_dot(
        input.overlap.view(),
        product_source_derivative.view(),
        active_ao_range,
    )?) * 0.5);

    let loop_entry_derivative = cluster2_derivative
        + source_accumulator_derivative.dot(input.overlap)
        + active_atom_source_right_dot(
            source_accumulator.view(),
            overlap_derivative,
            active_ao_range,
        )?;

    let scatter_indices = gxtb_kfock_default_ao_cache_scatter_indices(input.basis.nao)?;
    let first = gxtb_kfock_post3_cache_update_sym(
        loop_entry_derivative.view(),
        overlap_derivative,
        replay
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        &scatter_indices,
        gxtb_get_kfock_spin_scale(input.nspin)?,
    )?;
    let zero_entry = Array2::<Real>::zeros(loop_entry_derivative.dim());
    let zero_row_sum = Array1::<Real>::zeros(input.basis.nao);
    let second = gxtb_kfock_post3_cache_update_sym(
        zero_entry.view(),
        input.overlap.view(),
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        zero_row_sum.view(),
        &scatter_indices,
        gxtb_get_kfock_spin_scale(input.nspin)?,
    )?;
    Ok(first.final_cache + second.final_cache)
}

#[cfg(test)]
fn recovered_kfock_hadamard_directional_fock_derivative(
    kfock: &GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
    density: ArrayView2<'_, Real>,
    overlap_derivative: ArrayView2<'_, Real>,
    gamma_derivative: ArrayView2<'_, Real>,
    atom_bond_order_damping_derivative: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    recovered_kfock_hadamard_directional_fock_derivative_with_prepared_replay(
        kfock,
        input,
        density,
        overlap_derivative,
        gamma_derivative,
        atom_bond_order_damping_derivative,
        None,
    )
}

fn recovered_kfock_hadamard_directional_fock_derivative_with_prepared_replay(
    kfock: &GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
    density: ArrayView2<'_, Real>,
    overlap_derivative: ArrayView2<'_, Real>,
    gamma_derivative: ArrayView2<'_, Real>,
    atom_bond_order_damping_derivative: ArrayView2<'_, Real>,
    prepared_replay: Option<&GxtbKfockDenseReplayForDensity>,
) -> Result<Array2<Real>> {
    if kfock.live_shell_charges.is_some() {
        return recovered_live_qsh_kfock_directional_fock_derivative(
            kfock,
            input,
            density,
            overlap_derivative,
            gamma_derivative,
            atom_bond_order_damping_derivative,
            true,
            None,
            prepared_replay,
        );
    }
    let owned_replay;
    let replay = if let Some(replay) = prepared_replay {
        replay
    } else {
        owned_replay = kfock.replay_for_density_with_nspin(
            input.structure,
            input.basis,
            input.overlap.view(),
            density,
            input.nspin,
        )?;
        &owned_replay
    };
    let source_family_derivative = gxtb_kfock_general_source_family_overlap_derivative(
        input.basis,
        density,
        input.overlap.view(),
        overlap_derivative,
    )?;
    let dynamic_onecenter_shell_tensor = if kfock.onecenter_shell_tensor_source
        == GxtbKfockOnecenterShellTensorSource::Eq156DualDensityChargeSourceWindow
    {
        Some(
            gxtb_kfock_charge_scaled_onecenter_tensor_from_eq156_dual_density(
                input.structure,
                input.basis,
                input.overlap.view(),
                density,
            )?,
        )
    } else {
        None
    };
    let live_onecenter_shell_tensor = dynamic_onecenter_shell_tensor
        .as_ref()
        .map(|tensor| tensor.view())
        .unwrap_or_else(|| kfock.onecenter_shell_tensor.view());
    let density_overlap_derivative = density.dot(&overlap_derivative);
    let mut source_stage_derivative = recovered_kfock_source_stage_overlap_derivative(
        input.basis,
        density,
        input.overlap.view(),
        replay.source_stage.density_overlap_after_line1468.view(),
        density_overlap_derivative,
        overlap_derivative,
        live_onecenter_shell_tensor,
        replay.source_stage.one_based_column,
    )?;

    // The released Eq.156 owner rebuilds the one-center get_gons tensor from
    // the dual density for every density/overlap state.  Its overlap
    // differential is therefore an additional source-stage term:
    //
    //   d(Lambda x) = Lambda dx + dLambda x.
    //
    // `recovered_kfock_source_stage_overlap_derivative` supplies the first
    // term.  The block below supplies the second through the already recovered
    // Eq.156 source-window and Eq.155 get_gons derivatives.
    if kfock.onecenter_shell_tensor_source
        == GxtbKfockOnecenterShellTensorSource::Eq156DualDensityChargeSourceWindow
    {
        let source_window_derivative =
            gxtb_ofx_eq156_dual_density_charge_source_window_overlap_derivative(
                input.basis,
                input.overlap.view(),
                density,
                overlap_derivative,
            )?;
        let onecenter_tensor_derivative =
            gxtb_ofx_eq155_get_gons_onecenter_tensor_derivative_from_charge_source_window_derivative(
                input.structure,
                input.basis,
                source_window_derivative
                    .get_gons_shell_pair_charge_source_window_derivative
                    .view(),
            )?
            .eq155_charge_scaled_lambda_derivative;
        let tensor_source_vectors = gxtb_kfock_onsite_fx_vectors_from_inputs_onecenter_all_atoms(
            &replay.source_stage.onsite_fx_inputs,
            input.basis,
            onecenter_tensor_derivative.view(),
        )?;
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_density_column += &tensor_source_vectors.onsite_fx_density_column;
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal +=
            &tensor_source_vectors.onsite_fx_density_overlap_diagonal;
        source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_product_row_sum += &tensor_source_vectors.onsite_fx_product_row_sum;
    }

    let parameter_table = if let Some(parameter_table) = kfock.parameter_table() {
        parameter_table.clone()
    } else {
        gxtb_kfock_default_parameter_table(input.structure, input.basis)?
    };
    let parameter_table_derivative = if kfock.parameter_table().is_some() {
        gxtb_kfock_parameter_table_from_ao_gamma(input.basis, gamma_derivative)?
    } else {
        zero_gxtb_parameter_table(input.basis)
    };

    let product_source_derivative =
        recovered_kfock_product_source_directional_derivative_from_parameter_tables(
            input.basis,
            &replay.source_producer_source_family,
            &source_family_derivative,
            &parameter_table,
            &parameter_table_derivative,
        )?;

    let left = overlap_derivative
        .dot(&replay.dense_exchange_product_source)
        .dot(input.overlap);
    let middle = input
        .overlap
        .dot(&product_source_derivative)
        .dot(input.overlap);
    let right = input
        .overlap
        .dot(&replay.dense_exchange_product_source)
        .dot(&overlap_derivative);
    let mut derivative = left + middle + right;

    for row in 0..input.basis.nao {
        let scale = replay
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal[row];
        let scale_derivative = source_stage_derivative
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal[row];
        if !scale.is_finite() || !scale_derivative.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock late row scale derivative at row {row} is invalid: scale={scale}, dscale={scale_derivative}"
            )));
        }
        for col in 0..input.basis.nao {
            derivative[[row, col]] += 0.5
                * (scale_derivative * input.overlap[[row, col]]
                    + scale * overlap_derivative[[row, col]]);
        }
    }

    let scatter_indices = gxtb_kfock_default_ao_cache_scatter_indices(input.basis.nao)?;
    {
        let target_len = derivative.len();
        let target_slice = derivative.as_slice_memory_order_mut().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB recovered get_kfock derivative target must be contiguous".to_string(),
            )
        })?;
        let scatter_target =
            ArrayViewMut1::from_shape((target_len,), target_slice).map_err(|err| {
                Error::InvalidInput(format!(
                    "g-xTB recovered get_kfock derivative scatter target view failed: {err}"
                ))
            })?;
        gxtb_get_kfock_apply_recovered_quarter_scatter_add(
            scatter_target,
            source_stage_derivative
                .onsite_fx_vectors
                .onsite_fx_product_row_sum
                .view(),
            &scatter_indices,
        )?;
    }

    gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(
        derivative.view_mut(),
        gxtb_get_kfock_spin_scale(input.nspin)?,
    )?;
    Ok(derivative)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GxtbKfockDerivativeChannel {
    All,
    ExplicitMullikenBocorr,
    OverlapHandoff,
}

/// Build the matrix-valued AO destination returned by released `get_kgrad`.
///
/// Dynamic captures at the three x86 DSYMM calls prove the following ordered
/// contract for each spin density `P`: the first call forms `S*P`; the two
/// derivative calls retain their existing Hadamard/DAXPY destinations with
/// `beta=1`; and the caller receives `spin_scale/4 * (C + C^T)`. The normal
/// driver preserves this matrix when `get_wdensity` performs its orbital
/// DGEMM with `beta=1`, so H0 consumes the complete exchange handoff.
fn recovered_kfock_dense_replays_for_input(
    kfock: &GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
) -> Result<Vec<GxtbKfockDenseReplayForDensity>> {
    input
        .density
        .iter()
        .take(input.nspin)
        .map(|density| {
            kfock.replay_for_density_with_nspin(
                input.structure,
                input.basis,
                input.overlap.view(),
                density.view(),
                input.nspin,
            )
        })
        .collect()
}

/// Minimal final-gradient state for one released KFOCK density channel.
///
/// The inspectable replay retains every captured intermediate, including the
/// final Fock cache.  The reverse gradient consumes only the canonical
/// `P*S`, `S*P`, `0.5*S*P*S`, cluster-1, and cluster-3 sources plus two
/// onsite column scales.  Keeping exactly those objects avoids replaying the
/// forward final-cache lowering solely to differentiate its scalar result.
/// This is an algebraic projection of the retained replay, not a separate
/// theory path; runtime equality is pinned against that replay by
/// `finite_runtime_exchange_split_matches_required_diagnostic_destinations`.
#[derive(Debug)]
struct GxtbKfockCompactGradientReplay {
    exact_blocks: Arc<GxtbExactAoBlocks>,
    density_overlap: Array2<Real>,
    overlap_density_owned: Option<Array2<Real>>,
    half_overlap_density_overlap: Array2<Real>,
    cluster1_hadamard_source: Array2<Real>,
    cluster3_hadamard_source: Array2<Real>,
    onsite_fx_density_column: Array1<Real>,
    onsite_fx_density_overlap_diagonal: Array1<Real>,
}

impl GxtbKfockCompactGradientReplay {
    fn overlap_density(&self) -> ArrayView2<'_, Real> {
        self.overlap_density_owned
            .as_ref()
            .map_or_else(|| self.density_overlap.t(), |matrix| matrix.view())
    }
}

fn recovered_kfock_compact_gradient_replays_for_input(
    kfock: &mut GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
) -> Result<Vec<GxtbKfockCompactGradientReplay>> {
    let exact_support = input
        .density
        .iter()
        .take(input.nspin)
        .map(|density| kfock.exact_blocks_for_density(density.view(), input.overlap.view()))
        .collect::<Result<Vec<_>>>()?;
    let parameter_table = kfock.parameter_table.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "compact KFOCK gradient replay is missing the prepared parameter table".to_string(),
        )
    })?;
    let live_cache_fields = kfock.live_cache_fields.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "compact KFOCK gradient replay is missing accepted get_gons fields".to_string(),
        )
    })?;
    let rotational_shell_scales = kfock.live_rotational_shell_scales.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "compact KFOCK gradient replay is missing rotational shell scales".to_string(),
        )
    })?;
    let cluster1_scale_fields = kfock.cluster1_scale_fields.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "compact KFOCK gradient replay is missing cluster-1 scale fields".to_string(),
        )
    })?;
    let nao = input.basis.nao();
    let mut replays = Vec::with_capacity(input.nspin);
    for (density, exact_blocks) in input
        .density
        .iter()
        .take(input.nspin)
        .zip(exact_support.into_iter())
    {
        let reuse_symmetric_reverse = exact_blocks
            .can_reuse_symmetric_reverse_product(density.view(), input.overlap.view())?;
        let density_overlap = exact_blocks.product(density.view(), input.overlap.view())?;
        let overlap_density_owned = if reuse_symmetric_reverse {
            None
        } else {
            Some(exact_blocks.product(input.overlap.view(), density.view())?)
        };
        let overlap_density = overlap_density_owned
            .as_ref()
            .map_or_else(|| density_overlap.t(), |matrix| matrix.view());
        let half_overlap_density_overlap = if reuse_symmetric_reverse {
            exact_blocks.symmetric_product(overlap_density, input.overlap.view())?
        } else {
            exact_blocks.product(overlap_density, input.overlap.view())?
        } * 0.5;

        let density_diagonal_source =
            gxtb_get_kfock_density_overlap_diagonal_source(density.view())?;
        let density_overlap_diagonal_source =
            gxtb_get_kfock_density_overlap_diagonal_source(density_overlap.view())?;
        let mut onsite_fx_density_column = Array1::<Real>::zeros(nao);
        let mut onsite_fx_density_overlap_diagonal = Array1::<Real>::zeros(nao);
        gxtb_onsite_fx_onecenter_shell_tensor_symv(
            onsite_fx_density_column
                .as_slice_mut()
                .expect("owned KFOCK gradient vector is contiguous"),
            density_diagonal_source
                .as_slice()
                .expect("owned KFOCK gradient source is contiguous"),
            input.basis,
            live_cache_fields.cache_1a0_charge_scaled_lambda.view(),
        )?;
        gxtb_onsite_fx_onecenter_shell_tensor_symv(
            onsite_fx_density_overlap_diagonal
                .as_slice_mut()
                .expect("owned KFOCK gradient vector is contiguous"),
            density_overlap_diagonal_source
                .as_slice()
                .expect("owned KFOCK gradient source is contiguous"),
            input.basis,
            live_cache_fields.cache_1a0_charge_scaled_lambda.view(),
        )?;

        let cluster1_hadamard_source =
            gxtb_kfock_cluster1_product_source_from_prepared_fields_in_blocks(
                input.basis,
                overlap_density.view(),
                density_overlap.view(),
                parameter_table,
                cluster1_scale_fields,
                live_cache_fields,
                rotational_shell_scales.view(),
                input.structure.periodic,
                &exact_blocks,
            )?;
        let cluster3_hadamard_source = if input.structure.periodic == PeriodicBoundary::None {
            gxtb_kfock_invariant_product_source_from_prepared_fields_in_blocks(
                input.basis,
                density.view(),
                parameter_table,
                live_cache_fields,
                rotational_shell_scales.view(),
                &exact_blocks,
            )?
        } else {
            gxtb_kfock_local_product_source_from_prepared_fields(
                input.basis,
                density.view(),
                live_cache_fields,
                rotational_shell_scales.view(),
            )?
        };
        replays.push(GxtbKfockCompactGradientReplay {
            exact_blocks,
            density_overlap,
            overlap_density_owned,
            half_overlap_density_overlap,
            cluster1_hadamard_source,
            cluster3_hadamard_source,
            onsite_fx_density_column,
            onsite_fx_density_overlap_diagonal,
        });
    }
    Ok(replays)
}

fn recovered_kfock_overlap_handoff_adjoint_for_compact_input(
    input: DenseFockInput<'_>,
    scale: Real,
    prepared_replays: &[GxtbKfockCompactGradientReplay],
) -> Result<Array2<Real>> {
    let nao = input.basis.nao();
    let mut adjoint = Array2::<Real>::zeros((nao, nao));
    if scale == 0.0 {
        return Ok(adjoint);
    }
    let spin_scale = gxtb_get_kfock_spin_scale(input.nspin)?;
    for (spin, density) in input.density.iter().take(input.nspin).enumerate() {
        let replay = prepared_replays.get(spin).ok_or_else(|| {
            Error::InvalidInput(format!(
                "compact KFOCK gradient replay count {} is smaller than nspin {}",
                prepared_replays.len(),
                input.nspin
            ))
        })?;
        let mut first_dsymm_destination = replay.cluster1_hadamard_source.clone();
        first_dsymm_destination += &replay
            .exact_blocks
            .product(input.overlap.view(), replay.cluster3_hadamard_source.view())?;

        let mut daxpy_seed = Array2::<Real>::zeros((nao, nao));
        replay.exact_blocks.scaled_column_daxpy(
            &mut daxpy_seed,
            density.view(),
            replay.onsite_fx_density_overlap_diagonal.view(),
            0.5,
        )?;
        replay.exact_blocks.scaled_column_daxpy(
            &mut daxpy_seed,
            replay.density_overlap.view(),
            replay.onsite_fx_density_column.view(),
            0.5,
        )?;
        let second_dsymm_destination = daxpy_seed
            + replay
                .exact_blocks
                .product(density.view(), first_dsymm_destination.view())?;
        adjoint += &((&second_dsymm_destination + &second_dsymm_destination.t())
            * (0.25 * spin_scale * scale));
    }
    Ok(adjoint)
}

fn recovered_kfock_overlap_handoff_adjoint_for_input(
    kfock: &GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
    scale: Real,
    prepared_replays: Option<&[GxtbKfockDenseReplayForDensity]>,
) -> Result<Array2<Real>> {
    let nao = input.basis.nao();
    let mut adjoint = Array2::<Real>::zeros((nao, nao));
    if scale == 0.0 {
        return Ok(adjoint);
    }

    let spin_scale = gxtb_get_kfock_spin_scale(input.nspin)?;
    for (spin, density) in input.density.iter().take(input.nspin).enumerate() {
        let owned_replay;
        let replay = if let Some(replays) = prepared_replays {
            replays.get(spin).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB prepared KFOCK replay count {} is smaller than nspin {}",
                    replays.len(),
                    input.nspin
                ))
            })?
        } else {
            owned_replay = kfock.replay_for_density_with_nspin(
                input.structure,
                input.basis,
                input.overlap.view(),
                density.view(),
                input.nspin,
            )?;
            &owned_replay
        };

        // x86 call 2 (`0x1bedefb`) retains the cluster-1 destination and adds
        // `S * cluster3` with unit alpha and beta. Both source buffers match
        // the live-qsh replay independently at roundoff precision.
        let mut first_dsymm_destination = replay.cluster1_hadamard_source.clone();
        first_dsymm_destination += &input.overlap.dot(&replay.cluster3_hadamard_source);

        // Before x86 call 3, two 0.5-scaled DAXPY loops seed the destination.
        // Their per-column coefficients are the two onsite-FX SYMV callbacks:
        // the `diag(S*P)` callback scales P, and the `diag(P)` callback scales
        // P*S. This is distinct from the finite get_kfock line-3211 update.
        let density_overlap = density.dot(input.overlap);
        let mut daxpy_seed = Array2::<Real>::zeros((nao, nao));
        for col in 0..nao {
            let density_scale = 0.5
                * replay
                    .source_stage
                    .onsite_fx_vectors
                    .onsite_fx_density_overlap_diagonal[col];
            let density_overlap_scale = 0.5
                * replay
                    .source_stage
                    .onsite_fx_vectors
                    .onsite_fx_density_column[col];
            for row in 0..nao {
                daxpy_seed[[row, col]] += density_scale * density[[row, col]]
                    + density_overlap_scale * density_overlap[[row, col]];
            }
        }
        let second_dsymm_destination = daxpy_seed + density.dot(&first_dsymm_destination);
        adjoint += &((&second_dsymm_destination + &second_dsymm_destination.t())
            * (0.25 * spin_scale * scale));
    }
    Ok(adjoint)
}

#[derive(Debug)]
struct GxtbKfockExplicitSourceAdjoints {
    gamma: Array2<Real>,
    atom_bond_order_damping: Array2<Real>,
}

/// Contract the pairwise MFX gamma derivative directly with its AO adjoint.
///
/// `mfx_gamma_derivative_pair_matrices` materializes three full `nao x nao`
/// matrices although only the two atom-pair rectangles are nonzero.  This is
/// the same shell-pair radial kernel and the same low/high AO traversal used by
/// `pair_cross_block_inner`, reduced directly to the three Cartesian scalars.
fn mfx_gamma_derivative_pair_contraction(
    adjoint: ArrayView2<'_, Real>,
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    distance: Real,
    vector: &[Real; 3],
    reference_distance: Real,
    shell_hubbard: &[Real],
    average_exponent: &[Real],
    parameters: GxtbMfxKernelParameters,
) -> Result<[Real; 3]> {
    let nao = basis.nao();
    if adjoint.dim() != (basis.nao(), basis.nao()) || distance <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB direct gamma contraction needs AO adjoint ({nao},{nao}) and positive distance, got {:?} and {distance}",
            adjoint.dim()
        )));
    }
    let high_shell_start = basis.ish_at[iat];
    let low_shell_start = basis.ish_at[jat];
    let mut radial = Array2::<Real>::zeros((basis.nsh_at[iat], basis.nsh_at[jat]));
    for local_high in 0..basis.nsh_at[iat] {
        let high_shell = high_shell_start + local_high;
        for local_low in 0..basis.nsh_at[jat] {
            let low_shell = low_shell_start + local_low;
            let xi = mfx_pair_average_exponent(
                average_exponent[high_shell],
                average_exponent[low_shell],
            )?;
            let effective_hardness = gxtb_mfx_effective_pair_hardness(
                shell_hubbard[high_shell],
                shell_hubbard[low_shell],
                xi,
                local_high,
                local_low,
                false,
            )?;
            radial[[local_high, local_low]] =
                mfx_screened_gamma_radial_derivative_from_effective_hardness(
                    distance,
                    reference_distance,
                    effective_hardness,
                    parameters,
                )?;
        }
    }

    let low_range = active_atom_ao_range(basis, jat)?;
    let high_range = active_atom_ao_range(basis, iat)?;
    let mut contracted_radial = 0.0;
    for row in low_range.0..low_range.1 {
        let local_low = basis.ao2sh[row] - low_shell_start;
        for col in high_range.0..high_range.1 {
            let local_high = basis.ao2sh[col] - high_shell_start;
            contracted_radial += adjoint[[row, col]] * radial[[local_high, local_low]];
        }
    }
    for row in high_range.0..high_range.1 {
        let local_high = basis.ao2sh[row] - high_shell_start;
        for col in low_range.0..low_range.1 {
            let local_low = basis.ao2sh[col] - low_shell_start;
            contracted_radial += adjoint[[row, col]] * radial[[local_high, local_low]];
        }
    }
    Ok(std::array::from_fn(|direction| {
        contracted_radial * vector[direction] / distance
    }))
}

/// Reverse the source-backed finite KFOCK replay to its two explicit geometric
/// source matrices.
///
/// The released call topology is `L = C2 + (C1 + 0.5*S*X)*S`, followed by the
/// captured post-cluster3 symmetric worker. For the final scalar
/// `0.5*Tr(P*F)`, this is the exact transpose of that staged-GEMM graph:
/// one loop-entry adjoint is propagated to `C2`, `C1`, and `X`, then through
/// the captured shell/atom Hadamard sources. The explicit evidence is the x86
/// staged DSYMM/DGEMM capture (including call 2 at `0x1bedefb`) and the final
/// `fcn.0801667b` post-cluster3 symmetric worker. No formula or coefficient is
/// inferred from residuals. The restricted and unrestricted reverse results
/// are pinned against the retained forward replay by
/// `finite_runtime_exchange_split_matches_required_diagnostic_destinations`.
fn recovered_kfock_explicit_source_adjoints_for_input(
    input: DenseFockInput<'_>,
    scale: Real,
    prepared_replays: &[GxtbKfockDenseReplayForDensity],
) -> Result<GxtbKfockExplicitSourceAdjoints> {
    let nao = input.basis.nao();
    let nat = input.structure.natoms;
    if prepared_replays.len() < input.nspin || input.density.len() < input.nspin {
        return Err(Error::InvalidInput(format!(
            "g-xTB explicit source adjoint needs {} spin replays/densities, got {}/{}",
            input.nspin,
            prepared_replays.len(),
            input.density.len()
        )));
    }
    let spin_scale = gxtb_get_kfock_spin_scale(input.nspin)?;
    let mut gamma = Array2::<Real>::zeros((nao, nao));
    let mut atom_bond_order_damping = Array2::<Real>::zeros((nat, nat));

    for (spin, density) in input.density.iter().take(input.nspin).enumerate() {
        if density.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB explicit source adjoint density {spin} needs shape ({nao},{nao}), got {:?}",
                density.dim()
            )));
        }
        let replay = &prepared_replays[spin];
        let loop_entry_adjoint = (density + &density.t()) * (-0.125 * spin_scale * scale);
        let cluster1_adjoint = loop_entry_adjoint.dot(&input.overlap.t());
        let product_source_adjoint = input
            .overlap
            .t()
            .dot(&loop_entry_adjoint)
            .dot(&input.overlap.t())
            * 0.5;
        let cluster1_source = replay
            .onsite_ri_bo_sources
            .source_families
            .cluster1_overlap_density
            .view();
        let cluster2_source = replay
            .onsite_ri_bo_sources
            .source_families
            .cluster2_overlap_density_overlap
            .view();

        for mu in 0..nao {
            let row_atom = input.basis.ao2at[mu];
            for nu in 0..nao {
                let cluster1_weight = cluster1_adjoint[[mu, nu]] * cluster1_source[[mu, nu]];
                gamma[[mu, nu]] += loop_entry_adjoint[[mu, nu]] * cluster2_source[[mu, nu]]
                    + cluster1_weight
                    + product_source_adjoint[[mu, nu]] * density[[mu, nu]];
                atom_bond_order_damping[[row_atom, input.basis.ao2at[nu]]] +=
                    -4.0 * cluster1_weight;
            }
        }
    }

    Ok(GxtbKfockExplicitSourceAdjoints {
        gamma,
        atom_bond_order_damping,
    })
}

fn recovered_kfock_explicit_source_adjoints_for_compact_input(
    input: DenseFockInput<'_>,
    scale: Real,
    prepared_replays: &[GxtbKfockCompactGradientReplay],
) -> Result<GxtbKfockExplicitSourceAdjoints> {
    let nao = input.basis.nao();
    let nat = input.structure.natoms;
    if prepared_replays.len() < input.nspin || input.density.len() < input.nspin {
        return Err(Error::InvalidInput(format!(
            "compact g-xTB explicit source adjoint needs {} spin replays/densities, got {}/{}",
            input.nspin,
            prepared_replays.len(),
            input.density.len()
        )));
    }
    let spin_scale = gxtb_get_kfock_spin_scale(input.nspin)?;
    let mut gamma = Array2::<Real>::zeros((nao, nao));
    let mut atom_bond_order_damping = Array2::<Real>::zeros((nat, nat));

    for (spin, density) in input.density.iter().take(input.nspin).enumerate() {
        if density.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "compact g-xTB explicit source adjoint density {spin} needs shape ({nao},{nao}), got {:?}",
                density.dim()
            )));
        }
        let replay = &prepared_replays[spin];
        let loop_entry_adjoint = (density + &density.t()) * (-0.125 * spin_scale * scale);
        let cluster1_adjoint = replay
            .exact_blocks
            .product(loop_entry_adjoint.view(), input.overlap.t())?;
        let left_product_source_adjoint = replay
            .exact_blocks
            .product(input.overlap.t(), loop_entry_adjoint.view())?;
        let product_source_adjoint = replay
            .exact_blocks
            .product(left_product_source_adjoint.view(), input.overlap.t())?
            * 0.5;
        replay.exact_blocks.for_each_pair(|mu, nu| {
            let cluster1_weight =
                cluster1_adjoint[[mu, nu]] * replay.overlap_density()[[mu, nu]];
            gamma[[mu, nu]] += loop_entry_adjoint[[mu, nu]]
                * replay.half_overlap_density_overlap[[mu, nu]]
                + cluster1_weight
                + product_source_adjoint[[mu, nu]] * density[[mu, nu]];
            atom_bond_order_damping[[input.basis.ao2at[mu], input.basis.ao2at[nu]]] +=
                -4.0 * cluster1_weight;
            Ok(())
        })?;
    }

    Ok(GxtbKfockExplicitSourceAdjoints {
        gamma,
        atom_bond_order_damping,
    })
}

fn recovered_kfock_explicit_adjoint_gradient_sigma_for_prepared_input(
    input: DenseFockInput<'_>,
    scale: Real,
    prepared_replays: &[GxtbKfockDenseReplayForDensity],
) -> Result<(Array2<Real>, Array2<Real>)> {
    let collect_timing = diagnostic_env_var_os!("TB_DEBUG_GXTB_EXCHANGE_DERIV_TIMING").is_some();
    let explicit_started = collect_timing.then(crate::time::Instant::now);
    if scale == 0.0 {
        return Ok((
            Array2::zeros((input.structure.natoms, 3)),
            Array2::zeros((3, 3)),
        ));
    }
    if input.structure.periodic != PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "g-xTB scalar-adjoint KFOCK gradients are defined for finite molecules only"
                .to_string(),
        ));
    }
    let explicit =
        recovered_kfock_explicit_source_adjoints_for_input(input, scale, prepared_replays)?;
    if let Some(started) = explicit_started {
        eprintln!(
            "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=scalar.explicit_adjoints total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    recovered_kfock_explicit_adjoint_gradient_sigma_from_source_adjoints(
        input,
        explicit,
        collect_timing,
    )
}

fn recovered_kfock_explicit_adjoint_gradient_sigma_for_compact_input(
    input: DenseFockInput<'_>,
    scale: Real,
    prepared_replays: &[GxtbKfockCompactGradientReplay],
) -> Result<(Array2<Real>, Array2<Real>)> {
    let collect_timing = diagnostic_env_var_os!("TB_DEBUG_GXTB_EXCHANGE_DERIV_TIMING").is_some();
    let explicit_started = collect_timing.then(crate::time::Instant::now);
    if scale == 0.0 {
        return Ok((
            Array2::zeros((input.structure.natoms, 3)),
            Array2::zeros((3, 3)),
        ));
    }
    if input.structure.periodic != PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "g-xTB scalar-adjoint KFOCK gradients are defined for finite molecules only"
                .to_string(),
        ));
    }
    let explicit =
        recovered_kfock_explicit_source_adjoints_for_compact_input(input, scale, prepared_replays)?;
    if let Some(started) = explicit_started {
        eprintln!(
            "DBG_GXTB_EXCHANGE_DERIV_BUCKET name=scalar.explicit_adjoints total_ms={:.3}",
            1.0e3 * started.elapsed().as_secs_f64()
        );
    }
    recovered_kfock_explicit_adjoint_gradient_sigma_from_source_adjoints(
        input,
        explicit,
        collect_timing,
    )
}

fn recovered_kfock_explicit_adjoint_gradient_sigma_from_source_adjoints(
    input: DenseFockInput<'_>,
    explicit: GxtbKfockExplicitSourceAdjoints,
    collect_timing: bool,
) -> Result<(Array2<Real>, Array2<Real>)> {
    let nat = input.structure.natoms;
    let mut gradient = Array2::<Real>::zeros((nat, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    let gradient_parameters = GxtbMfxKernelParameters::gxtb_2025_defaults();
    let reference_distances = gxtb_mfx_reference_distances_from_tables(input.structure)?;
    let atom_parameters = gxtb_mfx_atom_parameters_from_tables(input.structure)?;
    let pair_strength = gxtb_bocorr_pair_strength_from_atom_parameters(&atom_parameters)?;
    let pair_radius = gxtb_bocorr_pair_radius_from_atom_parameters(&atom_parameters)?;
    let mut shell_hubbard = vec![0.0; input.basis.nsh];
    let mut average_exponent = vec![0.0; input.basis.nsh];
    for ish in 0..input.basis.nsh {
        let atom = input.basis.sh2at[ish];
        let local_shell = ish - input.basis.ish_at[atom];
        let atomic_number = input.structure.elements[atom].atomic_number() as usize;
        shell_hubbard[ish] =
            gxtb_mfx_shell_hardness(atomic_number, local_shell).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing g-xTB MFX shell hardness for Z={atomic_number}, local shell {local_shell}"
                ))
            })?;
        average_exponent[ish] =
            gxtb_mfx_average_exponent(atomic_number, local_shell).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing g-xTB MFX averaging exponent for Z={atomic_number}, local shell {local_shell}"
                ))
            })?;
    }
    let mut gamma_source_time = std::time::Duration::ZERO;
    let mut bocorr_source_time = std::time::Duration::ZERO;
    let mut contraction_time = std::time::Duration::ZERO;
    for high in 1..nat {
        for low in 0..high {
            let vector = [
                input.structure.positions[high][0] - input.structure.positions[low][0],
                input.structure.positions[high][1] - input.structure.positions[low][1],
                input.structure.positions[high][2] - input.structure.positions[low][2],
            ];
            let r2 = vector.iter().map(|value| value * value).sum::<Real>();
            if r2 <= 1.0e-24 {
                continue;
            }
            let distance = r2.sqrt();
            let started = collect_timing.then(crate::time::Instant::now);
            let gamma_derivatives = mfx_gamma_derivative_pair_contraction(
                explicit.gamma.view(),
                input.basis,
                high,
                low,
                distance,
                &vector,
                reference_distances[[high, low]],
                &shell_hubbard,
                &average_exponent,
                gradient_parameters,
            )?;
            if let Some(started) = started {
                gamma_source_time += started.elapsed();
            }
            let started = collect_timing.then(crate::time::Instant::now);
            let bocorr_derivatives = gxtb_bocorr_damping_derivative_pair_values_from_prepared(
                nat,
                high,
                low,
                distance,
                &vector,
                reference_distances.view(),
                pair_strength.view(),
                pair_radius.view(),
            )?;
            if let Some(started) = started {
                bocorr_source_time += started.elapsed();
            }

            let started = collect_timing.then(crate::time::Instant::now);
            for alpha in 0..3 {
                let gamma_value = gamma_derivatives[alpha];
                let bocorr_value = explicit.atom_bond_order_damping[[low, high]]
                    * bocorr_derivatives[alpha]
                    + explicit.atom_bond_order_damping[[high, low]] * bocorr_derivatives[alpha];
                let value = gamma_value + bocorr_value;
                gradient[[high, alpha]] += value;
                gradient[[low, alpha]] -= value;
                for beta in 0..3 {
                    sigma[[alpha, beta]] += value * vector[beta];
                }
            }
            if let Some(started) = started {
                contraction_time += started.elapsed();
            }
        }
    }

    if collect_timing {
        for (name, duration) in [
            ("scalar.gamma_sources", gamma_source_time),
            ("scalar.bocorr_sources", bocorr_source_time),
            ("scalar.contractions", contraction_time),
        ] {
            eprintln!(
                "DBG_GXTB_EXCHANGE_DERIV_BUCKET name={name} total_ms={:.3}",
                1.0e3 * duration.as_secs_f64()
            );
        }
    }

    Ok((gradient, sigma))
}

fn recovered_kfock_hadamard_gradient_sigma_for_input_channel(
    kfock: &mut GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
    scale: Real,
    channel: GxtbKfockDerivativeChannel,
) -> Result<(Array2<Real>, Array2<Real>)> {
    if scale != 0.0 {
        kfock.refresh_live_shell_charge_source_from_input(input, true)?;
        kfock.validate_input(input, None)?;
    }
    recovered_kfock_hadamard_gradient_sigma_for_prepared_input_channel(
        kfock, input, scale, channel, None,
    )
}

fn recovered_kfock_hadamard_gradient_sigma_for_prepared_input_channel(
    kfock: &mut GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
    scale: Real,
    channel: GxtbKfockDerivativeChannel,
    prepared_replays: Option<&[GxtbKfockDenseReplayForDensity]>,
) -> Result<(Array2<Real>, Array2<Real>)> {
    let nat = input.structure.natoms;
    let mut gradient = Array2::<Real>::zeros((nat, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    if scale == 0.0 {
        return Ok((gradient, sigma));
    }

    let nao = input.basis.nao();
    if input.structure.periodic != PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "g-xTB recovered get_kfock Hadamard gradients are currently recovered for finite molecules only"
                .to_string(),
        ));
    }
    if input.overlap.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock gradient needs overlap shape ({nao},{nao}), got {:?}",
            input.overlap.dim()
        )));
    }

    let gradient_parameters = GxtbMfxKernelParameters::gxtb_2025_defaults();
    let zero_ao_derivative = Array2::<Real>::zeros((nao, nao));
    let zero_atom_derivative = Array2::<Real>::zeros((nat, nat));
    let reference_distances = gxtb_mfx_reference_distances_from_tables(input.structure)?;
    let prepared_bocorr = if channel != GxtbKfockDerivativeChannel::OverlapHandoff {
        let atom_parameters = gxtb_mfx_atom_parameters_from_tables(input.structure)?;
        Some((
            gxtb_bocorr_pair_strength_from_atom_parameters(&atom_parameters)?,
            gxtb_bocorr_pair_radius_from_atom_parameters(&atom_parameters)?,
        ))
    } else {
        None
    };
    let mut shell_hubbard = vec![0.0; input.basis.nsh];
    let mut average_exponent = vec![0.0; input.basis.nsh];
    for ish in 0..input.basis.nsh {
        let iat = input.basis.sh2at[ish];
        let local_shell = ish - input.basis.ish_at[iat];
        let atomic_number = input.structure.elements[iat].atomic_number() as usize;
        shell_hubbard[ish] =
            gxtb_mfx_shell_hardness(atomic_number, local_shell).ok_or_else(|| {
                Error::InvalidInput(format!(
                "missing g-xTB MFX shell hardness for Z={atomic_number}, local shell {local_shell}"
            ))
            })?;
        average_exponent[ish] =
            gxtb_mfx_average_exponent(atomic_number, local_shell).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "missing g-xTB MFX averaging exponent for Z={atomic_number}, local shell {local_shell}"
                ))
            })?;
    }

    // The released destination is a Cartesian gradient, not a ledger of
    // atom-pair derivatives. KFOCK's directional replay is linear in all
    // three geometric sources, so assemble a complete source for each atomic
    // coordinate and replay it once. Keeping only one atom's three sources at
    // a time avoids an O(N*nao^2) memory ledger while reducing dense replays
    // from 3*N*(N-1)/2 to 3*N.
    for iat in 0..nat {
        let active_ao_range = Some(active_atom_ao_range(input.basis, iat)?);
        let mut overlap_coordinate_derivatives: Option<[Array2<Real>; 3]> = (channel
            != GxtbKfockDerivativeChannel::ExplicitMullikenBocorr)
            .then(|| std::array::from_fn(|_| Array2::<Real>::zeros((nao, nao))));
        let mut gamma_coordinate_derivatives: Option<[Array2<Real>; 3]> = (channel
            != GxtbKfockDerivativeChannel::OverlapHandoff)
            .then(|| std::array::from_fn(|_| Array2::<Real>::zeros((nao, nao))));
        let mut bocorr_coordinate_derivatives: Option<[Array2<Real>; 3]> = (channel
            != GxtbKfockDerivativeChannel::OverlapHandoff)
            .then(|| std::array::from_fn(|_| Array2::<Real>::zeros((nat, nat))));

        for other in 0..nat {
            if other == iat {
                continue;
            }
            let (high, low, positive) = if iat > other {
                (iat, other, true)
            } else {
                (other, iat, false)
            };
            let vector = [
                input.structure.positions[high][0] - input.structure.positions[low][0],
                input.structure.positions[high][1] - input.structure.positions[low][1],
                input.structure.positions[high][2] - input.structure.positions[low][2],
            ];
            let r2 = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
            if r2 <= 1.0e-24 {
                continue;
            }
            let distance = r2.sqrt();
            let overlap_derivatives =
                if channel != GxtbKfockDerivativeChannel::ExplicitMullikenBocorr {
                    Some(fixed_basis_overlap_derivative_pair_matrices(
                        input.basis,
                        high,
                        low,
                        r2,
                        &vector,
                    )?)
                } else {
                    None
                };
            let gamma_derivatives = if channel != GxtbKfockDerivativeChannel::OverlapHandoff {
                Some(mfx_gamma_derivative_pair_matrices(
                    input.basis,
                    high,
                    low,
                    distance,
                    &vector,
                    reference_distances[[high, low]],
                    &shell_hubbard,
                    &average_exponent,
                    gradient_parameters,
                )?)
            } else {
                None
            };
            let bocorr_derivatives = if channel != GxtbKfockDerivativeChannel::OverlapHandoff {
                let (pair_strength, pair_radius) = prepared_bocorr
                    .as_ref()
                    .expect("prepared bond-order parameters");
                Some(gxtb_bocorr_damping_derivative_pair_matrices_from_prepared(
                    nat,
                    high,
                    low,
                    distance,
                    &vector,
                    reference_distances.view(),
                    pair_strength.view(),
                    pair_radius.view(),
                )?)
            } else {
                None
            };
            for direction in 0..3 {
                if let (Some(coordinate), Some(pair)) = (
                    overlap_coordinate_derivatives.as_mut(),
                    overlap_derivatives.as_ref(),
                ) {
                    if positive {
                        coordinate[direction] += &pair[direction];
                    } else {
                        coordinate[direction] -= &pair[direction];
                    }
                }
                if let (Some(coordinate), Some(pair)) = (
                    gamma_coordinate_derivatives.as_mut(),
                    gamma_derivatives.as_ref(),
                ) {
                    if positive {
                        coordinate[direction] += &pair[direction];
                    } else {
                        coordinate[direction] -= &pair[direction];
                    }
                }
                if let (Some(coordinate), Some(pair)) = (
                    bocorr_coordinate_derivatives.as_mut(),
                    bocorr_derivatives.as_ref(),
                ) {
                    if positive {
                        coordinate[direction] += &pair[direction];
                    } else {
                        coordinate[direction] -= &pair[direction];
                    }
                }
            }
        }

        for direction in 0..3 {
            let overlap_source = overlap_coordinate_derivatives
                .as_ref()
                .map(|sources| sources[direction].view())
                .unwrap_or_else(|| zero_ao_derivative.view());
            let gamma_source = gamma_coordinate_derivatives
                .as_ref()
                .map(|sources| sources[direction].view())
                .unwrap_or_else(|| zero_ao_derivative.view());
            let bocorr_source = bocorr_coordinate_derivatives
                .as_ref()
                .map(|sources| sources[direction].view())
                .unwrap_or_else(|| zero_atom_derivative.view());
            let mut directional_derivative = 0.0;
            for spin in 0..input.nspin {
                let fock_derivative = if kfock.live_shell_charges.is_some()
                    && matches!(
                        channel,
                        GxtbKfockDerivativeChannel::ExplicitMullikenBocorr
                            | GxtbKfockDerivativeChannel::OverlapHandoff
                    ) {
                    recovered_live_qsh_kfock_directional_fock_derivative(
                        kfock,
                        input,
                        input.density[spin].view(),
                        overlap_source,
                        gamma_source,
                        bocorr_source,
                        false,
                        active_ao_range,
                        prepared_replays.and_then(|replays| replays.get(spin)),
                    )?
                } else {
                    recovered_kfock_hadamard_directional_fock_derivative_with_prepared_replay(
                        kfock,
                        input,
                        input.density[spin].view(),
                        overlap_source,
                        gamma_source,
                        bocorr_source,
                        prepared_replays.and_then(|replays| replays.get(spin)),
                    )?
                };
                directional_derivative += scale
                    * mfx_energy_from_fock(fock_derivative.view(), input.density[spin].view())?;
            }
            gradient[[iat, direction]] = directional_derivative;
        }
    }

    for iat in 0..nat {
        for alpha in 0..3 {
            for beta in 0..3 {
                sigma[[alpha, beta]] +=
                    gradient[[iat, alpha]] * input.structure.positions[iat][beta];
            }
        }
    }

    Ok((gradient, sigma))
}

fn add_recovered_kfock_hadamard_gradient_sigma_for_input(
    kfock: Option<&mut GxtbKfockDenseFock>,
    input: DenseFockInput<'_>,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
    scale: Real,
) -> Result<()> {
    let Some(kfock) = kfock else {
        if scale == 0.0 {
            return Ok(());
        }
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock Hadamard gradient needs recovered runtime state; got scale {scale}"
        )));
    };
    let (component_gradient, component_sigma) =
        recovered_kfock_hadamard_gradient_sigma_for_input_channel(
            kfock,
            input,
            scale,
            GxtbKfockDerivativeChannel::All,
        )?;
    if gradient.dim() != component_gradient.dim() || sigma.dim() != component_sigma.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock derivative targets have shapes {:?}/{:?}, expected {:?}/{:?}",
            gradient.dim(),
            sigma.dim(),
            component_gradient.dim(),
            component_sigma.dim()
        )));
    }
    *gradient += &component_gradient;
    *sigma += &component_sigma;
    Ok(())
}

/// Fixed-basis AO-overlap derivative for one finite atom pair and Cartesian
/// displacement. Exchange and spin response share this integral owner.
pub(crate) fn fixed_basis_overlap_derivative_pair_matrix(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    r2: Real,
    vector: &[Real; 3],
    direction: usize,
) -> Result<Array2<Real>> {
    if direction >= 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB overlap derivative direction must be 0..3, got {direction}"
        )));
    }
    Ok(
        fixed_basis_overlap_derivative_pair_matrices(basis, iat, jat, r2, vector)?[direction]
            .clone(),
    )
}

/// Evaluate all Cartesian components from one `multipole_grad_cgto` traversal.
/// That kernel already returns x/y/z together; calling it separately for each
/// component tripled every shell-pair integral in finite KFOCK gradients.
fn fixed_basis_overlap_derivative_pair_matrices(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    r2: Real,
    vector: &[Real; 3],
) -> Result<[Array2<Real>; 3]> {
    let nao = basis.nao();
    let mut derivatives = std::array::from_fn(|_| Array2::zeros((nao, nao)));
    let ish0 = basis.ish_at[iat];
    let jsh0 = basis.ish_at[jat];

    for local_i in 0..basis.nsh_at[iat] {
        let ish = ish0 + local_i;
        let cgto_i = gxtb_exchange_cgto_for_shell(basis, iat, ish)?;
        let iao0 = basis.iao_sh[ish];
        let ni = basis.nao_sh[ish];

        for local_j in 0..basis.nsh_at[jat] {
            let jsh = jsh0 + local_j;
            let cgto_j = gxtb_exchange_cgto_for_shell(basis, jat, jsh)?;
            let jao0 = basis.iao_sh[jsh];
            let nj = basis.nao_sh[jsh];

            let (_, _, _, dstmp, _, _, _, _) =
                multipole_grad_cgto(cgto_j, cgto_i, r2, vector, basis.intcut);

            for nu in 0..nj {
                for mu in 0..ni {
                    for direction in 0..3 {
                        let value = dstmp[direction][[nu, mu]];
                        derivatives[direction][[jao0 + nu, iao0 + mu]] = value;
                        derivatives[direction][[iao0 + mu, jao0 + nu]] = value;
                    }
                }
            }
        }
    }

    Ok(derivatives)
}

fn mfx_gamma_derivative_pair_matrix(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    distance: Real,
    vector: &[Real; 3],
    direction: usize,
    reference_distance: Real,
    shell_hubbard: &[Real],
    average_exponent: &[Real],
    parameters: GxtbMfxKernelParameters,
) -> Result<Array2<Real>> {
    if direction >= 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB gamma derivative direction must be 0..3, got {direction}"
        )));
    }
    Ok(mfx_gamma_derivative_pair_matrices(
        basis,
        iat,
        jat,
        distance,
        vector,
        reference_distance,
        shell_hubbard,
        average_exponent,
        parameters,
    )?[direction]
        .clone())
}

fn mfx_gamma_derivative_pair_matrices(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    distance: Real,
    vector: &[Real; 3],
    reference_distance: Real,
    shell_hubbard: &[Real],
    average_exponent: &[Real],
    parameters: GxtbMfxKernelParameters,
) -> Result<[Array2<Real>; 3]> {
    let nao = basis.nao();
    let mut derivatives = std::array::from_fn(|_| Array2::zeros((nao, nao)));
    let ish0 = basis.ish_at[iat];
    let jsh0 = basis.ish_at[jat];

    for local_i in 0..basis.nsh_at[iat] {
        let ish = ish0 + local_i;
        let iao0 = basis.iao_sh[ish];
        let ni = basis.nao_sh[ish];

        for local_j in 0..basis.nsh_at[jat] {
            let jsh = jsh0 + local_j;
            let jao0 = basis.iao_sh[jsh];
            let nj = basis.nao_sh[jsh];
            let xi = mfx_pair_average_exponent(average_exponent[ish], average_exponent[jsh])?;
            let effective_hardness = gxtb_mfx_effective_pair_hardness(
                shell_hubbard[ish],
                shell_hubbard[jsh],
                xi,
                local_i,
                local_j,
                false,
            )?;
            let radial_derivative = mfx_screened_gamma_radial_derivative_from_effective_hardness(
                distance,
                reference_distance,
                effective_hardness,
                parameters,
            )?;
            for direction in 0..3 {
                let value = radial_derivative * vector[direction] / distance;
                for mu in 0..ni {
                    for nu in 0..nj {
                        derivatives[direction][[iao0 + mu, jao0 + nu]] = value;
                        derivatives[direction][[jao0 + nu, iao0 + mu]] = value;
                    }
                }
            }
        }
    }

    Ok(derivatives)
}

#[cfg(test)]
fn gxtb_bocorr_damping_derivative_pair_matrix(
    structure: &Structure,
    iat: usize,
    jat: usize,
    distance: Real,
    vector: &[Real; 3],
    direction: usize,
) -> Result<Array2<Real>> {
    if direction >= 3 {
        return Err(Error::InvalidInput(format!(
            "g-xTB BO derivative pair is invalid: iat={iat}, jat={jat}, direction={direction}, distance={distance}"
        )));
    }
    let damping_widths = gxtb_mfx_reference_distances_from_tables(structure)?;
    let atom_parameters = gxtb_mfx_atom_parameters_from_tables(structure)?;
    let pair_strength = gxtb_bocorr_pair_strength_from_atom_parameters(&atom_parameters)?;
    let pair_radius = gxtb_bocorr_pair_radius_from_atom_parameters(&atom_parameters)?;
    Ok(gxtb_bocorr_damping_derivative_pair_matrices_from_prepared(
        structure.natoms,
        iat,
        jat,
        distance,
        vector,
        damping_widths.view(),
        pair_strength.view(),
        pair_radius.view(),
    )?[direction]
        .clone())
}

fn gxtb_bocorr_damping_derivative_pair_matrices_from_prepared(
    nat: usize,
    iat: usize,
    jat: usize,
    distance: Real,
    vector: &[Real; 3],
    damping_widths: ArrayView2<'_, Real>,
    pair_strength: ArrayView2<'_, Real>,
    pair_radius: ArrayView2<'_, Real>,
) -> Result<[Array2<Real>; 3]> {
    let values = gxtb_bocorr_damping_derivative_pair_values_from_prepared(
        nat,
        iat,
        jat,
        distance,
        vector,
        damping_widths,
        pair_strength,
        pair_radius,
    )?;
    let mut derivatives = std::array::from_fn(|_| Array2::<Real>::zeros((nat, nat)));
    for direction in 0..3 {
        derivatives[direction][[iat, jat]] = values[direction];
        derivatives[direction][[jat, iat]] = values[direction];
    }
    Ok(derivatives)
}

fn gxtb_bocorr_damping_derivative_pair_values_from_prepared(
    nat: usize,
    iat: usize,
    jat: usize,
    distance: Real,
    vector: &[Real; 3],
    damping_widths: ArrayView2<'_, Real>,
    pair_strength: ArrayView2<'_, Real>,
    pair_radius: ArrayView2<'_, Real>,
) -> Result<[Real; 3]> {
    if iat >= nat || jat >= nat || distance <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB prepared BO derivative pair is invalid: iat={iat}, jat={jat}, distance={distance}"
        )));
    }
    for (label, matrix) in [
        ("width", damping_widths),
        ("strength", pair_strength),
        ("radius", pair_radius),
    ] {
        if matrix.dim() != (nat, nat) {
            return Err(Error::InvalidInput(format!(
                "g-xTB prepared BO {label} matrix has shape {:?}, expected ({nat},{nat})",
                matrix.dim()
            )));
        }
    }
    let width = damping_widths[[iat, jat]];
    if width <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB BO derivative damping width ({iat},{jat}) must be positive, got {width}"
        )));
    }
    let argument = -GXTB_BOCORR_DAMPING_STEEPNESS * (distance - pair_radius[[iat, jat]]) / width;
    let radial_derivative =
        -pair_strength[[iat, jat]] * GXTB_BOCORR_DAMPING_STEEPNESS * (-argument * argument).exp()
            / (std::f64::consts::PI.sqrt() * width);
    Ok(std::array::from_fn(|direction| {
        radial_derivative * vector[direction] / distance
    }))
}

fn gxtb_exchange_cgto_for_shell(basis: &BasisSet, atom: usize, shell: usize) -> Result<&Cgto> {
    let local_shell = shell - basis.ish_at[atom];
    let atom_type =
        basis.atom_types.get(atom).copied().ok_or_else(|| {
            Error::InvalidInput(format!("missing g-xTB basis type for atom {atom}"))
        })?;
    let shell_type = basis.sh2type.get(shell).copied().ok_or_else(|| {
        Error::InvalidInput(format!("missing g-xTB basis shell type for shell {shell}"))
    })?;
    let ntypes = basis.nsh_id.len().max(1);
    let index = local_shell
        .checked_mul(ntypes)
        .and_then(|base| base.checked_add(shell_type))
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "overflow while locating g-xTB CGTO for atom {atom}, shell {shell}"
            ))
        })?;

    basis
        .cgtos
        .get(index)
        .and_then(|by_type| by_type.first())
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "missing g-xTB CGTO for atom {atom}, shell {shell}, local shell {local_shell}, shell type {shell_type}, atom type {atom_type}, index {index}"
            ))
        })
}

fn gxtb_mfx_energy_for_input(
    mfx: &GxtbMfxDenseFock,
    input: DenseFockInput<'_>,
    term_weights: GxtbExchangeTermWeights,
) -> Result<Real> {
    mfx.validate_input(input, None)?;
    let mut energy = 0.0;
    for spin in 0..input.nspin {
        let fock = gxtb_scaled_mfx_fock_for_density(
            input,
            mfx.gamma.view(),
            input.density[spin].view(),
            term_weights,
        )?;
        energy += mfx_energy_from_fock(fock.view(), input.density[spin].view())?;
    }
    Ok(energy)
}

impl DenseFockContribution for GxtbMfxOfxDenseFock {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn set_periodic_translation_blocks_active(&mut self, active: bool) {
        if let Some(kfock) = self.kfock_mut() {
            kfock.set_periodic_translation_blocks_active(active);
        }
        self.released_next_fock_cache = None;
    }

    fn preserves_exact_scf_blocks(&self) -> bool {
        // Released default topology. KFOCK is composed solely from P/S
        // products, shell-local Hadamard fields, and a final overlap lowering;
        // therefore an exact zero overlap coupling cannot create an off-block
        // Fock entry. Keep diagnostic MFX/OFX combinations conservative until
        // they have their own isolated block-preservation pins.
        self.uses_released_default_topology()
    }

    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<Real>]) -> Result<()> {
        self.add_fock_for_generation(input, fock, None)
    }

    fn add_fock_for_generation(
        &mut self,
        input: DenseFockInput<'_>,
        fock: &mut [Array2<Real>],
        generation: Option<DenseFockStateGeneration>,
    ) -> Result<()> {
        // Released default topology: the paper MFX/OFX diagnostic owners are
        // inactive and the final KFOCK cache is the sole dense owner.  Apply
        // that cache and its shell-potential handoff directly to the caller's
        // Fock matrices.  Building `GxtbExchangeSourceGeneratorOutput` here
        // allocated three additional AO matrices per spin and then cloned the
        // whole object during restricted spin lowering, although none of those
        // diagnostic planes survive this boundary.
        if self.uses_released_default_topology() {
            let charge_qsh = input.charge_shell_charges.ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB released KFOCK source needs charge-channel shell charges".to_string(),
                )
            })?;
            let cached = if self
                .released_next_fock_cache
                .as_ref()
                .is_some_and(|cache| cache.matches(generation, input))
            {
                self.released_next_fock_cache.take()
            } else {
                None
            };
            let kfock = self.kfock_mut().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB released KFOCK source is missing its runtime state".to_string(),
                )
            })?;
            if cached.is_none() {
                kfock.refresh_live_shell_charge_source_from_input(input, true)?;
            }
            kfock.validate_input(input, Some(fock.len()))?;
            if charge_qsh.len() != input.basis.nsh {
                return Err(Error::InvalidInput(format!(
                    "g-xTB released KFOCK charge shell source has length {}, expected {}",
                    charge_qsh.len(),
                    input.basis.nsh
                )));
            }
            let collect_timing = diagnostic_env_var_os!("TB_DEBUG_GXTB_KFOCK_TIMING").is_some();
            let total_started = crate::time::Instant::now();
            let mut scalar_response = Array1::<Real>::zeros(input.basis.nsh);
            let mut scalar_elapsed = std::time::Duration::default();
            let fock_started = crate::time::Instant::now();
            if let Some(cache) = cached {
                let scalar_started = crate::time::Instant::now();
                for response in &cache.scalar_responses {
                    scalar_response += response;
                }
                scalar_elapsed = scalar_started.elapsed();
                for spin in 0..input.nspin {
                    fock[spin] += &cache.ao_caches[spin];
                }
            } else {
                // A cache miss previously evaluated the scalar replay first and
                // then called `production_cache_for_density`, which internally
                // rebuilt the same P*S, S*P and 0.5*S*P*S products to compute
                // and discard another scalar response.  The combined owner
                // returns both objects from one product set.
                for spin in 0..input.nspin {
                    let blocks = kfock.exact_blocks_for_density(
                        input.density[spin].view(),
                        input.overlap.view(),
                    )?;
                    let (delta, response) = kfock
                        .production_cache_and_scalar_response_with_nspin_and_exact_blocks(
                            input.structure,
                            input.basis,
                            input.overlap.view(),
                            input.density[spin].view(),
                            input.nspin,
                            Some(&blocks),
                        )?;
                    scalar_response += &response;
                    fock[spin] += &delta;
                }
            }
            let fock_elapsed = fock_started.elapsed();
            let shell_lowering_started = crate::time::Instant::now();
            for spin in 0..input.nspin {
                for mu in 0..input.basis.nao() {
                    let sh_mu = input.basis.ao2sh[mu];
                    for nu in 0..input.basis.nao() {
                        let sh_nu = input.basis.ao2sh[nu];
                        fock[spin][[mu, nu]] -= 0.5
                            * input.overlap[[mu, nu]]
                            * (scalar_response[sh_mu] + scalar_response[sh_nu]);
                    }
                }
            }
            let shell_lowering_elapsed = shell_lowering_started.elapsed();
            if collect_timing {
                eprintln!(
                    "DBG_GXTB_KFOCK_ADD nao={} scalar_ms={:.6} cache_ms={:.6} shell_lowering_ms={:.6} total_ms={:.6}",
                    input.basis.nao(),
                    scalar_elapsed.as_secs_f64() * 1.0e3,
                    fock_elapsed.as_secs_f64() * 1.0e3,
                    shell_lowering_elapsed.as_secs_f64() * 1.0e3,
                    total_started.elapsed().as_secs_f64() * 1.0e3,
                );
            }
            if diagnostic_env_var_os!(GXTB_EXCHANGE_TRACE_ENV).is_some() {
                eprintln!(
                    "DBG_GXTB_EXCHANGE_SOURCES vsh_exchange={:?}",
                    scalar_response
                );
            }
            self.last_shell_potential_handoff = Some(scalar_response);
            return Ok(());
        }

        let sources = self.source_generator_for_density_with_shell_charges(
            input.structure,
            input.basis,
            input.overlap,
            input.density,
            input.nspin,
            input.charge_shell_charges,
        )?;
        if diagnostic_env_var_os!(GXTB_EXCHANGE_TRACE_ENV).is_some() {
            eprintln!(
                "DBG_GXTB_EXCHANGE_SOURCES vsh_exchange={:?}",
                sources.vsh_exchange
            );
        }
        let shell_potential_handoff = sources.vsh_exchange.column(0).to_owned();
        gxtb_apply_exchange_sources_to_spin_fock(
            input.basis,
            input.overlap,
            &sources,
            fock,
            input.nspin,
        )?;
        self.last_shell_potential_handoff = Some(shell_potential_handoff);
        Ok(())
    }

    fn last_shell_potential_handoff(&self) -> Option<ArrayView1<'_, Real>> {
        self.last_shell_potential_handoff
            .as_ref()
            .map(|handoff| handoff.view())
    }

    fn energy(&mut self, input: DenseFockInput<'_>) -> Result<Real> {
        self.energy_for_generation(input, None)
    }

    fn energy_for_generation(
        &mut self,
        input: DenseFockInput<'_>,
        generation: Option<DenseFockStateGeneration>,
    ) -> Result<Real> {
        self.released_next_fock_cache = None;
        if self.uses_released_default_topology() {
            input.charge_shell_charges.ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB released KFOCK energy needs charge-channel shell charges".to_string(),
                )
            })?;
            let kfock = self.kfock_mut().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB released KFOCK energy is missing its runtime state".to_string(),
                )
            })?;
            kfock.refresh_live_shell_charge_source_from_input(input, true)?;
            kfock.validate_input(input, None)?;
            let mut energy = 0.0;
            let mut ao_caches = Vec::with_capacity(input.nspin);
            let mut scalar_responses = Vec::with_capacity(input.nspin);
            for spin in 0..input.nspin {
                let blocks = kfock.exact_blocks_for_density(
                    input.density[spin].view(),
                    input.overlap.view(),
                )?;
                let (cache, scalar_response) = kfock
                    .production_cache_and_scalar_response_with_nspin_and_exact_blocks(
                        input.structure,
                        input.basis,
                        input.overlap.view(),
                        input.density[spin].view(),
                        input.nspin,
                        Some(&blocks),
                    )?;
                energy += mfx_energy_from_fock(cache.view(), input.density[spin].view())?;
                ao_caches.push(cache);
                scalar_responses.push(scalar_response);
            }
            if let Some(generation) = generation {
                self.released_next_fock_cache = Some(GxtbReleasedNextFockCache {
                    generation,
                    ao_caches,
                    scalar_responses,
                });
            }
            return Ok(energy);
        }

        let e_mfx = if self.term_weights.mfx == 0.0 {
            0.0
        } else {
            gxtb_mfx_energy_for_input(self.mfx(), input, self.term_weights)?
        };
        let e_ofx = if self.term_weights.ofx == 0.0 {
            0.0
        } else {
            self.ofx_mut().energy(input)?
        };
        let recovered_weight = self.term_weights.recovered_kfock_hadamard;
        let e_recovered =
            recovered_kfock_hadamard_energy(self.kfock_mut(), input, recovered_weight)?;
        let total_without_recovered_kfock =
            self.term_weights.mfx * e_mfx + self.term_weights.ofx * e_ofx;
        let total = total_without_recovered_kfock
            + self.term_weights.recovered_kfock_hadamard * e_recovered;
        if diagnostic_env_var_os!(GXTB_EXCHANGE_TRACE_ENV).is_some() {
            eprintln!(
                "DBG_GXTB_EXCHANGE e_mfx={:.16e} e_ofx={:.16e} e_recovered_kfock_hadamard={:.16e} total={:.16e} total_without_recovered_kfock={:.16e} weight_mfx={:.16e} weight_ofx={:.16e} weight_recovered={:.16e}",
                e_mfx,
                e_ofx,
                e_recovered,
                total,
                total_without_recovered_kfock,
                self.term_weights.mfx,
                self.term_weights.ofx,
                self.term_weights.recovered_kfock_hadamard
            );
        }
        Ok(total)
    }

    fn clear_transient_cache(&mut self) {
        self.released_next_fock_cache = None;
    }

    fn add_gradient_sigma(
        &mut self,
        input: DenseFockInput<'_>,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<()> {
        add_mfx_ofx_gradient_sigma_for_input(
            self.mfx(),
            self.ofx(),
            input,
            gradient,
            sigma,
            self.term_weights.mfx,
            self.term_weights.ofx,
        )?;
        let recovered_weight = self.term_weights.recovered_kfock_hadamard;
        add_recovered_kfock_hadamard_gradient_sigma_for_input(
            self.kfock_mut(),
            input,
            gradient,
            sigma,
            recovered_weight,
        )
    }
}

fn add_scaled_recovered_kfock_hadamard_contribution(
    kfock: Option<&mut GxtbKfockDenseFock>,
    input: DenseFockInput<'_>,
    fock: &mut [Array2<Real>],
    scale: Real,
) -> Result<()> {
    let Some(kfock) = kfock else {
        if scale == 0.0 {
            return Ok(());
        }
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock Hadamard exchange needs recovered runtime state; got scale {scale}"
        )));
    };
    {
        kfock.refresh_live_shell_charge_source_from_input(input, scale != 0.0)?;
    }
    if scale == 0.0 {
        Ok(())
    } else {
        add_scaled_dense_fock_contribution(kfock, input, fock, scale)
    }
}

fn recovered_kfock_hadamard_energy(
    kfock: Option<&mut GxtbKfockDenseFock>,
    input: DenseFockInput<'_>,
    scale: Real,
) -> Result<Real> {
    let Some(kfock) = kfock else {
        if scale == 0.0 {
            return Ok(0.0);
        }
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock Hadamard exchange needs recovered runtime state; got scale {scale}"
        )));
    };
    {
        kfock.refresh_live_shell_charge_source_from_input(input, scale != 0.0)?;
    }
    if scale == 0.0 {
        Ok(0.0)
    } else {
        kfock.energy(input)
    }
}

fn add_scaled_dense_fock_contribution(
    contribution: &mut dyn DenseFockContribution,
    input: DenseFockInput<'_>,
    fock: &mut [Array2<Real>],
    scale: Real,
) -> Result<()> {
    if scale == 0.0 {
        return Ok(());
    }
    if scale == 1.0 {
        return contribution.add_fock(input, fock);
    }

    let mut delta = fock
        .iter()
        .map(|matrix| Array2::zeros(matrix.dim()))
        .collect::<Vec<_>>();
    contribution.add_fock(input, &mut delta)?;
    for spin in 0..input.nspin {
        fock[spin] += &(delta[spin].mapv(|value| scale * value));
    }
    Ok(())
}

fn validate_square_same_shape(
    label: &str,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
) -> Result<()> {
    let shape = overlap.dim();
    if shape.0 != shape.1 || density.dim() != shape || gamma.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "{label} needs square overlap/density/gamma matrices with same shape, got {:?}, {:?}, {:?}",
            overlap.dim(),
            density.dim(),
            gamma.dim()
        )));
    }
    Ok(())
}

fn validate_bocorr_pair_matrix(
    label: &str,
    matrix: ArrayView2<'_, Real>,
    nat: usize,
) -> Result<()> {
    if matrix.dim() != (nat, nat) {
        return Err(Error::InvalidInput(format!(
            "g-xTB BO correction {label} must have shape ({nat}, {nat}), got {:?}",
            matrix.dim()
        )));
    }
    for ((iat, jat), value) in matrix.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB BO correction {label} ({iat},{jat}) must be finite, got {value}"
            )));
        }
    }
    Ok(())
}

fn validate_bocorr_atom_parameters(atom_parameters: &GxtbMfxAtomParameters) -> Result<()> {
    if atom_parameters.coefficient_scale.len() != atom_parameters.coefficient_radius.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB BO correction atom parameter length mismatch: {} scales and {} radii",
            atom_parameters.coefficient_scale.len(),
            atom_parameters.coefficient_radius.len()
        )));
    }

    for (iat, (&scale, &radius)) in atom_parameters
        .coefficient_scale
        .iter()
        .zip(&atom_parameters.coefficient_radius)
        .enumerate()
    {
        if !scale.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB BO correction pa_fock_cscale atom {iat} must be finite, got {scale}"
            )));
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB BO correction pa_fock_crad atom {iat} must be finite and positive, got {radius}"
            )));
        }
    }

    Ok(())
}

fn gxtb_fock_shell_scaling_by_atom_shell(
    basis: &BasisSet,
    table: &[Real],
    table_name: &str,
) -> Result<Array2<Real>> {
    let (max_shells, nat) = validate_gxtb_fock_atom_shell_basis(basis, table_name)?;
    let mut descriptor = Array2::zeros((max_shells, nat));
    for iat in 0..nat {
        let shell_start = basis.ish_at[iat];
        let shell_end = shell_start.checked_add(basis.nsh_at[iat]).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB {table_name} shell range for atom {iat} overflows"
            ))
        })?;
        if shell_end > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB {table_name} shell range for atom {iat} ends at {shell_end}, beyond {} shells",
                basis.nsh
            )));
        }

        for (local_shell, ish) in (shell_start..shell_end).enumerate() {
            let angular = shell_angular_from_ao_count(basis.nao_sh[ish], ish)?;
            let value = table.get(angular).copied().ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB {table_name} table does not cover angular momentum l={angular}"
                ))
            })?;
            descriptor[[local_shell, iat]] = value;
        }
    }

    Ok(descriptor)
}

fn gxtb_fock_shell_hardness_tables(
    structure: &Structure,
    basis: &BasisSet,
) -> Result<(Array2<Real>, Array2<Real>)> {
    if structure.natoms == 0 {
        return Err(Error::InvalidInput(
            "g-xTB onsite-FX slot 0x178 needs at least one atom".to_string(),
        ));
    }
    if structure.elements.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX slot 0x178 needs {} elements, got {}",
            structure.natoms,
            structure.elements.len()
        )));
    }

    let (max_shells, nat) = validate_gxtb_fock_atom_shell_basis(basis, "slot 0x178")?;
    if nat != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB onsite-FX slot 0x178 basis has {nat} atoms, structure has {}",
            structure.natoms
        )));
    }

    let mut shell_hardness = Array2::zeros((max_shells, nat));
    let mut average_exponent = Array2::zeros((max_shells, nat));
    for atom in 0..nat {
        let z = structure.elements[atom].atomic_number() as usize;
        for local_shell in 0..basis.nsh_at[atom] {
            let hardness = gxtb_mfx_shell_hardness(z, local_shell).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB onsite-FX slot 0x178 shell hardness table does not cover atom {atom} with Z={z}, local shell {local_shell}"
                ))
            })?;
            let xi = gxtb_mfx_average_exponent(z, local_shell).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB onsite-FX slot 0x178 averaging-exponent table does not cover atom {atom} with Z={z}, local shell {local_shell}"
                ))
            })?;
            validate_positive_fock_hardness(hardness, "atom", atom, local_shell)?;
            validate_fock_average_exponent(xi, "atom", atom, local_shell)?;
            shell_hardness[[local_shell, atom]] = hardness;
            average_exponent[[local_shell, atom]] = xi;
        }
    }

    Ok((shell_hardness, average_exponent))
}

fn validate_gxtb_fock_atom_shell_descriptor(
    basis: &BasisSet,
    descriptor: ArrayView2<'_, Real>,
    label: &str,
) -> Result<(usize, usize)> {
    let (max_shells, nat) = validate_gxtb_fock_atom_shell_basis(basis, label)?;
    if descriptor.dim() != (max_shells, nat) {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} atom-shell descriptor must have shape ({max_shells}, {nat}), got {:?}",
            descriptor.dim()
        )));
    }
    Ok((max_shells, nat))
}

fn validate_gxtb_fock_onecenter_tensor_inputs(
    structure: &Structure,
    basis: &BasisSet,
) -> Result<(usize, usize)> {
    if structure.natoms == 0 {
        return Err(Error::InvalidInput(
            "g-xTB one-center exchange slot 0x208 needs at least one atom".to_string(),
        ));
    }
    if structure.elements.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB one-center exchange slot 0x208 needs {} elements, got {}",
            structure.natoms,
            structure.elements.len()
        )));
    }

    let (max_shells, nat) = validate_gxtb_fock_atom_shell_basis(basis, "slot 0x208")?;
    if nat != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB one-center exchange slot 0x208 basis has {nat} atoms, structure has {}",
            structure.natoms
        )));
    }
    for atom in 0..nat {
        let z = structure.elements[atom].atomic_number() as usize;
        if z == 0 || z > gxtb_onecxints_data::MAX_ELEM {
            return Err(Error::InvalidInput(format!(
                "g-xTB one-center exchange slot 0x208 table does not cover atom {atom} with Z={z}"
            )));
        }
        let shell_start = basis.ish_at[atom];
        for local_shell in 0..basis.nsh_at[atom] {
            let ish = shell_start + local_shell;
            let angular = shell_angular_from_ao_count(basis.nao_sh[ish], ish)?;
            if angular >= gxtb_onecxints_data::MAX_ANGULAR {
                return Err(Error::InvalidInput(format!(
                    "g-xTB one-center exchange slot 0x208 supports s/p/d/f shells; shell {ish} has l={angular}"
                )));
            }
        }
    }

    Ok((max_shells, nat))
}

fn validate_gxtb_fock_atom_shell_basis(basis: &BasisSet, label: &str) -> Result<(usize, usize)> {
    if basis.nsh_at.is_empty() {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} descriptor needs at least one atom"
        )));
    }
    if basis.nsh != basis.nao_sh.len()
        || basis.nsh != basis.iao_sh.len()
        || basis.nsh != basis.sh2at.len()
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} descriptor basis shell mappings are inconsistent for {} shells",
            basis.nsh
        )));
    }
    if basis.nsh_at.len() != basis.ish_at.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} descriptor atom shell mappings differ: nsh_at={} ish_at={}",
            basis.nsh_at.len(),
            basis.ish_at.len()
        )));
    }

    let max_shells = basis.nsh_at.iter().copied().max().unwrap_or(0);
    if max_shells == 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} descriptor has no atom-local shells"
        )));
    }

    for iat in 0..basis.nsh_at.len() {
        let shell_start = basis.ish_at[iat];
        let shell_end = shell_start.checked_add(basis.nsh_at[iat]).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB {label} shell range for atom {iat} overflows"
            ))
        })?;
        if shell_end > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB {label} shell range for atom {iat} ends at {shell_end}, beyond {} shells",
                basis.nsh
            )));
        }
        for ish in shell_start..shell_end {
            if basis.sh2at[ish] != iat {
                return Err(Error::InvalidInput(format!(
                    "g-xTB {label} shell {ish} maps to atom {}, expected {iat}",
                    basis.sh2at[ish]
                )));
            }
        }
    }

    Ok((max_shells, basis.nsh_at.len()))
}

fn validate_nonnegative_fock_scale(
    value: Real,
    role: &str,
    atom: usize,
    local_shell: usize,
) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB Fock onsite-RI {role} scale for atom {atom} local shell {local_shell} must be finite and non-negative, got {value}"
        )));
    }
    Ok(())
}

fn validate_positive_fock_hardness(
    value: Real,
    role: &str,
    atom: usize,
    local_shell: usize,
) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB Fock onsite-FX {role} shell hardness for atom {atom} local shell {local_shell} must be finite and positive, got {value}"
        )));
    }
    Ok(())
}

fn validate_fock_average_exponent(
    value: Real,
    role: &str,
    atom: usize,
    local_shell: usize,
) -> Result<()> {
    if !value.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB Fock onsite-FX {role} averaging exponent for atom {atom} local shell {local_shell} must be finite, got {value}"
        )));
    }
    Ok(())
}

fn hadamard(lhs: ArrayView2<'_, Real>, rhs: ArrayView2<'_, Real>) -> Array2<Real> {
    debug_assert_eq!(lhs.dim(), rhs.dim());
    Array2::from_shape_fn(lhs.dim(), |index| lhs[index] * rhs[index])
}

fn validate_ofx_matrix_inputs(
    basis: &BasisSet,
    label: &str,
    dual_density: ArrayView2<'_, Real>,
    lambda: ArrayView2<'_, Real>,
) -> Result<()> {
    let shape = (basis.nao, basis.nao);
    if basis.nao == 0 {
        return Err(Error::InvalidInput(format!(
            "{label} needs at least one AO"
        )));
    }
    if dual_density.dim() != shape || lambda.dim() != shape {
        return Err(Error::InvalidInput(format!(
            "{label} needs AO matrices with shape {:?}, got {:?} and {:?}",
            shape,
            dual_density.dim(),
            lambda.dim()
        )));
    }
    if basis.ao2at.len() != basis.nao || basis.ao2sh.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "{label} basis AO mappings need {} entries, got ao2at={} and ao2sh={}",
            basis.nao,
            basis.ao2at.len(),
            basis.ao2sh.len()
        )));
    }
    if basis.nsh != basis.nao_sh.len()
        || basis.nsh != basis.iao_sh.len()
        || basis.nsh != basis.sh2at.len()
    {
        return Err(Error::InvalidInput(format!(
            "{label} basis shell mappings are inconsistent for {} shells",
            basis.nsh
        )));
    }
    if basis.nsh_at.len() != basis.ish_at.len() {
        return Err(Error::InvalidInput(format!(
            "{label} basis atom shell mappings differ: nsh_at={} ish_at={}",
            basis.nsh_at.len(),
            basis.ish_at.len()
        )));
    }
    for iat in 0..basis.nsh_at.len() {
        let shell_start = basis.ish_at[iat];
        let shell_end = shell_start.checked_add(basis.nsh_at[iat]).ok_or_else(|| {
            Error::InvalidInput(format!("{label} shell range for atom {iat} overflows"))
        })?;
        if shell_end > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "{label} shell range for atom {iat} ends at {shell_end}, beyond {} shells",
                basis.nsh
            )));
        }
    }
    for ish in 0..basis.nsh {
        let ao_start = basis.iao_sh[ish];
        let ao_end = ao_start.checked_add(basis.nao_sh[ish]).ok_or_else(|| {
            Error::InvalidInput(format!("{label} AO range for shell {ish} overflows"))
        })?;
        if ao_end > basis.nao {
            return Err(Error::InvalidInput(format!(
                "{label} AO range for shell {ish} ends at {ao_end}, beyond {} AOs",
                basis.nao
            )));
        }
        shell_angular_from_ao_count(basis.nao_sh[ish], ish)?;
    }
    Ok(())
}

fn shell_angular_from_ao_count(ao_count: usize, shell: usize) -> Result<usize> {
    if ao_count == 0 || ao_count % 2 == 0 {
        return Err(Error::InvalidInput(format!(
            "OFX shell {shell} has invalid spherical AO count {ao_count}"
        )));
    }
    Ok((ao_count - 1) / 2)
}

fn ofx_rotational_factor(angular: usize, lhs_ao: usize, rhs_ao: usize) -> Real {
    let degeneracy = (2 * angular + 1) as Real;
    let delta = if lhs_ao == rhs_ao { 1.0 } else { 0.0 };
    (degeneracy * delta - 1.0) / degeneracy
}

fn validate_gxtb_ofx_lambda_inputs(
    structure: &Structure,
    basis: &BasisSet,
    fock_exchange_fraction: Real,
) -> Result<()> {
    if structure.natoms == 0 {
        return Err(Error::InvalidInput(
            "g-xTB OFX Lambda builder needs at least one atom".to_string(),
        ));
    }
    if structure.elements.len() != structure.natoms || structure.positions.len() != structure.natoms
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB OFX Lambda structure atom count {} does not match elements {} and positions {}",
            structure.natoms,
            structure.elements.len(),
            structure.positions.len()
        )));
    }
    if !fock_exchange_fraction.is_finite()
        || fock_exchange_fraction < 0.0
        || fock_exchange_fraction > 1.0
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB OFX Lambda alpha must be finite and in [0, 1], got {fock_exchange_fraction}"
        )));
    }
    if basis.nao == 0 || basis.nsh == 0 {
        return Err(Error::InvalidInput(
            "g-xTB OFX Lambda builder needs non-empty AO and shell bases".to_string(),
        ));
    }
    if basis.nsh_at.len() != structure.natoms || basis.ish_at.len() != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB OFX Lambda basis atom-shell mappings need {} atoms, got nsh_at={} and ish_at={}",
            structure.natoms,
            basis.nsh_at.len(),
            basis.ish_at.len()
        )));
    }
    if basis.ao2at.len() != basis.nao || basis.ao2sh.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB OFX Lambda basis AO mappings need {} entries, got ao2at={} and ao2sh={}",
            basis.nao,
            basis.ao2at.len(),
            basis.ao2sh.len()
        )));
    }
    if basis.nsh != basis.nao_sh.len()
        || basis.nsh != basis.iao_sh.len()
        || basis.nsh != basis.sh2at.len()
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB OFX Lambda basis shell mappings are inconsistent for {} shells",
            basis.nsh
        )));
    }

    for (iat, element) in structure.elements.iter().enumerate() {
        let z = element.atomic_number() as usize;
        if z == 0 || z > gxtb_onecxints_data::MAX_ELEM {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX one-center exchange table does not cover atom {iat} with Z={z}"
            )));
        }

        let shell_start = basis.ish_at[iat];
        let shell_end = shell_start.checked_add(basis.nsh_at[iat]).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB OFX Lambda shell range for atom {iat} overflows"
            ))
        })?;
        if shell_end > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX Lambda shell range for atom {iat} ends at {shell_end}, beyond {} shells",
                basis.nsh
            )));
        }
        for ish in shell_start..shell_end {
            if basis.sh2at[ish] != iat {
                return Err(Error::InvalidInput(format!(
                    "g-xTB OFX Lambda shell {ish} belongs to atom {}, expected atom {iat}",
                    basis.sh2at[ish]
                )));
            }
        }
    }

    for ish in 0..basis.nsh {
        if basis.sh2at[ish] >= structure.natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX Lambda shell {ish} maps to atom {}, beyond {} atoms",
                basis.sh2at[ish], structure.natoms
            )));
        }
        let angular = shell_angular_from_ao_count(basis.nao_sh[ish], ish)?;
        if angular >= gxtb_onecxints_data::MAX_ANGULAR {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX one-center exchange table supports s/p/d/f shells; shell {ish} has l={angular}"
            )));
        }

        let ao_start = basis.iao_sh[ish];
        let ao_end = ao_start.checked_add(basis.nao_sh[ish]).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB OFX Lambda AO range for shell {ish} overflows"
            ))
        })?;
        if ao_end > basis.nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX Lambda AO range for shell {ish} ends at {ao_end}, beyond {} AOs",
                basis.nao
            )));
        }
    }

    for iao in 0..basis.nao {
        if basis.ao2at[iao] >= structure.natoms {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX Lambda AO {iao} maps to atom {}, beyond {} atoms",
                basis.ao2at[iao], structure.natoms
            )));
        }
        if basis.ao2sh[iao] >= basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB OFX Lambda AO {iao} maps to shell {}, beyond {} shells",
                basis.ao2sh[iao], basis.nsh
            )));
        }
    }

    Ok(())
}

fn validate_gxtb_mfx_gamma_inputs(
    structure: &Structure,
    basis: &BasisSet,
    reference_distances: ArrayView2<'_, Real>,
) -> Result<()> {
    if structure.natoms == 0 {
        return Err(Error::InvalidInput(
            "g-xTB MFX AO gamma needs at least one atom".to_string(),
        ));
    }
    if structure.elements.len() != structure.natoms || structure.positions.len() != structure.natoms
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX structure atom count {} does not match elements {} and positions {}",
            structure.natoms,
            structure.elements.len(),
            structure.positions.len()
        )));
    }
    if reference_distances.dim() != (structure.natoms, structure.natoms) {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX reference-distance matrix must be {}x{}, got {:?}",
            structure.natoms,
            structure.natoms,
            reference_distances.dim()
        )));
    }
    for ((iat, jat), &distance) in reference_distances.indexed_iter() {
        if !distance.is_finite() || distance < 0.0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX reference distance ({iat},{jat}) must be finite and non-negative, got {distance}"
            )));
        }
    }
    if basis.nsh_at.len() != structure.natoms
        || basis.ish_at.len() != structure.natoms
        || basis.atom_types.len() != structure.natoms
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX basis atom mapping length does not match atom count {}",
            structure.natoms
        )));
    }
    if basis.nsh != basis.nsh_at.iter().sum::<usize>() {
        return Err(Error::InvalidInput(
            "g-xTB MFX basis shell count is inconsistent".to_string(),
        ));
    }
    if basis.nao != basis.nao_sh.iter().sum::<usize>() {
        return Err(Error::InvalidInput(
            "g-xTB MFX basis AO count is inconsistent".to_string(),
        ));
    }
    if basis.sh2at.len() != basis.nsh
        || basis.iao_sh.len() != basis.nsh
        || basis.nao_sh.len() != basis.nsh
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX basis shell mappings need {} entries",
            basis.nsh
        )));
    }
    if basis.ao2sh.len() != basis.nao || basis.ao2at.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX basis AO mappings need {} entries",
            basis.nao
        )));
    }
    for iat in 0..structure.natoms {
        let z = structure.elements[iat].atomic_number() as usize;
        let z0 = gxtb_mfx_element_index(z).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX parameters do not cover atomic number {z}"
            ))
        })?;
        let expected_shells = gxtb_xtb_param_data::NSHELL[z0];
        let actual_shells = basis.nsh_at[iat];
        if actual_shells != expected_shells {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX needs q-vSZP shell layout for atomic number {z}: expected {expected_shells} shells, got {actual_shells}"
            )));
        }
        let start = basis.ish_at[iat];
        let end = start.checked_add(actual_shells).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB MFX shell range for atom {iat} overflows usize"
            ))
        })?;
        if end > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX shell range for atom {iat} exceeds shell count {}",
                basis.nsh
            )));
        }
        for ish in start..end {
            if basis.sh2at[ish] != iat {
                return Err(Error::InvalidInput(format!(
                    "g-xTB MFX shell {ish} maps to atom {}, expected {iat}",
                    basis.sh2at[ish]
                )));
            }
            let ao_start = basis.iao_sh[ish];
            let ao_end = ao_start.checked_add(basis.nao_sh[ish]).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB MFX AO range for shell {ish} overflows usize"
                ))
            })?;
            if ao_end > basis.nao {
                return Err(Error::InvalidInput(format!(
                    "g-xTB MFX AO range for shell {ish} exceeds AO count {}",
                    basis.nao
                )));
            }
        }
    }
    Ok(())
}

fn atom_distance(structure: &Structure, iat: usize, jat: usize) -> Result<Real> {
    if iat == jat {
        return Ok(0.0);
    }
    let ri = structure.positions[iat];
    let rj = structure.positions[jat];
    let dx = ri.x - rj.x;
    let dy = ri.y - rj.y;
    let dz = ri.z - rj.z;
    let distance = (dx * dx + dy * dy + dz * dz).sqrt();
    if !distance.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB MFX atom-pair distance ({iat},{jat}) is not finite"
        )));
    }
    Ok(distance)
}
