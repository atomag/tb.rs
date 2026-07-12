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
            Self::GatedEq155LiveShellChargeDiagnostic => {
                "gated_eq155_live_shell_charge_diagnostic"
            }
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
            mfx: gxtb_exchange_weight_from_env(GXTB_EXCHANGE_WEIGHT_MFX_ENV, 0.0),
            ofx: gxtb_exchange_weight_from_env(GXTB_EXCHANGE_WEIGHT_OFX_ENV, 0.0),
            recovered_kfock_hadamard: gxtb_exchange_weight_from_env(
                GXTB_EXCHANGE_WEIGHT_KFOCK_ENV,
                GXTB_KFOCK_HADAMARD_GATE,
            ),
            same_center_mfx: gxtb_exchange_weight_from_env(
                GXTB_EXCHANGE_SAME_CENTER_MFX_SCALE_ENV,
                GXTB_SAME_CENTER_MFX_SCALE_DEFAULT,
            ),
            open_shell_same_center_mfx: gxtb_exchange_weight_from_env(
                GXTB_EXCHANGE_OPEN_SHELL_SAME_CENTER_MFX_SCALE_ENV,
                GXTB_OPEN_SHELL_SAME_CENTER_MFX_SCALE_DEFAULT,
            ),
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

fn gxtb_exchange_weight_from_env(name: &str, default: Real) -> Real {
    let Some(raw) = std::env::var_os(name) else {
        return default;
    };
    let value = raw.to_string_lossy();
    value.parse::<Real>().unwrap_or(default)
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
    if atom >= basis.ish_at.len() || atom >= basis.nsh_at.len() {
        return false;
    }
    let first_shell = basis.ish_at[atom];
    let nshell = basis.nsh_at[atom];
    (first_shell..first_shell + nshell).any(|ish| basis.nao_sh.get(ish).copied().unwrap_or(1) > 1)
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

/// Recovered one-center source route for the KFOCK replay branch.
///
/// Paper ownership points to the total-density dual matrix of SI Eq. 156.
/// The historical shell-charge route remains available for binary audit by
/// setting `TB_GXTB_KFOCK_SOURCE=shell`.
fn gxtb_kfock_runtime_with_default_source(
    structure: &Structure,
    basis: &BasisSet,
) -> Result<GxtbKfockDenseFock> {
    match std::env::var(GXTB_KFOCK_SOURCE_ENV) {
        Ok(value) => match value.trim().to_ascii_lowercase().as_str() {
            "eq156" | "dual" | "dual_density" | "dual-density" => {
                GxtbKfockDenseFock::from_gxtb_tables_with_eq156_dual_density_charge_source(
                    structure,
                    basis,
                )
            }
            "shell" | "qsh" | "live_shell" | "live_shell_charges" => {
                GxtbKfockDenseFock::from_gxtb_tables_with_live_shell_charges(structure, basis)
            }
            other => Err(Error::InvalidInput(format!(
                "unknown g-xTB KFOCK source selector '{other}'; expected eq156 or shell"
            ))),
        },
        Err(_) => GxtbKfockDenseFock::from_gxtb_tables_with_eq156_dual_density_charge_source(
            structure, basis,
        ),
    }
}

/// Combined dense exchange contribution for the verified g-xTB paper terms.
///
/// This object composes SI Sec. 1.15 MFX and SI Sec. 1.16 OFX as one
/// `DenseFockContribution`.  Table-backed constructors also carry the recovered
/// `get_kfock` Hadamard replay state so reverse-engineering fixtures can enable
/// it explicitly; the released whole-SCF default keeps that replay branch at
/// zero weight to prevent duplicate onsite-exchange contributions.
#[derive(Debug, Clone)]
pub struct GxtbMfxOfxDenseFock {
    mfx: GxtbMfxDenseFock,
    ofx: GxtbOfxDenseFock,
    kfock: Option<GxtbKfockDenseFock>,
    term_weights: GxtbExchangeTermWeights,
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
            mfx,
            ofx,
            kfock,
            term_weights,
        })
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
        let parameter_table = gxtb_kfock_parameter_table_from_ao_gamma(basis, mfx.gamma())?;
        let kfock = gxtb_kfock_runtime_with_default_source(structure, basis)?
            .with_parameter_table(parameter_table);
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
        let parameter_table = gxtb_kfock_parameter_table_from_ao_gamma(basis, mfx.gamma())?;
        let kfock = gxtb_kfock_runtime_with_default_source(structure, basis)?
            .with_parameter_table(parameter_table);
        Self::with_optional_kfock(
            mfx,
            GxtbOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)?,
            Some(kfock),
            GxtbExchangeTermWeights::binary_parity_defaults(),
        )
    }

    pub fn mfx(&self) -> &GxtbMfxDenseFock {
        &self.mfx
    }

    pub fn ofx(&self) -> &GxtbOfxDenseFock {
        &self.ofx
    }

    pub fn term_weights(&self) -> GxtbExchangeTermWeights {
        self.term_weights
    }

    /// Active exclusive exchange owner for this runtime.
    pub fn exchange_owner(&self) -> Result<Option<GxtbExchangeOwner>> {
        self.term_weights.owner()
    }

    pub fn recovered_kfock_source_ownership(&self) -> GxtbRecoveredKfockSourceOwnership {
        let Some(kfock) = self.kfock.as_ref() else {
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

        {
            for spin in 0..input.nspin {
                let density = input.density[spin].view();
                let mfx_fock = gxtb_scaled_mfx_fock_for_density(
                    input,
                    self.mfx.gamma.view(),
                    density,
                    self.term_weights,
                )?;
                let mfx_partition =
                    mfx_energy_from_fock_partitioned_by_atom(input.basis, mfx_fock.view(), density)?;
                e_mfx += mfx_partition.total;
                e_mfx_same_center += mfx_partition.same_center;
                e_mfx_offsite += mfx_partition.offsite;

                let dual_density = ofx_dual_density(input.overlap.view(), density)?;
                let ofx_assembly =
                    ofx_energy_eq155_assembly(input.basis, dual_density.view(), self.ofx.lambda())?;
                e_ofx += ofx_assembly.total;
                e_ofx_offdiagonal_pair += ofx_assembly.offdiagonal_pair_energy;
                e_ofx_rotational_shell += ofx_assembly.rotational_shell_energy;
            }
        }

        let e_recovered = recovered_kfock_hadamard_energy(
            self.kfock.as_mut(),
            input,
            self.term_weights.recovered_kfock_hadamard,
        )?;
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
        if self.kfock.is_some() && self.term_weights.recovered_kfock_hadamard != 0.0 {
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
            &self.mfx,
            &self.ofx,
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
            &self.mfx,
            &self.ofx,
            input,
            &mut gradient,
            &mut sigma,
            self.term_weights.mfx,
            self.term_weights.ofx,
        )?;
        add_recovered_kfock_hadamard_gradient_sigma_for_input(
            self.kfock.as_mut(),
            input,
            &mut gradient,
            &mut sigma,
            self.term_weights.recovered_kfock_hadamard,
        )?;
        Ok((gradient, sigma))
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
        let nao = basis.nao();
        if overlap.dim() != (nao, nao) || overlap_derivative.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "g-xTB exchange overlap directional derivative needs overlap/dS shape ({nao},{nao}), got {:?} and {:?}",
                overlap.dim(),
                overlap_derivative.dim()
            )));
        }
        if density.len() < nspin {
            return Err(Error::InvalidInput(format!(
                "g-xTB exchange overlap directional derivative requested {nspin} spin channels but only {} are available",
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
        let zero_gamma_derivative = Array2::<Real>::zeros((nao, nao));
        let zero_lambda_derivative = Array2::<Real>::zeros((nao, nao));
        let mut directional_derivative = 0.0;

        if self.term_weights.recovered_kfock_hadamard != 0.0 {
            let Some(kfock) = self.kfock.as_mut() else {
                return Err(Error::InvalidInput(format!(
                    "g-xTB recovered get_kfock Hadamard overlap derivative needs recovered runtime state; got scale {}",
                    self.term_weights.recovered_kfock_hadamard
                )));
            };
            kfock.refresh_live_shell_charge_source_from_input(input, true)?;
        }

        for spin in 0..nspin {
            let channel_density = density[spin].view();
            if channel_density.dim() != (nao, nao) {
                return Err(Error::InvalidInput(format!(
                    "g-xTB exchange overlap directional derivative density channel {spin} has shape {:?}, expected ({nao},{nao})",
                    channel_density.dim()
                )));
            }

            if self.term_weights.mfx != 0.0 {
                let mfx_derivative = mfx_fock_matrix_eq153_coordinate_derivative(
                    overlap.view(),
                    channel_density,
                    self.mfx.gamma.view(),
                    overlap_derivative.view(),
                    zero_gamma_derivative.view(),
                )?;
                directional_derivative += self.term_weights.mfx
                    * mfx_energy_from_fock(mfx_derivative.fock_derivative.view(), channel_density)?;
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
                        self.ofx.lambda(),
                        zero_lambda_derivative.view(),
                    )?;
            }

            if self.term_weights.recovered_kfock_hadamard != 0.0 {
                let fock_derivative = recovered_kfock_hadamard_directional_fock_derivative(
                    self.kfock.as_ref().ok_or_else(|| {
                        Error::InvalidInput(
                            "g-xTB recovered get_kfock Hadamard overlap derivative lost runtime state"
                                .to_string(),
                        )
                    })?,
                    input,
                    channel_density,
                    overlap_derivative.view(),
                    zero_gamma_derivative.view(),
                )?;
                directional_derivative += self.term_weights.recovered_kfock_hadamard
                    * mfx_energy_from_fock(fock_derivative.view(), channel_density)?;
            }
        }

        Ok(directional_derivative)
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
            self.mfx.gamma(),
            self.ofx.lambda(),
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
            self.mfx.gamma(),
            self.ofx.lambda(),
            GxtbExchangeTermWeights {
                mfx: self.term_weights.mfx,
                ofx: self.term_weights.ofx,
                recovered_kfock_hadamard: 0.0,
                same_center_mfx: self.term_weights.same_center_mfx,
                open_shell_same_center_mfx: self
                    .term_weights
                    .open_shell_same_center_mfx,
            },
        )?;
        let scale = self.term_weights.recovered_kfock_hadamard;
        if scale == 0.0 {
            return Ok(output);
        }

        let mut recovered = (0..nspin)
            .map(|_| Array2::zeros((basis.nao(), basis.nao())))
            .collect::<Vec<_>>();
        add_scaled_recovered_kfock_hadamard_contribution(
            self.kfock.as_mut(),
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

    let source_input = DenseFockInput {
        structure,
        basis,
        overlap,
        density,
        nspin,
        charge_shell_charges: None,
    };
    let same_center_scale =
        gxtb_same_center_mfx_scale_for_input(source_input, term_weights);

    {
        for spin in 0..nspin {
            let mut mfx =
                mfx_fock_matrix_eq153_assembly(overlap.view(), density[spin].view(), gamma)?;
            gxtb_apply_same_center_mfx_scale(
                structure,
                basis,
                &mut mfx.fock,
                same_center_scale,
            )?;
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
                let overlap_derivative = exchange_overlap_derivative_pair_matrix(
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

fn recovered_kfock_source_stage_overlap_derivative(
    basis: &BasisSet,
    density: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    overlap_derivative: ArrayView2<'_, Real>,
    onecenter_shell_tensor: ArrayView3<'_, Real>,
    one_based_column: usize,
) -> Result<GxtbKfockRecoveredSourceStage> {
    let density_overlap_derivative = density.dot(&overlap_derivative);
    let density_overlap = density.dot(&overlap);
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
    let current_atom = gxtb_current_atom_from_one_based_ao_column(
        basis,
        one_based_column,
        "get_kfock overlap-derivative source stage",
    )?;
    let onsite_fx_vectors = gxtb_kfock_onsite_fx_vectors_from_inputs_onecenter(
        &onsite_fx_inputs,
        basis,
        onecenter_shell_tensor,
        current_atom,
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

fn recovered_kfock_hadamard_directional_fock_derivative(
    kfock: &GxtbKfockDenseFock,
    input: DenseFockInput<'_>,
    density: ArrayView2<'_, Real>,
    overlap_derivative: ArrayView2<'_, Real>,
    gamma_derivative: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    let replay = kfock.replay_for_density_with_nspin(
        input.structure,
        input.basis,
        input.overlap.view(),
        density,
        input.nspin,
    )?;
    let source_family_derivative = gxtb_kfock_general_source_family_overlap_derivative(
        input.basis,
        density,
        input.overlap.view(),
        overlap_derivative,
    )?;
    let dynamic_onecenter_shell_tensor =
        if kfock.onecenter_shell_tensor_source
            == GxtbKfockOnecenterShellTensorSource::Eq156DualDensityChargeSourceWindow
        {
            Some(gxtb_kfock_charge_scaled_onecenter_tensor_from_eq156_dual_density(
                input.structure,
                input.basis,
                input.overlap.view(),
                density,
            )?)
        } else {
            None
        };
    let live_onecenter_shell_tensor = dynamic_onecenter_shell_tensor
        .as_ref()
        .map(|tensor| tensor.view())
        .unwrap_or_else(|| kfock.onecenter_shell_tensor.view());
    let mut source_stage_derivative = recovered_kfock_source_stage_overlap_derivative(
        input.basis,
        density,
        input.overlap.view(),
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
        let current_atom = gxtb_current_atom_from_one_based_ao_column(
            input.basis,
            replay.source_stage.one_based_column,
            "get_kfock Eq.156 one-center overlap derivative",
        )?;
        let tensor_source_vectors = gxtb_kfock_onsite_fx_vectors_from_inputs_onecenter(
            &replay.source_stage.onsite_fx_inputs,
            input.basis,
            onecenter_tensor_derivative.view(),
            current_atom,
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
    if scale == 0.0 {
        return Ok(());
    }

    kfock.refresh_live_shell_charge_source_from_input(input, true)?;
    kfock.validate_input(input, None)?;

    let nat = input.structure.natoms;
    let nao = input.basis.nao();
    if gradient.dim() != (nat, 3) {
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock gradient target has shape {:?}, expected ({nat},3)",
            gradient.dim()
        )));
    }
    if sigma.dim() != (3, 3) {
        return Err(Error::InvalidInput(format!(
            "g-xTB recovered get_kfock sigma target has shape {:?}, expected (3,3)",
            sigma.dim()
        )));
    }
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
    let reference_distances = gxtb_mfx_reference_distances_from_tables(input.structure)?;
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
                let overlap_derivative = exchange_overlap_derivative_pair_matrix(
                    input.basis,
                    iat,
                    jat,
                    r2,
                    &vector,
                    direction,
                )?;
                let gamma_derivative = mfx_gamma_derivative_pair_matrix(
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
                )?;

                let mut directional_derivative = 0.0;
                for spin in 0..input.nspin {
                    let fock_derivative = recovered_kfock_hadamard_directional_fock_derivative(
                        kfock,
                        input,
                        input.density[spin].view(),
                        overlap_derivative.view(),
                        gamma_derivative.view(),
                    )?;
                    directional_derivative += scale
                        * mfx_energy_from_fock(fock_derivative.view(), input.density[spin].view())?;
                }

                pair_derivative[direction] = directional_derivative;
                gradient[[iat, direction]] += directional_derivative;
                gradient[[jat, direction]] -= directional_derivative;
            }

            for alpha in 0..3 {
                for beta in 0..3 {
                    sigma[[alpha, beta]] += pair_derivative[alpha] * vector[beta];
                }
            }
        }
    }

    Ok(())
}

fn exchange_overlap_derivative_pair_matrix(
    basis: &BasisSet,
    iat: usize,
    jat: usize,
    r2: Real,
    vector: &[Real; 3],
    direction: usize,
) -> Result<Array2<Real>> {
    let nao = basis.nao();
    let mut derivative = Array2::zeros((nao, nao));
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
                    let value = dstmp[direction][[nu, mu]];
                    derivative[[jao0 + nu, iao0 + mu]] = value;
                    derivative[[iao0 + mu, jao0 + nu]] = value;
                }
            }
        }
    }

    Ok(derivative)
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
    let nao = basis.nao();
    let mut derivative = Array2::zeros((nao, nao));
    let component_scale = vector[direction] / distance;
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
            let radial_derivative =
                mfx_screened_gamma_radial_derivative_from_effective_hardness(
                    distance,
                    reference_distance,
                    effective_hardness,
                    parameters,
                )?;
            let value = radial_derivative * component_scale;

            for mu in 0..ni {
                for nu in 0..nj {
                    derivative[[iao0 + mu, jao0 + nu]] = value;
                    derivative[[jao0 + nu, iao0 + mu]] = value;
                }
            }
        }
    }

    Ok(derivative)
}

fn gxtb_exchange_cgto_for_shell<'a>(
    basis: &'a BasisSet,
    atom: usize,
    shell: usize,
) -> Result<&'a Cgto> {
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

fn add_scaled_gxtb_mfx_contribution(
    mfx: &GxtbMfxDenseFock,
    input: DenseFockInput<'_>,
    fock: &mut [Array2<Real>],
    term_weights: GxtbExchangeTermWeights,
) -> Result<()> {
    if term_weights.mfx == 0.0 {
        return Ok(());
    }
    mfx.validate_input(input, Some(fock.len()))?;
    for spin in 0..input.nspin {
        if fock[spin].dim() != mfx.gamma.dim() {
            return Err(Error::InvalidInput(format!(
                "g-xTB scaled MFX Fock channel {spin} shape {:?} does not match AO gamma shape {:?}",
                fock[spin].dim(),
                mfx.gamma.dim()
            )));
        }
    }

    for spin in 0..input.nspin {
        let delta = gxtb_scaled_mfx_fock_for_density(
            input,
            mfx.gamma.view(),
            input.density[spin].view(),
            term_weights,
        )?;
        fock[spin] += &delta.mapv(|value| term_weights.mfx * value);
    }
    Ok(())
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
    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<Real>]) -> Result<()> {
        add_scaled_gxtb_mfx_contribution(&self.mfx, input, fock, self.term_weights)?;
        add_scaled_dense_fock_contribution(&mut self.ofx, input, fock, self.term_weights.ofx)?;
        add_scaled_recovered_kfock_hadamard_contribution(
            self.kfock.as_mut(),
            input,
            fock,
            self.term_weights.recovered_kfock_hadamard,
        )?;
        Ok(())
    }

    fn energy(&mut self, input: DenseFockInput<'_>) -> Result<Real> {
        let e_mfx = gxtb_mfx_energy_for_input(&self.mfx, input, self.term_weights)?;
        let e_ofx = self.ofx.energy(input)?;
        let e_recovered = recovered_kfock_hadamard_energy(
            self.kfock.as_mut(),
            input,
            self.term_weights.recovered_kfock_hadamard,
        )?;
        let total_without_recovered_kfock = self.term_weights.mfx * e_mfx + self.term_weights.ofx * e_ofx;
        let total = total_without_recovered_kfock
            + self.term_weights.recovered_kfock_hadamard * e_recovered;
        if std::env::var_os(GXTB_EXCHANGE_TRACE_ENV).is_some() {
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

    fn add_gradient_sigma(
        &mut self,
        input: DenseFockInput<'_>,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<()> {
        add_mfx_ofx_gradient_sigma_for_input(
            &self.mfx,
            &self.ofx,
            input,
            gradient,
            sigma,
            self.term_weights.mfx,
            self.term_weights.ofx,
        )?;
        add_recovered_kfock_hadamard_gradient_sigma_for_input(
            self.kfock.as_mut(),
            input,
            gradient,
            sigma,
            self.term_weights.recovered_kfock_hadamard,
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

fn gxtb_current_atom_from_one_based_ao_column(
    basis: &BasisSet,
    one_based_column: usize,
    label: &str,
) -> Result<usize> {
    if one_based_column == 0 || one_based_column > basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} one-based AO column must be in 1..={}, got {one_based_column}",
            basis.nao
        )));
    }
    if basis.ao2at.len() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} basis AO-to-atom mapping needs {} entries, got {}",
            basis.nao,
            basis.ao2at.len()
        )));
    }
    let atom = basis.ao2at[one_based_column - 1];
    if atom >= basis.nsh_at.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB {label} AO column {one_based_column} maps to atom {atom}, beyond {} atoms",
            basis.nsh_at.len()
        )));
    }
    Ok(atom)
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
