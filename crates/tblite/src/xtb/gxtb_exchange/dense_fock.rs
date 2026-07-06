/// AO-gamma backed dense MFX contribution for the SCF dense-Fock hook.
///
/// This is the production boundary for SI Eqs. 151-153. The table-backed
/// constructor builds the AO-expanded `gamma^MFX` matrix with SI Eq. 149; the
/// remaining exchange work is to recover the binary constructor defaults,
/// default `R0_AB` source, and onsite exchange correction.
#[derive(Debug, Clone)]
pub struct GxtbMfxDenseFock {
    gamma: Array2<Real>,
}

impl GxtbMfxDenseFock {
    pub fn from_ao_gamma(gamma: Array2<Real>) -> Result<Self> {
        if gamma.nrows() == 0 || gamma.nrows() != gamma.ncols() {
            return Err(Error::InvalidInput(format!(
                "g-xTB MFX AO gamma must be non-empty and square, got {:?}",
                gamma.dim()
            )));
        }
        Ok(Self { gamma })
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
        Self::from_ao_gamma(gamma)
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
    name: "recovered get_kfock Hadamard clusters",
    scale: 0.0,
    reason: "released whole-SCF default uses the SI MFX+OFX exchange surface; the recovered get_kfock Hadamard replay is retained only as an explicit diagnostic branch",
}];
const GXTB_NO_INACTIVE_EXCHANGE_TERMS: [GxtbInactiveExchangeTerm; 0] = [];

impl GxtbExchangeTermWeights {
    /// Default released-runtime weights for SI Secs. 1.15-1.16 exchange.
    ///
    /// MFX and OFX are active in the default SCF Fock.  The recovered
    /// `get_kfock` Hadamard replay branch remains explicitly constructible, but
    /// is disabled here to avoid double-counting the OFX onsite exchange
    /// surface during whole-SCF trajectories.
    pub fn binary_parity_defaults() -> Self {
        Self {
            mfx: 1.0,
            ofx: 1.0,
            recovered_kfock_hadamard: GXTB_KFOCK_HADAMARD_GATE,
        }
    }

    /// Explicit MFX/OFX-only weights for tests and source diagnostics that do
    /// not carry recovered `get_kfock` runtime state.
    pub fn mfx_ofx_only() -> Self {
        Self {
            mfx: 1.0,
            ofx: 1.0,
            recovered_kfock_hadamard: 0.0,
        }
    }

    fn validate(self, has_recovered_kfock_runtime: bool) -> Result<()> {
        for (name, value) in [
            ("MFX", self.mfx),
            ("OFX", self.ofx),
            (
                "recovered get_kfock Hadamard",
                self.recovered_kfock_hadamard,
            ),
        ] {
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB exchange term weight {name} must be finite, got {value}"
                )));
            }
        }
        if self.recovered_kfock_hadamard != 0.0 && !has_recovered_kfock_runtime {
            return Err(Error::InvalidInput(format!(
                "g-xTB recovered get_kfock Hadamard exchange needs recovered runtime state; got scale {}",
                self.recovered_kfock_hadamard
            )));
        }
        Ok(())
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
        let kfock = GxtbKfockDenseFock::from_gxtb_tables_with_live_shell_charges(
            structure, basis,
        )?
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
        let kfock = GxtbKfockDenseFock::from_gxtb_tables_with_live_shell_charges(
            structure, basis,
        )?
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
        let e_mfx = self.mfx.energy(input)?;
        let e_ofx = self.ofx.energy(input)?;
        let e_recovered = recovered_kfock_hadamard_energy(
            self.kfock.as_mut(),
            input,
            self.term_weights.recovered_kfock_hadamard,
        )?;
        let total = self.term_weights.mfx * e_mfx
            + self.term_weights.ofx * e_ofx
            + self.term_weights.recovered_kfock_hadamard * e_recovered;
        Ok(GxtbDenseExchangeEnergy {
            mfx: e_mfx,
            ofx: e_ofx,
            recovered_kfock_hadamard: e_recovered,
            total,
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
        let mfx =
            mfx_fock_matrix_eq153_assembly(overlap.view(), density[spin].view(), gamma)?;
        let dual_density = ofx_dual_density(overlap.view(), density[spin].view())?;
        let ofx =
            ofx_fock_matrix_eq159_assembly(basis, overlap.view(), dual_density.view(), lambda)?;

        let mut kao =
            mfx.fock.mapv(|value| term_weights.mfx * value);
        kao += &ofx.fock.mapv(|value| term_weights.ofx * value);

        mfx_assemblies.push(mfx);
        ofx_dual_density_sources.push(dual_density);
        ofx_assemblies.push(ofx);
        recovered_kfock_hadamard.push(Array2::zeros((nao, nao)));
        kao_exchange.push(kao);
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
                    * (sources.vsh_exchange[[sh_mu, spin]]
                        + sources.vsh_exchange[[sh_nu, spin]]);
            }
        }
    }
    Ok(())
}

impl DenseFockContribution for GxtbMfxOfxDenseFock {
    fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<Real>]) -> Result<()> {
        add_scaled_dense_fock_contribution(&mut self.mfx, input, fock, self.term_weights.mfx)?;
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
        let e_mfx = self.mfx.energy(input)?;
        let e_ofx = self.ofx.energy(input)?;
        let e_recovered = recovered_kfock_hadamard_energy(
            self.kfock.as_mut(),
            input,
            self.term_weights.recovered_kfock_hadamard,
        )?;
        let total = self.term_weights.mfx * e_mfx
            + self.term_weights.ofx * e_ofx
            + self.term_weights.recovered_kfock_hadamard * e_recovered;
        if std::env::var_os(GXTB_EXCHANGE_TRACE_ENV).is_some() {
            eprintln!(
                "DBG_GXTB_EXCHANGE e_mfx={:.16e} e_ofx={:.16e} e_recovered_kfock_hadamard={:.16e} total={:.16e} weight_mfx={:.16e} weight_ofx={:.16e} weight_recovered={:.16e}",
                e_mfx,
                e_ofx,
                e_recovered,
                total,
                self.term_weights.mfx,
                self.term_weights.ofx,
                self.term_weights.recovered_kfock_hadamard
            );
        }
        Ok(total)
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
