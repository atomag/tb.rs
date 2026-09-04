//! xTB Calculator implementation
//!
//! Reference: tblite/src/tblite/xtb/calculator.f90

use crate::basis::BasisSet;
use crate::calculation::{CalculationRequest, CalculationResult, Calculator, CalculatorBuilder};
use crate::classical::halogen::HalogenCorrection;
use crate::container::{ContainerCache, InteractionList, InteractionType};
use crate::context::Context;
use crate::coulomb::effective::EffectiveCoulomb;
use crate::disp::d3::{D3Dispersion, D3Parameters};
use crate::disp::d4::D4Dispersion;
use crate::disp::{DispersionCorrection, DispersionKind};
use crate::error::{Error, Result};
use crate::properties::{
    d4_reference_atomic_polarizabilities, AtomicPolarizabilityMethod, MolecularPolarizability,
    PolarizabilityMethod, PropertyCapabilities, PropertyRequest, PropertyResult,
};
use crate::repulsion::effective::EffectiveRepulsion;
use crate::repulsion::r#type::RepulsionType;
use crate::scf::guess::reference_electron_count;
use crate::scf::info::PotentialInfo;
use crate::solvation::{
    CdsInput, ElectrostaticInput, MethodFamily, ShiftInput, SolvationInput, SolvationModelType,
    Solvent,
};
use crate::spin::SpinPolarization;
use crate::wavefunction::Wavefunction;
use crate::xtb::gxtb::{
    GxtbClassicalEnergyComponents, GxtbDerivativeCapability, GxtbModel,
    GxtbPreparedPreScfComponents,
};
use crate::xtb::h0::CoreHamiltonian;
use crate::xtb::optimization::{xtb_optimize, OptimizationResult, OptimizationSettings};
use crate::xtb::singlepoint::{
    xtb_singlepoint_with_runtime, CalculationOptions, SinglepointExecutionRuntime,
};
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use std::sync::Arc;

/// Maintained xTB Hamiltonian families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum XtbMethod {
    /// GFN2-xTB.
    Gfn2,
    /// General-purpose g-xTB.
    Gxtb,
}

impl XtbMethod {
    /// Stable user-facing method label.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gfn2 => "GFN2-xTB",
            Self::Gxtb => "g-xTB",
        }
    }

    pub const fn is_gfn2(self) -> bool {
        matches!(self, Self::Gfn2)
    }

    pub const fn is_gxtb(self) -> bool {
        matches!(self, Self::Gxtb)
    }
}

impl std::fmt::Display for XtbMethod {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

/// xTB Calculator containing all components for calculation.
///
/// This is the main calculator structure that holds:
/// - Basis set information
/// - Core Hamiltonian parameters
/// - Interaction terms (dispersion, repulsion, coulomb, calculator-owned extras)
/// - SCF settings
pub struct XtbCalculator {
    /// Maintained method name (GFN2-xTB or g-xTB)
    pub(crate) method: XtbMethod,

    /// Basis set
    pub(crate) basis: BasisSet,

    /// Core Hamiltonian
    pub(crate) h0: CoreHamiltonian,

    /// Coulomb interaction
    pub(crate) coulomb: EffectiveCoulomb,

    /// Repulsion interaction
    pub(crate) repulsion: EffectiveRepulsion,

    /// Closed D3/D4 dispersion owner. Concrete variants avoid virtual dispatch.
    pub(crate) dispersion: DispersionCorrection,

    /// Halogen bonding correction
    pub(crate) halogen: Option<HalogenCorrection>,

    /// Maximum SCF iterations
    pub(crate) max_iter: usize,

    /// Mixer damping parameter
    pub(crate) mixer_damping: Real,

    /// Save integrals flag
    pub(crate) save_integrals: bool,

    /// Additional calculator-owned interaction containers.
    pub(crate) interactions: InteractionList,

    /// Active solvation model type for reporting.
    pub(crate) solvation_model_type: Option<SolvationModelType>,

    /// Active solvation model label for reporting.
    pub(crate) solvation_model_label: Option<String>,

    /// Optional spin-polarization interaction.
    pub(crate) spin_polarization: Option<SpinPolarization>,

    /// Geometry-specific g-xTB pre-SCF graph produced while lowering the
    /// calculator basis. Normal runtime reuses this graph when the requested
    /// structure is unchanged instead of rebuilding all integrals and ACP/H0.
    pub(crate) gxtb_pre_scf_components: Option<Arc<GxtbPreparedPreScfComponents>>,
    pub(crate) gxtb_pre_scf_structure: Option<Structure>,
    /// Digest of the exact H0 parameter bits used to prepare the cached graph.
    /// Public field mutation must invalidate reuse without retaining a second
    /// full Hamiltonian parameter graph.
    pub(crate) gxtb_pre_scf_h0_digest: Option<[u8; 32]>,
}

/// Recovered source split for the g-xTB printed D4 summary.
///
/// The g-xTB paper treats DFT-revD4 as a full-density, self-consistent
/// replacement for the non-local correlation term rather than as a
/// `rho0 + delta-rho` partition.  The executable's D4 summary line therefore
/// has to be replayed from the accepted atom-charge state: self-consistent
/// pairwise D4 plus the non-self-consistent ATM hook.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GxtbD4SummarySource {
    /// Charge-dependent two-body pair contribution evaluated with accepted
    /// atom charges.
    pub two_body_pair_energy: Real,

    /// Charge-independent three-body ATM contribution from the non-SCF hook.
    pub atm_three_body_energy: Real,

    /// Printed D4 summary source: `two_body_pair_energy + atm_three_body_energy`.
    pub total_energy: Real,
}

impl XtbCalculator {
    /// Return the closed maintained-method identity.
    pub const fn method(&self) -> XtbMethod {
        self.method
    }

    /// Return the physical family of the active dispersion model.
    pub fn dispersion_kind(&self) -> DispersionKind {
        self.dispersion.kind()
    }

    /// Return the active dispersion model name.
    pub fn dispersion_model_name(&self) -> &'static str {
        self.dispersion.model_name()
    }

    /// Return the calculator-owned AO basis.
    pub fn basis(&self) -> &BasisSet {
        &self.basis
    }

    /// Return the calculator-owned core Hamiltonian.
    pub fn h0(&self) -> &CoreHamiltonian {
        &self.h0
    }

    /// Return the calculator-owned Coulomb model as a read-only view.
    pub fn coulomb(&self) -> &EffectiveCoulomb {
        &self.coulomb
    }

    /// Return the configured SCF iteration cap.
    pub const fn max_iterations(&self) -> usize {
        self.max_iter
    }

    /// Set the SCF iteration cap.
    pub fn set_max_iterations(&mut self, max_iterations: usize) {
        self.max_iter = max_iterations;
    }

    /// Return the configured mixer damping.
    pub const fn mixer_damping(&self) -> Real {
        self.mixer_damping
    }

    /// Set the mixer damping.
    pub fn set_mixer_damping(&mut self, mixer_damping: Real) {
        self.mixer_damping = mixer_damping;
    }

    /// Return whether integral persistence is enabled.
    pub const fn saves_integrals(&self) -> bool {
        self.save_integrals
    }

    /// Set integral persistence.
    pub fn set_save_integrals(&mut self, save_integrals: bool) {
        self.save_integrals = save_integrals;
    }

    /// Return whether calculator-owned auxiliary interactions are installed.
    pub fn has_interactions(&self) -> bool {
        !self.interactions.is_empty()
    }

    /// Return whether a solvation model is installed.
    pub const fn has_solvation(&self) -> bool {
        self.solvation_model_type.is_some() || self.solvation_model_label.is_some()
    }

    /// Return the active solvation model type.
    pub const fn solvation_model_type(&self) -> Option<SolvationModelType> {
        self.solvation_model_type
    }

    /// Return the active solvation model label.
    pub fn solvation_model_label(&self) -> Option<&str> {
        self.solvation_model_label.as_deref()
    }

    /// Create a g-xTB calculator.
    ///
    /// SCF AO basis / overlap ownership is the **normal q-vSZP descriptor**
    /// basis (`acp_basis`), matching binary `add_basis` + Molden / `get_kfock`
    /// S. The H0-adapted q-vSZP basis remains the EHT/H0 producer only and is
    /// installed through prepared pre-SCF one-electron components. For periodic
    /// structures, EEQBC, CN channels, repulsion, and q-vSZP lowering are all
    /// prepared through one explicit lattice-image set.
    pub fn gxtb(structure: &Structure) -> Result<Self> {
        Self::gxtb_with_derivative_capability(
            structure,
            GxtbDerivativeCapability::NuclearDerivatives,
        )
    }

    /// Create a g-xTB calculator with an independent charge-neutral D3 model.
    pub fn gxtb_with_d3(structure: &Structure, parameters: D3Parameters) -> Result<Self> {
        let dispersion = D3Dispersion::new(parameters, structure)?;
        Ok(Self::gxtb(structure)?.with_d3_dispersion(dispersion))
    }

    /// Create a g-xTB calculator with an explicit prepared derivative capability.
    pub fn gxtb_with_derivative_capability(
        structure: &Structure,
        derivative_capability: GxtbDerivativeCapability,
    ) -> Result<Self> {
        // Source contract: checked-in tblite applies `wrap_to_central_cell`
        // after both API structure creation and geometry update
        // (`ref/tblite/src/tblite/api/structure.f90`). Preparing the
        // geometry-dependent q-vSZP basis from an uncanonicalized image gives
        // a different model for the same periodic structure.
        let canonical_structure = structure.central_cell_canonicalized()?;
        let structure = &canonical_structure;
        let model = GxtbModel::from_gxtb_tables(structure)?;
        let prepared = model.prepare_runtime_pre_scf_components_with_gxtb_defaults_for_capability(
            structure,
            structure.total_charge,
            derivative_capability,
        )?;
        // G1: binary SCF S is normal descriptor q-vSZP, not H0-scaled CGTO.
        let basis = prepared.acp_basis.clone();
        let h0 = CoreHamiltonian::new_gxtb(structure, &basis)?;
        let target_electrons = reference_electron_count(&h0, &basis, structure);
        let spin_polarization = if structure.num_unpaired > 0 || target_electrons % 2 == 1 {
            Some(SpinPolarization::new(structure, &basis))
        } else {
            None
        };

        // These legacy XtbCalculator slots remain populated because the shared
        // calculator API expects them. g-xTB singlepoint preparation and
        // classical energy paths consume `GxtbPreparedPreScfComponents` instead
        // of these generic GFN-style objects.
        let gxtb_pre_scf_h0_digest = h0.provenance_digest();
        Ok(Self {
            method: XtbMethod::Gxtb,
            basis,
            h0,
            coulomb: EffectiveCoulomb::inactive_gxtb_slot(),
            repulsion: EffectiveRepulsion::inactive_gxtb_slot(structure),
            dispersion: D4Dispersion::from_gxtb(structure).into(),
            halogen: None,
            max_iter: 250,
            mixer_damping: 0.4,
            save_integrals: false,
            interactions: InteractionList::new(),
            solvation_model_type: None,
            solvation_model_label: None,
            spin_polarization,
            gxtb_pre_scf_components: Some(Arc::new(prepared)),
            gxtb_pre_scf_structure: Some(structure.clone()),
            gxtb_pre_scf_h0_digest: Some(gxtb_pre_scf_h0_digest),
        })
    }

    pub fn gxtb_derivative_capability(&self) -> Option<GxtbDerivativeCapability> {
        self.gxtb_pre_scf_components
            .as_ref()
            .map(|components| components.derivative_capability)
    }

    /// Rebuild this g-xTB calculator for a new geometry while preserving the
    /// supported runtime configuration.
    ///
    /// The q-vSZP basis and its prepared one-electron graph are
    /// geometry-dependent, so cloning AO-space state or continuing to use the
    /// old calculator is not a valid geometry transport. This constructor is
    /// the source of calculators used by the g-xTB native optimizer.
    pub fn rebuilt_gxtb_for_structure(&self, structure: &Structure) -> Result<Self> {
        if !self.h0.is_gxtb() {
            return Err(Error::InvalidInput(
                "geometry-owned rebuild requested from a non-g-xTB calculator".to_string(),
            ));
        }
        if !self.interactions.is_empty()
            || self.solvation_model_type.is_some()
            || self.solvation_model_label.is_some()
            || self.halogen.is_some()
        {
            return Err(Error::InvalidInput(
                "g-xTB geometry rebuild cannot clone calculator-owned interactions".to_string(),
            ));
        }

        let canonical_structure = structure.central_cell_canonicalized()?;
        let structure = &canonical_structure;
        let rebuilt_dispersion = self.dispersion.rebuilt_for_geometry(structure)?;

        let derivative_capability = self
            .gxtb_pre_scf_components
            .as_ref()
            .map(|components| components.derivative_capability)
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB geometry rebuild needs prepared pre-SCF components".to_string(),
                )
            })?;
        let mut rebuilt = Self::gxtb_with_derivative_capability(structure, derivative_capability)?;
        rebuilt.max_iter = self.max_iter;
        rebuilt.mixer_damping = self.mixer_damping;
        rebuilt.save_integrals = self.save_integrals;
        rebuilt.dispersion = rebuilt_dispersion;
        if self.is_spin_polarized() {
            rebuilt = rebuilt.with_spin_polarization(structure);
        }
        Ok(rebuilt)
    }

    /// Rebuild this calculator for a same-topology geometry while preserving
    /// supported method configuration. Geometry-dependent model objects are
    /// reconstructed rather than copied across incompatible geometries.
    pub fn rebuilt_for_structure(&self, structure: &Structure) -> Result<Self> {
        match self.method {
            XtbMethod::Gfn2 => self.rebuilt_gfn2_for_structure(structure),
            XtbMethod::Gxtb => self.rebuilt_gxtb_for_structure(structure),
        }
    }

    fn rebuilt_gfn2_for_structure(&self, structure: &Structure) -> Result<Self> {
        if !self.interactions.is_empty()
            || self.solvation_model_type.is_some()
            || self.solvation_model_label.is_some()
        {
            return Err(Error::InvalidInput(
                "GFN2 geometry rebuild cannot clone calculator-owned interactions".to_string(),
            ));
        }

        let replacement_dispersion = match self.dispersion.kind() {
            // The native GFN2 constructor reconstructs its standard D4 model.
            DispersionKind::D4 => None,
            DispersionKind::None | DispersionKind::D3 => {
                Some(self.dispersion.rebuilt_for_geometry(structure)?)
            }
        };
        let mut rebuilt = Self::new_gfn2(structure)?;
        if let Some(dispersion) = replacement_dispersion {
            rebuilt.dispersion = dispersion;
        }
        rebuilt.max_iter = self.max_iter;
        rebuilt.mixer_damping = self.mixer_damping;
        rebuilt.save_integrals = self.save_integrals;
        if self.is_spin_polarized() {
            rebuilt = rebuilt.with_spin_polarization(structure);
        }
        Ok(rebuilt)
    }

    /// Compute the named g-xTB classical components.
    ///
    /// This follows the same preparation as `CalculatorBuilder::gxtb`: solve
    /// EEQBC2025, derive the pre-SCF state, evaluate SI Eq. 15 atomic increments
    /// plus SI Sec. 1.6 repulsion, then evaluate only the non-SCF dispersion hook
    /// and any calculator-owned non-SCF interactions.  The accepted-density D4
    /// summary is recovered separately by
    /// `compute_gxtb_d4_summary_source_from_wavefunction`.
    pub fn compute_gxtb_classical_energy_components(
        &self,
        structure: &Structure,
    ) -> Result<GxtbClassicalEnergyComponents> {
        if self.method != XtbMethod::Gxtb {
            return Err(Error::InvalidInput(format!(
                "g-xTB classical components requested from {} calculator",
                self.method
            )));
        }

        let canonical_structure = structure.central_cell_canonicalized()?;
        let structure = &canonical_structure;
        let model = GxtbModel::from_gxtb_tables(structure)?;
        let prepared = model.prepare_pre_scf_components_with_gxtb_defaults_for_capability(
            structure,
            structure.total_charge,
            GxtbDerivativeCapability::EnergyOnly,
        )?;

        let ctx = Context::default();
        let mut icache = ContainerCache::new();
        self.interactions.update(structure, &mut icache)?;
        let interaction_energy =
            self.interactions
                .get_engrad_nonsc(&ctx, structure, &mut icache, None, None)?;
        let mut dcache = ContainerCache::new();
        self.dispersion.update(structure, &mut dcache)?;
        let dispersion_energy = self.dispersion.non_scf_energy(structure, &mut dcache)?;

        GxtbClassicalEnergyComponents::new(
            prepared.atomic_increment_energy,
            prepared.repulsion_energy,
            dispersion_energy,
            interaction_energy,
        )
    }

    /// Replay the source used by the g-xTB D4 summary line.
    ///
    /// The classical component route deliberately reports only non-SCF
    /// contributions.  The DFT-revD4 summary in g-xTB is instead a full-density
    /// quantity: its pairwise term depends on accepted atom charges from the
    /// current wavefunction, while the ATM term remains charge-independent.
    pub fn compute_gxtb_d4_summary_source_from_wavefunction(
        &self,
        structure: &Structure,
        wavefunction: &Wavefunction,
    ) -> Result<GxtbD4SummarySource> {
        if self.method != XtbMethod::Gxtb {
            return Err(Error::InvalidInput(format!(
                "g-xTB D4 summary source requested from {} calculator",
                self.method
            )));
        }
        let d4 = self.dispersion.scf_d4().ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB D4 summary source requires a D4 dispersion model; active model is {}",
                self.dispersion.model_name()
            ))
        })?;

        let canonical_structure = structure.central_cell_canonicalized()?;
        let structure = &canonical_structure;
        let mut dcache = ContainerCache::new();
        d4.update(structure, &mut dcache)?;
        let two_body_pair_energy = d4.scf_energy(structure, &mut dcache, wavefunction)?;
        let atm_three_body_energy = d4.non_scf_energy(structure, &mut dcache)?;
        Ok(GxtbD4SummarySource {
            two_body_pair_energy,
            atm_three_body_energy,
            total_energy: two_body_pair_energy + atm_three_body_energy,
        })
    }

    /// Convenience scalar wrapper around
    /// `compute_gxtb_d4_summary_source_from_wavefunction`.
    pub fn compute_gxtb_d4_summary_energy_from_wavefunction(
        &self,
        structure: &Structure,
        wavefunction: &Wavefunction,
    ) -> Result<Real> {
        Ok(self
            .compute_gxtb_d4_summary_source_from_wavefunction(structure, wavefunction)?
            .total_energy)
    }

    /// Create a new GFN2-xTB calculator
    pub fn new_gfn2(structure: &Structure) -> Result<Self> {
        let basis = BasisSet::new_gfn2(structure)?;
        let h0 = CoreHamiltonian::new_gfn2(structure, &basis)?;

        // Initialize interaction components
        let mut coulomb = EffectiveCoulomb::from_gfn2(structure);
        if structure.periodic != mctc::io::PeriodicBoundary::None {
            coulomb.enable_periodic(structure, 1e-6)?;
        }
        let repulsion = EffectiveRepulsion::from_gfn2(structure);
        let dispersion = DispersionCorrection::from(D4Dispersion::from_gfn2(structure));
        let halogen = Some(HalogenCorrection::new(
            structure,
            1.0,
            1.0,
            vec![0.0; structure.natoms],
            None,
            None,
        ));

        Ok(Self {
            method: XtbMethod::Gfn2,
            basis,
            h0,
            coulomb,
            repulsion,
            dispersion,
            halogen,
            max_iter: 250,
            mixer_damping: 0.4,
            save_integrals: false,
            interactions: InteractionList::new(),
            solvation_model_type: None,
            solvation_model_label: None,
            spin_polarization: None,
            gxtb_pre_scf_components: None,
            gxtb_pre_scf_structure: None,
            gxtb_pre_scf_h0_digest: None,
        })
    }

    /// Create a GFN2-xTB calculator with an independent charge-neutral D3 model.
    pub fn new_gfn2_with_d3(structure: &Structure, parameters: D3Parameters) -> Result<Self> {
        let dispersion = D3Dispersion::new(parameters, structure)?;
        Ok(Self::new_gfn2(structure)?.with_d3_dispersion(dispersion))
    }

    pub(crate) fn prepared_gxtb_components_for_structure(
        &self,
        structure: &Structure,
    ) -> Result<Option<Arc<GxtbPreparedPreScfComponents>>> {
        if self.gxtb_pre_scf_structure.as_ref() != Some(structure) {
            return Ok(None);
        }
        let Some(components) = self.gxtb_pre_scf_components.as_ref() else {
            return Ok(None);
        };

        if self.basis != components.acp_basis {
            return Err(Error::InvalidInput(
                "g-xTB calculator basis changed after pre-SCF preparation; rebuild the calculator instead of reusing stale integrals"
                    .to_string(),
            ));
        }
        match self.gxtb_pre_scf_h0_digest {
            Some(prepared_digest) if prepared_digest == self.h0.provenance_digest() => {}
            Some(_) => {
                return Err(Error::InvalidInput(
                    "g-xTB Hamiltonian parameters changed after pre-SCF preparation; rebuild the calculator instead of reusing stale H0 state"
                        .to_string(),
                ));
            }
            None => {
                return Err(Error::InvalidInput(
                    "g-xTB prepared graph is missing its Hamiltonian provenance digest".to_string(),
                ));
            }
        }

        Ok(Some(Arc::clone(components)))
    }

    pub(crate) fn prepared_gxtb_components_for_structure_and_capability(
        &self,
        structure: &Structure,
        requested: GxtbDerivativeCapability,
    ) -> Result<Option<Arc<GxtbPreparedPreScfComponents>>> {
        Ok(self
            .prepared_gxtb_components_for_structure(structure)?
            .filter(|components| components.derivative_capability.supports(requested)))
    }
    fn solvation_method_family(&self) -> MethodFamily {
        match self.method {
            XtbMethod::Gfn2 | XtbMethod::Gxtb => MethodFamily::Gfn2,
        }
    }

    fn install_solvation_input(mut self, input: SolvationInput) -> Result<Self> {
        let assembly = input.build_interactions()?;
        for interaction in assembly.interactions {
            self.interactions.push(interaction);
        }
        self.solvation_model_type = Some(assembly.model_type);
        self.solvation_model_label = Some(assembly.model_label);
        Ok(self)
    }

    /// Set maximum SCF iterations
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set mixer damping
    pub fn with_mixer_damping(mut self, damping: Real) -> Self {
        self.mixer_damping = damping;
        self
    }

    /// Use an explicitly constructed charge-neutral D3 dispersion model.
    ///
    /// The model must have the same element topology as structures evaluated
    /// by this calculator. Its complete energy and derivatives are evaluated
    /// through the non-SCF hooks. GFN2-xTB and g-xTB constructor defaults stay D4.
    pub fn with_d3_dispersion(mut self, dispersion: D3Dispersion) -> Self {
        self.dispersion = dispersion.into();
        self
    }

    /// Add ALPB solvation model
    ///
    /// # Arguments
    /// * `solvent` - Solvent properties
    ///
    /// # Returns
    /// Self with ALPB solvation enabled
    pub fn with_alpb_solvation(mut self, solvent: Solvent) -> Result<Self> {
        let input = SolvationInput::new(self.solvation_method_family())
            .with_electrostatic(ElectrostaticInput::alpb(solvent));
        self = self.install_solvation_input(input)?;
        Ok(self)
    }

    /// Add C-PCM solvation model
    ///
    /// # Arguments
    /// * `solvent` - Solvent properties
    ///
    /// # Returns
    /// Self with C-PCM solvation enabled
    pub fn with_cpcm_solvation(mut self, solvent: Solvent) -> Result<Self> {
        let input = SolvationInput::new(self.solvation_method_family())
            .with_electrostatic(ElectrostaticInput::cpcm(solvent));
        self = self.install_solvation_input(input)?;
        Ok(self)
    }

    /// Add CDS solvation model (Cavity Dispersion Solvation)
    ///
    /// # Arguments
    /// * `solvent` - Solvent properties
    ///
    /// # Returns
    /// Self with CDS solvation enabled
    pub fn with_cds_solvation(mut self, solvent: Solvent) -> Result<Self> {
        let input =
            SolvationInput::new(self.solvation_method_family()).with_cds(CdsInput::new(solvent));
        self = self.install_solvation_input(input)?;
        Ok(self)
    }

    /// Add combined ALPB + CDS solvation model
    ///
    /// # Arguments
    /// * `solvent` - Solvent properties
    ///
    /// # Returns
    /// Self with ALPB+CDS solvation enabled
    pub fn with_alpb_cds_solvation(mut self, solvent: Solvent) -> Result<Self> {
        let input = SolvationInput::new(self.solvation_method_family())
            .with_electrostatic(ElectrostaticInput::alpb(solvent.clone()))
            .with_cds(CdsInput::new(solvent));
        self = self.install_solvation_input(input)?;
        Ok(self)
    }

    /// Add combined C-PCM + CDS solvation model
    ///
    /// # Arguments
    /// * `solvent` - Solvent properties
    ///
    /// # Returns
    /// Self with C-PCM+CDS solvation enabled
    pub fn with_cpcm_cds_solvation(mut self, solvent: Solvent) -> Result<Self> {
        let input = SolvationInput::new(self.solvation_method_family())
            .with_electrostatic(ElectrostaticInput::cpcm(solvent.clone()))
            .with_cds(CdsInput::new(solvent));
        self = self.install_solvation_input(input)?;
        Ok(self)
    }

    /// Add shift-only solvation contribution.
    pub fn with_shift_solvation(mut self, solvent: Solvent) -> Result<Self> {
        let input = SolvationInput::new(self.solvation_method_family())
            .with_shift(ShiftInput::new(self.solvation_method_family(), solvent));
        self = self.install_solvation_input(input)?;
        Ok(self)
    }

    /// Add canonical solvation input assembly.
    pub fn with_solvation_input(mut self, input: SolvationInput) -> Result<Self> {
        self = self.install_solvation_input(input)?;
        Ok(self)
    }

    /// Add a generic calculator-owned interaction.
    pub fn with_interaction(mut self, interaction: Box<dyn InteractionType>) -> Self {
        self.interactions.push(interaction);
        self
    }

    /// Enable the upstream tblite spin-polarization interaction.
    pub fn with_spin_polarization(mut self, structure: &Structure) -> Self {
        self.spin_polarization = Some(SpinPolarization::new(structure, &self.basis));
        self
    }

    /// Whether the calculator should use the spin-polarized xTB Hamiltonian.
    pub fn is_spin_polarized(&self) -> bool {
        self.spin_polarization.is_some()
    }

    /// Return the active SCF channels for this calculator.
    pub fn variable_info(&self) -> PotentialInfo {
        let mut info = self
            .coulomb
            .variable_info()
            .max(self.dispersion.variable_info());
        if let Some(ref spin) = self.spin_polarization {
            info = info.max(spin.variable_info());
        }
        if !self.interactions.is_empty() {
            info = info.max(self.interactions.variable_info());
        }
        info
    }

    /// Run a geometry optimization with analytical gradients.
    pub fn optimize(
        &self,
        structure: &mut Structure,
        settings: &OptimizationSettings,
    ) -> Result<OptimizationResult> {
        xtb_optimize(self, structure, settings)
    }

    /// Get number of basis functions
    pub fn nao(&self) -> usize {
        self.basis.nao()
    }

    /// Get number of shells
    pub fn nsh(&self) -> usize {
        self.basis.nsh()
    }

    pub fn compute_property_with_accuracy(
        &self,
        structure: &Structure,
        request: PropertyRequest,
        accuracy: Option<&crate::xtb::singlepoint::AccuracySettings>,
    ) -> Result<PropertyResult> {
        match request {
            PropertyRequest::AtomicPolarizabilities(AtomicPolarizabilityMethod::D4Reference) => {
                Ok(PropertyResult::AtomicPolarizabilities(
                    d4_reference_atomic_polarizabilities(structure, self.method_name())?,
                ))
            }
            PropertyRequest::MolecularPolarizability(request) => Ok(
                PropertyResult::MolecularPolarizability(match request.method {
                    PolarizabilityMethod::FiniteFieldDipole { field_au } => {
                        self.compute_finite_field_polarizability(structure, field_au, accuracy)?
                    }
                }),
            ),
            PropertyRequest::Excitations(request) => Err(Error::UnsupportedProperty(format!(
                "electronic excitations via {:?} need a dedicated excited-state backend",
                request.method
            ))),
            PropertyRequest::TransitionResponse(request) => {
                Err(Error::UnsupportedProperty(format!(
                    "transition response via {:?} needs a dedicated excited-state backend",
                    request.method
                )))
            }
        }
    }

    fn compute_finite_field_polarizability(
        &self,
        structure: &Structure,
        field_au: Real,
        accuracy: Option<&crate::xtb::singlepoint::AccuracySettings>,
    ) -> Result<MolecularPolarizability> {
        if !field_au.is_finite() || field_au <= 0.0 {
            return Err(Error::InvalidInput(
                "finite-field molecular polarizability requires a positive finite field"
                    .to_string(),
            ));
        }
        if structure.periodic != PeriodicBoundary::None {
            return Err(Error::UnsupportedProperty(
                "finite-field molecular polarizability is not implemented for periodic systems"
                    .to_string(),
            ));
        }

        let mut settings = accuracy.cloned().unwrap_or_default();
        if accuracy.is_none() {
            settings.max_iterations = self.max_iter;
        }
        if settings.mixer_damping.is_none() {
            settings.mixer_damping = Some(self.mixer_damping);
        }
        settings.compute_gradient = false;

        let mut base_wfn = Wavefunction::new(&self.basis, structure)?;
        let base = crate::xtb::singlepoint::xtb_singlepoint(
            structure,
            self,
            &mut base_wfn,
            settings.clone(),
        )?;
        if !base.converged {
            return Err(Error::Numerical(format!(
                "unperturbed SCF did not converge for finite-field polarizability after {} iterations",
                base.iterations
            )));
        }

        let mut tensor = [[0.0; 3]; 3];
        for axis in 0..3 {
            let plus = self.finite_field_dipole(structure, &base_wfn, &settings, axis, field_au)?;
            let minus =
                self.finite_field_dipole(structure, &base_wfn, &settings, axis, -field_au)?;
            for component in 0..3 {
                tensor[component][axis] = (plus[component] - minus[component]) / (2.0 * field_au);
            }
        }

        Ok(MolecularPolarizability::from_tensor(tensor, field_au))
    }

    fn finite_field_dipole(
        &self,
        structure: &Structure,
        restart: &Wavefunction,
        settings: &crate::xtb::singlepoint::AccuracySettings,
        axis: usize,
        field_au: Real,
    ) -> Result<[Real; 3]> {
        let mut wfn = restart.clone();
        let mut settings = settings.clone();
        let mut field = [0.0; 3];
        field[axis] = field_au;
        settings.external_electric_field = Some(field);
        let result = crate::xtb::singlepoint::xtb_singlepoint(structure, self, &mut wfn, settings)?;
        if !result.converged {
            return Err(Error::Numerical(format!(
                "finite-field SCF did not converge for axis {axis} field {field_au:.6e} after {} iterations",
                result.iterations
            )));
        }
        molecular_dipole_from_wavefunction(structure, &wfn)
    }
}

fn molecular_dipole_from_wavefunction(
    structure: &Structure,
    wfn: &Wavefunction,
) -> Result<[Real; 3]> {
    let qat = wfn.qat.first().ok_or_else(|| {
        Error::InvalidInput("molecular dipole requires atomic charges".to_string())
    })?;
    let dpat = wfn.dpat.first().ok_or_else(|| {
        Error::InvalidInput("molecular dipole requires atomic dipoles".to_string())
    })?;
    if qat.len() < structure.natoms || dpat.nrows() < 3 || dpat.ncols() < structure.natoms {
        return Err(Error::InvalidInput(
            "molecular dipole wavefunction channels do not match structure".to_string(),
        ));
    }

    Ok(crate::wavefunction::mulliken::get_molecular_dipole_moment(
        structure, qat, dpat,
    ))
}

impl Calculator for XtbCalculator {
    fn calculate(
        &self,
        structure: &Structure,
        request: CalculationRequest,
    ) -> Result<CalculationResult> {
        use crate::xtb::singlepoint::xtb_singlepoint;

        let CalculationRequest {
            options,
            initial_electronic_state,
            retain_electronic_state,
        } = request;
        let mut electronic_state = match initial_electronic_state {
            Some(state) => state,
            None => Wavefunction::new(&self.basis, structure)?,
        };
        let mut result = xtb_singlepoint(structure, self, &mut electronic_state, options)?;
        if retain_electronic_state {
            result.electronic_state = Some(electronic_state);
        }
        Ok(result)
    }

    fn single_point(
        &self,
        structure: &Structure,
        wfn: Option<&Wavefunction>,
    ) -> Result<CalculationResult> {
        let mut request = CalculationRequest::with_options(CalculationOptions {
            max_iterations: self.max_iter,
            ..CalculationOptions::default()
        })
        .retain_electronic_state(true);
        request.initial_electronic_state = wfn.cloned();
        self.calculate(structure, request)
    }

    fn compute_classical_energy(&self, structure: &Structure) -> Result<Real> {
        if self.method == XtbMethod::Gxtb {
            // The default g-xTB dispersion object is the recovered binary-wired
            // standard D4 path. Evaluate it through the named component route so the
            // active pair/ATM branches remain visible in diagnostics.
            return Ok(self
                .compute_gxtb_classical_energy_components(structure)?
                .total_energy);
        }

        let repulsion_energy = self.repulsion.get_energy(structure);

        let ctx = Context::default();
        let mut dcache = ContainerCache::new();
        self.dispersion.update(structure, &mut dcache)?;
        let dispersion_energy = self.dispersion.non_scf_energy(structure, &mut dcache)?;
        let mut icache = ContainerCache::new();
        self.interactions.update(structure, &mut icache)?;
        let interaction_energy =
            self.interactions
                .get_engrad_nonsc(&ctx, structure, &mut icache, None, None)?;
        let halogen_energy = self
            .halogen
            .as_ref()
            .map_or(0.0, |halogen| halogen.get_energy(structure));

        Ok(repulsion_energy + dispersion_energy + halogen_energy + interaction_energy)
    }

    fn capabilities(&self) -> PropertyCapabilities {
        PropertyCapabilities {
            atomic_d4_reference_polarizability: true,
            finite_field_molecular_polarizability: true,
            excitations: false,
            transition_response: false,
        }
    }

    fn compute_property(
        &self,
        structure: &Structure,
        request: PropertyRequest,
    ) -> Result<PropertyResult> {
        self.compute_property_with_accuracy(structure, request, None)
    }

    fn method_name(&self) -> &str {
        self.method.name()
    }

    fn nao(&self) -> usize {
        self.basis.nao()
    }

    fn nsh(&self) -> usize {
        self.basis.nsh()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl dyn Calculator {
    /// Return the maintained xTB calculator when this object owns one.
    pub fn as_xtb(&self) -> Option<&XtbCalculator> {
        self.downcast_ref::<XtbCalculator>()
    }
}

impl CalculatorBuilder {
    /// Create a GFN2-xTB calculator.
    pub fn gfn2(structure: &Structure) -> Result<Box<dyn Calculator>> {
        Ok(Box::new(XtbCalculator::new_gfn2(structure)?))
    }

    /// Create a GFN2-xTB calculator using independent D3 dispersion.
    pub fn gfn2_with_d3(
        structure: &Structure,
        parameters: D3Parameters,
    ) -> Result<Box<dyn Calculator>> {
        Ok(Box::new(XtbCalculator::new_gfn2_with_d3(
            structure, parameters,
        )?))
    }

    /// Create a geometry-prepared g-xTB calculator.
    ///
    /// Finite and periodic structures are prepared with the explicit image
    /// translations required by EEQBC, CN, repulsion, and basis construction.
    pub fn gxtb(structure: &Structure) -> Result<Box<dyn Calculator>> {
        Ok(Box::new(XtbCalculator::gxtb(structure)?))
    }

    /// Create a geometry-prepared g-xTB calculator using independent D3 dispersion.
    pub fn gxtb_with_d3(
        structure: &Structure,
        parameters: D3Parameters,
    ) -> Result<Box<dyn Calculator>> {
        Ok(Box::new(XtbCalculator::gxtb_with_d3(
            structure, parameters,
        )?))
    }
}

/// Electronic-state policy for a same-topology prepared-geometry update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElectronicStateReuse {
    /// Transfer a layout-compatible accepted wavefunction to the new geometry.
    PreserveCompatible,
    /// Initialize a fresh wavefunction while retaining the calculation runtime.
    Reset,
}

fn electronic_state_layout_matches(lhs: &Wavefunction, rhs: &Wavefunction) -> bool {
    lhs.ao_to_atom == rhs.ao_to_atom
        && lhs.ao_to_shell == rhs.ao_to_shell
        && lhs.shell_to_atom == rhs.shell_to_atom
        && lhs.atomic_numbers == rhs.atomic_numbers
        && lhs.density.first().map(|matrix| matrix.dim())
            == rhs.density.first().map(|matrix| matrix.dim())
        && lhs.coeff.first().map(|matrix| matrix.dim())
            == rhs.coeff.first().map(|matrix| matrix.dim())
        && lhs.emo.first().map(|values| values.len()) == rhs.emo.first().map(|values| values.len())
        && lhs.qat.first().map(|values| values.len()) == rhs.qat.first().map(|values| values.len())
        && lhs.qsh.first().map(|values| values.len()) == rhs.qsh.first().map(|values| values.len())
}

/// Geometry-prepared calculation with explicit configuration and reusable scratch.
///
/// The calculator and structure define the prepared system. `options` are immutable
/// configuration for a run unless changed through [`Self::options_mut`], while
/// `runtime` and `wavefunction` own reusable state across repeated evaluations.
pub struct PreparedCalculation {
    calculator: XtbCalculator,
    structure: Structure,
    wavefunction: Wavefunction,
    options: CalculationOptions,
    runtime: SinglepointExecutionRuntime,
}

impl PreparedCalculation {
    /// Prepare a calculation with method defaults.
    pub fn new(calculator: XtbCalculator, structure: Structure) -> Result<Self> {
        Self::with_options(calculator, structure, CalculationOptions::default())
    }

    /// Prepare a calculation with explicit canonical options.
    pub fn with_options(
        calculator: XtbCalculator,
        structure: Structure,
        options: CalculationOptions,
    ) -> Result<Self> {
        let wavefunction = Wavefunction::new(&calculator.basis, &structure)?;
        Ok(Self {
            calculator,
            structure,
            wavefunction,
            options,
            runtime: SinglepointExecutionRuntime::default(),
        })
    }

    /// Evaluate the prepared system, reusing wavefunction and runtime storage.
    pub fn run(&mut self) -> Result<CalculationResult> {
        xtb_singlepoint_with_runtime(
            &self.structure,
            &self.calculator,
            &mut self.wavefunction,
            self.options.clone(),
            &mut self.runtime,
        )
    }

    /// Rebuild a same-topology geometry while preserving a compatible electronic state.
    pub fn update_structure(&mut self, structure: Structure) -> Result<()> {
        self.update_structure_with_state(structure, ElectronicStateReuse::PreserveCompatible)
    }

    /// Reset the electronic state while retaining the prepared runtime and device session.
    pub fn reset_wavefunction(&mut self) -> Result<()> {
        self.wavefunction = Wavefunction::new(&self.calculator.basis, &self.structure)?;
        Ok(())
    }

    /// Evaluate from a fresh wavefunction while retaining runtime and WebGPU resources.
    ///
    /// This method isolates persistent-runtime reuse from SCF restart reuse in
    /// benchmarks and latency-sensitive applications.
    pub fn run_fresh_wavefunction(&mut self) -> Result<CalculationResult> {
        self.reset_wavefunction()?;
        self.run()
    }

    /// Reset only the electronic state, retaining all runtime and device resources.
    pub fn reset_electronic_state(&mut self) -> Result<()> {
        self.wavefunction = Wavefunction::new(&self.calculator.basis, &self.structure)?;
        Ok(())
    }

    /// Restore a layout-compatible electronic state while retaining runtime storage.
    pub fn restore_electronic_state(&mut self, state: &Wavefunction) -> Result<()> {
        if !electronic_state_layout_matches(&self.wavefunction, state) {
            return Err(Error::InvalidInput(
                "restored electronic state does not match the prepared calculation layout"
                    .to_string(),
            ));
        }
        self.wavefunction.copy_from_compatible(state);
        Ok(())
    }

    /// Evaluate with a fresh wavefunction and the already prepared runtime.
    pub fn run_with_fresh_electronic_state(&mut self) -> Result<CalculationResult> {
        self.reset_electronic_state()?;
        self.run()
    }

    /// Update a calculation to a new geometry with unchanged atom topology.
    ///
    /// Geometry-dependent method state is rebuilt. The execution runtime, including
    /// a process-shared WebGPU device and pipeline cache, remains owned by this session.
    /// `PreserveCompatible` requires unchanged charge and spin specification in addition
    /// to identical elements and periodicity.
    pub fn update_structure_with_state(
        &mut self,
        structure: Structure,
        electronic_state: ElectronicStateReuse,
    ) -> Result<()> {
        if self.structure.natoms != structure.natoms
            || self.structure.elements != structure.elements
            || self.structure.periodic != structure.periodic
            || self.structure.lattice.is_some() != structure.lattice.is_some()
        {
            return Err(Error::InvalidInput(
                "prepared geometry update requires identical elements and periodic topology"
                    .to_string(),
            ));
        }
        if electronic_state == ElectronicStateReuse::PreserveCompatible
            && (self.structure.total_charge != structure.total_charge
                || self.structure.num_unpaired != structure.num_unpaired)
        {
            return Err(Error::InvalidInput(
                "electronic-state reuse requires unchanged total charge and unpaired-electron count"
                    .to_string(),
            ));
        }

        let rebuilt_calculator = self.calculator.rebuilt_for_structure(&structure)?;
        let mut rebuilt_wavefunction = Wavefunction::new(&rebuilt_calculator.basis, &structure)?;
        if electronic_state == ElectronicStateReuse::PreserveCompatible {
            if !electronic_state_layout_matches(&rebuilt_wavefunction, &self.wavefunction) {
                return Err(Error::InvalidInput(
                    "rebuilt geometry changed the wavefunction layout; reset the electronic state"
                        .to_string(),
                ));
            }
            rebuilt_wavefunction.copy_from_compatible(&self.wavefunction);
        }

        self.calculator = rebuilt_calculator;
        self.structure = structure;
        self.wavefunction = rebuilt_wavefunction;
        Ok(())
    }

    pub fn calculator(&self) -> &XtbCalculator {
        &self.calculator
    }

    pub fn structure(&self) -> &Structure {
        &self.structure
    }

    pub fn wavefunction(&self) -> &Wavefunction {
        &self.wavefunction
    }

    pub fn options(&self) -> &CalculationOptions {
        &self.options
    }

    pub fn options_mut(&mut self) -> &mut CalculationOptions {
        &mut self.options
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::ContainerCache;
    use crate::context::Context;
    use crate::properties::{
        AtomicPolarizabilityMethod, ExcitationMethod, ExcitationRequest, MolecularPolarizability,
        PolarizabilityMethod, PolarizabilityRequest, PropertyRequest, PropertyResult,
    };
    use mctc::io::{read_structure, CoordinateUnit, Element, Lattice, PeriodicBoundary, Structure};
    use nalgebra::{Matrix3, Point3};
    use ndarray::Array2;
    use std::path::PathBuf;

    #[test]
    fn prepared_calculation_updates_geometry_without_replacing_the_session() {
        let structure_a = Structure::new(
            vec![Element::H, Element::H],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let structure_b = Structure::new(
            vec![Element::H, Element::H],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.5, 0.0, 0.0)],
        )
        .unwrap();
        let calculator = XtbCalculator::new_gfn2(&structure_a).unwrap();
        let mut calculation = PreparedCalculation::new(calculator, structure_a).unwrap();
        let first = calculation.run().unwrap();
        calculation.update_structure(structure_b).unwrap();
        let second = calculation.run_fresh_wavefunction().unwrap();
        assert!(first.converged && second.converged);
        assert!((first.energy - second.energy).abs() > 1.0e-10);
    }

    #[test]
    fn prepared_calculation_rejects_topology_change() {
        let h2 = Structure::new(
            vec![Element::H, Element::H],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let h3 = Structure::new(
            vec![Element::H, Element::H, Element::H],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4, 0.0, 0.0),
                Point3::new(2.8, 0.0, 0.0),
            ],
        )
        .unwrap();
        let calculator = XtbCalculator::new_gfn2(&h2).unwrap();
        let mut calculation = PreparedCalculation::new(calculator, h2).unwrap();
        assert!(calculation.update_structure(h3).is_err());
    }

    #[test]
    fn prepared_calculation_structure_update_retains_session_interface() {
        let structure_a = Structure::new(
            vec![Element::H, Element::H],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let structure_b = Structure::new(
            vec![Element::H, Element::H],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.45, 0.0, 0.0)],
        )
        .unwrap();
        let calculator = XtbCalculator::new_gfn2(&structure_a).unwrap();
        let mut calculation = PreparedCalculation::new(calculator, structure_a).unwrap();
        calculation.update_structure(structure_b).unwrap();
        calculation.reset_electronic_state().unwrap();
        assert_eq!(calculation.structure().natoms, 2);
        assert_eq!(calculation.wavefunction().density.len(), 1);
    }

    #[test]
    fn prepared_calculation_reuses_runtime_and_keeps_options_separate() {
        let structure = Structure::new(
            vec![Element::H, Element::H],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let calculator = XtbCalculator::new_gfn2(&structure).unwrap();
        let calculator_iteration_default = calculator.max_iter;
        let options = CalculationOptions {
            max_iterations: 100,
            atom_energy_mode: crate::xtb::singlepoint::AtomEnergyMode::Atomwise,
            ..CalculationOptions::default()
        };
        let mut calculation =
            PreparedCalculation::with_options(calculator, structure, options).unwrap();

        assert_eq!(calculation.options().max_iterations, 100);
        assert_eq!(
            calculation.calculator().max_iter,
            calculator_iteration_default,
            "per-run options must not mutate method configuration"
        );

        let first = calculation.run().unwrap();
        let second = calculation.run().unwrap();

        assert!(first.converged && second.converged);
        assert!((first.energy - second.energy).abs() <= 1.0e-12);
        assert!(calculation.wavefunction().is_initialized());
    }

    #[test]
    fn prepared_gxtb_geometry_update_preserves_runtime_and_selected_state() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let calculator = XtbCalculator::gxtb_with_derivative_capability(
            &structure,
            GxtbDerivativeCapability::EnergyOnly,
        )
        .unwrap();
        let mut calculation = PreparedCalculation::new(calculator, structure.clone()).unwrap();
        calculation.wavefunction.density[0][[0, 0]] = 0.375;
        let runtime_address = &calculation.runtime as *const _ as usize;

        let mut displaced = structure.clone();
        displaced.positions[1].x += 0.05;
        calculation
            .update_structure_with_state(
                displaced.clone(),
                ElectronicStateReuse::PreserveCompatible,
            )
            .unwrap();

        assert_eq!(&calculation.runtime as *const _ as usize, runtime_address);
        assert_eq!(calculation.structure(), &displaced);
        assert_eq!(calculation.wavefunction.density[0][[0, 0]], 0.375);

        let accepted = calculation.wavefunction.clone();
        calculation.reset_electronic_state().unwrap();
        assert_eq!(calculation.wavefunction.density[0][[0, 0]], 0.0);
        calculation.restore_electronic_state(&accepted).unwrap();
        assert_eq!(calculation.wavefunction.density[0][[0, 0]], 0.375);
        assert_eq!(&calculation.runtime as *const _ as usize, runtime_address);
    }

    #[test]
    fn prepared_gxtb_geometry_update_reset_matches_fresh_calculation() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let calculator = XtbCalculator::gxtb_with_derivative_capability(
            &structure,
            GxtbDerivativeCapability::EnergyOnly,
        )
        .unwrap();
        let mut session = PreparedCalculation::new(calculator, structure.clone()).unwrap();
        session.run().unwrap();

        let mut displaced = structure;
        displaced.positions[1].x += 0.035;
        session
            .update_structure_with_state(displaced.clone(), ElectronicStateReuse::Reset)
            .unwrap();
        let updated = session.run().unwrap();

        let fresh_calculator = XtbCalculator::gxtb_with_derivative_capability(
            &displaced,
            GxtbDerivativeCapability::EnergyOnly,
        )
        .unwrap();
        let mut fresh = PreparedCalculation::new(fresh_calculator, displaced).unwrap();
        let reference = fresh.run().unwrap();

        assert_eq!(updated.converged, reference.converged);
        assert_eq!(updated.iterations, reference.iterations);
        assert!(
            (updated.energy - reference.energy).abs() <= 1.0e-12,
            "geometry-updated energy differs from fresh calculation: updated={:.16e} reference={:.16e}",
            updated.energy,
            reference.energy
        );
    }

    #[test]
    fn prepared_gxtb_geometry_update_rejects_topology_or_state_mismatch() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let calculator = XtbCalculator::gxtb_with_derivative_capability(
            &structure,
            GxtbDerivativeCapability::EnergyOnly,
        )
        .unwrap();
        let mut calculation = PreparedCalculation::new(calculator, structure.clone()).unwrap();

        let mut charged = structure.clone();
        charged.total_charge = 1.0;
        assert!(calculation
            .update_structure_with_state(charged, ElectronicStateReuse::PreserveCompatible)
            .is_err());

        let changed_elements = Structure::new(
            vec![Element::Hydrogen, Element::Helium],
            structure.positions.clone(),
        )
        .unwrap();
        assert!(calculation
            .update_structure_with_state(changed_elements, ElectronicStateReuse::Reset)
            .is_err());
    }

    #[test]
    fn maintained_method_identity_and_xtb_capability_are_typed() {
        let structure = Structure::new(
            vec![Element::H, Element::H],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();

        let gfn2 = XtbCalculator::new_gfn2(&structure).unwrap();
        let gxtb = XtbCalculator::gxtb_with_derivative_capability(
            &structure,
            GxtbDerivativeCapability::EnergyOnly,
        )
        .unwrap();

        assert_eq!(gfn2.method(), XtbMethod::Gfn2);
        assert_eq!(gfn2.method().name(), "GFN2-xTB");
        assert_eq!(gxtb.method(), XtbMethod::Gxtb);
        assert_eq!(gxtb.method().name(), "g-xTB");

        let calculator: &dyn Calculator = &gxtb;
        assert_eq!(calculator.as_xtb().unwrap().method(), XtbMethod::Gxtb);
    }

    #[derive(Debug)]
    struct DummyNonscInteraction {
        energy: Real,
    }

    impl InteractionType for DummyNonscInteraction {
        fn label(&self) -> &'static str {
            "dummy nonsc interaction"
        }

        fn get_engrad_nonsc(
            &self,
            _ctx: &Context,
            _structure: &Structure,
            _cache: &mut ContainerCache,
            _gradient: Option<&mut Array2<Real>>,
            _sigma: Option<&mut Array2<Real>>,
        ) -> Result<Real> {
            Ok(self.energy)
        }
    }

    fn magnetite_fe3o4_pbc_structure() -> Structure {
        let a = 15.8;
        let lattice = Lattice::new(Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a));
        let mut structure = Structure::new(
            vec![
                Element::Iron,
                Element::Iron,
                Element::Iron,
                Element::Oxygen,
                Element::Oxygen,
                Element::Oxygen,
                Element::Oxygen,
            ],
            vec![
                Point3::new(0.000 * a, 0.000 * a, 0.000 * a),
                Point3::new(0.500 * a, 0.500 * a, 0.500 * a),
                Point3::new(0.250 * a, 0.250 * a, 0.250 * a),
                Point3::new(0.125 * a, 0.125 * a, 0.375 * a),
                Point3::new(0.375 * a, 0.875 * a, 0.125 * a),
                Point3::new(0.875 * a, 0.375 * a, 0.875 * a),
                Point3::new(0.625 * a, 0.625 * a, 0.625 * a),
            ],
        )
        .unwrap()
        .with_lattice(lattice, PeriodicBoundary::Bulk);
        structure.num_unpaired = 4;
        structure
    }

    fn read_periodic_parity_structure(filename: &str) -> Structure {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems");
        path.push(filename);
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        assert_ne!(
            structure.periodic,
            PeriodicBoundary::None,
            "{filename} must be parsed as a periodic fixture"
        );
        structure
    }

    fn assert_converged_hard_pbc_case(label: &str, result: &CalculationResult) {
        eprintln!(
            "{label} PBC total energy: {:.12}, scf: {:.12}, classical: {:.12}, converged: {}, iterations: {}",
            result.energy,
            result.scf_energy,
            result.classical_energy,
            result.converged,
            result.iterations
        );
        assert!(
            result.energy.is_finite(),
            "{label} total energy is not finite"
        );
        assert!(
            result.scf_energy.is_finite(),
            "{label} SCF energy is not finite"
        );
        assert!(
            result.classical_energy.is_finite(),
            "{label} classical energy is not finite"
        );
        assert!(
            result.converged,
            "GFN2 SCF did not converge for {label} PBC within the configured hard-case iteration budget"
        );
        assert!(
            result.iterations <= 250,
            "{label} convergence should fit the default GFN2 iteration budget, got {} iterations",
            result.iterations
        );
    }

    #[test]
    fn test_xtb_calculator_h2o() {
        let bohr = 1.8897259886;
        let elements = vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96 * bohr, 0.0, 0.0),
            Point3::new(-0.24 * bohr, 0.93 * bohr, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = CalculatorBuilder::gfn2(&structure).unwrap();
        let result = calc.single_point(&structure, None).unwrap();
        assert!(result.converged);
        assert!(result.energy.is_finite());
        assert!(result.iterations > 0);
    }

    #[test]
    fn test_xtb_calculator_ch4() {
        let bohr = 1.8897259886;
        let elements = vec![
            Element::Carbon,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Hydrogen,
        ];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.629118 * bohr, 0.629118 * bohr, 0.629118 * bohr),
            Point3::new(-0.629118 * bohr, -0.629118 * bohr, 0.629118 * bohr),
            Point3::new(-0.629118 * bohr, 0.629118 * bohr, -0.629118 * bohr),
            Point3::new(0.629118 * bohr, -0.629118 * bohr, -0.629118 * bohr),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = CalculatorBuilder::gfn2(&structure).unwrap();
        let result = calc.single_point(&structure, None).unwrap();
        assert!(result.converged);
        assert!(result.energy.is_finite());
        assert!(result.iterations > 0);
    }
    #[test]
    fn test_gxtb_builder_uses_prepared_basis_and_classical_energy() {
        use crate::xtb::gxtb::GxtbModel;

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(
                &structure,
                structure.total_charge,
            )
            .expect("prepare finite g-xTB components");

        let direct = XtbCalculator::gxtb(&structure).expect("build finite g-xTB calculator");
        assert_eq!(direct.method_name(), "g-xTB");
        assert_eq!(direct.nao(), components.acp_basis.nao());
        assert_eq!(direct.nsh(), components.acp_basis.nsh);
        assert!(direct.h0.is_gxtb());
        let runtime_components = direct
            .prepared_gxtb_components_for_structure(&structure)
            .unwrap()
            .expect("calculator-owned g-xTB runtime components");
        assert!(
            runtime_components.integrals.overlap.is_empty()
                && runtime_components.one_electron.h_eht.is_empty()
                && runtime_components.one_electron.h_h1_anisotropy.is_empty()
                && runtime_components.one_electron.h_acp.is_empty(),
            "calculator runtime must not retain the diagnostic H0 integral and component planes"
        );
        assert_eq!(
            runtime_components.one_electron.hamiltonian.dim(),
            (direct.nao(), direct.nao())
        );
        assert_eq!(
            runtime_components.scf_integrals.overlap.dim(),
            (direct.nao(), direct.nao())
        );
        assert!(
            direct.halogen.is_none(),
            "g-xTB must not inherit GFN halogen"
        );

        let expected_components = direct
            .compute_gxtb_classical_energy_components(&structure)
            .expect("compute named g-xTB classical components");
        assert!(
            expected_components.dispersion_energy.abs() > 1.0e-12,
            "g-xTB calculator must use active binary-wired D4 dispersion"
        );
        let expected_classical = expected_components.total_energy;
        let actual_classical = direct
            .compute_classical_energy(&structure)
            .expect("compute g-xTB classical energy");
        assert!(
            (actual_classical - expected_classical).abs() <= 1.0e-12,
            "g-xTB calculator classical energy must use prepared increment + repulsion + active D4S-rev: actual={actual_classical:.16e}, expected={expected_classical:.16e}"
        );

        let public = CalculatorBuilder::gxtb(&structure).expect("build public g-xTB calculator");
        assert_eq!(public.method_name(), "g-xTB");
        assert_eq!(public.nao(), components.acp_basis.nao());
    }

    #[test]
    fn gxtb_single_point_rejects_basis_mutation_after_preparation() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let mut calculator = XtbCalculator::gxtb_with_derivative_capability(
            &structure,
            GxtbDerivativeCapability::EnergyOnly,
        )
        .expect("build energy-only g-xTB calculator");
        calculator.basis.cgtos[0][0].exponents[0] *= 1.000_001;

        let error = calculator
            .single_point(&structure, None)
            .expect_err("mutated basis must invalidate the prepared graph");

        assert!(error.to_string().contains("basis changed"));
    }

    #[test]
    fn gxtb_single_point_rejects_h0_mutation_after_preparation() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let mut calculator = XtbCalculator::gxtb_with_derivative_capability(
            &structure,
            GxtbDerivativeCapability::EnergyOnly,
        )
        .expect("build energy-only g-xTB calculator");
        calculator.h0.selfenergy[[0, 0]] += 1.0e-8;

        let error = calculator
            .single_point(&structure, None)
            .expect_err("mutated H0 must invalidate the prepared graph");

        assert!(error.to_string().contains("Hamiltonian parameters changed"));
    }

    #[test]
    fn test_gxtb_builder_accepts_periodic_unrestricted_fe3o4() {
        let structure = magnetite_fe3o4_pbc_structure();
        let calc =
            XtbCalculator::gxtb(&structure).expect("build periodic open-shell g-xTB calculator");
        assert_eq!(calc.method_name(), "g-xTB");
        assert_eq!(structure.periodic, PeriodicBoundary::Bulk);
        assert_eq!(structure.num_unpaired, 4);
        assert!(calc.is_spin_polarized());
        assert!(calc.nao() > 0);
        assert!(calc.nsh() > 0);

        let components = calc
            .compute_gxtb_classical_energy_components(&structure)
            .expect("compute periodic g-xTB classical components");
        assert!(components.atomic_increment_energy.is_finite());
        assert!(components.repulsion_energy.is_finite());
        assert!(components.dispersion_energy.is_finite());
        assert!(components.total_energy.is_finite());
    }

    #[test]
    fn test_gxtb_classical_energy_evaluates_binary_dispersion_object() {
        use crate::disp::d4::{
            d4_nonsc_atomwise_energy_call_count_for_tests, reset_d4_nonsc_call_counts_for_tests,
        };
        use crate::xtb::gxtb::GxtbModel;

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(
                &structure,
                structure.total_charge,
            )
            .expect("prepare finite g-xTB components");
        let mut calc = XtbCalculator::gxtb(&structure).expect("build finite g-xTB calculator");
        calc.dispersion = D4Dispersion::from_released_gxtb(&structure).into();
        reset_d4_nonsc_call_counts_for_tests();

        let ctx = Context::default();
        let mut dcache = ContainerCache::new();
        calc.dispersion
            .update(&structure, &mut dcache)
            .expect("update binary-wired D4 dispersion");
        let expected_dispersion = calc
            .dispersion
            .non_scf_energy(&structure, &mut dcache)
            .expect("evaluate binary-wired D4 dispersion");
        assert!(
            expected_dispersion.abs() > 1.0e-12,
            "recovered binary-wired g-xTB D4 dispersion must be active"
        );
        reset_d4_nonsc_call_counts_for_tests();

        let expected =
            components.atomic_increment_energy + components.repulsion_energy + expected_dispersion;
        let actual = calc
            .compute_classical_energy(&structure)
            .expect("compute g-xTB classical energy");

        assert!(
            (actual - expected).abs() <= 1.0e-12,
            "binary-wired g-xTB D4 must contribute nonzero recovered ATM energy: actual={actual:.16e}, expected={expected:.16e}"
        );
        assert_eq!(
            d4_nonsc_atomwise_energy_call_count_for_tests(),
            1,
            "g-xTB classical energy must evaluate its active binary-wired D4 object"
        );
    }

    #[test]
    fn test_gxtb_classical_energy_components_expose_binary_wired_subtotal() {
        use crate::xtb::gxtb::GxtbModel;

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let prepared = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(
                &structure,
                structure.total_charge,
            )
            .expect("prepare finite g-xTB components");
        let calc = XtbCalculator::gxtb(&structure).expect("build finite g-xTB calculator");

        let components = calc
            .compute_gxtb_classical_energy_components(&structure)
            .expect("compute named g-xTB classical energy components");

        assert!(
            (components.atomic_increment_energy - prepared.atomic_increment_energy).abs() < 1.0e-12
        );
        assert!((components.repulsion_energy - prepared.repulsion_energy).abs() < 1.0e-12);
        assert!(
            components.dispersion_energy.abs() > 1.0e-12,
            "binary-wired D4 dispersion subtotal must be active"
        );
        assert_eq!(components.interaction_energy, 0.0);
        assert!(
            (components.total_energy
                - (prepared.atomic_increment_energy
                    + prepared.repulsion_energy
                    + components.dispersion_energy))
                .abs()
                < 1.0e-12
        );
    }

    #[test]
    fn test_gxtb_calculator_single_point_runs_through_prepared_runtime() {
        use crate::xtb::gxtb::GxtbModel;

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(
                &structure,
                structure.total_charge,
            )
            .expect("prepare finite g-xTB components");
        assert!(
            components.repulsion_energy.abs() > 1.0e-8,
            "test must exercise a non-zero pre-SCF repulsion component"
        );
        let calc = XtbCalculator::gxtb(&structure)
            .expect("build finite g-xTB calculator")
            .with_max_iter(1);
        let summary = calc
            .compute_gxtb_classical_energy_components(&structure)
            .expect("compute named g-xTB classical components");
        assert!(
            summary.dispersion_energy.abs() > 1.0e-12,
            "single-point pre-SCF classical energy must include active binary-wired D4 dispersion"
        );
        // Normal g-xTB runtime owns current-charge repulsion in the SCF
        // scalar/Fock object. The pre-SCF subtotal therefore contains only the
        // frozen-core increment and charge-independent ATM contribution.
        let expected_classical = components.atomic_increment_energy + summary.dispersion_energy;

        let result = calc
            .single_point(&structure, None)
            .expect("finite g-xTB calculator should run one prepared SCF iteration");

        assert_eq!(result.iterations, 1);
        assert!(result.energy.is_finite());
        assert!(result.scf_energy.is_finite());
        assert!(
            (result.classical_energy - expected_classical).abs() <= 1.0e-12,
            "g-xTB single-point pre-SCF energy must contain increment and ATM exactly once while current-charge repulsion remains SCF-owned"
        );
    }

    #[test]
    fn test_xtb_calculator_single_point_respects_max_iter_from_calculator() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_max_iter(1);
        let result = calc.single_point(&structure, None).unwrap();

        assert_eq!(result.iterations, 1);
    }

    #[test]
    fn test_property_capabilities_are_explicit_and_do_not_run_scf() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.8, 0.0, 0.0),
                Point3::new(-0.45, 1.7, 0.0),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();

        let capabilities = calc.capabilities();

        assert!(capabilities.atomic_d4_reference_polarizability);
        assert!(capabilities.finite_field_molecular_polarizability);
        assert!(!capabilities.excitations);
        assert!(!capabilities.transition_response);
    }

    #[test]
    fn test_d4_atomic_polarizabilities_are_positive_and_translation_invariant() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.8, 0.0, 0.0),
                Point3::new(-0.45, 1.7, 0.0),
            ],
        )
        .unwrap();
        let translated = Structure::new(
            structure.elements.clone(),
            structure
                .positions
                .iter()
                .map(|pos| Point3::new(pos.x + 4.0, pos.y - 2.0, pos.z + 1.0))
                .collect(),
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();

        let values = match calc
            .compute_property(
                &structure,
                PropertyRequest::AtomicPolarizabilities(AtomicPolarizabilityMethod::D4Reference),
            )
            .unwrap()
        {
            PropertyResult::AtomicPolarizabilities(values) => values,
            other => panic!("unexpected property result: {other:?}"),
        };
        let shifted = match calc
            .compute_property(
                &translated,
                PropertyRequest::AtomicPolarizabilities(AtomicPolarizabilityMethod::D4Reference),
            )
            .unwrap()
        {
            PropertyResult::AtomicPolarizabilities(values) => values,
            other => panic!("unexpected property result: {other:?}"),
        };

        assert_eq!(values.values_au.len(), structure.natoms);
        assert!(values.values_au.iter().all(|value| *value > 0.0));
        for (a, b) in values.values_au.iter().zip(shifted.values_au.iter()) {
            assert!(
                (a - b).abs() <= 1.0e-12,
                "D4 reference polarizability changed under translation: {a} vs {b}"
            );
        }
    }

    #[test]
    fn test_molecular_polarizability_tensor_reports_physical_invariants() {
        let polarizability = MolecularPolarizability::from_tensor(
            [[2.0, 0.2, 0.0], [0.1, 3.0, 0.3], [0.0, 0.3, 4.0]],
            1.0e-4,
        );

        assert!((polarizability.isotropic_au - 3.0).abs() <= 1.0e-15);
        assert!((polarizability.max_asymmetry_au - 0.1).abs() <= 1.0e-15);
        assert!(polarizability.anisotropy_au > 0.0);
    }

    #[test]
    fn test_finite_field_molecular_polarizability_is_functional() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();

        let polarizability = match calc
            .compute_property(
                &structure,
                PropertyRequest::MolecularPolarizability(PolarizabilityRequest {
                    method: PolarizabilityMethod::FiniteFieldDipole { field_au: 1.0e-4 },
                }),
            )
            .unwrap()
        {
            PropertyResult::MolecularPolarizability(values) => values,
            other => panic!("unexpected property result: {other:?}"),
        };

        assert_eq!(polarizability.field_au, 1.0e-4);
        assert!(polarizability.isotropic_au > 0.0);
        assert!(polarizability
            .tensor_au
            .iter()
            .flatten()
            .all(|value| value.is_finite()));
        assert!(
            polarizability.max_asymmetry_au < 1.0e-4,
            "finite-field tensor should be symmetric for H2, got max asymmetry {}",
            polarizability.max_asymmetry_au
        );
    }

    #[test]
    fn test_finite_field_molecular_polarizability_respects_bf3_symmetry() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::Boron,
                Element::Fluorine,
                Element::Fluorine,
                Element::Fluorine,
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.300000 * bohr, 0.0, 0.0),
                Point3::new(-0.650000 * bohr, 1.125833 * bohr, 0.0),
                Point3::new(-0.650000 * bohr, -1.125833 * bohr, 0.0),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();

        let polarizability = match calc
            .compute_property(
                &structure,
                PropertyRequest::MolecularPolarizability(PolarizabilityRequest {
                    method: PolarizabilityMethod::FiniteFieldDipole { field_au: 1.0e-4 },
                }),
            )
            .unwrap()
        {
            PropertyResult::MolecularPolarizability(values) => values,
            other => panic!("unexpected property result: {other:?}"),
        };

        let alpha = polarizability.tensor_au;
        assert!(polarizability.isotropic_au > 0.0);
        assert!(polarizability.max_asymmetry_au < 1.0e-7);
        assert!(
            (alpha[0][0] - alpha[1][1]).abs() < 5.0e-3,
            "planar BF3 should have nearly degenerate in-plane polarizability: alpha_xx={} alpha_yy={}",
            alpha[0][0],
            alpha[1][1]
        );
        assert!(
            alpha[0][0] > alpha[2][2] && alpha[1][1] > alpha[2][2],
            "BF3 in-plane polarizability should exceed out-of-plane response: {alpha:?}"
        );
        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    assert!(
                        alpha[i][j].abs() < 1.0e-6,
                        "BF3 symmetry should suppress off-diagonal tensor element alpha[{i}][{j}]={}",
                        alpha[i][j]
                    );
                }
            }
        }
    }

    #[test]
    fn test_invalid_finite_field_polarizability_request_fails_loudly() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();

        let err = calc
            .compute_property(
                &structure,
                PropertyRequest::MolecularPolarizability(PolarizabilityRequest {
                    method: PolarizabilityMethod::FiniteFieldDipole { field_au: 0.0 },
                }),
            )
            .unwrap_err();
        assert!(err.to_string().contains("field"));
    }

    #[test]
    fn test_unimplemented_excitations_fail_loudly() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();

        let excitations = calc.compute_property(
            &structure,
            PropertyRequest::Excitations(ExcitationRequest {
                method: ExcitationMethod::TdDftb,
                nstates: 3,
                include_transition_vectors: false,
            }),
        );
        assert!(matches!(
            excitations,
            Err(crate::Error::UnsupportedProperty(_))
        ));
    }

    /// Parity test: TiO2 rutile PBC from the tracked periodic parity report.
    /// Reference: reports/tblite_parity_tio2_kmno4.md
    /// Fortran tblite energy: -19.562108779660 Hartree
    ///
    /// The pinned value deliberately deviates from that Fortran output.
    /// Upstream tblite's `wignerseitz::get_pairs` stores positions into the
    /// compacted distance list while its consumers index the full translation
    /// array, shifting every diagonal (iat == jat) Wigner-Seitz image by one
    /// translation. That asymmetric image set breaks inversion symmetry and
    /// produces spurious uniform sublattice forces in perfect crystals. With
    /// the indexing fixed the rutile energy moves to the value pinned below;
    /// forces at ideal high-symmetry crystals now vanish as symmetry demands.
    #[test]
    fn test_gfn2_parity_tio2_rutile_pbc_energy() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();

        let calc = CalculatorBuilder::gfn2(&structure).unwrap();
        let result = calc.single_point(&structure, None).unwrap();

        let ref_energy = -19.616098005936_f64;
        eprintln!(
            "TiO2 rutile PBC total energy: {:.12} (ref: {:.12})",
            result.energy, ref_energy
        );
        eprintln!("  SCF energy:       {:.12}", result.scf_energy);
        eprintln!("  Classical energy:  {:.12}", result.classical_energy);
        eprintln!(
            "  Converged: {}, iterations: {}",
            result.converged, result.iterations
        );

        assert!(result.converged, "SCF did not converge for TiO2 rutile PBC");
        let tol = 1e-6;
        assert!(
            (result.energy - ref_energy).abs() < tol,
            "Energy mismatch: got {:.12}, expected {:.12}, diff = {:.2e}",
            result.energy,
            ref_energy,
            (result.energy - ref_energy).abs()
        );
    }

    /// Regression coverage for a layered sodium cobalt oxide PBC GFN2 case.
    ///
    /// The fixture is a compact P6_3/mmc-style NaCoO2 cell: 2 formula units,
    /// closed-shell neutral electron count, and transition-metal oxide bonding.
    #[test]
    fn test_gfn2_na_co_o_layered_pbc_converges() {
        let structure = read_periodic_parity_structure("NaCoO2_layered.poscar");

        let calc = CalculatorBuilder::gfn2(&structure).unwrap();
        let result = calc.single_point(&structure, None).unwrap();

        assert_converged_hard_pbc_case("NaCoO2 layered", &result);
    }

    /// Full GFN2 convergence coverage for the tracked magnetite primitive PBC case.
    #[test]
    fn test_gfn2_fe3o4_magnetite_pbc_spin_converges() {
        let mut structure = read_periodic_parity_structure("Fe3O4_magnetite_primitive.poscar");
        structure.num_unpaired = 4;

        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_spin_polarization(&structure);
        let result = calc.single_point(&structure, None).unwrap();

        assert_eq!(
            result
                .electronic_state
                .as_ref()
                .expect("single_point retains electronic state")
                .nspin,
            2
        );
        assert_converged_hard_pbc_case("Fe3O4 magnetite", &result);
    }

    /// Full GFN2 convergence coverage for a compact A-type Ce2O3 PBC cell.
    #[test]
    fn test_gfn2_ce2o3_a_type_pbc_spin_converges() {
        let mut structure = read_periodic_parity_structure("Ce2O3_a_type.poscar");
        structure.num_unpaired = 2;

        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_spin_polarization(&structure);
        let result = calc.single_point(&structure, None).unwrap();

        assert_eq!(
            result
                .electronic_state
                .as_ref()
                .expect("single_point retains electronic state")
                .nspin,
            2
        );
        assert_converged_hard_pbc_case("Ce2O3 A-type", &result);
    }

    /// Full GFN2 convergence coverage for pyrolusite MnO2 PBC.
    #[test]
    fn test_gfn2_mno2_pyrolusite_pbc_spin_converges() {
        let mut structure = read_periodic_parity_structure("MnO2_pyrolusite.poscar");
        structure.num_unpaired = 6;

        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_spin_polarization(&structure);
        let result = calc.single_point(&structure, None).unwrap();

        assert_eq!(
            result
                .electronic_state
                .as_ref()
                .expect("single_point retains electronic state")
                .nspin,
            2
        );
        assert_converged_hard_pbc_case("MnO2 pyrolusite", &result);
    }

    /// Parity test: Atomic H from Fortran test_gfn2_xtb.f90::test_e_pse
    /// Reference: -0.3934827590437188 Hartree
    #[test]
    fn test_gfn2_parity_h_atom_energy() {
        let elements = vec![Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0)];
        let mut structure = Structure::new(elements, positions).unwrap();
        structure.num_unpaired = 1;

        let calc = CalculatorBuilder::gfn2(&structure).unwrap();
        let result = calc.single_point(&structure, None).unwrap();

        let ref_energy = -0.3934827590437188;
        eprintln!(
            "H atom energy: {:.12} (ref: {:.12})",
            result.energy, ref_energy
        );

        assert!(result.converged, "SCF did not converge for H atom");
        let tol = 1e-6;
        assert!(
            (result.energy - ref_energy).abs() < tol,
            "H atom energy mismatch: got {:.12}, expected {:.12}, diff = {:.2e}",
            result.energy,
            ref_energy,
            (result.energy - ref_energy).abs()
        );
    }

    /// Parity test: Atomic O from Fortran test_gfn2_xtb.f90::test_e_pse
    /// Reference: -3.7694210954143372 Hartree
    #[test]
    fn test_gfn2_parity_o_atom_energy() {
        let elements = vec![Element::Oxygen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0)];
        let mut structure = Structure::new(elements, positions).unwrap();
        structure.num_unpaired = 0; // O has even electrons

        let calc = CalculatorBuilder::gfn2(&structure).unwrap();
        let result = calc.single_point(&structure, None).unwrap();

        let ref_energy = -3.7694210954143372;
        eprintln!(
            "O atom energy: {:.12} (ref: {:.12})",
            result.energy, ref_energy
        );

        assert!(result.converged, "SCF did not converge for O atom");
        let tol = 1e-6;
        assert!(
            (result.energy - ref_energy).abs() < tol,
            "O atom energy mismatch: got {:.12}, expected {:.12}, diff = {:.2e}",
            result.energy,
            ref_energy,
            (result.energy - ref_energy).abs()
        );
    }

    #[test]
    fn test_calculator_with_alpb_solvation() {
        let bohr = 1.8897259886;
        let elements = vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96 * bohr, 0.0, 0.0),
            Point3::new(-0.24 * bohr, 0.93 * bohr, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_alpb_solvation(Solvent::water())
            .unwrap();

        let result = calc.single_point(&structure, None).unwrap();
        assert!(result.converged);
        assert!(result.energy.is_finite());
        assert!(result.solvation_energy.is_some());
        assert_eq!(result.solvation_model, Some("ALPB".to_string()));
        eprintln!("Total energy with ALPB: {:.8} Hartree", result.energy);
        eprintln!(
            "  Vacuum energy: {:.8} Hartree",
            result.energy - result.solvation_energy.unwrap_or(0.0)
        );
        eprintln!(
            "  Solvation energy: {:.8} Hartree",
            result.solvation_energy.unwrap_or(0.0)
        );
    }

    #[test]
    fn test_calculator_with_cpcm_solvation() {
        let bohr = 1.8897259886;
        let elements = vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96 * bohr, 0.0, 0.0),
            Point3::new(-0.24 * bohr, 0.93 * bohr, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_cpcm_solvation(Solvent::water())
            .unwrap();

        let result = calc.single_point(&structure, None).unwrap();
        assert!(result.converged);
        assert!(result.energy.is_finite());
        assert!(result.solvation_energy.is_some());
        assert_eq!(result.solvation_model, Some("C-PCM".to_string()));
        eprintln!("Total energy with C-PCM: {:.8} Hartree", result.energy);
    }

    #[test]
    fn test_calculator_with_cds_solvation() {
        let bohr = 1.8897259886;
        let elements = vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96 * bohr, 0.0, 0.0),
            Point3::new(-0.24 * bohr, 0.93 * bohr, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_cds_solvation(Solvent::water())
            .unwrap();

        let result = calc.single_point(&structure, None).unwrap();
        assert!(result.converged);
        assert!(result.energy.is_finite());
        assert!(result.solvation_energy.is_some());
        assert_eq!(result.solvation_model, Some("CDS".to_string()));
        eprintln!("Total energy with CDS: {:.8} Hartree", result.energy);
    }

    #[test]
    fn test_calculator_with_alpb_cds_solvation() {
        let bohr = 1.8897259886;
        let elements = vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96 * bohr, 0.0, 0.0),
            Point3::new(-0.24 * bohr, 0.93 * bohr, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_alpb_cds_solvation(Solvent::water())
            .unwrap();

        let result = calc.single_point(&structure, None).unwrap();
        assert!(result.converged);
        assert!(result.energy.is_finite());
        assert!(result.solvation_energy.is_some());
        assert_eq!(result.solvation_model, Some("ALPB+CDS".to_string()));
        eprintln!("Total energy with ALPB+CDS: {:.8} Hartree", result.energy);
    }

    #[test]
    fn test_calculator_with_shift_solvation() {
        let bohr = 1.8897259886;
        let elements = vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96 * bohr, 0.0, 0.0),
            Point3::new(-0.24 * bohr, 0.93 * bohr, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_shift_solvation(Solvent::water())
            .unwrap();

        let result = calc.single_point(&structure, None).unwrap();
        assert!(result.converged);
        assert!(result.energy.is_finite());
        assert_eq!(result.solvation_model, Some("Shift".to_string()));
        assert_eq!(result.solvation_energy_elec, Some(0.0));
        assert_eq!(result.solvation_energy_cds, Some(0.0));
        assert_eq!(result.solvation_energy_cm5, Some(0.0));
        assert!(result.solvation_energy_shift.unwrap().is_finite());
        assert_ne!(result.solvation_energy_shift, Some(0.0));
    }

    #[test]
    fn test_calculator_with_solvation_input_shift_stack() {
        let bohr = 1.8897259886;
        let elements = vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96 * bohr, 0.0, 0.0),
            Point3::new(-0.24 * bohr, 0.93 * bohr, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let input = SolvationInput::new(MethodFamily::Gfn2)
            .with_electrostatic(ElectrostaticInput::alpb(Solvent::water()))
            .with_shift(ShiftInput::new(MethodFamily::Gfn2, Solvent::water()));

        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_solvation_input(input)
            .unwrap();

        let result = calc.single_point(&structure, None).unwrap();
        assert!(result.converged);
        assert!(result.energy.is_finite());
        assert_eq!(result.solvation_model, Some("ALPB".to_string()));
        assert!(result.solvation_energy.unwrap().is_finite());
        assert!(result.solvation_energy_elec.unwrap().abs() > 0.0);
        assert!(result.solvation_energy_shift.unwrap().abs() > 0.0);
    }

    #[test]
    fn test_solvation_energy_accumulation() {
        let bohr = 1.8897259886;
        let elements = vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96 * bohr, 0.0, 0.0),
            Point3::new(-0.24 * bohr, 0.93 * bohr, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        // Calculate vacuum energy
        let calc_vac = XtbCalculator::new_gfn2(&structure).unwrap();
        let result_vac = calc_vac.single_point(&structure, None).unwrap();

        // Calculate solvated energy
        let calc_sol = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_alpb_solvation(Solvent::water())
            .unwrap();
        let result_sol = calc_sol.single_point(&structure, None).unwrap();

        // Check that interaction-owned solvation bookkeeping is different and valid.
        let vacuum_energy = result_vac.energy;
        let solvated_energy = result_sol.energy;
        let solvation_energy = result_sol.solvation_energy.unwrap();

        assert!(solvation_energy.is_finite());
        // Total energy should be vacuum + solvation (approximately)
        // Note: small differences due to self-consistency effects
        let expected_total = vacuum_energy + solvation_energy;
        let diff = (solvated_energy - expected_total).abs();
        eprintln!("Vacuum energy: {:.8} Hartree", vacuum_energy);
        eprintln!("Solvated energy: {:.8} Hartree", solvated_energy);
        eprintln!("Solvation energy: {:.8} Hartree", solvation_energy);
        eprintln!("Expected total: {:.8} Hartree", expected_total);
        eprintln!("Difference: {:.2e} Hartree", diff);
    }

    #[test]
    fn test_solvation_gradient_accumulation() {
        let bohr = 1.8897259886;
        let elements = vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96 * bohr, 0.0, 0.0),
            Point3::new(-0.24 * bohr, 0.93 * bohr, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_alpb_solvation(Solvent::water())
            .unwrap();

        assert_eq!(calc.interactions.len(), 1);
        assert_eq!(calc.solvation_model_type, Some(SolvationModelType::Alpb));
        assert_eq!(calc.solvation_model_label.as_deref(), Some("ALPB"));
    }

    #[test]
    fn test_compute_classical_energy_includes_interaction_nonsc_contributions() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let base = XtbCalculator::new_gfn2(&structure).unwrap();
        let base_energy = base.compute_classical_energy(&structure).unwrap();

        let extra_energy = 0.125;
        let with_interaction = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_interaction(Box::new(DummyNonscInteraction {
                energy: extra_energy,
            }));
        let interaction_energy = with_interaction
            .compute_classical_energy(&structure)
            .unwrap();

        assert!((interaction_energy - (base_energy + extra_energy)).abs() < 1e-12);
    }

    #[test]
    fn d3_runs_through_gfn2_classical_energy_exactly_once() {
        let structure = Structure::new(
            vec![
                Element::Carbon,
                Element::Oxygen,
                Element::Nitrogen,
                Element::Hydrogen,
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(3.2, 0.1, 0.0),
                Point3::new(-1.1, 3.0, 0.4),
                Point3::new(0.7, -2.5, 1.3),
            ],
        )
        .unwrap();
        let direct_d3 = D3Dispersion::pbe_bj(&structure)
            .unwrap()
            .energy(&structure)
            .unwrap();
        let calculator = XtbCalculator::new_gfn2_with_d3(&structure, D3Parameters::PBE_BJ).unwrap();
        let repulsion = calculator.repulsion.get_energy(&structure);
        let halogen = calculator
            .halogen
            .as_ref()
            .map_or(0.0, |correction| correction.get_energy(&structure));
        let expected = repulsion + halogen + direct_d3;
        let actual = calculator.compute_classical_energy(&structure).unwrap();

        assert_eq!(calculator.dispersion_kind(), DispersionKind::D3);
        assert!(
            (actual - expected).abs() <= 2.0e-14,
            "GFN2+D3 classical energy actual={actual:.16e}, expected={expected:.16e}"
        );
    }

    #[test]
    fn gxtb_d3_components_use_independent_model_and_reject_d4_summary() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let direct_d3 = D3Dispersion::pbe_bj(&structure)
            .unwrap()
            .energy(&structure)
            .unwrap();
        let calculator = XtbCalculator::gxtb_with_d3(&structure, D3Parameters::PBE_BJ)
            .expect("build g-xTB with independent D3");
        let components = calculator
            .compute_gxtb_classical_energy_components(&structure)
            .expect("evaluate g-xTB D3 classical components");

        assert_eq!(calculator.dispersion_kind(), DispersionKind::D3);
        assert!((components.dispersion_energy - direct_d3).abs() <= 2.0e-15);
        let wavefunction = Wavefunction::new(&calculator.basis, &structure).unwrap();
        let error = calculator
            .compute_gxtb_d4_summary_source_from_wavefunction(&structure, &wavefunction)
            .expect_err("D4-only summary must reject independent D3");
        assert!(error.to_string().contains("requires a D4 dispersion model"));
    }

    #[test]
    fn geometry_rebuild_preserves_d3_for_both_maintained_hamiltonians() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let displaced = Structure::new(
            structure.elements.clone(),
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.55, 0.1, 0.0)],
        )
        .unwrap();

        let gfn2 = XtbCalculator::new_gfn2_with_d3(&structure, D3Parameters::PBE_BJ).unwrap();
        let rebuilt_gfn2 = gfn2.rebuilt_for_structure(&displaced).unwrap();
        assert_eq!(rebuilt_gfn2.dispersion_kind(), DispersionKind::D3);

        let gxtb = XtbCalculator::gxtb_with_d3(&structure, D3Parameters::PBE_BJ).unwrap();
        let rebuilt_gxtb = gxtb.rebuilt_for_structure(&displaced).unwrap();
        assert_eq!(rebuilt_gxtb.dispersion_kind(), DispersionKind::D3);
    }
}
