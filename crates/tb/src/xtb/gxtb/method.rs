//! Geometry-independent g-xTB configuration.
//!
//! Periodic g-xTB is Gamma-only (k = 0); k-point meshes are not supported
//! product functionality. Periodic image support is a real-space control.
//!
//! Physical model choices and backend policy belong here. Convergence thresholds,
//! temperatures and iteration budgets belong to [`crate::xtb::ScfOptions`].

#![deny(missing_docs)]

use crate::xtb::gxtb;
use mctc::io::Structure;

use super::calculation::GxtbCalculation;

use super::{GxtbSystem, ResponseLevel};
use crate::error::Result;
use crate::solvation::SolvationInput;
use dispersion::d3::D3Parameters;

/// Dispersion contribution selected before preparing g-xTB.
#[derive(Debug, Clone)]
pub enum GxtbDispersion {
    /// No empirical dispersion correction.
    None,
    /// Native self-consistent revD4 pair energy and charge-independent ATM term.
    NativeRevD4,
    /// Charge-independent D3 pair/ATM correction with explicit damping parameters.
    D3(D3Parameters),
}

/// g-xTB model configuration with no geometry-dependent matrix storage.
///
/// Periodic calculations are Gamma-only. The experimental sampled APIs below
/// are outside that contract and must not be used as the production repair.
///
/// The production physics is the maintained current-release g-xTB contract. There is no
/// paper/binary theory selector: audit/replay variants are intentionally outside this API.
/// Defaults select revD4, gradient-capable preparation and the CPU reference backend.
/// Bulk Gamma calculations require explicit fixed exchange radii.
/// Clone this small configuration to prepare independent sessions; prepared integrals and
/// electronic state belong exclusively to those sessions.
#[derive(Debug, Clone)]
pub struct Gxtb {
    dispersion: GxtbDispersion,
    dispersion_cutoff: Option<(crate::disp::d4::RealspaceCutoff, [f64; 2])>,
    response_level: ResponseLevel,
    execution: gxtb::scf::ExecutionPolicy,
    adapter: gxtb::scf::AdapterSelector,
    spin_polarized: bool,
    solvation: Option<SolvationInput>,
    eeqbc_fragment: Option<crate::multicharge::EeqbcFragmentSpec>,
    local_response: Option<super::LocalResponseTable>,
    periodic_sampling: Option<super::PeriodicSampling>,
    gamma_exchange_truncation: Option<super::GammaExchangeTruncation>,
}

impl Default for Gxtb {
    fn default() -> Self {
        Self {
            dispersion: GxtbDispersion::NativeRevD4,
            dispersion_cutoff: None,
            response_level: ResponseLevel::Gradient,
            execution: gxtb::scf::ExecutionPolicy::default(),
            adapter: gxtb::scf::AdapterSelector::default(),
            spin_polarized: false,
            solvation: None,
            eeqbc_fragment: None,
            local_response: None,
            periodic_sampling: None,
            gamma_exchange_truncation: None,
        }
    }
}

impl Gxtb {
    /// Return the configured Gamma exchange radii in bohr.
    pub fn gamma_exchange_truncation(&self) -> Option<super::GammaExchangeTruncation> {
        self.gamma_exchange_truncation
    }

    /// Set fixed Gamma exchange radii Rd and Rc, in bohr.
    ///
    /// The kernel matches its value and first two derivatives at Rd.
    /// All three quantities reach zero at Rc. Every cell must satisfy
    /// `2 Rc < shortest nonzero lattice translation`.
    /// Geometry replacement and optimization retain both radii.
    ///
    /// ```no_run
    /// # fn calculate(structure: mctc::io::Structure) -> tb::error::Result<()> {
    /// let mut calculation = tb::xtb::Gxtb::default()
    ///     .with_gamma_exchange_truncation(8.0, 12.0)?
    ///     .prepare(structure)?;
    /// let result = calculation.gradient(&tb::xtb::ScfOptions::default())?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_gamma_exchange_truncation(mut self, rd: f64, rc: f64) -> Result<Self> {
        self.gamma_exchange_truncation = Some(super::GammaExchangeTruncation::new(rd, rc)?);
        Ok(self)
    }

    /// Experimental sampled-functional prototype, outside Gamma-only g-xTB support.
    /// This local prototype changes the electronic sampling and is not the
    /// supported periodic repair or a production configuration recommendation.
    /// Its current implementation is restricted native CPU-f64 revD4.
    ///
    /// ```no_run
    /// use tb::xtb::{Gxtb, ScfOptions, ElectronicTemperature};
    /// use tb::xtb::gxtb::PeriodicSampling;
    /// # fn calculate(structure: mctc::io::Structure) -> tb::error::Result<()> {
    /// let mut calculation = Gxtb::default()
    ///     .with_periodic_sampling(PeriodicSampling {
    ///         mesh: [4, 4, 4], // Example quadrature; converge for the material.
    ///         interaction_tail: 1e-12,
    ///     })
    ///     .prepare(structure)?;
    /// let options = ScfOptions {
    ///     electronic_temperature: ElectronicTemperature::Explicit(0.0),
    ///     temperature_anneal: None,
    ///     ..Default::default()
    /// };
    /// let result = calculation.gradient(&options)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_periodic_sampling(mut self,sampling:super::PeriodicSampling)->Self {
        self.periodic_sampling=Some(sampling);self
    }

    pub(crate) fn periodic_sampling(&self)->Option<super::PeriodicSampling>{self.periodic_sampling}
    /// Prepare the experimental sampled prototype, outside Gamma-only g-xTB support.
    /// This currently requires CPU f64, native revD4, zero
    /// spin excess and the default descriptor model; unsupported configurations
    /// return errors rather than selecting a different functional.
    pub fn prepare_periodic(self,structure:Structure,sampling:super::PeriodicSampling)->Result<super::GxtbPeriodicCalculation> {
        if self.gamma_exchange_truncation.is_some() {
            return Err(crate::error::Error::InvalidInput("Gamma exchange truncation cannot be combined with sampled periodic exchange".into()));
        }
        self.validate_periodic_execution(&structure)?;
        if !matches!(self.dispersion,GxtbDispersion::NativeRevD4) || self.dispersion_cutoff.is_some()
            || self.spin_polarized || self.solvation.is_some() || self.eeqbc_fragment.is_some() || self.local_response.is_some() {
            return Err(crate::error::Error::InvalidInput("sampled periodic g-xTB requires the native restricted revD4 model".into()));
        }
        super::GxtbPeriodicCalculation::new(structure,sampling)
    }

    /// Select the continuous EEQBC-Fragment preprocessing prototype.
    ///
    /// Sectors and integer asymptotic charges refer to this calculation's exact
    /// atom order. Capacity-dependent exchange permits contact charge transfer.
    /// Selection persists through geometry replacement, restart and density
    /// response. This prototype currently requires explicit CPU-f64 execution.
    pub fn with_eeqbc_fragment(mut self, spec: crate::multicharge::EeqbcFragmentSpec) -> Self {
        self.eeqbc_fragment = Some(spec);
        self
    }

    /// Select an explicit atomic angular-response residual in the existing AO space.
    /// This CPU-f64 prototype preserves the default tables and requires a complete
    /// element table. Energy, Fock and overlap response use the same functional.
    pub fn with_local_response(mut self, table: super::LocalResponseTable) -> Self {
        self.local_response = Some(table);
        self
    }

    pub(super) fn model_for_structure(&self, structure: &Structure) -> Result<super::Model> {
        let mut model = match self.eeqbc_fragment.as_ref() {
            Some(spec) => super::Model::from_gxtb_tables_with_eeqbc_fragment(structure, spec.clone())?,
            #[cfg(feature = "webgpu")]
            None if self.execution.scf.uses_resident_scf()
                && structure.periodic == mctc::io::PeriodicBoundary::None =>
                super::Model::molecular_device_tables(structure)?,
            None => super::Model::from_gxtb_tables(structure)?,
        };
        model.set_local_response(self.local_response.clone());
        model.set_gamma_exchange_truncation(self.gamma_exchange_truncation);
        Ok(model)
    }

    /// Disable the empirical dispersion correction explicitly.
    pub fn without_dispersion(mut self) -> Self {
        self.dispersion = GxtbDispersion::None;
        self
    }

    /// Replace native revD4 with the specified charge-independent D3 correction.
    ///
    /// This explicit ablation changes the physical model and removes the native
    /// charge-dependent dispersion potential from SCF.
    pub fn with_d3(mut self, parameters: D3Parameters) -> Self {
        self.dispersion = GxtbDispersion::D3(parameters);
        self
    }

    /// Explicitly set native revD4 real-space radii and pair/ATM switch widths, in Bohr.
    ///
    /// Defaults remain the released radii (CN 30, pair 50, ATM 25) with hard
    /// cutoffs. Positive widths opt into the DFT-D4 quintic truncation switch;
    /// this changes the numerical energy and must be converged independently.
    /// Widths above a radius use that full radius. The policy is retained across
    /// geometry replacement and optimization. It cannot be combined with D3 or
    /// disabled dispersion; invalid values are rejected instead of ignored.
    pub fn with_dispersion_cutoff(
        mut self,
        cutoff: crate::disp::d4::RealspaceCutoff,
        widths: [f64; 2],
    ) -> Result<Self> {
        if !matches!(self.dispersion, GxtbDispersion::NativeRevD4) {
            return Err(crate::error::Error::InvalidInput(
                "explicit g-xTB dispersion cutoffs require native revD4".into(),
            ));
        }
        if [cutoff.cn, cutoff.disp2, cutoff.disp3].iter().any(|r| !r.is_finite() || *r <= 0.0)
            || widths.iter().any(|w| !w.is_finite() || *w < 0.0)
        {
            return Err(crate::error::Error::InvalidInput(
                "g-xTB dispersion radii must be finite and positive and widths finite and nonnegative".into(),
            ));
        }
        self.dispersion_cutoff = Some((cutoff, widths));
        Ok(self)
    }

    /// Select which derivative products preparation retains for later operations.
    ///
    /// Energy-only preparation reduces retained derivative data. Gradient is the
    /// default for callers that will request forces or geometry optimization.
    pub fn with_response_level(mut self, response_level: ResponseLevel) -> Self {
        self.response_level = response_level;
        self
    }

    /// Select one-electron and SCF execution policies for this session.
    ///
    /// This policy takes precedence over the low-level backend fields in per-call
    /// options. Required GPU policies report unavailable or unsupported execution
    /// as errors; measured crossover explicitly permits size-based CPU selection.
    pub fn with_execution(mut self, execution: gxtb::scf::ExecutionPolicy) -> Self {
        self.execution = execution;
        self
    }

    /// Pin the WebGPU half of this calculation to one physical adapter.
    pub fn with_adapter(mut self, adapter: gxtb::scf::AdapterSelector) -> Self {
        self.adapter = adapter;
        self
    }

    /// Enable the additional parameterized spin-polarization interaction.
    ///
    /// The structure's electron count still determines restricted or unrestricted
    /// orbital occupation; this setting does not replace that occupation choice.
    pub fn with_spin_polarization(mut self) -> Self {
        self.spin_polarized = true;
        self
    }

    /// Retain a solvation model for preparation and subsequent geometry replacement.
    ///
    /// Solvent, kernel and reference-state choices are validated during preparation.
    pub fn with_solvation(mut self, solvation: SolvationInput) -> Self {
        self.solvation = Some(solvation);
        self
    }

    /// Consume this configuration and a Bohr-coordinate structure to prepare a session.
    ///
    /// Geometry descriptors, the adapted basis and one-electron products are
    /// prepared here. SCF starts only when an operation is requested. Invalid
    /// geometry, unsupported elements or solvation preparation errors yield no session.
    pub fn prepare(self, structure: Structure) -> Result<GxtbCalculation> {
        self.validate_periodic_execution(&structure)?;
        let periodic=if let Some(sampling)=self.periodic_sampling {
            Some(self.clone().prepare_periodic(structure.clone(),sampling)?)
        }else{None};
        #[cfg(feature = "webgpu")]
        let context = if self.execution.scf == gxtb::scf::IterationPolicy::WebGpuF32ResidentScfRequired {
            Some(crate::scf::f32_native::WebGpuContext::request_blocking_with_selector(
                &self.adapter,
            )?)
        } else {
            None
        };
        let system = if let Some(periodic) = &periodic {
            periodic.shared_system(&structure)?
        } else { self.prepare_system(
            structure,
            #[cfg(feature = "webgpu")]
            context.as_ref(),
            #[cfg(feature = "webgpu")]
            None,
        )? };
        let mut calculation=GxtbCalculation::from_system(
            self, system,
            #[cfg(feature = "webgpu")]
            context,
        );
        calculation.install_periodic(periodic);
        Ok(calculation)
    }

    fn validate_periodic_execution(&self, structure: &Structure) -> Result<()> {
        if let Some(radii) = self.gamma_exchange_truncation {
            if self.periodic_sampling.is_some() {
                return Err(crate::error::Error::InvalidInput(
                    "Gamma exchange truncation cannot be combined with sampled periodic exchange".into(),
                ));
            }
            radii.validate_cell(structure)?;
        }
        if self.eeqbc_fragment.is_some() || self.local_response.is_some() {
            if self.execution.scf != gxtb::scf::IterationPolicy::CpuF64 {
                return Err(crate::error::Error::InvalidInput(
                    "selected EEQBC-Fragment/local-response model requires CPU f64; GPU response is unavailable".into(),
                ));
            }
        }
        if structure.periodic == mctc::io::PeriodicBoundary::Bulk {
            if self.execution.scf.uses_resident_scf() && self.gamma_exchange_truncation.is_none() {
                return Err(crate::error::Error::InvalidInput(
                    "periodic GPU execution requires explicit fixed Gamma radii".into()));
            }
        }
        Ok(())
    }

    pub(super) fn execution(&self) -> &gxtb::scf::ExecutionPolicy {
        &self.execution
    }

    pub(super) fn adapter(&self) -> &gxtb::scf::AdapterSelector {
        &self.adapter
    }

    pub(super) fn prepare_system(
        &self,
        structure: Structure,
        #[cfg(feature = "webgpu")] context: Option<
            &crate::scf::f32_native::WebGpuContext,
        >,
        #[cfg(feature = "webgpu")] previous: Option<&GxtbSystem>,
    ) -> Result<GxtbSystem> {
        if structure.periodic == mctc::io::PeriodicBoundary::Bulk && self.gamma_exchange_truncation.is_none() {
            return Err(crate::error::Error::InvalidInput(
                "Missing Gamma exchange truncation in the bulk g-xTB model".into(),
            ));
        }
        self.validate_periodic_execution(&structure)?;
        let device_system: Option<GxtbSystem> = {
            #[cfg(feature = "webgpu")]
            {
                if self.execution.scf.uses_resident_scf() {
                    let context = context.ok_or_else(|| crate::error::Error::InvalidInput(
                        "resident g-xTB preparation requires its calculation device".into(),
                    ))?;
                    if !matches!(self.dispersion, GxtbDispersion::NativeRevD4) {
                        return Err(crate::error::Error::InvalidInput("resident preparation requires native revD4".into()));
                    }
                    let canonical = structure.central_cell_canonicalized()?;
                    let replay = previous.filter(|system| {
                        let old = system.prepared_structure();
                        canonical.periodic == mctc::io::PeriodicBoundary::None
                            && old.periodic == canonical.periodic
                            && old.total_charge == canonical.total_charge
                            && old.elements == canonical.elements
                    });
                    let prepared = if let Some(system) = replay {
                        system.stage_finite_update(context, &canonical)?
                    } else {
                        let model = self.model_for_structure(&canonical)?;
                        model.prepare_resident_pre_scf_components(&canonical, self.response_level, context)?
                    };
                    let dispersion = match previous {
                        Some(system) => {
                            system.dispersion.resident()?;
                            system.dispersion.rebuilt_for_geometry(&canonical)?
                        }
                        None => {
                            let mut source = context.resident_d4_references(&canonical)?;
                            if let Some((cutoff, widths)) = self.dispersion_cutoff {
                                source.cutoff = cutoff;
                                source.widths = widths;
                            }
                            crate::disp::d4::SystemDispersion::Resident(std::sync::Arc::new(source))
                        }
                    };
                    let mut system = GxtbSystem::from_parts(
                        &structure, canonical, std::sync::Arc::new(prepared), dispersion,
                    )?;
                    if structure.periodic == mctc::io::PeriodicBoundary::None {
                        system.bind_finite_reader(context);
                    }
                    Some(system)
                } else {
                    None
                }
            }
            #[cfg(not(feature = "webgpu"))]
            { None }
        };
        let mut system = if let Some(system) = device_system {
            system
        } else {
            let canonical = structure.central_cell_canonicalized()?;
            let model = self.model_for_structure(&canonical)?;
            let prepared = model.prepare_runtime_pre_scf_components_with_gxtb_defaults_for_capability(
                &canonical, canonical.total_charge, self.response_level,
            )?;
            GxtbSystem::from_prepared(&structure, canonical, prepared)?
        };
        match &self.dispersion {
            GxtbDispersion::None => system.dispersion = crate::disp::DispersionCorrection::None.into(),
            GxtbDispersion::NativeRevD4 => {},
            GxtbDispersion::D3(parameters) => {
                system.dispersion = dispersion::d3::D3Dispersion::new(parameters.clone(), &structure)?.into();
            }
        }
        if let Some((cutoff, widths)) = self.dispersion_cutoff {
            if !matches!(self.dispersion, GxtbDispersion::NativeRevD4) {
                return Err(crate::error::Error::InvalidInput(
                    "explicit g-xTB dispersion cutoffs require native revD4".into(),
                ));
            }
            if !cfg!(feature = "webgpu") || !self.execution.scf.uses_resident_scf() {
                system = system.with_dispersion_cutoff(cutoff, widths)?;
            }
        }
        if self.spin_polarized {
            system = system.with_spin_polarization(&structure);
        }
        if let Some(solvation) = self.solvation.as_ref() {
            system = system.with_solvation_input(solvation.clone())?;
        }
        system.structure = structure;
        Ok(system)
    }
}
