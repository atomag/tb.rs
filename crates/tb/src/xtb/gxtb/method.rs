//! Geometry-independent g-xTB configuration.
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
use dftd3::D3Parameters;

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
/// The production physics is the maintained current-release g-xTB contract. There is no
/// paper/binary theory selector: audit/replay variants are intentionally outside this API.
/// Defaults select revD4, gradient-capable preparation and the CPU reference backend.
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
        }
    }
}

impl Gxtb {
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
            None => super::Model::from_gxtb_tables(structure)?,
        };
        model.set_local_response(self.local_response.clone());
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
        #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
        let context = if self.execution.scf == gxtb::scf::IterationPolicy::WebGpuF32ResidentScfRequired {
            Some(crate::scf::f32_native::WebGpuContext::request_blocking_with_selector(
                &self.adapter,
            )?)
        } else {
            None
        };
        let system = self.prepare_system(
            structure,
            #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
            context.as_ref(),
        )?;
        Ok(GxtbCalculation::from_system(
            self, system,
            #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
            context,
        ))
    }

    fn validate_periodic_execution(&self, structure: &Structure) -> Result<()> {
        if self.eeqbc_fragment.is_some() || self.local_response.is_some() {
            let one = self.execution.one_electron.resolve_for_geometry(0, structure.periodic);
            let scf = self.execution.scf.resolve_for_geometry(0, structure.periodic);
            if one != gxtb::scf::OneElectronPolicy::CpuF64
                || scf != gxtb::scf::IterationPolicy::CpuF64
            {
                return Err(crate::error::Error::InvalidInput(
                    "selected EEQBC-Fragment/local-response model requires CPU f64; GPU response is unavailable".into(),
                ));
            }
        }
        if structure.periodic == mctc::io::PeriodicBoundary::Bulk {
            let one = self.execution.one_electron.resolve_for_geometry(0, structure.periodic);
            let scf = self.execution.scf.resolve_for_geometry(0, structure.periodic);
            if one != gxtb::scf::OneElectronPolicy::CpuF64
                || scf != gxtb::scf::IterationPolicy::CpuF64 {
                return Err(crate::error::Error::InvalidInput(
                    "physical periodic g-xTB currently requires CPU f64: the GPU ACP/exchange image-complete operator and response are not yet validated; no older periodic operator or CPU fallback is substituted".into()));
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
        #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))] context: Option<
            &crate::scf::f32_native::WebGpuContext,
        >,
    ) -> Result<GxtbSystem> {
        self.validate_periodic_execution(&structure)?;
        let device_system: Option<GxtbSystem> = {
            #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
            {
                if let Some(context) = context.filter(|_| self.execution.scf == gxtb::scf::IterationPolicy::WebGpuF32ResidentScfRequired) {
                    if !matches!(self.dispersion, GxtbDispersion::NativeRevD4) {
                        return Err(crate::error::Error::InvalidInput("resident preparation requires native revD4".into()));
                    }
                    let canonical = structure.central_cell_canonicalized()?;
                    let model = self.model_for_structure(&canonical)?;
                    let prepared = model.prepare_resident_pre_scf_components(&canonical, self.response_level, context)?;
                    Some(GxtbSystem::from_prepared(&structure, canonical, prepared)?)
                } else {
                    None
                }
            }
            #[cfg(not(all(feature = "webgpu", not(target_arch = "wasm32"))))]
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
            GxtbDispersion::None => system.dispersion = crate::disp::DispersionCorrection::None,
            GxtbDispersion::NativeRevD4 => {},
            GxtbDispersion::D3(parameters) => {
                system.dispersion = dftd3::D3Dispersion::new(parameters.clone(), &structure)?.into();
            }
        }
        if let Some((cutoff, widths)) = self.dispersion_cutoff {
            if !matches!(self.dispersion, GxtbDispersion::NativeRevD4) {
                return Err(crate::error::Error::InvalidInput(
                    "explicit g-xTB dispersion cutoffs require native revD4".into(),
                ));
            }
            system = system.with_dispersion_cutoff(cutoff, widths)?;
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
