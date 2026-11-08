//! Canonical single-point configuration and electronic-temperature policy.

#![deny(missing_docs)]

use super::*;
use crate::xtb::gxtb;

pub(super) const DEFAULT_ELECTRONIC_TEMPERATURE_AU: f64 = 300.0 * 3.166_808_578_545_117e-6;
pub(super) const GXTB_ELECTRONIC_TEMPERATURE_AU: f64 = 0.0;

/// Controls whether atom-resolved energy decomposition is evaluated after SCF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomEnergyMode {
    /// Skip the atomwise reporting pass. Scalar energy and derivatives are unchanged.
    Off,
    /// Evaluate atomwise energy decomposition for reporting/parity fixtures.
    Atomwise,
}

/// Default high electronic temperature for staged SCF annealing.
///
/// The value is in Hartree and corresponds to about 1579 K. It is deliberately
/// above the ordinary 300 K Fermi smearing, but still small on the scale of
/// valence-level splittings.
pub const SCF_ANNEAL_DEFAULT_START_TEMPERATURE_AU: Real = 0.005;

/// Default maximum number of SCF cycles for each non-final annealing stage.
pub const SCF_ANNEAL_DEFAULT_STAGE_ITERATIONS: usize = 250;

/// Non-final annealing stages are only electronic warm-starts for the final
/// target-temperature SCF. Stop them once they are stable enough to seed the
/// final physical stage instead of spending iterations on production-level
/// convergence at the wrong electronic temperature.
pub const SCF_ANNEAL_BOOTSTRAP_ENERGY_THRESHOLD: Real = 1.0e-5;

/// Loose density threshold paired with `SCF_ANNEAL_BOOTSTRAP_ENERGY_THRESHOLD`.
///
/// The final stage still uses `ScfOptions::density_threshold`; this value
/// is only for non-final bootstrap stages that are discarded except for their
/// wavefunction.
pub const SCF_ANNEAL_BOOTSTRAP_DENSITY_THRESHOLD: Real = 1.0e-3;

/// Compact grammar advertised by the CLI for electronic-temperature annealing.
pub const SCF_TEMPERATURE_ANNEAL_SPEC: &str = "auto, fallback, off, START_HA[:STAGES[:STAGE_ITERATIONS]], T1_HA,T2_HA,...,TARGET_HA, or a fallback: prefix";

/// Source of the final SCF electronic temperature.
///
/// Method defaults retain the released zero-temperature g-xTB occupation and
/// the ordinary 300 K GFN2 occupation. Explicit values are honored by both
/// methods, including when they happen to equal another method's default.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ElectronicTemperature {
    /// Use native occupation smearing: 300 K for GFN2 and zero for g-xTB.
    MethodDefault,
    /// Explicit kT in Hartree; validated as finite and nonnegative before SCF.
    Explicit(Real),
}

impl Default for ElectronicTemperature {
    fn default() -> Self {
        Self::MethodDefault
    }
}

impl ElectronicTemperature {
    /// Construct a finite, nonnegative electronic kT in Hartree.
    ///
    /// This constructor rejects invalid temperatures immediately. The enum's
    /// explicit variant is also validated when a calculation resolves it.
    pub fn explicit(value: Real) -> Result<Self> {
        validate_electronic_temperature(value)?;
        Ok(Self::Explicit(value))
    }

    pub(crate) fn resolve(self, calculator: &impl PreparedXtbSystem) -> Result<Real> {
        let value = match self {
            Self::MethodDefault if calculator.h0.is_gxtb() => GXTB_ELECTRONIC_TEMPERATURE_AU,
            Self::MethodDefault => DEFAULT_ELECTRONIC_TEMPERATURE_AU,
            Self::Explicit(value) => value,
        };
        validate_electronic_temperature(value)?;
        Ok(value)
    }
}

fn validate_electronic_temperature(value: Real) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(Error::InvalidInput(format!(
            "electronic temperature must be finite and non-negative, got {value}"
        )));
    }
    Ok(())
}

/// Execution policy for staged electronic-temperature annealing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScfTemperatureAnnealMode {
    /// Always perform non-final annealing stages before the final target-temperature stage.
    Always,
    /// First try the target-temperature SCF. Anneal only if that stage fails
    /// to converge within the requested iteration budget.
    Fallback,
}

/// Staged electronic-temperature annealing settings for SCF warm-starts.
///
/// `stages` is the number of high-temperature non-final stages before the final
/// target-temperature stage. For example, `stages = 1` yields
/// `[start_temperature, target_temperature]`, while `stages = 3` yields two
/// additional geometrically spaced intermediate temperatures before the target.
/// The final stage always uses `ScfOptions::max_iterations`; only
/// non-final stages are limited by `stage_iterations`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScfTemperatureAnneal {
    /// First elevated electronic temperature in Hartree.
    pub start_temperature: Real,
    /// Number of non-final annealing stages.
    pub stages: usize,
    /// Maximum iterations for every non-final annealing stage.
    pub stage_iterations: usize,
    /// Whether to always anneal or only anneal after target-SCF failure.
    pub mode: ScfTemperatureAnnealMode,
    explicit_schedule: Option<Vec<Real>>,
}

impl ScfTemperatureAnneal {
    /// Conservative default staged anneal.
    pub fn auto() -> Self {
        Self {
            start_temperature: SCF_ANNEAL_DEFAULT_START_TEMPERATURE_AU,
            stages: 1,
            stage_iterations: SCF_ANNEAL_DEFAULT_STAGE_ITERATIONS,
            mode: ScfTemperatureAnnealMode::Always,
            explicit_schedule: None,
        }
    }

    /// Default fallback policy that tries the target SCF before annealing.
    pub fn fallback() -> Self {
        Self {
            mode: ScfTemperatureAnnealMode::Fallback,
            ..Self::auto()
        }
    }

    /// Construct and validate custom annealing settings.
    pub fn new(start_temperature: Real, stages: usize, stage_iterations: usize) -> Result<Self> {
        Self::new_with_mode(
            start_temperature,
            stages,
            stage_iterations,
            ScfTemperatureAnnealMode::Always,
        )
    }

    /// Construct and validate custom annealing settings with an explicit policy.
    pub fn new_with_mode(
        start_temperature: Real,
        stages: usize,
        stage_iterations: usize,
        mode: ScfTemperatureAnnealMode,
    ) -> Result<Self> {
        if !start_temperature.is_finite() || start_temperature <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "temperature anneal start must be a finite positive Hartree value, got {start_temperature}"
            )));
        }
        if stages == 0 {
            return Err(Error::InvalidInput(
                "temperature anneal stages must be at least 1".to_string(),
            ));
        }
        if stage_iterations == 0 {
            return Err(Error::InvalidInput(
                "temperature anneal stage iterations must be at least 1".to_string(),
            ));
        }
        Ok(Self {
            start_temperature,
            stages,
            stage_iterations,
            mode,
            explicit_schedule: None,
        })
    }

    /// Construct an exact temperature sequence in Hartree.
    pub fn explicit(temperatures: Vec<Real>, stage_iterations: usize) -> Result<Self> {
        Self::explicit_with_mode(
            temperatures,
            stage_iterations,
            ScfTemperatureAnnealMode::Always,
        )
    }

    /// Construct an exact temperature sequence with an explicit execution policy.
    pub fn explicit_with_mode(
        temperatures: Vec<Real>,
        stage_iterations: usize,
        mode: ScfTemperatureAnnealMode,
    ) -> Result<Self> {
        if stage_iterations == 0 {
            return Err(Error::InvalidInput(
                "temperature anneal stage iterations must be at least 1".to_string(),
            ));
        }
        if temperatures.len() < 2 {
            return Err(Error::InvalidInput(
                "explicit temperature schedule must contain a bootstrap and final stage"
                    .to_string(),
            ));
        }
        for &temperature in &temperatures {
            if !temperature.is_finite() || temperature < 0.0 {
                return Err(Error::InvalidInput(format!(
                    "explicit temperature schedule entries must be finite and non-negative, got {temperature}"
                )));
            }
        }
        for pair in temperatures.windows(2) {
            if pair[0] <= pair[1] {
                return Err(Error::InvalidInput(format!(
                    "explicit temperature schedule must be strictly decreasing, got {} then {}",
                    pair[0], pair[1]
                )));
            }
        }

        Ok(Self {
            start_temperature: temperatures[0],
            stages: temperatures.len() - 1,
            stage_iterations,
            mode,
            explicit_schedule: Some(temperatures),
        })
    }

    /// Parse an optional CLI-style annealing specification.
    pub fn from_optional_spec(
        spec: Option<&str>,
        target_temperature: Real,
    ) -> Result<Option<Self>> {
        match spec {
            Some(spec) => Self::from_spec(spec, target_temperature),
            None => Ok(None),
        }
    }

    /// Parse a CLI-style annealing specification.
    ///
    /// `off`/`none` return `Ok(None)`, `auto` returns the conservative default,
    /// and explicit specs use Hartree units.
    pub fn from_spec(spec: &str, target_temperature: Real) -> Result<Option<Self>> {
        let spec = spec.trim();
        if spec.is_empty() || spec.eq_ignore_ascii_case("off") || spec.eq_ignore_ascii_case("none")
        {
            return Ok(None);
        }
        let settings = if spec.eq_ignore_ascii_case("auto") {
            Self::auto()
        } else if spec.eq_ignore_ascii_case("fallback") || spec.eq_ignore_ascii_case("adaptive") {
            Self::fallback()
        } else {
            let lower = spec.to_ascii_lowercase();
            let (mode, body) = if lower.starts_with("fallback:") {
                (
                    ScfTemperatureAnnealMode::Fallback,
                    &spec["fallback:".len()..],
                )
            } else if lower.starts_with("adaptive:") {
                (
                    ScfTemperatureAnnealMode::Fallback,
                    &spec["adaptive:".len()..],
                )
            } else {
                (ScfTemperatureAnnealMode::Always, spec)
            };
            if body.contains(',') {
                let temperatures = body
                    .split(',')
                    .map(|field| {
                        let field = field.trim();
                        field.parse::<Real>().map_err(|err| {
                            Error::InvalidInput(format!(
                                "invalid explicit temperature anneal entry '{field}': {err}"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Self::explicit_with_mode(temperatures, SCF_ANNEAL_DEFAULT_STAGE_ITERATIONS, mode)?
            } else {
                let fields: Vec<&str> = body.split(':').collect();
                if fields.is_empty() || fields.len() > 3 || fields[0].trim().is_empty() {
                    return Err(Error::InvalidInput(format!(
                        "invalid temperature anneal specification; use {SCF_TEMPERATURE_ANNEAL_SPEC}"
                    )));
                }
                let start_temperature = fields[0].trim().parse::<Real>().map_err(|err| {
                    Error::InvalidInput(format!(
                        "invalid temperature anneal start '{}': {err}",
                        fields[0]
                    ))
                })?;
                let stages = if fields.len() >= 2 && !fields[1].trim().is_empty() {
                    fields[1].trim().parse::<usize>().map_err(|err| {
                        Error::InvalidInput(format!(
                            "invalid temperature anneal stages '{}': {err}",
                            fields[1]
                        ))
                    })?
                } else {
                    1
                };
                let stage_iterations = if fields.len() >= 3 && !fields[2].trim().is_empty() {
                    fields[2].trim().parse::<usize>().map_err(|err| {
                        Error::InvalidInput(format!(
                            "invalid temperature anneal stage iterations '{}': {err}",
                            fields[2]
                        ))
                    })?
                } else {
                    SCF_ANNEAL_DEFAULT_STAGE_ITERATIONS
                };
                Self::new_with_mode(start_temperature, stages, stage_iterations, mode)?
            }
        };

        settings.validate_for_target(target_temperature)?;
        Ok(Some(settings))
    }

    fn validate_for_target(&self, target_temperature: Real) -> Result<()> {
        if !target_temperature.is_finite() || target_temperature < 0.0 {
            return Err(Error::InvalidInput(format!(
                "final electronic temperature must be finite and non-negative, got {target_temperature}"
            )));
        }
        if self.start_temperature <= target_temperature {
            return Err(Error::InvalidInput(format!(
                "temperature anneal start ({}) must exceed the final electronic temperature ({target_temperature})",
                self.start_temperature
            )));
        }
        if let Some(temperatures) = self.explicit_schedule.as_ref() {
            let final_temperature = temperatures
                .last()
                .copied()
                .expect("explicit schedules are validated as non-empty");
            if final_temperature != target_temperature {
                return Err(Error::InvalidInput(format!(
                    "explicit temperature schedule ends at {final_temperature}, but the final electronic temperature is {target_temperature}"
                )));
            }
        }
        Ok(())
    }

    /// Temperature schedule ending exactly at `target_temperature`.
    pub fn schedule(&self, target_temperature: Real) -> Result<Vec<Real>> {
        self.validate_for_target(target_temperature)?;
        if let Some(temperatures) = self.explicit_schedule.as_ref() {
            return Ok(temperatures.clone());
        }
        let target_floor = if target_temperature > 0.0 {
            target_temperature
        } else {
            1.0e-12
        };
        let ratio = (target_floor / self.start_temperature).powf(1.0 / self.stages as Real);

        let mut temperatures = Vec::with_capacity(self.stages + 1);
        let mut temperature = self.start_temperature;
        for _ in 0..self.stages {
            temperatures.push(temperature);
            temperature *= ratio;
        }
        temperatures.push(target_temperature);
        Ok(temperatures)
    }
}

/// Numerical SCF controls for one operation.
///
/// Iteration budgets, thresholds and smearing are specified here. Concrete
/// session operations select their own observable mode, so `energy` overrides
/// `compute_gradient` and `atom_energy_mode`. A g-xTB session retains the backend
/// choice made on its method configuration, independently of these numerical controls.
#[derive(Debug, Clone)]
pub struct ScfOptions {
    /// Absolute SCF energy-change convergence threshold in Hartree.
    pub energy_threshold: Real,
    /// Threshold for the method's density/charge convergence metric.
    /// Resident g-xTB applies this to historical macrocycle-input Fock-DIIS RMS
    /// (Hartree), with independently latched stopping criteria. Its optional
    /// physical terminal orbital certificate has a separate fixed norm/limit;
    /// this setting does not specify returned-orbital or physical energy accuracy.
    pub density_threshold: Real,
    /// Maximum final-temperature SCF macro-iterations for this operation.
    pub max_iterations: usize,
    /// Low-level derivative request; concrete energy/gradient operations override it.
    pub compute_gradient: bool,
    /// Dimensionless Gaussian integral screening threshold, independent of distance cutoffs.
    pub integral_cutoff: Real,
    /// Optional explicit SCF initial guess override
    pub initial_guess: Option<InitialGuess>,
    /// Optional atom-resolved physical spin populations for a cold g-xTB guess.
    pub initial_magnetic_moments: Option<Vec<Real>>,
    /// Generalized eigensolver used during SCF.
    pub eigensolver: ScfEigensolver,
    /// Method-default or explicit electronic temperature in Hartree.
    pub electronic_temperature: ElectronicTemperature,
    /// Optional staged electronic-temperature annealing before the final target-temperature SCF.
    pub temperature_anneal: Option<ScfTemperatureAnneal>,
    /// Include SCF-only stabilizer interactions in this SCF run.
    pub include_stabilizers: bool,
    /// Optional override for the xTB SCF mixer damping.
    pub mixer_damping: Option<Real>,
    /// Explicit periodic full-Fock Pulay for zero-temperature CPU g-xTB.
    /// `None` preserves the fast released DIIS policy. This option changes
    /// only the solver iteration; it does not change spin or physical terms.
    pub gxtb_periodic_pulay: Option<crate::scf::types::ScfGxtbPeriodicPulay>,
    /// Optional explicit SCF mixer settings. `None` preserves native tblite Broyden defaults.
    pub mixer: Option<MixerSettings>,
    /// Low-level decomposition request; concrete operation selection overrides it.
    pub atom_energy_mode: AtomEnergyMode,
    /// Retain integral data explicitly requested by audit or artifact consumers.
    pub save_integrals: bool,
    /// Optional Cartesian electric field in atomic units, at the laboratory origin.
    /// The interaction energy is `-field dot molecular_dipole`.
    /// Resident WebGPU SCF supports this for finite structures and keeps the
    /// field-dependent Hamiltonian, populations and energy on the selected device.
    pub external_electric_field: Option<[Real; 3]>,
    /// Project equivalent disconnected AO-block state variables during SCF.
    /// Default is `false`.
    pub symmetrize_blocks: bool,
    /// DIIS acceleration in occupied-virtual orbital-rotation space.
    pub kdiis: ScfKdiisSettings,
    /// WIP automatic switch monitor for trust-region augmented-Hessian SCF.
    ///
    /// This remains disabled by default. The hard-PBC GFN2 policy will not
    /// auto-enable it unless the explicit execution policy permits WIP TRAH promotion.
    pub auto_trah: ScfAutoTrahSettings,
    /// WIP trust-region augmented-Hessian orbital-rotation SCF controls.
    ///
    /// Direct enablement is treated as an explicit experimental opt-in by the
    /// caller.
    pub trah: ScfTrahSettings,
    /// Method-neutral SCF algorithm policy.
    pub execution: ScfExecutionPolicy,
    /// Low-level g-xTB backend choice; a concrete session uses its method's policy.
    pub gxtb_execution: gxtb::scf::ExecutionPolicy,
    /// Physical adapter used by the WebGPU half of g-xTB execution.
    pub gxtb_adapter: gxtb::scf::AdapterSelector,
    /// Optional per-iteration SCF progress callback.
    pub scf_progress: Option<ScfProgressCallback>,
    /// Destination for diagnostic traces generated by this calculation.
    pub trace_sink: crate::TraceSink,
}

impl Default for ScfOptions {
    fn default() -> Self {
        Self {
            energy_threshold: 1e-6,
            density_threshold: 2e-5,
            max_iterations: 250,
            compute_gradient: false,
            integral_cutoff: 1e-10,
            initial_guess: None,
            initial_magnetic_moments: None,
            eigensolver: ScfEigensolver::default(),
            electronic_temperature: ElectronicTemperature::MethodDefault,
            temperature_anneal: None,
            include_stabilizers: false,
            mixer_damping: None,
            gxtb_periodic_pulay: None,
            mixer: None,
            atom_energy_mode: AtomEnergyMode::Off,
            save_integrals: false,
            external_electric_field: None,
            symmetrize_blocks: false,
            kdiis: ScfKdiisSettings::default(),
            auto_trah: ScfAutoTrahSettings::default(),
            trah: ScfTrahSettings::default(),
            execution: ScfExecutionPolicy::default(),
            gxtb_execution: gxtb::scf::ExecutionPolicy::default(),
            gxtb_adapter: gxtb::scf::AdapterSelector::default(),
            scf_progress: None,
            trace_sink: crate::TraceSink::default(),
        }
    }
}
