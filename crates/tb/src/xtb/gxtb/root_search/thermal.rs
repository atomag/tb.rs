//! Explicit warm-start preconditioning followed by strict target-state selection.
//!
//! Temperature changes the search trajectory only. The warm free energy is
//! recorded separately and is never compared with the incumbent's T=0 energy.
//! All stages retain the requested energy/Fock thresholds. Cooling executes the
//! ordinary zero-temperature SCF; changing a state's temperature label alone
//! is never sufficient for admission.
use super::*;

/// Evidence from one explicitly budgeted thermal candidate.
#[derive(Debug, Clone)]
pub struct CpuRootThermalTrialReport {
    /// Overall decision; only a qualified zero-temperature selection can succeed.
    pub decision: CpuRootDecision,
    /// Requested positive warm-stage kT in Hartree.
    pub temperature_hartree: f64,
    /// Shared cap for warm, cooling, candidate and qualification-restart cycles.
    /// The ordinary primary attempt is reported separately by the root owner.
    pub cycle_budget: usize,
    /// Warm result. Its total is the electronic free energy at the stated kT.
    /// It is excluded from the zero-temperature energy ordering.
    pub warm_result: Option<EnergyResult>,
    /// Result of an actual ordinary zero-temperature SCF from the warm state.
    pub cooling_result: Option<EnergyResult>,
    /// Final independent zero-temperature candidate and qualification report.
    pub selection: Option<CpuRootTrialReport>,
    /// All work in this explicit request, including rejected and warm stages.
    pub work: CpuRootWork,
    /// Failure explanation; the previous electronic owner remains intact.
    pub reason: Option<String>,
}

impl GxtbCpuRootSearch {
    /// Explore one independent configured cold guess at a declared positive kT,
    /// cool it through a real SCF to 0 K, and apply ordinary protected selection.
    ///
    /// This is opt-in preconditioning. There is no material-dependent default,
    /// automatic spin hypothesis, relaxed stopping bound, or accepted warm energy.
    /// `warm_cycle_cap` is at most the primary per-operation limit. The shared
    /// `additional_cycles` cap also reserves cooling, a two-cycle independent
    /// candidate, and the usual eight-cycle qualification restart.
    /// A previously converged incumbent must be qualified before competition.
    pub fn try_thermal_candidate(
        &mut self,
        temperature_hartree: f64,
        warm_cycle_cap: usize,
        additional_cycles: usize,
    ) -> Result<CpuRootThermalTrialReport> {
        const FINAL_RESERVE: usize = CPU_ROOT_RESTART_CYCLES + 2;
        if !temperature_hartree.is_finite() || temperature_hartree <= 0.0 {
            return Err(Error::InvalidInput(
                "thermal candidate kT must be finite and positive".into(),
            ));
        }
        if warm_cycle_cap == 0
            || warm_cycle_cap > self.options.max_iter
            || additional_cycles
                .checked_sub(FINAL_RESERVE)
                .is_none_or(|available| warm_cycle_cap >= available)
        {
            return Err(Error::InvalidInput(
                "thermal candidate budget must cover warm SCF, cooling and ten reserved final cycles; warm cap cannot exceed the primary cap".into()));
        }
        self.prepare_explicit_candidate()?;
        if self
            .result
            .as_ref()
            .is_some_and(|v| v.convergence.converged)
            && self.certificate.is_none()
            && self.qualification_error.is_none()
        {
            return Err(Error::InvalidInput(
                "qualify the incumbent before thermal competition".into(),
            ));
        }
        let before = self.work;
        let mut report = CpuRootThermalTrialReport {
            decision: CpuRootDecision::Error,
            temperature_hartree,
            cycle_budget: additional_cycles,
            warm_result: None,
            cooling_result: None,
            selection: None,
            work: CpuRootWork::default(),
            reason: None,
        };
        let outcome = (|| -> Result<()> {
            self.work.candidate_preparations += 1;
            let mut candidate = self
                .method
                .clone()
                .prepare(self.current.structure().clone())?;
            let mut warm_options = self.options.clone();
            warm_options.electronic_temperature =
                ElectronicTemperature::explicit(temperature_hartree)?;
            warm_options.gxtb_periodic_pulay = None;
            warm_options.max_iter = warm_cycle_cap;
            let warm = observed_energy(
                &mut candidate,
                &warm_options,
                &mut self.work.candidate_cycles,
            )?;
            report.warm_result = Some(warm.clone());
            if ![warm.total, warm.electronic, warm.pre_scf]
                .iter()
                .all(|x| x.is_finite())
            {
                return Err(Error::Numerical("nonfinite warm-stage energy".into()));
            }
            if !warm.convergence.converged {
                report.decision = CpuRootDecision::Nonconverged;
                report.reason =
                    Some("warm stage did not converge; no target-state selection occurred".into());
                return Ok(());
            }
            let spent = work_delta(self.work, before).completed_cycles();
            let cooling_budget = additional_cycles
                .checked_sub(spent)
                .and_then(|remaining| remaining.checked_sub(FINAL_RESERVE))
                .filter(|&v| v > 0)
                .ok_or_else(|| {
                    Error::Numerical("thermal candidate exhausted the shared work budget".into())
                })?;
            let mut cooling_options = self.options.clone();
            cooling_options.electronic_temperature = ElectronicTemperature::explicit(0.0)?;
            cooling_options.gxtb_periodic_pulay = None;
            cooling_options.max_iter = self.options.max_iter.min(cooling_budget);
            let cooled = observed_energy(
                &mut candidate,
                &cooling_options,
                &mut self.work.candidate_cycles,
            )?;
            report.cooling_result = Some(cooled.clone());
            if !cooled.convergence.converged {
                report.decision = CpuRootDecision::Nonconverged;
                report.reason =
                    Some("zero-temperature cooling did not converge; incumbent retained".into());
                return Ok(());
            }
            let seed = candidate.take_state()?;
            if seed.kt != 0.0 {
                return Err(Error::Numerical(
                    "cooling did not return a zero-temperature electronic state".into(),
                ));
            }
            let remaining = additional_cycles
                .checked_sub(work_delta(self.work, before).completed_cycles())
                .ok_or_else(|| {
                    Error::Numerical("thermal candidate exceeded the shared work budget".into())
                })?;
            let selection = self.try_candidate(CpuRootSeed::Restart(seed), None, remaining)?;
            report.decision = selection.decision;
            report.reason = selection.reason.clone();
            report.selection = Some(selection);
            Ok(())
        })();
        if let Err(error) = outcome {
            self.work.errored_operations += 1;
            report.reason = Some(error.to_string());
        }
        report.work = work_delta(self.work, before);
        debug_assert!(report.work.completed_cycles() <= additional_cycles);
        Ok(report)
    }
}
