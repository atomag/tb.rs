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
            || warm_cycle_cap > self.options.max_iterations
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
            warm_options.max_iterations = warm_cycle_cap;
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
            cooling_options.max_iterations = self.options.max_iterations.min(cooling_budget);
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

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{read_poscar, CoordinateUnit};
    use std::{fs::File, path::PathBuf};

    fn search(phase: &str) -> GxtbCpuRootSearch {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gxtb/battery_derivatives")
            .join(format!("{phase}.poscar"));
        let structure = read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap();
        // Fixed contract-test radii are retained through warming and cooling.
        let method = Gxtb::default()
            .with_gamma_exchange_truncation(2.0, 3.0).unwrap()
            .with_dispersion_cutoff(
                crate::disp::d4::RealspaceCutoff {
                    cn: 30.0,
                    disp2: 50.0,
                    disp3: 25.0,
                },
                [5.0, 5.0],
            )
            .unwrap();
        GxtbCpuRootSearch::new_coherent(
            method,
            structure,
            ScfOptions {
                energy_threshold: 1e-11,
                density_threshold: 1e-12,
                max_iterations: 250,
                ..ScfOptions::default()
            },
        )
        .unwrap()
    }

    #[test]
    #[ignore = "explicit thermal success/failure and retained-state diagnosis"]
    fn thermal_stage_outcomes_probe() {
        for phase in ["liBcc","lic6","lic12"] {
            let mut s=search(phase);
            let primary=s.solve_primary().unwrap().clone();
            if primary.convergence.converged {s.qualify_current().unwrap();}
            let report=s.try_thermal_candidate(0.001,128,250).unwrap();
            println!("THERMAL_STAGE phase={phase} primary={primary:?} report={report:?}");
        }
    }

    #[test]
    fn thermal_rejects_invalid_inputs() {
        let mut s = search("liBcc");
        for temperature in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(s.try_thermal_candidate(temperature, 128, 250).is_err());
        }
        for (warm, total) in [(0, 250), (251, 300), (128, 138), (128, 8)] {
            assert!(s.try_thermal_candidate(0.001, warm, total).is_err());
        }
        assert_eq!(s.work().completed_cycles(), 0);
        assert!(s.result().is_none());
    }

    #[test]
    fn lic6_thermal_same_root() {
        let mut s=search("lic6");
        s.qualify_current().unwrap();
        let energy=s.result().unwrap().total;
        let state=s.current.state().unwrap().unwrap().clone();
        let certificate=s.certificate().unwrap().clone();
        let report=s.try_thermal_candidate(0.001,128,250).unwrap();
        assert_eq!(report.decision,CpuRootDecision::NotLower);
        let cooled=report.cooling_result.as_ref().unwrap();
        // Under the fixed-radius operator this trajectory returns the incumbent.
        // Equality is also NotLower; a distinct higher root is checked on H2.
        assert!(cooled.convergence.converged);
        assert!((cooled.total-energy).abs()<1e-11);
        assert_eq!(report.selection.as_ref().unwrap().decision,CpuRootDecision::NotLower);
        assert!(report.work.completed_cycles()<=250);
        assert_eq!(s.result().unwrap().total.to_bits(),energy.to_bits());
        assert_eq!(s.current.state().unwrap().unwrap().density,state.density);
        assert_eq!(s.certificate().unwrap(),&certificate);
    }

    #[test]
    fn lic12_thermal_rejects_cooling() {
        let mut s=search("lic12");
        let energy=s.solve_primary().unwrap().total;
        let state=s.current.state().unwrap().unwrap().clone();
        let report=s.try_thermal_candidate(0.001,128,250).unwrap();
        assert!(report.warm_result.as_ref().unwrap().convergence.converged);
        assert!(!report.cooling_result.as_ref().unwrap().convergence.converged);
        assert_eq!(report.decision,CpuRootDecision::Nonconverged);
        assert!(report.selection.is_none() && report.work.completed_cycles()<=250);
        assert_eq!(s.result().unwrap().total.to_bits(),energy.to_bits());
        assert_eq!(s.current.state().unwrap().unwrap().density,state.density);
        assert_eq!(s.current.state().unwrap().unwrap().focc,state.focc);
        assert_eq!(s.current.state().unwrap().unwrap().kt,0.0);
        assert!(s.certificate().is_none() && s.reference().is_err());
        // Finite-temperature convergence cannot certify the zero-T objective.
        // Its failed determinant still supports an explicitly budgeted physical
        // variational recovery, followed by the ordinary independent certificate.
        s.qualify_reference_with_recovery(250).unwrap();
        assert!(s.certificate().is_some());
    }

    #[test]
    fn bounded_thermal_recovery_root() {
        let mut s = search("liBcc");
        // A one-cycle primary supplies a genuine finite failed state. Its failure
        // is independent of changes to the default cold solver's convergence rate.
        s.options.max_iterations=1;
        assert!(!s.solve_primary().unwrap().convergence.converged);
        s.options.max_iterations=250;
        let report = s.try_thermal_candidate(0.001, 128, 250).unwrap();
        println!("THERMAL_RECOVERY report={report:?}");
        assert_eq!(report.decision, CpuRootDecision::Recovered);
        assert!(report.warm_result.as_ref().unwrap().convergence.converged);
        assert!(
            report
                .cooling_result
                .as_ref()
                .unwrap()
                .convergence
                .converged
        );
        assert!(report.work.completed_cycles() <= 250);
        assert_eq!(report.work.primary_cycles, 0);
        let selected = s.result().unwrap().total;
        assert!(selected.is_finite());
        assert_eq!(s.calculation().state().unwrap().unwrap().kt, 0.0);
        assert!(s.certificate().is_some());
        assert!(report.selection.as_ref().unwrap().certificate.is_some());
        let physical = s.qualified_gradient_with_polish(250).unwrap();
        assert!((physical.energy.total - selected).abs() <= 1e-11);
        assert!(physical.gradient.iter().all(|v| v.is_finite()));
        let before = s.calculation().state().unwrap().unwrap().clone();
        let before_energy = s.result().unwrap().total;
        let failed = s.try_thermal_candidate(0.001, 1, 250).unwrap();
        assert_eq!(failed.decision, CpuRootDecision::Nonconverged);
        assert_eq!(s.result().unwrap().total.to_bits(), before_energy.to_bits());
        assert_eq!(
            s.calculation().state().unwrap().unwrap().density,
            before.density
        );
        assert_eq!(s.calculation().state().unwrap().unwrap().focc, before.focc);
        assert!(s.certificate().is_some());
    }
}
