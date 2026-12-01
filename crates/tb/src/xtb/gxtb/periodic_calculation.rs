//! Experimental sampled calculation, outside the supported Gamma-only g-xTB contract.
//! This local prototype is not the Gamma-only repair or production release path.
//! The mesh is a physical quadrature control and is never silently inferred
//! from Gamma data. Changing geometry prepares a new immutable objective.

use super::exchange::bloch::{Objective, ScfControls, ScfResult};
use crate::error::{Error, Result};
use crate::xtb::{EnergyResult, GradientResult};
use mctc::io::Structure;

/// Uniform periodic electronic sampling and coefficient-tail control.
#[derive(Debug, Clone, Copy)]
pub struct PeriodicSampling {
    /// Gamma-centered grid along the three reciprocal lattice vectors.
    pub mesh: [usize; 3],
    /// Absolute omitted interaction-coefficient bound, in Hartree.
    /// This does not certify energy, force, or k-point convergence.
    pub interaction_tail: f64,
}

/// Restricted CPU-f64 periodic g-xTB calculation, with optional electronic temperature.
/// All energy/force/stress calls use the same sampled functional and revD4.
/// The caller must establish sampling convergence for its observables.
pub struct GxtbPeriodicCalculation {
    structure: Structure,
    sampling: PeriodicSampling,
    objective: Objective,
    accepted: Option<ScfResult>,
    image_seed: Option<Vec<super::exchange::bloch::Matrix>>,
}

impl GxtbPeriodicCalculation {
    pub(super) fn shared_system(&self, input: &Structure) -> Result<super::GxtbSystem> {
        super::GxtbSystem::from_shared_prepared(
            input,
            self.structure.clone(),
            self.objective.shared_preparation(),
        )
    }
    pub(crate) fn new(structure: Structure, sampling: PeriodicSampling) -> Result<Self> {
        if structure.periodic != mctc::io::PeriodicBoundary::Bulk || structure.num_unpaired != 0 {
            return Err(Error::InvalidInput(
                "sampled periodic g-xTB requires a restricted bulk structure".into(),
            ));
        }
        super::exchange::bloch::Mesh::new(sampling.mesh)?;
        if !sampling.interaction_tail.is_finite()
            || !(0.0..1.0).contains(&sampling.interaction_tail)
            || sampling.interaction_tail == 0.0
        {
            return Err(Error::InvalidInput(
                "invalid periodic interaction tail tolerance".into(),
            ));
        }
        let structure = structure.central_cell_canonicalized()?;
        let objective = Objective::with_bounded_interaction(
            &structure,
            sampling.mesh,
            sampling.interaction_tail,
        )?;
        Ok(Self {
            structure,
            sampling,
            objective,
            accepted: None,
            image_seed: None,
        })
    }

    /// Current geometry, in Bohr.
    pub fn structure(&self) -> &Structure {
        &self.structure
    }

    /// Sampling controls retained across geometry replacement.
    pub fn sampling(&self) -> PeriodicSampling {
        self.sampling
    }

    /// Drop only the accepted electronic state, retaining geometry preparation.
    pub fn reset_state(&mut self) {
        self.accepted = None;
        self.image_seed = None;
    }

    pub(super) fn image_density(&self) -> Result<&[super::exchange::bloch::Matrix]> {
        self.accepted
            .as_ref()
            .map(|state| state.density.as_slice())
            .ok_or_else(|| Error::InvalidInput("no accepted periodic image density".into()))
    }

    pub(super) fn start_image(
        &mut self,
        mut density: Vec<super::exchange::bloch::Matrix>,
    ) -> Result<()> {
        self.objective.normalize_image_density(&mut density)?;
        self.accepted = None;
        self.image_seed = Some(density);
        Ok(())
    }

    /// Transactionally prepare replacement geometry. A failed replacement
    /// preserves the previous geometry and state. The electronic state is reset
    /// because the new overlap metric generally differs.
    pub fn replace_structure(&mut self, structure: Structure) -> Result<()> {
        if structure.elements != self.structure.elements
            || structure.total_charge != self.structure.total_charge
            || structure.num_unpaired != self.structure.num_unpaired
        {
            return Err(Error::InvalidInput(
                "periodic replacement changes topology or populations".into(),
            ));
        }
        let replacement = Self::new(structure, self.sampling)?;
        *self = replacement;
        Ok(())
    }

    fn solve(&mut self, controls: &ScfControls, kt: f64) -> Result<EnergyResult> {
        // Failed trials do not replace the previous accepted state. Every call
        // rechecks the current physical objective and requested tolerances.
        let result = self.objective.solve_at_temperature(
            controls,
            self.image_seed.take().as_deref().or_else(|| self.accepted.as_ref().map(|s| s.density.as_slice())),
            kt,
        )?;
        Ok(self.accept(result))
    }

    fn accept(&mut self, result: ScfResult) -> EnergyResult {
        let pre_scf = self.objective.fixed_energy();
        let energy = EnergyResult {
            total: result.energy,
            pre_scf,
            electronic: result.energy - pre_scf,
            convergence: crate::xtb::ConvergenceReport {
                converged: true,
                iterations: result.iterations,
                trah_steps: 0,
                trah_accepted_steps: 0,
            },
            solvation: None,
        };
        self.accepted = Some(result);
        energy
    }

    /// Solve the coupled periodic electronic problem and return Hartree energy.
    pub fn energy(&mut self, controls: &ScfControls) -> Result<EnergyResult> {
        self.solve(controls, 0.0)
    }

    /// Variational electronic free energy at kT in Hartree.
    pub fn energy_at_temperature(
        &mut self,
        controls: &ScfControls,
        kt: f64,
    ) -> Result<EnergyResult> {
        self.solve(controls, kt)
    }

    /// Request the analytical fixed-cell nuclear Hessian.
    pub fn nuclear_hessian(&self, _controls: &ScfControls) -> Result<ndarray::Array2<f64>> {
        Err(Error::UnsupportedProperty(
            "analytical Hessian not available for sampled periodic g-xTB".into(),
        ))
    }

    /// Solve and evaluate analytic gradient and volume-normalized stress.
    pub fn gradient(&mut self, controls: &ScfControls) -> Result<GradientResult> {
        self.gradient_at_temperature(controls, 0.0)
    }

    /// Analytic derivative of electronic free energy at fixed kT in Hartree.
    pub fn gradient_at_temperature(
        &mut self,
        controls: &ScfControls,
        kt: f64,
    ) -> Result<GradientResult> {
        let energy = self.solve(controls, kt)?;
        self.gradient_result(energy)
    }

    fn gradient_result(&mut self, energy: EnergyResult) -> Result<GradientResult> {
        let response = self.accepted_response()?;
        let volume = self
            .structure
            .lattice
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("periodic cell missing".into()))?
            .vectors
            .determinant()
            .abs();
        if !volume.is_finite() || volume <= 0.0 {
            return Err(Error::InvalidInput("invalid periodic cell volume".into()));
        }
        Ok(GradientResult {
            energy,
            gradient: response.gradient,
            stress: Some(&response.deformation_derivative / volume),
            deformation_derivative: Some(response.deformation_derivative),
        })
    }

    pub(super) fn accepted_response(&mut self) -> Result<super::exchange::bloch::Response> {
        let state = self.accepted.as_ref().ok_or_else(|| Error::InvalidInput("missing accepted periodic density".into()))?;
        self.objective.response(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};
    #[test]
    fn periodic_session_rejects_unsupported_geometry_and_sampling() {
        let molecule = Structure::new(
            vec![Element::Hydrogen; 2],
            vec![Point3::origin(), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let sampling = PeriodicSampling {
            mesh: [3, 1, 1],
            interaction_tail: 1e-10,
        };
        assert!(GxtbPeriodicCalculation::new(molecule.clone(), sampling).is_err());
        let bulk = molecule.with_lattice(
            Lattice::new(Matrix3::identity() * 7.0),
            PeriodicBoundary::Bulk,
        );
        let mut spin = bulk.clone();
        spin.num_unpaired = 2;
        assert!(GxtbPeriodicCalculation::new(spin, sampling).is_err());
        for mesh in [[0, 1, 1], [usize::MAX, 2, 1]] {
            assert!(GxtbPeriodicCalculation::new(
                bulk.clone(),
                PeriodicSampling { mesh, ..sampling }
            )
            .is_err());
        }
        for interaction_tail in [0.0, -1.0, 1.0, f64::NAN, f64::INFINITY] {
            assert!(GxtbPeriodicCalculation::new(
                bulk.clone(),
                PeriodicSampling {
                    interaction_tail,
                    ..sampling
                }
            )
            .is_err());
        }
    }
    #[test]
    fn periodic_thermal_free_energy_force_and_cold_restart() {
        let structure = Structure::new(
            vec![Element::Hydrogen; 2],
            vec![Point3::origin(), Point3::new(2.5, 0.2, 0.1)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 7.0),
            PeriodicBoundary::Bulk,
        );
        let sampling = PeriodicSampling {
            mesh: [3, 1, 1],
            interaction_tail: 1e-10,
        };
        let controls = ScfControls {
            max_iterations: 150,
            energy_tolerance: 1e-10,
            residual_tolerance: 1e-8,
            history: 6,
        };
        let kt = 0.02;
        let mut calculation =
            super::GxtbPeriodicCalculation::new(structure.clone(), sampling).unwrap();
        let result = calculation.gradient_at_temperature(&controls, kt).unwrap();
        let state = calculation.accepted.as_ref().unwrap();
        assert!(state.entropy > 1e-4);
        assert!((result.energy.total - (state.internal_energy - kt * state.entropy)).abs() < 1e-12);
        assert!(result.gradient[[1, 0]].abs() > 1.0e-5);
        assert!(result
            .gradient
            .sum_axis(ndarray::Axis(0))
            .iter()
            .all(|v| v.abs() < 1.0e-10));
        let sigma = result.deformation_derivative.as_ref().unwrap();
        assert!(sigma.iter().all(|v| v.is_finite()));
        assert!((sigma - &sigma.t()).iter().all(|v| v.abs() < 1.0e-13));
        let mut ordinary = crate::xtb::Gxtb::default()
            .with_periodic_sampling(sampling)
            .prepare(structure.clone())
            .unwrap();
        let options = crate::xtb::ScfOptions {
            max_iter: controls.max_iterations,
            energy_tolerance: controls.energy_tolerance,
            density_tolerance: controls.residual_tolerance,
            electronic_temperature: crate::xtb::ElectronicTemperature::Explicit(kt),
            temperature_anneal: None,
            ..Default::default()
        };
        let dispatched = ordinary.gradient(&options).unwrap();
        let seed = ordinary.image_restart().unwrap();
        let mut moved = structure.clone();
        moved.positions[1].x += 0.03;
        let mut warm = crate::xtb::Gxtb::default()
            .with_periodic_sampling(sampling)
            .prepare(moved.clone())
            .unwrap();
        warm.start_image(seed, None).unwrap();
        let restarted = warm.energy(&options).unwrap();
        let mut cold = crate::xtb::Gxtb::default()
            .with_periodic_sampling(sampling)
            .prepare(moved)
            .unwrap();
        assert!(
            (restarted.total - cold.energy(&options).unwrap().total).abs()
                < controls.energy_tolerance
        );
        assert!((dispatched.energy.total - result.energy.total).abs() < 1e-10);
        assert!(dispatched
            .gradient
            .iter()
            .zip(&result.gradient)
            .all(|(a, b)| (a - b).abs() < 1e-8));
        assert!(calculation
            .energy_at_temperature(&controls, f64::NAN)
            .is_err());
        assert!(calculation.energy_at_temperature(&controls, -kt).is_err());
        let cold = calculation.energy(&controls).unwrap().total;
        assert!(result.energy.total < cold);
        let error = calculation.nuclear_hessian(&controls).unwrap_err();
        assert!(error
            .to_string()
            .contains("analytical Hessian not available for sampled periodic g-xTB"));
        let fresh = super::GxtbPeriodicCalculation::new(structure, sampling)
            .unwrap()
            .energy(&controls)
            .unwrap()
            .total;
        assert!((cold - fresh).abs() < 1e-9);
    }
    #[test]
    #[ignore = "sampled periodic optimizer acceptance"]
    fn cscl_sampled_optimization_uses_smooth_functional() {
        let structure = Structure::new(
            vec![
                Element::from_atomic_number(55).unwrap(),
                Element::from_atomic_number(17).unwrap(),
            ],
            vec![Point3::origin(), Point3::new(4.03, 4.0, 4.0)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 8.0),
            PeriodicBoundary::Bulk,
        );
        let mut calculation = crate::xtb::gxtb::Gxtb::default()
            .with_periodic_sampling(PeriodicSampling {
                mesh: [3; 3],
                interaction_tail: 1e-12,
            })
            .prepare(structure)
            .unwrap();
        let mut settings = crate::xtb::optimization::OptimizationSettings::default();
        settings.optimize_cell = false;
        settings.max_cycles = 30;
        settings.force_max_tolerance = 1e-5;
        settings.force_rms_tolerance = 1e-5;
        settings.accuracy.electronic_temperature = crate::xtb::ElectronicTemperature::Explicit(0.0);
        settings.accuracy.temperature_anneal = None;
        settings.accuracy.energy_tolerance = 1e-9;
        settings.accuracy.density_tolerance = 1e-8;
        let result = calculation.optimize(&settings).unwrap();
        println!(
            "CSCL_SAMPLED_OPT cycles={} evaluations={} force_max={:e}",
            result.cycles, result.evaluations, result.metrics.force_max
        );
        assert!(result.converged);
        assert!(result.metrics.force_max < 1e-5);
    }
    #[test]
    #[ignore = "periodic force/stress mesh convergence characterization"]
    fn cscl_force_stress_sampling_convergence() {
        let controls = ScfControls {
            max_iterations: 100,
            energy_tolerance: 1e-10,
            residual_tolerance: 1e-8,
            history: 6,
        };
        let structure = Structure::new(
            vec![
                Element::from_atomic_number(55).unwrap(),
                Element::from_atomic_number(17).unwrap(),
            ],
            vec![Point3::origin(), Point3::new(4.03, 4.0, 4.0)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 8.0),
            PeriodicBoundary::Bulk,
        );
        let mut last: Option<(f64, f64, f64)> = None;
        for mesh in [8, 10, 12, 14] {
            let mut calculation = crate::xtb::gxtb::Gxtb::default()
                .prepare_periodic(
                    structure.clone(),
                    PeriodicSampling {
                        mesh: [mesh; 3],
                        interaction_tail: 1e-12,
                    },
                )
                .unwrap();
            let result = calculation.gradient(&controls).unwrap();
            let row = (
                result.energy.total,
                result.gradient[[1, 0]],
                result.deformation_derivative.as_ref().unwrap()[[0, 0]],
            );
            println!(
                "CSCL_FORCE_MESH mesh={mesh} energy={:.12} gradient={:e} strain_xx={:e} delta={:?}",
                row.0,
                row.1,
                row.2,
                last.map(|p| (row.0 - p.0, row.1 - p.1, row.2 - p.2))
            );
            last = Some(row);
        }
    }
    #[test]
    #[ignore = "periodic E(V) and timing characterization; no reference-accuracy claim"]
    fn cscl_periodic_volume_and_timing() {
        let controls = ScfControls {
            max_iterations: 100,
            energy_tolerance: 1e-9,
            residual_tolerance: 1e-8,
            history: 6,
        };
        for a in [7.5, 8.0, 8.5, 9.0] {
            let structure = Structure::new(
                vec![
                    Element::from_atomic_number(55).unwrap(),
                    Element::from_atomic_number(17).unwrap(),
                ],
                vec![Point3::origin(), Point3::new(a / 2.0, a / 2.0, a / 2.0)],
            )
            .unwrap()
            .with_lattice(
                Lattice::new(Matrix3::identity() * a),
                PeriodicBoundary::Bulk,
            );
            let started = std::time::Instant::now();
            let mut calculation = crate::xtb::gxtb::Gxtb::default()
                .prepare_periodic(
                    structure,
                    PeriodicSampling {
                        mesh: [10; 3],
                        interaction_tail: 1e-12,
                    },
                )
                .unwrap();
            let preparation = started.elapsed();
            let started = std::time::Instant::now();
            let result = calculation.gradient(&controls).unwrap();
            let cold = started.elapsed();
            let started = std::time::Instant::now();
            let warm = calculation.gradient(&controls).unwrap();
            let warm_time = started.elapsed();
            assert!((result.energy.total - warm.energy.total).abs() < 1e-8);
            println!("CSCL_VOLUME a_bohr={a} energy={:.12} strain_trace={:e} prepare_ms={} cold_gradient_ms={} warm_gradient_ms={} cycles={}",
                result.energy.total,result.deformation_derivative.as_ref().unwrap().diag().sum(),preparation.as_secs_f64()*1000.0,cold.as_secs_f64()*1000.0,warm_time.as_secs_f64()*1000.0,result.energy.convergence.iterations);
        }
    }
    #[test]
    #[ignore = "CsCl equilibrium refinement and mesh acceptance"]
    fn cscl_periodic_equilibrium_refinement() {
        let controls = ScfControls {
            max_iterations: 150,
            energy_tolerance: 1e-10,
            residual_tolerance: 1e-8,
            history: 6,
        };
        for (a, mesh) in [(8.44, 10), (8.46, 10), (8.48, 10), (8.46, 12), (8.46, 14)] {
            let structure = Structure::new(
                vec![
                    Element::from_atomic_number(55).unwrap(),
                    Element::from_atomic_number(17).unwrap(),
                ],
                vec![Point3::origin(), Point3::new(a / 2.0, a / 2.0, a / 2.0)],
            )
            .unwrap()
            .with_lattice(
                Lattice::new(Matrix3::identity() * a),
                PeriodicBoundary::Bulk,
            );
            let mut calculation = GxtbPeriodicCalculation::new(
                structure,
                PeriodicSampling {
                    mesh: [mesh; 3],
                    interaction_tail: 1e-12,
                },
            )
            .unwrap();
            let result = calculation.gradient(&controls).unwrap();
            println!(
                "CSCL_EQUILIBRIUM a_bohr={a} mesh={mesh} energy={:.12} strain_trace={:e}",
                result.energy.total,
                result.deformation_derivative.as_ref().unwrap().diag().sum()
            );
        }
    }
    #[test]
    fn periodic_session_energy_force_reset_and_transactional_geometry() {
        let structure = Structure::new(
            vec![Element::Hydrogen; 2],
            vec![Point3::origin(), Point3::new(1.4, 0.2, 0.1)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 9.0),
            PeriodicBoundary::Bulk,
        );
        let controls = ScfControls {
            max_iterations: 100,
            energy_tolerance: 1e-9,
            residual_tolerance: 1e-8,
            history: 6,
        };
        let mut calculation = crate::xtb::gxtb::Gxtb::default()
            .prepare_periodic(
                structure.clone(),
                PeriodicSampling {
                    mesh: [3, 1, 1],
                    interaction_tail: 1e-10,
                },
            )
            .unwrap();
        let first = calculation.energy(&controls).unwrap();
        let forces = calculation.gradient(&controls).unwrap();
        assert!((first.total - forces.energy.total).abs() < 1e-9);
        let repeated = calculation.energy(&controls).unwrap();
        assert!(repeated.convergence.iterations <= 2);
        calculation.reset_state();
        assert!((calculation.energy(&controls).unwrap().total - first.total).abs() < 1e-9);
        let mut invalid = structure.clone();
        invalid.lattice.as_mut().unwrap().vectors.fill(0.0);
        assert!(calculation.replace_structure(invalid).is_err());
        assert!((calculation.energy(&controls).unwrap().total - first.total).abs() < 1e-9);
        let mut changed = structure.clone();
        changed.positions[1].x += 0.01;
        calculation.replace_structure(changed).unwrap();
        assert!((calculation.energy(&controls).unwrap().total - first.total).abs() > 1e-6);
        calculation.replace_structure(structure).unwrap();
        assert!((calculation.energy(&controls).unwrap().total - first.total).abs() < 1e-9);
        let mut ordinary = crate::xtb::gxtb::Gxtb::default()
            .with_periodic_sampling(calculation.sampling())
            .prepare(calculation.structure().clone())
            .unwrap();
        let options = crate::xtb::ScfOptions {
            energy_tolerance: 1e-9,
            density_tolerance: 1e-8,
            electronic_temperature: crate::xtb::ElectronicTemperature::Explicit(0.0),
            temperature_anneal: None,
            ..Default::default()
        };
        let e = ordinary.energy(&options).unwrap();
        assert!((e.total - first.total).abs() < 1e-9);
        let g = ordinary.gradient(&options).unwrap();
        assert!((g.energy.total - first.total).abs() < 1e-9);
        assert!(ordinary.state().is_err());
        assert!(ordinary.overlap().is_err());
        ordinary.reset_state();
        assert!((ordinary.energy(&options).unwrap().total - first.total).abs() < 1e-9);
        let mut invalid = ordinary.structure().clone();
        invalid.lattice.as_mut().unwrap().vectors.fill(0.0);
        assert!(ordinary
            .replace_structure(invalid, crate::xtb::StateReuse::Reset)
            .is_err());
        assert!((ordinary.energy(&options).unwrap().total - first.total).abs() < 1e-9);
        let mut changed = ordinary.structure().clone();
        changed.positions[1].x += 0.01;
        ordinary
            .replace_structure(changed, crate::xtb::StateReuse::Reset)
            .unwrap();
        assert!((ordinary.energy(&options).unwrap().total - first.total).abs() > 1e-6);
    }
}
