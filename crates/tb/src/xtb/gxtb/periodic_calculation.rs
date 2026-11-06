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
            self.accepted.as_ref().map(|s| s.density.as_slice()),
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

    /// Numerical Cartesian Hessian at fixed lattice and zero electronic temperature.
    ///
    /// Returns the raw atom-major xyz matrix in Hartree/Bohr². The positive finite
    /// step is in Bohr. Sampling, geometry, objective caches and accepted state
    /// remain unchanged, including on error.
    pub fn nuclear_hessian(
        &self,
        controls: &ScfControls,
        step: f64,
    ) -> Result<ndarray::Array2<f64>> {
        self.nuclear_hessian_at_temperature(controls, 0.0, step)
    }

    /// Numerical fixed-cell Hessian of free energy at the specified kT in Hartree.
    ///
    /// All displacements start from the same privately converged sampled density.
    /// Its normalization is transferred to each new overlap metric before SCF.
    pub fn nuclear_hessian_at_temperature(
        &self,
        controls: &ScfControls,
        kt: f64,
        step: f64,
    ) -> Result<ndarray::Array2<f64>> {
        crate::xtb::hessian::validate_step(&self.structure, step)?;
        let mut reference = Self::new(self.structure.clone(), self.sampling)?;
        let state = reference.objective.solve_at_temperature(
            controls,
            self.accepted.as_ref().map(|state| state.density.as_slice()),
            kt,
        )?;
        let energy = reference.accept(state);
        crate::xtb::hessian::require_converged(&energy, "sampled reference")?;
        let density = &reference
            .accepted
            .as_ref()
            .expect("qualified sampled state")
            .density;
        let electrons = reference
            .objective
            .one_electron()
            .populations
            .project(density)?
            .shell_electrons
            .sum();
        crate::xtb::hessian::differentiate_gradients(&self.structure, step, |displaced| {
            let mut trial = Self::new(displaced.clone(), self.sampling)?;
            // The sampled solver checks Tr(P S) before accepting a restart. Keep
            // the common reference density's shape, Hermiticity and positivity,
            // scaling only its electron normalization in the displaced metric.
            let population = trial
                .objective
                .one_electron()
                .populations
                .project(density)?
                .shell_electrons
                .sum();
            let scale = if electrons == 0.0 && population == 0.0 {
                1.0
            } else if electrons.is_finite()
                && population.is_finite()
                && electrons > 0.0
                && population > 0.0
            {
                electrons / population
            } else {
                return Err(Error::Numerical(
                    "invalid sampled Hessian restart population".into(),
                ));
            };
            let restart = density
                .iter()
                .map(|matrix| matrix.mapv(|value| value * scale))
                .collect::<Vec<_>>();
            let state = trial
                .objective
                .solve_at_temperature(controls, Some(&restart), kt)?;
            let energy = trial.accept(state);
            trial.gradient_result(energy)
        })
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
        let response = self
            .objective
            .response(self.accepted.as_ref().expect("accepted state"))?;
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
    #[ignore = "additional periodic material coordinate/strain acceptance"]
    fn periodic_material_response_acceptance() {
        let controls = ScfControls {
            max_iterations: 250,
            energy_tolerance: 1e-10,
            residual_tolerance: 1e-8,
            history: 6,
        };
        for (name, elements, cell, fractional) in [
            (
                "NaCl",
                [11, 17],
                Matrix3::new(0.0, 5.3, 5.3, 5.3, 0.0, 5.3, 5.3, 5.3, 0.0),
                [0.5, 0.5, 0.5],
            ),
            (
                "MgO",
                [12, 8],
                Matrix3::new(0.0, 4.0, 4.0, 4.0, 0.0, 4.0, 4.0, 4.0, 0.0),
                [0.5, 0.5, 0.5],
            ),
            (
                "Si",
                [14, 14],
                Matrix3::new(0.0, 5.13, 5.13, 5.13, 0.0, 5.13, 5.13, 5.13, 0.0),
                [0.25, 0.25, 0.25],
            ),
        ] {
            let mut second = cell * nalgebra::Vector3::from(fractional);
            second.x += 0.03;
            let structure = Structure::new(
                elements
                    .into_iter()
                    .map(|z| Element::from_atomic_number(z).unwrap())
                    .collect(),
                vec![Point3::origin(), Point3::from(second)],
            )
            .unwrap()
            .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk);
            let sampling = PeriodicSampling {
                mesh: [3; 3],
                interaction_tail: 1e-12,
            };
            let kt = 0.001;
            let mut calculation =
                GxtbPeriodicCalculation::new(structure.clone(), sampling).unwrap();
            let result = calculation
                .gradient_at_temperature(&controls, kt)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let energy = |s: Structure| {
                GxtbPeriodicCalculation::new(s, sampling)
                    .unwrap()
                    .energy_at_temperature(&controls, kt)
                    .unwrap()
                    .total
            };
            let h = 1e-4;
            let mut plus = structure.clone();
            plus.positions[1].x += h;
            let mut minus = structure.clone();
            minus.positions[1].x -= h;
            let fd = (energy(plus) - energy(minus)) / (2.0 * h);
            println!(
                "MATERIAL_RESPONSE {name} coordinate_fd={fd:e} analytic={:e}",
                result.gradient[[1, 0]]
            );
            assert!(
                (fd - result.gradient[[1, 0]]).abs() < 1e-6,
                "{name} coordinate derivative"
            );
            let strain = |delta: f64| {
                let mut s = structure.clone();
                let mut f = Matrix3::identity();
                f[(0, 0)] += delta;
                for p in &mut s.positions {
                    *p = Point3::from(f * p.coords);
                }
                s.lattice.as_mut().unwrap().vectors = f * cell;
                energy(s)
            };
            let fd = (strain(h) - strain(-h)) / (2.0 * h);
            let analytic = result.deformation_derivative.as_ref().unwrap()[[0, 0]];
            println!("MATERIAL_RESPONSE {name} strain_fd={fd:e} analytic={analytic:e}");
            assert!((fd - analytic).abs() < 2e-6, "{name} strain derivative");
        }
    }
    #[test]
    #[ignore = "CsCl structural stability at the sampled equilibrium"]
    fn cscl_periodic_equilibrium_stability() {
        let a = 8.4623;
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
        let controls = ScfControls {
            max_iterations: 150,
            energy_tolerance: 1e-10,
            residual_tolerance: 1e-8,
            history: 6,
        };
        let sampling = PeriodicSampling {
            mesh: [12; 3],
            interaction_tail: 1e-12,
        };
        let mut center = GxtbPeriodicCalculation::new(structure.clone(), sampling).unwrap();
        let reference = center.gradient(&controls).unwrap();
        let evaluate = |s: Structure| {
            GxtbPeriodicCalculation::new(s, sampling)
                .unwrap()
                .gradient(&controls)
                .unwrap()
        };
        let h = 0.002;
        for mode in ["optical", "shear", "tetragonal"] {
            let displaced = |sign: f64| {
                let mut s = structure.clone();
                if mode == "optical" {
                    s.positions[1].x += sign * h;
                } else {
                    let mut f = Matrix3::identity();
                    if mode == "shear" {
                        f[(0, 1)] = sign * h / 2.0;
                        f[(1, 0)] = sign * h / 2.0;
                    } else {
                        f[(0, 0)] = (sign * h).exp();
                        f[(1, 1)] = (-sign * h).exp();
                    }
                    for p in &mut s.positions {
                        *p = Point3::from(f * p.coords);
                    }
                    s.lattice.as_mut().unwrap().vectors =
                        f * structure.lattice.as_ref().unwrap().vectors;
                }
                evaluate(s)
            };
            let plus = displaced(1.0);
            let minus = displaced(-1.0);
            let curvature =
                (plus.energy.total + minus.energy.total - 2.0 * reference.energy.total) / (h * h);
            println!("CSCL_STABILITY mode={mode} curvature={curvature:e} energy_plus={:.12} energy_minus={:.12}",plus.energy.total,minus.energy.total);
            assert!(
                curvature > 0.0,
                "sampled CsCl has unstable {mode} curvature {curvature:e}"
            );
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
        let h = 1e-4;
        let energy = |delta: f64| {
            let mut s = structure.clone();
            s.positions[1].x += delta;
            super::GxtbPeriodicCalculation::new(s, sampling)
                .unwrap()
                .energy_at_temperature(&controls, kt)
                .unwrap()
                .total
        };
        let fd = (energy(h) - energy(-h)) / (2.0 * h);
        assert!(
            (fd - result.gradient[[1, 0]]).abs() < 1e-6,
            "thermal force {fd:e} != {:e}",
            result.gradient[[1, 0]]
        );
        let strained_energy = |delta: f64| {
            let mut s = structure.clone();
            let mut deformation = Matrix3::identity();
            deformation[(0, 0)] += delta;
            for position in &mut s.positions {
                *position = Point3::from(deformation * position.coords);
            }
            s.lattice.as_mut().unwrap().vectors = deformation * s.lattice.as_ref().unwrap().vectors;
            super::GxtbPeriodicCalculation::new(s, sampling)
                .unwrap()
                .energy_at_temperature(&controls, kt)
                .unwrap()
                .total
        };
        let strain_fd = (strained_energy(h) - strained_energy(-h)) / (2.0 * h);
        assert!((strain_fd - result.deformation_derivative.as_ref().unwrap()[[0, 0]]).abs() < 1e-6);
        let temperature_step = 1e-5;
        let entropy = state.entropy;
        let temperature_fd = (calculation
            .energy_at_temperature(&controls, kt + temperature_step)
            .unwrap()
            .total
            - calculation
                .energy_at_temperature(&controls, kt - temperature_step)
                .unwrap()
                .total)
            / (2.0 * temperature_step);
        assert!((temperature_fd + entropy).abs() < 1e-6);
        let mut ordinary = crate::xtb::Gxtb::default()
            .with_periodic_sampling(sampling)
            .prepare(structure.clone())
            .unwrap();
        let options = crate::xtb::ScfOptions {
            max_iterations: controls.max_iterations,
            energy_threshold: controls.energy_tolerance,
            density_threshold: controls.residual_tolerance,
            electronic_temperature: crate::xtb::ElectronicTemperature::Explicit(kt),
            temperature_anneal: None,
            ..Default::default()
        };
        let dispatched = ordinary.gradient(&options).unwrap();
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
        settings.accuracy.energy_threshold = 1e-9;
        settings.accuracy.density_threshold = 1e-8;
        let result = calculation.optimize(&settings).unwrap();
        println!(
            "CSCL_SAMPLED_OPT cycles={} evaluations={} force_max={:e}",
            result.cycles, result.evaluations, result.metrics.force_max
        );
        assert!(result.converged);
        assert!(result.metrics.force_max < 1e-5);
    }
    #[test]
    #[ignore = "p-shell periodic analytic response acceptance"]
    fn periodic_water_analytic_response() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::origin(),
                Point3::new(1.8, 0.1, 0.0),
                Point3::new(-0.5, 1.7, 0.2),
            ],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(10.0, 0.3, 0.2, 0.0, 11.0, 0.4, 0.0, 0.0, 12.0)),
            PeriodicBoundary::Bulk,
        );
        let controls = ScfControls {
            max_iterations: 150,
            energy_tolerance: 1e-10,
            residual_tolerance: 1e-8,
            history: 6,
        };
        let sampling = PeriodicSampling {
            mesh: [2; 3],
            interaction_tail: 1e-12,
        };
        let mut calculation = crate::xtb::gxtb::Gxtb::default()
            .prepare_periodic(structure.clone(), sampling)
            .unwrap();
        let result = calculation.gradient(&controls).unwrap();
        let energy = |s: Structure| {
            crate::xtb::gxtb::Gxtb::default()
                .prepare_periodic(s, sampling)
                .unwrap()
                .energy(&controls)
                .unwrap()
                .total
        };
        let h = 2e-4;
        let mut plus = structure.clone();
        plus.positions[1].x += h;
        let mut minus = structure.clone();
        minus.positions[1].x -= h;
        let fd = (energy(plus) - energy(minus)) / (2.0 * h);
        println!(
            "WATER_BLOCH_RESPONSE coordinate_fd={fd:e} analytic={:e}",
            result.gradient[[1, 0]]
        );
        assert!((fd - result.gradient[[1, 0]]).abs() < 1e-6);
        let strained = |sign: f64| {
            let mut f = Matrix3::identity();
            f[(0, 1)] += sign * h;
            let mut s = structure.clone();
            s.lattice.as_mut().unwrap().vectors = f * structure.lattice.as_ref().unwrap().vectors;
            for p in &mut s.positions {
                *p = Point3::from(f * p.coords);
            }
            energy(s)
        };
        let fd = (strained(1.0) - strained(-1.0)) / (2.0 * h);
        println!(
            "WATER_BLOCH_RESPONSE shear_fd={fd:e} analytic={:e}",
            result.deformation_derivative.as_ref().unwrap()[[0, 1]]
        );
        assert!((fd - result.deformation_derivative.as_ref().unwrap()[[0, 1]]).abs() < 1e-6);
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
            energy_threshold: 1e-9,
            density_threshold: 1e-8,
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
