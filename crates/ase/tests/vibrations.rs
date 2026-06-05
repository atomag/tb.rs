use ase::{
    Atoms, Calculation, Calculator, FixAtoms, FrequencyPolarizability, Infrared, LineShape, Method,
    MolecularPolarizability, PlaczekRaman, PolarizabilityMethod, PolarizabilityRequest,
    PropertyCapabilities, PropertyRequest, PropertyResult, Raman, Spectrum, TbCalculator,
    TransitionResponse, TransitionResponseMethod, TransitionResponseRequest, Vibrations,
    VibrationsData,
};
use mctc::env::Real;
use nalgebra::Vector3;
use ndarray::{Array1, Array2};

const AMU_TO_ME: Real = 1822.888_486_192;
const INV_CM_TO_HARTREE: Real = 4.556_335_252_912e-6;

#[derive(Debug, Clone)]
struct CartesianSpring {
    spring: [Real; 3],
    charge: Real,
    calls: usize,
}

impl Calculator for CartesianSpring {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        self.calls += 1;
        let mut energy = 0.0;
        let mut forces = Array2::<Real>::zeros((atoms.len(), 3));
        let mut dipole = Vector3::zeros();
        for (iat, position) in atoms.positions().iter().enumerate() {
            energy += 0.5
                * (self.spring[0] * position.x * position.x
                    + self.spring[1] * position.y * position.y
                    + self.spring[2] * position.z * position.z);
            forces[[iat, 0]] = -self.spring[0] * position.x;
            forces[[iat, 1]] = -self.spring[1] * position.y;
            forces[[iat, 2]] = -self.spring[2] * position.z;
            dipole += self.charge * position.coords;
        }

        Ok(Calculation {
            energy,
            energies: Array1::zeros(atoms.len()),
            classical_energy: energy,
            scf_energy: 0.0,
            gradient: properties
                .iter()
                .any(|property| *property == "gradient")
                .then(|| forces.mapv(|value| -value)),
            forces: properties
                .iter()
                .any(|property| *property == "forces")
                .then_some(forces),
            stress: None,
            dipole: properties
                .iter()
                .any(|property| *property == "dipole")
                .then_some(dipole),
            converged: true,
            iterations: 1,
        })
    }
}

#[derive(Debug, Clone)]
struct PolarizableSpring {
    spring: [Real; 3],
    slopes: [[[Real; 3]; 3]; 3],
    force_calls: usize,
    polarizability_calls: usize,
}

impl Calculator for PolarizableSpring {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        self.force_calls += 1;
        let position = atoms.positions()[0];
        let energy = 0.5
            * (self.spring[0] * position.x * position.x
                + self.spring[1] * position.y * position.y
                + self.spring[2] * position.z * position.z);
        let mut forces = Array2::<Real>::zeros((atoms.len(), 3));
        forces[[0, 0]] = -self.spring[0] * position.x;
        forces[[0, 1]] = -self.spring[1] * position.y;
        forces[[0, 2]] = -self.spring[2] * position.z;

        Ok(Calculation {
            energy,
            energies: Array1::zeros(atoms.len()),
            classical_energy: energy,
            scf_energy: 0.0,
            gradient: None,
            forces: properties
                .iter()
                .any(|property| *property == "forces")
                .then_some(forces),
            stress: None,
            dipole: None,
            converged: true,
            iterations: 1,
        })
    }

    fn property_capabilities(&self) -> PropertyCapabilities {
        PropertyCapabilities {
            finite_field_molecular_polarizability: true,
            ..PropertyCapabilities::default()
        }
    }

    fn compute_property(
        &mut self,
        atoms: &Atoms,
        request: PropertyRequest,
    ) -> ase::Result<PropertyResult> {
        match request {
            PropertyRequest::MolecularPolarizability(PolarizabilityRequest {
                method: PolarizabilityMethod::FiniteFieldDipole { field_au },
            }) => {
                self.polarizability_calls += 1;
                let position = atoms.positions()[0];
                let coords = [position.x, position.y, position.z];
                let mut tensor = [[0.0; 3]; 3];
                for axis in 0..3 {
                    for i in 0..3 {
                        for j in 0..3 {
                            tensor[i][j] += self.slopes[axis][i][j] * coords[axis];
                        }
                    }
                }
                Ok(PropertyResult::MolecularPolarizability(
                    MolecularPolarizability::from_tensor(tensor, field_au),
                ))
            }
            other => Err(ase::Error::MissingProperty(format!("{other:?}"))),
        }
    }
}

#[derive(Debug, Clone)]
struct TransitionResponseSpring {
    spring: [Real; 3],
    frequencies_ev: Vec<Real>,
    slopes: Vec<[[[Real; 3]; 3]; 3]>,
    force_calls: usize,
    response_calls: usize,
}

impl Calculator for TransitionResponseSpring {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        self.force_calls += 1;
        let position = atoms.positions()[0];
        let energy = 0.5
            * (self.spring[0] * position.x * position.x
                + self.spring[1] * position.y * position.y
                + self.spring[2] * position.z * position.z);
        let mut forces = Array2::<Real>::zeros((atoms.len(), 3));
        forces[[0, 0]] = -self.spring[0] * position.x;
        forces[[0, 1]] = -self.spring[1] * position.y;
        forces[[0, 2]] = -self.spring[2] * position.z;

        Ok(Calculation {
            energy,
            energies: Array1::zeros(atoms.len()),
            classical_energy: energy,
            scf_energy: 0.0,
            gradient: None,
            forces: properties
                .iter()
                .any(|property| *property == "forces")
                .then_some(forces),
            stress: None,
            dipole: None,
            converged: true,
            iterations: 1,
        })
    }

    fn property_capabilities(&self) -> PropertyCapabilities {
        PropertyCapabilities {
            transition_response: true,
            ..PropertyCapabilities::default()
        }
    }

    fn compute_property(
        &mut self,
        atoms: &Atoms,
        request: PropertyRequest,
    ) -> ase::Result<PropertyResult> {
        match request {
            PropertyRequest::TransitionResponse(request) => {
                if request.frequencies_ev != self.frequencies_ev
                    || request.frequencies_ev.len() != self.slopes.len()
                {
                    return Err(ase::Error::InvalidInput(
                        "mock response frequencies do not match slopes".to_string(),
                    ));
                }
                self.response_calls += 1;
                let position = atoms.positions()[0];
                let coords = [position.x, position.y, position.z];
                let tensors_au = request
                    .frequencies_ev
                    .iter()
                    .enumerate()
                    .map(|(frequency_index, &frequency_ev)| {
                        let mut tensor = [[0.0; 3]; 3];
                        for axis in 0..3 {
                            for i in 0..3 {
                                for j in 0..3 {
                                    tensor[i][j] +=
                                        self.slopes[frequency_index][axis][i][j] * coords[axis];
                                }
                            }
                        }
                        FrequencyPolarizability::from_tensor(frequency_ev, tensor)
                    })
                    .collect();
                Ok(PropertyResult::TransitionResponse(TransitionResponse {
                    method: request.method,
                    frequencies_ev: request.frequencies_ev,
                    tensors_au,
                    nstates: request.nstates,
                }))
            }
            other => Err(ase::Error::MissingProperty(format!("{other:?}"))),
        }
    }
}

fn one_hydrogen() -> ase::Result<Atoms> {
    Atoms::from_symbols_positions_bohr(&["H"], &[[0.0, 0.0, 0.0]])
}

fn h2_atoms() -> ase::Result<Atoms> {
    Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
}

#[test]
fn vibrations_diagonalize_force_constant_hessian_in_atomic_units() -> ase::Result<()> {
    let atoms = one_hydrogen()?;
    let mut calc = CartesianSpring {
        spring: [0.03, 0.05, 0.07],
        charge: 0.0,
        calls: 0,
    };

    let data = Vibrations::new(&atoms)
        .with_delta_bohr(1.0e-3)
        .calculate(&atoms, &mut calc)?;
    let energies = data.energies_hartree();

    let expected = [0.03, 0.05, 0.07].map(|spring| (spring / (1.008 * AMU_TO_ME)).sqrt());
    for (actual, expected) in energies.iter().zip(expected.iter()) {
        assert!(!actual.is_imaginary());
        assert!((actual.real - expected).abs() < 1.0e-10);
    }
    assert!(
        (data.zero_point_energy_hartree() - 0.5 * expected.iter().sum::<Real>()).abs() < 1.0e-12
    );
    assert_eq!(data.modes(false).shape(), &[3, 1, 3]);
    Ok(())
}

#[test]
fn vibrations_default_indices_skip_fully_fixed_atoms() -> ase::Result<()> {
    let mut atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]])?;
    atoms.set_constraint(FixAtoms::indices([0]))?;
    let mut calc = CartesianSpring {
        spring: [0.02, 0.02, 0.02],
        charge: 0.0,
        calls: 0,
    };

    let data = Vibrations::new(&atoms).calculate(&atoms, &mut calc)?;

    assert_eq!(data.indices(), &[1]);
    assert_eq!(data.hessian_2d().shape(), &[3, 3]);
    Ok(())
}

#[test]
fn vibrations_data_reports_imaginary_modes_for_negative_curvature() -> ase::Result<()> {
    let atoms = one_hydrogen()?;
    let hessian = Array2::from_diag(&Array1::from_vec(vec![-0.01, 0.04, 0.09]));
    let data = VibrationsData::from_hessian_2d(atoms, hessian, vec![0])?;
    let energies = data.energies_hartree();

    assert!(energies[0].is_imaginary());
    assert!(energies[0].imaginary > 0.0);
    assert!(!energies[1].is_imaginary());
    Ok(())
}

#[test]
fn infrared_uses_dipole_derivatives_and_direction_masks() -> ase::Result<()> {
    let atoms = one_hydrogen()?;
    let mut calc = CartesianSpring {
        spring: [0.04, 0.04, 0.04],
        charge: 1.5,
        calls: 0,
    };

    let ir = Infrared::new(&atoms)
        .with_delta_bohr(1.0e-3)
        .with_directions([false, false, true])
        .calculate(&atoms, &mut calc)?;
    let intensities = ir.intensities_au();

    assert!(intensities[0].abs() < 1.0e-12);
    assert!(intensities[1].abs() < 1.0e-12);
    assert!(intensities[2] > 0.0);
    Ok(())
}

#[test]
fn infrared_samples_forces_and_dipole_in_one_call_per_structure() -> ase::Result<()> {
    let atoms = one_hydrogen()?;
    let mut calc = CartesianSpring {
        spring: [0.04, 0.04, 0.04],
        charge: 1.0,
        calls: 0,
    };

    let _ir = Infrared::new(&atoms)
        .with_delta_bohr(1.0e-3)
        .calculate(&atoms, &mut calc)?;

    assert_eq!(calc.calls, 7);
    Ok(())
}

#[test]
fn raman_projects_static_polarizability_derivatives_to_modes() -> ase::Result<()> {
    let atoms = one_hydrogen()?;
    let mut slopes = [[[0.0; 3]; 3]; 3];
    slopes[0][0][0] = 2.0;
    slopes[0][1][1] = 1.0;
    slopes[0][2][2] = 0.5;
    let mut calc = PolarizableSpring {
        spring: [0.03, 0.05, 0.07],
        slopes,
        force_calls: 0,
        polarizability_calls: 0,
    };

    let data = Raman::new(&atoms)
        .with_delta_bohr(1.0e-3)
        .calculate(&atoms, &mut calc)?;

    let mass_weight = (1.008 * AMU_TO_ME).sqrt().recip();
    let mode_tensors = data.mode_polarizability_derivatives();
    assert!((mode_tensors[[0, 0, 0]] - 2.0 * mass_weight).abs() < 1.0e-10);
    assert!((mode_tensors[[0, 1, 1]] - mass_weight).abs() < 1.0e-10);
    assert!((mode_tensors[[0, 2, 2]] - 0.5 * mass_weight).abs() < 1.0e-10);
    assert!(mode_tensors
        .slice(ndarray::s![1.., .., ..])
        .iter()
        .all(|value| value.abs() < 1.0e-12));

    let invariants = data.invariants();
    let expected_alpha2 = 3.5_f64.powi(2) * mass_weight.powi(2) / 9.0;
    let expected_gamma2 = 1.75 * mass_weight.powi(2);
    assert!((invariants[0].alpha2 - expected_alpha2).abs() < 1.0e-12);
    assert!((invariants[0].gamma2 - expected_gamma2).abs() < 1.0e-12);
    assert!(invariants[0].delta2.abs() < 1.0e-12);
    let conversion = 0.529_177_210_92_f64.powi(4) * AMU_TO_ME;
    assert!(
        (data.activities()[0] - (45.0 * expected_alpha2 + 7.0 * expected_gamma2) * conversion)
            .abs()
            < 1.0e-12
    );
    assert!(data.activities()[1].abs() < 1.0e-12);
    assert!(data.activities()[2].abs() < 1.0e-12);
    assert_eq!(calc.force_calls, 6);
    assert_eq!(calc.polarizability_calls, 6);
    Ok(())
}

#[test]
fn raman_runs_static_finite_field_response_with_tb_calculator() -> ase::Result<()> {
    let atoms = h2_atoms()?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;

    let data = Raman::new(&atoms)
        .with_indices([0])
        .with_delta_bohr(2.0e-3)
        .with_polarizability_field_au(2.0e-4)
        .calculate(&atoms, &mut calc)?;

    assert_eq!(data.vibrations().indices(), &[0]);
    assert_eq!(data.mode_polarizability_derivatives().shape(), &[3, 3, 3]);
    assert_eq!(data.activities().len(), 3);
    assert!(data.activities().iter().all(|value| value.is_finite()));
    assert!(data.activities().iter().any(|value| *value > 0.0));
    Ok(())
}

#[test]
fn placzek_raman_projects_frequency_dependent_response_derivatives() -> ase::Result<()> {
    let atoms = one_hydrogen()?;
    let mut slopes0 = [[[0.0; 3]; 3]; 3];
    slopes0[0][0][0] = 2.0;
    slopes0[0][1][1] = 1.0;
    slopes0[0][2][2] = 0.5;
    let mut slopes1 = [[[0.0; 3]; 3]; 3];
    slopes1[0][0][0] = 4.0;
    slopes1[0][1][1] = 2.0;
    slopes1[0][2][2] = 1.0;
    let mut calc = TransitionResponseSpring {
        spring: [0.03, 0.05, 0.07],
        frequencies_ev: vec![0.0, 1.0],
        slopes: vec![slopes0, slopes1],
        force_calls: 0,
        response_calls: 0,
    };

    let data = PlaczekRaman::new(&atoms)
        .with_delta_bohr(1.0e-3)
        .with_response_request(TransitionResponseRequest {
            method: TransitionResponseMethod::StdaXtbSos,
            frequencies_ev: vec![0.0, 1.0],
            nstates: 4,
        })
        .calculate(&atoms, &mut calc)?;

    let mass_weight = (1.008 * AMU_TO_ME).sqrt().recip();
    assert_eq!(data.frequencies_ev(), &[0.0, 1.0]);
    assert_eq!(
        data.mode_polarizability_derivatives().shape(),
        &[2, 3, 3, 3]
    );
    let mode_tensors = data.mode_polarizability_derivatives();
    assert!((mode_tensors[[0, 0, 0, 0]] - 2.0 * mass_weight).abs() < 1.0e-10);
    assert!((mode_tensors[[0, 0, 1, 1]] - mass_weight).abs() < 1.0e-10);
    assert!((mode_tensors[[0, 0, 2, 2]] - 0.5 * mass_weight).abs() < 1.0e-10);
    assert!((mode_tensors[[1, 0, 0, 0]] - 4.0 * mass_weight).abs() < 1.0e-10);
    assert!((mode_tensors[[1, 0, 1, 1]] - 2.0 * mass_weight).abs() < 1.0e-10);
    assert!((mode_tensors[[1, 0, 2, 2]] - mass_weight).abs() < 1.0e-10);

    let activities = data.activities_by_frequency();
    assert_eq!(activities.len(), 2);
    assert_eq!(activities[0].len(), 3);
    assert!((activities[1][0] - 4.0 * activities[0][0]).abs() < 1.0e-12);
    assert!(activities[0][1].abs() < 1.0e-12);
    assert!(activities[0][2].abs() < 1.0e-12);
    assert_eq!(calc.force_calls, 6);
    assert_eq!(calc.response_calls, 6);
    Ok(())
}

#[test]
fn placzek_raman_runs_sos_response_with_tb_calculator() -> ase::Result<()> {
    let atoms = h2_atoms()?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;

    let data = PlaczekRaman::new(&atoms)
        .with_indices([0])
        .with_delta_bohr(2.0e-3)
        .with_response_method(TransitionResponseMethod::StdaXtbSos)
        .with_nstates(3)
        .with_frequencies_ev([0.0, 0.5])
        .calculate(&atoms, &mut calc)?;

    assert_eq!(data.vibrations().indices(), &[0]);
    assert_eq!(data.frequencies_ev(), &[0.0, 0.5]);
    assert_eq!(
        data.mode_polarizability_derivatives().shape(),
        &[2, 3, 3, 3]
    );
    assert_eq!(data.activities_by_frequency().len(), 2);
    assert!(data
        .activities_by_frequency()
        .iter()
        .flatten()
        .all(|value| value.is_finite()));
    Ok(())
}

#[test]
fn spectrum_folding_matches_ase_gaussian_center_value() {
    let folded = Spectrum::fold(
        &[1000.0],
        &[2.0],
        1000.0,
        1000.0,
        Some(1),
        10.0,
        LineShape::Gaussian,
        false,
    )
    .unwrap();

    assert_eq!(folded.x_cm_inv, vec![1000.0]);
    assert!((folded.y[0] - 2.0).abs() < 1.0e-12);
}

#[test]
fn vibrational_energy_converts_to_wavenumber() {
    let energy = ase::VibrationalEnergy::real(500.0 * INV_CM_TO_HARTREE);
    assert!((energy.frequency_cm_inv().real - 500.0).abs() < 1.0e-8);
}
