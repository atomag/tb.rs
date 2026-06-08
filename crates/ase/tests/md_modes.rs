use ase::{Atoms, Calculation, Calculator, FixAtoms, MolecularDynamics};
use mctc::env::Real;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::{Array1, Array2};

const FS_TO_AU: Real = 1.0 / 0.024_188_843_265_05;
const HARTREE_TO_EV: Real = 27.211_386_245_988;
const BOHR_TO_ANGSTROM: Real = 0.529_177_210_92;
const EV_PER_ANGSTROM3_TO_HA_PER_BOHR3: Real =
    BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM / HARTREE_TO_EV;

#[derive(Debug, Clone)]
struct TestCalculator {
    spring: Real,
    stress: Option<Array2<Real>>,
    total_calls: usize,
    energy_calls: usize,
    force_calls: usize,
}

impl TestCalculator {
    fn zero_force() -> Self {
        Self {
            spring: 0.0,
            stress: None,
            total_calls: 0,
            energy_calls: 0,
            force_calls: 0,
        }
    }

    fn with_stress(stress: Array2<Real>) -> Self {
        Self {
            spring: 0.0,
            stress: Some(stress),
            total_calls: 0,
            energy_calls: 0,
            force_calls: 0,
        }
    }
}

impl Calculator for TestCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> ase::Result<Calculation> {
        self.total_calls += 1;
        if properties.iter().any(|property| *property == "energy") {
            self.energy_calls += 1;
        }
        if properties
            .iter()
            .any(|property| *property == "forces" || *property == "gradient")
        {
            self.force_calls += 1;
        }
        let mut forces = Array2::<Real>::zeros((atoms.len(), 3));
        let mut energy = 0.0;
        for (iat, position) in atoms.positions().iter().enumerate() {
            energy += 0.5 * self.spring * position.coords.norm_squared();
            forces[[iat, 0]] = -self.spring * position.x;
            forces[[iat, 1]] = -self.spring * position.y;
            forces[[iat, 2]] = -self.spring * position.z;
        }
        Ok(Calculation {
            energy,
            energies: Array1::zeros(atoms.len()),
            classical_energy: energy,
            scf_energy: 0.0,
            gradient: properties
                .iter()
                .any(|property| *property == "forces" || *property == "gradient")
                .then(|| forces.mapv(|value| -value)),
            forces: properties
                .iter()
                .any(|property| *property == "forces")
                .then_some(forces),
            stress: properties
                .iter()
                .any(|property| *property == "stress")
                .then(|| self.stress.clone().unwrap_or_else(|| Array2::zeros((3, 3)))),
            dipole: None,
            converged: true,
            iterations: 1,
        })
    }
}

fn h2_atoms() -> ase::Result<Atoms> {
    Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
}

#[test]
fn velocity_verlet_uses_existing_velocities() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    atoms.set_velocities_bohr_per_au(&[[0.01, 0.0, 0.0], [0.0, 0.02, 0.0]])?;
    let initial = atoms.positions().clone();
    let mut calc = TestCalculator::zero_force();

    MolecularDynamics::velocity_verlet()
        .with_timestep_fs(0.5)
        .with_steps(1)
        .run(&mut atoms, &mut calc)?;

    assert!((atoms.positions()[0].x - initial[0].x - 0.01 * 0.5 * FS_TO_AU).abs() < 1.0e-12);
    assert!((atoms.positions()[1].y - initial[1].y - 0.02 * 0.5 * FS_TO_AU).abs() < 1.0e-12);
    assert!(atoms.kinetic_energy() > 0.0);
    Ok(())
}

#[test]
fn velocity_verlet_matches_harmonic_single_step() -> ase::Result<()> {
    let mut atoms = Atoms::from_symbols_positions_bohr(&["H"], &[[1.0, 0.0, 0.0]])?;
    atoms.set_velocities_bohr_per_au(&[[0.0, 0.0, 0.0]])?;
    let mass = atoms.masses_me()[0];
    let timestep_fs = 0.5;
    let dt = timestep_fs * FS_TO_AU;
    let spring = 1.0;
    let x0 = atoms.positions()[0].x;
    let v0 = atoms.velocities()[0].x;
    let a0 = -spring * x0 / mass;
    let expected_x = x0 + v0 * dt + 0.5 * a0 * dt * dt;
    let a1 = -spring * expected_x / mass;
    let expected_v = v0 + 0.5 * (a0 + a1) * dt;
    let mut calc = TestCalculator {
        spring,
        stress: None,
        total_calls: 0,
        energy_calls: 0,
        force_calls: 0,
    };

    MolecularDynamics::velocity_verlet()
        .with_timestep_fs(timestep_fs)
        .with_steps(1)
        .with_store_frames(false)
        .run(&mut atoms, &mut calc)?;

    assert!((atoms.positions()[0].x - expected_x).abs() < 1.0e-12);
    assert!((atoms.velocities()[0].x - expected_v).abs() < 1.0e-12);
    assert_eq!(calc.force_calls, 2);
    assert_eq!(calc.energy_calls, 1);
    Ok(())
}

#[test]
fn nvt_berendsen_scales_temperature_toward_target() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    atoms.set_velocities_bohr_per_au(&[[0.001, 0.0, 0.0], [-0.001, 0.0, 0.0]])?;
    let before = atoms.temperature_k();
    let mut calc = TestCalculator::zero_force();

    let result = MolecularDynamics::nvt_berendsen()
        .with_timestep_fs(1.0)
        .with_steps(1)
        .with_temperature_k(before * 100.0)
        .with_taut_fs(10.0)
        .with_fix_com(false)
        .run(&mut atoms, &mut calc)?;

    assert!(atoms.temperature_k() > before);
    assert!(result.final_temperature_k > before);
    Ok(())
}

#[test]
fn bussi_requires_nonzero_initial_kinetic_energy() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    let mut calc = TestCalculator::zero_force();

    let error = MolecularDynamics::bussi()
        .with_timestep_fs(0.5)
        .with_steps(1)
        .with_temperature_k(300.0)
        .with_taut_fs(50.0)
        .run(&mut atoms, &mut calc)
        .unwrap_err();

    assert!(error.to_string().contains("Initial kinetic energy is zero"));
    Ok(())
}

#[test]
fn bussi_is_seed_reproducible_and_changes_temperature() -> ase::Result<()> {
    let mut atoms_a = h2_atoms()?;
    let mut atoms_b = h2_atoms()?;
    atoms_a.set_velocities_bohr_per_au(&[[0.001, 0.0, 0.0], [-0.001, 0.0, 0.0]])?;
    atoms_b.set_velocities_bohr_per_au(&[[0.001, 0.0, 0.0], [-0.001, 0.0, 0.0]])?;
    let before = atoms_a.temperature_k();
    let mut calc_a = TestCalculator::zero_force();
    let mut calc_b = TestCalculator::zero_force();

    let md = MolecularDynamics::bussi()
        .with_timestep_fs(0.5)
        .with_steps(3)
        .with_temperature_k(before * 5.0)
        .with_taut_fs(10.0)
        .with_seed(23);
    md.run(&mut atoms_a, &mut calc_a)?;
    md.run(&mut atoms_b, &mut calc_b)?;

    assert_eq!(atoms_a.positions(), atoms_b.positions());
    assert_eq!(atoms_a.velocities(), atoms_b.velocities());
    assert!(atoms_a.temperature_k() > before);
    Ok(())
}

#[test]
fn nose_hoover_chain_nvt_is_deterministic_and_keeps_state() -> ase::Result<()> {
    let mut atoms_a = h2_atoms()?;
    let mut atoms_b = h2_atoms()?;
    atoms_a.set_velocities_bohr_per_au(&[[0.002, 0.0, 0.0], [-0.001, 0.0, 0.0]])?;
    atoms_b.set_velocities_bohr_per_au(&[[0.002, 0.0, 0.0], [-0.001, 0.0, 0.0]])?;
    let initial = atoms_a.positions().clone();
    let mut calc_a = TestCalculator::zero_force();
    let mut calc_b = TestCalculator::zero_force();

    let md = MolecularDynamics::nose_hoover_chain_nvt()
        .with_timestep_fs(0.25)
        .with_steps(4)
        .with_temperature_k(300.0)
        .with_tdamp_fs(25.0)
        .with_tchain(3)
        .with_tloop(2);
    md.run(&mut atoms_a, &mut calc_a)?;
    md.run(&mut atoms_b, &mut calc_b)?;

    assert_eq!(atoms_a.positions(), atoms_b.positions());
    assert_eq!(atoms_a.velocities(), atoms_b.velocities());
    assert!((atoms_a.positions()[0] - initial[0]).norm() > 0.0);
    assert!(atoms_a.kinetic_energy().is_finite());
    assert_eq!(calc_a.force_calls, 8);
    Ok(())
}

#[test]
fn nose_hoover_chain_nvt_validates_chain_controls() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    atoms.set_velocities_bohr_per_au(&[[0.002, 0.0, 0.0], [-0.001, 0.0, 0.0]])?;
    let mut calc = TestCalculator::zero_force();

    let error = MolecularDynamics::nose_hoover_chain_nvt()
        .with_tchain(0)
        .run(&mut atoms, &mut calc)
        .unwrap_err();

    assert!(error.to_string().contains("thermostat chain length"));
    Ok(())
}

#[test]
fn npt_berendsen_scales_periodic_cell() -> ase::Result<()> {
    let structure = Structure::new(vec![Element::Helium], vec![Point3::new(0.0, 0.0, 0.0)])?
        .with_lattice(
            Lattice::new(Matrix3::identity() * 10.0),
            PeriodicBoundary::Bulk,
        );
    let mut atoms = Atoms::from_structure(structure);
    let old_cell = *atoms.cell().unwrap();
    let stress = Array2::zeros((3, 3));
    let mut calc = TestCalculator::with_stress(stress);

    MolecularDynamics::npt_berendsen()
        .with_timestep_fs(1.0)
        .with_steps(1)
        .with_temperature_k(300.0)
        .with_taut_fs(100.0)
        .with_pressure_ev_per_angstrom3(0.01)
        .with_taup_fs(100.0)
        .with_compressibility_angstrom3_per_ev(10.0)
        .with_fix_com(false)
        .run(&mut atoms, &mut calc)?;

    let new_cell = atoms.cell().unwrap();
    assert!(new_cell[(0, 0)] < old_cell[(0, 0)]);
    assert!(
        (new_cell[(0, 0)] / old_cell[(0, 0)] - new_cell[(1, 1)] / old_cell[(1, 1)]).abs() < 1.0e-12
    );
    assert!(0.01 * EV_PER_ANGSTROM3_TO_HA_PER_BOHR3 > 0.0);
    Ok(())
}

#[test]
fn isotropic_mtk_npt_scales_periodic_cell() -> ase::Result<()> {
    let structure = Structure::new(vec![Element::Helium], vec![Point3::new(0.0, 0.0, 0.0)])?
        .with_lattice(
            Lattice::new(Matrix3::identity() * 10.0),
            PeriodicBoundary::Bulk,
        );
    let mut atoms = Atoms::from_structure(structure);
    atoms.set_velocities_bohr_per_au(&[[0.001, 0.0, 0.0]])?;
    let old_cell = *atoms.cell().unwrap();
    let mut calc = TestCalculator::with_stress(Array2::zeros((3, 3)));

    MolecularDynamics::isotropic_mtk_npt()
        .with_timestep_fs(0.5)
        .with_steps(3)
        .with_temperature_k(300.0)
        .with_pressure_ev_per_angstrom3(0.01)
        .with_tdamp_fs(25.0)
        .with_pdamp_fs(50.0)
        .with_tchain(3)
        .with_pchain(3)
        .with_tloop(1)
        .with_ploop(1)
        .run(&mut atoms, &mut calc)?;

    let new_cell = atoms.cell().unwrap();
    assert!(new_cell[(0, 0)] < old_cell[(0, 0)]);
    assert!(
        (new_cell[(0, 0)] / old_cell[(0, 0)] - new_cell[(1, 1)] / old_cell[(1, 1)]).abs() < 1.0e-12
    );
    assert!(
        (new_cell[(0, 0)] / old_cell[(0, 0)] - new_cell[(2, 2)] / old_cell[(2, 2)]).abs() < 1.0e-12
    );
    assert!(atoms.kinetic_energy().is_finite());
    Ok(())
}

#[test]
fn isotropic_mtk_npt_rejects_atom_constraints_like_ase() -> ase::Result<()> {
    let structure = Structure::new(vec![Element::Helium], vec![Point3::new(0.0, 0.0, 0.0)])?
        .with_lattice(
            Lattice::new(Matrix3::identity() * 10.0),
            PeriodicBoundary::Bulk,
        );
    let mut atoms = Atoms::from_structure(structure);
    atoms.set_constraint(FixAtoms::indices([0]))?;
    atoms.set_velocities_bohr_per_au(&[[0.001, 0.0, 0.0]])?;
    let mut calc = TestCalculator::with_stress(Array2::zeros((3, 3)));

    let error = MolecularDynamics::isotropic_mtk_npt()
        .with_steps(1)
        .with_pressure_ev_per_angstrom3(0.01)
        .run(&mut atoms, &mut calc)
        .unwrap_err();

    assert!(error.to_string().contains("does not support constraints"));
    Ok(())
}

#[test]
fn full_mtk_npt_allows_shear_cell_motion() -> ase::Result<()> {
    let structure = Structure::new(vec![Element::Helium], vec![Point3::new(0.0, 0.0, 0.0)])?
        .with_lattice(
            Lattice::new(Matrix3::identity() * 10.0),
            PeriodicBoundary::Bulk,
        );
    let mut atoms = Atoms::from_structure(structure);
    atoms.set_velocities_bohr_per_au(&[[0.001, 0.0, 0.0]])?;
    let mut stress = Array2::zeros((3, 3));
    stress[[0, 1]] = -1.0e-3;
    stress[[1, 0]] = -1.0e-3;
    let mut calc = TestCalculator::with_stress(stress);

    MolecularDynamics::mtk_npt()
        .with_timestep_fs(0.5)
        .with_steps(3)
        .with_temperature_k(300.0)
        .with_pressure_ha_per_bohr3(0.0)
        .with_tdamp_fs(25.0)
        .with_pdamp_fs(50.0)
        .run(&mut atoms, &mut calc)?;

    let cell = atoms.cell().unwrap();
    assert!(cell[(0, 1)].abs() > 0.0 || cell[(1, 0)].abs() > 0.0);
    assert!(cell.determinant().is_finite());
    Ok(())
}

#[test]
fn masked_mtk_npt_only_changes_enabled_axis_lengths() -> ase::Result<()> {
    let structure = Structure::new(vec![Element::Helium], vec![Point3::new(0.0, 0.0, 0.0)])?
        .with_lattice(
            Lattice::new(Matrix3::identity() * 10.0),
            PeriodicBoundary::Bulk,
        );
    let mut atoms = Atoms::from_structure(structure);
    atoms.set_velocities_bohr_per_au(&[[0.001, 0.0, 0.0]])?;
    let old_cell = *atoms.cell().unwrap();
    let mut calc = TestCalculator::with_stress(Array2::zeros((3, 3)));

    MolecularDynamics::masked_mtk_npt([true, false, false])
        .with_timestep_fs(0.5)
        .with_steps(3)
        .with_temperature_k(300.0)
        .with_pressure_ev_per_angstrom3(0.01)
        .with_tdamp_fs(25.0)
        .with_pdamp_fs(50.0)
        .run(&mut atoms, &mut calc)?;

    let cell = atoms.cell().unwrap();
    assert!(cell[(0, 0)] < old_cell[(0, 0)]);
    assert!((cell[(1, 1)] - old_cell[(1, 1)]).abs() < 1.0e-12);
    assert!((cell[(2, 2)] - old_cell[(2, 2)]).abs() < 1.0e-12);
    Ok(())
}

#[test]
fn stochastic_thermostats_are_seed_reproducible() -> ase::Result<()> {
    let mut langevin_a = h2_atoms()?;
    let mut langevin_b = h2_atoms()?;
    let mut calc_a = TestCalculator::zero_force();
    let mut calc_b = TestCalculator::zero_force();

    let md = MolecularDynamics::langevin()
        .with_timestep_fs(0.5)
        .with_steps(3)
        .with_temperature_k(300.0)
        .with_friction_per_fs(0.01)
        .with_fix_com(false)
        .with_seed(7);
    md.run(&mut langevin_a, &mut calc_a)?;
    md.run(&mut langevin_b, &mut calc_b)?;

    assert_eq!(langevin_a.velocities(), langevin_b.velocities());
    assert!(langevin_a.kinetic_energy() > 0.0);

    let mut andersen = h2_atoms()?;
    let mut calc = TestCalculator::zero_force();
    MolecularDynamics::andersen()
        .with_timestep_fs(0.5)
        .with_steps(2)
        .with_temperature_k(300.0)
        .with_andersen_probability(1.0)
        .with_fix_com(false)
        .with_seed(11)
        .run(&mut andersen, &mut calc)?;
    assert!(andersen.kinetic_energy() > 0.0);
    Ok(())
}

#[test]
fn md_can_skip_frame_storage_and_avoid_per_step_energy_calls() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    atoms.set_velocities_bohr_per_au(&[[0.01, 0.0, 0.0], [0.0, 0.02, 0.0]])?;
    let mut calc = TestCalculator::zero_force();

    let result = MolecularDynamics::velocity_verlet()
        .with_timestep_fs(0.5)
        .with_steps(3)
        .with_store_frames(false)
        .run(&mut atoms, &mut calc)?;

    assert_eq!(result.frames.len(), 0);
    assert_eq!(calc.total_calls, 4);
    assert_eq!(calc.energy_calls, 1);
    assert_eq!(calc.force_calls, 4);
    assert!(result.final_energy.is_finite());
    Ok(())
}

#[test]
fn md_frame_interval_controls_stored_frames() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    let mut calc = TestCalculator::zero_force();

    let result = MolecularDynamics::velocity_verlet()
        .with_timestep_fs(0.5)
        .with_steps(5)
        .with_frame_interval(2)
        .run(&mut atoms, &mut calc)?;

    assert_eq!(
        result
            .frames
            .iter()
            .map(|frame| frame.step)
            .collect::<Vec<_>>(),
        vec![2, 4]
    );
    assert_eq!(calc.energy_calls, 3);
    assert!(result.final_energy.is_finite());
    Ok(())
}
