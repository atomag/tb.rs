use ase::{Atoms, CrystalThermo, Geometry, HarmonicThermo, IdealGasThermo, VibSelection};
use mctc::env::Real;
use mctc::io::PeriodicBoundary;
use nalgebra::Matrix3;

const KB_HARTREE_PER_K: Real = 3.166_811_563_455_607e-6;
const AMU_KG: Real = 1.660_539_066_60e-27;
const BOHR_M: Real = 5.291_772_109_03e-11;
const KB_J_PER_K: Real = 1.380_649e-23;
const H_PLANCK_J_S: Real = 6.626_070_15e-34;

fn harmonic_entropy(energy: Real, temperature: Real) -> Real {
    let x = energy / (KB_HARTREE_PER_K * temperature);
    KB_HARTREE_PER_K * (x / (x.exp() - 1.0) - (1.0 - (-x).exp()).ln())
}

#[test]
fn harmonic_thermo_matches_ase_energy_entropy_formulas() -> ase::Result<()> {
    let temperature = 298.15;
    let vib = vec![0.01, 0.02];
    let thermo = HarmonicThermo::new(vib.clone())
        .with_potential_energy_hartree(1.25)
        .build()?;

    let expected_zpe = 0.5 * (0.01 + 0.02);
    let expected_du = vib
        .iter()
        .map(|energy| energy / ((energy / (KB_HARTREE_PER_K * temperature)).exp() - 1.0))
        .sum::<Real>();
    let expected_entropy = vib
        .iter()
        .map(|energy| harmonic_entropy(*energy, temperature))
        .sum::<Real>();

    assert!((thermo.zero_point_energy_hartree() - expected_zpe).abs() < 1.0e-14);
    assert!(
        (thermo.internal_energy_hartree(temperature) - (1.25 + expected_zpe + expected_du)).abs()
            < 1.0e-14
    );
    assert!((thermo.entropy_hartree_per_kelvin(temperature) - expected_entropy).abs() < 1.0e-14);
    assert!(
        (thermo.helmholtz_energy_hartree(temperature)
            - (1.25 + expected_zpe + expected_du - temperature * expected_entropy))
            .abs()
            < 1.0e-14
    );
    Ok(())
}

#[test]
fn ideal_gas_selects_true_vibrations_like_ase_highest_mode_rule() -> ase::Result<()> {
    let temperature = 1000.0;
    let vib = vec![0.0, 0.0, 0.0, 0.0002, 0.0002, 0.15];
    let thermo = IdealGasThermo::new(vib, Geometry::Linear)
        .with_natoms(2)
        .with_vib_selection(VibSelection::Highest)
        .with_potential_energy_hartree(0.5)
        .build()?;

    assert_eq!(thermo.vibrational_energies_hartree(), &[0.15]);
    let expected = 0.5
        + 0.5 * 0.15
        + 1.5 * KB_HARTREE_PER_K * temperature
        + KB_HARTREE_PER_K * temperature
        + 0.15 / ((0.15 / (KB_HARTREE_PER_K * temperature)).exp() - 1.0)
        + KB_HARTREE_PER_K * temperature;
    assert!((thermo.enthalpy_hartree(temperature) - expected).abs() < 1.0e-14);
    Ok(())
}

#[test]
fn ideal_gas_entropy_and_gibbs_match_ase_statmech_terms() -> ase::Result<()> {
    let temperature = 298.15;
    let pressure: Real = 101_325.0;
    let atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]])?;
    let thermo = IdealGasThermo::new(vec![0.01], Geometry::Linear)
        .with_natoms(2)
        .with_vib_selection(VibSelection::Exact)
        .with_atoms(atoms.clone())
        .with_symmetry_number(2)
        .with_spin(0.0)
        .build()?;

    let total_mass_kg = atoms.masses().iter().sum::<Real>() * AMU_KG;
    let s_t_arg = (2.0 * std::f64::consts::PI * total_mass_kg * KB_J_PER_K * temperature
        / H_PLANCK_J_S.powi(2))
    .powf(1.5)
        * KB_J_PER_K
        * temperature
        / 1.0e5;
    let s_t = KB_HARTREE_PER_K * (s_t_arg.ln() + 2.5);
    let inertia = atoms.moments_of_inertia_amu_bohr2()[2] * AMU_KG * BOHR_M.powi(2);
    let s_r_arg = 8.0 * std::f64::consts::PI.powi(2) * inertia * KB_J_PER_K * temperature
        / 2.0
        / H_PLANCK_J_S.powi(2);
    let s_r = KB_HARTREE_PER_K * (s_r_arg.ln() + 1.0);
    let s_v = harmonic_entropy(0.01, temperature);
    let s_p = -KB_HARTREE_PER_K * (pressure / 1.0e5).ln();
    let expected_entropy = s_t + s_r + s_v + s_p;

    assert!(
        (thermo.entropy_hartree_per_kelvin(temperature, pressure)? - expected_entropy).abs()
            < 1.0e-14
    );
    assert!(
        (thermo.gibbs_energy_hartree(temperature, pressure)?
            - (thermo.enthalpy_hartree(temperature) - temperature * expected_entropy))
            .abs()
            < 1.0e-14
    );
    Ok(())
}

#[test]
fn ideal_gas_exact_selection_rejects_wrong_number_of_modes() {
    let err = IdealGasThermo::new(vec![0.0, 0.1], Geometry::Linear)
        .with_natoms(2)
        .with_vib_selection(VibSelection::Exact)
        .build()
        .unwrap_err();
    assert!(err.to_string().contains("vibrational energies expected"));
}

#[test]
fn ideal_gas_highest_selection_treats_negative_modes_as_imaginary_like_ase() -> ase::Result<()> {
    let thermo = IdealGasThermo::new(vec![0.0, 0.0, 0.0, 0.0002, 0.15, -0.2], Geometry::Linear)
        .with_natoms(2)
        .with_vib_selection(VibSelection::Highest)
        .build()?;

    assert_eq!(thermo.vibrational_energies_hartree(), &[0.15]);
    Ok(())
}

#[test]
fn ideal_gas_rejects_invalid_entropy_inputs() -> ase::Result<()> {
    let atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]])?;

    let err = IdealGasThermo::new(vec![0.01], Geometry::Linear)
        .with_natoms(2)
        .with_vib_selection(VibSelection::Exact)
        .with_atoms(atoms.clone())
        .with_symmetry_number(0)
        .with_spin(0.0)
        .build()
        .unwrap_err();
    assert!(err.to_string().contains("symmetry number"));

    let err = IdealGasThermo::new(vec![0.01], Geometry::Linear)
        .with_natoms(2)
        .with_vib_selection(VibSelection::Exact)
        .with_atoms(atoms.clone())
        .with_symmetry_number(1)
        .with_spin(-1.0)
        .build()
        .unwrap_err();
    assert!(err.to_string().contains("spin"));

    let thermo = IdealGasThermo::new(vec![0.01], Geometry::Linear)
        .with_natoms(2)
        .with_vib_selection(VibSelection::Exact)
        .with_atoms(atoms)
        .with_symmetry_number(1)
        .with_spin(0.0)
        .build()?;
    assert!(thermo
        .entropy_hartree_per_kelvin(298.15, 0.0)
        .unwrap_err()
        .to_string()
        .contains("pressure"));
    assert!(thermo
        .entropy_hartree_per_kelvin(0.0, 101_325.0)
        .unwrap_err()
        .to_string()
        .contains("temperature"));

    Ok(())
}

#[test]
fn ideal_gas_rejects_periodic_atoms_for_entropy() -> ase::Result<()> {
    let mut atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]])?;
    atoms.set_cell(Matrix3::identity(), PeriodicBoundary::Bulk);

    let err = IdealGasThermo::new(vec![0.01], Geometry::Linear)
        .with_natoms(2)
        .with_vib_selection(VibSelection::Exact)
        .with_atoms(atoms)
        .with_symmetry_number(1)
        .with_spin(0.0)
        .build()
        .unwrap_err();

    assert!(err.to_string().contains("periodic"));
    Ok(())
}

#[test]
fn crystal_thermo_integrates_phonon_dos_like_ase() -> ase::Result<()> {
    let temperature = 500.0;
    let thermo = CrystalThermo::new(vec![0.0, 0.01, 0.02], vec![0.0, 2.0, 2.0])
        .with_potential_energy_hartree(0.3)
        .with_formula_units(2)
        .build()?;

    let beta = 1.0 / (KB_HARTREE_PER_K * temperature);
    let zpe_integrand = [0.005 * 2.0, 0.010 * 2.0];
    let phonon_integrand = [
        0.01 / ((0.01 * beta).exp() - 1.0) * 2.0,
        0.02 / ((0.02 * beta).exp() - 1.0) * 2.0,
    ];
    let expected_zpe = (0.02 - 0.01) * (zpe_integrand[0] + zpe_integrand[1]) / 2.0;
    let expected_phonon = (0.02 - 0.01) * (phonon_integrand[0] + phonon_integrand[1]) / 2.0;
    let expected = 0.3 / 2.0 + expected_zpe / 2.0 + expected_phonon / 2.0;

    assert!((thermo.internal_energy_hartree(temperature) - expected).abs() < 1.0e-14);
    Ok(())
}

#[test]
fn crystal_thermo_rejects_zero_formula_units() {
    let err = CrystalThermo::new(vec![0.0, 0.01], vec![0.0, 1.0])
        .with_formula_units(0)
        .build()
        .unwrap_err();
    assert!(err.to_string().contains("formula units"));
}
