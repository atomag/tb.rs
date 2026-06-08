use ase::{
    Atoms, ElectronicStructureCalculator, Method, OrbitalComposition, OrbitalCompositionMethod,
    PopulationAnalysis, TbCalculator,
};
use mctc::env::Real;
use ndarray::{array, Array1, Array2};
use tblite::wavefunction::Wavefunction;

fn assert_close(actual: Real, expected: Real, tol: Real) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual={actual:.16e} expected={expected:.16e} diff={:.3e} tol={tol:.3e}",
        (actual - expected).abs()
    );
}

fn h2_atoms() -> ase::Result<Atoms> {
    Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
}

fn mapped_wavefunction() -> Wavefunction {
    let mut wfn = Wavefunction::default();
    wfn.nspin = 1;
    wfn.density = vec![array![[1.0, 0.5], [0.5, 1.0]]];
    wfn.coeff = vec![array![[1.0, 0.0], [0.0, 1.0]]];
    wfn.emo = vec![Array1::from_vec(vec![-0.5, 0.1])];
    wfn.focc = vec![Array1::from_vec(vec![2.0, 0.0])];
    wfn.ao_to_atom = vec![0, 1];
    wfn.ao_to_shell = vec![0, 1];
    wfn.shell_to_atom = vec![0, 1];
    wfn.atomic_numbers = vec![1.0, 1.0];
    wfn
}

#[test]
fn mulliken_population_returns_gross_electrons_charges_and_overlap_population() -> ase::Result<()> {
    let atoms = h2_atoms()?;
    let wfn = mapped_wavefunction();
    let overlap = array![[1.0, 0.2], [0.2, 1.0]];

    let population = PopulationAnalysis::mulliken(&atoms, &wfn, &overlap)?;

    assert_close(population.atomic_electrons()[0], 1.1, 1.0e-12);
    assert_close(population.atomic_electrons()[1], 1.1, 1.0e-12);
    assert_close(population.atomic_charges()[0], -0.1, 1.0e-12);
    assert_close(population.atomic_charges()[1], -0.1, 1.0e-12);
    assert_close(population.shell_electrons()[0], 1.1, 1.0e-12);
    assert_close(population.shell_electrons()[1], 1.1, 1.0e-12);
    assert_close(population.overlap_population()[[0, 1]], 0.2, 1.0e-12);
    assert_close(population.overlap_population()[[1, 0]], 0.2, 1.0e-12);
    Ok(())
}

#[test]
fn mayer_bond_order_reuses_density_overlap_and_atom_mapping() -> ase::Result<()> {
    let atoms = h2_atoms()?;
    let wfn = mapped_wavefunction();
    let overlap = array![[1.0, 0.2], [0.2, 1.0]];

    let population = PopulationAnalysis::mulliken(&atoms, &wfn, &overlap)?;

    assert_close(population.mayer_bond_orders()[[0, 1]], 0.245, 1.0e-12);
    assert_close(population.mayer_bond_orders()[[1, 0]], 0.245, 1.0e-12);
    Ok(())
}

#[test]
fn orbital_composition_supports_mulliken_atom_and_shell_weights() -> ase::Result<()> {
    let wfn = mapped_wavefunction();
    let overlap = Array2::eye(2);

    let atoms = OrbitalComposition::from_wavefunction_atoms(
        &wfn,
        &overlap,
        OrbitalCompositionMethod::Mulliken,
    )?;
    let shells = OrbitalComposition::from_wavefunction_shells(
        &wfn,
        &overlap,
        OrbitalCompositionMethod::Mulliken,
    )?;

    assert_eq!(atoms.nspins(), 1);
    assert_eq!(atoms.norbitals(), 2);
    assert_close(atoms.weight(0, 0, 0)?, 1.0, 1.0e-12);
    assert_close(atoms.weight(0, 0, 1)?, 0.0, 1.0e-12);
    assert_close(atoms.weight(0, 1, 0)?, 0.0, 1.0e-12);
    assert_close(atoms.weight(0, 1, 1)?, 1.0, 1.0e-12);
    assert_close(shells.weight(0, 1, 1)?, 1.0, 1.0e-12);
    Ok(())
}

#[test]
fn tb_calculator_population_analysis_reuses_cached_wavefunction_and_overlap() -> ase::Result<()> {
    let atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;
    calc.clear_evaluations();

    calc.eigenvalue_spectrum(&atoms)?;
    let wfn = calc.wavefunction().unwrap().clone();
    let overlap = calc.get_overlap_matrix(&atoms)?.clone();
    let population = PopulationAnalysis::mulliken(&atoms, &wfn, &overlap)?;
    let composition = OrbitalComposition::from_wavefunction_atoms(
        &wfn,
        &overlap,
        OrbitalCompositionMethod::Mulliken,
    )?;

    assert_eq!(calc.evaluations(), 1);
    assert_eq!(population.atomic_electrons().len(), atoms.len());
    assert_eq!(population.atomic_charges().len(), atoms.len());
    assert_eq!(
        population.overlap_population().dim(),
        (atoms.len(), atoms.len())
    );
    assert_eq!(composition.ncomponents(), atoms.len());
    assert!(population
        .atomic_charges()
        .iter()
        .all(|value| value.is_finite()));
    Ok(())
}
