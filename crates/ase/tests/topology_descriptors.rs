use ase::{
    Atoms, BaderAnalysis, CriticalPointKind, CriticalPointSearchSettings,
    ElectronLocalizationDescriptors, Fragment, FragmentAnalysis, LocalEnergyDescriptors,
    OrbitalCompositionMethod, PopulationAnalysis, QtaimTopology, RegularGrid,
};
use mctc::env::Real;
use ndarray::{array, Array1, Array2};
use tblite::wavefunction::Wavefunction;

fn assert_close(actual: Real, expected: Real, tol: Real) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual={actual:.16e} expected={expected:.16e} diff={:.3e}",
        (actual - expected).abs()
    );
}

fn cubic_grid<F>(n: usize, spacing: Real, mut value: F) -> ase::Result<RegularGrid>
where
    F: FnMut(Real, Real, Real) -> Real,
{
    let origin = -((n as Real - 1.0) * spacing) / 2.0;
    let mut values = Vec::with_capacity(n * n * n);
    for ix in 0..n {
        let x = origin + ix as Real * spacing;
        for iy in 0..n {
            let y = origin + iy as Real * spacing;
            for iz in 0..n {
                let z = origin + iz as Real * spacing;
                values.push(value(x, y, z));
            }
        }
    }
    RegularGrid::new(
        [origin, origin, origin],
        [
            [spacing, 0.0, 0.0],
            [0.0, spacing, 0.0],
            [0.0, 0.0, spacing],
        ],
        [n, n, n],
        values,
    )
}

fn line_grid(values: Vec<Real>) -> ase::Result<RegularGrid> {
    RegularGrid::new(
        [0.0, 0.0, 0.0],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [values.len(), 1, 1],
        values,
    )
}

#[test]
fn qtaim_topology_classifies_density_critical_points() -> ase::Result<()> {
    let density = cubic_grid(5, 1.0, |x, y, z| 10.0 - x * x - y * y - z * z)?;
    let topology = QtaimTopology::from_density(
        &density,
        CriticalPointSearchSettings::default()
            .with_gradient_tolerance(1.0e-12)
            .with_min_value(0.0),
    )?;
    let nuclei = topology.points_of_kind(CriticalPointKind::Nuclear);
    assert_eq!(nuclei.len(), 1);
    assert_close(nuclei[0].position[0], 0.0, 1.0e-12);
    assert_close(nuclei[0].laplacian, -6.0, 1.0e-12);

    let saddle_density = cubic_grid(5, 1.0, |x, y, z| 5.0 + x * x - y * y - z * z)?;
    let saddle_topology = QtaimTopology::from_density(
        &saddle_density,
        CriticalPointSearchSettings::default()
            .with_gradient_tolerance(1.0e-12)
            .with_min_value(0.0),
    )?;
    assert_eq!(
        saddle_topology.critical_points()[0].kind,
        CriticalPointKind::Bond
    );
    Ok(())
}

#[test]
fn qtaim_topology_refines_off_grid_critical_points() -> ase::Result<()> {
    let density = cubic_grid(7, 0.5, |x, y, z| {
        10.0 - (x - 0.25).powi(2) - (y + 0.15).powi(2) - (z - 0.1).powi(2)
    })?;
    let topology = QtaimTopology::from_density(
        &density,
        CriticalPointSearchSettings::default()
            .with_gradient_tolerance(1.0e-10)
            .with_min_value(0.0),
    )?;

    let nuclei = topology.points_of_kind(CriticalPointKind::Nuclear);
    assert_eq!(nuclei.len(), 1);
    assert_close(nuclei[0].position[0], 0.25, 1.0e-10);
    assert_close(nuclei[0].position[1], -0.15, 1.0e-10);
    assert_close(nuclei[0].position[2], 0.1, 1.0e-10);
    assert_close(nuclei[0].gradient_norm, 0.0, 1.0e-10);
    Ok(())
}

#[test]
fn bader_analysis_assigns_grid_points_to_density_maxima() -> ase::Result<()> {
    let density = line_grid(vec![5.0, 4.0, 1.0, 4.0, 6.0])?;
    let bader = BaderAnalysis::from_density(&density)?;

    assert_eq!(bader.basins().len(), 2);
    assert_eq!(bader.assignments()[0], bader.assignments()[1]);
    assert_eq!(bader.assignments()[3], bader.assignments()[4]);
    let integrated = bader
        .basins()
        .iter()
        .map(|basin| basin.integrated_density)
        .sum::<Real>();
    assert_close(integrated, density.integral(), 1.0e-12);
    Ok(())
}

#[test]
fn elf_lol_alie_and_lea_descriptors_follow_grid_formulas() -> ase::Result<()> {
    let density = line_grid(vec![1.0, 1.0, 1.0])?;
    let tau_heg = ElectronLocalizationDescriptors::homogeneous_kinetic_density_value(1.0);
    let kinetic = line_grid(vec![tau_heg, tau_heg, tau_heg])?;
    let descriptors =
        ElectronLocalizationDescriptors::from_density_and_kinetic(&density, &kinetic, 1.0e-12)?;

    for &value in descriptors.elf.values() {
        assert_close(value, 0.5, 1.0e-12);
    }
    for &value in descriptors.lol.values() {
        assert_close(value, 0.5, 1.0e-12);
    }

    let orbital_a = line_grid(vec![1.0, 1.0, 1.0])?;
    let orbital_b = line_grid(vec![3.0, 3.0, 3.0])?;
    let alie = LocalEnergyDescriptors::average_local_ionization_energy(
        &[orbital_a.clone(), orbital_b.clone()],
        &[-10.0, -2.0],
        &[2.0, 2.0],
        1.0e-12,
    )?;
    let lea = LocalEnergyDescriptors::local_electron_affinity(
        &[orbital_a, orbital_b],
        &[1.0, 5.0],
        &[1.0, 1.0],
        1.0e-12,
    )?;

    assert_close(alie.values()[0], 4.0, 1.0e-12);
    assert_close(lea.values()[0], 4.0, 1.0e-12);
    Ok(())
}

#[test]
fn fragment_analysis_groups_population_by_atom_fragments() -> ase::Result<()> {
    let atoms = Atoms::from_symbols_positions_bohr(
        &["H", "H", "H", "H"],
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
        ],
    )?;
    let mut wfn = Wavefunction::default();
    wfn.nspin = 1;
    wfn.density = vec![array![
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ]];
    wfn.coeff = vec![Array2::from_shape_vec((4, 1), vec![1.0; 4]).unwrap()];
    wfn.ao_to_atom = vec![0, 1, 2, 3];
    wfn.ao_to_shell = vec![0, 1, 2, 3];
    let overlap = Array2::from_diag(&Array1::ones(4));
    let population = PopulationAnalysis::mulliken(&atoms, &wfn, &overlap)?;
    let fragments = vec![
        Fragment::new("left", [0, 1]),
        Fragment::new("right", [2, 3]),
    ];

    let analysis = FragmentAnalysis::from_population(&population, fragments)?;
    assert_eq!(analysis.fragments()[0].name(), "left");
    assert_close(analysis.fragment_electrons()[0], 2.0, 1.0e-12);
    assert_close(analysis.fragment_electrons()[1], 2.0, 1.0e-12);
    assert_close(analysis.fragment_charges()[0], 0.0, 1.0e-12);
    assert_eq!(analysis.fragment_overlap_population().dim(), (2, 2));

    let composition = ase::OrbitalComposition::from_wavefunction_atoms(
        &wfn,
        &overlap,
        OrbitalCompositionMethod::Mulliken,
    )?;
    let orbital_fragments =
        FragmentAnalysis::orbital_fragment_weights(&composition, &[0, 0, 1, 1])?;
    assert_close(orbital_fragments[[0, 0, 0]], 0.5, 1.0e-12);
    assert_close(orbital_fragments[[0, 0, 1]], 0.5, 1.0e-12);
    Ok(())
}
