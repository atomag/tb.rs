use ase::{
    Atoms, ElectrostaticPotential, ExcitedStateRealSpace, HirshfeldAnalysis, HirshfeldIAnalysis,
    HirshfeldIReferences, HirshfeldISettings, MbisAnalysis, MbisSettings, Method,
    MolecularSurfaceAnalysis, RealSpaceCalculator, RegularGrid, SurfaceSelection, TbCalculator,
    WeakInteractionAnalysis,
};
use mctc::env::Real;
use mctc::io::PeriodicBoundary;
use nalgebra::{Matrix3, Vector3};
use std::f64::consts::PI;
use tblite::properties::{ExcitedState, OrbitalTransition};

fn assert_close(actual: Real, expected: Real, tol: Real) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual={actual:.16e} expected={expected:.16e} diff={:.3e} tol={tol:.3e}",
        (actual - expected).abs()
    );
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
fn grid_algebra_combines_and_integrates_fields_without_shape_changes() -> ase::Result<()> {
    let left = line_grid(vec![1.0, 2.0, 3.0])?;
    let right = line_grid(vec![2.0, 4.0, 6.0])?;

    let product = left.mul(&right)?;
    let ratio = right.div(&left)?;
    let squared = left.map_values(|value| value * value)?;

    assert_eq!(product.values(), &[2.0, 8.0, 18.0]);
    assert_eq!(ratio.values(), &[2.0, 2.0, 2.0]);
    assert_eq!(squared.values(), &[1.0, 4.0, 9.0]);
    assert_close(left.integral_where(|value| value > 1.5), 5.0, 1.0e-12);
    assert_close(left.point(2, 0, 0)?[0], 2.0, 1.0e-12);
    Ok(())
}

#[test]
fn esp_and_surface_analysis_report_multiwfn_style_surface_statistics() -> ase::Result<()> {
    let atoms = Atoms::from_symbols_positions_bohr(&["H"], &[[0.0, 0.0, 0.0]])?;
    let probe_grid = RegularGrid::new(
        [1.0, 0.0, 0.0],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [2, 1, 1],
        vec![0.0, 0.0],
    )?;
    let density = RegularGrid::new(
        [1.0, 0.0, 0.0],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [2, 1, 1],
        vec![0.001, 0.0012],
    )?;

    let esp = ElectrostaticPotential::from_point_charges(&probe_grid, &atoms, &[1.0], 1.0e-12)?;
    let surface = MolecularSurfaceAnalysis::from_esp_and_density(
        &esp,
        &density,
        SurfaceSelection::DensityIsovalue {
            isovalue: 0.001,
            tolerance: 0.0003,
        },
    )?;

    assert_close(esp.values()[0], 1.0, 1.0e-12);
    assert_close(esp.values()[1], 0.5, 1.0e-12);
    assert_eq!(surface.npoints, 2);
    assert_close(surface.min_esp, 0.5, 1.0e-12);
    assert_close(surface.max_esp, 1.0, 1.0e-12);
    assert_close(surface.average_esp, 0.75, 1.0e-12);
    assert_close(surface.positive_average_esp.unwrap(), 0.75, 1.0e-12);
    assert_close(surface.polarity_index, 0.25, 1.0e-12);
    Ok(())
}

#[test]
fn esp_from_density_and_nuclei_includes_electronic_screening() -> ase::Result<()> {
    let atoms = Atoms::from_symbols_positions_bohr(&["H"], &[[0.0, 0.0, 0.0]])?;
    let probe_grid = RegularGrid::new(
        [1.0, 0.0, 0.0],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [1, 1, 1],
        vec![0.0],
    )?;
    let electron_density = RegularGrid::new(
        [0.0, 0.0, 0.0],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [1, 1, 1],
        vec![0.25],
    )?;

    let esp = ElectrostaticPotential::from_density_and_nuclei(
        &probe_grid,
        &atoms,
        &electron_density,
        None,
        1.0e-12,
    )?;

    assert_close(esp.values()[0], 0.75, 1.0e-12);
    Ok(())
}

#[test]
fn esp_density_grid_can_be_separate_from_probe_grid() -> ase::Result<()> {
    let atoms = Atoms::from_symbols_positions_bohr(&["H"], &[[0.0, 0.0, 0.0]])?;
    let probe_grid = RegularGrid::new(
        [2.0, 0.0, 0.0],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [1, 1, 1],
        vec![0.0],
    )?;
    let density_grid = RegularGrid::new(
        [0.0, 0.0, 0.0],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [1, 1, 1],
        vec![1.0],
    )?;

    let esp = ElectrostaticPotential::from_density_and_nuclei(
        &probe_grid,
        &atoms,
        &density_grid,
        None,
        1.0e-12,
    )?;

    assert_close(esp.values()[0], 0.0, 1.0e-12);
    Ok(())
}

#[test]
fn periodic_esp_solves_spectral_poisson_for_sinusoidal_charge_density() -> ase::Result<()> {
    let n = 8usize;
    let length = 2.0 * PI;
    let spacing = length / n as Real;
    let mut atoms = Atoms::from_symbols_positions_bohr(&["H"], &[[0.0, 0.0, 0.0]])?;
    atoms.set_cell(Matrix3::identity() * length, PeriodicBoundary::Bulk);

    let values = (0..n)
        .map(|ix| -(ix as Real * spacing).sin())
        .collect::<Vec<_>>();
    let density = RegularGrid::new(
        [0.0, 0.0, 0.0],
        [[spacing, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]],
        [n, 1, 1],
        values,
    )?;

    let esp = ElectrostaticPotential::from_density_and_nuclei(
        &density,
        &atoms,
        &density,
        Some(&[0.0]),
        1.0e-12,
    )?;

    for ix in 0..n {
        assert_close(
            esp.values()[ix],
            4.0 * PI * (ix as Real * spacing).sin(),
            1.0e-10,
        );
    }
    Ok(())
}

#[test]
fn slab_esp_solves_two_dimensional_poisson_for_sinusoidal_charge_density() -> ase::Result<()> {
    let nx = 8usize;
    let nz = 5usize;
    let xy_length = 2.0 * PI;
    let z_length = nz as Real;
    let dx = xy_length / nx as Real;
    let dz = z_length / nz as Real;
    let profile = [0.2, 0.5, 1.0, 0.5, 0.2];
    let mut atoms = Atoms::from_symbols_positions_bohr(&["H"], &[[0.0, 0.0, 0.0]])?;
    atoms.set_cell(
        Matrix3::from_diagonal(&Vector3::new(xy_length, xy_length, z_length)),
        PeriodicBoundary::Slab,
    );

    let mut values = Vec::with_capacity(nx * nz);
    for ix in 0..nx {
        let sinx = (ix as Real * dx).sin();
        for iz in 0..nz {
            values.push(-sinx * profile[iz]);
        }
    }
    let density = RegularGrid::new(
        [0.0, 0.0, 0.0],
        [[dx, 0.0, 0.0], [0.0, xy_length, 0.0], [0.0, 0.0, dz]],
        [nx, 1, nz],
        values,
    )?;

    let esp = ElectrostaticPotential::from_density_and_nuclei(
        &density,
        &atoms,
        &density,
        Some(&[0.0]),
        1.0e-12,
    )?;

    for ix in 0..nx {
        let sinx = (ix as Real * dx).sin();
        for iz in 0..nz {
            let z = iz as Real * dz;
            let expected_profile = profile
                .iter()
                .enumerate()
                .map(|(source_z, &rho)| {
                    2.0 * PI * rho * dz * (-(z - source_z as Real * dz).abs()).exp()
                })
                .sum::<Real>();
            assert_close(esp.values()[ix * nz + iz], sinx * expected_profile, 1.0e-10);
        }
    }
    Ok(())
}

#[test]
fn hirshfeld_hirshfeld_i_and_mbis_style_charges_use_stockholder_weights() -> ase::Result<()> {
    let atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])?;
    let molecular = line_grid(vec![0.5, 0.5])?;
    let atom0 = line_grid(vec![1.0, 0.0])?;
    let atom1 = line_grid(vec![0.0, 1.0])?;

    let hirshfeld = HirshfeldAnalysis::from_reference_densities(
        &atoms,
        &molecular,
        &[atom0.clone(), atom1.clone()],
    )?;
    let references = HirshfeldIReferences::new(
        vec![atom0.clone(), atom1.clone()],
        vec![atom0.clone(), atom1.clone()],
        vec![atom0.clone(), atom1.clone()],
    )?;
    let hirshfeld_i = HirshfeldIAnalysis::run(
        &atoms,
        &molecular,
        &references,
        HirshfeldISettings::default(),
    )?;
    let mbis = MbisAnalysis::from_shell_reference_densities(
        &atoms,
        &molecular,
        &[vec![atom0], vec![atom1]],
    )?;

    assert_close(hirshfeld.populations[0], 0.5, 1.0e-12);
    assert_close(hirshfeld.charges[0], 0.5, 1.0e-12);
    assert_close(hirshfeld.charges[1], 0.5, 1.0e-12);
    assert_eq!(hirshfeld_i.iterations, 1);
    assert_close(hirshfeld_i.analysis.charges[0], 0.5, 1.0e-12);
    assert_close(mbis.atom_populations[1], 0.5, 1.0e-12);
    assert_close(mbis.shell_populations[1][0], 0.5, 1.0e-12);
    Ok(())
}

#[test]
fn hirshfeld_populations_can_skip_stockholder_weight_grids() -> ase::Result<()> {
    let atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])?;
    let molecular = line_grid(vec![0.5, 0.5])?;
    let atom0 = line_grid(vec![1.0, 0.0])?;
    let atom1 = line_grid(vec![0.0, 1.0])?;

    let (populations, charges) = HirshfeldAnalysis::populations_from_reference_densities(
        &atoms,
        &molecular,
        &[atom0, atom1],
    )?;

    assert_close(populations[0], 0.5, 1.0e-12);
    assert_close(charges[0], 0.5, 1.0e-12);
    Ok(())
}

#[test]
fn mbis_slater_model_iterates_shell_populations_and_widths() -> ase::Result<()> {
    let atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])?;
    let molecular = line_grid(vec![0.5, 0.5])?;
    let settings = MbisSettings {
        max_iterations: 25,
        population_tolerance: 1.0e-10,
        width_tolerance: 1.0e-10,
        initial_width_bohr: 0.01,
        min_width_bohr: 0.01,
    };

    let mbis = MbisAnalysis::run_slater_model(&atoms, &molecular, &[1, 1], settings)?;

    assert!(mbis.converged);
    assert_close(mbis.atom_populations[0], 0.5, 1.0e-10);
    assert_close(mbis.atom_populations[1], 0.5, 1.0e-10);
    assert_close(mbis.shell_populations[0][0], 0.5, 1.0e-10);
    assert_close(mbis.shell_widths_bohr[0][0], 0.01, 1.0e-12);
    assert_close(mbis.shell_widths_bohr[1][0], 0.01, 1.0e-12);
    Ok(())
}

#[test]
fn mbis_slater_model_can_skip_materializing_shell_weight_grids() -> ase::Result<()> {
    let atoms =
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])?;
    let molecular = line_grid(vec![0.5, 0.5])?;

    let mbis = MbisAnalysis::run_slater_model_populations(
        &atoms,
        &molecular,
        &[1, 1],
        MbisSettings::default(),
    )?;

    assert!(mbis.shell_weights.is_empty());
    assert_eq!(mbis.shell_populations.len(), 2);
    Ok(())
}

#[test]
fn weak_interaction_analysis_builds_rdg_and_sign_lambda2_rho_grids() -> ase::Result<()> {
    let density = RegularGrid::new(
        [0.0, 0.0, 0.0],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [3, 3, 3],
        vec![1.0; 27],
    )?;

    let analysis = WeakInteractionAnalysis::from_density(&density, 1.0e-12)?;

    assert!(analysis
        .rdg
        .values()
        .iter()
        .all(|value| value.abs() < 1.0e-12));
    assert!(analysis
        .sign_lambda2_rho
        .values()
        .iter()
        .all(|value| value.abs() < 1.0e-12));
    assert_eq!(analysis.summary.low_rdg_points, 1);
    Ok(())
}

#[test]
fn weak_interaction_analysis_uses_full_grid_metric_for_skew_axes() -> ase::Result<()> {
    let axes = [[2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut values = Vec::new();
    for ix in 0..3 {
        for iy in 0..3 {
            for _iz in 0..3 {
                values.push(10.0 + 2.0 * ix as Real + iy as Real);
            }
        }
    }
    let density = RegularGrid::new([0.0, 0.0, 0.0], axes, [3, 3, 3], values)?;

    let analysis = WeakInteractionAnalysis::from_density(&density, 1.0e-12)?;

    let prefactor = 1.0 / (2.0 * (3.0 * std::f64::consts::PI.powi(2)).powf(1.0 / 3.0));
    let expected_center_rdg = prefactor / 13.0_f64.powf(4.0 / 3.0);
    assert_close(analysis.rdg.values()[13], expected_center_rdg, 1.0e-12);
    Ok(())
}

#[test]
fn weak_interaction_summary_excludes_boundary_derivative_points() -> ase::Result<()> {
    let density = RegularGrid::new(
        [0.0, 0.0, 0.0],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [5, 5, 5],
        vec![1.0; 125],
    )?;

    let analysis = WeakInteractionAnalysis::from_density(&density, 1.0e-12)?;

    assert_eq!(analysis.summary.low_rdg_points, 27);
    assert_eq!(analysis.summary.near_zero_points, 27);
    Ok(())
}

#[test]
fn excited_state_realspace_combines_orbital_density_grids_into_hole_electron_difference(
) -> ase::Result<()> {
    let orbital0 = line_grid(vec![1.0, 0.0])?;
    let orbital1 = line_grid(vec![0.0, 1.0])?;
    let state = ExcitedState {
        energy_ev: 2.0,
        oscillator_strength: Some(0.1),
        transition_dipole_au: None,
        dominant_transitions: vec![OrbitalTransition {
            spin: None,
            occupied: 0,
            virtual_orbital: 1,
            weight: 2.0,
        }],
    };

    let analysis =
        ExcitedStateRealSpace::from_orbital_density_grids(&state, &[orbital0, orbital1])?;

    assert_eq!(analysis.hole_density.values(), &[1.0, 0.0]);
    assert_eq!(analysis.electron_density.values(), &[0.0, 1.0]);
    assert_eq!(analysis.difference_density.values(), &[-1.0, 1.0]);
    assert_close(
        analysis.charge_transfer_distance_bohr.unwrap(),
        1.0,
        1.0e-12,
    );
    Ok(())
}

#[test]
fn excited_state_realspace_from_orbital_values_builds_transition_density() -> ase::Result<()> {
    let orbital0 = line_grid(vec![1.0, 1.0])?;
    let orbital1 = line_grid(vec![1.0, -1.0])?;
    let state = ExcitedState {
        energy_ev: 2.0,
        oscillator_strength: Some(0.1),
        transition_dipole_au: None,
        dominant_transitions: vec![OrbitalTransition {
            spin: None,
            occupied: 0,
            virtual_orbital: 1,
            weight: 2.0,
        }],
    };

    let analysis = ExcitedStateRealSpace::from_orbital_value_grids(&state, &[orbital0, orbital1])?;

    assert_eq!(analysis.hole_density.values(), &[1.0, 1.0]);
    assert_eq!(analysis.electron_density.values(), &[1.0, 1.0]);
    assert_eq!(
        analysis.transition_density.as_ref().unwrap().values(),
        &[1.0, -1.0]
    );
    Ok(())
}

#[test]
fn tb_calculator_evaluates_density_grid_through_cube_backend_and_reuses_singlepoint(
) -> ase::Result<()> {
    let atoms = Atoms::from_symbols_positions_bohr(&["H"], &[[0.0, 0.0, 0.0]])?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;
    let grid = RegularGrid::new(
        [0.0, 0.0, 0.0],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [1, 1, 1],
        vec![0.0],
    )?;
    calc.clear_evaluations();

    let density = calc.get_density_grid(&atoms, &grid)?;
    let density_again = calc.get_density_grid(&atoms, &grid)?;
    let esp = calc.get_electrostatic_potential_grid(&atoms, &grid, 1.0e-6)?;

    assert_eq!(calc.evaluations(), 1);
    assert_eq!(density.shape(), [1, 1, 1]);
    assert_eq!(density_again.shape(), [1, 1, 1]);
    assert_eq!(esp.shape(), [1, 1, 1]);
    assert!(density.values()[0].is_finite());
    assert!(density_again.values()[0].is_finite());
    assert!(esp.values()[0].is_finite());
    Ok(())
}
