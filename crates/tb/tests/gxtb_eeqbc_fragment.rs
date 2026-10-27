//! Continuous EEQBC-Fragment source ownership and complete CPU variational gates.
//! The legacy EEQBC2025 constructor remains an independent compatibility control.
use mctc::io::{Element, Structure};
use nalgebra::{DMatrix, Point3};
use ndarray::Array2;
use serde_json::json;
use tb::multicharge::EeqbcFragmentSpec;
use tb::xtb::gxtb::{CpuDensityRequest, GxtbCalculation, Model};
use tb::xtb::{Gxtb, ScfOptions, StateReuse};

const ANGSTROM_BOHR: f64 = 1.0 / 0.529177210544;

fn benzene() -> Structure {
    let mut elements = Vec::with_capacity(12);
    let mut positions = Vec::with_capacity(12);
    for (element, radius) in [(Element::C, 1.40), (Element::H, 2.49)] {
        for i in 0..6 {
            let angle = std::f64::consts::PI * i as f64 / 3.0;
            elements.push(element);
            positions.push(Point3::new(radius * angle.cos() * ANGSTROM_BOHR,
                radius * angle.sin() * ANGSTROM_BOHR, 0.0));
        }
    }
    Structure::new(elements, positions).unwrap()
}

// Same idealized C-C/C-H geometry as gxtb_fragment_transferability.rs.
fn coronene() -> Structure {
    let spacing = 3.0_f64.sqrt() * 1.40;
    let mut centers = vec![(0.0, 0.0)];
    for i in 0..6 {
        let angle = std::f64::consts::PI * i as f64 / 3.0;
        centers.push((spacing * angle.cos(), spacing * angle.sin()));
    }
    let mut carbon: Vec<[f64; 2]> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for (cx, cy) in centers {
        for i in 0..6 {
            let angle = std::f64::consts::PI * (i as f64 / 3.0 + 1.0 / 6.0);
            let point = [cx + 1.40 * angle.cos(), cy + 1.40 * angle.sin()];
            let key = ((point[0] * 1e7).round() as i64, (point[1] * 1e7).round() as i64);
            if seen.insert(key) { carbon.push(point); }
        }
    }
    let mut elements = vec![Element::C; carbon.len()];
    let mut points = carbon.clone();
    for (i, point) in carbon.iter().enumerate() {
        let neighbors: Vec<usize> = carbon.iter().enumerate().filter_map(|(j, other)| {
            (i != j && (point[0] - other[0]).hypot(point[1] - other[1]) < 1.428).then_some(j)
        }).collect();
        assert!(matches!(neighbors.len(), 2 | 3));
        if neighbors.len() == 2 {
            let dx = 2.0 * point[0] - carbon[neighbors[0]][0] - carbon[neighbors[1]][0];
            let dy = 2.0 * point[1] - carbon[neighbors[0]][1] - carbon[neighbors[1]][1];
            let radius = dx.hypot(dy);
            elements.push(Element::H);
            points.push([point[0] + 1.09 * dx / radius, point[1] + 1.09 * dy / radius]);
        }
    }
    assert_eq!(carbon.len(), 24);
    assert_eq!(elements.len(), 36);
    Structure::new(elements, points.iter().map(|p|
        Point3::new(p[0] * ANGSTROM_BOHR, p[1] * ANGSTROM_BOHR, 0.0)).collect()).unwrap()
}

fn coronene_complex(charge: f64, height_angstrom: f64) -> Structure {
    let mut structure = coronene();
    structure.elements.push(Element::Lithium);
    structure.positions.push(Point3::new(3.0_f64.sqrt() * 1.40 * ANGSTROM_BOHR,
        0.0, height_angstrom * ANGSTROM_BOHR));
    structure.natoms += 1;
    structure.total_charge = charge;
    structure.num_unpaired = usize::from(charge == 0.0);
    structure
}

fn coronene_spec(charge: f64) -> EeqbcFragmentSpec {
    let mut sectors = vec![0; 36];
    sectors.push(1);
    EeqbcFragmentSpec::new(sectors, vec![0.0, charge]).unwrap()
}

fn lithium(charge: f64) -> Structure {
    let mut structure = Structure::new(vec![Element::Lithium], vec![Point3::origin()]).unwrap();
    structure.total_charge = charge;
    structure.num_unpaired = usize::from(charge == 0.0);
    structure
}

fn complex(charge: f64, height_angstrom: f64) -> Structure {
    let mut structure = benzene();
    structure.elements.push(Element::Lithium);
    structure.positions.push(Point3::new(0.0, 0.0, height_angstrom * ANGSTROM_BOHR));
    structure.natoms += 1;
    structure.total_charge = charge;
    structure.num_unpaired = usize::from(charge == 0.0);
    structure
}

fn complex_spec(charge: f64) -> EeqbcFragmentSpec {
    let mut sectors = vec![0; 12];
    sectors.push(1);
    EeqbcFragmentSpec::new(sectors, vec![0.0, charge]).unwrap()
}

fn options() -> ScfOptions {
    ScfOptions { energy_threshold: 1e-11, density_threshold: 1e-10,
        max_iterations: 250, ..ScfOptions::default() }
}

fn energy(structure: Structure, spec: EeqbcFragmentSpec) -> (f64, GxtbCalculation) {
    let mut calculation = Gxtb::default().with_eeqbc_fragment(spec).prepare(structure).unwrap();
    let result = calculation.energy(&options()).unwrap();
    assert!(result.convergence.converged && result.total.is_finite());
    (result.total, calculation)
}

fn block_error(full: &Array2<f64>, host: &Array2<f64>, atom: &Array2<f64>) -> f64 {
    let nh = host.nrows();
    let na = atom.nrows();
    assert_eq!(full.dim(), (nh + na, nh + na));
    let mut error = 0.0_f64;
    for i in 0..nh + na {
        for j in 0..nh + na {
            let expected = if i < nh && j < nh { host[[i, j]] }
                else if i >= nh && j >= nh { atom[[i - nh, j - nh]] } else { 0.0 };
            error = error.max((full[[i, j]] - expected).abs());
        }
    }
    error
}

#[test]
fn fragment_separation_rebuilds_both_bases_overlap_eht_and_acp() {
    let host = benzene();
    let host_model = Model::from_gxtb_tables_with_eeqbc_fragment(&host,
        EeqbcFragmentSpec::single(12, 0.0).unwrap()).unwrap();
    let host_prepared = host_model.prepare_pre_scf_components_with_gxtb_defaults(&host, 0.0).unwrap();
    for charge in [0.0, 1.0] {
        let atom = lithium(charge);
        let atom_model = Model::from_gxtb_tables_with_eeqbc_fragment(&atom,
            EeqbcFragmentSpec::single(1, charge).unwrap()).unwrap();
        let atom_prepared = atom_model.prepare_pre_scf_components_with_gxtb_defaults(&atom, charge).unwrap();
        for distance in [160.0, 640.0] {
            let structure = complex(charge, distance);
            let spec = complex_spec(charge);
            let model = Model::from_gxtb_tables_with_eeqbc_fragment(&structure, spec.clone()).unwrap();
            let prepared = model.prepare_pre_scf_components_with_gxtb_defaults(&structure, charge).unwrap();
            assert_eq!(prepared.eeqbc_fragment_spec.as_ref(), Some(&spec));
            assert_eq!(prepared.state.qvszp_charges(), prepared.state.eeqbc_charges());
            let q = prepared.state.eeqbc_charges();
            assert!((q[12] - charge).abs() < 1e-10);
            for (actual, expected) in q[..12].iter().zip(host_prepared.state.eeqbc_charges()) {
                assert!((actual - expected).abs() < 1e-10);
            }
            let errors = [
                ("EHT", block_error(&prepared.one_electron.h_eht, &host_prepared.one_electron.h_eht, &atom_prepared.one_electron.h_eht)),
                ("ACP", block_error(&prepared.one_electron.h_acp, &host_prepared.one_electron.h_acp, &atom_prepared.one_electron.h_acp)),
                ("H0", block_error(&prepared.one_electron.hamiltonian, &host_prepared.one_electron.hamiltonian, &atom_prepared.one_electron.hamiltonian)),
                ("S", block_error(&prepared.scf_integrals.overlap, &host_prepared.scf_integrals.overlap, &atom_prepared.scf_integrals.overlap)),
                ("S_H0", block_error(&prepared.integrals.overlap, &host_prepared.integrals.overlap, &atom_prepared.integrals.overlap)),
            ];
            for (name, error) in errors {
                assert!(error < 1e-10, "{name}: charge {charge}, R {distance}, error {error:e}");
            }
            let legacy = Model::from_gxtb_tables(&structure).unwrap()
                .prepare_pre_scf_components_with_gxtb_defaults(&structure, charge).unwrap();
            assert!((legacy.state.eeqbc_charges()[12] - q[12]).abs() > 0.04,
                "test must detect the independent legacy artificial-transfer path");
            println!("GXTB_EEQBC_FRAGMENT {}", json!({"gate":"prepared_separation",
                "charge":charge,"distance_A":distance,"Li_EEQBC":q[12],"matrix_errors":errors}));
        }
    }
}

#[test]
fn fragment_full_scf_restores_neutral_and_ionic_isolated_limits() {
    let (host_energy, _) = energy(benzene(), EeqbcFragmentSpec::single(12, 0.0).unwrap());
    for charge in [0.0, 1.0] {
        let (atom_energy, _) = energy(lithium(charge), EeqbcFragmentSpec::single(1, charge).unwrap());
        let (separated_energy, calculation) = energy(complex(charge, 640.0), complex_spec(charge));
        let residual = separated_energy - host_energy - atom_energy;
        let state = calculation.state().unwrap().unwrap();
        assert!((state.nocc - (31.0 - charge)).abs() < 1e-8);
        assert!((state.qat[0][12] - charge).abs() < 1e-7,
            "separated SCF lithium charge {}", state.qat[0][12]);
        // At this distance the charged ion/neutral benzene multipole tail is
        // below this bound; no arbitrary binding-energy offset is subtracted.
        assert!(residual.abs() < 1e-8, "charge {charge}: isolated energy residual {residual:e}");
        println!("GXTB_EEQBC_FRAGMENT {}", json!({"gate":"full_scf_separation",
            "charge":charge,"distance_A":640.0,"energy_residual_Ha":residual,
            "Li_SCF_charge":state.qat[0][12]}));
    }
}

#[test]
fn fragment_contact_allows_lithium_carbon_transfer_and_restart() {
    let structure = complex(0.0, 2.2);
    let model = Model::from_gxtb_tables_with_eeqbc_fragment(&structure, complex_spec(0.0)).unwrap();
    let prepared = model.prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0).unwrap();
    let pre_charge = prepared.state.eeqbc_charges()[12];
    assert!(pre_charge.abs() > 1e-4, "contact charge exchange was clamped");
    let (first, mut calculation) = energy(structure.clone(), complex_spec(0.0));
    let (host_energy, _) = energy(benzene(), EeqbcFragmentSpec::single(12, 0.0).unwrap());
    let (atom_energy, _) = energy(lithium(0.0), EeqbcFragmentSpec::single(1, 0.0).unwrap());
    let mut legacy = Gxtb::default().prepare(structure).unwrap();
    let legacy_energy = legacy.energy(&options()).unwrap();
    assert!(legacy_energy.convergence.converged);
    let legacy_li_charge = legacy.state().unwrap().unwrap().qat[0][12];
    let ha_ev = 27.211386245988;
    let corrected_binding = (first - host_energy - atom_energy) * ha_ev;
    let legacy_binding = (legacy_energy.total - host_energy - atom_energy) * ha_ev;
    let lithium_charge = calculation.state().unwrap().unwrap().qat[0][12];
    assert!(lithium_charge.abs() > 1e-4, "contact SCF charge exchange was clamped");
    let restart = calculation.energy(&options()).unwrap();
    assert!(restart.convergence.converged);
    assert!((restart.total - first).abs() < 1e-9);
    calculation.reset_state();
    let reset = calculation.energy(&options()).unwrap();
    assert!(reset.convergence.converged);
    assert!((reset.total - first).abs() < 1e-9);
    println!("GXTB_EEQBC_FRAGMENT {}", json!({"gate":"contact_restart",
        "distance_A":2.2,"Li_EEQBC":pre_charge,"Li_SCF_charge":lithium_charge,"energy_Ha":first,
        "legacy_Li_SCF_charge":legacy_li_charge,"legacy_binding_eV":legacy_binding,
        "fragment_binding_eV":corrected_binding,"binding_change_eV":corrected_binding-legacy_binding}));
}

#[test]
fn fragment_coronene_neutral_and_ionic_limits_rebuild_and_converge() {
    let host = coronene();
    let spec = EeqbcFragmentSpec::single(36, 0.0).unwrap();
    let model = Model::from_gxtb_tables_with_eeqbc_fragment(&host, spec.clone()).unwrap();
    let host_prepared = model.prepare_pre_scf_components_with_gxtb_defaults(&host, 0.0).unwrap();
    let (host_energy, _) = energy(host, spec);
    for charge in [0.0, 1.0] {
        let atom = lithium(charge);
        let atom_spec = EeqbcFragmentSpec::single(1, charge).unwrap();
        let model = Model::from_gxtb_tables_with_eeqbc_fragment(&atom, atom_spec.clone()).unwrap();
        let atom_prepared = model.prepare_pre_scf_components_with_gxtb_defaults(&atom, charge).unwrap();
        let (atom_energy, _) = energy(atom, atom_spec);
        let mut residuals = Vec::new();
        for distance in [640.0, 1280.0] {
            let structure = coronene_complex(charge, distance);
            let model = Model::from_gxtb_tables_with_eeqbc_fragment(&structure, coronene_spec(charge)).unwrap();
            let prepared = model.prepare_pre_scf_components_with_gxtb_defaults(&structure, charge).unwrap();
            let q = prepared.state.eeqbc_charges();
            assert!((q[36] - charge).abs() < 1e-10);
            for (actual, expected) in q[..36].iter().zip(host_prepared.state.eeqbc_charges()) {
                assert!((actual - expected).abs() < 1e-10);
            }
            let errors = [
                block_error(&prepared.one_electron.h_eht, &host_prepared.one_electron.h_eht, &atom_prepared.one_electron.h_eht),
                block_error(&prepared.one_electron.h_acp, &host_prepared.one_electron.h_acp, &atom_prepared.one_electron.h_acp),
                block_error(&prepared.one_electron.hamiltonian, &host_prepared.one_electron.hamiltonian, &atom_prepared.one_electron.hamiltonian),
                block_error(&prepared.scf_integrals.overlap, &host_prepared.scf_integrals.overlap, &atom_prepared.scf_integrals.overlap),
                block_error(&prepared.integrals.overlap, &host_prepared.integrals.overlap, &atom_prepared.integrals.overlap),
            ];
            let max_matrix_error = errors.into_iter().fold(0.0_f64, f64::max);
            assert!(max_matrix_error < 1e-10);
            let (combined_energy, calculation) = energy(structure, coronene_spec(charge));
            let state = calculation.state().unwrap().unwrap();
            assert!((state.nocc - (109.0 - charge)).abs() < 1e-8);
            assert!((state.qat[0][36] - charge).abs() < 1e-7);
            let residual = combined_energy - host_energy - atom_energy;
            residuals.push(residual);
            println!("GXTB_EEQBC_FRAGMENT {}", json!({"gate":"coronene_full_separation",
                "charge":charge,"distance_A":distance,"Li_EEQBC":q[36],
                "Li_SCF_charge":state.qat[0][36],"max_matrix_error":max_matrix_error,
                "energy_residual_Ha":residual}));
        }
        // Ion/neutral planar-host electrostatics have a leading quadrupole R^-3
        // tail. Keep raw energies and test its decay independently of the
        // asymptotic size-consistency estimate.
        assert!(residuals[1].abs() < 1e-8);
        let extrapolated = (8.0 * residuals[1] - residuals[0]) / 7.0;
        assert!(extrapolated.abs() < 1e-9, "coronene charge {charge}, extrapolated {extrapolated:e}");
        if charge == 0.0 { assert!(residuals[0].abs() < 1e-8); }
        println!("GXTB_EEQBC_FRAGMENT {}", json!({"gate":"coronene_asymptotic_energy",
            "charge":charge,"R_minus3_extrapolated_residual_Ha":extrapolated}));
    }
}

fn lih(distance: f64) -> Structure {
    Structure::new(vec![Element::Lithium, Element::H],
        vec![Point3::origin(), Point3::new(distance, 0.2, -0.1)]).unwrap()
}
fn lih_spec() -> EeqbcFragmentSpec {
    EeqbcFragmentSpec::new(vec![0, 1], vec![0.0, 0.0]).unwrap()
}
fn metric_frame(overlap: &Array2<f64>) -> Array2<f64> {
    let n = overlap.nrows();
    let matrix = DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
    let inverse = matrix.cholesky().unwrap().l().transpose().try_inverse().unwrap();
    Array2::from_shape_fn((n, n), |(i, j)| inverse[(i, j)])
}
fn rotate(frame: &Array2<f64>, angle: f64, virtual_index: usize) -> Array2<f64> {
    let mut out = frame.clone();
    let (sin, cos) = angle.sin_cos();
    for row in 0..frame.nrows() {
        out[[row, 0]] = cos * frame[[row, 0]] + sin * frame[[row, virtual_index]];
        out[[row, virtual_index]] = -sin * frame[[row, 0]] + cos * frame[[row, virtual_index]];
    }
    out
}
fn one_electron_density(frame: &Array2<f64>) -> Array2<f64> {
    Array2::from_shape_fn((frame.nrows(), frame.nrows()), |(i, j)| frame[[i, 0]] * frame[[j, 0]])
}
fn orbital_gradient(frame: &Array2<f64>, fock: &Array2<f64>, virtual_index: usize) -> f64 {
    let n = frame.nrows();
    let mut value = 0.0;
    for i in 0..n { for j in 0..n {
        value += 2.0 * frame[[i, 0]] * fock[[i, j]] * frame[[j, virtual_index]];
    }}
    value
}

#[test]
fn fragment_complete_energy_fock_hessian_keeps_the_same_charge_source() {
    let calculation = Gxtb::default().with_eeqbc_fragment(lih_spec()).prepare(lih(3.2)).unwrap();
    let frame = metric_frame(calculation.overlap().unwrap());
    let p = one_electron_density(&frame);
    let center = calculation.evaluate_cpu_density(&[p.clone(), p.clone()], &options(),
        CpuDensityRequest::EnergyAndFock).unwrap();
    assert!((center.energy_terms.values().sum::<f64>() - center.total_energy).abs() < 1e-10);
    let mut max_gradient_error = 0.0_f64;
    let mut max_curvature_error = 0.0_f64;
    for virtual_index in [1, 2] {
        for weights in [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]] {
            let analytic: f64 = (0..2).map(|spin| weights[spin]
                * orbital_gradient(&frame, &center.fock.as_ref().unwrap()[spin], virtual_index)).sum();
            for h in [2e-4, 1e-4] {
                let plus_frames = weights.map(|w| rotate(&frame, w * h, virtual_index));
                let minus_frames = weights.map(|w| rotate(&frame, -w * h, virtual_index));
                let plus = calculation.evaluate_cpu_density(&plus_frames.map(|f| one_electron_density(&f)),
                    &options(), CpuDensityRequest::EnergyAndFock).unwrap();
                let minus = calculation.evaluate_cpu_density(&minus_frames.map(|f| one_electron_density(&f)),
                    &options(), CpuDensityRequest::EnergyAndFock).unwrap();
                let fd = (plus.total_energy - minus.total_energy) / (2.0 * h);
                let ep2 = (plus.total_energy - 2.0 * center.total_energy + minus.total_energy) / (h * h);
                let gp: f64 = (0..2).map(|spin| weights[spin] * orbital_gradient(
                    &rotate(&frame, weights[spin] * h, virtual_index),
                    &plus.fock.as_ref().unwrap()[spin], virtual_index)).sum();
                let gm: f64 = (0..2).map(|spin| weights[spin] * orbital_gradient(
                    &rotate(&frame, -weights[spin] * h, virtual_index),
                    &minus.fock.as_ref().unwrap()[spin], virtual_index)).sum();
                let fp2 = (gp - gm) / (2.0 * h);
                max_gradient_error = max_gradient_error.max((fd - analytic).abs());
                max_curvature_error = max_curvature_error.max((ep2 - fp2).abs());
                assert!((fd - analytic).abs() < 2e-6, "Fock {fd:e} versus energy {analytic:e}");
                assert!((ep2 - fp2).abs() < 2e-4, "Hessian {fp2:e} versus energy {ep2:e}");
            }
        }
    }
    assert!(calculation.state().unwrap().is_none());
    println!("GXTB_EEQBC_FRAGMENT {}", json!({"gate":"complete_energy_fock_hessian",
        "max_gradient_error":max_gradient_error,"max_curvature_error":max_curvature_error}));
}

#[test]
fn fragment_full_gradient_and_geometry_rebuild_are_consistent() {
    gradient_rebuild_check(0.0);
}

#[test]
fn fragment_charged_full_gradient_includes_local_descriptor_response() {
    gradient_rebuild_check(1.0);
}

fn gradient_rebuild_check(charge: f64) {
    let mut structure = lih(3.2);
    structure.total_charge = charge;
    structure.num_unpaired = usize::from(charge == 1.0);
    let spec = EeqbcFragmentSpec::new(vec![0, 1], vec![charge, 0.0]).unwrap();
    let method = Gxtb::default().with_eeqbc_fragment(spec);
    let mut calculation = method.clone().prepare(structure.clone()).unwrap();
    let center = calculation.gradient(&options()).unwrap();
    assert!(center.energy.convergence.converged);
    let mut max_error = 0.0_f64;
    let mut max_curvature_error = 0.0_f64;
    for step in [2e-4, 1e-4] {
        let mut displaced = structure.clone();
        displaced.positions[1].x += step;
        calculation.replace_structure(displaced.clone(), StateReuse::Reset).unwrap();
        assert!(calculation.state().unwrap().is_none());
        let plus = calculation.gradient(&options()).unwrap();
        let fresh = method.clone().prepare(displaced).unwrap().energy(&options()).unwrap();
        assert!(plus.energy.convergence.converged && fresh.convergence.converged);
        assert!((plus.energy.total - fresh.total).abs() < 1e-11);
        let mut displaced = structure.clone();
        displaced.positions[1].x -= step;
        calculation.replace_structure(displaced.clone(), StateReuse::Preserve).unwrap();
        let minus = calculation.gradient(&options()).unwrap();
        let fresh_minus = method.clone().prepare(displaced).unwrap().energy(&options()).unwrap();
        assert!(minus.energy.convergence.converged && fresh_minus.convergence.converged);
        assert!((minus.energy.total - fresh_minus.total).abs() < 1e-11);
        let fd = (plus.energy.total - minus.energy.total) / (2.0 * step);
        let energy_curvature = (plus.energy.total - 2.0 * center.energy.total
            + minus.energy.total) / (step * step);
        let gradient_curvature = (plus.gradient[[1, 0]] - minus.gradient[[1, 0]]) / (2.0 * step);
        let curvature_error = (energy_curvature - gradient_curvature).abs();
        max_curvature_error = max_curvature_error.max(curvature_error);
        assert!(curvature_error < 2e-4,
            "nuclear directional curvature from energy {energy_curvature:e}, gradient {gradient_curvature:e}");
        let error = (fd - center.gradient[[1, 0]]).abs();
        max_error = max_error.max(error);
        assert!(error < 2e-6, "full nuclear gradient {} versus finite difference {fd}",
            center.gradient[[1, 0]]);
    }
    println!("GXTB_EEQBC_FRAGMENT {}", json!({"gate":"full_gradient_rebuild",
        "charge":charge,"gradient_Ha_per_Bohr":center.gradient[[1,0]],"max_error":max_error,
        "max_nuclear_directional_curvature_error":max_curvature_error}));
}
