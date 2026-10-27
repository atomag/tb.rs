use mctc::io::Structure;
use nalgebra::Matrix3;
use std::fs::File;
use std::io::Cursor;
use std::path::PathBuf;

use mctc::io::{read_poscar, CoordinateUnit};
use tb::xtb::{Gxtb, ScfOptions};

fn nacl_structure() -> mctc::io::Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/pbc_o12/nacl_rocksalt/NaCl.poscar");
    read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap()
}

fn gxtb_engrad(structure: &mctc::io::Structure) -> (f64, ndarray::Array2<f64>) {
    let mut calculation = Gxtb::default().prepare(structure.clone()).unwrap();
    let result = calculation.gradient(&ScfOptions::default()).unwrap();
    assert!(result.energy.convergence.converged);
    (result.energy.total, result.gradient)
}

fn lithium_structure() -> mctc::io::Structure {
    // A nonzero-pressure, two-atom cell also exposes the old binary writer's
    // invalid practice of constructing a stress matrix from atom gradients.
    let poscar = "bcc Li\n1.0\n3.47327168258 0 0\n0 3.47327168258 0\n0 0 3.47327168258\nLi\n2\nDirect\n0 0 0\n0.5 0.5 0.5\n";
    read_poscar(Cursor::new(poscar), CoordinateUnit::Angstrom).unwrap()
}

fn derivative_options() -> ScfOptions {
    ScfOptions {
        energy_threshold: 1.0e-11,
        density_threshold: 1.0e-9,
        max_iterations: 250,
        ..ScfOptions::default()
    }
}

fn strained(structure: &Structure, direction: &Matrix3<f64>, eps: f64) -> Structure {
    let deformation = Matrix3::identity() + direction * eps;
    let mut result = structure.clone();
    for position in &mut result.positions {
        position.coords = deformation * position.coords;
    }
    result.lattice = Some(mctc::io::Lattice::new(
        deformation * structure.lattice.as_ref().unwrap().vectors,
    ));
    result
}

fn strain_directions() -> Vec<Matrix3<f64>> {
    let mut result = vec![Matrix3::identity()];
    for row in 0..3 {
        for col in row..3 {
            let mut direction = Matrix3::zeros();
            if row == col {
                direction[(row, col)] = 1.0;
            } else {
                direction[(row, col)] = 0.5;
                direction[(col, row)] = 0.5;
            }
            result.push(direction);
        }
    }
    result
}

fn check_battery_stress(structure: Structure, options: ScfOptions) {
    let mut calculation = Gxtb::default().prepare(structure.clone()).unwrap();
    let result = calculation.gradient(&options).unwrap();
    assert!(result.energy.convergence.converged);
    let restart = calculation.state().unwrap().unwrap().clone();
    let sigma = result.deformation_derivative.as_ref().unwrap();
    let volume = structure
        .lattice
        .as_ref()
        .unwrap()
        .vectors
        .determinant()
        .abs();
    let stress = result.stress.as_ref().unwrap();
    for row in 0..3 {
        for col in 0..3 {
            assert!((stress[[row, col]] * volume - sigma[[row, col]]).abs() < 1.0e-12);
        }
    }
    // The step sweep in the accompanying investigation records small stencil-dependent
    // discontinuities in graphite/LiC6 at larger steps. These two refined
    // stencils converge without loosening the 2e-5 Ha derivative tolerance.
    // Each trial has fresh geometry/work; a copied converged electronic guess
    // keeps zero-temperature LiC6 on the same SCF branch.
    for (index, direction) in strain_directions().iter().enumerate() {
        let analytic = (0..3)
            .flat_map(|row| (0..3).map(move |col| sigma[[row, col]] * direction[(row, col)]))
            .sum::<f64>();
        let mut previous_fd: Option<f64> = None;
        for step in [1.25e-5, 6.25e-6] {
            let energy = |sign: f64| {
                let mut calc = Gxtb::default()
                    .prepare(strained(&structure, direction, sign * step))
                    .unwrap();
                calc.replace_state(restart.clone()).unwrap();
                let value = calc.energy(&options).unwrap();
                assert!(value.convergence.converged);
                value.total
            };
            let fd = (energy(1.0) - energy(-1.0)) / (2.0 * step);
            let error = (analytic - fd).abs();
            eprintln!("BATTERY_STRESS nat={} direction={index} h={step:e} analytic={analytic:.12e} fd={fd:.12e} error={error:.6e}", structure.natoms);
            assert!(error < 2.0e-5);
            if let Some(previous) = previous_fd {
                assert!((fd - previous).abs() < 2.0e-5);
            }
            previous_fd = Some(fd);
            if index == 0 {
                assert!(fd.abs() > 1.0e-3, "nonzero isotropic strain derivative");
            }
        }
    }
}

fn battery_structure(name: &str) -> mctc::io::Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap()
}

#[test]
fn periodic_gxtb_lithium_stress_matches_energy_strain_derivative() {
    check_battery_stress(lithium_structure(), derivative_options());
}

#[test]
fn periodic_gxtb_graphite_stress_matches_energy_strain_derivative() {
    check_battery_stress(battery_structure("graphite"), derivative_options());
}

#[test]
fn periodic_gxtb_lic6_seeded_stress_matches_energy_strain_derivative() {
    // A named stationary branch is sufficient for the derivative identity.
    // Default-cold nonconvergence and competing roots are recorded separately
    // in gxtb_lic6_scf_probe; this seed is not a ground-state assertion.
    let mut options = derivative_options();
    options.initial_magnetic_moments = Some(vec![1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]);
    check_battery_stress(battery_structure("lic6"), options);
}

#[test]
fn periodic_gxtb_lic12_stress_matches_energy_strain_derivative() {
    check_battery_stress(battery_structure("lic12"), derivative_options());
}

#[test]
fn periodic_battery_cartesian_gradients_match_energy() {
    let mut worst_error = 0.0_f64;
    for name in ["graphite", "lic12"] {
        let mut structure = battery_structure(name);
        structure.positions[1].z += 0.05;
        let options = ScfOptions {
            energy_threshold: 1.0e-11,
            density_threshold: 1.0e-9,
            ..ScfOptions::default()
        };
        let mut calc = Gxtb::default().prepare(structure.clone()).unwrap();
        let result = calc.gradient(&options).unwrap();
        assert!(result.energy.convergence.converged);
        let restart = calc.state().unwrap().unwrap().clone();
        for axis in [0, 2] {
            for h in [5.0e-4, 2.5e-4] {
                let energy = |sign: f64| {
                    let mut displaced = structure.clone();
                    displaced.positions[1][axis] += sign * h;
                    let mut trial = Gxtb::default().prepare(displaced).unwrap();
                    trial.replace_state(restart.clone()).unwrap();
                    let e = trial.energy(&options).unwrap();
                    assert!(e.convergence.converged);
                    e.total
                };
                let fd = (energy(1.0) - energy(-1.0)) / (2.0 * h);
                let analytic = result.gradient[[1, axis]];
                eprintln!("FORCE_CHECK cell={name} axis={axis} h={h:e} analytic={analytic:.12e} fd={fd:.12e} error={:.6e}", (analytic-fd).abs());
                worst_error = worst_error.max((analytic - fd).abs());
            }
        }
    }
    assert!(worst_error < 2.0e-5);
}

fn check_tb_aes_fixed_moments(polarized: bool) {
    use tb::xtb::gxtb::Model;
    use tb::xtb::singlepoint::gxtb_tb_aes_response_from_accepted_moments;
    let structure = battery_structure("lic12");
    let options = ScfOptions {
        energy_threshold: 1.0e-11,
        density_threshold: 1.0e-9,
        ..ScfOptions::default()
    };
    let mut calc = Gxtb::default().prepare(structure.clone()).unwrap();
    assert!(calc.energy(&options).unwrap().convergence.converged);
    let mut stress_wfn = calc.state().unwrap().unwrap().clone();
    if polarized {
        stress_wfn.qat[0][0] += 0.2;
        stress_wfn.qsh[0][0] += 0.2;
        for atom in 0..structure.natoms {
            stress_wfn.dpat[0][[0, atom]] += 0.1;
        }
        stress_wfn.qpat[0][[0, 0]] += 0.3; // Nonzero trace exposes the SQ zero mode.
    }
    let wfn = &stress_wfn;
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let components = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let aes_owner = model
        .aes_from_pre_scf_state_with_gxtb_defaults(&structure, &components.state)
        .unwrap();
    let ranks = aes_owner
        .periodic_rank_gradient_sigma_and_scale_adjoints(
            &structure,
            wfn.qat[0].as_slice().unwrap(),
            &wfn.dpat[0],
            &wfn.qpat[0],
        )
        .unwrap();
    let mut aggregate_gradient = ndarray::Array2::zeros((structure.natoms, 3));
    let mut aggregate_sigma = ndarray::Array2::zeros((3, 3));
    aes_owner
        .gradient_sigma_into(
            &structure,
            wfn.qat[0].as_slice().unwrap(),
            &wfn.dpat[0],
            &wfn.qpat[0],
            &mut aggregate_gradient,
            &mut aggregate_sigma,
        )
        .unwrap();
    for row in 0..3 {
        for col in 0..3 {
            let rank_sum = ranks
                .sigma
                .iter()
                .map(|sigma| sigma[[row, col]])
                .sum::<f64>();
            assert!((aggregate_sigma[[row, col]] - rank_sum).abs() < 1.0e-10);
        }
    }
    let response = gxtb_tb_aes_response_from_accepted_moments(
        &structure,
        &model,
        &components,
        &wfn.qat[0],
        &wfn.qsh[0],
        &wfn.dpat[0],
        &wfn.qpat[0],
    )
    .unwrap();
    let analytic: Vec<f64> = [
        &response.tb1,
        &response.tb2,
        &response.tb3,
        &response.tb4,
        &response.aes_charge_dipole,
        &response.aes_dipole_dipole,
        &response.aes_charge_quadrupole,
        &response.aes_dipole_quadrupole,
        &response.aes_quadrupole_quadrupole,
    ]
    .iter()
    .map(|c| (0..3).map(|i| c.sigma[[i, i]]).sum())
    .collect();
    let scalar = |eps: f64| {
        let mut strained = structure.clone();
        for p in &mut strained.positions {
            p.coords *= 1.0 + eps;
        }
        strained.lattice.as_mut().unwrap().vectors *= 1.0 + eps;
        let model = Model::from_gxtb_tables(&strained).unwrap();
        let comp = model
            .prepare_pre_scf_components_with_gxtb_defaults(&strained, 0.0)
            .unwrap();
        let mut shell = model
            .shell_tb_runtime_from_pre_scf_state(&strained, &comp.acp_basis, &comp.state)
            .unwrap();
        let tb = shell.energy(&comp.acp_basis, wfn).unwrap();
        let aes = model
            .aes_from_pre_scf_state_with_gxtb_defaults(&strained, &comp.state)
            .unwrap()
            .energy_terms(
                &strained,
                wfn.qat[0].as_slice().unwrap(),
                &wfn.dpat[0],
                &wfn.qpat[0],
            )
            .unwrap();
        [
            tb.first_order_onsite + tb.first_order_offsite,
            tb.second_order,
            tb.third_order,
            tb.fourth_order,
            aes.charge_dipole,
            aes.dipole_dipole,
            aes.charge_quadrupole,
            aes.dipole_quadrupole,
            aes.quadrupole_quadrupole,
        ]
    };
    let h = 2.5e-5;
    let plus = scalar(h);
    let minus = scalar(-h);
    let mut max_error = 0.0_f64;
    for i in 0..9 {
        let fd = (plus[i] - minus[i]) / (2.0 * h);
        max_error = max_error.max((analytic[i] - fd).abs());
        eprintln!(
            "TB_AES_STRAIN term={i} analytic={:.12e} fd={fd:.12e} error={:.6e}",
            analytic[i],
            analytic[i] - fd
        );
    }
    assert!(max_error < 2.0e-5);
}

#[test]
fn periodic_battery_tb_aes_stress_matches_fixed_moments() {
    check_tb_aes_fixed_moments(false);
    check_tb_aes_fixed_moments(true);
}

#[test]
fn periodic_gxtb_lithium_stress_matches_fresh_scf_energy() {
    let structure = lithium_structure();
    let options = derivative_options();
    let mut calc = Gxtb::default().prepare(structure.clone()).unwrap();
    let result = calc.gradient(&options).unwrap();
    assert!(result.energy.convergence.converged);
    let sigma = result.deformation_derivative.unwrap();
    let analytic = (0..3).map(|i| sigma[[i, i]]).sum::<f64>();
    for h in [1.0e-4, 5.0e-5] {
        let energy = |eps: f64| {
            let mut trial = Gxtb::default()
                .prepare(strained(&structure, &Matrix3::identity(), eps))
                .unwrap();
            let e = trial.energy(&options).unwrap();
            assert!(e.convergence.converged);
            e.total
        };
        let fd = (energy(h) - energy(-h)) / (2.0 * h);
        assert!((analytic - fd).abs() < 2.0e-5);
    }
}

#[test]
fn periodic_h0_anisotropy_field_stress_matches_its_scalar() {
    use tb::xtb::h0::{gxtb_h0_anisotropy_field, gxtb_h0_anisotropy_field_gradient};
    let structure = battery_structure("lic12");
    let adjoint = ndarray::Array2::from_shape_fn((structure.natoms, 3), |(atom, axis)| {
        0.13 * ((atom * 3 + axis + 1) as f64).sin()
    });
    let response = gxtb_h0_anisotropy_field_gradient(&structure, adjoint.view()).unwrap();
    let step = 1.0e-5;
    let mut maximum_fd = 0.0_f64;
    let mut maximum_error = 0.0_f64;
    for row in 0..3 {
        for col in 0..3 {
            let energy = |sign: f64| {
                let mut strained = structure.clone();
                for position in &mut strained.positions {
                    position[row] += sign * step * position[col];
                }
                let original = structure.lattice.as_ref().unwrap().vectors;
                for k in 0..3 {
                    strained.lattice.as_mut().unwrap().vectors[(row, k)] +=
                        sign * step * original[(col, k)];
                }
                let field = gxtb_h0_anisotropy_field(&strained).unwrap();
                field
                    .iter()
                    .zip(adjoint.iter())
                    .map(|(f, a)| f * a)
                    .sum::<f64>()
            };
            let fd = (energy(1.0) - energy(-1.0)) / (2.0 * step);
            let analytic = response.sigma[[row, col]];
            maximum_fd = maximum_fd.max(fd.abs());
            maximum_error = maximum_error.max((analytic - fd).abs());
            eprintln!("H0_FIELD_SIGMA row={row} col={col} analytic={analytic:.12e} fd={fd:.12e}");
        }
    }
    assert!(maximum_fd > 1.0e-4, "nonzero field strain response");
    assert!(maximum_error < 1.0e-8);
}

#[test]
fn periodic_tb3_self_image_stress_matches_its_scalar() {
    use ndarray::{array, Array3};
    use tb::basis::BasisSet;
    use tb::xtb::gxtb::charge::Expansion;
    let structure = read_poscar(
        Cursor::new("one carbon\n1.0\n3.0 0 0\n0 3.0 0\n0 0 3.0\nC\n1\nDirect\n0 0 0\n"),
        CoordinateUnit::Angstrom,
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let translations = array![
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [-4.0, 0.0, 0.0],
        [0.0, 4.0, 0.0],
        [0.0, -4.0, 0.0],
        [0.0, 0.0, 4.0],
        [0.0, 0.0, -4.0]
    ];
    let qsh = ndarray::Array1::from_elem(basis.nsh, 0.25);
    let qat = array![qsh.sum()];
    let dcndr = Array3::zeros((3, 1, 1));
    for cn_response in [false, true] {
        let mut dcndl = Array3::zeros((3, 3, 1));
        if cn_response {
            dcndl[[0, 0, 0]] = 0.4;
            dcndl[[1, 1, 0]] = 0.2;
            dcndl[[2, 2, 0]] = -0.1;
        }
        let mut runtime = Expansion::from_gxtb_tables_with_translations(
            &structure,
            &basis,
            &[3.1],
            translations.view(),
        )
        .unwrap();
        let response = runtime
            .fixed_charge_explicit_gradient_with_cn_lattice_derivatives(
                &structure,
                &basis,
                &[3.1],
                dcndr.view(),
                dcndl.view(),
                qat.view(),
                qsh.view(),
            )
            .unwrap();
        assert!(
            response.third_order.iter().all(|v| v.abs() < 1.0e-14),
            "self images have zero Cartesian response"
        );
        let analytic = (0..3)
            .map(|i| response.third_order_sigma[[i, i]])
            .sum::<f64>();
        let energy = |eps: f64| {
            let mut strained = structure.clone();
            strained.lattice.as_mut().unwrap().vectors *= 1.0 + eps;
            let moved_images = &translations * (1.0 + eps);
            let cn = 3.1 + eps * (0..3).map(|i| dcndl[[i, i, 0]]).sum::<f64>();
            let displaced = Expansion::from_gxtb_tables_with_translations(
                &strained,
                &basis,
                &[cn],
                moved_images.view(),
            )
            .unwrap();
            displaced
                .third_order()
                .energy(&basis, qat.view(), qsh.view())
                .unwrap()
        };
        let step = 1.0e-5;
        let finite_difference = (energy(step) - energy(-step)) / (2.0 * step);
        eprintln!(
            "TB3_SELF_IMAGE cn={cn_response} analytic={analytic:.12e} fd={finite_difference:.12e}"
        );
        assert!(
            finite_difference.abs() > 1.0e-6,
            "nonzero self-image strain response"
        );
        assert!((analytic - finite_difference).abs() < 1.0e-10);
    }
}

#[test]
fn periodic_gxtb_is_invariant_to_integer_lattice_translation() {
    let reference = nacl_structure();
    let mut translated = reference.clone();
    let lattice_vector = translated.lattice.as_ref().unwrap().vectors.column(0);
    translated.positions[0].coords -= lattice_vector;

    let (reference_energy, reference_gradient) = gxtb_engrad(&reference);
    let (translated_energy, translated_gradient) = gxtb_engrad(&translated);
    let energy_error = (translated_energy - reference_energy).abs();
    let gradient_error = translated_gradient
        .iter()
        .zip(reference_gradient.iter())
        .map(|(translated, reference)| (translated - reference).abs())
        .fold(0.0_f64, f64::max);

    assert!(
        energy_error <= 1.0e-9 && gradient_error <= 1.0e-8,
        "integer lattice translation changed g-xTB: energy={energy_error:.16e}, gradient={gradient_error:.16e}"
    );
}
