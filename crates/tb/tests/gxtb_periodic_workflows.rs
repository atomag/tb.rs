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
        energy_tolerance: 1.0e-11,
        density_tolerance: 1.0e-9,
        max_iter: 250,
        ..ScfOptions::default()
    }
}

fn check_battery_stress(structure: mctc::io::Structure, options: ScfOptions) {
    let mut calculation = Gxtb::default().prepare(structure.clone()).unwrap();
    let result = calculation.gradient(&options).unwrap();
    assert!(result.energy.convergence.converged);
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
}

fn battery_structure(name: &str) -> mctc::io::Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap()
}

#[test]
fn periodic_gxtb_lithium_stress_is_volume_normalized() {
    check_battery_stress(lithium_structure(), derivative_options());
}

#[test]
fn periodic_gxtb_graphite_stress_is_volume_normalized() {
    check_battery_stress(battery_structure("graphite"), derivative_options());
}

#[test]
fn periodic_gxtb_lic6_seeded_stress_is_volume_normalized() {
    // A named stationary branch is sufficient for the derivative identity.
    // Default-cold nonconvergence and competing roots are recorded separately
    // in gxtb_lic6_scf_probe; this seed is not a ground-state assertion.
    let mut options = derivative_options();
    options.initial_magnetic_moments = Some(vec![1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]);
    check_battery_stress(battery_structure("lic6"), options);
}

#[test]
fn periodic_gxtb_lic12_stress_is_volume_normalized() {
    check_battery_stress(battery_structure("lic12"), derivative_options());
}

fn check_tb_aes_fixed_moments(polarized: bool) {
    use tb::xtb::gxtb::Model;
    let structure = battery_structure("lic12");
    let options = ScfOptions {
        energy_tolerance: 1.0e-11,
        density_tolerance: 1.0e-9,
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
}

#[test]
fn periodic_battery_aes_stress_matches_rank_sum() {
    check_tb_aes_fixed_moments(false);
    check_tb_aes_fixed_moments(true);
}

#[test]
fn periodic_tb3_self_image_has_zero_cartesian_response() {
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
