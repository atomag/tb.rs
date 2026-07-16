use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::array;
use tb::multicharge::eeqbc2025::{
    Eeqbc2025AssemblyInput, Eeqbc2025ElementParameters, Eeqbc2025GlobalParameters, Eeqbc2025Input,
    Eeqbc2025Model, Eeqbc2025Parameters, Eeqbc2025SolveInput, Eeqbc2025StateInput,
};

const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_620_440_4;

fn water_structure() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 1.4, 1.1),
            Point3::new(0.0, -1.4, 1.1),
        ],
    )
    .unwrap()
}

fn gxtb_water_structure_bohr() -> (Structure, ndarray::Array2<f64>) {
    let positions = array![
        [0.0, 0.0, 0.0],
        [
            0.7586020000 * BOHR_PER_ANGSTROM,
            0.0,
            0.5042840000 * BOHR_PER_ANGSTROM
        ],
        [
            -0.7586020000 * BOHR_PER_ANGSTROM,
            0.0,
            0.5042840000 * BOHR_PER_ANGSTROM
        ],
    ];
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        positions
            .rows()
            .into_iter()
            .map(|row| Point3::new(row[0], row[1], row[2]))
            .collect(),
    )
    .unwrap();
    (structure, positions)
}

#[test]
fn eeqbc2025_model_allocates_decompiled_work_buffers() {
    let structure = water_structure();
    let model = Eeqbc2025Model::from_structure(&structure).unwrap();
    let cache = model.new_cache();

    assert_eq!(model.atomic_numbers(), &[8, 1, 1]);
    assert_eq!(cache.xvec.len(), 4);
    assert_eq!(cache.charges.len(), 3);
    assert_eq!(cache.potential.len(), 3);
    assert_eq!(cache.amat.dim(), (4, 4));
    assert_eq!(cache.cmat.dim(), (4, 4));
}

#[test]
fn eeqbc2025_default_parameters_match_multicharge_spot_values() {
    let parameters = Eeqbc2025Parameters::multicharge_2025();
    assert_eq!(parameters.elements.len(), 103);

    assert_close(parameters.global.radius_cn_scale, 0.14);
    assert_close(parameters.global.bond_capacity_decay, 0.60);
    assert_close(parameters.global.coordination_cutoff, 25.0);
    assert_close(parameters.global.coordination_steepness, 2.0);
    assert_close(parameters.global.coordination_norm_exp, 0.75);

    let h = parameters.element(1).unwrap();
    assert_close(h.electronegativity, 1.7500687479);
    assert_close(h.hardness, 0.3572813340);
    assert_close(h.radius, 0.4537866920);
    assert_close(h.electronegativity_cn, 1.3415783494);
    assert_close(h.electronegativity_charge, 0.7122604774);
    assert_close(h.hardness_charge, 1.8222099473);
    assert_close(h.capacitance, 3.4358731613);
    assert_close(h.covalent_radius, 0.5 * 1.1980006149);
    assert_close(h.average_coordination_number, 0.3921100000);
    assert_close(h.vdw_radius_scale, 1.0);

    let o = parameters.element(8).unwrap();
    assert_close(o.electronegativity, 2.0295674708);
    assert_close(o.hardness, -0.9048085573);
    assert_close(o.radius, 0.3482853216);
    assert_close(o.electronegativity_cn, 0.7131712513);
    assert_close(o.electronegativity_charge, 0.8994075937);
    assert_close(o.hardness_charge, 0.4134119032);
    assert_close(o.capacitance, 5.3394223720);
    assert_close(o.covalent_radius, 0.5 * 2.6466398902);
    assert_close(o.average_coordination_number, 0.8718100000);
    assert_close(o.vdw_radius_scale, 1.0);
}

#[test]
fn eeqbc2025_gxtb_parameters_match_binary_spot_values() {
    let parameters = Eeqbc2025Parameters::gxtb_2025();
    assert_eq!(parameters.elements.len(), 103);

    assert_close(parameters.global.radius_cn_scale, 0.30);
    assert_close(parameters.global.bond_capacity_decay, 0.75);
    assert_close(parameters.global.coordination_cutoff, 25.0);
    assert_close(parameters.global.coordination_steepness, 2.0);
    assert_close(parameters.global.coordination_norm_exp, 0.75);

    let h = parameters.element(1).unwrap();
    assert_close(h.electronegativity, 1.5191499066);
    assert_close(h.hardness, 9.0582061511);
    assert_close(h.radius, 0.9839410084);
    assert_close(h.electronegativity_cn, 4.4968302538);
    assert_close(h.electronegativity_charge, 1.3303531125);
    assert_close(h.hardness_charge, 0.0);
    assert_close(h.capacitance, 2.5216276196);
    assert_close(h.covalent_radius, 0.5436839451);
    assert_close(h.average_coordination_number, 0.3921100000);
    assert_close(h.vdw_radius_scale, 1.0);

    let o = parameters.element(8).unwrap();
    assert_close(o.electronegativity, 1.9680353460);
    assert_close(o.hardness, -0.5638967716);
    assert_close(o.radius, 0.2531042155);
    assert_close(o.electronegativity_cn, 1.6642055948);
    assert_close(o.electronegativity_charge, 1.7424233175);
    assert_close(o.hardness_charge, 0.0);
    assert_close(o.capacitance, 7.3478606982);
    assert_close(o.covalent_radius, 1.2735583239);
    assert_close(o.average_coordination_number, 0.8718100000);
    assert_close(o.vdw_radius_scale, 1.08);
}

/// Older standalone g-xTB `.eeq` / open multicharge-2025 water charges.
///
/// This is **not** production `xtb --gxtb` binary EEQBC ownership. Production
/// uses `Eeqbc2025Parameters::gxtb_2025()` (closed binary scalar helpers). The
/// external `ref/g-xtb/parameters/.eeq` file is from an older gxtb release and
/// tracks open multicharge-2025 for reference tests only.
#[test]
fn eeqbc2025_water_state_and_charges_match_older_gxtb_eeq_multicharge_table() {
    let (structure, positions) = gxtb_water_structure_bohr();
    let translations = array![[0.0, 0.0, 0.0]];
    let reference_charges = [-0.2902287581598819, 0.14511437907994093, 0.1451143790799409];
    let reference_cn = [1.2722404940104453, 0.6361389677945523, 0.6361389677945523];
    let reference_qloc = [
        -0.3963764353198371,
        0.19818821765991854,
        0.19818821765991854,
    ];
    let reference_cmat = array![
        [
            4.886672630154544,
            -2.443336315077272,
            -2.443336315077272,
            0.0
        ],
        [
            -2.443336315077272,
            3.8005653529100867,
            -1.3572290378328147,
            0.0
        ],
        [
            -2.443336315077272,
            -1.3572290378328147,
            3.8005653529100867,
            0.0
        ],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let reference_xvec = array![
        -3.5343800709342554,
        1.7671900354671275,
        1.7671900354671273,
        0.0
    ];
    let reference_amat = array![
        [
            9.726226190800215,
            -1.4193941094394338,
            -1.4193941094394338,
            1.0
        ],
        [
            -1.4193941094394338,
            11.877085479917822,
            -0.47338042662618024,
            1.0
        ],
        [
            -1.4193941094394338,
            -0.47338042662618024,
            11.877085479917822,
            1.0
        ],
        [1.0, 1.0, 1.0, 0.0],
    ];
    let model = Eeqbc2025Model::from_structure(&structure).unwrap();
    let mut cache = model.new_cache();

    model
        .solve_charges(
            Eeqbc2025SolveInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &Eeqbc2025Parameters::multicharge_2025(),
            &mut cache,
        )
        .unwrap();

    assert_array_close(
        cache.coordination_numbers.as_slice().unwrap(),
        &reference_cn,
        2.0e-14,
        "CN",
    );
    assert_array_close(
        cache.local_charges.as_slice().unwrap(),
        &reference_qloc,
        2.0e-14,
        "qloc",
    );
    assert_array_close(
        cache.cmat.as_slice().unwrap(),
        reference_cmat.as_slice().unwrap(),
        2.0e-12,
        "cmat",
    );
    assert_array_close(
        cache.xvec.as_slice().unwrap(),
        reference_xvec.as_slice().unwrap(),
        2.0e-12,
        "xvec",
    );
    assert_array_close(
        cache.amat.as_slice().unwrap(),
        reference_amat.as_slice().unwrap(),
        2.0e-12,
        "amat",
    );

    for (idx, (&actual, &expected)) in cache
        .charges
        .iter()
        .zip(reference_charges.iter())
        .enumerate()
    {
        assert!(
            (actual - expected).abs() < 2.0e-12,
            "released g-xTB water EEQBC charge {idx}: actual={actual:.16e}, expected={expected:.16e}"
        );
    }
}

#[test]
fn eeqbc2025_actinide_charges_match_ref_multicharge_unit_fixture() {
    let atomic_numbers = [
        87_u8, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103,
    ];
    let structure = Structure::new(
        atomic_numbers
            .iter()
            .map(|&number| Element::from_atomic_number(number).unwrap())
            .collect(),
        vec![
            Point3::new(0.98692316414074, 6.12727238368797, -6.67861597188102),
            Point3::new(3.63898862390869, 5.12109301182962, 3.01908613326278),
            Point3::new(5.14503571563551, -3.97172984617710, 3.82011791828867),
            Point3::new(6.71986847575494, 1.71382138402812, 3.92749159076307),
            Point3::new(4.13783589704826, -2.10695793491818, 0.19753203068899),
            Point3::new(8.97685097698326, -3.08813636191844, -4.45568615593938),
            Point3::new(12.5486412940776, -1.77128765259458, 0.59261498922861),
            Point3::new(7.82051475868325, -3.97159756604558, -0.53637703616916),
            Point3::new(-0.43444574624893, -1.69696511583960, -1.65898182093050),
            Point3::new(-4.71270645149099, -0.11534827468942, 2.84863373521297),
            Point3::new(-2.52061680335614, 1.82937752749537, -2.10366982879172),
            Point3::new(0.13551154616576, 7.99805359235043, -1.55508522619903),
            Point3::new(3.91594542499717, -1.72975169129597, -5.07944366756113),
            Point3::new(-1.03393930231679, 4.69307230054046, 0.02656940927472),
            Point3::new(6.20675384557240, 4.24490721493632, -0.71004195169885),
            Point3::new(7.04586341131562, 5.20053667939076, -7.51972863675876),
            Point3::new(2.01082807362334, 1.34838807211157, -4.70482633508447),
        ],
    )
    .unwrap();
    let positions = array![
        [0.98692316414074, 6.12727238368797, -6.67861597188102],
        [3.63898862390869, 5.12109301182962, 3.01908613326278],
        [5.14503571563551, -3.97172984617710, 3.82011791828867],
        [6.71986847575494, 1.71382138402812, 3.92749159076307],
        [4.13783589704826, -2.10695793491818, 0.19753203068899],
        [8.97685097698326, -3.08813636191844, -4.45568615593938],
        [12.5486412940776, -1.77128765259458, 0.59261498922861],
        [7.82051475868325, -3.97159756604558, -0.53637703616916],
        [-0.43444574624893, -1.69696511583960, -1.65898182093050],
        [-4.71270645149099, -0.11534827468942, 2.84863373521297],
        [-2.52061680335614, 1.82937752749537, -2.10366982879172],
        [0.13551154616576, 7.99805359235043, -1.55508522619903],
        [3.91594542499717, -1.72975169129597, -5.07944366756113],
        [-1.03393930231679, 4.69307230054046, 0.02656940927472],
        [6.20675384557240, 4.24490721493632, -0.71004195169885],
        [7.04586341131562, 5.20053667939076, -7.51972863675876],
        [2.01082807362334, 1.34838807211157, -4.70482633508447],
    ];
    let translations = array![[0.0, 0.0, 0.0]];
    let reference = [
        9.27195802124755E-2,
        -2.78358027117801E-1,
        1.71815557281178E-1,
        7.85579953672371E-2,
        -1.08186262417305E-2,
        -4.81860290986309E-2,
        1.57794666483371E-1,
        -1.61830258916072E-1,
        -2.76569765724910E-1,
        2.99654899926371E-1,
        -5.24433579322476E-1,
        -1.99523360511699E-1,
        -3.42285450387671E-2,
        -3.15076271542101E-2,
        1.49700940990172E-1,
        1.45447393911445E-1,
        4.69764784954047E-1,
    ];
    let model = Eeqbc2025Model::from_structure(&structure).unwrap();
    let mut cache = model.new_cache();

    model
        .solve_charges(
            Eeqbc2025SolveInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &Eeqbc2025Parameters::multicharge_2025(),
            &mut cache,
        )
        .unwrap();

    for (idx, (&actual, &expected)) in cache.charges.iter().zip(reference.iter()).enumerate() {
        assert!(
            (actual - expected).abs() < 2.0e-12,
            "actinide charge {idx}: actual={actual:.16e}, expected={expected:.16e}"
        );
    }
}

#[test]
fn eeqbc2025_preprocess_validates_geometry_and_cn_shape() {
    let structure = water_structure();
    let model = Eeqbc2025Model::from_structure(&structure).unwrap();
    let positions = array![[0.0, 0.0, 0.0], [0.0, 1.4, 1.1], [0.0, -1.4, 1.1]];
    let translations = array![[0.0, 0.0, 0.0]];
    let mut cache = model.new_cache();

    model
        .preprocess(
            Eeqbc2025Input {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: &[1.85, 0.92, 0.92],
                total_charge: 0.0,
            },
            &mut cache,
        )
        .unwrap();

    assert!(cache.xvec.iter().all(|value| *value == 0.0));
    assert!(cache.amat.iter().all(|value| *value == 0.0));
    assert!(cache.cmat.iter().all(|value| *value == 0.0));

    let err = model
        .preprocess(
            Eeqbc2025Input {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: &[1.85, 0.92],
                total_charge: 0.0,
            },
            &mut cache,
        )
        .unwrap_err();
    assert!(err
        .to_string()
        .contains("EEQBC2025 needs 3 coordination numbers, got 2"));
}

fn h2_structure() -> Structure {
    Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
    )
    .unwrap()
}

fn hf_structure() -> Structure {
    Structure::new(
        vec![Element::Hydrogen, Element::Fluorine],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
    )
    .unwrap()
}

fn two_atom_parameters() -> Eeqbc2025Parameters {
    Eeqbc2025Parameters {
        elements: vec![Eeqbc2025ElementParameters {
            hardness: 0.5,
            hardness_charge: 0.1,
            radius: 1.0,
            average_coordination_number: 1.0,
            electronegativity: 0.7,
            electronegativity_cn: 0.2,
            electronegativity_charge: 0.3,
            capacitance: 4.0,
            covalent_radius: 0.5,
            vdw_radius_scale: 1.0,
        }],
        global: Eeqbc2025GlobalParameters {
            radius_cn_scale: 0.0,
            bond_capacity_decay: 1.0,
            coordination_cutoff: 25.0,
            coordination_steepness: 2.0,
            coordination_norm_exp: 1.0,
        },
    }
}

#[test]
fn eeqbc2025_coordination_state_matches_multicharge_erf_cn_and_qloc() {
    let structure = hf_structure();
    let model = Eeqbc2025Model::from_structure(&structure).unwrap();
    let parameters = Eeqbc2025Parameters::multicharge_2025();
    let positions = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let translations = array![[0.0, 0.0, 0.0]];

    let state = model
        .coordination_state(
            Eeqbc2025StateInput {
                positions: positions.view(),
                translations: translations.view(),
                total_charge: 0.4,
            },
            &parameters,
        )
        .unwrap();

    let rc: f64 = 0.5 * 1.1980006149 + 0.5 * 2.0647114131;
    let count = 0.5 * (1.0 + libm::erf(-2.0 * (1.0 - rc) / rc.powf(0.75)));
    let en_h = 2.20 / 3.98;
    let en_f = 3.98 / 3.98;
    let local_h = (en_f - en_h) * count + 0.2;
    let local_f = (en_h - en_f) * count + 0.2;

    assert_close(state.coordination_numbers[0], count);
    assert_close(state.coordination_numbers[1], count);
    assert_close(state.local_charges[0], local_h);
    assert_close(state.local_charges[1], local_f);
}

#[test]
fn eeqbc2025_assembles_paper_matrices_and_rhs() {
    let structure = h2_structure();
    let model = Eeqbc2025Model::from_structure(&structure).unwrap();
    let positions = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let translations = array![[0.0, 0.0, 0.0]];
    let parameters = two_atom_parameters();
    let mut cache = model.new_cache();

    model
        .assemble(
            Eeqbc2025AssemblyInput {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: &[0.0, 0.0],
                local_charges: &[0.0, 0.2],
                external_potential: None,
                total_charge: -1.0,
            },
            &parameters,
            &mut cache,
        )
        .unwrap();

    let rvdw_hh = 2.0 * mctc::data::vdw_radius_full(1);
    let capacity = 0.5 * (4.0_f64 * 4.0).sqrt() * (1.0 + libm::erf(-(1.0 - rvdw_hh) / rvdw_hh));
    let offdiag_coulomb = -capacity * 0.6826894921370859;
    let self_coulomb = 0.7978845608028654;
    assert_eq!(cache.cmat.dim(), (3, 3));
    assert_eq!(cache.amat.dim(), (3, 3));
    assert_close(cache.cmat[[0, 0]], capacity);
    assert_close(cache.cmat[[0, 1]], -capacity);
    assert_close(cache.cmat[[1, 0]], -capacity);
    assert_close(cache.cmat[[1, 1]], capacity);
    assert_close(cache.cmat[[2, 2]], 1.0);
    assert_close(cache.amat[[0, 0]], 1.0 + capacity * (0.5 + self_coulomb));
    assert_close(cache.amat[[1, 1]], 1.0 + capacity * (0.52 + self_coulomb));
    assert_close(cache.amat[[0, 1]], offdiag_coulomb);
    assert_close(cache.amat[[1, 0]], offdiag_coulomb);
    assert_close(cache.amat[[0, 2]], 1.0);
    assert_close(cache.amat[[1, 2]], 1.0);
    assert_close(cache.amat[[2, 0]], 1.0);
    assert_close(cache.amat[[2, 1]], 1.0);
    assert_close(cache.amat[[2, 2]], 0.0);
    assert_close(cache.xvec[0], -capacity * 0.06);
    assert_close(cache.xvec[1], capacity * 0.06);
    assert_close(cache.xvec[2], -1.0);
    assert_close(cache.total_charge, -1.0);
}

#[test]
fn eeqbc2025_solves_constrained_charges_and_conserves_total_charge() {
    let structure = h2_structure();
    let model = Eeqbc2025Model::from_structure(&structure).unwrap();
    let positions = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let translations = array![[0.0, 0.0, 0.0]];
    let parameters = two_atom_parameters();
    let mut cache = model.new_cache();

    model
        .solve_charges(
            Eeqbc2025SolveInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: -1.0,
            },
            &parameters,
            &mut cache,
        )
        .unwrap();

    assert_close(cache.charges.sum(), -1.0);
    assert_close(cache.charges[0], -0.5);
    assert_close(cache.charges[1], -0.5);
}

#[test]
fn eeqbc2025_assemble_validates_charge_and_parameter_shapes() {
    let structure = h2_structure();
    let model = Eeqbc2025Model::from_structure(&structure).unwrap();
    let positions = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
    let translations = array![[0.0, 0.0, 0.0]];
    let parameters = two_atom_parameters();
    let mut cache = model.new_cache();

    let err = model
        .assemble(
            Eeqbc2025AssemblyInput {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: &[0.0, 0.0],
                local_charges: &[0.0],
                external_potential: None,
                total_charge: 0.0,
            },
            &parameters,
            &mut cache,
        )
        .unwrap_err();
    assert!(err
        .to_string()
        .contains("EEQBC2025 needs 2 local charges, got 1"));

    let err = model
        .assemble(
            Eeqbc2025AssemblyInput {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: &[0.0, 0.0],
                local_charges: &[0.0, 0.0],
                external_potential: Some(&[0.0]),
                total_charge: 0.0,
            },
            &parameters,
            &mut cache,
        )
        .unwrap_err();
    assert!(err
        .to_string()
        .contains("EEQBC2025 needs 2 external-potential values, got 1"));

    let mut bad_parameters = parameters.clone();
    bad_parameters.elements[0].radius = 0.0;
    let err = model
        .assemble(
            Eeqbc2025AssemblyInput {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: &[0.0, 0.0],
                local_charges: &[0.0, 0.0],
                external_potential: None,
                total_charge: 0.0,
            },
            &bad_parameters,
            &mut cache,
        )
        .unwrap_err();
    assert!(err
        .to_string()
        .contains("EEQBC2025 element 1 radius must be positive"));
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1.0e-12,
        "actual={actual:.16e}, expected={expected:.16e}"
    );
}

fn assert_array_close(actual: &[f64], expected: &[f64], tolerance: f64, label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label} length mismatch: actual={}, expected={}",
        actual.len(),
        expected.len()
    );
    for (idx, (&actual, &expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (actual - expected).abs() < tolerance,
            "{label}[{idx}]: actual={actual:.16e}, expected={expected:.16e}"
        );
    }
}
