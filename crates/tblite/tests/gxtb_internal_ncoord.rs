use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::array;
use tblite::xtb::gxtb::{gxtb_internal_coordination_numbers, GxtbModel, GxtbPrescfInput};
use tblite::xtb::gxtb_xtb_param_data;

#[test]
fn gxtb_internal_coordination_numbers_match_gxtb_binary_mctc_erf_water() {
    let structure = water_structure();
    let translations = array![[0.0, 0.0, 0.0]];

    let actual = gxtb_internal_coordination_numbers(&structure, translations.view())
        .expect("compute internal g-xTB CN");
    let expected = reference_mctc_erf_cn(&structure, translations.view());

    assert_eq!(actual.len(), expected.len());
    for (iat, (&actual, &expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_close(
            actual,
            expected,
            1.0e-14,
            &format!("atom {iat} internal CN"),
        );
    }

    let binary_expected = [0.37726467891801985, 0.1886323434799898, 0.1886323434799898];
    for (iat, (&actual, &expected)) in actual.iter().zip(binary_expected.iter()).enumerate() {
        assert_close(
            actual,
            expected,
            2.0e-14,
            &format!("atom {iat} binary internal CN"),
        );
    }
}

#[test]
fn gxtb_internal_coordination_numbers_include_periodic_images() {
    let structure =
        Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
    let translations = array![[0.0, 0.0, 0.0], [1.7, 0.0, 0.0], [-1.7, 0.0, 0.0]];

    let actual = gxtb_internal_coordination_numbers(&structure, translations.view())
        .expect("compute internal g-xTB CN with explicit periodic images");
    let expected = reference_mctc_erf_cn(&structure, translations.view());

    assert_close(actual[0], expected[0], 1.0e-14, "self-image internal CN");
    assert!(actual[0] > 0.0, "periodic self images must contribute");
}

#[test]
fn model_builds_pre_scf_state_from_solved_eeqbc_with_source_internal_cn() {
    let structure = water_structure();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let mut cache = model.new_cache();
    model
        .solve_eeqbc2025(
            GxtbPrescfInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &mut cache,
        )
        .unwrap();
    let d4s_rev_cn = [1.1, 1.2, 1.3];

    let state = model
        .pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn(
            &structure,
            translations.view(),
            &d4s_rev_cn,
            &cache,
        )
        .expect("build g-xTB pre-SCF state with source-backed q-vSZP and internal CN");
    let expected_internal = gxtb_internal_coordination_numbers(&structure, translations.view())
        .expect("compute expected internal CN");

    assert_eq!(
        state.coordination_numbers().internal(),
        expected_internal.as_slice().unwrap(),
        "internal H0/repulsion/TB/MFX CN should come from the g-xTB erf channel"
    );
    assert_eq!(state.coordination_numbers().d4s_rev(), &d4s_rev_cn);
}

fn water_structure() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap()
}

fn reference_mctc_erf_cn(
    structure: &Structure,
    translations: ndarray::ArrayView2<'_, Real>,
) -> Vec<Real> {
    const KCN: Real = 2.068;
    const CUTOFF: Real = 25.0;
    const EPSILON: Real = 1.0e-12;

    let mut cn = vec![0.0; structure.natoms];
    let cutoff2 = CUTOFF * CUTOFF;
    for iat in 0..structure.natoms {
        let zi = structure.elements[iat].atomic_number() as usize;
        for jat in 0..=iat {
            let zj = structure.elements[jat].atomic_number() as usize;
            let rc = gxtb_xtb_param_data::CN_RCOV[zi - 1] + gxtb_xtb_param_data::CN_RCOV[zj - 1];
            for itr in 0..translations.nrows() {
                let dx = structure.positions[iat].x
                    - structure.positions[jat].x
                    - translations[[itr, 0]];
                let dy = structure.positions[iat].y
                    - structure.positions[jat].y
                    - translations[[itr, 1]];
                let dz = structure.positions[iat].z
                    - structure.positions[jat].z
                    - translations[[itr, 2]];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > cutoff2 || r2 < EPSILON {
                    continue;
                }
                let r = r2.sqrt();
                let count = 0.5 * (1.0 + libm::erf(-KCN * (r - rc) / rc));
                cn[iat] += count;
                if iat != jat {
                    cn[jat] += count;
                }
            }
        }
    }
    cn
}

fn assert_close(actual: Real, expected: Real, tolerance: Real, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={:.3e}",
        (actual - expected).abs()
    );
}
