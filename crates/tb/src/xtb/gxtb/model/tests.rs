use super::{
    gxtb_h0_shell_selfenergy_from_internal_cn, gxtb_lattice_matrix, gxtb_lattice_translations,
    gxtb_periodic_flags, AtomicEnvironmentInput, ChargeEquilibrationInput, CoordinationView,
    ElementRepulsionParameters, Model, RepulsionInput, RepulsionModel, ResponseLevel,
};
#[cfg(feature = "recovery-tests")]
use crate::adjlist::AdjacencyList;
use crate::coulomb::shell::shell_coulomb_cache;
use crate::electronic::ElectronicState;
use crate::multicharge::eeqbc2025::Eeqbc2025PeriodicSolveInput;
use crate::repulsion::gxtb::{
    repulsion_charge_potential, repulsion_energy_atomwise, update_repulsion_cache,
    GxtbRepulsionCache, GxtbRepulsionChargeLaw, GxtbRepulsionDamping, GxtbRepulsionInverseKernel,
    GxtbRepulsionPairParameters, GxtbRepulsionParameters,
};
use crate::scf::potential::ScfPotentialScratch;
use crate::xtb::acp::GxtbPbcAcpContraction;
use crate::xtb::gxtb::charge::{
    FirstOrder, FourthOrder, GxtbTb1DiscontinuityMode, SecondOrder, ThirdOrder,
};
use crate::xtb::gxtb_xtb_param_data;
use crate::xtb::h0::CoreHamiltonian;
use crate::xtb::qvszp::{
    gxtb_h0_qvszp_effective_charge_parameters, gxtb_qvszp_basis_table,
    gxtb_qvszp_effective_charge_parameters, qvszp_coordination_numbers, qvszp_effective_charge,
    QvszpBasisTable, QvszpEffectiveChargeParameters, QvszpElementBasis, QvszpPrimitive, QvszpShell,
    QvszpStandaloneScalingParameters,
};
use mctc::env::Real;
#[cfg(feature = "recovery-tests")]
use mctc::io::{read_structure, CoordinateUnit};
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
#[cfg(feature = "recovery-tests")]
use mctc::lattice::lattice_points_for_structure_cutoff;
use nalgebra::{Matrix3, Point3};
use ndarray::{array, Array2};
#[cfg(feature = "recovery-tests")]
use std::path::PathBuf;

#[test]
#[cfg(feature = "recovery-tests")]
fn released_mno2_h0_uses_normal_qvszp_periodic_boundary() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/gxtb/component_boundary/mno2_h0_periodic_cutoff_topology.json"
    ))
    .expect("released MnO2 H0 cutoff fixture");
    assert_eq!(
        fixture["binary_sha256"],
        "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
    );

    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity_systems/MnO2_pyrolusite.poscar");
    let mut structure =
        read_structure(&path, None, CoordinateUnit::Angstrom).expect("read MnO2 parity structure");
    structure.num_unpaired = 6;
    let model = Model::from_gxtb_tables(&structure).expect("build MnO2 g-xTB model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare MnO2 pre-SCF components");

    let released_cutoff = fixture["released"]["integral_cutoff_bohr"]
        .as_f64()
        .expect("released cutoff");
    let normal_cutoff = prepared.acp_basis.realspace_cutoff(None);
    let adapted_cutoff = prepared.h0_basis.realspace_cutoff(None);
    assert!(
            (normal_cutoff - released_cutoff).abs() <= 5.0e-13,
            "normal q-vSZP cutoff {normal_cutoff:.16e} does not reproduce released {released_cutoff:.16e}"
        );
    assert!(
            adapted_cutoff - normal_cutoff > 0.5,
            "test must distinguish the wider H0-adapted cutoff: normal={normal_cutoff:.16e}, adapted={adapted_cutoff:.16e}"
        );

    let adjacency_count = |cutoff: Real| {
        let translations = lattice_points_for_structure_cutoff(&structure, cutoff)
            .expect("build MnO2 lattice points");
        AdjacencyList::from_structure_with_cartesian_translations(
            &structure,
            &translations,
            cutoff,
            false,
        )
        .nlat()
        .len()
    };
    assert_eq!(
        adjacency_count(normal_cutoff),
        fixture["released"]["call_count"].as_u64().unwrap() as usize,
        "normal q-vSZP boundary must reproduce the released diat_trafo call count"
    );
    assert_eq!(
        adjacency_count(adapted_cutoff),
        fixture["rust_reproduction"]["h0_adapted_boundary_call_count"]
            .as_u64()
            .unwrap() as usize,
        "fixture must remain sensitive to the formerly wider H0 boundary"
    );

    for entry in fixture["released"]["selected_final_h0_entries"]
        .as_array()
        .expect("selected released H0 entries")
    {
        let row = entry["row"].as_u64().unwrap() as usize;
        let column = entry["column"].as_u64().unwrap() as usize;
        let expected = entry["value"].as_f64().unwrap();
        let actual = prepared.one_electron.hamiltonian[[row, column]];
        assert!(
            (actual - expected).abs() <= 2.0e-14,
            "MnO2 final H0[{row},{column}] mismatch: Rust={actual:.16e}, released={expected:.16e}"
        );
    }
}

fn matrix_frobenius_diff(
    lhs: ndarray::ArrayView2<'_, Real>,
    rhs: ndarray::ArrayView2<'_, Real>,
) -> Real {
    assert_eq!(lhs.dim(), rhs.dim());
    lhs.iter()
        .zip(rhs.iter())
        .map(|(lhs, rhs)| {
            let diff = lhs - rhs;
            diff * diff
        })
        .sum::<Real>()
        .sqrt()
}

fn assert_symmetric_matrix(matrix: ndarray::ArrayView2<'_, Real>, tol: Real) {
    assert_eq!(matrix.nrows(), matrix.ncols());
    for row in 0..matrix.nrows() {
        for col in 0..row {
            assert!(
                (matrix[[row, col]] - matrix[[col, row]]).abs() <= tol,
                "matrix is not symmetric at ({row},{col})"
            );
        }
    }
}

fn test_structure() -> Structure {
    Structure::new(
        vec![Element::Hydrogen, Element::Oxygen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.0, 0.0)],
    )
    .unwrap()
}

#[test]
fn derivative_capability_streams_acp_response_without_retained_tape() {
    let structure = test_structure();
    let model = Model::from_gxtb_tables(&structure).expect("build g-xTB model");
    let energy = model
        .prepare_pre_scf_components_with_gxtb_defaults_for_capability(
            &structure,
            structure.total_charge,
            ResponseLevel::EnergyOnly,
        )
        .expect("prepare energy-only components");
    let derivatives = model
        .prepare_pre_scf_components_with_gxtb_defaults_for_capability(
            &structure,
            structure.total_charge,
            ResponseLevel::NuclearDerivatives,
        )
        .expect("prepare derivative-ready components");
    let legacy = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .expect("prepare legacy components");

    assert_eq!(energy.derivative_capability, ResponseLevel::EnergyOnly);
    assert_eq!(
        derivatives.derivative_capability,
        ResponseLevel::NuclearDerivatives
    );
    assert_eq!(
        legacy.derivative_capability,
        ResponseLevel::NuclearDerivatives
    );
    assert_eq!(energy.acp_source, derivatives.acp_source);
    assert_eq!(energy.one_electron, derivatives.one_electron);
}

#[test]
fn derivative_capability_owns_one_internal_cn_derivative_bundle() {
    let structure = test_structure();
    let model = Model::from_gxtb_tables(&structure).expect("build g-xTB model");
    let energy = model
        .prepare_pre_scf_components_with_gxtb_defaults_for_capability(
            &structure,
            structure.total_charge,
            ResponseLevel::EnergyOnly,
        )
        .expect("prepare energy-only components");
    let derivatives = model
        .prepare_pre_scf_components_with_gxtb_defaults_for_capability(
            &structure,
            structure.total_charge,
            ResponseLevel::NuclearDerivatives,
        )
        .expect("prepare derivative-ready components");

    assert!(energy.internal_coordination_derivatives.is_none());
    let bundle = derivatives
        .internal_coordination_derivatives
        .as_ref()
        .expect("derivative-ready preparation must retain one internal-CN bundle");
    assert_eq!(
        bundle.coordination_numbers(),
        derivatives.state.coordination_numbers().internal()
    );
    assert_eq!(bundle.cartesian_derivatives().dim(), (3, 2, 2));
    assert_eq!(bundle.lattice_derivatives().dim(), (3, 3, 2));
}

fn magnetite_fe3o4_pbc_structure() -> Structure {
    let a = 15.8;
    let lattice = Lattice::new(Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a));
    let mut structure = Structure::new(
        vec![
            Element::Iron,
            Element::Iron,
            Element::Iron,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
        ],
        vec![
            Point3::new(0.000 * a, 0.000 * a, 0.000 * a),
            Point3::new(0.500 * a, 0.500 * a, 0.500 * a),
            Point3::new(0.250 * a, 0.250 * a, 0.250 * a),
            Point3::new(0.125 * a, 0.125 * a, 0.375 * a),
            Point3::new(0.375 * a, 0.875 * a, 0.125 * a),
            Point3::new(0.875 * a, 0.375 * a, 0.875 * a),
            Point3::new(0.625 * a, 0.625 * a, 0.625 * a),
        ],
    )
    .unwrap()
    .with_lattice(lattice, PeriodicBoundary::Bulk);
    structure.num_unpaired = 4;
    structure
}

fn sorted_translation_rows(translations: ndarray::ArrayView2<'_, Real>) -> Vec<[i64; 3]> {
    let mut rows = translations
        .rows()
        .into_iter()
        .map(|row| {
            [
                (row[0] * 1.0e9).round() as i64,
                (row[1] * 1.0e9).round() as i64,
                (row[2] * 1.0e9).round() as i64,
            ]
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    rows
}

fn pair_parameters() -> GxtbRepulsionPairParameters {
    GxtbRepulsionPairParameters {
        r_offset: 0.1,
        inverse: GxtbRepulsionInverseKernel {
            first_order: 0.3,
            scale: 1.2,
            second_order: 0.07,
            third_order: 0.011,
            fourth_order: 0.001,
        },
        damping: GxtbRepulsionDamping {
            primary_exponent: 1.5,
            secondary_exponent: 2.068,
            secondary_alpha_scale: 0.73,
            secondary_weight: 2.0,
        },
    }
}

fn repulsion_model() -> RepulsionModel {
    let mut rep_alpha = vec![0.0; 8];
    let mut rep_cn = vec![0.0; 8];
    let mut rep_zeff = vec![0.0; 8];
    let mut rep_q = vec![0.0; 8];
    rep_alpha[0] = 0.6;
    rep_cn[0] = 0.2;
    rep_zeff[0] = 1.5;
    rep_q[0] = 0.2;
    rep_alpha[7] = 0.9;
    rep_cn[7] = 0.3;
    rep_zeff[7] = 8.0;
    rep_q[7] = 0.4;

    RepulsionModel::new(
        ElementRepulsionParameters::new(rep_alpha, rep_cn, rep_zeff, rep_q).unwrap(),
        GxtbRepulsionParameters {
            pairs: Array2::from_elem((2, 2), pair_parameters()),
            cutoff: 5.0,
        },
    )
}

fn qvszp_effective_charge_parameters() -> Vec<QvszpEffectiveChargeParameters> {
    let mut parameters = vec![QvszpEffectiveChargeParameters::default(); 8];
    parameters[0] = QvszpEffectiveChargeParameters {
        k0: 1.0,
        k1: 0.5,
        k2: 0.25,
        k3: 2.0,
    };
    parameters[7] = QvszpEffectiveChargeParameters {
        k0: 0.75,
        k1: -0.2,
        k2: 0.1,
        k3: -0.4,
    };
    parameters
}

fn small_qvszp_table() -> QvszpBasisTable {
    QvszpBasisTable {
        elements: vec![
            QvszpElementBasis {
                atomic_number: 1,
                scaling: QvszpStandaloneScalingParameters::default(),
                shells: vec![QvszpShell {
                    angular: 0,
                    primitives: vec![
                        QvszpPrimitive {
                            exponent: 1.0,
                            coefficient: 0.7,
                            charge_coefficient: 0.2,
                        },
                        QvszpPrimitive {
                            exponent: 2.0,
                            coefficient: 0.3,
                            charge_coefficient: -0.1,
                        },
                    ],
                }],
            },
            QvszpElementBasis {
                atomic_number: 8,
                scaling: QvszpStandaloneScalingParameters::default(),
                shells: vec![
                    QvszpShell {
                        angular: 0,
                        primitives: vec![
                            QvszpPrimitive {
                                exponent: 3.0,
                                coefficient: 0.4,
                                charge_coefficient: 0.05,
                            },
                            QvszpPrimitive {
                                exponent: 5.0,
                                coefficient: 0.2,
                                charge_coefficient: 0.03,
                            },
                        ],
                    },
                    QvszpShell {
                        angular: 1,
                        primitives: vec![
                            QvszpPrimitive {
                                exponent: 1.5,
                                coefficient: 0.6,
                                charge_coefficient: -0.02,
                            },
                            QvszpPrimitive {
                                exponent: 2.5,
                                coefficient: 0.1,
                                charge_coefficient: 0.04,
                            },
                        ],
                    },
                ],
            },
        ],
    }
}

#[test]
fn pre_scf_state_keeps_qvszp_and_internal_cn_channels_separate() {
    let structure = test_structure();
    let model = Model::from_repulsion_model(&structure, repulsion_model()).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let eeqbc_cn = [0.11, 0.22];
    let qvszp_cn = [4.0, 9.0];
    let internal_cn = [0.25, 0.81];
    let d4s_rev_cn = [1.5, 1.6];
    let qvszp_charges = [0.2, -0.3];
    let eeqbc_charges = [0.05, -0.1];
    let qvszp_parameters = qvszp_effective_charge_parameters();

    let state = model
        .pre_scf_state_from_input(AtomicEnvironmentInput {
            positions: positions.view(),
            translations: translations.view(),
            coordination_numbers: CoordinationView {
                eeqbc: &eeqbc_cn,
                qvszp: &qvszp_cn,
                internal: &internal_cn,
                d4s_rev: &d4s_rev_cn,
            },
            qvszp_charges: &qvszp_charges,
            eeqbc_charges: &eeqbc_charges,
            qvszp_effective_charge_parameters: &qvszp_parameters,
        })
        .expect("build typed g-xTB pre-SCF state");

    assert_eq!(state.coordination_numbers().eeqbc(), &eeqbc_cn);
    assert_eq!(state.coordination_numbers().qvszp(), &qvszp_cn);
    assert_eq!(state.coordination_numbers().internal(), &internal_cn);
    assert_eq!(state.coordination_numbers().d4s_rev(), &d4s_rev_cn);
    assert_eq!(state.eeqbc_charges(), &eeqbc_charges);

    let expected_h = qvszp_effective_charge(
        qvszp_charges[0],
        qvszp_cn[0],
        eeqbc_charges[0],
        qvszp_parameters[0],
    );
    let expected_o = qvszp_effective_charge(
        qvszp_charges[1],
        qvszp_cn[1],
        eeqbc_charges[1],
        qvszp_parameters[7],
    );
    assert!((state.qvszp_effective_charges()[0] - expected_h).abs() < 1.0e-14);
    assert!((state.qvszp_effective_charges()[1] - expected_o).abs() < 1.0e-14);

    let h0_h_parameters = gxtb_h0_qvszp_effective_charge_parameters(1, qvszp_parameters[0])
        .expect("H H0 q-vSZP parameters");
    let h0_o_parameters = gxtb_h0_qvszp_effective_charge_parameters(8, qvszp_parameters[7])
        .expect("O H0 q-vSZP parameters");
    let expected_h_h0 = qvszp_effective_charge(
        qvszp_charges[0],
        qvszp_cn[0],
        eeqbc_charges[0],
        h0_h_parameters,
    );
    let expected_o_h0 = qvszp_effective_charge(
        qvszp_charges[1],
        qvszp_cn[1],
        eeqbc_charges[1],
        h0_o_parameters,
    );
    assert!((state.h0_qvszp_effective_charges()[0] - expected_h_h0).abs() < 1.0e-14);
    assert!((state.h0_qvszp_effective_charges()[1] - expected_o_h0).abs() < 1.0e-14);
    assert_ne!(
        state.qvszp_effective_charges()[0],
        state.h0_qvszp_effective_charges()[0],
        "H0 q-vSZP effective charges must be stored separately from normal q-vSZP"
    );

    let mut state_cache = model.new_cache();
    let state_energy = model
        .repulsion_energy_from_pre_scf_state(&state, &mut state_cache)
        .unwrap();

    let mut direct_cache = model.new_cache();
    let direct_energy = model
        .repulsion_energy(
            RepulsionInput {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: &internal_cn,
                charges: &eeqbc_charges,
            },
            &mut direct_cache,
        )
        .unwrap();
    assert!((state_energy - direct_energy).abs() < 1.0e-14);
}

#[test]
fn pre_scf_state_uses_extracted_qvszp_parameters_by_default() {
    let structure = test_structure();
    let model = Model::from_repulsion_model(&structure, repulsion_model()).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let coordination_numbers = CoordinationView {
        eeqbc: &[0.11, 0.22],
        qvszp: &[4.0, 9.0],
        internal: &[0.25, 0.81],
        d4s_rev: &[1.5, 1.6],
    };
    let qvszp_charges = [0.2, -0.3];
    let eeqbc_charges = [0.05, -0.1];
    let parameters = gxtb_qvszp_effective_charge_parameters();

    let default_state = model
        .pre_scf_state(
            positions.view(),
            translations.view(),
            coordination_numbers,
            &qvszp_charges,
            &eeqbc_charges,
        )
        .expect("build pre-SCF state from extracted q-vSZP tables");
    let explicit_state = model
        .pre_scf_state_from_input(AtomicEnvironmentInput {
            positions: positions.view(),
            translations: translations.view(),
            coordination_numbers,
            qvszp_charges: &qvszp_charges,
            eeqbc_charges: &eeqbc_charges,
            qvszp_effective_charge_parameters: &parameters,
        })
        .expect("build pre-SCF state with explicit extracted q-vSZP tables");

    assert_eq!(
        default_state.qvszp_effective_charges(),
        explicit_state.qvszp_effective_charges()
    );
    assert_eq!(
        default_state.h0_qvszp_effective_charges(),
        explicit_state.h0_qvszp_effective_charges()
    );
}

#[test]
fn pre_scf_state_lowers_qvszp_basis_from_effective_charges() {
    let structure = test_structure();
    let model = Model::from_repulsion_model(&structure, repulsion_model()).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let qvszp_parameters = qvszp_effective_charge_parameters();
    let state = model
        .pre_scf_state_from_input(AtomicEnvironmentInput {
            positions: positions.view(),
            translations: translations.view(),
            coordination_numbers: CoordinationView {
                eeqbc: &[0.11, 0.22],
                qvszp: &[4.0, 9.0],
                internal: &[0.25, 0.81],
                d4s_rev: &[1.5, 1.6],
            },
            qvszp_charges: &[0.2, -0.3],
            eeqbc_charges: &[0.05, -0.1],
            qvszp_effective_charge_parameters: &qvszp_parameters,
        })
        .expect("build typed g-xTB pre-SCF state");
    let table = small_qvszp_table();

    let basis = model
        .qvszp_basis_set_from_pre_scf_state(&structure, &table, &state)
        .expect("lower q-vSZP basis from typed pre-SCF state");
    let direct = table
        .gxtb_basis_set(&structure, state.qvszp_effective_charges())
        .expect("direct q-vSZP lowering from state qeff");

    assert_eq!(basis.atomic_numbers, direct.atomic_numbers);
    assert_eq!(basis.nsh_at, direct.nsh_at);
    assert_eq!(
        basis.cgtos[0][0].coefficients,
        direct.cgtos[0][0].coefficients
    );
    assert_eq!(
        basis.cgtos[1][0].coefficients,
        direct.cgtos[1][0].coefficients
    );
}

#[test]
fn pre_scf_state_lowers_h0_qvszp_basis_from_h0_effective_charges() {
    let structure = test_structure();
    let model = Model::from_repulsion_model(&structure, repulsion_model()).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let qvszp_parameters = qvszp_effective_charge_parameters();
    let state = model
        .pre_scf_state_from_input(AtomicEnvironmentInput {
            positions: positions.view(),
            translations: translations.view(),
            coordination_numbers: CoordinationView {
                eeqbc: &[0.11, 0.22],
                qvszp: &[4.0, 9.0],
                internal: &[0.25, 0.81],
                d4s_rev: &[1.5, 1.6],
            },
            qvszp_charges: &[0.2, -0.3],
            eeqbc_charges: &[0.05, -0.1],
            qvszp_effective_charge_parameters: &qvszp_parameters,
        })
        .expect("build typed g-xTB pre-SCF state");
    let table = small_qvszp_table();

    let h0_basis = model
        .h0_qvszp_basis_set_from_pre_scf_state(&structure, &table, &state)
        .expect("lower H0-adapted q-vSZP basis from typed pre-SCF state");
    let direct = table
        .gxtb_h0_basis_set(&structure, state.h0_qvszp_effective_charges())
        .expect("direct H0 q-vSZP lowering from state qeff");
    let normal = model
        .qvszp_basis_set_from_pre_scf_state(&structure, &table, &state)
        .expect("lower normal q-vSZP basis from typed pre-SCF state");

    assert_eq!(h0_basis.atomic_numbers, direct.atomic_numbers);
    assert_eq!(h0_basis.nsh_at, vec![1, 2]);
    assert_eq!(h0_basis.nsh, 3);
    assert_eq!(h0_basis.nao, 5);
    let h0_h_shells = h0_basis.get_atom_shells(0);
    let h0_o_shells = h0_basis.get_atom_shells(1);
    let direct_h_shells = direct.get_atom_shells(0);
    let direct_o_shells = direct.get_atom_shells(1);
    let normal_h_shells = normal.get_atom_shells(0);
    assert_eq!(
        h0_h_shells[0].cgto.exponents,
        direct_h_shells[0].cgto.exponents
    );
    assert_eq!(
        h0_o_shells[1].cgto.exponents,
        direct_o_shells[1].cgto.exponents
    );
    assert!(
        (h0_h_shells[0].cgto.exponents[0]
            - normal_h_shells[0].cgto.exponents[0] * gxtb_xtb_param_data::H0_QVSZP_EXP_SCALE[0][0])
            .abs()
            < 1.0e-14
    );
    assert_ne!(
        h0_h_shells[0].cgto.coefficients, normal_h_shells[0].cgto.coefficients,
        "H0 q-vSZP basis must use H0-scaled effective charges, not normal q-vSZP qeff"
    );
}

#[test]
fn pre_scf_state_lowers_generated_gxtb_qvszp_bases_by_default() {
    let structure = test_structure();
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let parameters = gxtb_qvszp_effective_charge_parameters();
    let state = model
        .pre_scf_state_from_input(AtomicEnvironmentInput {
            positions: positions.view(),
            translations: translations.view(),
            coordination_numbers: CoordinationView {
                eeqbc: &[0.11, 0.22],
                qvszp: &[4.0, 9.0],
                internal: &[0.25, 0.81],
                d4s_rev: &[1.5, 1.6],
            },
            qvszp_charges: &[0.2, -0.3],
            eeqbc_charges: &[0.05, -0.1],
            qvszp_effective_charge_parameters: &parameters,
        })
        .expect("build typed g-xTB pre-SCF state");
    let table = gxtb_qvszp_basis_table();

    let default_normal = model
        .qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(&structure, &state)
        .expect("lower default normal q-vSZP basis");
    let explicit_normal = model
        .qvszp_basis_set_from_pre_scf_state(&structure, &table, &state)
        .expect("lower explicit normal q-vSZP basis");
    assert_eq!(default_normal.nsh_at, explicit_normal.nsh_at);
    assert_eq!(default_normal.nao_sh, explicit_normal.nao_sh);
    assert_eq!(
        default_normal.cgtos[0][0].coefficients,
        explicit_normal.cgtos[0][0].coefficients
    );

    let default_descriptor = model
        .qvszp_descriptor_basis_set_from_pre_scf_state_with_gxtb_defaults(&structure, &state)
        .expect("lower default descriptor q-vSZP basis");
    let explicit_descriptor = model
        .qvszp_descriptor_basis_set_from_pre_scf_state(&structure, &table, &state)
        .expect("lower explicit descriptor q-vSZP basis");
    assert_eq!(default_descriptor.nsh_at, explicit_descriptor.nsh_at);
    assert_eq!(
        default_descriptor.cgtos[1][0].coefficients,
        explicit_descriptor.cgtos[1][0].coefficients
    );

    let default_h0 = model
        .h0_qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(&structure, &state)
        .expect("lower default H0 q-vSZP basis");
    let explicit_h0 = model
        .h0_qvszp_basis_set_from_pre_scf_state(&structure, &table, &state)
        .expect("lower explicit H0 q-vSZP basis");
    assert_eq!(default_h0.nsh_at, explicit_h0.nsh_at);
    assert_eq!(default_h0.nao_sh, explicit_h0.nao_sh);
    assert_eq!(default_h0.cgtos.len(), explicit_h0.cgtos.len());
    for (default_atom, explicit_atom) in default_h0.cgtos.iter().zip(explicit_h0.cgtos.iter()) {
        assert_eq!(default_atom.len(), explicit_atom.len());
        for (default_shell, explicit_shell) in default_atom.iter().zip(explicit_atom.iter()) {
            assert_eq!(default_shell.exponents, explicit_shell.exponents);
            assert_eq!(default_shell.coefficients, explicit_shell.coefficients);
        }
    }
    assert_ne!(
        default_h0.cgtos[0][0].coefficients, default_normal.cgtos[0][0].coefficients,
        "default H0 basis must stay separate from normal q-vSZP"
    );
}

#[test]
fn model_adds_shell_tb_potentials_from_pre_scf_internal_cn_and_wavefunction_charges() {
    let structure = test_structure();
    let model = Model::from_repulsion_model(&structure, repulsion_model()).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let internal_cn = [0.25, 0.81];
    let state = model
        .pre_scf_state_from_input(AtomicEnvironmentInput {
            positions: positions.view(),
            translations: translations.view(),
            coordination_numbers: CoordinationView {
                eeqbc: &[0.11, 0.22],
                qvszp: &[4.0, 9.0],
                internal: &internal_cn,
                d4s_rev: &[1.5, 1.6],
            },
            qvszp_charges: &[0.2, -0.3],
            eeqbc_charges: &[0.05, -0.1],
            qvszp_effective_charge_parameters: &qvszp_effective_charge_parameters(),
        })
        .expect("build g-xTB pre-SCF state");
    let basis = model
        .qvszp_basis_set_from_pre_scf_state(&structure, &small_qvszp_table(), &state)
        .expect("lower normal q-vSZP basis");

    let mut wfn = ElectronicState::new(&basis, &structure).expect("wavefunction");
    wfn.qat[0] = array![0.2, -0.2];
    wfn.qsh[0] = array![0.2, -0.08, -0.12];

    let mut runtime = model
        .shell_tb_runtime_from_pre_scf_state(&structure, &basis, &state)
        .expect("build g-xTB shell TB runtime");
    let mut potential = ScfPotentialScratch::new(&structure, &basis, 1);
    model
        .add_shell_tb_potential_from_pre_scf_state(
            &structure,
            &basis,
            &state,
            &wfn,
            &mut runtime,
            &mut potential,
        )
        .expect("add g-xTB shell TB potential");

    let tb1 = FirstOrder::from_gxtb_tables_with_discontinuity_mode(
        &structure,
        &basis,
        &internal_cn,
        GxtbTb1DiscontinuityMode::BinaryHalf,
    )
    .expect("reference first-order shell TB");
    let tb2 = SecondOrder::from_gxtb_tables(&structure, &basis, &internal_cn)
        .expect("reference second-order shell TB");
    let tb3 = ThirdOrder::from_gxtb_tables(&structure, &basis, &internal_cn)
        .expect("reference third-order shell TB");
    let tb4 =
        FourthOrder::from_gxtb_tables(&structure, &basis).expect("reference fourth-order atom TB");
    let mut tb2_cache = shell_coulomb_cache(tb2.effective_coulomb(), &structure, &basis).unwrap();

    let mut expected_vat = ndarray::Array1::zeros(structure.natoms);
    let mut expected_vsh = ndarray::Array1::zeros(basis.nsh);
    let mut tb1_atom = ndarray::Array1::zeros(structure.natoms);
    tb1.accumulate_onsite_potential_into(
        &basis,
        wfn.qat[0].view(),
        wfn.qsh[0].view(),
        tb1_atom.view_mut(),
        expected_vsh.view_mut(),
    )
    .unwrap();
    expected_vat += &tb1_atom;
    let offsite = tb1
        .offsite_potential_from_kernel(&basis, tb2_cache.amat())
        .expect("first-order offsite shell potential");
    expected_vsh += &offsite;
    tb2_cache
        .accumulate_potential_into(&wfn.qsh[0], expected_vsh.view_mut())
        .expect("second-order shell potential");
    let mut tb3_shell = ndarray::Array1::zeros(basis.nsh);
    // Released finite TB3 suppresses SI Eq. 138 atom writeback.
    tb3.accumulate_potential_released_finite_into(&basis, wfn.qsh[0].view(), tb3_shell.view_mut())
        .expect("third-order released shell potential");
    expected_vsh += &tb3_shell;
    tb4.accumulate_binary_shell_resolved_potential_into(
        &basis,
        wfn.qsh[0].view(),
        expected_vsh.view_mut(),
    )
    .expect("fourth-order shell-resolved potential");
    for iat in 0..structure.natoms {
        assert!(
            (potential.vat[[iat, 0]] - expected_vat[iat]).abs() < 1.0e-12,
            "TB1 atom potential mismatch at atom {iat}: actual {}, expected {}",
            potential.vat[[iat, 0]],
            expected_vat[iat]
        );
    }
    for ish in 0..basis.nsh {
        assert!(
            (potential.vsh[[ish, 0]] - expected_vsh[ish]).abs() < 1.0e-12,
            "g-xTB shell TB potential mismatch at shell {ish}: actual {}, expected {}",
            potential.vsh[[ish, 0]],
            expected_vsh[ish]
        );
    }
}

#[test]
fn model_evaluates_shell_tb_energy_from_pre_scf_internal_cn_and_wavefunction_charges() {
    let structure = test_structure();
    let model = Model::from_repulsion_model(&structure, repulsion_model()).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let internal_cn = [0.25, 0.81];
    let state = model
        .pre_scf_state_from_input(AtomicEnvironmentInput {
            positions: positions.view(),
            translations: translations.view(),
            coordination_numbers: CoordinationView {
                eeqbc: &[0.11, 0.22],
                qvszp: &[4.0, 9.0],
                internal: &internal_cn,
                d4s_rev: &[1.5, 1.6],
            },
            qvszp_charges: &[0.2, -0.3],
            eeqbc_charges: &[0.05, -0.1],
            qvszp_effective_charge_parameters: &qvszp_effective_charge_parameters(),
        })
        .expect("build g-xTB pre-SCF state");
    let basis = model
        .qvszp_basis_set_from_pre_scf_state(&structure, &small_qvszp_table(), &state)
        .expect("lower normal q-vSZP basis");
    let mut wfn = ElectronicState::new(&basis, &structure).expect("wavefunction");
    wfn.qat[0] = array![0.2, -0.2];
    wfn.qsh[0] = array![0.2, -0.08, -0.12];

    let mut runtime = model
        .shell_tb_runtime_from_pre_scf_state(&structure, &basis, &state)
        .expect("build g-xTB shell TB runtime");
    let energy = model
        .shell_tb_energy_from_pre_scf_state(&structure, &basis, &state, &wfn, &mut runtime)
        .expect("evaluate g-xTB shell TB energy");

    let tb1 = FirstOrder::from_gxtb_tables_with_discontinuity_mode(
        &structure,
        &basis,
        &internal_cn,
        GxtbTb1DiscontinuityMode::BinaryHalf,
    )
    .expect("reference first-order shell TB");
    let tb2 = SecondOrder::from_gxtb_tables(&structure, &basis, &internal_cn)
        .expect("reference second-order shell TB");
    let tb3 = ThirdOrder::from_gxtb_tables(&structure, &basis, &internal_cn)
        .expect("reference third-order shell TB");
    let tb4 =
        FourthOrder::from_gxtb_tables(&structure, &basis).expect("reference fourth-order atom TB");
    let mut tb2_cache = shell_coulomb_cache(tb2.effective_coulomb(), &structure, &basis).unwrap();
    let offsite_potential = tb1
        .offsite_potential_from_kernel(&basis, tb2_cache.amat())
        .expect("first-order offsite shell potential");
    let expected_onsite = tb1
        .onsite_energy(&basis, wfn.qat[0].view(), wfn.qsh[0].view())
        .unwrap();
    let expected_offsite = tb1
        .offsite_energy_from_potential(wfn.qsh[0].view(), offsite_potential.view())
        .unwrap();
    let expected_second_order = tb2_cache.energy(&wfn.qsh[0]).unwrap();
    let expected_third_order = tb3
        .energy(&basis, wfn.qat[0].view(), wfn.qsh[0].view())
        .unwrap();
    let expected_fourth_order = tb4
        .binary_shell_resolved_energy(&basis, wfn.qsh[0].view())
        .unwrap();

    assert!(
        (energy.first_order_onsite - expected_onsite).abs() < 1.0e-12,
        "TB1 onsite energy mismatch: actual {}, expected {}",
        energy.first_order_onsite,
        expected_onsite
    );
    assert!(
        (energy.first_order_offsite - expected_offsite).abs() < 1.0e-12,
        "TB1 offsite energy mismatch: actual {}, expected {}",
        energy.first_order_offsite,
        expected_offsite
    );
    assert!(
        (energy.second_order - expected_second_order).abs() < 1.0e-12,
        "TB2 energy mismatch: actual {}, expected {}",
        energy.second_order,
        expected_second_order
    );
    assert!(
        (energy.third_order - expected_third_order).abs() < 1.0e-12,
        "TB3 energy mismatch: actual {}, expected {}",
        energy.third_order,
        expected_third_order
    );
    assert!(
        (energy.fourth_order - expected_fourth_order).abs() < 1.0e-12,
        "TB4 energy mismatch: actual {}, expected {}",
        energy.fourth_order,
        expected_fourth_order
    );
    assert!(
        (energy.total
            - (expected_onsite
                + expected_offsite
                + expected_second_order
                + expected_third_order
                + expected_fourth_order))
            .abs()
            < 1.0e-12,
        "total shell TB energy mismatch: actual {}, expected {}",
        energy.total,
        expected_onsite
            + expected_offsite
            + expected_second_order
            + expected_third_order
            + expected_fourth_order
    );
}

#[test]
fn model_builds_aes_from_pre_scf_state_with_gxtb_defaults() {
    let structure = test_structure();
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let parameters = gxtb_qvszp_effective_charge_parameters();
    let state = model
        .pre_scf_state_from_input(AtomicEnvironmentInput {
            positions: positions.view(),
            translations: translations.view(),
            coordination_numbers: CoordinationView {
                eeqbc: &[0.11, 0.22],
                qvszp: &[4.0, 9.0],
                internal: &[0.25, 0.81],
                d4s_rev: &[1.5, 1.6],
            },
            qvszp_charges: &[0.2, -0.3],
            eeqbc_charges: &[0.05, -0.1],
            qvszp_effective_charge_parameters: &parameters,
        })
        .expect("build typed g-xTB pre-SCF state");

    let aes = model
        .aes_from_pre_scf_state_with_gxtb_defaults(&structure, &state)
        .expect("build SI Eq. 116 AES model from pre-SCF state");
    assert_eq!(
        aes.reference_distances().dim(),
        (structure.natoms, structure.natoms)
    );
    assert_eq!(aes.dipole_response_scales().len(), structure.natoms);
    let h_expected = 1.0
        + crate::xtb::gxtb_xtb_param_data::AES_DIPOLE_SCALE[0]
            * ((0.25_f64 + 1.0e-12).sqrt() - 1.0e-6);
    let o_expected = 1.0
        + crate::xtb::gxtb_xtb_param_data::AES_DIPOLE_SCALE[7]
            * ((0.81_f64 + 1.0e-12).sqrt() - 1.0e-6);
    assert!((aes.dipole_response_scales()[0] - h_expected).abs() < 1.0e-15);
    assert!((aes.dipole_response_scales()[1] - o_expected).abs() < 1.0e-15);
    assert_eq!(
        aes.term_weights(),
        crate::xtb::gxtb::multipole::electrostatics::GxtbAesTermWeights::all_paper_terms()
    );
    assert_eq!(aes.fock_term_weights().dipole_quadrupole, 1.0);
    assert_eq!(aes.fock_term_weights().quadrupole_quadrupole, 1.0);
}

#[test]
fn pre_scf_state_rejects_wrong_cn_channel_shape() {
    let structure = test_structure();
    let model = Model::from_repulsion_model(&structure, repulsion_model()).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let qvszp_parameters = qvszp_effective_charge_parameters();

    let err = model
        .pre_scf_state_from_input(AtomicEnvironmentInput {
            positions: positions.view(),
            translations: translations.view(),
            coordination_numbers: CoordinationView {
                eeqbc: &[0.11, 0.22],
                qvszp: &[4.0],
                internal: &[0.25, 0.81],
                d4s_rev: &[1.5, 1.6],
            },
            qvszp_charges: &[0.2, -0.3],
            eeqbc_charges: &[0.05, -0.1],
            qvszp_effective_charge_parameters: &qvszp_parameters,
        })
        .expect_err("wrong q-vSZP CN length must not be accepted");

    assert!(err.to_string().contains("q-vSZP coordination numbers"));
}

#[test]
fn model_repulsion_uses_explicit_charge_state() {
    let structure = test_structure();
    let model = Model::from_repulsion_model(&structure, repulsion_model()).unwrap();
    let mut cache = model.new_cache();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let coordination_numbers = [0.25, 0.81];
    let eeqbc_charges = [0.5, -0.25];
    let input = RepulsionInput {
        positions: positions.view(),
        translations: translations.view(),
        coordination_numbers: &coordination_numbers,
        charges: &eeqbc_charges,
    };

    let mut atomwise_energy: [Real; 2] = [1.0, -2.0];
    model
        .repulsion_energy_atomwise(input, &mut cache, &mut atomwise_energy)
        .unwrap();

    let mut direct_cache = GxtbRepulsionCache::new(2);
    update_repulsion_cache(
        positions.view(),
        model.element_ids(),
        model.atomic_numbers(),
        &coordination_numbers,
        model.repulsion().element.rep_alpha.as_slice(),
        model.repulsion().element.rep_cn.as_slice(),
        translations.view(),
        &model.repulsion().parameters,
        &mut direct_cache,
    );
    let mut direct_energy: [Real; 2] = [1.0, -2.0];
    repulsion_energy_atomwise(
        model.atomic_numbers(),
        GxtbRepulsionChargeLaw::decompiled_linear(
            model.repulsion().element.rep_zeff.as_slice(),
            model.repulsion().element.rep_q.as_slice(),
        ),
        &eeqbc_charges,
        &mut direct_cache,
        &mut direct_energy,
    );

    for (actual, expected) in atomwise_energy.iter().zip(direct_energy.iter()) {
        assert!(
            (actual - expected).abs() < 1.0e-14,
            "model energy mismatch: actual={actual}, expected={expected}"
        );
    }

    let mut potential = [10.0, 20.0];
    model
        .repulsion_charge_potential(input, &mut cache, &mut potential)
        .unwrap();
    let mut direct_potential = [10.0, 20.0];
    repulsion_charge_potential(
        model.atomic_numbers(),
        GxtbRepulsionChargeLaw::decompiled_linear(
            model.repulsion().element.rep_zeff.as_slice(),
            model.repulsion().element.rep_q.as_slice(),
        ),
        &eeqbc_charges,
        &mut direct_cache,
        &mut direct_potential,
    );

    for (actual, expected) in potential.iter().zip(direct_potential.iter()) {
        assert!(
            (actual - expected).abs() < 1.0e-14,
            "model potential mismatch: actual={actual}, expected={expected}"
        );
    }
}

#[test]
fn model_cache_owns_eeqbc2025_runtime_state() {
    let structure = test_structure();
    let model = Model::from_repulsion_model(&structure, repulsion_model()).unwrap();
    let cache = model.new_cache();

    assert_eq!(model.eeqbc2025().atomic_numbers(), model.atomic_numbers());
    assert_eq!(cache.eeqbc2025.charges.len(), model.atomic_numbers().len());
    assert_eq!(cache.eeqbc2025.amat.dim(), (3, 3));
    assert_eq!(cache.eeqbc2025.cmat.dim(), (3, 3));
    assert_eq!(model.eeqbc2025_parameters().elements.len(), 103);
}

#[test]
fn model_updates_eeqbc2025_preprocessing_state() {
    let structure = test_structure();
    let model = Model::from_repulsion_model(&structure, repulsion_model()).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let coordination_numbers = [0.25, 0.81];
    let mut cache = model.new_cache();

    model
        .update_eeqbc2025(
            crate::multicharge::eeqbc2025::Eeqbc2025Input {
                positions: positions.view(),
                translations: translations.view(),
                coordination_numbers: &coordination_numbers,
                total_charge: 1.0,
            },
            &mut cache,
        )
        .unwrap();

    assert_eq!(
        cache.eeqbc2025.coordination_numbers.as_slice().unwrap(),
        &coordination_numbers
    );
    assert_eq!(cache.eeqbc2025.total_charge, 1.0);
}

#[test]
fn model_solves_eeqbc2025_and_feeds_repulsion_from_cache() {
    let structure = test_structure();
    let model = Model::from_repulsion_model(&structure, repulsion_model()).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let mut cache = model.new_cache();

    model
        .solve_eeqbc2025(
            ChargeEquilibrationInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &mut cache,
        )
        .unwrap();

    assert!((cache.eeqbc2025.charges.sum()).abs() < 1.0e-12);
    assert!(cache
        .eeqbc2025
        .coordination_numbers
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0));
    assert!(cache
        .eeqbc2025
        .charges
        .iter()
        .all(|value| value.is_finite()));

    let energy = model
        .repulsion_energy_from_eeqbc_state(positions.view(), translations.view(), &mut cache)
        .unwrap();

    let mut direct_cache = model.new_cache();
    let direct_input = RepulsionInput {
        positions: positions.view(),
        translations: translations.view(),
        coordination_numbers: cache.eeqbc2025.coordination_numbers.as_slice().unwrap(),
        charges: cache.eeqbc2025.charges.as_slice().unwrap(),
    };
    let direct_energy = model
        .repulsion_energy(direct_input, &mut direct_cache)
        .unwrap();

    assert!((energy - direct_energy).abs() < 1.0e-14);
}

#[test]
fn model_builds_pre_scf_state_from_solved_eeqbc_and_qvszp_cn() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap();
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let mut cache = model.new_cache();
    model
        .solve_eeqbc2025(
            ChargeEquilibrationInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &mut cache,
        )
        .unwrap();
    let qvszp_cn = qvszp_coordination_numbers(&structure).unwrap();
    let internal_cn = [0.41, 0.52, 0.63];
    let d4s_rev_cn = [1.1, 1.2, 1.3];

    let state = model
        .pre_scf_state_from_solved_eeqbc(
            positions.view(),
            translations.view(),
            qvszp_cn.as_slice().unwrap(),
            &internal_cn,
            &d4s_rev_cn,
            &cache,
        )
        .expect("build g-xTB pre-SCF state from solved EEQBC cache");

    let eeqbc_charges = cache.eeqbc2025.charges.as_slice().unwrap();
    let eeqbc_cn = cache.eeqbc2025.coordination_numbers.as_slice().unwrap();
    assert_eq!(state.qvszp_charges(), eeqbc_charges);
    assert_eq!(state.eeqbc_charges(), eeqbc_charges);
    assert_eq!(state.coordination_numbers().eeqbc(), eeqbc_cn);
    assert_eq!(
        state.coordination_numbers().qvszp(),
        qvszp_cn.as_slice().unwrap()
    );
    assert_eq!(state.coordination_numbers().internal(), &internal_cn);
    assert_eq!(state.coordination_numbers().d4s_rev(), &d4s_rev_cn);

    let parameters = gxtb_qvszp_effective_charge_parameters();
    let expected_o = qvszp_effective_charge(
        eeqbc_charges[0],
        qvszp_cn[0],
        eeqbc_charges[0],
        parameters[7],
    );
    assert!(
        (state.qvszp_effective_charges()[0] - expected_o).abs() < 1.0e-14,
        "production pre-SCF should use solved EEQBC charges as q-vSZP q input"
    );
}

#[test]
fn model_builds_pre_scf_state_from_solved_eeqbc_and_ref_qvszp_cn() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap();
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let mut cache = model.new_cache();
    model
        .solve_eeqbc2025(
            ChargeEquilibrationInput {
                positions: positions.view(),
                translations: translations.view(),
                external_potential: None,
                total_charge: 0.0,
            },
            &mut cache,
        )
        .unwrap();
    let internal_cn = [0.41, 0.52, 0.63];
    let d4s_rev_cn = [1.1, 1.2, 1.3];

    let state = model
        .pre_scf_state_from_solved_eeqbc_with_source_qvszp_cn(
            &structure,
            translations.view(),
            &internal_cn,
            &d4s_rev_cn,
            &cache,
        )
        .expect("build g-xTB pre-SCF state with ref/qvSZP CN");
    let qvszp_cn = qvszp_coordination_numbers(&structure).unwrap();

    assert_eq!(
        state.coordination_numbers().qvszp(),
        qvszp_cn.as_slice().unwrap(),
        "production q-vSZP CN should come from ref/qvSZP ncoord_basq"
    );
    assert_eq!(state.coordination_numbers().internal(), &internal_cn);
    assert_eq!(state.coordination_numbers().d4s_rev(), &d4s_rev_cn);
    assert_eq!(
        state.qvszp_charges(),
        cache.eeqbc2025.charges.as_slice().unwrap()
    );
}

#[test]
fn model_prepares_finite_prescf_component_bundle_without_gfn_fallbacks() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap();
    let model = Model::from_gxtb_tables(&structure).unwrap();

    let prepared = model
        .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .expect("prepare finite g-xTB pre-SCF component bundle");

    assert_eq!(prepared.state.atomic_numbers(), model.atomic_numbers());
    assert_eq!(
        prepared.state.coordination_numbers().internal().len(),
        structure.natoms
    );
    assert_eq!(
        prepared.h0_basis.nao(),
        prepared.one_electron.hamiltonian.nrows()
    );
    assert_eq!(
        prepared.acp_basis.nao(),
        prepared.one_electron.hamiltonian.nrows()
    );
    assert!(prepared
        .one_electron
        .hamiltonian
        .iter()
        .all(|value| value.is_finite()));
    assert!(prepared.repulsion_energy.unwrap().is_finite());
    assert!(
        prepared.repulsion_energy.unwrap() > 0.0,
        "g-xTB prepared bundle should include charge-dependent repulsion"
    );
    assert!(
        (prepared.atomic_increment_energy - model.atomic_increment_energy().unwrap()).abs()
            < 1.0e-14,
        "prepared bundle should carry the SI Eq. 15 atomic increment"
    );
    assert_eq!(prepared.atomic_increment_energies.len(), structure.natoms);
    assert_eq!(prepared.repulsion_energies.as_ref().unwrap().len(), structure.natoms);
    assert!(
        (prepared.atomic_increment_energies.sum() - prepared.atomic_increment_energy).abs()
            < 1.0e-14,
        "prepared bundle atomwise increment should sum to the scalar increment"
    );
    assert!(
        (prepared.repulsion_energies.as_ref().unwrap().sum() - prepared.repulsion_energy.unwrap()).abs() < 1.0e-14,
        "prepared bundle atomwise repulsion should sum to the scalar repulsion"
    );

    let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap();
    let shell_selfenergy = gxtb_h0_shell_selfenergy_from_internal_cn(
        &h0,
        &prepared.h0_basis,
        &structure,
        &prepared.state,
    )
    .unwrap();
    let (full_h0_integrals, full_h_eht) = h0
        .build_integrals_and_hamiltonian_fused_with_metadata_cache(
            &structure,
            &prepared.h0_basis,
            Some(&shell_selfenergy),
            None,
        )
        .unwrap();
    let overlap_only_error = prepared
        .integrals
        .overlap
        .iter()
        .zip(full_h0_integrals.overlap.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, Real::max);
    let overlap_only_h_eht_error = prepared
        .one_electron
        .h_eht
        .iter()
        .zip(full_h_eht.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, Real::max);
    assert!(
            overlap_only_error <= 2.0e-14 && overlap_only_h_eht_error <= 2.0e-14,
            "overlap-only H0 setup differs from full fused traversal: overlap={overlap_only_error:.16e} H_EHT={overlap_only_h_eht_error:.16e}"
        );
    assert!(
        prepared.integrals.multipole_blocks.is_empty(),
        "H0-adapted setup must not retain unused dipole/quadrupole blocks"
    );

    let mut manual_cache = model.new_cache();
    model
        .solve_eeqbc2025(
            ChargeEquilibrationInput {
                positions: prepared.state.positions(),
                translations: prepared.state.translations(),
                external_potential: None,
                total_charge: 0.0,
            },
            &mut manual_cache,
        )
        .unwrap();
    let manual_state = model
        .pre_scf_state_from_solved_eeqbc_with_source_coordination_numbers(
            &structure,
            prepared.state.translations(),
            &manual_cache,
        )
        .unwrap();
    let manual_repulsion = model
        .repulsion_energy_from_pre_scf_state(&manual_state, &mut manual_cache)
        .unwrap();
    assert!(
        (prepared.repulsion_energy.unwrap() - manual_repulsion).abs() < 1.0e-14,
        "prepared bundle repulsion should come from the g-xTB pre-SCF state"
    );

    let independent_one_electron = model
        .hamiltonian_with_images(
            &structure,
            &prepared.h0_basis,
            prepared.integrals.clone(),
            &prepared.acp_basis,
            &prepared.state,
            prepared.state.translations(),
        )
        .expect("rebuild finite H1 through the independent fused image traversal");
    let h1_error = prepared
        .one_electron
        .h_h1_anisotropy
        .iter()
        .zip(independent_one_electron.h_h1_anisotropy.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, Real::max);
    let h_eht_error = prepared
        .one_electron
        .h_eht
        .iter()
        .zip(independent_one_electron.h_eht.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, Real::max);
    assert!(
        h_eht_error <= 2.0e-14,
        "fused finite H0 traversal and independent two-stage H_EHT disagree: {h_eht_error:.16e}"
    );
    assert!(
        h1_error <= 2.0e-14,
        "cached finite multipoles and independent image traversal disagree for H1: {h1_error:.16e}"
    );
}

#[test]
fn model_prepares_periodic_unrestricted_prescf_component_bundle_for_fe3o4() {
    let structure = magnetite_fe3o4_pbc_structure();
    assert_eq!(structure.periodic, PeriodicBoundary::Bulk);
    assert_eq!(structure.num_unpaired, 4);

    let translations =
        gxtb_lattice_translations(&structure, 30.0).expect("construct g-xTB periodic image list");
    assert!(
        translations.nrows() > 1,
        "PBC Fe3O4 must use image translations, got only {:?}",
        translations
    );
    assert_eq!(translations.ncols(), 3);
    assert_eq!(translations.row(0).to_vec(), vec![0.0, 0.0, 0.0]);

    let model = Model::from_gxtb_tables(&structure).unwrap();
    let finite_err = model
        .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .expect_err("finite constructor must reject PBC");
    assert!(finite_err.to_string().contains("finite g-xTB pre-SCF"));

    let prepared = model
        .prepare_periodic_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .expect("prepare periodic g-xTB pre-SCF component bundle");
    assert_eq!(prepared.state.atomic_numbers(), model.atomic_numbers());
    assert_eq!(prepared.state.translations().nrows(), translations.nrows());
    assert!(prepared.h0_basis.nao() > 0);
    assert_eq!(
        prepared.h0_basis.nao(),
        prepared.one_electron.hamiltonian.nrows()
    );
    assert_eq!(
        prepared.acp_basis.nao(),
        prepared.one_electron.hamiltonian.nrows()
    );
    assert!(prepared
        .one_electron
        .hamiltonian
        .iter()
        .all(|value| value.is_finite()));
    assert!(prepared
        .state
        .coordination_numbers()
        .qvszp()
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0));
    assert!(prepared
        .state
        .coordination_numbers()
        .internal()
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0));
    assert!(prepared
        .state
        .coordination_numbers()
        .d4s_rev()
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0));
    assert!(prepared.repulsion_energy.unwrap().is_finite());
    assert_eq!(prepared.atomic_increment_energies.len(), structure.natoms);
    assert_eq!(prepared.repulsion_energies.as_ref().unwrap().len(), structure.natoms);
    assert!(
        !prepared.integrals.multipole_blocks.is_empty(),
        "full-ledger periodic preparation must retain H0 multipoles"
    );

    let runtime = model
        .prepare_runtime_pre_scf_components_with_gxtb_defaults_for_capability(
            &structure,
            0.0,
            ResponseLevel::NuclearDerivatives,
        )
        .expect("prepare runtime-compact periodic g-xTB components");
    assert!(runtime.integrals.overlap.is_empty());
    assert!(runtime.integrals.multipole_blocks.is_empty());
    assert!(runtime.one_electron.h_eht.is_empty());
    assert!(runtime.one_electron.h_h1_anisotropy.is_empty());
    assert!(runtime.one_electron.h_acp.is_empty());
    let runtime_h0_error = matrix_frobenius_diff(
        runtime.one_electron.hamiltonian.view(),
        prepared.one_electron.hamiltonian.view(),
    );
    assert!(
        runtime_h0_error <= 2.0e-14,
        "runtime-compact and full-ledger periodic H0 differ: {runtime_h0_error:.16e}"
    );
    let runtime_overlap_error = matrix_frobenius_diff(
        runtime.scf_integrals.overlap.view(),
        prepared.scf_integrals.overlap.view(),
    );
    assert!(
        runtime_overlap_error <= 2.0e-14,
        "runtime-compact and full-ledger normal overlap differ: {runtime_overlap_error:.16e}"
    );
    assert_eq!(
        runtime.scf_integrals.multipole_blocks.len(),
        prepared.scf_integrals.multipole_blocks.len()
    );

    // The optimized preparation path supplies H_EHT and H1 directly from
    // their fused integral producers. Replay the former helper fallback to
    // pin exact numerical ownership while keeping duplicate traversals out
    // of the production path.
    let fallback_integrals =
        crate::scf::geometry::build_integral_bundle_for_structure(&prepared.h0_basis, &structure)
            .expect("build former periodic H0 input bundle");
    let fallback_one_electron = model
        .hamiltonian_with_acp(
            &structure,
            &prepared.h0_basis,
            fallback_integrals,
            &prepared.acp_basis,
            &prepared.state,
            prepared.state.translations(),
            GxtbPbcAcpContraction::Binary3dStubZero,
        )
        .expect("replay former periodic one-electron fallback");
    for (label, actual, expected) in [
        (
            "H_EHT",
            prepared.one_electron.h_eht.view(),
            fallback_one_electron.h_eht.view(),
        ),
        (
            "H1 anisotropy",
            prepared.one_electron.h_h1_anisotropy.view(),
            fallback_one_electron.h_h1_anisotropy.view(),
        ),
        (
            "H_ACP",
            prepared.one_electron.h_acp.view(),
            fallback_one_electron.h_acp.view(),
        ),
        (
            "assembled one-electron Hamiltonian",
            prepared.one_electron.hamiltonian.view(),
            fallback_one_electron.hamiltonian.view(),
        ),
    ] {
        let error = matrix_frobenius_diff(actual, expected);
        assert!(
            error <= 2.0e-14,
            "optimized periodic {label} differs from the former fallback: {error:.16e}"
        );
    }

    let prepared_default = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .expect("default g-xTB pre-SCF constructor must dispatch to PBC");
    assert_eq!(
        prepared_default.state.translations().nrows(),
        prepared.state.translations().nrows()
    );
    assert_eq!(
        prepared_default.state.coordination_numbers().internal(),
        prepared.state.coordination_numbers().internal()
    );
}

#[test]
fn gxtb_translations_retain_cross_cell_pairs_and_drop_unused_images() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Oxygen],
        vec![Point3::new(0.0, 1.0, 0.0), Point3::new(0.0, 119.0, 0.0)],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::from_diagonal_element(120.0)),
        PeriodicBoundary::Slab,
    );
    let images = gxtb_lattice_translations(&structure, 5.0).unwrap();
    assert_eq!(images.nrows(), 3);
    for target in [[0.0, 0.0, 0.0], [0.0, -120.0, 0.0], [0.0, 120.0, 0.0]] {
        assert!(
            images
                .rows()
                .into_iter()
                .any(|row| row.iter().zip(target).all(|(&a, b)| a == b)),
            "source adjacency requires {target:?}"
        );
    }
}

#[test]
fn gxtb_lattice_translations_follow_cutoff_module_for_skew_slab() {
    let lattice = Lattice::new(Matrix3::new(
        100.0, 99.0, 0.0, //
        0.0, 1.0, 0.0, //
        0.0, 0.0, 100.0,
    ));
    let structure = Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)])
        .unwrap()
        .with_lattice(lattice, PeriodicBoundary::Slab);

    let translations = gxtb_lattice_translations(&structure, 5.0).expect("g-xTB translation set");
    let expected_rows = mctc::lattice::bounded_lattice_translations_for_cutoff(&structure, 5.0)
        .expect("cutoff translation set");
    let expected = Array2::from_shape_vec(
        (expected_rows.len(), 3),
        expected_rows
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect(),
    )
    .expect("expected translation matrix");

    assert_eq!(
        sorted_translation_rows(translations.view()),
        sorted_translation_rows(expected.view())
    );
}

#[test]
fn periodic_prescf_uses_wigner_seitz_eeqbc_basis_producer_for_fe3o4() {
    let structure = magnetite_fe3o4_pbc_structure();
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_periodic_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .expect("prepare periodic g-xTB state with EEQBC/q-vSZP producer");

    let positions = model.positions_from_structure(&structure).unwrap();
    let lattice = gxtb_lattice_matrix(&structure).unwrap();
    let mut direct_periodic = model.new_cache();
    model
        .eeqbc2025()
        .solve_charges_periodic(
            Eeqbc2025PeriodicSolveInput {
                positions: positions.view(),
                lattice: lattice.view(),
                periodic: gxtb_periodic_flags(structure.periodic),
                external_potential: None,
                total_charge: 0.0,
            },
            model.eeqbc2025_parameters(),
            &mut direct_periodic.eeqbc2025,
        )
        .expect("direct periodic EEQBC solve");

    for (actual, expected) in prepared
        .state
        .eeqbc_charges()
        .iter()
        .zip(direct_periodic.eeqbc2025.charges.iter())
    {
        assert!(
                (actual - expected).abs() < 1.0e-12,
                "prepared q-vSZP producer must use periodic EEQBC charges: actual={actual}, expected={expected}"
            );
    }

    let mut finite_like = model.new_cache();
    model
        .solve_eeqbc2025(
            ChargeEquilibrationInput {
                positions: positions.view(),
                translations: prepared.state.translations(),
                external_potential: None,
                total_charge: 0.0,
            },
            &mut finite_like,
        )
        .expect("legacy explicit-image finite EEQBC solve");
    let charge_delta = prepared
        .state
        .eeqbc_charges()
        .iter()
        .zip(finite_like.eeqbc2025.charges.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .sum::<Real>();
    assert!(
            charge_delta > 1.0e-8,
            "periodic EEQBC producer must be distinguishable from the legacy finite explicit-image solve"
        );

    assert!(prepared
        .state
        .qvszp_effective_charges()
        .iter()
        .all(|value| value.is_finite()));
    assert!(prepared
        .state
        .h0_qvszp_effective_charges()
        .iter()
        .all(|value| value.is_finite()));
}

#[cfg(feature = "gxtb-audit")]
#[test]
fn qvszp_h0_source_generator_reassembles_finite_water_boundary() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap();
    let model = Model::from_gxtb_tables(&structure).unwrap();

    let recovered = model
        .qvszp_h0_source_generator_with_gxtb_defaults(&structure, 0.0)
        .expect("recover finite q-vSZP/H0 source generator");
    let prepared = model
        .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .expect("prepare finite pre-SCF reference path");

    assert_eq!(
        recovered.state.atomic_numbers(),
        prepared.state.atomic_numbers()
    );
    assert_eq!(
        recovered.state.qvszp_effective_charges(),
        prepared.state.qvszp_effective_charges()
    );
    assert_eq!(
        recovered.state.h0_qvszp_effective_charges(),
        prepared.state.h0_qvszp_effective_charges()
    );
    assert_eq!(recovered.qvszp_basis.nao(), recovered.h0_basis.nao());
    assert_eq!(
        recovered.h0_basis.nao(),
        recovered.one_electron.hamiltonian.nrows()
    );
    assert_eq!(
        recovered.h0_shell_selfenergy.len(),
        recovered.h0_basis.nsh,
        "CN-shifted H0 shell energies must be shell-resolved"
    );

    let qeff_delta = recovered
        .state
        .qvszp_effective_charges()
        .iter()
        .zip(recovered.state.h0_qvszp_effective_charges().iter())
        .map(|(normal, h0)| (normal - h0).abs())
        .sum::<Real>();
    assert!(
        qeff_delta > 1.0e-6,
        "H0 q-vSZP parameter scaling must produce a distinct qeff channel"
    );

    let recomposed = &(&recovered.one_electron.h_eht + &recovered.one_electron.h_h1_anisotropy)
        + &recovered.one_electron.h_acp;
    assert!(
        matrix_frobenius_diff(recomposed.view(), recovered.one_electron.hamiltonian.view())
            < 1.0e-14,
        "one-electron boundary must be H_EHT + released static H1 + H_ACP"
    );
    assert!(
        matrix_frobenius_diff(
            recovered.one_electron.h_eht.view(),
            prepared.one_electron.h_eht.view()
        ) < 1.0e-14,
        "recovered H0 generator must match prepared finite H_EHT"
    );
    assert_symmetric_matrix(recovered.one_electron.h_eht.view(), 1.0e-12);
}

#[cfg(feature = "gxtb-audit")]
#[test]
fn qvszp_h0_source_generator_exercises_fe3o4_pbc_spin_boundary() {
    let structure = magnetite_fe3o4_pbc_structure();
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let recovered = model
        .qvszp_h0_source_generator_with_gxtb_defaults(&structure, 0.0)
        .expect("recover Fe3O4 PBC q-vSZP/H0 source generator");
    let central = model
        .qvszp_h0_source_generator_with_explicit_translations(
            &structure,
            0.0,
            array![[0.0, 0.0, 0.0]].view(),
        )
        .expect("recover central-image Fe3O4 q-vSZP/H0 source generator");

    assert_eq!(structure.num_unpaired, 4);
    assert!(
        recovered.state.translations().nrows() > 1,
        "Fe3O4 PBC generator must carry explicit image translations"
    );
    assert!(recovered
        .state
        .qvszp_effective_charges()
        .iter()
        .all(|value| value.is_finite()));
    assert!(recovered
        .state
        .h0_qvszp_effective_charges()
        .iter()
        .all(|value| value.is_finite()));
    assert!(recovered
        .h0_shell_selfenergy
        .iter()
        .all(|value| value.is_finite()));
    assert_eq!(
        recovered.h0_basis.nao(),
        recovered.one_electron.h_eht.nrows()
    );
    assert_symmetric_matrix(recovered.one_electron.h_eht.view(), 1.0e-10);

    let pbc_h0_delta = matrix_frobenius_diff(
        recovered.one_electron.h_eht.view(),
        central.one_electron.h_eht.view(),
    );
    assert!(
        pbc_h0_delta > 1.0e-8,
        "Fe3O4 periodic q-vSZP/H0 source must differ from the central-image H0 path"
    );
}

#[test]
fn one_electron_eht_acp_uses_explicit_pbc_images_for_fe3o4() {
    let structure = magnetite_fe3o4_pbc_structure();
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let translations =
        gxtb_lattice_translations(&structure, 30.0).expect("construct g-xTB periodic image list");
    let central = array![[0.0, 0.0, 0.0]];

    let prepared = model
        .prepare_pre_scf_components_with_explicit_translations(&structure, 0.0, translations.view())
        .expect("prepare PBC state and one-electron bundle");

    let paper_periodic_one = model
        .hamiltonian_with_acp(
            &structure,
            &prepared.h0_basis,
            prepared.integrals.clone(),
            &prepared.acp_basis,
            &prepared.state,
            translations.view(),
            GxtbPbcAcpContraction::SumOverlapThenContract,
        )
        .expect("build paper-periodic one-electron bundle from same PBC state");
    let central_one = model
        .hamiltonian_with_acp(
            &structure,
            &prepared.h0_basis,
            prepared.integrals.clone(),
            &prepared.acp_basis,
            &prepared.state,
            central.view(),
            GxtbPbcAcpContraction::SumOverlapThenContract,
        )
        .expect("build paper-central one-electron bundle from same PBC state");

    let acp_central_direct = model
        .acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
            &structure,
            &prepared.acp_basis,
            &prepared.state,
            central.view(),
            GxtbPbcAcpContraction::SumOverlapThenContract,
        )
        .expect("build paper-central ACP directly");
    let acp_legacy = model
        .acp_hamiltonian_from_pre_scf_state(&structure, &prepared.acp_basis, &prepared.state)
        .expect("build legacy finite-cell ACP");
    assert!(
        matrix_frobenius_diff(acp_central_direct.view(), acp_legacy.view()) < 1.0e-12,
        "explicit zero-translation paper ACP must replay the finite-cell overlap-product producer"
    );
    assert!(
        prepared
            .one_electron
            .h_acp
            .iter()
            .all(|value| *value == 0.0),
        "binary-facing PBC ACP default must remain the recovered zero gate"
    );

    let eht_delta =
        matrix_frobenius_diff(paper_periodic_one.h_eht.view(), central_one.h_eht.view());
    let acp_delta =
        matrix_frobenius_diff(paper_periodic_one.h_acp.view(), central_one.h_acp.view());
    assert!(
        eht_delta > 1.0e-8,
        "periodic EHT image producer should modify Fe3O4 H_EHT; delta={eht_delta:e}"
    );
    assert!(
        acp_delta > 1.0e-8,
        "paper-periodic ACP image producer should modify Fe3O4 H_ACP; delta={acp_delta:e}"
    );

    assert_symmetric_matrix(paper_periodic_one.h_eht.view(), 1.0e-10);
    assert_symmetric_matrix(paper_periodic_one.h_acp.view(), 1.0e-10);
    assert!(paper_periodic_one
        .hamiltonian
        .iter()
        .all(|value| value.is_finite()));
}

#[test]
fn binary_observed_pbc_acp_stub_zero_for_fe3o4() {
    let structure = magnetite_fe3o4_pbc_structure();
    let model = Model::from_gxtb_tables(&structure).unwrap();
    let translations =
        gxtb_lattice_translations(&structure, 30.0).expect("construct g-xTB periodic image list");

    let prepared = model
        .prepare_pre_scf_components_with_explicit_translations(&structure, 0.0, translations.view())
        .expect("prepare PBC state and one-electron bundle");

    let binary_acp = model
        .acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
            &structure,
            &prepared.acp_basis,
            &prepared.state,
            translations.view(),
            GxtbPbcAcpContraction::Binary3dStubZero,
        )
        .expect("build binary-stub ACP");
    assert!(
        binary_acp.iter().all(|value| *value == 0.0),
        "recovered Fe3O4/PBC binary ACP path must be an exact zero matrix"
    );

    let paper_acp = model
        .acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
            &structure,
            &prepared.acp_basis,
            &prepared.state,
            translations.view(),
            GxtbPbcAcpContraction::SumOverlapThenContract,
        )
        .expect("build paper-default ACP");
    let paper_norm = matrix_frobenius_diff(paper_acp.view(), binary_acp.view());
    assert!(
        paper_norm > 1.0e-6,
        "paper-default periodic ACP should remain distinct from binary-stub parity mode"
    );

    let binary_one = model
        .hamiltonian_with_acp(
            &structure,
            &prepared.h0_basis,
            prepared.integrals.clone(),
            &prepared.acp_basis,
            &prepared.state,
            translations.view(),
            GxtbPbcAcpContraction::Binary3dStubZero,
        )
        .expect("build one-electron bundle with binary-stub ACP");
    assert!(
        matrix_frobenius_diff(binary_one.h_acp.view(), binary_acp.view()) < 1.0e-14,
        "one-electron binary-stub ACP must use the explicit zero matrix"
    );
    assert!(
        matrix_frobenius_diff(
            binary_one.hamiltonian.view(),
            (&binary_one.h_eht + &binary_one.h_h1_anisotropy).view(),
        ) < 1.0e-14,
        "with binary-stub ACP, H_total must equal H_EHT plus released static H1"
    );
}

#[test]
fn model_repulsion_rejects_missing_charge_state() {
    let structure = test_structure();
    let model = Model::from_repulsion_model(&structure, repulsion_model()).unwrap();
    let mut cache = model.new_cache();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let coordination_numbers = [0.25, 0.81];
    let eeqbc_charges = [0.5];
    let input = RepulsionInput {
        positions: positions.view(),
        translations: translations.view(),
        coordination_numbers: &coordination_numbers,
        charges: &eeqbc_charges,
    };

    let err = model
        .repulsion_energy(input, &mut cache)
        .expect_err("missing repulsion charges must not use an alternate charge source");
    assert!(err.to_string().contains("charges"));
}

#[test]
fn binary_repulsion_tables_cover_h_to_lr_and_match_spot_values() {
    use crate::xtb::gxtb_param_data::{
        MAX_ELEM, REP_ALPHA, REP_CN, REP_K1, REP_Q, REP_ROFFSET, REP_RVDW_SCALE, REP_ZEFF,
    };

    assert_eq!(MAX_ELEM, 103);
    assert_eq!(REP_ZEFF.len(), MAX_ELEM);
    assert_eq!(REP_ROFFSET.len(), MAX_ELEM);
    assert_eq!(REP_Q.len(), MAX_ELEM);
    assert_eq!(REP_K1.len(), MAX_ELEM);
    assert_eq!(REP_CN.len(), MAX_ELEM);
    assert_eq!(REP_ALPHA.len(), MAX_ELEM);
    assert_eq!(REP_RVDW_SCALE.len(), MAX_ELEM);

    let h = 0;
    let o = 7;
    let lr = 102;
    assert!((REP_ZEFF[h] - 1.1651363509999999).abs() < 1.0e-15);
    assert!((REP_ROFFSET[h] - 0.26050950699999997).abs() < 1.0e-15);
    assert!((REP_Q[h] - -0.0081209590000000005).abs() < 1.0e-15);
    assert!((REP_K1[h] - -0.3590022732).abs() < 1.0e-15);
    assert!((REP_CN[h] - -0.053167981199999999).abs() < 1.0e-15);
    assert!((REP_ALPHA[h] - 2.3064151254).abs() < 1.0e-15);
    assert!((REP_RVDW_SCALE[h] - 0.5291772109044924).abs() < 1.0e-15);

    assert!((REP_ZEFF[o] - 2.7937777511999999).abs() < 1.0e-15);
    assert!((REP_ROFFSET[o] - 0.46724014990000001).abs() < 1.0e-15);
    assert!((REP_Q[o] - -0.0193806701).abs() < 1.0e-15);
    assert!((REP_K1[o] - 0.055733706899999999).abs() < 1.0e-15);
    assert!((REP_CN[o] - -0.040498226999999998).abs() < 1.0e-15);
    assert!((REP_ALPHA[o] - 1.6076347345999999).abs() < 1.0e-15);
    assert!((REP_RVDW_SCALE[o] - 0.5715113877768518).abs() < 1.0e-15);

    assert!((REP_ZEFF[lr] - 5.2393061513000001).abs() < 1.0e-15);
    assert!((REP_ROFFSET[lr] - 0.4006046553).abs() < 1.0e-15);
    assert!((REP_Q[lr] - 0.031643432300000003).abs() < 1.0e-15);
    assert!((REP_K1[lr] - 1.2036730171000001).abs() < 1.0e-15);
    assert!((REP_CN[lr] - -0.070746801499999998).abs() < 1.0e-15);
    assert!((REP_ALPHA[lr] - 0.94867339939999995).abs() < 1.0e-15);
    assert!((REP_RVDW_SCALE[lr] - 0.5291772109044924).abs() < 1.0e-15);

    let parameters = ElementRepulsionParameters::from_gxtb_tables();
    assert_eq!(parameters.rep_alpha.as_slice(), REP_ALPHA);
    assert_eq!(parameters.rep_cn.as_slice(), REP_CN);
    assert_eq!(parameters.rep_zeff.as_slice(), REP_ZEFF);
    assert_eq!(parameters.rep_q.as_slice(), REP_Q);
}

#[test]
fn default_repulsion_model_uses_binary_pair_tables_for_water_elements() {
    let model = RepulsionModel::from_gxtb_tables_for_elements(&[1, 8]).unwrap();
    let hh = model.parameters.pairs[[0, 0]];
    let oh = model.parameters.pairs[[0, 1]];
    let oo = model.parameters.pairs[[1, 1]];

    assert!((model.parameters.cutoff - 25.0).abs() < 1.0e-15);
    assert!((hh.r_offset - 0.26050950699999997).abs() < 1.0e-15);
    assert!((oh.r_offset - 0.34888465300304494).abs() < 1.0e-15);
    assert!((oo.r_offset - 0.46724014990000001).abs() < 1.0e-15);

    assert!((oh.inverse.first_order - -0.15163428315).abs() < 1.0e-15);
    assert!((oh.inverse.second_order - 0.010321192036916525).abs() < 1.0e-15);
    assert!((oh.inverse.scale - 2.263872).abs() < 1.0e-15);
    assert!((oh.inverse.third_order - 0.011095539524126988).abs() < 1.0e-15);
    assert!((oh.inverse.fourth_order - 0.011607795128002491).abs() < 1.0e-15);

    assert!((oh.damping.primary_exponent - 1.5).abs() < 1.0e-15);
    assert!((oh.damping.secondary_alpha_scale - 0.73).abs() < 1.0e-15);
    assert!((oh.damping.secondary_weight - 0.0046511298).abs() < 1.0e-15);
    assert!((oh.damping.secondary_exponent - 2.0).abs() < 1.0e-15);

    assert_eq!(model.parameters.pairs[[1, 0]], oh);
}

#[test]
fn model_from_gxtb_tables_uses_structure_element_order() {
    let structure = test_structure();
    let model = Model::from_gxtb_tables(&structure).unwrap();

    assert_eq!(model.atomic_numbers(), &[1, 8]);
    assert_eq!(model.unique_atomic_numbers(), &[1, 8]);
    assert_eq!(model.element_ids(), &[0, 1]);
    assert!((model.repulsion().parameters.pairs[[0, 1]].inverse.scale - 2.263872).abs() < 1.0e-15);
}
