use super::{
    gxtb_h0_shell_selfenergy_from_internal_cn, gxtb_lattice_matrix, gxtb_lattice_translations,
    gxtb_periodic_flags, AtomicEnvironmentInput, ChargeEquilibrationInput, CoordinationView,
    ElementRepulsionParameters, Model, RepulsionModel, ResponseLevel,
};
use crate::coulomb::shell::shell_coulomb_cache;
use crate::electronic::ElectronicState;
use crate::multicharge::eeqbc2025::Eeqbc2025PeriodicSolveInput;
use crate::repulsion::gxtb::{
    GxtbRepulsionDamping, GxtbRepulsionInverseKernel, GxtbRepulsionPairParameters,
    GxtbRepulsionParameters,
};
use crate::scf::potential::ScfPotentialScratch;
use crate::xtb::acp::GxtbPbcAcpContraction;
use crate::xtb::gxtb::charge::{FirstOrder, FourthOrder, SecondOrder, ThirdOrder};
use crate::xtb::h0::CoreHamiltonian;
use crate::xtb::qvszp::{
    QvszpBasisTable, QvszpEffectiveChargeParameters, QvszpElementBasis, QvszpPrimitive, QvszpShell,
    QvszpStandaloneScalingParameters,
};
use mctc::env::Real;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::{array, Array2};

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

fn test_structure() -> Structure {
    Structure::new(
        vec![Element::Hydrogen, Element::Oxygen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.0, 0.0)],
    )
    .unwrap()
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
fn model_shell_tb_potential_and_energy_match_component_references() {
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

    let tb1 = FirstOrder::from_gxtb_tables(&structure, &basis, &internal_cn)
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
    // Current-release TB3 is shell-only and has no atom writeback.
    tb3.accumulate_shell_resolved_potential_into(&basis, wfn.qsh[0].view(), tb3_shell.view_mut())
        .expect("third-order current-release shell potential");
    expected_vsh += &tb3_shell;
    tb4.accumulate_shell_resolved_potential_into(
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

    let mut runtime = model
        .shell_tb_runtime_from_pre_scf_state(&structure, &basis, &state)
        .expect("build g-xTB shell TB runtime");
    let energy = model
        .shell_tb_energy_from_pre_scf_state(&structure, &basis, &state, &wfn, &mut runtime)
        .expect("evaluate g-xTB shell TB energy");

    let expected_onsite = tb1
        .onsite_energy(&basis, wfn.qat[0].view(), wfn.qsh[0].view())
        .unwrap();
    let expected_offsite = tb1
        .offsite_energy_from_potential(wfn.qsh[0].view(), offsite.view())
        .unwrap();
    let expected_second_order = tb2_cache.energy(&wfn.qsh[0]).unwrap();
    let expected_third_order = tb3
        .energy(&basis, wfn.qat[0].view(), wfn.qsh[0].view())
        .unwrap();
    let expected_fourth_order = tb4
        .shell_resolved_energy(&basis, wfn.qsh[0].view())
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
    assert_eq!(
        prepared.repulsion_energies.as_ref().unwrap().len(),
        structure.natoms
    );
    assert!(
        (prepared.atomic_increment_energies.sum() - prepared.atomic_increment_energy).abs()
            < 1.0e-14,
        "prepared bundle atomwise increment should sum to the scalar increment"
    );
    assert!(
        (prepared.repulsion_energies.as_ref().unwrap().sum() - prepared.repulsion_energy.unwrap())
            .abs()
            < 1.0e-14,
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
    assert_eq!(
        prepared.repulsion_energies.as_ref().unwrap().len(),
        structure.natoms
    );
    assert!(
        !prepared.integrals.multipole_blocks.is_empty(),
        "full-ledger periodic preparation must retain H0 multipoles"
    );

    // The prepared q-vSZP producer must use the periodic EEQBC solve, not the
    // finite explicit-image solve.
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
    // of the production path. Both producers must use the physical periodic
    // projector product; the released zero stub has its own audit below.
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
            GxtbPbcAcpContraction::SumOverlapThenContract,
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
