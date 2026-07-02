#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::r#type::Cgto;
    use crate::basis::BasisSet;
    use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
    use crate::xtb::gxtb::{GxtbModel, GxtbPrescfInput};
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;
    use ndarray::{array, Array2, Array3};
    use std::fs;
    use std::path::PathBuf;

    #[derive(Debug, serde::Deserialize)]
    struct GxtbKfockFixture {
        nao: usize,
        density: Vec<Vec<Real>>,
        overlap: Vec<Vec<Real>>,
        ao_fock_cache: Vec<Vec<Real>>,
        current_source_candidate_base_prefix: Vec<Vec<Real>>,
    }

    fn assert_close(label: &str, actual: f64, expected: f64, tol: f64) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "{label}: got {actual:.16e}, expected {expected:.16e}, diff {diff:.3e}, tol {tol:.3e}"
        );
    }

    fn gxtb_fixture_file(path: &[&str]) -> PathBuf {
        let mut root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb");
        for segment in path {
            root.push(segment);
        }
        root
    }

    fn load_gxtb_kfock_fixture() -> GxtbKfockFixture {
        let path = gxtb_fixture_file(&["water", "mfx_get_kfock_call2.json"]);
        let payload = fs::read_to_string(path).expect("read g-xTB get_kfock fixture");
        serde_json::from_str(&payload).expect("parse g-xTB get_kfock fixture")
    }

    fn matrix_from_rows(rows: &[Vec<Real>], n: usize, label: &str) -> Array2<Real> {
        assert_eq!(rows.len(), n, "{label} row count");
        let mut values = Vec::with_capacity(n * n);
        for (row_idx, row) in rows.iter().enumerate() {
            assert_eq!(row.len(), n, "{label} column count at row {row_idx}");
            values.extend_from_slice(row);
        }
        Array2::from_shape_vec((n, n), values).unwrap()
    }

    fn onecenter_shell_tensor_from_current_source_candidate(
        fixture: &GxtbKfockFixture,
        basis: &BasisSet,
    ) -> Array3<Real> {
        let max_shells = basis.nsh_at.iter().copied().max().unwrap_or(0);
        let nat = basis.nsh_at.len();
        let needed = max_shells * max_shells * nat;
        let flat = fixture
            .current_source_candidate_base_prefix
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect::<Vec<_>>();
        assert!(
            flat.len() >= needed,
            "binary get_kfock source candidate has {} flattened values but needs {needed}",
            flat.len()
        );
        let mut tensor = Array3::zeros((max_shells, max_shells, nat));
        for atom in 0..nat {
            for local_source in 0..basis.nsh_at[atom] {
                for local_target in 0..basis.nsh_at[atom] {
                    let index =
                        atom * max_shells * max_shells + local_target + max_shells * local_source;
                    tensor[[local_target, local_source, atom]] = flat[index];
                }
            }
        }
        tensor
    }

    fn assert_matrix_close(
        label: &str,
        actual: &Array2<Real>,
        expected: &Array2<Real>,
        tolerance: Real,
    ) {
        assert_eq!(actual.dim(), expected.dim(), "{label} dimensions");
        let mut max_diff = 0.0;
        let mut max_pos = (0, 0);
        for row in 0..actual.nrows() {
            for col in 0..actual.ncols() {
                let diff = (actual[[row, col]] - expected[[row, col]]).abs();
                if diff > max_diff {
                    max_diff = diff;
                    max_pos = (row, col);
                }
            }
        }
        assert!(
            max_diff <= tolerance,
            "{label}: max diff {max_diff:.16e} at ({}, {}), actual={:.16e}, expected={:.16e}, tolerance={tolerance:.1e}",
            max_pos.0,
            max_pos.1,
            actual[[max_pos.0, max_pos.1]],
            expected[[max_pos.0, max_pos.1]]
        );
    }

    fn water_structure_for_binary_kfock_fixture() -> Structure {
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

    fn water_prescf_basis_for_binary_kfock_fixture() -> (Structure, GxtbModel, BasisSet) {
        let structure = water_structure_for_binary_kfock_fixture();
        let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
        let positions = model
            .positions_from_structure(&structure)
            .expect("lower water positions");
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
            .expect("solve g-xTB EEQBC");
        let d4s_rev_cn = [0.0, 0.0, 0.0];
        let state = model
            .pre_scf_state_from_solved_eeqbc_with_source_qvszp_and_internal_cn(
                &structure,
                translations.view(),
                &d4s_rev_cn,
                &cache,
            )
            .expect("build production g-xTB pre-SCF state");
        let basis = model
            .h0_qvszp_basis_set_from_pre_scf_state_with_gxtb_defaults(&structure, &state)
            .expect("lower g-xTB H0 q-vSZP basis");
        (structure, model, basis)
    }

    #[test]
    fn mfx_average_matches_si_eq_150() {
        let actual = mfx_average(4.0, 9.0, 2.0);
        let expected = 72.0 / 13.0;
        assert_close("SI Eq. 150 f_avg", actual, expected, 1.0e-15);
    }

    #[test]
    fn mfx_fock_matches_si_eq_153_for_two_ao_case() {
        let overlap = array![[1.0, 0.2], [0.2, 1.0]];
        let density = array![[0.8, 0.1], [0.1, 0.4]];
        let gamma = array![[0.7, 0.3], [0.3, 0.6]];

        let fock = mfx_fock_matrix(overlap.view(), density.view(), gamma.view()).unwrap();

        assert_close("MFX F(0,0)", fock[[0, 0]], -0.2938, 1.0e-13);
        assert_close("MFX F(0,1)", fock[[0, 1]], -0.07395, 1.0e-13);
        assert_close("MFX F(1,0)", fock[[1, 0]], -0.07395, 1.0e-13);
        assert_close("MFX F(1,1)", fock[[1, 1]], -0.1366, 1.0e-13);

        let energy = mfx_energy_from_fock(fock.view(), density.view()).unwrap();
        assert_close(
            "SI Eq. 152 MFX energy",
            energy,
            -0.15223500000000004,
            1.0e-13,
        );
    }

    #[test]
    fn mfx_dense_fock_contribution_adds_eq_153_matrix_and_energy() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.1],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![0.9],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
            ],
        )
        .unwrap();
        let overlap = array![[1.0, 0.2], [0.2, 1.0]];
        let density = array![[0.8, 0.1], [0.1, 0.4]];
        let gamma = array![[0.7, 0.3], [0.3, 0.6]];
        let densities = vec![density.clone()];
        let mut fock = vec![array![[0.05, 0.01], [0.01, -0.02]]];

        let mut contribution = GxtbMfxDenseFock::from_ao_gamma(gamma.clone()).unwrap();
        let expected_delta = mfx_fock_matrix(overlap.view(), density.view(), gamma.view()).unwrap();
        contribution
            .add_fock(
                DenseFockInput {
                    structure: &structure,
                    basis: &basis,
                    overlap: &overlap,
                    density: &densities,
                    nspin: 1,
                    charge_shell_charges: None,
                },
                &mut fock,
            )
            .unwrap();

        for ((actual, base), delta) in fock[0]
            .iter()
            .zip([0.05, 0.01, 0.01, -0.02])
            .zip(expected_delta.iter())
        {
            assert_close(
                "MFX dense Fock contribution",
                actual - base,
                *delta,
                1.0e-13,
            );
        }

        let energy = contribution
            .energy(DenseFockInput {
                structure: &structure,
                basis: &basis,
                overlap: &overlap,
                density: &densities,
                nspin: 1,
                charge_shell_charges: None,
            })
            .unwrap();
        assert_close(
            "MFX dense contribution energy",
            energy,
            mfx_energy_from_fock(expected_delta.view(), density.view()).unwrap(),
            1.0e-13,
        );
    }

    #[test]
    fn ofx_dense_fock_contribution_adds_eq_159_matrix_and_energy() {
        let structure =
            Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![vec![
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.4],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.8],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ]],
        )
        .unwrap();
        let overlap = array![
            [1.0, 0.12, -0.04, 0.07],
            [0.12, 1.0, 0.21, -0.16],
            [-0.04, 0.21, 1.0, 0.19],
            [0.07, -0.16, 0.19, 1.0]
        ];
        let density = array![
            [0.8, 0.1, -0.2, 0.05],
            [0.1, 0.6, 0.03, -0.04],
            [-0.2, 0.03, 0.7, 0.08],
            [0.05, -0.04, 0.08, 0.5]
        ];
        let lambda = array![
            [0.0, 0.4, 0.5, 0.6],
            [0.4, 1.1, 0.2, 0.3],
            [0.5, 0.2, 1.2, 0.25],
            [0.6, 0.3, 0.25, 1.3]
        ];
        let densities = vec![density.clone()];
        let mut fock = vec![array![
            [0.03, 0.01, 0.02, -0.04],
            [0.01, -0.02, 0.04, 0.05],
            [0.02, 0.04, 0.06, -0.01],
            [-0.04, 0.05, -0.01, 0.07]
        ]];

        let dual_density = ofx_dual_density(overlap.view(), density.view()).unwrap();
        let expected_delta =
            ofx_fock_from_dual_density(&basis, overlap.view(), dual_density.view(), lambda.view())
                .unwrap();
        let expected_energy =
            ofx_energy_from_dual_density(&basis, dual_density.view(), lambda.view()).unwrap();
        let base_fock = fock[0].clone();

        let mut contribution = GxtbOfxDenseFock::from_lambda(lambda.clone()).unwrap();
        contribution
            .add_fock(
                DenseFockInput {
                    structure: &structure,
                    basis: &basis,
                    overlap: &overlap,
                    density: &densities,
                    nspin: 1,
                    charge_shell_charges: None,
                },
                &mut fock,
            )
            .unwrap();

        for ((actual, base), delta) in fock[0]
            .iter()
            .zip(base_fock.iter())
            .zip(expected_delta.iter())
        {
            assert_close(
                "OFX dense Fock contribution",
                actual - base,
                *delta,
                1.0e-13,
            );
        }

        let energy = contribution
            .energy(DenseFockInput {
                structure: &structure,
                basis: &basis,
                overlap: &overlap,
                density: &densities,
                nspin: 1,
                charge_shell_charges: None,
            })
            .unwrap();
        assert_close(
            "OFX dense contribution energy",
            energy,
            expected_energy,
            1.0e-13,
        );
    }

    #[test]
    fn mfx_ofx_dense_fock_contribution_adds_verified_exchange_terms() {
        let structure =
            Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![vec![
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.4],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.8],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ]],
        )
        .unwrap();
        let overlap = array![
            [1.0, 0.12, -0.04, 0.07],
            [0.12, 1.0, 0.21, -0.16],
            [-0.04, 0.21, 1.0, 0.19],
            [0.07, -0.16, 0.19, 1.0]
        ];
        let density = array![
            [0.8, 0.1, -0.2, 0.05],
            [0.1, 0.6, 0.03, -0.04],
            [-0.2, 0.03, 0.7, 0.08],
            [0.05, -0.04, 0.08, 0.5]
        ];
        let gamma = array![
            [0.7, 0.3, 0.35, 0.4],
            [0.3, 0.6, 0.45, 0.5],
            [0.35, 0.45, 0.65, 0.55],
            [0.4, 0.5, 0.55, 0.75]
        ];
        let lambda = array![
            [0.0, 0.4, 0.5, 0.6],
            [0.4, 1.1, 0.2, 0.3],
            [0.5, 0.2, 1.2, 0.25],
            [0.6, 0.3, 0.25, 1.3]
        ];
        let densities = vec![density.clone()];
        let mut fock = vec![array![
            [0.03, 0.01, 0.02, -0.04],
            [0.01, -0.02, 0.04, 0.05],
            [0.02, 0.04, 0.06, -0.01],
            [-0.04, 0.05, -0.01, 0.07]
        ]];

        let expected_mfx = mfx_fock_matrix(overlap.view(), density.view(), gamma.view()).unwrap();
        let dual_density = ofx_dual_density(overlap.view(), density.view()).unwrap();
        let expected_ofx =
            ofx_fock_from_dual_density(&basis, overlap.view(), dual_density.view(), lambda.view())
                .unwrap();
        let expected_energy = mfx_energy_from_fock(expected_mfx.view(), density.view()).unwrap()
            + ofx_energy_from_dual_density(&basis, dual_density.view(), lambda.view()).unwrap();
        let base_fock = fock[0].clone();

        let mut contribution = GxtbMfxOfxDenseFock::new(
            GxtbMfxDenseFock::from_ao_gamma(gamma.clone()).unwrap(),
            GxtbOfxDenseFock::from_lambda(lambda.clone()).unwrap(),
        )
        .unwrap();
        contribution
            .add_fock(
                DenseFockInput {
                    structure: &structure,
                    basis: &basis,
                    overlap: &overlap,
                    density: &densities,
                    nspin: 1,
                    charge_shell_charges: None,
                },
                &mut fock,
            )
            .unwrap();

        for ((actual, base), (mfx, ofx)) in fock[0]
            .iter()
            .zip(base_fock.iter())
            .zip(expected_mfx.iter().zip(expected_ofx.iter()))
        {
            assert_close(
                "combined MFX+OFX dense Fock contribution",
                actual - base,
                *mfx + *ofx,
                1.0e-13,
            );
        }

        let energy = contribution
            .energy(DenseFockInput {
                structure: &structure,
                basis: &basis,
                overlap: &overlap,
                density: &densities,
                nspin: 1,
                charge_shell_charges: None,
            })
            .unwrap();
        assert_close(
            "combined MFX+OFX dense contribution energy",
            energy,
            expected_energy,
            1.0e-13,
        );
    }

    #[test]
    fn recovered_kfock_dense_runtime_matches_binary_get_kfock_water_call2_cache() {
        let fixture = load_gxtb_kfock_fixture();
        let (structure, _model, basis) = water_prescf_basis_for_binary_kfock_fixture();
        assert_eq!(basis.nao(), fixture.nao, "g-xTB water AO count");
        let density = matrix_from_rows(&fixture.density, fixture.nao, "binary get_kfock density");
        let overlap = matrix_from_rows(&fixture.overlap, fixture.nao, "binary get_kfock overlap");
        let expected = matrix_from_rows(
            &fixture.ao_fock_cache,
            fixture.nao,
            "binary get_kfock AO Fock cache",
        );
        let densities = vec![density];
        let mut actual = vec![Array2::zeros((fixture.nao, fixture.nao))];
        let source_tensor =
            onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);
        let mut contribution = GxtbKfockDenseFock::from_onecenter_shell_tensor(source_tensor)
            .expect("build recovered get_kfock dense Fock runtime");

        contribution
            .add_fock(
                DenseFockInput {
                    structure: &structure,
                    basis: &basis,
                    overlap: &overlap,
                    density: &densities,
                    nspin: 1,
                    charge_shell_charges: None,
                },
                &mut actual,
            )
            .expect("assemble recovered get_kfock dense Fock");

        assert_matrix_close(
            "recovered get_kfock dense Fock against binary get_kfock water call 2",
            &actual[0],
            &expected,
            1.0e-8,
        );
    }

    #[test]
    fn combined_exchange_can_run_explicit_recovered_kfock_runtime() {
        let fixture = load_gxtb_kfock_fixture();
        let (structure, _model, basis) = water_prescf_basis_for_binary_kfock_fixture();
        let density = matrix_from_rows(&fixture.density, fixture.nao, "binary get_kfock density");
        let overlap = matrix_from_rows(&fixture.overlap, fixture.nao, "binary get_kfock overlap");
        let expected = matrix_from_rows(
            &fixture.ao_fock_cache,
            fixture.nao,
            "binary get_kfock AO Fock cache",
        );
        let densities = vec![density];
        let mut actual = vec![Array2::zeros((fixture.nao, fixture.nao))];
        let kfock = GxtbKfockDenseFock::from_onecenter_shell_tensor(
            onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis),
        )
        .expect("build recovered get_kfock dense Fock runtime");
        let mut contribution = GxtbMfxOfxDenseFock::with_recovered_kfock_runtime(
            GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build default g-xTB MFX dense Fock"),
            GxtbOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build default g-xTB OFX dense Fock"),
            kfock,
            GxtbExchangeTermWeights {
                mfx: 0.0,
                ofx: 0.0,
                recovered_kfock_hadamard: 1.0,
            },
        )
        .expect("build explicit recovered get_kfock combined exchange runtime");

        contribution
            .add_fock(
                DenseFockInput {
                    structure: &structure,
                    basis: &basis,
                    overlap: &overlap,
                    density: &densities,
                    nspin: 1,
                    charge_shell_charges: None,
                },
                &mut actual,
            )
            .expect("assemble explicit recovered get_kfock combined Fock");

        assert!(
            contribution.inactive_exchange_terms().is_empty(),
            "explicit recovered get_kfock runtime should not expose an inactive recovered branch"
        );
        assert_matrix_close(
            "explicit recovered get_kfock combined runtime against binary get_kfock water call 2",
            &actual[0],
            &expected,
            1.0e-8,
        );
    }

    #[test]
    fn mfx_ofx_only_constructor_exposes_inactive_recovered_kfock_branch() {
        let contribution = GxtbMfxOfxDenseFock::new(
            GxtbMfxDenseFock::from_ao_gamma(array![[0.7]]).unwrap(),
            GxtbOfxDenseFock::from_lambda(array![[0.0]]).unwrap(),
        )
        .unwrap();

        let inactive_terms = contribution.inactive_exchange_terms();

        assert_eq!(inactive_terms.len(), 1);
        assert_eq!(
            inactive_terms[0].name,
            "recovered get_kfock Hadamard clusters"
        );
        assert_close(
            "inactive get_kfock Hadamard scale",
            inactive_terms[0].scale,
            0.0,
            0.0,
        );
        assert!(
            inactive_terms[0]
                .reason
                .contains("MFX/OFX-only object"),
            "inactive term reason should identify the explicitly isolated constructor"
        );
        assert!(
            inactive_terms[0]
                .reason
                .contains("production constructors carry the active runtime"),
            "inactive term reason should point callers to the table-backed active runtime"
        );
    }

    #[test]
    fn default_combined_exchange_source_generator_includes_active_recovered_kfock_branch() {
        let fixture = load_gxtb_kfock_fixture();
        let (structure, _model, basis) = water_prescf_basis_for_binary_kfock_fixture();
        let density = matrix_from_rows(&fixture.density, fixture.nao, "binary get_kfock density");
        let overlap = matrix_from_rows(&fixture.overlap, fixture.nao, "binary get_kfock overlap");
        let densities = vec![density];
        let qsh = array![0.10, -0.25, 0.05, -0.15];

        let mut source_contribution =
            GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build default g-xTB combined exchange");
        assert_close(
            "default recovered get_kfock Hadamard gate",
            source_contribution.term_weights().recovered_kfock_hadamard,
            GXTB_KFOCK_HADAMARD_GATE,
            0.0,
        );
        assert_close(
            "active recovered get_kfock Hadamard gate",
            GXTB_KFOCK_HADAMARD_GATE,
            1.0,
            0.0,
        );
        assert!(
            source_contribution.inactive_exchange_terms().is_empty(),
            "table-backed production constructor should not expose inactive exchange terms"
        );

        let sources = source_contribution
            .source_generator_for_density_with_shell_charges(
                &structure,
                &basis,
                &overlap,
                &densities,
                1,
                Some(qsh.view()),
            )
            .expect("source generator should include active recovered K-Fock branch");

        assert_eq!(
            sources.recovered_kfock_hadamard.len(),
            1,
            "source generator should expose one recovered K-Fock AO-cache channel",
        );
        assert!(
            sources.recovered_kfock_hadamard[0]
                .iter()
                .any(|value| value.abs() > 1.0e-14),
            "active recovered K-Fock AO-cache source should be nonzero for the water fixture",
        );

        let mut applied = vec![Array2::zeros((fixture.nao, fixture.nao))];
        gxtb_apply_exchange_sources_to_fock(&basis, &overlap, &sources, &mut applied, 1)
            .expect("apply active exchange source generator");

        let mut direct = vec![Array2::zeros((fixture.nao, fixture.nao))];
        let mut direct_contribution =
            GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build direct default g-xTB combined exchange");
        direct_contribution
            .add_fock(
                DenseFockInput {
                    structure: &structure,
                    basis: &basis,
                    overlap: &overlap,
                    density: &densities,
                    nspin: 1,
                    charge_shell_charges: Some(qsh.view()),
                },
                &mut direct,
            )
            .expect("direct default active exchange Fock");

        assert_matrix_close(
            "active source generator reassembles the same Fock as direct dense exchange",
            &applied[0],
            &direct[0],
            1.0e-12,
        );
    }

    #[test]
    fn default_combined_exchange_refreshes_kfock_source_from_live_shell_charges() {
        let fixture = load_gxtb_kfock_fixture();
        let (structure, _model, basis) = water_prescf_basis_for_binary_kfock_fixture();
        let density = matrix_from_rows(&fixture.density, fixture.nao, "binary get_kfock density");
        let overlap = matrix_from_rows(&fixture.overlap, fixture.nao, "binary get_kfock overlap");
        let densities = vec![density];
        let mut fock = vec![Array2::zeros((fixture.nao, fixture.nao))];
        let mut contribution =
            GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build default g-xTB combined dense exchange");
        assert!(
            contribution.kfock.is_some(),
            "default combined dense exchange should carry the recovered K-Fock replay runtime"
        );

        let qsh = array![0.10, -0.25, 0.05, -0.15];
        contribution
            .add_fock(
                DenseFockInput {
                    structure: &structure,
                    basis: &basis,
                    overlap: &overlap,
                    density: &densities,
                    nspin: 1,
                    charge_shell_charges: Some(qsh.view()),
                },
                &mut fock,
            )
            .expect("refresh default recovered K-Fock source from live add_fock shell charges");

        let expected = gxtb_kfock_charge_scaled_onecenter_tensor_from_shell_charges(
            &structure,
            &basis,
            qsh.view(),
        )
        .expect("build expected live Eq.155/159 one-center source tensor");
        let actual = contribution
            .kfock
            .as_ref()
            .expect("default K-Fock runtime")
            .onecenter_shell_tensor();
        assert_eq!(actual.dim(), expected.dim());
        for ((local_target, local_source, atom), &value) in actual.indexed_iter() {
            assert_close(
                "default live Eq.155/159 K-Fock source after add_fock",
                value,
                expected[[local_target, local_source, atom]],
                1.0e-15,
            );
        }

        let qsh_next = array![-0.02, 0.31, -0.12, 0.07];
        contribution
            .energy(DenseFockInput {
                structure: &structure,
                basis: &basis,
                overlap: &overlap,
                density: &densities,
                nspin: 1,
                charge_shell_charges: Some(qsh_next.view()),
            })
            .expect("refresh default recovered K-Fock source from live energy shell charges");
        let expected_next = gxtb_kfock_charge_scaled_onecenter_tensor_from_shell_charges(
            &structure,
            &basis,
            qsh_next.view(),
        )
        .expect("build expected next live Eq.155/159 one-center source tensor");
        let actual_next = contribution
            .kfock
            .as_ref()
            .expect("default K-Fock runtime")
            .onecenter_shell_tensor();
        assert_eq!(actual_next.dim(), expected_next.dim());
        for ((local_target, local_source, atom), &value) in actual_next.indexed_iter() {
            assert_close(
                "default live Eq.155/159 K-Fock source after energy",
                value,
                expected_next[[local_target, local_source, atom]],
                1.0e-15,
            );
        }
    }
}
