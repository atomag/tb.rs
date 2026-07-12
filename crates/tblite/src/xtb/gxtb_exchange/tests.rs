#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::r#type::Cgto;
    use crate::basis::BasisSet;
    use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
    use crate::xtb::gxtb::{GxtbModel, GxtbPrescfInput};
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;
    use ndarray::{array, Array2, Array3, ArrayView2};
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

    fn matrix_inner(lhs: ArrayView2<'_, Real>, rhs: ArrayView2<'_, Real>) -> Real {
        lhs.iter().zip(rhs.iter()).map(|(a, b)| a * b).sum()
    }

    fn oxygen_sp_exchange_test_inputs() -> (
        Structure,
        BasisSet,
        Array2<Real>,
        Array2<Real>,
        Array2<Real>,
        Array2<Real>,
    ) {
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
        (structure, basis, overlap, density, gamma, lambda)
    }

    fn symmetric_exchange_density_direction() -> Array2<Real> {
        array![
            [0.03, -0.02, 0.01, 0.04],
            [-0.02, -0.05, 0.025, -0.015],
            [0.01, 0.025, 0.045, 0.035],
            [0.04, -0.015, 0.035, -0.025]
        ]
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
    fn mfx_fock_is_density_derivative_of_si_eq_151_energy() {
        let (_structure, _basis, overlap, density, gamma, _lambda) =
            oxygen_sp_exchange_test_inputs();
        let direction = symmetric_exchange_density_direction();
        let eps = 1.0e-6;
        let step = direction.mapv(|value| eps * value);
        let density_plus = &density + &step;
        let density_minus = &density - &step;

        let fock = mfx_fock_matrix(overlap.view(), density.view(), gamma.view()).unwrap();
        let analytic = matrix_inner(fock.view(), direction.view());

        let fock_plus = mfx_fock_matrix(overlap.view(), density_plus.view(), gamma.view()).unwrap();
        let fock_minus =
            mfx_fock_matrix(overlap.view(), density_minus.view(), gamma.view()).unwrap();
        let energy_plus = mfx_energy_from_fock(fock_plus.view(), density_plus.view()).unwrap();
        let energy_minus = mfx_energy_from_fock(fock_minus.view(), density_minus.view()).unwrap();
        let finite_difference = (energy_plus - energy_minus) / (2.0 * eps);

        assert_close(
            "SI Eq. 153 MFX Fock is dE/dP",
            analytic,
            finite_difference,
            1.0e-8,
        );
    }

    #[test]
    fn ofx_fock_is_density_derivative_of_si_eq_155_energy() {
        let (_structure, basis, overlap, density, _gamma, lambda) =
            oxygen_sp_exchange_test_inputs();
        let direction = symmetric_exchange_density_direction();
        let eps = 1.0e-6;
        let step = direction.mapv(|value| eps * value);
        let density_plus = &density + &step;
        let density_minus = &density - &step;

        let dual_density = ofx_dual_density(overlap.view(), density.view()).unwrap();
        let fock =
            ofx_fock_from_dual_density(&basis, overlap.view(), dual_density.view(), lambda.view())
                .unwrap();
        let analytic = matrix_inner(fock.view(), direction.view());

        let dual_plus = ofx_dual_density(overlap.view(), density_plus.view()).unwrap();
        let dual_minus = ofx_dual_density(overlap.view(), density_minus.view()).unwrap();
        let energy_plus =
            ofx_energy_from_dual_density(&basis, dual_plus.view(), lambda.view()).unwrap();
        let energy_minus =
            ofx_energy_from_dual_density(&basis, dual_minus.view(), lambda.view()).unwrap();
        let finite_difference = (energy_plus - energy_minus) / (2.0 * eps);

        assert_close(
            "SI Eq. 159 OFX Fock is dE/dP",
            analytic,
            finite_difference,
            1.0e-8,
        );
    }

    #[test]
    fn combined_mfx_ofx_fock_is_density_derivative_of_exchange_energy() {
        let (structure, basis, overlap, density, gamma, lambda) = oxygen_sp_exchange_test_inputs();
        let direction = symmetric_exchange_density_direction();
        let eps = 1.0e-6;
        let step = direction.mapv(|value| eps * value);
        let density_plus = &density + &step;
        let density_minus = &density - &step;

        let mut contribution = GxtbMfxOfxDenseFock::new(
            GxtbMfxDenseFock::from_ao_gamma(gamma).unwrap(),
            GxtbOfxDenseFock::from_lambda(lambda).unwrap(),
        )
        .unwrap();

        let densities = vec![density.clone()];
        let mut fock = vec![Array2::zeros((basis.nao, basis.nao))];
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
        let analytic = matrix_inner(fock[0].view(), direction.view());

        let densities_plus = vec![density_plus];
        let densities_minus = vec![density_minus];
        let energy_plus = contribution
            .energy(DenseFockInput {
                structure: &structure,
                basis: &basis,
                overlap: &overlap,
                density: &densities_plus,
                nspin: 1,
                charge_shell_charges: None,
            })
            .unwrap();
        let energy_minus = contribution
            .energy(DenseFockInput {
                structure: &structure,
                basis: &basis,
                overlap: &overlap,
                density: &densities_minus,
                nspin: 1,
                charge_shell_charges: None,
            })
            .unwrap();
        let finite_difference = (energy_plus - energy_minus) / (2.0 * eps);

        assert_close(
            "combined MFX+OFX Fock is dE/dP",
            analytic,
            finite_difference,
            1.0e-8,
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
                same_center_mfx: 1.0,
                open_shell_same_center_mfx: 1.0,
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
    fn exchange_owner_is_exclusive_for_paper_and_released_paths() {
        assert_eq!(
            GxtbExchangeTermWeights::mfx_ofx_only().owner().unwrap(),
            Some(GxtbExchangeOwner::PaperMfxOfx)
        );
        assert_eq!(
            GxtbExchangeTermWeights::binary_parity_defaults()
                .owner()
                .unwrap(),
            Some(GxtbExchangeOwner::ReleasedKfock)
        );

        let mixed = GxtbExchangeTermWeights {
            mfx: 1.0,
            ofx: 1.0,
            recovered_kfock_hadamard: 1.0,
            same_center_mfx: 1.0,
            open_shell_same_center_mfx: 1.0,
        };
        assert!(
            mixed.owner().is_err(),
            "paper MFX/OFX and released KFOCK must never be additive owners"
        );
    }

    #[test]
    fn mfx_ofx_only_constructor_exposes_inactive_released_kfock_owner() {
        let contribution = GxtbMfxOfxDenseFock::new(
            GxtbMfxDenseFock::from_ao_gamma(array![[0.7]]).unwrap(),
            GxtbOfxDenseFock::from_lambda(array![[0.0]]).unwrap(),
        )
        .unwrap();

        let inactive_terms = contribution.inactive_exchange_terms();

        assert_eq!(inactive_terms.len(), 1);
        assert_eq!(
            inactive_terms[0].name,
            "released get_kfock exchange owner"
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
                .contains("paper MFX+OFX diagnostic owner"),
            "inactive term reason should identify the selected paper owner"
        );
    }

    #[test]
    fn default_combined_exchange_source_generator_selects_released_kfock_owner() {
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
            "default released get_kfock exchange owner is active",
            GXTB_KFOCK_HADAMARD_GATE,
            1.0,
            0.0,
        );
        assert_eq!(
            source_contribution.inactive_exchange_terms().len(),
            0,
            "table-backed production constructor should activate the released KFOCK owner"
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

            .expect("source generator should build the released KFOCK exchange surface");

        assert_eq!(
            sources.recovered_kfock_hadamard.len(),
            1,
            "source generator should expose one released KFOCK AO-cache owner channel",
        );
        assert!(
            sources.recovered_kfock_hadamard[0]
                .iter()
                .any(|value| value.abs() > 1.0e-12),
            "default released KFOCK AO-cache owner should be active",
        );

        let mut applied = vec![Array2::zeros((fixture.nao, fixture.nao))];
        gxtb_apply_exchange_sources_to_fock(&basis, &overlap, &sources, &mut applied, 1)

            .expect("apply default released KFOCK exchange source generator");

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

            .expect("direct default released KFOCK exchange Fock");

        assert_matrix_close(
            "default released KFOCK source generator reassembles the same Fock as direct dense exchange",
            &applied[0],
            &direct[0],
            1.0e-12,
        );
    }

    #[test]
    fn default_combined_exchange_keeps_diagnostic_kfock_source_refresh_available() {
        struct RestoreKfockSource(Option<std::ffi::OsString>);
        impl Drop for RestoreKfockSource {
            fn drop(&mut self) {
                match self.0.take() {
                    Some(value) => std::env::set_var(GXTB_KFOCK_SOURCE_ENV, value),
                    None => std::env::remove_var(GXTB_KFOCK_SOURCE_ENV),
                }
            }
        }

        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let _restore_kfock_source =
            RestoreKfockSource(std::env::var_os(GXTB_KFOCK_SOURCE_ENV));
        std::env::set_var(GXTB_KFOCK_SOURCE_ENV, "shell");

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
            "default combined dense exchange should carry the recovered K-Fock replay runtime for explicit diagnostics"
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
    #[test]
    fn mfx_energy_partition_splits_same_center_and_offsite_blocks() {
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
        let fock = mfx_fock_matrix(overlap.view(), density.view(), gamma.view()).unwrap();

        let partition =
            mfx_energy_from_fock_partitioned_by_atom(&basis, fock.view(), density.view())
                .unwrap();
        let expected_same_center =
            0.5 * fock[[0, 0]] * density[[0, 0]] + 0.5 * fock[[1, 1]] * density[[1, 1]];
        let expected_offsite =
            0.5 * fock[[0, 1]] * density[[0, 1]] + 0.5 * fock[[1, 0]] * density[[1, 0]];
        let expected_total = mfx_energy_from_fock(fock.view(), density.view()).unwrap();

        assert_close(
            "MFX same-center partition",
            partition.same_center,
            expected_same_center,
            1.0e-14,
        );
        assert_close(
            "MFX offsite partition",
            partition.offsite,
            expected_offsite,
            1.0e-14,
        );
        assert_close(
            "MFX total partition",
            partition.total,
            expected_total,
            1.0e-14,
        );
    }

    #[test]
    fn combined_exchange_component_energy_reports_same_center_onsite_handoff() {
        let (structure, basis, overlap, density, gamma, lambda) =
            oxygen_sp_exchange_test_inputs();
        let densities = vec![density.clone()];
        let mut contribution = GxtbMfxOfxDenseFock::new(
            GxtbMfxDenseFock::from_ao_gamma(gamma.clone()).unwrap(),
            GxtbOfxDenseFock::from_lambda(lambda.clone()).unwrap(),
        )
        .unwrap();

        let energy = contribution
            .component_energy_for_density(&structure, &basis, &overlap, &densities, 1)
            .unwrap();

        let mfx_fock = mfx_fock_matrix(overlap.view(), density.view(), gamma.view()).unwrap();
        let mfx_partition =
            mfx_energy_from_fock_partitioned_by_atom(&basis, mfx_fock.view(), density.view())
                .unwrap();
        let dual_density = ofx_dual_density(overlap.view(), density.view()).unwrap();
        let ofx_assembly =
            ofx_energy_eq155_assembly(&basis, dual_density.view(), lambda.view()).unwrap();

        assert_close(
            "combined exchange MFX partition total",
            energy.mfx,
            mfx_partition.total,
            1.0e-14,
        );
        assert_close(
            "combined exchange MFX same-center",
            energy.mfx_same_center,
            mfx_partition.same_center,
            1.0e-14,
        );
        assert_close(
            "combined exchange MFX offsite",
            energy.mfx_offsite,
            mfx_partition.offsite,
            1.0e-14,
        );
        assert_close(
            "combined exchange OFX offdiagonal pair",
            energy.ofx_offdiagonal_pair,
            ofx_assembly.offdiagonal_pair_energy,
            1.0e-14,
        );
        assert_close(
            "combined exchange OFX rotational shell",
            energy.ofx_rotational_shell,
            ofx_assembly.rotational_shell_energy,
            1.0e-14,
        );
        assert_close(
            "combined exchange OFX total",
            energy.ofx,
            ofx_assembly.total,
            1.0e-14,
        );
        assert_close(
            "combined exchange same-center/onsite handoff",
            energy.same_center_onsite_handoff,
            mfx_partition.same_center + ofx_assembly.total,
            1.0e-14,
        );
        assert_close(
            "combined exchange total without recovered KFOCK",
            energy.total_without_recovered_kfock,
            mfx_partition.total + ofx_assembly.total,
            1.0e-14,
        );
    }

    #[test]
    fn open_shell_dense_exchange_uses_spin_resolved_sources_per_eq153_eq159() {
        let (structure, basis, overlap, alpha_density, gamma, lambda) =
            oxygen_sp_exchange_test_inputs();
        let beta_density = alpha_density.mapv(|value| 0.35 * value);
        let densities = vec![alpha_density.clone(), beta_density.clone()];

        let mut contribution = GxtbMfxOfxDenseFock::with_term_weights(
            GxtbMfxDenseFock::from_ao_gamma(gamma.clone()).unwrap(),
            GxtbOfxDenseFock::from_lambda(lambda.clone()).unwrap(),
            GxtbExchangeTermWeights::mfx_ofx_only(),
        )
        .unwrap();
        let mut fock = vec![
            Array2::zeros(alpha_density.dim()),
            Array2::zeros(beta_density.dim()),
        ];
        contribution
            .add_fock(
                DenseFockInput {
                    structure: &structure,
                    basis: &basis,
                    overlap: &overlap,
                    density: &densities,
                    nspin: 2,
                    charge_shell_charges: None,
                },
                &mut fock,
            )
            .unwrap();

        let mfx_alpha = mfx_fock_matrix(overlap.view(), alpha_density.view(), gamma.view()).unwrap();
        let dual_alpha = ofx_dual_density(overlap.view(), alpha_density.view()).unwrap();
        let ofx_alpha =
            ofx_fock_from_dual_density(&basis, overlap.view(), dual_alpha.view(), lambda.view())
                .unwrap();
        let expected_alpha = &mfx_alpha + &ofx_alpha;

        let mfx_beta = mfx_fock_matrix(overlap.view(), beta_density.view(), gamma.view()).unwrap();
        let dual_beta = ofx_dual_density(overlap.view(), beta_density.view()).unwrap();
        let ofx_beta =
            ofx_fock_from_dual_density(&basis, overlap.view(), dual_beta.view(), lambda.view())
                .unwrap();
        let expected_beta = &mfx_beta + &ofx_beta;

        assert_matrix_close(
            "open-shell alpha exchange uses same-spin Eq.153/Eq.159 source",
            &fock[0],
            &expected_alpha,
            1.0e-14,
        );
        assert_matrix_close(
            "open-shell beta exchange uses same-spin Eq.153/Eq.159 source",
            &fock[1],
            &expected_beta,
            1.0e-14,
        );

        let energy = contribution
            .component_energy_for_density(&structure, &basis, &overlap, &densities, 2)
            .unwrap();
        let expected_mfx = mfx_energy_from_fock(mfx_alpha.view(), alpha_density.view()).unwrap()
            + mfx_energy_from_fock(mfx_beta.view(), beta_density.view()).unwrap();
        let ofx_alpha_energy =
            ofx_energy_eq155_assembly(&basis, dual_alpha.view(), lambda.view())
                .unwrap()
                .total;
        let ofx_beta_energy =
            ofx_energy_eq155_assembly(&basis, dual_beta.view(), lambda.view())
                .unwrap()
                .total;

        assert_close(
            "open-shell MFX energy uses same-spin source sum",
            energy.mfx,
            expected_mfx,
            1.0e-14,
        );
        assert_close(
            "open-shell OFX energy uses same-spin source sum",
            energy.ofx,
            ofx_alpha_energy + ofx_beta_energy,
            1.0e-14,
        );
    }

    #[test]
    fn combined_exchange_can_scale_finite_same_center_mfx_handoff() {
        let (structure, basis, overlap, density, gamma, lambda) =
            oxygen_sp_exchange_test_inputs();
        let densities = vec![density.clone()];
        let mut contribution = GxtbMfxOfxDenseFock::with_term_weights(
            GxtbMfxDenseFock::from_ao_gamma(gamma.clone()).unwrap(),
            GxtbOfxDenseFock::from_lambda(lambda.clone()).unwrap(),
            GxtbExchangeTermWeights {
                mfx: 1.0,
                ofx: 1.0,
                recovered_kfock_hadamard: 0.0,
                same_center_mfx: 1.75,
                open_shell_same_center_mfx: 1.0,
            },
        )
        .unwrap();

        let mut fock = vec![Array2::zeros(density.dim())];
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

        let mfx_fock = mfx_fock_matrix(overlap.view(), density.view(), gamma.view()).unwrap();
        let dual_density = ofx_dual_density(overlap.view(), density.view()).unwrap();
        let ofx_fock =
            ofx_fock_from_dual_density(&basis, overlap.view(), dual_density.view(), lambda.view())
                .unwrap();
        let expected_fock = mfx_fock.mapv(|value| 1.75 * value) + ofx_fock;
        assert_matrix_close(
            "finite same-center MFX handoff scale",
            &fock[0],
            &expected_fock,
            1.0e-14,
        );

        let energy = contribution
            .component_energy_for_density(&structure, &basis, &overlap, &densities, 1)
            .unwrap();
        let expected_mfx = mfx_energy_from_fock(mfx_fock.view(), density.view()).unwrap() * 1.75;
        assert_close(
            "finite same-center scaled MFX energy",
            energy.mfx,
            expected_mfx,
            1.0e-14,
        );
        assert_close(
            "finite same-center scaled total",
            energy.total_without_recovered_kfock,
            expected_mfx + ofx_energy_from_dual_density(&basis, dual_density.view(), lambda.view()).unwrap(),
            1.0e-14,
        );
    }


    #[test]
    fn same_center_mfx_tensor_scale_is_generic_and_skips_s_only_centers() {
        let structure = Structure::new(
            vec![Element::Carbon, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![
                vec![
                    Cgto {
                        angular: 0,
                        nprim: 1,
                        exponents: vec![1.2],
                        coefficients: vec![1.0],
                        gamma: 0.0,
                    },
                    Cgto {
                        angular: 1,
                        nprim: 1,
                        exponents: vec![0.7],
                        coefficients: vec![1.0],
                        gamma: 0.0,
                    },
                ],
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.0],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
            ],
        )
        .unwrap();

        let overlap = array![
            [1.0, 0.11, -0.04, 0.03, 0.02],
            [0.11, 1.0, 0.05, -0.02, 0.07],
            [-0.04, 0.05, 1.0, 0.06, -0.03],
            [0.03, -0.02, 0.06, 1.0, 0.04],
            [0.02, 0.07, -0.03, 0.04, 1.0],
        ];
        let density = array![
            [1.15, 0.08, -0.02, 0.03, 0.04],
            [0.08, 0.72, 0.06, -0.01, -0.05],
            [-0.02, 0.06, 0.68, 0.07, 0.02],
            [0.03, -0.01, 0.07, 0.65, -0.03],
            [0.04, -0.05, 0.02, -0.03, 0.91],
        ];
        let gamma = Array2::from_shape_fn((basis.nao, basis.nao), |(i, j)| {
            0.2 + 0.01 * (i + j) as Real
        });
        let lambda = Array2::<Real>::zeros((basis.nao, basis.nao));
        let densities = vec![density.clone()];
        let mut contribution = GxtbMfxOfxDenseFock::with_term_weights(
            GxtbMfxDenseFock::from_ao_gamma(gamma.clone()).unwrap(),
            GxtbOfxDenseFock::from_lambda(lambda).unwrap(),
            GxtbExchangeTermWeights {
                mfx: 1.0,
                ofx: 1.0,
                recovered_kfock_hadamard: 0.0,
                same_center_mfx: 1.6,
                open_shell_same_center_mfx: 1.0,
            },
        )
        .unwrap();

        let mut actual = vec![Array2::zeros(density.dim())];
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
            .unwrap();

        let base = mfx_fock_matrix(overlap.view(), density.view(), gamma.view()).unwrap();
        let mut expected = base.clone();
        for mu in 0..basis.nao {
            let atom_mu = basis.ao2at[mu];
            let tensor_center = (basis.ish_at[atom_mu]..basis.ish_at[atom_mu] + basis.nsh_at[atom_mu])
                .any(|ish| basis.nao_sh[ish] > 1);
            if !tensor_center {
                continue;
            }
            for nu in 0..basis.nao {
                if basis.ao2at[nu] == atom_mu {
                    expected[[mu, nu]] *= 1.6;
                }
            }
        }

        assert_matrix_close(
            "generic same-center tensor scale applies to nonspherical centers only",
            &actual[0],
            &expected,
            1.0e-14,
        );
        assert_close(
            "s-only hydrogen center is not rescaled",
            actual[0][[4, 4]],
            base[[4, 4]],
            1.0e-14,
        );
        assert!((actual[0][[0, 0]] - base[[0, 0]]).abs() > 1.0e-12);
    }

    #[test]
    fn open_shell_same_center_scale_uses_spin_resolved_focks() {
        let (structure, basis, overlap, alpha_density, gamma, lambda) =
            oxygen_sp_exchange_test_inputs();
        let beta_density = alpha_density.mapv(|value| 0.35 * value);
        let densities = vec![alpha_density.clone(), beta_density.clone()];

        let mut contribution = GxtbMfxOfxDenseFock::with_term_weights(
            GxtbMfxDenseFock::from_ao_gamma(gamma.clone()).unwrap(),
            GxtbOfxDenseFock::from_lambda(lambda.clone()).unwrap(),
            GxtbExchangeTermWeights {
                mfx: 1.0,
                ofx: 1.0,
                recovered_kfock_hadamard: 0.0,
                same_center_mfx: 1.0,
                open_shell_same_center_mfx: 1.5,
            },
        )
        .unwrap();

        let mut fock = vec![
            Array2::zeros(alpha_density.dim()),
            Array2::zeros(beta_density.dim()),
        ];
        contribution
            .add_fock(
                DenseFockInput {
                    structure: &structure,
                    basis: &basis,
                    overlap: &overlap,
                    density: &densities,
                    nspin: 2,
                    charge_shell_charges: None,
                },
                &mut fock,
            )
            .unwrap();

        let mut mfx_alpha =
            mfx_fock_matrix(overlap.view(), alpha_density.view(), gamma.view()).unwrap();
        gxtb_apply_same_center_mfx_scale(&structure, &basis, &mut mfx_alpha, 1.5).unwrap();
        let dual_alpha = ofx_dual_density(overlap.view(), alpha_density.view()).unwrap();
        let ofx_alpha =
            ofx_fock_from_dual_density(&basis, overlap.view(), dual_alpha.view(), lambda.view())
                .unwrap();
        let expected_alpha = &mfx_alpha + &ofx_alpha;

        let mut mfx_beta =
            mfx_fock_matrix(overlap.view(), beta_density.view(), gamma.view()).unwrap();
        gxtb_apply_same_center_mfx_scale(&structure, &basis, &mut mfx_beta, 1.5).unwrap();
        let dual_beta = ofx_dual_density(overlap.view(), beta_density.view()).unwrap();
        let ofx_beta =
            ofx_fock_from_dual_density(&basis, overlap.view(), dual_beta.view(), lambda.view())
                .unwrap();
        let expected_beta = &mfx_beta + &ofx_beta;

        assert_matrix_close(
            "open-shell alpha same-center exchange handoff",
            &fock[0],
            &expected_alpha,
            1.0e-14,
        );
        assert_matrix_close(
            "open-shell beta same-center exchange handoff",
            &fock[1],
            &expected_beta,
            1.0e-14,
        );

        let energy = contribution
            .component_energy_for_density(&structure, &basis, &overlap, &densities, 2)
            .unwrap();
        let expected_mfx =
            mfx_energy_from_fock(mfx_alpha.view(), alpha_density.view()).unwrap()
                + mfx_energy_from_fock(mfx_beta.view(), beta_density.view()).unwrap();
        assert_close(
            "open-shell same-center scaled MFX energy",
            energy.mfx,
            expected_mfx,
            1.0e-14,
        );
    }

    #[test]
    fn default_combined_exchange_reports_active_exclusive_kfock_source_ownership() {
        struct RestoreEnv(&'static str, Option<std::ffi::OsString>);
        impl Drop for RestoreEnv {
            fn drop(&mut self) {
                match self.1.take() {
                    Some(value) => std::env::set_var(self.0, value),
                    None => std::env::remove_var(self.0),
                }
            }
        }

        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let _restore_source = RestoreEnv(GXTB_KFOCK_SOURCE_ENV, std::env::var_os(GXTB_KFOCK_SOURCE_ENV));
        let _restore_weight =
            RestoreEnv(GXTB_EXCHANGE_WEIGHT_KFOCK_ENV, std::env::var_os(GXTB_EXCHANGE_WEIGHT_KFOCK_ENV));
        std::env::remove_var(GXTB_KFOCK_SOURCE_ENV);
        std::env::remove_var(GXTB_EXCHANGE_WEIGHT_KFOCK_ENV);

        let (structure, _model, basis) = water_prescf_basis_for_binary_kfock_fixture();
        let contribution =
            GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build default g-xTB combined exchange");
        assert_close(
            "default KFOCK owner weight",
            contribution.term_weights().recovered_kfock_hadamard,
            1.0,
            0.0,
        );
        assert_eq!(
            contribution.exchange_owner().unwrap(),
            Some(GxtbExchangeOwner::ReleasedKfock)
        );
        assert_eq!(
            contribution.recovered_kfock_source_ownership().label(),
            "active_eq156_dual_density_replay"
        );
        assert!(
            contribution.inactive_exchange_terms().is_empty(),
            "released KFOCK owner leaves no inactive exchange term"
        );

        std::env::set_var(GXTB_KFOCK_SOURCE_ENV, "shell");
        let shell_source_contribution =
            GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build shell-source g-xTB combined exchange");
        assert_eq!(
            shell_source_contribution
                .recovered_kfock_source_ownership()
                .label(),
            "active_eq155_live_shell_charge_replay"
        );
        assert_eq!(
            shell_source_contribution.exchange_owner().unwrap(),
            Some(GxtbExchangeOwner::ReleasedKfock)
        );
    }

}
