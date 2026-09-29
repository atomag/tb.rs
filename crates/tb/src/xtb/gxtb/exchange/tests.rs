#![cfg_attr(feature = "gxtb-audit", allow(dead_code))]
use super::*;
use crate::xtb::gxtb;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::r#type::Cgto;
    use crate::basis::BasisSet;
    use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput, DenseFockStateGeneration};
    #[cfg(feature = "webgpu")]
    use crate::scf::f32_native::{GxtbKfockDirectInputF32, GxtbKfockShellMetaF32, WebGpuContext};
    use crate::xtb::gxtb::environment::ChargeEquilibrationInput;
    use crate::xtb::gxtb::Model;
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;
    use ndarray::{array, Array1, Array2, ArrayView2};
    use std::fs;
    use std::path::PathBuf;

    #[derive(Debug, serde::Deserialize)]
    struct GxtbKfockFixture {
        nao: usize,
        density: Vec<Vec<Real>>,
        overlap: Vec<Vec<Real>>,
    }

    #[derive(Debug, serde::Deserialize)]
    struct GxtbOwnerKfockFixture {
        nao: usize,
        density: Vec<Vec<Real>>,
        overlap: Vec<Vec<Real>>,
        kfock_delta: Vec<Vec<Real>>,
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

    fn load_owner_water_kfock_fixture() -> GxtbOwnerKfockFixture {
        let path = gxtb_fixture_file(&["water", "kfock.json"]);
        let payload = fs::read_to_string(path).expect("read curated water KFOCK fixture");
        serde_json::from_str(&payload).expect("parse curated water KFOCK fixture")
    }

    fn owner_water_kfock_inputs() -> (
        Structure,
        BasisSet,
        Array2<Real>,
        Vec<Array2<Real>>,
        Array1<Real>,
        Array2<Real>,
    ) {
        let fixture = load_owner_water_kfock_fixture();
        let structure = water_structure_for_binary_kfock_fixture();
        let model = Model::from_gxtb_tables(&structure).expect("build g-xTB model");
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("prepare curated water owner state");
        let density = matrix_from_rows(&fixture.density, fixture.nao, "owner density");
        let overlap = matrix_from_rows(&fixture.overlap, fixture.nao, "owner overlap");
        assert_matrix_close(
            "curated owner overlap matches production SCF overlap",
            &prepared.scf_integrals.overlap,
            &overlap,
            1.0e-12,
        );
        let densities = vec![density];
        let wfn = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                &prepared.acp_basis,
                &prepared.scf_integrals,
                &densities,
            )
            .expect("reconstruct curated water qsh");
        let expected = matrix_from_rows(
            &fixture.kfock_delta,
            fixture.nao,
            "curated binary KFOCK delta",
        );
        (
            structure,
            prepared.acp_basis,
            overlap,
            densities,
            wfn.qsh[0].clone(),
            expected,
        )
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

    #[test]
    fn exact_zero_block_product_matches_dense_gemm() {
        let lhs = array![
            [0.8, -0.2, 0.0, 0.0],
            [0.3, 1.1, 0.0, 0.0],
            [0.0, 0.0, -0.4, 0.7],
            [0.0, 0.0, 0.9, 0.2],
        ];
        let rhs = array![
            [1.3, 0.5, 0.0, 0.0],
            [-0.1, 0.6, 0.0, 0.0],
            [0.0, 0.0, 0.2, -0.8],
            [0.0, 0.0, 1.4, 0.3],
        ];
        let expected = lhs.dot(&rhs);
        let actual = gxtb_exact_zero_block_product(lhs.view(), rhs.view()).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn exact_zero_scattered_block_product_matches_dense_gemm() {
        let lhs = array![
            [0.8, 0.0, -0.2, 0.0],
            [0.0, -0.4, 0.0, 0.7],
            [0.3, 0.0, 1.1, 0.0],
            [0.0, 0.9, 0.0, 0.2],
        ];
        let rhs = array![
            [1.3, 0.0, 0.5, 0.0],
            [0.0, 0.2, 0.0, -0.8],
            [-0.1, 0.0, 0.6, 0.0],
            [0.0, 1.4, 0.0, 0.3],
        ];
        let blocks = GxtbExactAoBlocks::from_joint_support(lhs.view(), rhs.view()).unwrap();
        assert_eq!(blocks.blocks, vec![vec![0, 2], vec![1, 3]]);

        let actual = blocks.product(lhs.view(), rhs.view()).unwrap();
        assert_eq!(actual, lhs.dot(&rhs));
    }

    #[test]
    fn exact_contiguous_blocks_symmetric_product_matches_dense_lower_triangle() {
        let density = array![
            [0.8, -0.2, 0.0, 0.0],
            [-0.2, 1.1, 0.0, 0.0],
            [0.0, 0.0, -0.4, 0.7],
            [0.0, 0.0, 0.7, 0.2],
        ];
        let overlap = array![
            [1.3, 0.5, 0.0, 0.0],
            [0.5, 0.6, 0.0, 0.0],
            [0.0, 0.0, 0.2, -0.8],
            [0.0, 0.0, -0.8, 0.3],
        ];
        let blocks = GxtbExactAoBlocks::from_joint_support(density.view(), overlap.view()).unwrap();
        assert_eq!(blocks.blocks, vec![vec![0, 1], vec![2, 3]]);
        let density_overlap = density.dot(&overlap);
        let expected = overlap.dot(&density_overlap);

        let actual = blocks
            .symmetric_product(overlap.view(), density_overlap.view())
            .unwrap();

        for row in 0..4 {
            for col in 0..=row {
                assert_eq!(actual[[row, col]].to_bits(), expected[[row, col]].to_bits());
                assert_eq!(actual[[col, row]].to_bits(), actual[[row, col]].to_bits());
            }
        }
        assert_matrix_close(
            "contiguous symmetric product versus full GEMM",
            &actual,
            &expected,
            1.0e-14,
        );
    }

    #[test]
    fn exact_scattered_blocks_symmetric_product_matches_dense_lower_triangle() {
        let density = array![
            [0.8, 0.0, -0.2, 0.0],
            [0.0, -0.4, 0.0, 0.7],
            [-0.2, 0.0, 1.1, 0.0],
            [0.0, 0.7, 0.0, 0.2],
        ];
        let overlap = array![
            [1.3, 0.0, 0.5, 0.0],
            [0.0, 0.2, 0.0, -0.8],
            [0.5, 0.0, 0.6, 0.0],
            [0.0, -0.8, 0.0, 0.3],
        ];
        let blocks = GxtbExactAoBlocks::from_joint_support(density.view(), overlap.view()).unwrap();
        assert_eq!(blocks.blocks, vec![vec![0, 2], vec![1, 3]]);
        let density_overlap = density.dot(&overlap);
        let expected = overlap.dot(&density_overlap);

        let actual = blocks
            .symmetric_product(overlap.view(), density_overlap.view())
            .unwrap();

        for row in 0..4 {
            for col in 0..=row {
                assert_eq!(actual[[row, col]].to_bits(), expected[[row, col]].to_bits());
                assert_eq!(actual[[col, row]].to_bits(), actual[[row, col]].to_bits());
            }
        }
        assert_matrix_close(
            "scattered symmetric product versus full GEMM",
            &actual,
            &expected,
            1.0e-14,
        );
    }

    #[test]
    fn full_f64_symmetric_reverse_pair_eliminates_one_exact_product() {
        let density = array![
            [0.8, -0.2, 0.0, 0.0],
            [-0.2, 1.1, 0.0, 0.0],
            [0.0, 0.0, -0.4, 0.7],
            [0.0, 0.0, 0.7, 0.2],
        ];
        let overlap = array![
            [1.3, 0.5, 0.0, 0.0],
            [0.5, 0.6, 0.0, 0.0],
            [0.0, 0.0, 0.2, -0.8],
            [0.0, 0.0, -0.8, 0.3],
        ];
        let blocks = GxtbExactAoBlocks::from_joint_support(density.view(), overlap.view()).unwrap();

        let (density_overlap, overlap_density, products) = blocks
            .symmetric_reverse_product_pair(density.view(), overlap.view())
            .unwrap();

        assert_eq!(products, 1);
        assert_eq!(overlap_density, density_overlap.t());
        assert_eq!(density_overlap, density.dot(&overlap));

        let mut roundoff_asymmetric_density = density.clone();
        roundoff_asymmetric_density[[0, 1]] += f64::EPSILON;
        let (_, _, products) = blocks
            .symmetric_reverse_product_pair(roundoff_asymmetric_density.view(), overlap.view())
            .unwrap();
        assert_eq!(products, 1, "one-ulp asymmetry is numerical noise");

        let mut nonsymmetric_density = density;
        nonsymmetric_density[[0, 1]] += 0.125;
        let (forward, reverse, products) = blocks
            .symmetric_reverse_product_pair(nonsymmetric_density.view(), overlap.view())
            .unwrap();
        assert_eq!(products, 2);
        assert_eq!(forward, nonsymmetric_density.dot(&overlap));
        assert_eq!(reverse, overlap.dot(&nonsymmetric_density));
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

    #[test]
    fn live_kfock_reuses_monotone_exact_ao_support() {
        let (structure, basis, overlap, density, _, _) = oxygen_sp_exchange_test_inputs();
        let mut kfock =
            GxtbKfockDenseFock::from_gxtb_tables_with_live_shell_charges(&structure, &basis)
                .unwrap();
        reset_gxtb_kfock_support_discovery_call_count();

        let first = kfock
            .exact_blocks_for_density(density.view(), overlap.view())
            .unwrap();
        let second = kfock
            .exact_blocks_for_density(density.view(), overlap.view())
            .unwrap();

        assert_eq!(first, second);
        assert!(
            Arc::ptr_eq(&first, &second),
            "the live KFOCK owner cloned the support partition allocation"
        );
        assert_eq!(
            gxtb_kfock_support_discovery_call_count(),
            1,
            "the live KFOCK owner rediscovered unchanged AO support"
        );
    }

    #[test]
    fn released_kfock_live_qsh_overlap_directional_derivative_matches_central_difference() {
        let (structure, basis, overlap, densities, qsh, _) = owner_water_kfock_inputs();
        let nao = basis.nao();
        let mut direction = Array2::<Real>::zeros((nao, nao));
        for row in 0..nao {
            for col in row..nao {
                let value = ((row + 2 * col + 1) as Real).sin() * 1.0e-2;
                direction[[row, col]] = value;
                direction[[col, row]] = value;
            }
        }
        let input = DenseFockInput {
            structure: &structure,
            basis: &basis,
            overlap: &overlap,
            density: &densities,
            nspin: 1,
            charge_shell_charges: Some(qsh.view()),
        };
        let dqsh = gxtb_kfock_charge_shell_overlap_directional_derivative(input, direction.view())
            .unwrap();
        let mut exchange =
            gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();
        let analytic = exchange
            .complete_overlap_directional_derivative_for_density_with_shell_charges(
                &structure,
                &basis,
                &overlap,
                &densities,
                1,
                Some(qsh.view()),
                &direction,
            )
            .unwrap();

        const STEP: Real = 1.0e-5;
        let plus_overlap = &overlap + &(STEP * &direction);
        let minus_overlap = &overlap - &(STEP * &direction);
        let plus_qsh = &qsh + &(STEP * &dqsh);
        let minus_qsh = &qsh - &(STEP * &dqsh);
        let mut plus =
            gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();
        let plus_energy = plus
            .energy(DenseFockInput {
                structure: &structure,
                basis: &basis,
                overlap: &plus_overlap,
                density: &densities,
                nspin: 1,
                charge_shell_charges: Some(plus_qsh.view()),
            })
            .unwrap();
        let mut minus =
            gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();
        let minus_energy = minus
            .energy(DenseFockInput {
                structure: &structure,
                basis: &basis,
                overlap: &minus_overlap,
                density: &densities,
                nspin: 1,
                charge_shell_charges: Some(minus_qsh.view()),
            })
            .unwrap();
        let numerical = (plus_energy - minus_energy) / (2.0 * STEP);
        assert_close(
            "released KFOCK live-qsh overlap derivative",
            analytic,
            numerical,
            2.0e-9,
        );
    }

    #[test]
    fn released_shell_gamma_and_atom_bo_sources_match_central_difference() {
        let (structure, basis, _, _, _, _) = owner_water_kfock_inputs();
        let iat = 1usize;
        let jat = 0usize;
        let direction = 0usize;
        let vector = [
            structure.positions[iat][0] - structure.positions[jat][0],
            structure.positions[iat][1] - structure.positions[jat][1],
            structure.positions[iat][2] - structure.positions[jat][2],
        ];
        let distance = vector
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt();
        let reference_distances = gxtb_mfx_reference_distances_from_tables(&structure).unwrap();
        let mut shell_hubbard = vec![0.0; basis.nsh];
        let mut average_exponent = vec![0.0; basis.nsh];
        for shell in 0..basis.nsh {
            let atom = basis.sh2at[shell];
            let local_shell = shell - basis.ish_at[atom];
            let atomic_number = structure.elements[atom].atomic_number() as usize;
            shell_hubbard[shell] = gxtb_mfx_shell_hardness(atomic_number, local_shell).unwrap();
            average_exponent[shell] =
                gxtb_mfx_average_exponent(atomic_number, local_shell).unwrap();
        }
        let analytic_gamma = mfx_gamma_derivative_pair_matrix(
            &basis,
            iat,
            jat,
            distance,
            &vector,
            direction,
            reference_distances[[iat, jat]],
            &shell_hubbard,
            &average_exponent,
            gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults(),
        )
        .unwrap();
        let analytic_bo = gxtb_bocorr_damping_derivative_pair_matrix(
            &structure, iat, jat, distance, &vector, direction,
        )
        .unwrap();

        const STEP: Real = 1.0e-5;
        let mut plus = structure.clone();
        let mut minus = structure.clone();
        plus.positions[iat][direction] += STEP;
        minus.positions[iat][direction] -= STEP;
        let plus_gamma = gxtb_mfx_ao_gamma_from_tables(
            &plus,
            &basis,
            reference_distances.view(),
            gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults(),
        )
        .unwrap();
        let minus_gamma = gxtb_mfx_ao_gamma_from_tables(
            &minus,
            &basis,
            reference_distances.view(),
            gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults(),
        )
        .unwrap();
        let numerical_gamma = (plus_gamma - minus_gamma) / (2.0 * STEP);
        let plus_bo = gxtb_bocorr_damping_matrix_from_tables(&plus).unwrap();
        let minus_bo = gxtb_bocorr_damping_matrix_from_tables(&minus).unwrap();
        let numerical_bo = (plus_bo - minus_bo) / (2.0 * STEP);

        let mut gamma_error = 0.0_f64;
        let ish0 = basis.ish_at[iat];
        let jsh0 = basis.ish_at[jat];
        for local_i in 0..basis.nsh_at[iat] {
            let ish = ish0 + local_i;
            for local_j in 0..basis.nsh_at[jat] {
                let jsh = jsh0 + local_j;
                for mu in basis.iao_sh[ish]..basis.iao_sh[ish] + basis.nao_sh[ish] {
                    for nu in basis.iao_sh[jsh]..basis.iao_sh[jsh] + basis.nao_sh[jsh] {
                        gamma_error = gamma_error
                            .max((analytic_gamma[[mu, nu]] - numerical_gamma[[mu, nu]]).abs());
                    }
                }
            }
        }
        let bo_error = (analytic_bo[[iat, jat]] - numerical_bo[[iat, jat]]).abs();
        eprintln!(
            "O11.3b get_kgrad source derivatives: shell_gamma_error={gamma_error:.16e} atom_bo_error={bo_error:.16e}"
        );
        assert!(gamma_error <= 2.0e-9, "shell gamma source mismatch");
        assert!(bo_error <= 2.0e-9, "atom BO source mismatch");
    }

    #[test]
    fn released_kfock_explicit_sources_match_x86_water_writer() {
        let (structure, basis, overlap, densities, qsh, _) = owner_water_kfock_inputs();
        let input = DenseFockInput {
            structure: &structure,
            basis: &basis,
            overlap: &overlap,
            density: &densities,
            nspin: 1,
            charge_shell_charges: Some(qsh.view()),
        };
        let kfock =
            GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(&structure, &basis, qsh.view())
                .expect("build released get_kfock runtime");
        let reference_distances = gxtb_mfx_reference_distances_from_tables(&structure).unwrap();
        let mut shell_hubbard = vec![0.0; basis.nsh];
        let mut average_exponent = vec![0.0; basis.nsh];
        for shell in 0..basis.nsh {
            let atom = basis.sh2at[shell];
            let local_shell = shell - basis.ish_at[atom];
            let atomic_number = structure.elements[atom].atomic_number() as usize;
            shell_hubbard[shell] = gxtb_mfx_shell_hardness(atomic_number, local_shell).unwrap();
            average_exponent[shell] =
                gxtb_mfx_average_exponent(atomic_number, local_shell).unwrap();
        }

        let mut gamma_gradient = Array2::<Real>::zeros((structure.natoms, 3));
        let mut bocorr_gradient = Array2::<Real>::zeros((structure.natoms, 3));
        let mut overlap_gradient = Array2::<Real>::zeros((structure.natoms, 3));
        let zero_ao = Array2::<Real>::zeros((basis.nao, basis.nao));
        let zero_atom = Array2::<Real>::zeros((structure.natoms, structure.natoms));
        for iat in 0..structure.natoms {
            for jat in 0..iat {
                let vector = [
                    structure.positions[iat][0] - structure.positions[jat][0],
                    structure.positions[iat][1] - structure.positions[jat][1],
                    structure.positions[iat][2] - structure.positions[jat][2],
                ];
                let r2 = vector.iter().map(|value| value * value).sum::<Real>();
                let distance = r2.sqrt();
                for direction in 0..3 {
                    let ds = fixed_basis_overlap_derivative_pair_matrix(
                        &basis, iat, jat, r2, &vector, direction,
                    )
                    .unwrap();
                    let dgamma = mfx_gamma_derivative_pair_matrix(
                        &basis,
                        iat,
                        jat,
                        distance,
                        &vector,
                        direction,
                        reference_distances[[iat, jat]],
                        &shell_hubbard,
                        &average_exponent,
                        gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults(),
                    )
                    .unwrap();
                    let dbocorr = gxtb_bocorr_damping_derivative_pair_matrix(
                        &structure, iat, jat, distance, &vector, direction,
                    )
                    .unwrap();
                    let gamma_fock = combined_exchange_directional_fock_derivative(
                        &kfock,
                        input,
                        densities[0].view(),
                        zero_ao.view(),
                        dgamma.view(),
                        zero_atom.view(),
                    )
                    .unwrap();
                    let bocorr_fock = combined_exchange_directional_fock_derivative(
                        &kfock,
                        input,
                        densities[0].view(),
                        zero_ao.view(),
                        zero_ao.view(),
                        dbocorr.view(),
                    )
                    .unwrap();
                    let overlap_fock = live_qsh_kfock_directional_fock_derivative(
                        &kfock,
                        input,
                        densities[0].view(),
                        ds.view(),
                        zero_ao.view(),
                        zero_atom.view(),
                        false,
                        None,
                        None,
                    )
                    .unwrap();
                    for (target, fock) in [
                        (&mut gamma_gradient, gamma_fock),
                        (&mut bocorr_gradient, bocorr_fock),
                        (&mut overlap_gradient, overlap_fock),
                    ] {
                        let value = mfx_energy_from_fock(fock.view(), densities[0].view()).unwrap();
                        target[[iat, direction]] += value;
                        target[[jat, direction]] -= value;
                    }
                }
            }
        }
        let explicit = &gamma_gradient + &bocorr_gradient;
        let mut released_runtime =
            gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build production released exchange runtime");
        let split = released_runtime
            .kfock_derivative_split_for_density_with_shell_charges(
                &structure,
                &basis,
                &overlap,
                &densities,
                1,
                Some(qsh.view()),
            )
            .expect("build production get_kgrad destination split");
        assert_matrix_close(
            "production get_kgrad explicit destination",
            &split.explicit_mulliken_bocorr_gradient,
            &explicit,
            1.0e-14,
        );
        assert_matrix_close(
            "production get_kgrad overlap destination",
            &split.overlap_handoff_gradient,
            &overlap_gradient,
            1.0e-14,
        );
        let replay = kfock
            .evaluate_density_with_nspin(&structure, &basis, overlap.view(), densities[0].view(), 1)
            .expect("replay released KFOCK for overlap-handoff diagnosis");
        let mut source_accumulator = gxtb_kfock_cluster1_product_source_from_shell_charges(
            &structure,
            &basis,
            densities[0].view(),
            overlap.view(),
            qsh.view(),
        )
        .unwrap();
        gxtb_kfock_add_symmetric_onsite_source(
            &mut source_accumulator,
            overlap.view(),
            replay
                .source_stage
                .onsite_fx_vectors
                .onsite_fx_density_column
                .view(),
        )
        .unwrap();
        source_accumulator += &(overlap.dot(&replay.dense_exchange_product_source) * 0.5);
        let x86_overlap_handoff = array![
            [
                1.05265391701981104,
                -2.45725017604422515e-17,
                -1.77075292702432607e-1,
                8.76035355368287583e-17,
                4.16238154278258526e-2,
                4.16238154278259845e-2,
            ],
            [
                -2.45725017604422515e-17,
                4.75125387646992581e-1,
                2.12060234363765618e-17,
                -6.76995381913679514e-18,
                1.08946875084241164e-17,
                8.36770716053268906e-18,
            ],
            [
                -1.77075292702432607e-1,
                2.12060234363765618e-17,
                3.15158970691958140e-1,
                -1.09287578986538847e-16,
                8.19761091958745303e-2,
                8.19761091958744748e-2,
            ],
            [
                8.76035355368287583e-17,
                -6.76995381913679514e-18,
                -1.09287578986538847e-16,
                1.80071725762782242e-1,
                8.99625116045085493e-2,
                -8.99625116045085771e-2,
            ],
            [
                4.16238154278258526e-2,
                1.08946875084241164e-17,
                8.19761091958745303e-2,
                8.99625116045085493e-2,
                7.25609405028116161e-2,
                -1.69938575458100719e-2,
            ],
            [
                4.16238154278259845e-2,
                8.36770716053268906e-18,
                8.19761091958744748e-2,
                -8.99625116045085771e-2,
                -1.69938575458100719e-2,
                7.25609405028115884e-2,
            ],
        ];
        let analytic_handoff_error = split
            .overlap_handoff_adjoint
            .iter()
            .zip(x86_overlap_handoff.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, Real::max);
        eprintln!("O11.6 analytic overlap handoff vs x86 error={analytic_handoff_error:.16e}");
        let mut contracted_overlap_gradient = Array2::<Real>::zeros((structure.natoms, 3));
        for iat in 0..structure.natoms {
            for jat in 0..iat {
                let vector = [
                    structure.positions[iat][0] - structure.positions[jat][0],
                    structure.positions[iat][1] - structure.positions[jat][1],
                    structure.positions[iat][2] - structure.positions[jat][2],
                ];
                let r2 = vector.iter().map(|value| value * value).sum::<Real>();
                for direction in 0..3 {
                    let ds = fixed_basis_overlap_derivative_pair_matrix(
                        &basis, iat, jat, r2, &vector, direction,
                    )
                    .unwrap();
                    let value = -split
                        .overlap_handoff_adjoint
                        .iter()
                        .zip(ds.iter())
                        .map(|(adjoint, derivative)| adjoint * derivative)
                        .sum::<Real>();
                    contracted_overlap_gradient[[iat, direction]] += value;
                    contracted_overlap_gradient[[jat, direction]] -= value;
                }
            }
        }
        assert_matrix_close(
            "released overlap adjoint contracts to the forward get_kgrad overlap destination",
            &contracted_overlap_gradient,
            &overlap_gradient,
            1.0e-12,
        );
        let mut adjoint_handoff = Array2::<Real>::zeros((basis.nao, basis.nao));
        for row in 0..basis.nao {
            for col in 0..=row {
                let mut direction = Array2::<Real>::zeros((basis.nao, basis.nao));
                direction[[row, col]] = 1.0;
                if row != col {
                    direction[[col, row]] = 1.0;
                }
                let fock_derivative = live_qsh_kfock_directional_fock_derivative(
                    &kfock,
                    input,
                    densities[0].view(),
                    direction.view(),
                    zero_ao.view(),
                    zero_atom.view(),
                    false,
                    None,
                    None,
                )
                .unwrap();
                let directional =
                    mfx_energy_from_fock(fock_derivative.view(), densities[0].view()).unwrap();
                let value = if row == col {
                    -directional
                } else {
                    -0.5 * directional
                };
                adjoint_handoff[[row, col]] = value;
                adjoint_handoff[[col, row]] = value;
            }
        }
        assert_matrix_close(
            "analytic KFOCK overlap adjoint matches x86 get_kgrad handoff matrix",
            &adjoint_handoff,
            &x86_overlap_handoff,
            2.0e-7,
        );
        let sym = |matrix: Array2<Real>, scale: Real| (&matrix + &matrix.t()) * scale;
        let candidates = [
            (
                "P_source_accumulator",
                sym(densities[0].dot(&source_accumulator), 0.125),
            ),
            (
                "source_accumulator_P",
                sym(source_accumulator.dot(&densities[0]), 0.125),
            ),
            (
                "P_loop_entry",
                sym(densities[0].dot(&replay.dense_exchange_loop_entry), 0.125),
            ),
            (
                "P_final_cache",
                sym(densities[0].dot(&replay.cache_assembly.final_cache), -0.25),
            ),
        ];
        for (label, candidate) in candidates {
            let error = candidate
                .iter()
                .zip(x86_overlap_handoff.iter())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, Real::max);
            eprintln!("O11.6 overlap-handoff candidate {label} error={error:.16e}");
        }
        eprintln!(
            "O11.6 get_kgrad split: gamma={gamma_gradient:?} bocorr={bocorr_gradient:?} overlap_handoff={overlap_gradient:?} explicit={explicit:?}"
        );
        let released = array![
            [0.0, 0.0, 9.271308734830584e-4],
            [-7.004304139789207e-4, 0.0, -4.635654367415292e-4],
            [7.004304139789225e-4, 0.0, -4.635654367415292e-4],
        ];
        assert_matrix_close(
            "released x86 explicit get_kgrad Mulliken+BO writer",
            &explicit,
            &released,
            2.0e-6,
        );
    }

    #[test]
    fn dense_replay_reuses_prepared_live_source_fields() {
        let (structure, basis, overlap, densities, qsh, _) = owner_water_kfock_inputs();
        let kfock =
            GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(&structure, &basis, qsh.view())
                .expect("build released get_kfock runtime");

        reset_gxtb_kfock_unprepared_live_source_build_count();
        kfock
            .evaluate_density_with_nspin(&structure, &basis, overlap.view(), densities[0].view(), 1)
            .expect("replay released get_kfock runtime");

        assert_eq!(
            gxtb_kfock_unprepared_live_source_build_count(),
            0,
            "dense replay must consume its once-prepared parameter/get_gons fields"
        );
    }

    #[test]
    fn production_kfock_cache_matches_the_full_diagnostic_replay() {
        let (structure, basis, overlap, densities, qsh, _) = owner_water_kfock_inputs();
        let mut kfock =
            GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(&structure, &basis, qsh.view())
                .expect("build released get_kfock runtime");
        let input = DenseFockInput {
            structure: &structure,
            basis: &basis,
            overlap: &overlap,
            density: &densities,
            nspin: 1,
            charge_shell_charges: Some(qsh.view()),
        };
        kfock
            .refresh_live_shell_charge_source_from_input(input, true)
            .expect("refresh live get_gons cache");

        let diagnostic_replay = kfock
            .evaluate_density_with_nspin(&structure, &basis, overlap.view(), densities[0].view(), 1)
            .expect("full diagnostic KFOCK replay");
        let diagnostic = diagnostic_replay.cache_assembly.final_cache.clone();
        reset_gxtb_kfock_symmetric_product_call_count();
        let production = kfock
            .production_cache_for_density_with_nspin(
                &structure,
                &basis,
                overlap.view(),
                densities[0].view(),
                1,
            )
            .expect("compact production KFOCK cache");

        assert_eq!(
            gxtb_kfock_symmetric_product_call_count(),
            1,
            "normal finite production KFOCK must execute the triangular S*P*S product"
        );
        assert_matrix_close(
            "compact production KFOCK versus diagnostic replay",
            &production,
            &diagnostic,
            1.0e-14,
        );
    }

    #[test]
    fn periodic_local_kfock_block_product_matches_materialized_dense_product() {
        let (structure, basis, overlap, densities, qsh, _) = owner_water_kfock_inputs();
        let mut kfock =
            GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(&structure, &basis, qsh.view())
                .expect("build released get_kfock runtime");
        let input = DenseFockInput {
            structure: &structure,
            basis: &basis,
            overlap: &overlap,
            density: &densities,
            nspin: 1,
            charge_shell_charges: Some(qsh.view()),
        };
        kfock
            .refresh_live_shell_charge_source_from_input(input, true)
            .expect("refresh live get_gons cache");
        let fields = kfock.live_cache_fields.as_ref().expect("live fields");
        let scales = kfock
            .live_rotational_shell_scales
            .as_ref()
            .expect("rotational shell scales");
        let blocks =
            GxtbExactAoBlocks::from_joint_support(densities[0].view(), overlap.view()).unwrap();

        let materialized = gxtb_kfock_local_product_source_from_prepared_fields_in_blocks(
            &basis,
            densities[0].view(),
            fields,
            scales.view(),
            &blocks,
        )
        .unwrap();
        let expected = overlap.dot(&materialized) * 0.5;
        let mut actual = Array2::<Real>::zeros((basis.nao, basis.nao));
        gxtb_kfock_accumulate_overlap_local_product_source(
            &mut actual,
            overlap.view(),
            &basis,
            densities[0].view(),
            fields,
            scales.view(),
            0.5,
        )
        .unwrap();
        assert_matrix_close(
            "periodic local KFOCK block product versus materialized dense product",
            &actual,
            &expected,
            2.0e-14,
        );

        let mut transformed = densities[0].clone();
        gxtb_kfock_transform_to_local_product_source_in_place(
            &mut transformed,
            &basis,
            fields,
            scales.view(),
        )
        .unwrap();
        assert_matrix_close(
            "periodic local KFOCK in-place source transform",
            &transformed,
            &materialized,
            2.0e-14,
        );
    }

    #[test]
    fn frozen_qsh_direction_reuses_one_gamma_lowering_and_skips_live_cache_derivatives() {
        let (structure, basis, overlap, densities, qsh, _) = owner_water_kfock_inputs();
        let kfock =
            GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(&structure, &basis, qsh.view())
                .expect("build released get_kfock runtime");
        let replay = kfock
            .evaluate_density_with_nspin(&structure, &basis, overlap.view(), densities[0].view(), 1)
            .expect("prepare released get_kfock replay");
        let input = DenseFockInput {
            structure: &structure,
            basis: &basis,
            overlap: &overlap,
            density: &densities,
            nspin: 1,
            charge_shell_charges: Some(qsh.view()),
        };
        let zero_ao = Array2::<Real>::zeros((basis.nao, basis.nao));
        let zero_atom = Array2::<Real>::zeros((structure.natoms, structure.natoms));

        reset_gxtb_kfock_directional_build_counts();
        live_qsh_kfock_directional_fock_derivative(
            &kfock,
            input,
            densities[0].view(),
            zero_ao.view(),
            zero_ao.view(),
            zero_atom.view(),
            false,
            None,
            Some(&replay),
        )
        .expect("differentiate one frozen-qsh direction");

        assert_eq!(
            gxtb_kfock_directional_build_counts(),
            (1, 0),
            "one coordinate replay needs one gamma lowering and no frozen-qsh cache derivative"
        );
    }

    #[test]
    fn runtime_combined_gradient_avoids_coordinate_fock_replays() {
        let (structure, basis, overlap, densities, qsh, _) = owner_water_kfock_inputs();
        let mut runtime =
            gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build production released exchange runtime");

        reset_gxtb_kfock_directional_fock_replay_count();
        runtime
            .kfock_runtime_derivative_for_density_with_shell_charges(
                &structure,
                &basis,
                &overlap,
                &densities,
                1,
                Some(qsh.view()),
            )
            .expect("evaluate production released exchange derivative");

        assert_eq!(
            gxtb_kfock_directional_fock_replay_count(),
            0,
            "final scalar gradient must use source adjoints instead of 3N matrix-valued replays"
        );
    }

    fn symmetric_exchange_density_direction() -> Array2<Real> {
        array![
            [0.03, -0.02, 0.01, 0.04],
            [-0.02, -0.05, 0.025, -0.015],
            [0.01, 0.025, 0.045, 0.035],
            [0.04, -0.015, 0.035, -0.025]
        ]
    }

    fn ofx_eq155_oriented_bilinear(
        basis: &BasisSet,
        left_dual: ArrayView2<'_, Real>,
        right_dual: ArrayView2<'_, Real>,
        lambda: ArrayView2<'_, Real>,
    ) -> Real {
        let mut value = 0.0;
        for kappa in 0..basis.nao {
            for lambda_ao in 0..basis.nao {
                if kappa == lambda_ao || basis.ao2at[kappa] != basis.ao2at[lambda_ao] {
                    continue;
                }
                value += left_dual[[kappa, lambda_ao]]
                    * lambda[[kappa, lambda_ao]]
                    * right_dual[[kappa, lambda_ao]];
            }
        }
        for atom in 0..basis.nsh_at.len() {
            let shell_start = basis.ish_at[atom];
            let shell_end = shell_start + basis.nsh_at[atom];
            for shell in shell_start..shell_end {
                let angular = shell_angular_from_ao_count(basis.nao_sh[shell], shell).unwrap();
                if angular == 0 {
                    continue;
                }
                let ao_start = basis.iao_sh[shell];
                let ao_end = ao_start + basis.nao_sh[shell];
                for kappa in ao_start..ao_end {
                    for lambda_ao in ao_start..ao_end {
                        value += ofx_rotational_factor(angular, kappa, lambda_ao)
                            * left_dual[[kappa, kappa]]
                            * lambda[[kappa, lambda_ao]]
                            * right_dual[[lambda_ao, lambda_ao]];
                    }
                }
            }
        }
        value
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

    #[test]
    fn released_kfock_preserves_exact_disconnected_ao_blocks() {
        let structure = Structure::new(
            vec![
                Element::Oxygen,
                Element::Hydrogen,
                Element::Hydrogen,
                Element::Oxygen,
                Element::Hydrogen,
                Element::Hydrogen,
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(80.0, 0.0, 0.0),
                Point3::new(81.43355001758931, 0.0, 0.9529586490280941),
                Point3::new(78.56644998241069, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = Model::from_gxtb_tables(&structure).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .unwrap();
        let basis = prepared.acp_basis;
        let overlap = prepared.scf_integrals.overlap;
        let mut density = Array2::<Real>::zeros((basis.nao(), basis.nao()));
        for ao in 0..basis.nao() {
            density[[ao, ao]] = 0.25 + 0.01 * ao as Real;
        }
        let densities = vec![density];
        let qsh = Array1::<Real>::zeros(basis.nsh);
        let mut contribution =
            gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();
        assert!(contribution.preserves_exact_scf_blocks());
        let mut fock = vec![Array2::<Real>::zeros((basis.nao(), basis.nao()))];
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
            .unwrap();

        let split = basis
            .ao2at
            .iter()
            .position(|&atom| atom >= 3)
            .expect("second water AO start");
        for row in 0..split {
            for col in split..basis.nao() {
                assert_eq!(overlap[[row, col]], 0.0);
                assert_eq!(fock[0][[row, col]], 0.0);
                assert_eq!(fock[0][[col, row]], 0.0);
            }
        }
    }

    fn water_prescf_basis_for_binary_kfock_fixture() -> (Structure, Model, BasisSet) {
        let structure = water_structure_for_binary_kfock_fixture();
        let model = Model::from_gxtb_tables(&structure).expect("build g-xTB model");
        let positions = model
            .positions_from_structure(&structure)
            .expect("lower water positions");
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

        let mut contribution =
            gxtb::exchange::mulliken::Fock::from_ao_gamma(gamma.clone()).unwrap();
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

        let mut contribution = gxtb::exchange::onsite::Fock::from_lambda(lambda.clone()).unwrap();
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

        let mut contribution = gxtb::exchange::Fock::new(
            gxtb::exchange::mulliken::Fock::from_ao_gamma(gamma.clone()).unwrap(),
            gxtb::exchange::onsite::Fock::from_lambda(lambda.clone()).unwrap(),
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
    fn oriented_eq155_fock_matches_the_exchange_bilinear() {
        let (_structure, basis, overlap, _density, _gamma, lambda) =
            oxygen_sp_exchange_test_inputs();
        let left = array![
            [0.03, -0.01, 0.02, 0.04],
            [0.05, -0.02, 0.01, -0.03],
            [-0.04, 0.06, 0.02, 0.01],
            [0.02, -0.05, 0.03, -0.01]
        ];
        let right = array![
            [-0.02, 0.04, 0.01, -0.03],
            [0.01, 0.03, -0.05, 0.02],
            [0.06, -0.01, 0.04, -0.02],
            [-0.03, 0.02, 0.05, 0.01]
        ];
        let left_dual = ofx_dual_density(overlap.view(), left.view()).unwrap();
        let right_dual = ofx_dual_density(overlap.view(), right.view()).unwrap();
        let oriented = ofx_fock_from_oriented_dual_density(
            &basis,
            overlap.view(),
            right_dual.view(),
            lambda.view(),
        )
        .unwrap();
        let actual = matrix_inner(left.view(), oriented.view());
        let expected = 2.0
            * ofx_eq155_oriented_bilinear(
                &basis,
                left_dual.view(),
                right_dual.view(),
                lambda.view(),
            );
        let wrong_transposed_permutation = 2.0
            * ofx_eq155_oriented_bilinear(&basis, left_dual.view(), right_dual.t(), lambda.view());

        assert_close("oriented SI Eq. 155 response", actual, expected, 1.0e-13);
        assert!(
            (expected - wrong_transposed_permutation).abs() > 1.0e-5,
            "Eq. 155 same-index test does not distinguish the rejected transposed permutation"
        );
    }

    #[test]
    fn oriented_eq155_permutations_reconstruct_eq159_and_energy_hessian() {
        let (_structure, basis, overlap, _density, _gamma, lambda) =
            oxygen_sp_exchange_test_inputs();
        let left = array![
            [0.03, -0.01, 0.02, 0.04],
            [0.05, -0.02, 0.01, -0.03],
            [-0.04, 0.06, 0.02, 0.01],
            [0.02, -0.05, 0.03, -0.01]
        ];
        let right = array![
            [-0.02, 0.04, 0.01, -0.03],
            [0.01, 0.03, -0.05, 0.02],
            [0.06, -0.01, 0.04, -0.02],
            [-0.03, 0.02, 0.05, 0.01]
        ];
        let right_dual = ofx_dual_density(overlap.view(), right.view()).unwrap();
        let right_transpose_dual = ofx_dual_density(overlap.view(), right.t()).unwrap();
        let right_symmetric_dual = &right_dual + &right_transpose_dual;
        let oriented = ofx_fock_from_oriented_dual_density(
            &basis,
            overlap.view(),
            right_dual.view(),
            lambda.view(),
        )
        .unwrap();
        let transpose = ofx_fock_from_oriented_dual_density(
            &basis,
            overlap.view(),
            right_transpose_dual.view(),
            lambda.view(),
        )
        .unwrap();
        let symmetric = ofx_fock_from_dual_density(
            &basis,
            overlap.view(),
            right_symmetric_dual.view(),
            lambda.view(),
        )
        .unwrap();
        assert_matrix_close(
            "Eq. 155 oriented A+B reconstructs Eq. 159",
            &(&oriented + &transpose),
            &symmetric,
            2.0e-15,
        );

        let left_symmetric = &left + &left.t();
        let right_symmetric = &right + &right.t();
        let analytic = matrix_inner(left_symmetric.view(), symmetric.view());
        let epsilon = 1.0e-4;
        let plus = epsilon * (&left_symmetric + &right_symmetric);
        let minus = epsilon * (&left_symmetric - &right_symmetric);
        let plus_dual = ofx_dual_density(overlap.view(), plus.view()).unwrap();
        let minus_dual = ofx_dual_density(overlap.view(), minus.view()).unwrap();
        let energy_plus =
            ofx_energy_from_dual_density(&basis, plus_dual.view(), lambda.view()).unwrap();
        let energy_minus =
            ofx_energy_from_dual_density(&basis, minus_dual.view(), lambda.view()).unwrap();
        let mixed_second_derivative = (energy_plus - energy_minus) / (2.0 * epsilon * epsilon);
        assert_close(
            "Eq. 155 symmetric mixed energy Hessian",
            analytic,
            mixed_second_derivative,
            2.0e-12,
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

        let mut contribution = gxtb::exchange::Fock::new(
            gxtb::exchange::mulliken::Fock::from_ao_gamma(gamma).unwrap(),
            gxtb::exchange::onsite::Fock::from_lambda(lambda).unwrap(),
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
    fn released_kfock_dense_runtime_matches_curated_water_owner_cache() {
        let (structure, basis, overlap, densities, qsh, expected) = owner_water_kfock_inputs();
        let nao = basis.nao();
        let mut actual = vec![Array2::zeros((nao, nao))];
        let mut contribution =
            GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(&structure, &basis, qsh.view())
                .expect("build released get_kfock dense Fock runtime");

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
                &mut actual,
            )
            .expect("assemble recovered get_kfock dense Fock");

        assert_matrix_close(
            "released get_kfock dense Fock against curated water owner cache",
            &actual[0],
            &expected,
            1.0e-12,
        );
    }

    #[test]
    fn combined_exchange_can_run_explicit_released_kfock_runtime() {
        let (structure, basis, overlap, densities, qsh, expected) = owner_water_kfock_inputs();
        let nao = basis.nao();
        let mut actual = vec![Array2::zeros((nao, nao))];
        let kfock =
            GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(&structure, &basis, qsh.view())
                .expect("build released get_kfock dense Fock runtime");
        let mut contribution = gxtb::exchange::Fock::with_kfock_runtime(
            gxtb::exchange::mulliken::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build default g-xTB MFX dense Fock"),
            gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build default g-xTB OFX dense Fock"),
            kfock,
            GxtbExchangeTermWeights {
                mfx: 0.0,
                ofx: 0.0,
                combined_exchange: 1.0,
                same_center_mfx: 1.0,
                open_shell_same_center_mfx: 1.0,
            },
        )
        .expect("build explicit recovered get_kfock combined exchange runtime");

        let sources = contribution
            .source_generator_for_density_with_shell_charges(
                &structure,
                &basis,
                &overlap,
                &densities,
                1,
                Some(qsh.view()),
            )
            .expect("build explicit released KFOCK AO/scalar sources");
        assert_matrix_close(
            "explicit recovered get_kfock AO cache against curated water owner cache",
            &sources.kao_exchange[0],
            &expected,
            1.0e-12,
        );
        let mut expected_combined = expected.clone();
        for mu in 0..nao {
            for nu in 0..nao {
                expected_combined[[mu, nu]] -= 0.5
                    * overlap[[mu, nu]]
                    * (sources.vsh_exchange[[basis.ao2sh[mu], 0]]
                        + sources.vsh_exchange[[basis.ao2sh[nu], 0]]);
            }
        }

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
                &mut actual,
            )
            .expect("assemble explicit recovered get_kfock combined Fock");

        assert!(
            contribution.inactive_exchange_terms().is_empty(),
            "explicit recovered get_kfock runtime should not expose an inactive recovered branch"
        );
        assert_matrix_close(
            "explicit recovered get_kfock combined AO-cache plus shell-potential runtime",
            &actual[0],
            &expected_combined,
            1.0e-12,
        );
    }

    #[test]
    fn released_exchange_energy_hands_its_ao_cache_to_the_next_fock_build() {
        let (structure, basis, overlap, densities, qsh, _) = owner_water_kfock_inputs();
        let build = || {
            let kfock = GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(
                &structure,
                &basis,
                qsh.view(),
            )
            .unwrap();
            gxtb::exchange::Fock::with_kfock_runtime(
                gxtb::exchange::mulliken::Fock::from_gxtb_tables_with_gxtb_defaults(
                    &structure, &basis,
                )
                .unwrap(),
                gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(
                    &structure, &basis,
                )
                .unwrap(),
                kfock,
                GxtbExchangeTermWeights::production_defaults(),
            )
            .unwrap()
        };
        let input = DenseFockInput {
            structure: &structure,
            basis: &basis,
            overlap: &overlap,
            density: &densities,
            nspin: 1,
            charge_shell_charges: Some(qsh.view()),
        };

        let mut uncached = build();
        let mut expected = vec![Array2::zeros((basis.nao(), basis.nao()))];
        uncached.add_fock(input, &mut expected).unwrap();

        let mut cached = build();
        let generation = DenseFockStateGeneration::new(7);
        let _energy = cached
            .energy_for_generation(input, Some(generation))
            .unwrap();
        assert_eq!(cached.released_next_fock_cache_len_for_test(), Some(1));
        assert_eq!(
            cached.released_next_fock_identity_matrix_count_for_test(),
            Some(0),
            "energy-to-Fock handoff must retain computed outputs, not full overlap/density identity copies"
        );
        let mut actual = vec![Array2::zeros((basis.nao(), basis.nao()))];
        cached
            .add_fock_for_generation(input, &mut actual, Some(generation))
            .unwrap();
        assert_eq!(cached.released_next_fock_cache_len_for_test(), None);
        assert_matrix_close(
            "released energy-to-Fock AO cache handoff",
            &actual[0],
            &expected[0],
            0.0,
        );
    }

    #[test]
    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    fn complete_direct_webgpu_kfock_matches_curated_water_owner() {
        let context = match WebGpuContext::request_blocking() {
            Ok(context) => context,
            Err(error) => {
                eprintln!("skipping curated water direct KFOCK parity: {error}");
                return;
            }
        };
        #[cfg(target_os = "macos")]
        assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
        context.validate_all_pipelines_blocking().unwrap();

        let (structure, basis, overlap, densities, qsh, _) = owner_water_kfock_inputs();
        let build = || {
            let kfock = GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(
                &structure,
                &basis,
                qsh.view(),
            )
            .unwrap();
            gxtb::exchange::Fock::with_kfock_runtime(
                gxtb::exchange::mulliken::Fock::from_gxtb_tables_with_gxtb_defaults(
                    &structure, &basis,
                )
                .unwrap(),
                gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(
                    &structure, &basis,
                )
                .unwrap(),
                kfock,
                GxtbExchangeTermWeights::production_defaults(),
            )
            .unwrap()
        };
        let input = DenseFockInput {
            structure: &structure,
            basis: &basis,
            overlap: &overlap,
            density: &densities,
            nspin: 1,
            charge_shell_charges: Some(qsh.view()),
        };

        let mut cpu_owner = build();
        let expected_energy = cpu_owner.energy_for_generation(input, None).unwrap();
        let mut combined = vec![Array2::zeros((basis.nao(), basis.nao()))];
        cpu_owner.add_fock(input, &mut combined).unwrap();
        let expected_response = cpu_owner
            .last_shell_potential_handoff()
            .expect("CPU KFOCK shell-response handoff")
            .to_owned();
        let mut expected_cache = combined[0].clone();
        for mu in 0..basis.nao() {
            let shell_mu = basis.ao2sh[mu];
            for nu in 0..basis.nao() {
                let shell_nu = basis.ao2sh[nu];
                expected_cache[[mu, nu]] += 0.5
                    * overlap[[mu, nu]]
                    * (expected_response[shell_mu] + expected_response[shell_nu]);
            }
        }

        let mut coefficient_owner = build();
        let mut prepared = Default::default();
        coefficient_owner
            .prepare_direct_webgpu_coefficients_f32_into(input, &mut prepared)
            .expect("prepare curated water direct KFOCK coefficients");
        let shell_meta = prepared
            .shell_owner_local
            .iter()
            .zip(&prepared.shell_ao_range)
            .map(|(&owner_local, &ao_range)| GxtbKfockShellMetaF32 {
                owner_local,
                ao_range,
                angular_pad: [0, 0],
                reserved: [0, 0],
            })
            .collect::<Vec<_>>();
        let density_f32 = densities[0]
            .iter()
            .map(|&value| value as f32)
            .collect::<Vec<_>>();
        let overlap_f32 = overlap
            .iter()
            .map(|&value| value as f32)
            .collect::<Vec<_>>();

        context.reset_telemetry();
        let actual = context
            .gxtb_kfock_direct_f32(GxtbKfockDirectInputF32 {
                density: &density_f32,
                overlap: &overlap_f32,
                invariant_scale: &prepared.invariant_scale,
                local_correction_scale_fields: &prepared.local_correction_scale_fields,
                onsite_lambda: &prepared.onsite_lambda,
                shell_meta: &shell_meta,
                charge_derivative: &prepared.charge_derivative,
                rotational_derivative: &prepared.rotational_derivative,
                atom_count: prepared.atom_count,
                max_local_shells: prepared.max_local_shells,
                nspin: 1,
                n: prepared.n,
            })
            .expect("execute curated water direct WebGPU KFOCK");

        let mut max_fock_error = 0.0_f64;
        for (index, (&value, &expected)) in
            actual.fock.iter().zip(expected_cache.iter()).enumerate()
        {
            let error = (f64::from(value) - expected).abs();
            max_fock_error = max_fock_error.max(error);
            assert!(
                error <= 8.0e-5,
                "curated water direct KFOCK AO {index}: {} versus {expected:.12e}, error={error:.3e}",
                value
            );
        }
        let mut max_response_error = 0.0_f64;
        for (shell, (&value, &expected)) in actual
            .scalar_response
            .iter()
            .zip(expected_response.iter())
            .enumerate()
        {
            let error = (f64::from(value) - expected).abs();
            max_response_error = max_response_error.max(error);
            assert!(
                error <= 8.0e-5,
                "curated water direct KFOCK response {shell}: {} versus {expected:.12e}, error={error:.3e}",
                value
            );
        }
        let energy_error = (f64::from(actual.energy) - expected_energy).abs();
        assert!(
            energy_error <= 8.0e-5,
            "curated water direct KFOCK energy: {} versus {expected_energy:.12e}, error={energy_error:.3e}",
            actual.energy
        );
        eprintln!(
            "OBSERVATION {{\"experiment_id\":\"P4a-real-water-kfock\",\"nao\":{},\"max_fock_error\":{max_fock_error:.12e},\"max_response_error\":{max_response_error:.12e},\"energy_error\":{energy_error:.12e}}}",
            basis.nao()
        );
        let telemetry = context.telemetry_snapshot();
        assert_eq!(telemetry.submissions, 1);
        assert_eq!(telemetry.dispatches, 11);
        assert_eq!(telemetry.hard_waits, 1);
        assert_eq!(telemetry.readback_calls, 1);
    }

    #[test]
    fn released_exchange_generation_rejects_stale_cache_and_clears_unused_outputs() {
        let (structure, basis, overlap, densities, qsh, _) = owner_water_kfock_inputs();
        let build = || {
            let kfock = GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(
                &structure,
                &basis,
                qsh.view(),
            )
            .unwrap();
            gxtb::exchange::Fock::with_kfock_runtime(
                gxtb::exchange::mulliken::Fock::from_gxtb_tables_with_gxtb_defaults(
                    &structure, &basis,
                )
                .unwrap(),
                gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(
                    &structure, &basis,
                )
                .unwrap(),
                kfock,
                GxtbExchangeTermWeights::production_defaults(),
            )
            .unwrap()
        };
        let original = DenseFockInput {
            structure: &structure,
            basis: &basis,
            overlap: &overlap,
            density: &densities,
            nspin: 1,
            charge_shell_charges: Some(qsh.view()),
        };
        let mut changed_densities = densities.clone();
        changed_densities[0][[0, 0]] += 0.125;
        let changed = DenseFockInput {
            density: &changed_densities,
            ..original
        };

        let mut expected_owner = build();
        let mut expected = vec![Array2::zeros((basis.nao(), basis.nao()))];
        expected_owner.add_fock(changed, &mut expected).unwrap();

        let mut cached = build();
        let original_generation = DenseFockStateGeneration::new(11);
        cached
            .energy_for_generation(original, Some(original_generation))
            .unwrap();
        let mut actual = vec![Array2::zeros((basis.nao(), basis.nao()))];
        cached
            .add_fock_for_generation(
                changed,
                &mut actual,
                Some(DenseFockStateGeneration::new(12)),
            )
            .unwrap();
        assert_matrix_close(
            "mismatched generation must recompute the changed-density Fock",
            &actual[0],
            &expected[0],
            0.0,
        );
        assert_eq!(
            cached.released_next_fock_cache_len_for_test(),
            Some(1),
            "an unrelated auxiliary build must not consume the pending generation"
        );
        cached.clear_transient_cache();
        assert_eq!(cached.released_next_fock_cache_len_for_test(), None);
    }

    #[test]
    fn exchange_owner_is_exclusive_for_paper_and_released_paths() {
        assert_eq!(
            GxtbExchangeTermWeights::mfx_ofx_only().owner().unwrap(),
            Some(GxtbExchangeOwner::SeparateMfxOfx)
        );
        assert_eq!(
            GxtbExchangeTermWeights::production_defaults()
                .owner()
                .unwrap(),
            Some(GxtbExchangeOwner::CombinedMfxOfx)
        );

        let mixed = GxtbExchangeTermWeights {
            mfx: 1.0,
            ofx: 1.0,
            combined_exchange: 1.0,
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
        let contribution = gxtb::exchange::Fock::new(
            gxtb::exchange::mulliken::Fock::from_ao_gamma(array![[0.7]]).unwrap(),
            gxtb::exchange::onsite::Fock::from_lambda(array![[0.0]]).unwrap(),
        )
        .unwrap();

        let inactive_terms = contribution.inactive_exchange_terms();

        assert_eq!(inactive_terms.len(), 1);
        assert_eq!(inactive_terms[0].name, "combined exchange");
        assert_close(
            "inactive get_kfock Hadamard scale",
            inactive_terms[0].scale,
            0.0,
            0.0,
        );
        assert!(
            inactive_terms[0]
                .reason
                .contains("separate MFX+OFX formulation"),
            "inactive term reason should identify the selected paper owner"
        );
    }

    #[test]
    fn default_combined_exchange_source_generator_selects_released_kfock_owner() {
        let (structure, basis, overlap, densities, qsh, expected_kao) = owner_water_kfock_inputs();

        let mut source_contribution =
            gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build default g-xTB combined exchange");
        assert_close(
            "default recovered get_kfock Hadamard gate",
            source_contribution.term_weights().combined_exchange,
            GXTB_COMBINED_EXCHANGE_SCALE_DEFAULT,
            0.0,
        );
        assert_close(
            "default released get_kfock exchange owner is active",
            GXTB_COMBINED_EXCHANGE_SCALE_DEFAULT,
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
            sources.combined_exchange.len(),
            1,
            "source generator should expose one released KFOCK AO-cache owner channel",
        );
        assert!(
            sources.mfx_assemblies.is_empty()
                && sources.ofx_dual_density.is_empty()
                && sources.ofx_assemblies.is_empty(),
            "released-default source generation must not evaluate zero-weight paper MFX/OFX owners"
        );
        assert!(
            sources.combined_exchange[0]
                .iter()
                .any(|value| value.abs() > 1.0e-12),
            "default released KFOCK AO-cache owner should be active",
        );
        assert_matrix_close(
            "default released KFOCK AO cache matches curated water owner",
            &sources.kao_exchange[0],
            &expected_kao,
            1.0e-12,
        );

        let mut expected_full = expected_kao;
        for mu in 0..basis.nao() {
            for nu in 0..basis.nao() {
                expected_full[[mu, nu]] -= 0.5
                    * overlap[[mu, nu]]
                    * (sources.vsh_exchange[[basis.ao2sh[mu], 0]]
                        + sources.vsh_exchange[[basis.ao2sh[nu], 0]]);
            }
        }

        let mut direct = vec![Array2::zeros((basis.nao(), basis.nao()))];
        let mut direct_contribution =
            gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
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
            "default released KFOCK AO and shell sources reassemble direct dense exchange",
            &direct[0],
            &expected_full,
            1.0e-12,
        );
    }

    #[test]
    #[cfg(feature = "fixtures")]
    fn released_default_exchange_call_topology_is_pinned() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/gxtb/component_boundary/released_exchange_call_topology.json"
        ))
        .expect("released exchange call topology fixture");
        assert_eq!(
            fixture["provenance"]["binary_sha256"],
            "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
        );
        let cases = fixture["cases"].as_array().expect("exchange cases");
        let counts = |label: &str| {
            &cases
                .iter()
                .find(|case| case["case"] == label)
                .unwrap_or_else(|| panic!("missing {label} exchange topology"))["counts"]
        };
        assert_eq!(counts("water")["next_scf"], 9);
        assert_eq!(counts("water")["get_potential_w_overlap"], 9);
        assert_eq!(counts("water")["get_energy_w_overlap"], 9);
        assert_eq!(counts("water")["get_kfock"], 10);
        assert_eq!(counts("tio2")["next_scf"], 128);
        assert_eq!(counts("tio2")["get_potential_w_overlap"], 128);
        assert_eq!(counts("tio2")["get_energy_w_overlap"], 128);
        assert_eq!(counts("tio2")["get_kfock"], 129);
    }

    #[test]
    fn binary_defaults_execute_only_released_exchange_owner() {
        let (structure, basis, overlap, densities, qsh, _) = owner_water_kfock_inputs();
        let mut contribution =
            gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build released-default exchange");

        let sources = contribution
            .source_generator_for_density_with_shell_charges(
                &structure,
                &basis,
                &overlap,
                &densities,
                1,
                Some(qsh.view()),
            )
            .expect("build released-default exchange source");
        assert!(
            sources.mfx_assemblies.is_empty(),
            "MFX source was evaluated"
        );
        assert!(
            sources.ofx_dual_density.is_empty(),
            "OFX dual density was evaluated"
        );
        assert!(
            sources.ofx_assemblies.is_empty(),
            "OFX source was evaluated"
        );
        assert_eq!(sources.combined_exchange.len(), 1);

        let energy = contribution
            .component_energy_for_density_with_shell_charges(
                &structure,
                &basis,
                &overlap,
                &densities,
                1,
                Some(qsh.view()),
            )
            .expect("evaluate released-default exchange energy");
        assert_eq!(energy.mfx, 0.0, "MFX energy was evaluated");
        assert_eq!(energy.ofx, 0.0, "OFX energy was evaluated");
        assert_eq!(energy.separate_exchange_total, 0.0);
        assert!(energy.combined_exchange.abs() > 1.0e-12);
        assert_eq!(energy.total, energy.combined_exchange);
    }

    #[test]
    #[cfg(feature = "diagnostic-tests")]
    // Opt-in: intermediate K-Fock source recovery diagnostic; final-product parity is authoritative
    fn default_combined_exchange_keeps_diagnostic_kfock_source_refresh_available() {
        let fixture = load_gxtb_kfock_fixture();
        let (structure, _model, basis) = water_prescf_basis_for_binary_kfock_fixture();
        let density = matrix_from_rows(&fixture.density, fixture.nao, "binary get_kfock density");
        let overlap = matrix_from_rows(&fixture.overlap, fixture.nao, "binary get_kfock overlap");
        let densities = vec![density];
        let mut fock = vec![Array2::zeros((fixture.nao, fixture.nao))];
        let mut contribution =
            gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build default g-xTB combined dense exchange");
        assert!(
            contribution.kfock().is_some(),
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
            .kfock()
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
            .kfock()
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
            mfx_energy_from_fock_partitioned_by_atom(&basis, fock.view(), density.view()).unwrap();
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
        let (structure, basis, overlap, density, gamma, lambda) = oxygen_sp_exchange_test_inputs();
        let densities = vec![density.clone()];
        let mut contribution = gxtb::exchange::Fock::new(
            gxtb::exchange::mulliken::Fock::from_ao_gamma(gamma.clone()).unwrap(),
            gxtb::exchange::onsite::Fock::from_lambda(lambda.clone()).unwrap(),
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
        let ofx_assembly = ofx_energy_assembly(&basis, dual_density.view(), lambda.view()).unwrap();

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
            energy.separate_exchange_total,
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

        let mut contribution = gxtb::exchange::Fock::with_term_weights(
            gxtb::exchange::mulliken::Fock::from_ao_gamma(gamma.clone()).unwrap(),
            gxtb::exchange::onsite::Fock::from_lambda(lambda.clone()).unwrap(),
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

        let mfx_alpha =
            mfx_fock_matrix(overlap.view(), alpha_density.view(), gamma.view()).unwrap();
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
        let ofx_alpha_energy = ofx_energy_assembly(&basis, dual_alpha.view(), lambda.view())
            .unwrap()
            .total;
        let ofx_beta_energy = ofx_energy_assembly(&basis, dual_beta.view(), lambda.view())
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
        let (structure, basis, overlap, density, gamma, lambda) = oxygen_sp_exchange_test_inputs();
        let densities = vec![density.clone()];
        let mut contribution = gxtb::exchange::Fock::with_term_weights(
            gxtb::exchange::mulliken::Fock::from_ao_gamma(gamma.clone()).unwrap(),
            gxtb::exchange::onsite::Fock::from_lambda(lambda.clone()).unwrap(),
            GxtbExchangeTermWeights {
                mfx: 1.0,
                ofx: 1.0,
                combined_exchange: 0.0,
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
            energy.separate_exchange_total,
            expected_mfx
                + ofx_energy_from_dual_density(&basis, dual_density.view(), lambda.view()).unwrap(),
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
        let mut contribution = gxtb::exchange::Fock::with_term_weights(
            gxtb::exchange::mulliken::Fock::from_ao_gamma(gamma.clone()).unwrap(),
            gxtb::exchange::onsite::Fock::from_lambda(lambda).unwrap(),
            GxtbExchangeTermWeights {
                mfx: 1.0,
                ofx: 1.0,
                combined_exchange: 0.0,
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
            let tensor_center = (basis.ish_at[atom_mu]
                ..basis.ish_at[atom_mu] + basis.nsh_at[atom_mu])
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

        let mut contribution = gxtb::exchange::Fock::with_term_weights(
            gxtb::exchange::mulliken::Fock::from_ao_gamma(gamma.clone()).unwrap(),
            gxtb::exchange::onsite::Fock::from_lambda(lambda.clone()).unwrap(),
            GxtbExchangeTermWeights {
                mfx: 1.0,
                ofx: 1.0,
                combined_exchange: 0.0,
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
        let expected_mfx = mfx_energy_from_fock(mfx_alpha.view(), alpha_density.view()).unwrap()
            + mfx_energy_from_fock(mfx_beta.view(), beta_density.view()).unwrap();
        assert_close(
            "open-shell same-center scaled MFX energy",
            energy.mfx,
            expected_mfx,
            1.0e-14,
        );
    }

    #[test]
    fn default_combined_exchange_reports_semantic_kfock_runtime_status() {
        let (structure, _model, basis) = water_prescf_basis_for_binary_kfock_fixture();
        let contribution =
            gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
                .expect("build default g-xTB combined exchange");
        assert_close(
            "default KFOCK owner weight",
            contribution.term_weights().combined_exchange,
            1.0,
            0.0,
        );
        assert_eq!(
            contribution.exchange_owner().unwrap(),
            Some(GxtbExchangeOwner::CombinedMfxOfx)
        );
        assert_eq!(
            contribution.kfock_runtime_status(),
            GxtbKfockRuntimeStatus {
                enabled: true,
                source: Some(GxtbKfockOnecenterSource::LiveShellCharges),
            }
        );
        assert!(
            contribution.inactive_exchange_terms().is_empty(),
            "released KFOCK owner leaves no inactive exchange term"
        );
    }

    #[test]
    fn production_released_exchange_retains_no_inactive_paper_matrices() {
        let (structure, _model, basis) = water_prescf_basis_for_binary_kfock_fixture();
        let contribution = gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_production_defaults(
            &structure, &basis,
        )
        .expect("build compact production exchange");

        assert_eq!(
            contribution.exchange_owner().unwrap(),
            Some(GxtbExchangeOwner::CombinedMfxOfx)
        );
        assert_eq!(
            contribution.inactive_paper_matrix_count_for_test(),
            0,
            "released production must not retain MFX gamma or OFX lambda"
        );
    }
}
