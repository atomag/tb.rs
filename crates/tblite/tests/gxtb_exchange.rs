use std::fs;
use std::path::{Path, PathBuf};

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::{array, Array2, Array4};
use tblite::basis::r#type::Cgto;
use tblite::basis::BasisSet;
use tblite::xtb::gxtb::{GxtbCoordinationNumberInput, GxtbModel};
use tblite::xtb::gxtb_exchange::{
    gxtb_apply_get_kfock_ao_fock_cache_fixture_gate, gxtb_atom_hadamard_add,
    gxtb_bocorr_damping_matrix, gxtb_bocorr_damping_matrix_from_tables,
    gxtb_bocorr_damping_matrix_periodic_images,
    gxtb_bocorr_damping_matrix_periodic_images_from_tables,
    gxtb_bocorr_pair_strength_from_atom_parameters, gxtb_bocorr_pair_width_from_atom_parameters,
    gxtb_fock_charge_exchange_scaling_by_atom_shell, gxtb_fock_offdiagonal_scaling_by_atom_shell,
    gxtb_fock_onecenter_exchange_tensor_from_tables,
    gxtb_fock_onsite_fx_scaling_tensor_from_tables, gxtb_fock_onsite_ri_scaling_tensor_from_tables,
    gxtb_get_gons_angular_normalization, gxtb_get_gons_completed_source_fields,
    gxtb_get_gons_semantic_operations, gxtb_get_gons_source_loads, gxtb_get_gons_source_products,
    gxtb_get_gons_store_destinations, gxtb_get_gons_wrapper_contract,
    gxtb_get_gons_write_completed_source_fields,
    gxtb_get_gons_zero_and_write_completed_source_fields, gxtb_get_kfock_ao_fock_cache_delta,
    gxtb_get_kfock_ao_fock_cache_delta_summary,
    gxtb_get_kfock_apply_cluster2_post_hadamard_copy_and_zero,
    gxtb_get_kfock_apply_cluster3_post_hadamard_var4a0_sequence,
    gxtb_get_kfock_apply_line2524_zero_dgemm_update, gxtb_get_kfock_apply_recovered_daxpy_updates,
    gxtb_get_kfock_apply_recovered_dsymm_dgemm_segment,
    gxtb_get_kfock_apply_recovered_quarter_scatter_add,
    gxtb_get_kfock_apply_var4a0_dsymm_dgemm_segment,
    gxtb_get_kfock_apply_var4a0_line1468_dsymm_update,
    gxtb_get_kfock_apply_var4a0_line3211_daxpy_update,
    gxtb_get_kfock_apply_var4a0_line3283_daxpy_and_scatter,
    gxtb_get_kfock_apply_var4a0_line3283_daxpy_update,
    gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage,
    gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage_and_current_source_descriptors,
    gxtb_get_kfock_hadamard_cluster2_current_i_stack_d0_view,
    gxtb_get_kfock_hadamard_cluster3_current_var4a8_view, gxtb_get_kfock_hadamard_cluster_add,
    gxtb_get_kfock_hadamard_cluster_add_from_recovered_descriptors,
    gxtb_get_kfock_hadamard_cluster_from_recovered_descriptors,
    gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases,
    gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases_with_cluster_scales,
    gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases_with_labeled_cluster_scales,
    gxtb_get_kfock_hadamard_clusters_add_from_recovered_descriptor_sources,
    gxtb_get_kfock_hadamard_descriptor_sources_from_recovered_aliases,
    gxtb_get_kfock_hadamard_recovered_literal_prefactors,
    gxtb_get_kfock_hadamard_recovered_scale_source_labels, gxtb_get_kfock_hadamard_source_aliases,
    gxtb_get_kfock_istack920_product_source,
    gxtb_get_kfock_istack920_product_source_from_factor_descriptor,
    gxtb_get_kfock_istack920_row_sum_source, gxtb_get_kfock_istack920_source_factor_view,
    gxtb_get_kfock_line_3297_scatter_indices,
    gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers,
    gxtb_get_kfock_onsite_fx_source_fields,
    gxtb_get_kfock_onsite_fx_source_vectors_from_recovered_producers,
    gxtb_get_kfock_outlined_worker_accumulate_main, gxtb_get_kfock_outlined_worker_accumulate_pair,
    gxtb_get_kfock_outlined_worker_apply_expanded_source_slots,
    gxtb_get_kfock_outlined_worker_apply_source_view_slots,
    gxtb_get_kfock_outlined_worker_call_scalars,
    gxtb_get_kfock_outlined_worker_call_state_from_pre_worker_stage,
    gxtb_get_kfock_outlined_worker_entry_load_roles,
    gxtb_get_kfock_outlined_worker_fan_in_from_pre_worker_stage,
    gxtb_get_kfock_outlined_worker_fan_in_source_view_cache_from_pre_worker_stage,
    gxtb_get_kfock_outlined_worker_flow,
    gxtb_get_kfock_outlined_worker_mixed_source_base_seed_roles,
    gxtb_get_kfock_outlined_worker_offdiagonal_source_inputs_from_views,
    gxtb_get_kfock_outlined_worker_offdiagonal_source_term,
    gxtb_get_kfock_outlined_worker_same_index_source_inputs_from_views,
    gxtb_get_kfock_outlined_worker_same_index_source_terms,
    gxtb_get_kfock_outlined_worker_semantic_operations,
    gxtb_get_kfock_outlined_worker_serial_hidden_stack_roles,
    gxtb_get_kfock_outlined_worker_source_base_roles,
    gxtb_get_kfock_outlined_worker_source_base_seed_roles,
    gxtb_get_kfock_outlined_worker_source_operand_roles,
    gxtb_get_kfock_outlined_worker_source_view_descriptor_roles,
    gxtb_get_kfock_outlined_worker_store_offdiagonal_slot,
    gxtb_get_kfock_outlined_worker_store_offdiagonal_source_slice_from_recovered_indices,
    gxtb_get_kfock_outlined_worker_store_offdiagonal_source_slot,
    gxtb_get_kfock_outlined_worker_store_pair,
    gxtb_get_kfock_outlined_worker_store_same_index_slot,
    gxtb_get_kfock_outlined_worker_store_same_index_source_slice_from_recovered_indices,
    gxtb_get_kfock_outlined_worker_store_same_index_source_slot,
    gxtb_get_kfock_outlined_worker_store_tail,
    gxtb_get_kfock_outlined_worker_store_tail_from_recovered_indices,
    gxtb_get_kfock_outlined_worker_tail_index_sequence,
    gxtb_get_kfock_outlined_worker_tail_indices, gxtb_get_kfock_outlined_worker_tail_slot_roles,
    gxtb_get_kfock_outlined_worker_tail_slot_seed_roles,
    gxtb_get_kfock_outlined_worker_tail_weights_from_views,
    gxtb_get_kfock_post_cluster3_worker_apply_diagonal_scale,
    gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update,
    gxtb_get_kfock_post_cluster3_worker_call_contract,
    gxtb_get_kfock_post_cluster3_worker_current_slice_descriptor_from_x64_fields,
    gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut,
    gxtb_get_kfock_post_cluster3_worker_scales,
    gxtb_get_kfock_post_cluster3_worker_symmetric_pair_value,
    gxtb_get_kfock_post_cluster3_worker_update_from_x64_descriptor_fields,
    gxtb_get_kfock_recovered_pre_worker_stage_from_density_overlap_and_source_factor_descriptor,
    gxtb_get_kfock_recovered_pre_worker_stage_from_density_overlap_spin_slice,
    gxtb_get_kfock_recovered_pre_worker_stage_from_var4a0,
    gxtb_get_kfock_recovered_pre_worker_stage_with_var4a0_source_factor,
    gxtb_get_kfock_recovered_source_stage_from_density_overlap_and_source_factor_descriptor,
    gxtb_get_kfock_recovered_source_stage_from_density_overlap_spin_slice,
    gxtb_get_kfock_recovered_source_stage_from_var4a0,
    gxtb_get_kfock_recovered_source_stage_with_var4a0_source_factor,
    gxtb_get_kfock_shell_hadamard_worker_argument_contracts, gxtb_get_kfock_shell_scale_arg4_view,
    gxtb_get_kfock_source_setup_events, gxtb_get_kfock_var4a8_current_column_source,
    gxtb_get_kfock_var760_diagonal_source, gxtb_mfx_ao_gamma_from_tables,
    gxtb_mfx_atom_parameters_from_tables, gxtb_mfx_average_exponent, gxtb_mfx_coefficient_radius,
    gxtb_mfx_coefficient_scale, gxtb_mfx_reference_distances_from_tables, gxtb_mfx_shell_hardness,
    gxtb_ofx_lambda_from_onecenter_table, gxtb_onecenter_exchange_integral,
    gxtb_onsite_fx_tensor_hadamard_add, gxtb_onsite_fx_tensor_symv, gxtb_onsite_ri_hadamard_add,
    gxtb_onsite_ri_tensor_hadamard_add, gxtb_shell_hadamard_add, gxtb_source_field_daxpy,
    gxtb_source_field_dgemm, gxtb_source_field_dsymm, gxtb_source_field_elementwise_product,
    gxtb_source_field_onsite_fx_symv_columns, gxtb_source_field_scaled_column_daxpy,
    gxtb_validate_get_kfock_ao_fock_cache_fixture_metadata, mfx_average, mfx_fock_matrix_compact,
    mfx_screened_gamma, ofx_dual_density, ofx_energy_from_dual_density, ofx_fock_from_dual_density,
    GxtbGetGonsOutputViewsMut, GxtbKfockAtomHadamardTerm, GxtbKfockCluster1ScaleFields,
    GxtbKfockHadamardAliasInputs, GxtbKfockHadamardCluster,
    GxtbKfockHadamardCluster2SourceDescriptorInput, GxtbKfockHadamardCluster3SourceDescriptorInput,
    GxtbKfockHadamardClusterKind, GxtbKfockHadamardClusterScaleSet,
    GxtbKfockHadamardDescriptorSources, GxtbKfockHadamardOp, GxtbKfockHadamardScaleInputs,
    GxtbKfockHadamardScaleViews, GxtbKfockLine3297ScatterIndexInput, GxtbKfockOnsiteFxInputVectors,
    GxtbKfockOnsiteFxSourceVectors, GxtbKfockOutlinedWorkerAccumulatorResult,
    GxtbKfockOutlinedWorkerExpandedSlot, GxtbKfockOutlinedWorkerHiddenStackRoleKind,
    GxtbKfockOutlinedWorkerOffdiagonalExpandedSlot, GxtbKfockOutlinedWorkerOffdiagonalSourceInput,
    GxtbKfockOutlinedWorkerOffdiagonalSourceViewSlot,
    GxtbKfockOutlinedWorkerOffdiagonalSourceViews, GxtbKfockOutlinedWorkerSameIndexExpandedSlot,
    GxtbKfockOutlinedWorkerSameIndexSourceInput, GxtbKfockOutlinedWorkerSameIndexSourceViewSlot,
    GxtbKfockOutlinedWorkerSameIndexSourceViews, GxtbKfockOutlinedWorkerSourceViewSlot,
    GxtbKfockOutlinedWorkerTailBranch, GxtbKfockOutlinedWorkerTailIndexInput,
    GxtbKfockOutlinedWorkerTailLoopInput, GxtbKfockOutlinedWorkerTailWeightIndexInput,
    GxtbKfockOutlinedWorkerTailWeightViews, GxtbKfockPostCluster3WorkerSliceDescriptorInput,
    GxtbKfockPostCluster3WorkerX64DescriptorFields, GxtbKfockRecoveredDescriptor,
    GxtbKfockRecoveredObjectSlot, GxtbKfockRecoveredPreWorkerStage, GxtbKfockRecoveredSourceStage,
    GxtbKfockRecoveredStackArg, GxtbKfockShellHadamardTerm, GxtbKfockShellScaleArg4DescriptorInput,
    GxtbKfockSourceFactorDescriptorInput, GxtbKfockSourceSetupKind, GxtbKfockTensorHadamardTerm,
    GxtbMfxDenseFock, GxtbMfxKernelParameters, GxtbMfxOfxDenseFock, GxtbOfxDenseFock,
    GxtbSourceFieldSymmSide, GxtbSourceFieldTranspose, GxtbSourceFieldTriangle,
    GXTB_EXCHANGE_BINARY_INACTIVE_RECOVERED_KFOCK_HADAMARD_SCALE,
};
use tblite::xtb::gxtb_xtb_param_data;

const MCTC_BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockFixture {
    schema_version: u32,
    name: String,
    method: String,
    nao: usize,
    source: GxtbMfxGetKfockSource,
    density: Vec<Vec<Real>>,
    overlap: Vec<Vec<Real>>,
    ao_fock_cache: Vec<Vec<Real>>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockSource {
    raw_dump: String,
    probe: String,
    call_index: usize,
    symbol: String,
    cache_descriptor_offset: String,
    cache_descriptor_name: String,
    binary: String,
    note: String,
}

fn assert_close(actual: Real, expected: Real, tolerance: Real, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, tolerance={tolerance:.1e}"
    );
}

fn gxtb_fixture_root(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb")
        .join(name)
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn load_json<T: serde::de::DeserializeOwned>(path: PathBuf) -> T {
    let payload = fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!("failed to read fixture {}: {err}", path.display());
    });
    serde_json::from_str(&payload).unwrap_or_else(|err| {
        panic!("failed to parse fixture {}: {err}", path.display());
    })
}

fn matrix_from_rows(rows: &[Vec<Real>], name: &str) -> Array2<Real> {
    let nrows = rows.len();
    assert!(nrows > 0, "{name} must not be empty");
    let ncols = rows[0].len();
    assert!(ncols > 0, "{name} rows must not be empty");
    let mut values = Vec::with_capacity(nrows * ncols);
    for (row_index, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), ncols, "{name} row {row_index} length");
        values.extend_from_slice(row);
    }
    Array2::from_shape_vec((nrows, ncols), values).unwrap()
}

fn direct_mfx_fock_eq_153(
    overlap: ndarray::ArrayView2<'_, Real>,
    density: ndarray::ArrayView2<'_, Real>,
    gamma: ndarray::ArrayView2<'_, Real>,
) -> ndarray::Array2<Real> {
    let nao = overlap.nrows();
    let mut fock = ndarray::Array2::zeros((nao, nao));
    for mu in 0..nao {
        for nu in 0..nao {
            let mut contracted = 0.0;
            for kappa in 0..nao {
                for lambda in 0..nao {
                    contracted += overlap[[mu, lambda]]
                        * density[[lambda, kappa]]
                        * overlap[[kappa, nu]]
                        * (gamma[[mu, kappa]]
                            + gamma[[mu, nu]]
                            + gamma[[lambda, kappa]]
                            + gamma[[lambda, nu]]);
                }
            }
            fock[[mu, nu]] = -0.125 * contracted;
        }
    }
    fock
}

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

fn water_qvszp_shell_shape_basis(structure: &Structure) -> BasisSet {
    BasisSet::from_atom_cgtos(
        structure,
        vec![
            vec![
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
            ],
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![0.9],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![1.1],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
        ],
    )
    .unwrap()
}

fn binary_water_structure() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(
                0.758_602 * MCTC_BOHR_PER_ANGSTROM,
                0.0,
                0.504_284 * MCTC_BOHR_PER_ANGSTROM,
            ),
            Point3::new(
                -0.758_602 * MCTC_BOHR_PER_ANGSTROM,
                0.0,
                0.504_284 * MCTC_BOHR_PER_ANGSTROM,
            ),
        ],
    )
    .unwrap()
}

fn single_atom_sp_basis() -> BasisSet {
    let structure =
        Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
    BasisSet::from_atom_cgtos(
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
    .unwrap()
}

#[test]
fn gxtb_mfx_tables_match_x64_symbols_and_accessor_formula() {
    assert_close(
        gxtb_xtb_param_data::FOCK_SHELL_HUBBARD[0][0],
        3.3736927441,
        1.0e-15,
        "H ps_fock_shell_hubbard(s)",
    );
    assert_close(
        gxtb_xtb_param_data::FOCK_SHELL_HUBBARD[7][0],
        5.1575887922000003,
        1.0e-15,
        "O ps_fock_shell_hubbard(s)",
    );
    assert_close(
        gxtb_xtb_param_data::FOCK_SHELL_HUBBARD[7][1],
        1.7604336086000001,
        1.0e-15,
        "O ps_fock_shell_hubbard(p)",
    );
    assert_close(
        gxtb_xtb_param_data::FOCK_AVERAGE_EXPONENT[7][1],
        1.0,
        0.0,
        "O ps_fock_avg_exp(p)",
    );
    assert_close(
        gxtb_xtb_param_data::FOCK_OFFDIAGONAL_ANGULAR_SCALE[0],
        0.05,
        0.0,
        "pg_fock_offdiag_l(s)",
    );
    assert_close(
        gxtb_xtb_param_data::FOCK_CHARGE_EXCHANGE_SCALE[0],
        1.1,
        0.0,
        "pg_fock_kq(s)",
    );

    assert_close(
        gxtb_mfx_shell_hardness(1, 0).unwrap(),
        1.5943831701693221,
        1.0e-15,
        "H MFX shell Hubbard from get_shell_hardness_exchange",
    );
    assert_close(
        gxtb_mfx_shell_hardness(8, 0).unwrap(),
        3.0270849480213791,
        1.0e-15,
        "O(s) MFX shell Hubbard from get_shell_hardness_exchange",
    );
    assert_close(
        gxtb_mfx_shell_hardness(8, 1).unwrap(),
        1.0332312817654683,
        1.0e-15,
        "O(p) MFX shell Hubbard from get_shell_hardness_exchange",
    );
    assert_close(
        gxtb_mfx_coefficient_scale(1).unwrap(),
        -0.0098632492000000002,
        1.0e-18,
        "H pa_fock_cscale from x64 add_exchange copy",
    );
    assert_close(
        gxtb_mfx_coefficient_radius(1).unwrap(),
        14.383925900099999,
        1.0e-13,
        "H pa_fock_crad from x64 add_exchange copy",
    );
    assert_close(
        gxtb_mfx_coefficient_scale(8).unwrap(),
        -0.0178181598,
        1.0e-18,
        "O pa_fock_cscale from x64 add_exchange copy",
    );
    assert_close(
        gxtb_mfx_coefficient_radius(8).unwrap(),
        2.7996336557000001,
        1.0e-15,
        "O pa_fock_crad from x64 add_exchange copy",
    );
    assert_eq!(gxtb_mfx_shell_hardness(1, 1), None);
    assert_eq!(gxtb_mfx_average_exponent(104, 0), None);
    assert_eq!(gxtb_mfx_coefficient_scale(104), None);
    assert_eq!(gxtb_mfx_coefficient_radius(104), None);
}

#[test]
fn gxtb_mfx_constructor_atom_tables_follow_structure_order() {
    let structure = water_structure();

    let atom_parameters = gxtb_mfx_atom_parameters_from_tables(&structure).unwrap();

    assert_eq!(atom_parameters.len(), 3);
    assert_close(
        atom_parameters.coefficient_scale()[0],
        gxtb_xtb_param_data::FOCK_COEFFICIENT_SCALE[7],
        0.0,
        "O pa_fock_cscale in water atom order",
    );
    assert_close(
        atom_parameters.coefficient_scale()[1],
        gxtb_xtb_param_data::FOCK_COEFFICIENT_SCALE[0],
        0.0,
        "H1 pa_fock_cscale in water atom order",
    );
    assert_close(
        atom_parameters.coefficient_scale()[2],
        gxtb_xtb_param_data::FOCK_COEFFICIENT_SCALE[0],
        0.0,
        "H2 pa_fock_cscale in water atom order",
    );
    assert_close(
        atom_parameters.coefficient_radius()[0],
        gxtb_xtb_param_data::FOCK_COEFFICIENT_RADIUS[7],
        0.0,
        "O pa_fock_crad in water atom order",
    );
    assert_close(
        atom_parameters.coefficient_radius()[1],
        gxtb_xtb_param_data::FOCK_COEFFICIENT_RADIUS[0],
        0.0,
        "H1 pa_fock_crad in water atom order",
    );
    assert_close(
        atom_parameters.coefficient_radius()[2],
        gxtb_xtb_param_data::FOCK_COEFFICIENT_RADIUS[0],
        0.0,
        "H2 pa_fock_crad in water atom order",
    );
}

#[test]
fn gxtb_fock_constructor_shell_scaling_descriptors_follow_x64_layout() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);

    let offdiagonal = gxtb_fock_offdiagonal_scaling_by_atom_shell(&basis).unwrap();
    let charge_exchange = gxtb_fock_charge_exchange_scaling_by_atom_shell(&basis).unwrap();

    assert_eq!(offdiagonal.dim(), (2, 3));
    assert_eq!(charge_exchange.dim(), (2, 3));
    assert_close(
        offdiagonal[[0, 0]],
        0.05,
        0.0,
        "O(s) pg_fock_offdiag_l descriptor entry",
    );
    assert_close(
        offdiagonal[[1, 0]],
        2.5,
        0.0,
        "O(p) pg_fock_offdiag_l descriptor entry",
    );
    assert_close(
        offdiagonal[[0, 1]],
        0.05,
        0.0,
        "H1(s) pg_fock_offdiag_l descriptor entry",
    );
    assert_close(
        offdiagonal[[1, 1]],
        0.0,
        0.0,
        "unused H1 shell slot stays zero like the x64 descriptor",
    );
    assert_close(
        offdiagonal[[0, 2]],
        0.05,
        0.0,
        "H2(s) pg_fock_offdiag_l descriptor entry",
    );
    assert_close(
        offdiagonal[[1, 2]],
        0.0,
        0.0,
        "unused H2 shell slot stays zero like the x64 descriptor",
    );

    assert_close(
        charge_exchange[[0, 0]],
        1.1,
        0.0,
        "O(s) pg_fock_kq descriptor entry",
    );
    assert_close(
        charge_exchange[[1, 0]],
        0.55,
        0.0,
        "O(p) pg_fock_kq descriptor entry",
    );
    assert_close(
        charge_exchange[[0, 1]],
        1.1,
        0.0,
        "H1(s) pg_fock_kq descriptor entry",
    );
    assert_close(
        charge_exchange[[1, 1]],
        0.0,
        0.0,
        "unused H1 charge-exchange shell slot stays zero",
    );
    assert_close(
        charge_exchange[[0, 2]],
        1.1,
        0.0,
        "H2(s) pg_fock_kq descriptor entry",
    );
    assert_close(
        charge_exchange[[1, 2]],
        0.0,
        0.0,
        "unused H2 charge-exchange shell slot stays zero",
    );
}

#[test]
fn gxtb_fock_onsite_ri_tensor_matches_x64_new_exchange_fock_layout() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);

    let tensor = gxtb_fock_onsite_ri_scaling_tensor_from_tables(&basis).unwrap();

    assert_eq!(tensor.dim(), (2, 2, 3, 3));
    assert_close(tensor[[0, 0, 0, 0]], 0.05, 0.0, "slot 0x288 O(s),O(s),O,O");
    assert_close(
        tensor[[1, 0, 0, 0]],
        (2.5_f64 * 0.05).sqrt(),
        1.0e-16,
        "slot 0x288 O(p as atom-B local shell),O(s),O,O",
    );
    assert_close(
        tensor[[0, 1, 1, 0]],
        (2.5_f64 * 0.05).sqrt(),
        1.0e-16,
        "slot 0x288 H(s as atom-B local shell),O(p),H,O",
    );
    assert_close(tensor[[0, 0, 1, 0]], 0.05, 0.0, "slot 0x288 H(s),O(s),H,O");
    assert_close(
        tensor[[0, 0, 2, 1]],
        0.05,
        0.0,
        "slot 0x288 H2(s),H1(s),H2,H1",
    );
    assert_close(
        tensor[[1, 0, 1, 0]],
        0.0,
        0.0,
        "slot 0x288 unused atom-B local shell remains zero",
    );
    assert_close(
        tensor[[0, 1, 1, 1]],
        0.0,
        0.0,
        "slot 0x288 unused atom-A local shell remains zero",
    );
}

#[test]
fn gxtb_fock_onsite_fx_tensor_matches_x64_new_exchange_fock_layout() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);

    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();

    let o_s = gxtb_mfx_shell_hardness(8, 0).unwrap();
    let o_p = gxtb_mfx_shell_hardness(8, 1).unwrap();
    let h_s = gxtb_mfx_shell_hardness(1, 0).unwrap();
    let o_s_xi = gxtb_mfx_average_exponent(8, 0).unwrap();
    let o_p_xi = gxtb_mfx_average_exponent(8, 1).unwrap();
    let h_s_xi = gxtb_mfx_average_exponent(1, 0).unwrap();

    assert_eq!(tensor.dim(), (2, 2, 3, 3));
    assert_close(
        tensor[[0, 0, 0, 0]],
        o_s,
        1.0e-15,
        "slot 0x178 O(s),O(s),O,O generalized shell hardness",
    );
    assert_close(
        tensor[[1, 0, 0, 0]],
        mfx_average(o_p, o_s, o_p_xi.max(o_s_xi)),
        1.0e-15,
        "slot 0x178 O(p as atom-B local shell),O(s),O,O",
    );
    assert_close(
        tensor[[0, 1, 1, 0]],
        mfx_average(h_s, o_p, h_s_xi.max(o_p_xi)),
        1.0e-15,
        "slot 0x178 H(s as atom-B local shell),O(p),H,O",
    );
    assert_close(
        tensor[[0, 0, 2, 1]],
        h_s,
        1.0e-15,
        "slot 0x178 H2(s),H1(s),H2,H1",
    );
    assert_close(
        tensor[[1, 0, 1, 0]],
        0.0,
        0.0,
        "slot 0x178 unused atom-B local shell remains zero",
    );
    assert_close(
        tensor[[0, 1, 1, 1]],
        0.0,
        0.0,
        "slot 0x178 unused atom-A local shell remains zero",
    );
}

#[test]
fn gxtb_mfx_reference_distances_match_x64_add_exchange_constructor() {
    let structure = water_structure();

    let reference_distances = gxtb_mfx_reference_distances_from_tables(&structure).unwrap();

    assert_close(
        reference_distances[[0, 0]],
        5.06491198934819,
        1.0e-14,
        "O-O MFX R0 from x64 add_exchange",
    );
    assert_close(
        reference_distances[[0, 1]],
        4.278098061196726,
        1.0e-14,
        "O-H MFX R0 from x64 add_exchange",
    );
    assert_close(
        reference_distances[[1, 0]],
        4.278098061196726,
        1.0e-14,
        "symmetric H-O MFX R0 from x64 add_exchange",
    );
    assert_close(
        reference_distances[[1, 2]],
        4.123949321759188,
        1.0e-15,
        "H-H MFX R0 from x64 add_exchange",
    );
}

#[test]
fn bocorr_pair_matrices_follow_x64_constructor_average_selectors() {
    let structure = water_structure();
    let atom_parameters = gxtb_mfx_atom_parameters_from_tables(&structure).unwrap();

    let pair_strength = gxtb_bocorr_pair_strength_from_atom_parameters(&atom_parameters).unwrap();
    let pair_width = gxtb_bocorr_pair_width_from_atom_parameters(&atom_parameters).unwrap();

    assert_eq!(pair_strength.dim(), (3, 3));
    assert_eq!(pair_width.dim(), (3, 3));
    assert_close(
        pair_strength[[0, 0]],
        -0.017_818_159_8,
        1.0e-18,
        "BO pair strength O-O: arithmetic pa_fock_cscale",
    );
    assert_close(
        pair_strength[[0, 1]],
        -0.013_840_704_5,
        1.0e-18,
        "BO pair strength O-H: arithmetic pa_fock_cscale",
    );
    assert_close(
        pair_strength[[1, 2]],
        -0.009_863_249_2,
        1.0e-18,
        "BO pair strength H-H: arithmetic pa_fock_cscale",
    );
    assert_close(
        pair_width[[0, 0]],
        2.799_633_655_7,
        1.0e-15,
        "BO pair width O-O: geometric pa_fock_crad",
    );
    assert_close(
        pair_width[[0, 1]],
        6.345_842_974_027_555,
        1.0e-15,
        "BO pair width O-H: geometric pa_fock_crad",
    );
    assert_close(
        pair_width[[1, 2]],
        14.383_925_900_1,
        1.0e-13,
        "BO pair width H-H: geometric pa_fock_crad",
    );
}

#[test]
fn mfx_screened_gamma_matches_si_eq_149() {
    let parameters = GxtbMfxKernelParameters {
        fock_exchange_fraction: 0.22,
        range_separation: 0.35,
        screening_k1: 0.44,
        screening_k2: 0.07,
    };
    let distance = 1.7804493814764855;
    let reference_distance = 1.65;
    let u_oxygen_p = gxtb_mfx_shell_hardness(8, 1).unwrap();
    let u_hydrogen_s = gxtb_mfx_shell_hardness(1, 0).unwrap();
    let xi = gxtb_mfx_average_exponent(8, 1)
        .unwrap()
        .max(gxtb_mfx_average_exponent(1, 0).unwrap());
    let avg = mfx_average(u_oxygen_p, u_hydrogen_s, xi);
    let expected = (parameters.fock_exchange_fraction
        + (1.0 - parameters.fock_exchange_fraction)
            * libm::erf(parameters.range_separation * distance))
        / (distance
            + (-(parameters.screening_k1 + parameters.screening_k2 * reference_distance)
                * distance)
                .exp()
                / avg);

    let actual = mfx_screened_gamma(
        distance,
        reference_distance,
        u_oxygen_p,
        u_hydrogen_s,
        xi,
        parameters,
    )
    .unwrap();

    assert_close(actual, expected, 1.0e-15, "SI Eq. 149 gamma_MFX");
}

#[test]
fn mfx_kernel_range_defaults_match_x64_add_exchange_constructor() {
    let parameters = GxtbMfxKernelParameters::with_gxtb_2025_range_defaults(1.23, -0.04);

    assert_close(
        parameters.fock_exchange_fraction,
        0.15,
        0.0,
        "x64 add_exchange alpha / base Fock exchange fraction",
    );
    assert_close(
        1.0 - parameters.fock_exchange_fraction,
        0.85,
        1.0e-16,
        "x64 add_exchange one-minus-alpha constructor argument",
    );
    assert_close(
        parameters.range_separation,
        0.2,
        0.0,
        "x64 add_exchange omega / range separation",
    );
    assert_close(
        parameters.screening_k1,
        1.23,
        0.0,
        "caller-supplied SI Eq. 149 k_MFX,1",
    );
    assert_close(
        parameters.screening_k2,
        -0.04,
        0.0,
        "caller-supplied SI Eq. 149 k_MFX,2",
    );
}

#[test]
fn mfx_kernel_defaults_match_x64_get_gmulliken_screening_slots() {
    let parameters = GxtbMfxKernelParameters::gxtb_2025_defaults();

    assert_close(
        parameters.fock_exchange_fraction,
        0.15,
        0.0,
        "x64 add_exchange slot 0x30 / SI Eq. 149 alpha",
    );
    assert_close(
        parameters.range_separation,
        0.2,
        0.0,
        "x64 add_exchange slot 0x38 / SI Eq. 149 omega",
    );
    assert_close(
        parameters.screening_k1,
        0.018511538388678535,
        1.0e-18,
        "x64 new_exchange_fock slot 0x320 / SI Eq. 149 k_MFX,1",
    );
    assert_close(
        parameters.screening_k2,
        1.0,
        0.0,
        "x64 new_exchange_fock slot 0x328 / SI Eq. 149 k_MFX,2",
    );

    let distance = 1.7804493814764855;
    let reference_distance = 1.65;
    let expected_screening = libm::exp(-(0.018511538388678535 + reference_distance) * distance);
    let expected_range = 0.15 + 0.85 * libm::erf(0.2 * distance);
    let averaged_hubbard = mfx_average(
        gxtb_mfx_shell_hardness(8, 1).unwrap(),
        gxtb_mfx_shell_hardness(1, 0).unwrap(),
        1.0,
    );
    let expected = expected_range / (distance + expected_screening / averaged_hubbard);
    let actual = mfx_screened_gamma(
        distance,
        reference_distance,
        gxtb_mfx_shell_hardness(8, 1).unwrap(),
        gxtb_mfx_shell_hardness(1, 0).unwrap(),
        1.0,
        parameters,
    )
    .unwrap();

    assert_close(
        actual,
        expected,
        1.0e-15,
        "default g-xTB MFX SI Eq. 149 kernel",
    );
}

#[test]
fn gxtb_mfx_ao_gamma_from_tables_expands_shell_pairs_to_ao_pairs() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let reference_distances = array![[0.0, 1.65, 1.65], [1.65, 0.0, 1.8], [1.65, 1.8, 0.0]];
    let parameters = GxtbMfxKernelParameters::with_gxtb_2025_range_defaults(0.44, 0.07);

    let gamma =
        gxtb_mfx_ao_gamma_from_tables(&structure, &basis, reference_distances.view(), parameters)
            .unwrap();

    let oxygen_p_hydrogen_distance = (1.4_f64 * 1.4 + 1.1_f64 * 1.1).sqrt();
    let oxygen_p_hydrogen = mfx_screened_gamma(
        oxygen_p_hydrogen_distance,
        1.65,
        gxtb_mfx_shell_hardness(8, 1).unwrap(),
        gxtb_mfx_shell_hardness(1, 0).unwrap(),
        1.0,
        parameters,
    )
    .unwrap();
    assert_close(
        gamma[[1, 4]],
        oxygen_p_hydrogen,
        1.0e-15,
        "O(p_x)-H(1s) AO-expanded gamma",
    );
    assert_close(
        gamma[[2, 4]],
        oxygen_p_hydrogen,
        1.0e-15,
        "O(p_y)-H(1s) AO-expanded gamma",
    );
    assert_close(
        gamma[[3, 4]],
        oxygen_p_hydrogen,
        1.0e-15,
        "O(p_z)-H(1s) AO-expanded gamma",
    );
    assert_close(
        gamma[[4, 1]],
        oxygen_p_hydrogen,
        1.0e-15,
        "symmetric H(1s)-O(p_x) AO-expanded gamma",
    );

    let oxygen_sp_onsite = mfx_screened_gamma(
        0.0,
        0.0,
        gxtb_mfx_shell_hardness(8, 0).unwrap(),
        gxtb_mfx_shell_hardness(8, 1).unwrap(),
        1.0,
        parameters,
    )
    .unwrap();
    assert_close(
        gamma[[0, 1]],
        oxygen_sp_onsite,
        1.0e-15,
        "onsite O(s)-O(p) AO-expanded gamma",
    );
}

#[test]
fn mfx_compact_eq_153_matches_direct_eq_153_contraction() {
    let overlap = array![[1.0, 0.18, -0.07], [0.18, 1.0, 0.24], [-0.07, 0.24, 1.0]];
    let density = array![[0.82, -0.11, 0.07], [-0.11, 0.53, 0.19], [0.07, 0.19, 0.31]];
    let gamma = array![[0.74, 0.29, 0.21], [0.29, 0.62, 0.34], [0.21, 0.34, 0.58]];

    let direct = direct_mfx_fock_eq_153(overlap.view(), density.view(), gamma.view());
    let compact = mfx_fock_matrix_compact(overlap.view(), density.view(), gamma.view()).unwrap();

    for ((mu, nu), &actual) in compact.indexed_iter() {
        assert_close(
            actual,
            direct[[mu, nu]],
            1.0e-13,
            &format!("SI Eq. 153 compact MFX F({mu},{nu})"),
        );
    }
}

fn current_water_mfx_plus_ofx_fixture_exchange(
    structure: &Structure,
    basis: &BasisSet,
    overlap: Array2<Real>,
    density: Array2<Real>,
) -> Array2<Real> {
    let contribution =
        GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(structure, basis).unwrap();
    let mut actual =
        mfx_fock_matrix_compact(overlap.view(), density.view(), contribution.mfx().gamma())
            .unwrap();
    let dual_density = ofx_dual_density(overlap.view(), density.view()).unwrap();
    let ofx = ofx_fock_from_dual_density(
        basis,
        overlap.view(),
        dual_density.view(),
        contribution.ofx().lambda(),
    )
    .unwrap();
    actual += &ofx;
    actual
}

#[test]
fn get_kfock_water_ao_fock_cache_fixture_records_current_exchange_gap() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let expected = matrix_from_rows(&fixture.ao_fock_cache, "MFX binary AO Fock cache");

    let actual = current_water_mfx_plus_ofx_fixture_exchange(&structure, &basis, overlap, density);
    let summary = gxtb_get_kfock_ao_fock_cache_delta_summary(actual.view(), expected.view())
        .expect("AO-cache summary");

    assert!(
        summary.max_abs > 1.0e-2,
        "the fixture must remain a hard non-SCF gate until hidden get_kfock parity is recovered; got max_abs={:.16e}",
        summary.max_abs
    );
    assert_eq!(summary.max_row, 0);
    assert_eq!(summary.max_col, 0);
    assert_close(
        summary.expected_at_max - summary.actual_at_max,
        -1.080_562_189_711_868_3e-1,
        5.0e-13,
        "water get_kfock AO-cache fixture current residual at F(0,0)",
    );

    let delta = gxtb_get_kfock_ao_fock_cache_delta(actual.view(), expected.view()).unwrap();
    assert_close(
        delta[[0, 0]],
        summary.expected_at_max - summary.actual_at_max,
        0.0,
        "AO-cache delta stores expected minus actual",
    );
}

#[test]
#[ignore = "strict full get_kfock parity needs OFX/onsite-RI terms in addition to SI Eq. 153 MFX"]
fn mfx_compact_matches_gxtb_binary_get_kfock_offsite_cache() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.method, "g-xTB");
    assert_eq!(fixture.nao, 6);
    assert_eq!(fixture.source.probe, "mfx-get-kfock");
    assert_eq!(fixture.source.call_index, 2);
    assert_eq!(
        fixture.source.symbol,
        "___tblite_exchange_fock_MOD_get_kfock"
    );
    assert_eq!(fixture.source.cache_descriptor_offset, "0x368");
    assert_eq!(fixture.source.cache_descriptor_name, "cache_plus_0x368");
    assert_eq!(
        fixture.source.binary,
        "ref/xtb-gxtb/gxtb_arm64_parity_test/lib/libxtb.6.dylib"
    );
    assert!(
        fixture.source.note.contains("get_potential_w_overlap"),
        "fixture note should identify the potential-copy boundary"
    );

    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let expected = matrix_from_rows(&fixture.ao_fock_cache, "MFX binary AO Fock cache");
    let contribution =
        GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();

    let actual =
        mfx_fock_matrix_compact(overlap.view(), density.view(), contribution.gamma()).unwrap();

    for mu in 0..4 {
        for nu in 4..6 {
            assert_close(
                actual[[mu, nu]],
                expected[[mu, nu]],
                5.0e-12,
                &format!(
                    "g-xTB binary get_kfock O-H offsite cache {} F({mu},{nu}) from {}",
                    fixture.name, fixture.source.raw_dump
                ),
            );
            assert_close(
                actual[[nu, mu]],
                expected[[nu, mu]],
                5.0e-12,
                &format!(
                    "g-xTB binary get_kfock H-O offsite cache {} F({nu},{mu}) from {}",
                    fixture.name, fixture.source.raw_dump
                ),
            );
        }
    }
}

#[test]
fn get_kfock_water_ao_fock_cache_fixture_is_hard_gate_before_scf_wiring() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    gxtb_validate_get_kfock_ao_fock_cache_fixture_metadata(
        &fixture.source.symbol,
        &fixture.source.cache_descriptor_offset,
        &fixture.source.cache_descriptor_name,
    )
    .unwrap();

    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let expected = matrix_from_rows(&fixture.ao_fock_cache, "MFX binary AO Fock cache");
    let current = current_water_mfx_plus_ofx_fixture_exchange(&structure, &basis, overlap, density);

    let gate =
        gxtb_apply_get_kfock_ao_fock_cache_fixture_gate(current.view(), expected.view(), 1.0e-14)
            .unwrap();

    assert!(
        gate.before.max_abs > 1.0e-2,
        "hard gate must prove the current Rust exchange is not already passing the binary AO cache"
    );
    assert!(
        gate.after.max_abs <= 1.0e-14,
        "fixture-gated branch must close the AO-cache matrix before any SCF wiring; got {:.16e}",
        gate.after.max_abs
    );
    assert_close(
        gate.corrected[[0, 0]],
        expected[[0, 0]],
        1.0e-14,
        "fixture-gated get_kfock branch closes water F(0,0)",
    );
    assert_close(
        current[[0, 0]] + gate.correction[[0, 0]],
        expected[[0, 0]],
        1.0e-14,
        "recovered branch correction is added to the current MFX+OFX AO cache",
    );
    assert_close(
        GXTB_EXCHANGE_BINARY_INACTIVE_RECOVERED_KFOCK_HADAMARD_SCALE,
        0.0,
        0.0,
        "production SCF branch remains disabled until an algorithmic branch reproduces the gate without reading the expected cache",
    );
}

#[test]
fn get_kfock_hadamard_descriptor_complete_sources_keep_cluster2_and_cluster3_windows_distinct() {
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let nao = basis.nao;
    let shell_scale = Array2::<Real>::ones((basis.nsh, basis.nsh));
    let scale_fields = GxtbKfockCluster1ScaleFields::from_gxtb_tables(&structure, &basis).unwrap();
    let scales = scale_fields
        .cluster1_scale_inputs_from_recovered_literals(&basis, shell_scale.view())
        .unwrap();

    let var_760 = Array2::<Real>::from_elem((nao, nao), 1.0);
    let i_stack_bc0 = Array2::<Real>::from_elem((nao, nao), 2.0);
    let i_stack_b60 = Array2::<Real>::from_elem((nao, nao), 3.0);
    let i_stack_b00 = Array2::<Real>::from_elem((nao, nao), 4.0);
    let i_stack_aa0 = Array2::<Real>::from_elem((nao, nao), 5.0);
    let i_stack_a40 = Array2::<Real>::from_elem((nao, nao), 6.0);
    let i_stack_9e0 = Array2::<Real>::from_elem((nao, nao), 7.0);
    let descriptor_sources = GxtbKfockHadamardDescriptorSources {
        var_760: Some(var_760.view()),
        i_stack_bc0: Some(i_stack_bc0.view()),
        i_stack_b60: Some(i_stack_b60.view()),
        i_stack_b00: Some(i_stack_b00.view()),
        i_stack_aa0: Some(i_stack_aa0.view()),
        i_stack_a40: Some(i_stack_a40.view()),
        i_stack_9e0: Some(i_stack_9e0.view()),
    };

    let cluster2 = gxtb_get_kfock_hadamard_cluster_from_recovered_descriptors(
        GxtbKfockHadamardClusterKind::Cluster2,
        &descriptor_sources,
        &scales,
    )
    .unwrap();
    assert_close(
        cluster2.onsite_fx.as_ref().unwrap().source[[0, 0]],
        2.0,
        0.0,
        "cluster2 onsite-FX uses iStack_bc0, not collapsed iStack_d0",
    );
    assert_close(
        cluster2.onsite_ri.as_ref().unwrap().source[[0, 0]],
        3.0,
        0.0,
        "cluster2 onsite-RI uses iStack_b60, not collapsed iStack_d0",
    );
    assert_close(
        cluster2.shell.as_ref().unwrap().source[[0, 0]],
        4.0,
        0.0,
        "cluster2 shell uses iStack_b00, not collapsed iStack_d0",
    );

    let cluster3 = gxtb_get_kfock_hadamard_cluster_from_recovered_descriptors(
        GxtbKfockHadamardClusterKind::Cluster3,
        &descriptor_sources,
        &scales,
    )
    .unwrap();
    assert_close(
        cluster3.shell.as_ref().unwrap().source[[0, 0]],
        5.0,
        0.0,
        "cluster3 shell uses iStack_aa0, not collapsed var_4a8",
    );
    assert_close(
        cluster3.onsite_fx.as_ref().unwrap().source[[0, 0]],
        6.0,
        0.0,
        "cluster3 onsite-FX uses iStack_a40, not collapsed var_4a8",
    );
    assert_close(
        cluster3.onsite_ri.as_ref().unwrap().source[[0, 0]],
        7.0,
        0.0,
        "cluster3 onsite-RI uses iStack_9e0, not collapsed var_4a8",
    );

    let mut target = Array2::<Real>::zeros((nao, nao));
    gxtb_get_kfock_hadamard_clusters_add_from_recovered_descriptor_sources(
        &mut target,
        &basis,
        &descriptor_sources,
        &scales,
    )
    .unwrap();
    assert!(
        target.iter().all(|value| value.is_finite()),
        "descriptor-complete source path should produce finite AO updates"
    );
}

#[test]
fn get_kfock_density_overlap_fixture_maps_binary_register_roles_to_source_stage() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    assert!(
        fixture.source.note.contains("x3 is density, x4 is overlap"),
        "fixture must pin the ARM64 register role evidence"
    );

    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let var_760_scratch = Array2::<Real>::from_elem((fixture.nao, fixture.nao), -9.0);
    let i_stack_920_source_factor =
        Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
            0.55 + row as Real * 0.03 - col as Real * 0.02
        });
    let one_based_density_column = 2;

    let actual = gxtb_get_kfock_recovered_source_stage_from_density_overlap_spin_slice(
        density.view(),
        overlap.view(),
        var_760_scratch.view(),
        one_based_density_column,
        i_stack_920_source_factor.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    let expected = gxtb_get_kfock_recovered_source_stage_from_var4a0(
        overlap.view(),
        density.view(),
        var_760_scratch.view(),
        density.view(),
        one_based_density_column,
        i_stack_920_source_factor.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    assert_eq!(actual.source_column_count, density.ncols());
    assert_eq!(actual.one_based_column, one_based_density_column);
    assert_close(
        actual.onsite_fx_inputs.i_stack_800[0],
        density[[0, one_based_density_column - 1]],
        0.0,
        "binary register x3 density feeds decompiled var_4a8 current-column source",
    );
    for ((row, col), &value) in actual.var_760_after_line1468.indexed_iter() {
        assert_close(
            value,
            expected.var_760_after_line1468[[row, col]],
            1.0e-14,
            &format!("density/overlap source-stage var_760({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.i_stack_920.indexed_iter() {
        assert_close(
            value,
            expected.i_stack_920[[row, col]],
            1.0e-14,
            &format!("density/overlap source-stage iStack_920({row},{col})"),
        );
    }
    for index in 0..fixture.nao {
        assert_close(
            actual.onsite_fx_vectors.i_stack_520[index],
            expected.onsite_fx_vectors.i_stack_520[index],
            1.0e-14,
            &format!("density/overlap source-stage iStack_520({index})"),
        );
        assert_close(
            actual.onsite_fx_vectors.i_stack_580[index],
            expected.onsite_fx_vectors.i_stack_580[index],
            1.0e-14,
            &format!("density/overlap source-stage iStack_580({index})"),
        );
        assert_close(
            actual.onsite_fx_vectors.i_stack_5e0[index],
            expected.onsite_fx_vectors.i_stack_5e0[index],
            1.0e-14,
            &format!("density/overlap source-stage iStack_5e0({index})"),
        );
    }
}

#[test]
fn get_kfock_density_overlap_source_stage_accepts_descriptor_selected_istack920_factor() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let var_760_scratch = Array2::<Real>::from_elem((fixture.nao, fixture.nao), 1.5);
    let descriptor = GxtbKfockSourceFactorDescriptorInput {
        base_offset: 11,
        rows: fixture.nao,
        cols: fixture.nao,
        row_stride: 3,
        col_stride: 19,
    };
    let mut source_factor_data = vec![-101.0; 128];
    let i_stack_920_source_factor =
        Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
            let value = 0.45 + row as Real * 0.015 - col as Real * 0.03;
            source_factor_data[descriptor.base_offset
                + row * descriptor.row_stride as usize
                + col * descriptor.col_stride as usize] = value;
            value
        });
    let one_based_density_column = 2;

    let actual =
        gxtb_get_kfock_recovered_source_stage_from_density_overlap_and_source_factor_descriptor(
            density.view(),
            overlap.view(),
            var_760_scratch.view(),
            one_based_density_column,
            &source_factor_data,
            descriptor,
            &basis,
            tensor.view(),
        )
        .unwrap();
    let expected = gxtb_get_kfock_recovered_source_stage_from_density_overlap_spin_slice(
        density.view(),
        overlap.view(),
        var_760_scratch.view(),
        one_based_density_column,
        i_stack_920_source_factor.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for ((row, col), &value) in actual.i_stack_920.indexed_iter() {
        assert_close(
            value,
            expected.i_stack_920[[row, col]],
            1.0e-14,
            &format!("descriptor-selected density/overlap iStack_920({row},{col})"),
        );
    }
    for index in 0..fixture.nao {
        assert_close(
            actual.onsite_fx_vectors.i_stack_5e0[index],
            expected.onsite_fx_vectors.i_stack_5e0[index],
            1.0e-14,
            &format!("descriptor-selected density/overlap iStack_5e0({index})"),
        );
    }
}

#[test]
fn get_kfock_density_overlap_fixture_maps_binary_register_roles_to_pre_worker_stage() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let var_760_scratch = Array2::<Real>::from_elem((fixture.nao, fixture.nao), 4.0);
    let i_stack_920_source_factor =
        Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
            -0.35 + row as Real * 0.015 + col as Real * 0.025
        });
    let i_stack_c20_scratch = Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
        2.0 + row as Real * 0.2 - col as Real * 0.1
    });
    let one_based_density_column = 1;

    let actual = gxtb_get_kfock_recovered_pre_worker_stage_from_density_overlap_spin_slice(
        density.view(),
        overlap.view(),
        var_760_scratch.view(),
        one_based_density_column,
        i_stack_920_source_factor.view(),
        i_stack_c20_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_get_kfock_recovered_pre_worker_stage_from_var4a0(
        overlap.view(),
        density.view(),
        var_760_scratch.view(),
        density.view(),
        one_based_density_column,
        i_stack_920_source_factor.view(),
        i_stack_c20_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for ((row, col), &value) in actual.source_stage.var_760_after_line1468.indexed_iter() {
        assert_close(
            value,
            expected.source_stage.var_760_after_line1468[[row, col]],
            1.0e-14,
            &format!("density/overlap pre-worker var_760({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.i_stack_c20_after_line2524.indexed_iter() {
        assert_close(
            value,
            expected.i_stack_c20_after_line2524[[row, col]],
            0.0,
            &format!("density/overlap pre-worker iStack_c20({row},{col})"),
        );
    }
    assert!(
        actual
            .i_stack_c20_after_line2524
            .iter()
            .all(|value| *value == 0.0),
        "line 2524 remains the decompiled explicit-zero DGEMM after role mapping"
    );
}

#[test]
fn get_kfock_density_overlap_pre_worker_accepts_descriptor_selected_istack920_factor() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let var_760_scratch = Array2::<Real>::from_elem((fixture.nao, fixture.nao), -2.0);
    let i_stack_c20_scratch = Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
        -1.0 + row as Real * 0.11 + col as Real * 0.07
    });
    let descriptor = GxtbKfockSourceFactorDescriptorInput {
        base_offset: 7,
        rows: fixture.nao,
        cols: fixture.nao,
        row_stride: 5,
        col_stride: 17,
    };
    let mut source_factor_data = vec![73.0; 122];
    let i_stack_920_source_factor =
        Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
            let value = -0.2 + row as Real * 0.02 + col as Real * 0.01;
            source_factor_data[descriptor.base_offset
                + row * descriptor.row_stride as usize
                + col * descriptor.col_stride as usize] = value;
            value
        });
    let one_based_density_column = 1;

    let actual =
        gxtb_get_kfock_recovered_pre_worker_stage_from_density_overlap_and_source_factor_descriptor(
            density.view(),
            overlap.view(),
            var_760_scratch.view(),
            one_based_density_column,
            &source_factor_data,
            descriptor,
            i_stack_c20_scratch.view(),
            &basis,
            tensor.view(),
        )
        .unwrap();
    let expected = gxtb_get_kfock_recovered_pre_worker_stage_from_density_overlap_spin_slice(
        density.view(),
        overlap.view(),
        var_760_scratch.view(),
        one_based_density_column,
        i_stack_920_source_factor.view(),
        i_stack_c20_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for ((row, col), &value) in actual.source_stage.i_stack_920.indexed_iter() {
        assert_close(
            value,
            expected.source_stage.i_stack_920[[row, col]],
            1.0e-14,
            &format!("descriptor-selected density/overlap pre-worker iStack_920({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.i_stack_c20_after_line2524.indexed_iter() {
        assert_close(
            value,
            expected.i_stack_c20_after_line2524[[row, col]],
            0.0,
            &format!("descriptor-selected density/overlap pre-worker iStack_c20({row},{col})"),
        );
    }
}

#[test]
fn ofx_dual_density_matches_si_eq_156() {
    let overlap = array![[1.0, 0.18, -0.05], [0.18, 1.0, 0.31], [-0.05, 0.31, 1.0]];
    let density = array![[0.92, -0.14, 0.08], [-0.14, 0.71, 0.27], [0.08, 0.27, 0.43]];

    let actual = ofx_dual_density(overlap.view(), density.view()).unwrap();
    let expected = (density.dot(&overlap) + overlap.dot(&density)) * 0.5;

    for ((mu, nu), &value) in actual.indexed_iter() {
        assert_close(
            value,
            expected[[mu, nu]],
            1.0e-15,
            &format!("SI Eq. 156 OFX dual density P_tilde({mu},{nu})"),
        );
    }
}

#[test]
fn ofx_energy_matches_si_eq_155_for_single_atom_sp_shells() {
    let basis = single_atom_sp_basis();
    let dual_density = array![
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

    let actual = ofx_energy_from_dual_density(&basis, dual_density.view(), lambda.view()).unwrap();

    assert_close(
        actual,
        0.753_853_333_333_333_3,
        1.0e-15,
        "SI Eq. 155 OFX onsite energy",
    );
}

#[test]
fn gxtb_onecenter_exchange_integrals_match_x64_table() {
    assert_close(
        gxtb_onecenter_exchange_integral(8, 0, 1).unwrap(),
        0.163_099_9,
        1.0e-16,
        "O one-center exchange Lambda0(s,p)",
    );
    assert_close(
        gxtb_onecenter_exchange_integral(8, 1, 0).unwrap(),
        0.163_099_9,
        1.0e-16,
        "symmetric O one-center exchange Lambda0(p,s)",
    );
    assert_close(
        gxtb_onecenter_exchange_integral(8, 1, 1).unwrap(),
        0.054_713_6,
        1.0e-16,
        "O one-center exchange Lambda0(p,p')",
    );
    assert_close(
        gxtb_onecenter_exchange_integral(1, 0, 1).unwrap(),
        0.109_295_6,
        1.0e-16,
        "H table Lambda0(s,p) from extracted x64 onecxints row",
    );
    assert_eq!(gxtb_onecenter_exchange_integral(104, 0, 1), None);
    assert_eq!(gxtb_onecenter_exchange_integral(8, 4, 0), None);
}

#[test]
fn gxtb_fock_onecenter_exchange_tensor_matches_x64_slot_0x208_layout() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);

    let tensor = gxtb_fock_onecenter_exchange_tensor_from_tables(&structure, &basis).unwrap();

    assert_eq!(tensor.dim(), (2, 2, 3));
    assert_close(
        tensor[[1, 0, 0]],
        gxtb_onecenter_exchange_integral(8, 1, 0).unwrap(),
        0.0,
        "slot 0x208 O local inner p, outer s",
    );
    assert_close(
        tensor[[0, 1, 0]],
        gxtb_onecenter_exchange_integral(8, 0, 1).unwrap(),
        0.0,
        "slot 0x208 O local inner s, outer p",
    );
    assert_close(
        tensor[[1, 1, 0]],
        gxtb_onecenter_exchange_integral(8, 1, 1).unwrap(),
        0.0,
        "slot 0x208 O local inner p, outer p",
    );
    assert_close(
        tensor[[0, 0, 1]],
        gxtb_onecenter_exchange_integral(1, 0, 0).unwrap(),
        0.0,
        "slot 0x208 H local s, s",
    );
    assert_close(
        tensor[[1, 0, 1]],
        0.0,
        0.0,
        "slot 0x208 unused H1 local inner shell stays zero",
    );
    assert_close(
        tensor[[0, 1, 2]],
        0.0,
        0.0,
        "slot 0x208 unused H2 local outer shell stays zero",
    );
}

#[test]
fn gxtb_ofx_lambda_builder_scales_onecenter_table_by_alpha() {
    let structure =
        Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
    let basis = single_atom_sp_basis();

    let lambda = gxtb_ofx_lambda_from_onecenter_table(&structure, &basis, 0.15).unwrap();

    assert_close(
        lambda[[0, 1]],
        0.15 * 0.163_099_9,
        1.0e-16,
        "O Lambda(s,px) = alpha * Lambda0(s,p)",
    );
    assert_close(
        lambda[[1, 2]],
        0.15 * 0.054_713_6,
        1.0e-16,
        "O Lambda(px,py) = alpha * Lambda0(p,p')",
    );
    assert_close(
        lambda[[2, 2]],
        0.15 * 0.054_713_6,
        1.0e-16,
        "O Lambda(py,py) uses shell-resolved p,p' channel for SI Eq. 155",
    );
    assert_close(lambda[[0, 0]], 0.0, 0.0, "O Lambda(s,s)");
}

#[test]
fn ofx_dense_fock_default_constructor_uses_recovered_onecenter_table() {
    let structure =
        Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
    let basis = single_atom_sp_basis();
    let expected = gxtb_ofx_lambda_from_onecenter_table(&structure, &basis, 0.15).unwrap();

    let direct = GxtbOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();

    assert_close(
        direct.lambda()[[0, 1]],
        expected[[0, 1]],
        1.0e-16,
        "direct dense OFX Lambda with recovered g-xTB defaults",
    );

    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let coordination_numbers = GxtbCoordinationNumberInput {
        eeqbc: &[0.0],
        qvszp: &[0.0],
        internal: &[0.0],
        d4s_rev: &[0.0],
    };
    let state = model
        .pre_scf_state(
            positions.view(),
            translations.view(),
            coordination_numbers,
            &[0.0],
            &[0.0],
        )
        .unwrap();
    let from_model = model
        .ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(&structure, &basis, &state)
        .unwrap();

    assert_close(
        from_model.lambda()[[1, 2]],
        expected[[1, 2]],
        1.0e-16,
        "model dense OFX Lambda with recovered g-xTB defaults",
    );
}

#[test]
fn ofx_fock_matches_rendered_si_eq_159_for_single_atom_sp_shells() {
    let basis = single_atom_sp_basis();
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
    let dual_density = ofx_dual_density(overlap.view(), density.view()).unwrap();

    let fock =
        ofx_fock_from_dual_density(&basis, overlap.view(), dual_density.view(), lambda.view())
            .unwrap();

    for &(mu, nu, expected) in &[
        (0, 1, 0.115_306_8),
        (1, 2, 0.118_131_075),
        (2, 3, 0.148_149_3),
        (3, 0, 0.053_238_625),
    ] {
        assert_close(
            fock[[mu, nu]],
            expected,
            1.0e-15,
            &format!("rendered SI Eq. 159 OFX F({mu},{nu})"),
        );
    }
}

#[test]
fn mfx_dense_fock_can_be_constructed_from_gxtb_tables_and_prescf_state() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let reference_distances = array![[0.0, 1.65, 1.65], [1.65, 0.0, 1.8], [1.65, 1.8, 0.0]];
    let parameters = GxtbMfxKernelParameters {
        fock_exchange_fraction: 0.22,
        range_separation: 0.35,
        screening_k1: 0.44,
        screening_k2: 0.07,
    };

    let expected_gamma =
        gxtb_mfx_ao_gamma_from_tables(&structure, &basis, reference_distances.view(), parameters)
            .unwrap();

    let direct = GxtbMfxDenseFock::from_gxtb_tables(
        &structure,
        &basis,
        reference_distances.view(),
        parameters,
    )
    .unwrap();
    assert_close(
        direct.gamma()[[1, 4]],
        expected_gamma[[1, 4]],
        1.0e-15,
        "direct dense MFX gamma from table constructor",
    );

    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let coordination_numbers = GxtbCoordinationNumberInput {
        eeqbc: &[0.0, 0.0, 0.0],
        qvszp: &[0.0, 0.0, 0.0],
        internal: &[0.0, 0.0, 0.0],
        d4s_rev: &[0.0, 0.0, 0.0],
    };
    let state = model
        .pre_scf_state(
            positions.view(),
            translations.view(),
            coordination_numbers,
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
        )
        .unwrap();
    let from_model = model
        .mfx_dense_fock_from_pre_scf_state(
            &structure,
            &basis,
            &state,
            reference_distances.view(),
            parameters,
        )
        .unwrap();

    assert_close(
        from_model.gamma()[[4, 1]],
        expected_gamma[[4, 1]],
        1.0e-15,
        "model dense MFX gamma from pre-SCF state",
    );
}

#[test]
fn mfx_dense_fock_default_constructor_uses_recovered_gxtb_r0_and_kernel() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let reference_distances = gxtb_mfx_reference_distances_from_tables(&structure).unwrap();
    let parameters = GxtbMfxKernelParameters::gxtb_2025_defaults();
    let expected_gamma =
        gxtb_mfx_ao_gamma_from_tables(&structure, &basis, reference_distances.view(), parameters)
            .unwrap();

    let direct = GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();

    assert_close(
        direct.gamma()[[1, 4]],
        expected_gamma[[1, 4]],
        1.0e-15,
        "direct dense MFX gamma with recovered g-xTB defaults",
    );

    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let coordination_numbers = GxtbCoordinationNumberInput {
        eeqbc: &[0.0, 0.0, 0.0],
        qvszp: &[0.0, 0.0, 0.0],
        internal: &[0.0, 0.0, 0.0],
        d4s_rev: &[0.0, 0.0, 0.0],
    };
    let state = model
        .pre_scf_state(
            positions.view(),
            translations.view(),
            coordination_numbers,
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
        )
        .unwrap();
    let from_model = model
        .mfx_dense_fock_from_pre_scf_state_with_gxtb_defaults(&structure, &basis, &state)
        .unwrap();

    assert_close(
        from_model.gamma()[[4, 1]],
        expected_gamma[[4, 1]],
        1.0e-15,
        "model dense MFX gamma with recovered g-xTB defaults",
    );
}

#[test]
fn onsite_ri_hadamard_add_updates_only_same_shell_blocks() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        (10 * row + col) as Real + 0.25
    });
    let mut target = Array2::zeros((basis.nao, basis.nao));
    let shell_scale = vec![2.0, -0.5, Real::EPSILON, 3.0];

    gxtb_onsite_ri_hadamard_add(&mut target, source.view(), &basis, &shell_scale, 0.25).unwrap();

    assert_close(
        target[[0, 0]],
        0.125,
        1.0e-15,
        "onsite-RI s-shell block scaling",
    );
    assert_close(
        target[[1, 2]],
        -1.531_25,
        1.0e-15,
        "onsite-RI p-shell off-diagonal block scaling",
    );
    assert_close(
        target[[3, 1]],
        -3.906_25,
        1.0e-15,
        "onsite-RI p-shell reverse block scaling",
    );
    assert_close(
        target[[4, 4]],
        0.0,
        0.0,
        "onsite-RI skips scales below machine-epsilon threshold",
    );
    assert_close(
        target[[5, 5]],
        41.437_5,
        1.0e-14,
        "onsite-RI final H shell block scaling",
    );
    assert_close(
        target[[0, 1]],
        0.0,
        0.0,
        "onsite-RI leaves cross-shell AO entry unchanged",
    );
    assert_close(
        target[[1, 4]],
        0.0,
        0.0,
        "onsite-RI leaves cross-atom AO entry unchanged",
    );
}

#[test]
fn shell_hadamard_add_applies_directed_shell_pair_blocks() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        (10 * row + col) as Real + 0.25
    });
    let mut target = Array2::zeros((basis.nao, basis.nao));
    let scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        1.0 + (10 * row_shell + col_shell) as Real
    });

    gxtb_shell_hadamard_add(&mut target, source.view(), &basis, scale.view(), -0.125).unwrap();

    assert_close(
        target[[0, 0]],
        -0.125 * scale[[0, 0]] * source[[0, 0]],
        1.0e-15,
        "shell Hadamard O(s row), O(s col)",
    );
    assert_close(
        target[[1, 0]],
        -0.125 * scale[[1, 0]] * source[[1, 0]],
        1.0e-15,
        "shell Hadamard O(p row), O(s col)",
    );
    assert_close(
        target[[0, 1]],
        -0.125 * scale[[0, 1]] * source[[0, 1]],
        1.0e-15,
        "shell Hadamard O(s row), O(p col)",
    );
    assert_close(
        target[[4, 1]],
        -0.125 * scale[[2, 1]] * source[[4, 1]],
        1.0e-14,
        "shell Hadamard H1(s row), O(p col)",
    );
    assert_close(
        target[[1, 5]],
        -0.125 * scale[[1, 3]] * source[[1, 5]],
        1.0e-14,
        "shell Hadamard O(p row), H2(s col)",
    );
}

#[test]
fn atom_hadamard_add_applies_directed_atom_pair_blocks() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        (10 * row + col) as Real + 0.25
    });
    let mut target = Array2::zeros((basis.nao, basis.nao));
    let scale = Array2::from_shape_fn(
        (structure.natoms, structure.natoms),
        |(row_atom, col_atom)| 1.0 + (10 * row_atom + col_atom) as Real,
    );

    gxtb_atom_hadamard_add(&mut target, source.view(), &basis, scale.view(), 0.25).unwrap();

    assert_close(
        target[[0, 1]],
        0.25 * scale[[0, 0]] * source[[0, 1]],
        1.0e-15,
        "atom Hadamard O row, O col",
    );
    assert_close(
        target[[4, 0]],
        0.25 * scale[[1, 0]] * source[[4, 0]],
        1.0e-14,
        "atom Hadamard H1 row, O col",
    );
    assert_close(
        target[[0, 4]],
        0.25 * scale[[0, 1]] * source[[0, 4]],
        1.0e-14,
        "atom Hadamard O row, H1 col",
    );
    assert_close(
        target[[5, 4]],
        0.25 * scale[[2, 1]] * source[[5, 4]],
        1.0e-14,
        "atom Hadamard H2 row, H1 col",
    );
}

#[test]
fn onsite_fx_tensor_hadamard_add_applies_decompiled_slot_0x178_layout() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        (10 * row + col) as Real + 0.25
    });
    let mut target = Array2::zeros((basis.nao, basis.nao));
    let mut tensor = Array4::zeros((2, 2, structure.natoms, structure.natoms));

    for atom_a in 0..structure.natoms {
        for local_a in 0..basis.nsh_at[atom_a] {
            for atom_b in 0..structure.natoms {
                for local_b in 0..basis.nsh_at[atom_b] {
                    tensor[[local_b, local_a, atom_b, atom_a]] = 2.0
                        + (1000 * atom_b) as Real
                        + (100 * atom_a) as Real
                        + (10 * local_b) as Real
                        + local_a as Real;
                }
            }
        }
    }

    gxtb_onsite_fx_tensor_hadamard_add(&mut target, source.view(), &basis, tensor.view(), -0.25)
        .unwrap();

    let scale = |atom_b: usize, local_b: usize, atom_a: usize, local_a: usize| {
        -0.25 * tensor[[local_b, local_a, atom_b, atom_a]]
    };

    assert_close(
        target[[0, 0]],
        scale(0, 0, 0, 0) * source[[0, 0]],
        1.0e-15,
        "onsite-FX tensor slot 0x178 O(s row), O(s col)",
    );
    assert_close(
        target[[1, 0]],
        scale(0, 1, 0, 0) * source[[1, 0]],
        1.0e-14,
        "onsite-FX tensor slot 0x178 O(p row), O(s col)",
    );
    assert_close(
        target[[4, 1]],
        scale(1, 0, 0, 1) * source[[4, 1]],
        1.0e-12,
        "onsite-FX tensor slot 0x178 H1(s row), O(p col)",
    );
    assert_close(
        target[[1, 4]],
        scale(0, 1, 1, 0) * source[[1, 4]],
        1.0e-12,
        "onsite-FX tensor slot 0x178 O(p row), H1(s col)",
    );
}

#[test]
fn onsite_fx_tensor_symv_matches_decompiled_worker_shell_sums() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let source = [0.25, 0.4, -0.1, 0.7, -0.3, 0.9];
    let mut target = vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.5];
    let mut expected = target.clone();

    let o_s_sum = source[0];
    let o_p_sum = source[1] + source[2] + source[3];
    expected[0] += tensor[[0, 0, 0, 0]] * o_s_sum + tensor[[0, 1, 0, 0]] * o_p_sum;
    for value in expected.iter_mut().take(4).skip(1) {
        *value += tensor[[1, 0, 0, 0]] * o_s_sum + tensor[[1, 1, 0, 0]] * o_p_sum;
    }
    expected[4] += tensor[[0, 0, 1, 1]] * source[4];
    expected[5] += tensor[[0, 0, 2, 2]] * source[5];

    gxtb_onsite_fx_tensor_symv(&mut target, &source, &basis, tensor.view()).unwrap();

    for (ao, (&actual, &expected)) in target.iter().zip(&expected).enumerate() {
        assert_close(
            actual,
            expected,
            1.0e-15,
            &format!("onsite-FX symv AO {ao} shell-sum update"),
        );
    }
}

#[test]
fn source_field_onsite_fx_symv_columns_matches_vector_worker_per_column() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let source = array![
        [0.25, -0.3],
        [0.4, 0.2],
        [-0.1, 0.5],
        [0.7, -0.4],
        [-0.3, 0.9],
        [0.9, -0.2]
    ];
    let mut target = array![
        [1.0, 0.5],
        [2.0, -1.0],
        [3.0, 1.5],
        [4.0, -2.0],
        [-1.0, 0.25],
        [0.5, -0.75]
    ];
    let mut expected = target.clone();
    for column in 0..source.ncols() {
        let source_column = source.column(column).to_vec();
        let mut target_column = expected.column(column).to_vec();
        gxtb_onsite_fx_tensor_symv(&mut target_column, &source_column, &basis, tensor.view())
            .unwrap();
        for (row, value) in target_column.into_iter().enumerate() {
            expected[[row, column]] = value;
        }
    }

    gxtb_source_field_onsite_fx_symv_columns(&mut target, source.view(), &basis, tensor.view())
        .unwrap();

    for ((row, col), &actual) in target.indexed_iter() {
        assert_close(
            actual,
            expected[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock onsite_fx_symv source column ({row},{col})"),
        );
    }
}

#[test]
fn get_kfock_onsite_fx_source_fields_match_recovered_descriptor_triples() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let i_stack_800 = Array2::from_shape_fn((basis.nao, 3), |(row, col)| {
        0.1 + (row as Real) * 0.25 - (col as Real) * 0.5
    });
    let i_stack_860 = Array2::from_shape_fn((basis.nao, 3), |(row, col)| {
        -0.2 + (row as Real) * 0.4 + (col as Real) * 0.125
    });
    let i_stack_8c0 = Array2::from_shape_fn((basis.nao, 3), |(row, col)| {
        0.7 - (row as Real) * 0.1 + (col as Real) * 0.3
    });

    let fields = gxtb_get_kfock_onsite_fx_source_fields(
        i_stack_800.view(),
        i_stack_860.view(),
        i_stack_8c0.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    let mut expected_520 = Array2::zeros(i_stack_800.dim());
    let mut expected_580 = Array2::zeros(i_stack_860.dim());
    let mut expected_5e0 = Array2::zeros(i_stack_8c0.dim());
    gxtb_source_field_onsite_fx_symv_columns(
        &mut expected_520,
        i_stack_800.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    gxtb_source_field_onsite_fx_symv_columns(
        &mut expected_580,
        i_stack_860.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    gxtb_source_field_onsite_fx_symv_columns(
        &mut expected_5e0,
        i_stack_8c0.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for ((row, col), &value) in fields.i_stack_520.indexed_iter() {
        assert_close(
            value,
            expected_520[[row, col]],
            1.0e-15,
            &format!("line 1529 iStack_800 -> iStack_520 source field ({row},{col})"),
        );
    }
    for ((row, col), &value) in fields.i_stack_580.indexed_iter() {
        assert_close(
            value,
            expected_580[[row, col]],
            1.0e-15,
            &format!("line 1582 iStack_860 -> iStack_580 source field ({row},{col})"),
        );
    }
    for ((row, col), &value) in fields.i_stack_5e0.indexed_iter() {
        assert_close(
            value,
            expected_5e0[[row, col]],
            1.0e-15,
            &format!("line 2505 iStack_8c0 -> iStack_5e0 source field ({row},{col})"),
        );
    }
}

#[test]
fn get_kfock_var4a8_current_column_source_matches_line_1529_copy() {
    let var_4a8 = array![
        [0.1, -0.2, 0.3],
        [1.4, 1.5, -1.6],
        [-2.7, 2.8, 2.9],
        [3.1, -3.2, 3.3]
    ];

    let source = gxtb_get_kfock_var4a8_current_column_source(var_4a8.view(), 2).unwrap();

    assert_eq!(source.len(), var_4a8.nrows());
    for row in 0..var_4a8.nrows() {
        assert_close(
            source[row],
            var_4a8[[row, 1]],
            0.0,
            &format!("x64 get_kfock line 1529 iStack_800 source row {row}"),
        );
    }

    assert!(gxtb_get_kfock_var4a8_current_column_source(var_4a8.view(), 0).is_err());
    assert!(gxtb_get_kfock_var4a8_current_column_source(var_4a8.view(), 4).is_err());
}

#[test]
fn get_kfock_var760_diagonal_source_matches_line_1582_copy() {
    let var_760 = array![
        [0.11, -0.12, 0.13, 0.14],
        [-1.21, 1.22, -1.23, 1.24],
        [2.31, -2.32, 2.33, -2.34],
        [-3.41, 3.42, -3.43, 3.44]
    ];

    let source = gxtb_get_kfock_var760_diagonal_source(var_760.view()).unwrap();

    assert_eq!(source.len(), var_760.nrows());
    for index in 0..var_760.nrows() {
        assert_close(
            source[index],
            var_760[[index, index]],
            0.0,
            &format!("x64 get_kfock line 1582 iStack_860 source diagonal {index}"),
        );
    }

    let nonsquare = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
    assert!(gxtb_get_kfock_var760_diagonal_source(nonsquare.view()).is_err());

    let nonfinite = array![[1.0, 0.0], [0.0, Real::NAN]];
    assert!(gxtb_get_kfock_var760_diagonal_source(nonfinite.view()).is_err());
}

#[test]
fn get_kfock_istack920_row_sum_source_matches_line_2505_copy() {
    let i_stack_920 = array![
        [0.1, -0.2, 0.3, 0.4],
        [1.5, 1.6, -1.7, 1.8],
        [-2.1, 2.2, 2.3, -2.4]
    ];

    let source = gxtb_get_kfock_istack920_row_sum_source(i_stack_920.view()).unwrap();

    assert_eq!(source.len(), i_stack_920.ncols());
    for column in 0..i_stack_920.ncols() {
        let expected = i_stack_920.column(column).sum();
        assert_close(
            source[column],
            expected,
            1.0e-15,
            &format!("x64 get_kfock line 2505 iStack_8c0 source column {column}"),
        );
    }

    let empty_rows = Array2::<Real>::zeros((0, 4));
    let zero_source = gxtb_get_kfock_istack920_row_sum_source(empty_rows.view()).unwrap();
    assert_eq!(zero_source.to_vec(), vec![0.0; 4]);

    let nonfinite = array![[1.0, 2.0], [Real::INFINITY, 3.0]];
    assert!(gxtb_get_kfock_istack920_row_sum_source(nonfinite.view()).is_err());
}

#[test]
fn get_kfock_recovered_input_vectors_match_outlined_worker_fan_in_sources() {
    let basis = water_qvszp_shell_shape_basis(&water_structure());
    let var_4a8 = Array2::from_shape_fn((basis.nao, 3), |(row, col)| {
        -0.5 + row as Real * 0.21 + col as Real * 0.17
    });
    let var_760 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.3 - row as Real * 0.08 + col as Real * 0.04
    });
    let i_stack_920 = Array2::from_shape_fn((3, basis.nao), |(row, col)| {
        -0.7 + row as Real * 0.12 - col as Real * 0.09
    });

    let inputs = gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers(
        var_4a8.view(),
        3,
        var_760.view(),
        i_stack_920.view(),
    )
    .unwrap();

    let expected_800 = gxtb_get_kfock_var4a8_current_column_source(var_4a8.view(), 3).unwrap();
    let expected_860 = gxtb_get_kfock_var760_diagonal_source(var_760.view()).unwrap();
    let expected_8c0 = gxtb_get_kfock_istack920_row_sum_source(i_stack_920.view()).unwrap();
    for index in 0..basis.nao {
        assert_close(
            inputs.i_stack_800[index],
            expected_800[index],
            0.0,
            &format!("outlined worker fan-in iStack_800({index})"),
        );
        assert_close(
            inputs.i_stack_860[index],
            expected_860[index],
            0.0,
            &format!("outlined worker fan-in iStack_860({index})"),
        );
        assert_close(
            inputs.i_stack_8c0[index],
            expected_8c0[index],
            1.0e-15,
            &format!("outlined worker fan-in iStack_8c0({index})"),
        );
    }

    assert!(
        gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers(
            var_4a8.view(),
            0,
            var_760.view(),
            i_stack_920.view(),
        )
        .is_err()
    );
}

#[test]
fn get_kfock_recovered_source_vectors_feed_three_onsite_fx_symv_calls() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let var_4a8 = Array2::from_shape_fn((basis.nao, 3), |(row, col)| {
        0.2 + row as Real * 0.17 - col as Real
    });
    let var_760 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.3 + row as Real * 0.11 + col as Real * 0.07
    });
    let i_stack_920 = Array2::from_shape_fn((4, basis.nao), |(row, col)| {
        0.5 - row as Real * 0.13 + col as Real * 0.19
    });

    let vectors = gxtb_get_kfock_onsite_fx_source_vectors_from_recovered_producers(
        var_4a8.view(),
        2,
        var_760.view(),
        i_stack_920.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    let source_800 = gxtb_get_kfock_var4a8_current_column_source(var_4a8.view(), 2).unwrap();
    let source_860 = gxtb_get_kfock_var760_diagonal_source(var_760.view()).unwrap();
    let source_8c0 = gxtb_get_kfock_istack920_row_sum_source(i_stack_920.view()).unwrap();
    let mut expected_520 = vec![0.0; basis.nao];
    let mut expected_580 = vec![0.0; basis.nao];
    let mut expected_5e0 = vec![0.0; basis.nao];
    gxtb_onsite_fx_tensor_symv(
        &mut expected_520,
        source_800.as_slice().unwrap(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    gxtb_onsite_fx_tensor_symv(
        &mut expected_580,
        source_860.as_slice().unwrap(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    gxtb_onsite_fx_tensor_symv(
        &mut expected_5e0,
        source_8c0.as_slice().unwrap(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for index in 0..basis.nao {
        assert_close(
            vectors.i_stack_520[index],
            expected_520[index],
            1.0e-15,
            &format!("line 1529 recovered source-stage iStack_520 AO {index}"),
        );
        assert_close(
            vectors.i_stack_580[index],
            expected_580[index],
            1.0e-15,
            &format!("line 1582 recovered source-stage iStack_580 AO {index}"),
        );
        assert_close(
            vectors.i_stack_5e0[index],
            expected_5e0[index],
            1.0e-15,
            &format!("line 2505 recovered source-stage iStack_5e0 AO {index}"),
        );
    }

    let wrong_i_stack_920 = Array2::<Real>::zeros((2, basis.nao + 1));
    assert!(
        gxtb_get_kfock_onsite_fx_source_vectors_from_recovered_producers(
            var_4a8.view(),
            2,
            var_760.view(),
            wrong_i_stack_920.view(),
            &basis,
            tensor.view(),
        )
        .is_err()
    );
}

#[test]
fn source_field_elementwise_product_matches_decompiled_var760_to_istack920_store() {
    let lhs = array![[1.0, -2.0, 0.5], [0.25, 3.0, -4.0]];
    let rhs = array![[0.5, 4.0, -1.5], [-2.0, 0.125, 0.75]];

    let source = gxtb_source_field_elementwise_product(lhs.view(), rhs.view()).unwrap();

    for ((row, col), &actual) in source.indexed_iter() {
        assert_close(
            actual,
            lhs[[row, col]] * rhs[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock var_760h -> iStack_920 product ({row},{col})"),
        );
    }
}

#[test]
fn get_kfock_istack920_product_source_names_recovered_elementwise_stores() {
    let var_760 = array![[0.25, -1.5, 2.0], [3.0, -4.0, 0.125]];
    let source_factor = array![[4.0, -2.0, 0.5], [-0.25, 1.25, 8.0]];

    let i_stack_920 =
        gxtb_get_kfock_istack920_product_source(var_760.view(), source_factor.view()).unwrap();

    for ((row, col), &actual) in i_stack_920.indexed_iter() {
        assert_close(
            actual,
            var_760[[row, col]] * source_factor[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock iStack_920 product-source ({row},{col})"),
        );
    }

    let wrong_shape = array![[1.0, 2.0, 3.0]];
    assert!(gxtb_get_kfock_istack920_product_source(var_760.view(), wrong_shape.view()).is_err());

    let nonfinite = array![[1.0, Real::NAN, 3.0], [4.0, 5.0, 6.0]];
    assert!(gxtb_get_kfock_istack920_product_source(var_760.view(), nonfinite.view()).is_err());
}

#[test]
fn get_kfock_istack920_source_factor_descriptor_selects_decompiled_var4a0_operand_view() {
    let var_760 = array![
        [0.25, -1.5, 2.0, 0.75],
        [3.0, -4.0, 0.125, -0.5],
        [1.25, 0.5, -2.5, 4.0]
    ];
    let descriptor = GxtbKfockSourceFactorDescriptorInput {
        base_offset: 5,
        rows: var_760.nrows(),
        cols: var_760.ncols(),
        row_stride: 2,
        col_stride: 7,
    };
    let mut backing = vec![-99.0; 34];
    let expected_source = Array2::from_shape_fn(var_760.dim(), |(row, col)| {
        let value = 0.5 + row as Real * 1.25 - col as Real * 0.375;
        backing[descriptor.base_offset
            + row * descriptor.row_stride as usize
            + col * descriptor.col_stride as usize] = value;
        value
    });

    let source = gxtb_get_kfock_istack920_source_factor_view(&backing, descriptor).unwrap();
    for ((row, col), &actual) in source.indexed_iter() {
        assert_close(
            actual,
            expected_source[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock var_4a0h source-factor view ({row},{col})"),
        );
    }

    let i_stack_920 = gxtb_get_kfock_istack920_product_source_from_factor_descriptor(
        var_760.view(),
        &backing,
        descriptor,
    )
    .unwrap();
    for ((row, col), &actual) in i_stack_920.indexed_iter() {
        assert_close(
            actual,
            var_760[[row, col]] * expected_source[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock descriptor-selected iStack_920 ({row},{col})"),
        );
    }

    let mut too_short = backing.clone();
    too_short.truncate(30);
    assert!(gxtb_get_kfock_istack920_source_factor_view(&too_short, descriptor).is_err());

    let zero_stride = GxtbKfockSourceFactorDescriptorInput {
        row_stride: 0,
        ..descriptor
    };
    assert!(gxtb_get_kfock_istack920_source_factor_view(&backing, zero_stride).is_err());
}

#[test]
fn get_gons_source_products_match_recovered_worker_literals() {
    let lhs = array![[1.0, -2.0, 0.5], [4.0, -1.25, 0.25]];
    let rhs = array![[0.25, -1.5, 2.0], [0.125, 3.0, -4.0]];
    let scale: Real = 1.75;

    let products = gxtb_get_gons_source_products(lhs.view(), rhs.view(), scale).unwrap();

    assert_close(
        products.positive_half_scale,
        0.5 * scale,
        1.0e-15,
        "x64 get_gons recovered +0.5 scalar literal",
    );
    assert_close(
        products.negative_half_scale,
        -0.5 * scale,
        1.0e-15,
        "x64 get_gons recovered -0.5 scalar literal",
    );

    for ((row, col), &value) in lhs.indexed_iter() {
        assert_close(
            products.lhs_times_positive_half[[row, col]],
            value * 0.5 * scale,
            1.0e-15,
            &format!("x64 get_gons var_100h * auVar43 source ({row},{col})"),
        );
        assert_close(
            products.lhs_times_rhs[[row, col]],
            value * rhs[[row, col]],
            1.0e-15,
            &format!("x64 get_gons var_100h * var_f8h product ({row},{col})"),
        );
    }
}

#[test]
fn get_gons_angular_normalization_matches_recovered_worker_branch() {
    assert_eq!(
        gxtb_get_gons_angular_normalization(0),
        None,
        "x64 get_gons jumps over the angular-normalization stores for l=0"
    );

    for (angular, expected) in [(1, 1.0 / 6.0), (2, 1.0 / 10.0), (3, 1.0 / 14.0)] {
        assert_close(
            gxtb_get_gons_angular_normalization(angular).unwrap(),
            expected,
            1.0e-15,
            &format!("x64 get_gons angular normalization for l={angular}"),
        );
    }
}

#[test]
fn get_gons_completed_source_fields_match_recovered_scalar_store_sequence() {
    let lhs = array![[0.25, -1.5], [2.0, 0.5]];
    let rhs = array![[0.4, -0.2], [0.125, 1.5]];
    let auxiliary = array![[1.2, -0.75], [0.5, 2.0]];
    let scale = 1.75;
    let angular = 2;

    let fields = gxtb_get_gons_completed_source_fields(
        lhs.view(),
        rhs.view(),
        auxiliary.view(),
        angular,
        scale,
    )
    .unwrap();
    let angular_normalization = 1.0 / 10.0;
    let normalized_scaled_auxiliary_complement = fields
        .normalized_scaled_auxiliary_complement
        .as_ref()
        .unwrap();
    let normalized_negative_scaled_lhs_auxiliary = fields
        .normalized_negative_scaled_lhs_auxiliary
        .as_ref()
        .unwrap();

    for ((row, col), &lhs_value) in lhs.indexed_iter() {
        let lhs_times_rhs: Real = lhs_value * rhs[[row, col]];
        let lhs_times_positive_half: Real = lhs_value * 0.5 * scale;
        let scaled_auxiliary: Real = scale * auxiliary[[row, col]];
        let expected_complement: Real =
            (-scaled_auxiliary).mul_add(lhs_times_rhs, scaled_auxiliary);
        let expected_negative = -2.0 * (lhs_times_positive_half * auxiliary[[row, col]]);

        assert_close(
            fields.scaled_auxiliary_complement[[row, col]],
            expected_complement,
            1.0e-15,
            &format!("x64 get_gons vfnmadd213sd scalar store ({row},{col})"),
        );
        assert_close(
            fields.negative_scaled_lhs_auxiliary[[row, col]],
            expected_negative,
            1.0e-15,
            &format!("x64 get_gons doubled sign-flipped scalar store ({row},{col})"),
        );
        assert_close(
            normalized_scaled_auxiliary_complement[[row, col]],
            expected_complement * angular_normalization,
            1.0e-15,
            &format!("x64 get_gons normalized complement store ({row},{col})"),
        );
        assert_close(
            normalized_negative_scaled_lhs_auxiliary[[row, col]],
            expected_negative * angular_normalization,
            1.0e-15,
            &format!("x64 get_gons normalized negative store ({row},{col})"),
        );
    }

    let s_fields =
        gxtb_get_gons_completed_source_fields(lhs.view(), rhs.view(), auxiliary.view(), 0, scale)
            .unwrap();
    assert!(s_fields.normalized_scaled_auxiliary_complement.is_none());
    assert!(s_fields.normalized_negative_scaled_lhs_auxiliary.is_none());
}

#[test]
fn get_gons_write_completed_source_fields_updates_explicit_output_descriptors() {
    let lhs = array![[0.25, -1.5], [2.0, 0.5]];
    let rhs = array![[0.4, -0.2], [0.125, 1.5]];
    let auxiliary = array![[1.2, -0.75], [0.5, 2.0]];
    let fields =
        gxtb_get_gons_completed_source_fields(lhs.view(), rhs.view(), auxiliary.view(), 1, 1.75)
            .unwrap();

    let mut scaled_auxiliary_complement = Array2::from_elem(lhs.dim(), -99.0);
    let mut negative_scaled_lhs_auxiliary = Array2::from_elem(lhs.dim(), -88.0);
    let mut normalized_scaled_auxiliary_complement = Array2::from_elem(lhs.dim(), -77.0);
    let mut normalized_negative_scaled_lhs_auxiliary = Array2::from_elem(lhs.dim(), -66.0);

    gxtb_get_gons_write_completed_source_fields(
        &fields,
        GxtbGetGonsOutputViewsMut {
            scaled_auxiliary_complement: scaled_auxiliary_complement.view_mut(),
            negative_scaled_lhs_auxiliary: negative_scaled_lhs_auxiliary.view_mut(),
            normalized_scaled_auxiliary_complement: Some(
                normalized_scaled_auxiliary_complement.view_mut(),
            ),
            normalized_negative_scaled_lhs_auxiliary: Some(
                normalized_negative_scaled_lhs_auxiliary.view_mut(),
            ),
        },
    )
    .unwrap();

    assert_eq!(
        scaled_auxiliary_complement,
        fields.scaled_auxiliary_complement
    );
    assert_eq!(
        negative_scaled_lhs_auxiliary,
        fields.negative_scaled_lhs_auxiliary
    );
    assert_eq!(
        normalized_scaled_auxiliary_complement,
        *fields
            .normalized_scaled_auxiliary_complement
            .as_ref()
            .unwrap()
    );
    assert_eq!(
        normalized_negative_scaled_lhs_auxiliary,
        *fields
            .normalized_negative_scaled_lhs_auxiliary
            .as_ref()
            .unwrap()
    );
}

#[test]
fn get_gons_zero_and_write_preserves_wrapper_zeroing_for_skipped_normalized_branch() {
    let lhs = array![[0.25, -1.5], [2.0, 0.5]];
    let rhs = array![[0.4, -0.2], [0.125, 1.5]];
    let auxiliary = array![[1.2, -0.75], [0.5, 2.0]];
    let fields =
        gxtb_get_gons_completed_source_fields(lhs.view(), rhs.view(), auxiliary.view(), 0, 1.75)
            .unwrap();

    let mut scaled_auxiliary_complement = Array2::from_elem(lhs.dim(), -99.0);
    let mut negative_scaled_lhs_auxiliary = Array2::from_elem(lhs.dim(), -88.0);
    let mut normalized_scaled_auxiliary_complement = Array2::from_elem(lhs.dim(), -77.0);
    let mut normalized_negative_scaled_lhs_auxiliary = Array2::from_elem(lhs.dim(), -66.0);

    gxtb_get_gons_zero_and_write_completed_source_fields(
        &fields,
        GxtbGetGonsOutputViewsMut {
            scaled_auxiliary_complement: scaled_auxiliary_complement.view_mut(),
            negative_scaled_lhs_auxiliary: negative_scaled_lhs_auxiliary.view_mut(),
            normalized_scaled_auxiliary_complement: Some(
                normalized_scaled_auxiliary_complement.view_mut(),
            ),
            normalized_negative_scaled_lhs_auxiliary: Some(
                normalized_negative_scaled_lhs_auxiliary.view_mut(),
            ),
        },
    )
    .unwrap();

    assert_eq!(
        scaled_auxiliary_complement,
        fields.scaled_auxiliary_complement
    );
    assert_eq!(
        negative_scaled_lhs_auxiliary,
        fields.negative_scaled_lhs_auxiliary
    );
    assert_eq!(
        normalized_scaled_auxiliary_complement,
        Array2::<Real>::zeros(lhs.dim())
    );
    assert_eq!(
        normalized_negative_scaled_lhs_auxiliary,
        Array2::<Real>::zeros(lhs.dim())
    );
}

#[test]
fn get_gons_semantic_contract_matches_rust_like_slice_report() {
    let operations = gxtb_get_gons_semantic_operations();

    assert_eq!(
        operations
            .iter()
            .map(|operation| operation.name)
            .collect::<Vec<_>>(),
        vec![
            "positive_half_scale",
            "negative_half_scale",
            "lhs_times_positive_half",
            "lhs_times_rhs",
            "scaled_auxiliary_complement",
            "negative_scaled_lhs_auxiliary",
            "angular_normalization",
            "normalized_scaled_auxiliary_complement",
            "normalized_negative_scaled_lhs_auxiliary",
        ],
        "tmp/decomp get_kfock_call_slices.json worker_semantic_operations order"
    );
    assert_eq!(operations[0].evidence_lines, &[201]);
    assert_eq!(operations[1].evidence_lines, &[203]);
    assert_eq!(operations[2].evidence_lines, &[316, 348]);
    assert_eq!(operations[3].evidence_lines, &[319, 345]);
    assert_eq!(operations[4].evidence_lines, &[563, 573, 577, 579, 582]);
    assert_eq!(
        operations[5].evidence_lines,
        &[564, 573, 576, 578, 580, 583]
    );
    assert_eq!(operations[6].evidence_lines, &[587, 588, 589]);
    assert_eq!(operations[7].evidence_lines, &[595, 597]);
    assert_eq!(operations[8].evidence_lines, &[596, 601]);
    assert_eq!(
        operations[2].rust_expression,
        "lhs_times_positive_half[(row, col)] = lhs[(row, col)] * positive_half_scale;"
    );
    assert_eq!(
        operations[3].rust_expression,
        "lhs_times_rhs[(row, col)] = lhs[(row, col)] * rhs[(row, col)];"
    );
    assert_eq!(
        operations[4].rust_expression,
        "scaled_auxiliary_complement[(row, col)] = (-scaled_auxiliary).mul_add(lhs_times_rhs[(row, col)], scaled_auxiliary);"
    );
    assert_eq!(
        operations[5].rust_expression,
        "negative_scaled_lhs_auxiliary[(row, col)] = -2.0 * (lhs_times_positive_half[(row, col)] * auxiliary[(row, col)]);"
    );
    assert_eq!(
        operations[6].rust_expression,
        "let angular_normalization = 1.0 / (4.0 * angular_momentum as Real + 2.0);"
    );
    assert_eq!(
        operations[7].rust_expression,
        "normalized_scaled_auxiliary_complement[(row, col)] = scaled_auxiliary_complement[(row, col)] * angular_normalization;"
    );
    assert_eq!(
        operations[8].rust_expression,
        "normalized_negative_scaled_lhs_auxiliary[(row, col)] = negative_scaled_lhs_auxiliary[(row, col)] * angular_normalization;"
    );
}

#[test]
fn get_gons_wrapper_contract_matches_decompiled_slice_report() {
    let contract = gxtb_get_gons_wrapper_contract();

    assert_eq!(
        contract.worker, "fcn.0804d862",
        "tmp/decomp get_kfock_call_slices.json get_gons.worker"
    );
    assert_eq!(
        contract.output_descriptors,
        &["arg_10h", "arg_18h", "arg_20h", "arg_28h"],
        "get_gons wrapper output descriptors"
    );
    assert_eq!(
        contract.zeroed_descriptors, contract.output_descriptors,
        "get_gons wrapper zeroes all four output descriptors before the worker"
    );

    assert_eq!(contract.worker_pointer_bindings.len(), 4);
    assert_eq!(contract.worker_pointer_bindings[0].descriptor, "arg_10h");
    assert_eq!(contract.worker_pointer_bindings[0].local, "piVar4");
    assert_eq!(
        contract.worker_pointer_bindings[0].pointer_type,
        "int32_t **"
    );
    assert_eq!(contract.worker_pointer_bindings[1].descriptor, "arg_18h");
    assert_eq!(contract.worker_pointer_bindings[1].local, "puVar51");
    assert_eq!(
        contract.worker_pointer_bindings[1].pointer_type,
        "uint64_t **"
    );
    assert_eq!(contract.worker_pointer_bindings[2].descriptor, "arg_20h");
    assert_eq!(contract.worker_pointer_bindings[2].local, "piVar11");
    assert_eq!(
        contract.worker_pointer_bindings[2].pointer_type,
        "int64_t **"
    );
    assert_eq!(contract.worker_pointer_bindings[3].descriptor, "arg_28h");
    assert_eq!(contract.worker_pointer_bindings[3].local, "piVar52");
    assert_eq!(
        contract.worker_pointer_bindings[3].pointer_type,
        "int64_t **"
    );

    assert_eq!(contract.scalar_constants.len(), 2);
    assert_eq!(contract.scalar_constants[0].hex, "0x3fe0000000000000");
    assert_eq!(contract.scalar_constants[0].label, "positive half");
    assert_close(
        contract.scalar_constants[0].value,
        0.5,
        0.0,
        "get_gons positive-half scalar literal",
    );
    assert_eq!(contract.scalar_constants[1].hex, "0xbfe0000000000000");
    assert_eq!(contract.scalar_constants[1].label, "negative half");
    assert_close(
        contract.scalar_constants[1].value,
        -0.5,
        0.0,
        "get_gons negative-half scalar literal",
    );
}

#[test]
fn get_gons_source_load_contract_matches_asm_slice_report() {
    let sources = gxtb_get_gons_source_loads();

    assert_eq!(
        sources.iter().map(|source| source.name).collect::<Vec<_>>(),
        vec!["lhs_source", "rhs_source", "auxiliary_source"],
        "get_gons ASM source load order"
    );

    assert_eq!(sources[0].value_register, "xmm13");
    assert_eq!(sources[0].base_register, "rdx");
    assert_eq!(sources[0].index_register, "rsi");
    assert_eq!(sources[0].base_origin, "var_38h");
    assert_eq!(sources[0].index_origin, "var_90h * rax");
    assert_eq!(sources[0].evidence_lines, &[562]);
    assert_eq!(sources[1].value_register, "xmm19");
    assert_eq!(sources[1].base_register, "rdi");
    assert_eq!(sources[1].index_register, "r8");
    assert_eq!(sources[1].base_origin, "var_c0h");
    assert_eq!(sources[1].index_origin, "var_98h * rax");
    assert_eq!(sources[1].evidence_lines, &[563]);
    assert_eq!(sources[2].value_register, "xmm16");
    assert_eq!(sources[2].base_register, "r11");
    assert_eq!(sources[2].index_register, "r12");
    assert_eq!(sources[2].base_origin, "var_b8h");
    assert_eq!(sources[2].index_origin, "(r9 + r10) * rax");
    assert_eq!(sources[2].evidence_lines, &[573]);
}

#[test]
fn get_gons_store_destination_contract_matches_asm_slice_report() {
    let destinations = gxtb_get_gons_store_destinations();

    assert_eq!(
        destinations
            .iter()
            .map(|destination| destination.name)
            .collect::<Vec<_>>(),
        vec![
            "scaled_auxiliary_complement",
            "negative_scaled_lhs_auxiliary",
            "normalized_scaled_auxiliary_complement",
            "normalized_negative_scaled_lhs_auxiliary",
        ],
        "get_gons ASM store destination order"
    );

    assert_eq!(destinations[0].value_register, "xmm19");
    assert_eq!(destinations[0].base_register, "r15");
    assert_eq!(destinations[0].index_register, "rdx");
    assert_eq!(destinations[0].base_origin, "var_a8h");
    assert_eq!(destinations[0].index_origin, "(r13 + r14) * rax");
    assert_eq!(destinations[0].evidence_lines, &[582]);
    assert_eq!(destinations[1].value_register, "xmm15");
    assert_eq!(destinations[1].base_register, "r8");
    assert_eq!(destinations[1].index_register, "r9");
    assert_eq!(destinations[1].base_origin, "var_f8h");
    assert_eq!(
        destinations[1].index_origin,
        "((rsi + rdi) + var_70h) * rax"
    );
    assert_eq!(destinations[1].evidence_lines, &[583]);
    assert_eq!(destinations[2].value_register, "xmm16");
    assert_eq!(destinations[2].base_register, "rsi");
    assert_eq!(destinations[2].index_register, "rdi");
    assert_eq!(destinations[2].base_origin, "var_a0h");
    assert_eq!(destinations[2].index_origin, "rax * var_108h");
    assert_eq!(destinations[2].evidence_lines, &[597]);
    assert_eq!(destinations[3].value_register, "xmm15");
    assert_eq!(destinations[3].base_register, "rax");
    assert_eq!(destinations[3].index_register, "r10");
    assert_eq!(destinations[3].base_origin, "var_118h");
    assert_eq!(destinations[3].index_origin, "(r8 + r9) * rax");
    assert_eq!(destinations[3].evidence_lines, &[601]);
}

#[test]
fn source_field_daxpy_matches_closed_wrap_daxpy_contract() {
    let xvec = array![1.0, -2.0, 0.5, 4.0];
    let yvec = array![0.25, 3.0, -1.0, 0.75];

    let actual = gxtb_source_field_daxpy(xvec.view(), yvec.view(), 0.25).unwrap();
    let expected = array![0.5, 2.5, -0.875, 1.75];

    for (index, (&value, &expected_value)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_close(
            value,
            expected_value,
            1.0e-15,
            &format!("x64 get_kfock wrap_daxpy source vector index {index}"),
        );
    }
}

#[test]
fn source_field_scaled_column_daxpy_matches_get_kfock_column_setup() {
    let source = array![[1.0, -2.0], [0.5, 4.0], [-1.5, 0.25]];
    let mut target = array![[0.25, 1.0], [-0.5, 2.0], [3.0, -1.0]];
    let scales = array![2.0, -0.5];

    gxtb_source_field_scaled_column_daxpy(&mut target, source.view(), scales.view(), 0.25).unwrap();

    let expected = array![
        [0.25 + 0.5 * 1.0, 1.0 + -0.125 * -2.0],
        [-0.5 + 0.5 * 0.5, 2.0 + -0.125 * 4.0],
        [3.0 + 0.5 * -1.5, -1.0 + -0.125 * 0.25]
    ];
    for ((row, col), &value) in target.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock column-scaled daxpy source field ({row},{col})"),
        );
    }
}

#[test]
fn get_kfock_recovered_daxpy_updates_apply_decompiled_literals() {
    let source_025 = array![[1.0, -2.0], [0.5, 4.0], [-1.5, 0.25]];
    let source_05 = array![[-0.25, 2.0], [3.0, -1.0], [0.75, 1.5]];
    let mut target_025 = array![[0.25, 1.0], [-0.5, 2.0], [3.0, -1.0]];
    let mut target_05 = array![[1.5, -0.75], [0.5, 0.25], [-2.0, 4.0]];
    let i_stack_520 = array![2.0, -0.5];
    let i_stack_580 = array![-1.25, 0.75];

    let mut expected_025 = target_025.clone();
    let mut expected_05 = target_05.clone();
    gxtb_source_field_scaled_column_daxpy(
        &mut expected_025,
        source_025.view(),
        i_stack_520.view(),
        0.25,
    )
    .unwrap();
    gxtb_source_field_scaled_column_daxpy(
        &mut expected_05,
        source_05.view(),
        i_stack_580.view(),
        0.5,
    )
    .unwrap();

    gxtb_get_kfock_apply_recovered_daxpy_updates(
        &mut target_025,
        source_025.view(),
        i_stack_520.view(),
        &mut target_05,
        source_05.view(),
        i_stack_580.view(),
    )
    .unwrap();

    for ((row, col), &value) in target_025.indexed_iter() {
        assert_close(
            value,
            expected_025[[row, col]],
            1.0e-15,
            &format!("line 3211 recovered 0.25 DAXPY update ({row},{col})"),
        );
    }
    for ((row, col), &value) in target_05.indexed_iter() {
        assert_close(
            value,
            expected_05[[row, col]],
            1.0e-15,
            &format!("line 3283 recovered 0.5 DAXPY update ({row},{col})"),
        );
    }
}

#[test]
fn get_kfock_var4a0_line3211_daxpy_update_uses_i_stack_520_scale() {
    let var_4a0 = array![[1.2, -0.4, 2.0], [-3.0, 0.5, 0.25]];
    let mut var_760 = array![[0.1, 1.0, -2.0], [4.0, -0.75, 3.5]];
    let i_stack_520 = array![2.0, -1.5, 0.25];

    let mut expected = var_760.clone();
    gxtb_source_field_scaled_column_daxpy(&mut expected, var_4a0.view(), i_stack_520.view(), 0.25)
        .unwrap();

    gxtb_get_kfock_apply_var4a0_line3211_daxpy_update(
        &mut var_760,
        var_4a0.view(),
        i_stack_520.view(),
    )
    .unwrap();

    for ((row, col), &value) in var_760.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock line 3211 var_4a0 DAXPY ({row},{col})"),
        );
    }

    let wrong_var_4a0 = array![[1.0, 2.0]];
    assert!(gxtb_get_kfock_apply_var4a0_line3211_daxpy_update(
        &mut var_760,
        wrong_var_4a0.view(),
        i_stack_520.view(),
    )
    .is_err());
}

#[test]
fn get_kfock_var4a0_line3283_daxpy_update_uses_i_stack_580_scale() {
    let var_4a0 = array![[0.25, -1.25], [2.0, 0.5], [-0.75, 1.5]];
    let mut i_stack_628 = array![[1.0, -0.5], [0.25, 2.5], [-3.0, 0.75]];
    let i_stack_580 = array![-1.2, 0.75];

    let mut expected = i_stack_628.clone();
    gxtb_source_field_scaled_column_daxpy(&mut expected, var_4a0.view(), i_stack_580.view(), 0.5)
        .unwrap();

    gxtb_get_kfock_apply_var4a0_line3283_daxpy_update(
        &mut i_stack_628,
        var_4a0.view(),
        i_stack_580.view(),
    )
    .unwrap();

    for ((row, col), &value) in i_stack_628.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock line 3283 var_4a0 DAXPY ({row},{col})"),
        );
    }

    let wrong_scales = array![1.0, 2.0, 3.0];
    assert!(gxtb_get_kfock_apply_var4a0_line3283_daxpy_update(
        &mut i_stack_628,
        var_4a0.view(),
        wrong_scales.view(),
    )
    .is_err());
}

#[test]
fn source_field_dgemm_matches_ref_tblite_wrap_dgemm_contract() {
    let amat = array![[1.0, -2.0, 0.5], [0.25, 3.0, -4.0]];
    let bmat = array![[0.5, 4.0], [-1.5, -2.0], [0.125, 0.75]];
    let cmat = array![[0.1, -0.2], [0.3, 0.4]];

    let actual = gxtb_source_field_dgemm(
        amat.view(),
        bmat.view(),
        cmat.view(),
        GxtbSourceFieldTranspose::None,
        GxtbSourceFieldTranspose::None,
        0.5,
        -2.0,
    )
    .unwrap();

    let expected = amat.dot(&bmat) * 0.5 + cmat.clone() * -2.0;
    for ((row, col), &value) in actual.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            1.0e-15,
            &format!("source-field dgemm no-transpose ({row},{col})"),
        );
    }

    let transposed = gxtb_source_field_dgemm(
        amat.t(),
        bmat.t(),
        cmat.t(),
        GxtbSourceFieldTranspose::Transpose,
        GxtbSourceFieldTranspose::Transpose,
        -0.25,
        0.75,
    )
    .unwrap();
    let expected_transposed = amat.dot(&bmat) * -0.25 + cmat.t().to_owned() * 0.75;
    for ((row, col), &value) in transposed.indexed_iter() {
        assert_close(
            value,
            expected_transposed[[row, col]],
            1.0e-15,
            &format!("source-field dgemm transpose ({row},{col})"),
        );
    }
}

#[test]
fn source_field_dsymm_matches_x64_wrap_dsymm_left_upper_contract() {
    let amat = array![[1.0, 0.25, -0.5], [99.0, 2.0, 0.75], [88.0, 77.0, -1.5]];
    let bmat = array![[0.5, -1.0], [1.5, 0.25], [-0.75, 2.0]];
    let cmat = array![[0.1, -0.2], [0.3, 0.4], [-0.5, 0.6]];

    let actual = gxtb_source_field_dsymm(
        amat.view(),
        bmat.view(),
        cmat.view(),
        GxtbSourceFieldSymmSide::Left,
        GxtbSourceFieldTriangle::Upper,
        0.75,
        -0.5,
    )
    .unwrap();

    let symmetric = array![[1.0, 0.25, -0.5], [0.25, 2.0, 0.75], [-0.5, 0.75, -1.5]];
    let expected = symmetric.dot(&bmat) * 0.75 + cmat.clone() * -0.5;
    for ((row, col), &value) in actual.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            1.0e-15,
            &format!("x64 wrap_dsymm left/upper source field ({row},{col})"),
        );
    }
}

#[test]
fn source_field_dsymm_matches_x64_wrap_dsymm_right_lower_contract() {
    let amat = array![[1.0, 99.0, 88.0], [0.25, 2.0, 77.0], [-0.5, 0.75, -1.5]];
    let bmat = array![[0.5, 1.5, -0.75], [-1.0, 0.25, 2.0]];
    let cmat = array![[0.1, -0.2, 0.3], [0.4, -0.5, 0.6]];

    let actual = gxtb_source_field_dsymm(
        amat.view(),
        bmat.view(),
        cmat.view(),
        GxtbSourceFieldSymmSide::Right,
        GxtbSourceFieldTriangle::Lower,
        -0.25,
        0.5,
    )
    .unwrap();

    let symmetric = array![[1.0, 0.25, -0.5], [0.25, 2.0, 0.75], [-0.5, 0.75, -1.5]];
    let expected = bmat.dot(&symmetric) * -0.25 + cmat.clone() * 0.5;
    for ((row, col), &value) in actual.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            1.0e-15,
            &format!("x64 wrap_dsymm right/lower source field ({row},{col})"),
        );
    }
}

#[test]
fn get_kfock_var4a0_line1468_dsymm_update_uses_default_alpha_beta() {
    let var_4a0 = array![[1.5, -0.25, 0.5], [99.0, 0.75, -1.25], [88.0, 77.0, 2.0]];
    let var_c80 = array![[0.4, -1.2], [1.1, 0.6], [-0.3, 2.5]];
    let var_760_scratch = Array2::<Real>::from_elem((3, 2), -99.0);

    let actual = gxtb_get_kfock_apply_var4a0_line1468_dsymm_update(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
    )
    .unwrap();

    let expected = gxtb_source_field_dsymm(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
        GxtbSourceFieldSymmSide::Left,
        GxtbSourceFieldTriangle::Upper,
        1.0,
        0.0,
    )
    .unwrap();
    for ((row, col), &value) in actual.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock line 1468 var_4a0 DSYMM ({row},{col})"),
        );
    }

    let wrong_var_c80 = array![[1.0, 2.0]];
    assert!(gxtb_get_kfock_apply_var4a0_line1468_dsymm_update(
        var_4a0.view(),
        wrong_var_c80.view(),
        var_760_scratch.view(),
    )
    .is_err());
}

#[test]
fn get_kfock_line2524_dgemm_keeps_explicit_zero_alpha_update() {
    let var_760 = array![[1.0, -2.0, 0.5], [0.25, 3.0, -4.0]];
    let var_4a0 = array![[0.5, 4.0], [-1.5, -2.0], [0.125, 0.75]];
    let i_stack_c20 = array![[9.0, -8.0], [7.0, 6.0]];

    let actual = gxtb_get_kfock_apply_line2524_zero_dgemm_update(
        var_760.view(),
        var_4a0.view(),
        i_stack_c20.view(),
    )
    .unwrap();

    let expected = gxtb_source_field_dgemm(
        var_760.view(),
        var_4a0.view(),
        i_stack_c20.view(),
        GxtbSourceFieldTranspose::None,
        GxtbSourceFieldTranspose::None,
        0.0,
        0.0,
    )
    .unwrap();
    for ((row, col), &value) in actual.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            0.0,
            &format!("x64 get_kfock line 2524 explicit-zero DGEMM ({row},{col})"),
        );
    }
    assert!(
        actual.iter().all(|value| *value == 0.0),
        "line 2524 explicit alpha=0 and absent beta=0 produce a zero source field"
    );

    let wrong_rhs = array![[1.0, 2.0]];
    assert!(gxtb_get_kfock_apply_line2524_zero_dgemm_update(
        var_760.view(),
        wrong_rhs.view(),
        i_stack_c20.view(),
    )
    .is_err());
}

#[test]
fn get_kfock_recovered_dsymm_dgemm_segment_applies_line_3220_3244_defaults() {
    let symmetric_upper = array![[2.0, 0.5, -0.25], [99.0, 1.5, 0.75], [88.0, 77.0, 0.8]];
    let i_stack_920 = array![[0.5, -1.0], [1.5, 0.25], [-0.75, 2.0]];
    let var_760_scratch = array![[9.0, 8.0], [7.0, 6.0], [5.0, 4.0]];
    let dgemm_rhs = array![[0.2, -1.0, 0.4], [1.1, 0.3, -0.2]];
    let i_stack_980_scratch = array![[3.0, 4.0, 5.0], [6.0, 7.0, 8.0], [9.0, 10.0, 11.0]];

    let actual = gxtb_get_kfock_apply_recovered_dsymm_dgemm_segment(
        symmetric_upper.view(),
        i_stack_920.view(),
        var_760_scratch.view(),
        dgemm_rhs.view(),
        i_stack_980_scratch.view(),
    )
    .unwrap();

    let symmetric = array![[2.0, 0.5, -0.25], [0.5, 1.5, 0.75], [-0.25, 0.75, 0.8]];
    let expected_var_760 = symmetric.dot(&i_stack_920);
    let expected_i_stack_980 = expected_var_760.dot(&dgemm_rhs);

    for ((row, col), &value) in actual.var_760_after_line_3220.indexed_iter() {
        assert_close(
            value,
            expected_var_760[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock line 3220 DSYMM var_760({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.i_stack_980_after_line_3244.indexed_iter() {
        assert_close(
            value,
            expected_i_stack_980[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock line 3244 DGEMM iStack_980({row},{col})"),
        );
    }
}

#[test]
fn get_kfock_var4a0_dsymm_dgemm_segment_uses_same_recovered_descriptor() {
    let var_4a0 = array![[1.5, -0.25, 0.5], [99.0, 0.75, -1.25], [88.0, 77.0, 2.0]];
    let i_stack_920 = array![[0.4, -1.2, 0.8], [1.1, 0.6, -0.4], [-0.3, 2.5, 1.7]];
    let var_760_scratch = Array2::<Real>::from_elem((3, 3), -99.0);
    let i_stack_980_scratch = Array2::<Real>::from_elem((3, 3), 77.0);

    let actual = gxtb_get_kfock_apply_var4a0_dsymm_dgemm_segment(
        var_4a0.view(),
        i_stack_920.view(),
        var_760_scratch.view(),
        i_stack_980_scratch.view(),
    )
    .unwrap();

    let symmetric_var_4a0 = array![[1.5, -0.25, 0.5], [-0.25, 0.75, -1.25], [0.5, -1.25, 2.0]];
    let expected_var_760 = symmetric_var_4a0.dot(&i_stack_920);
    let expected_i_stack_980 = expected_var_760.dot(&var_4a0);

    for ((row, col), &value) in actual.var_760_after_line_3220.indexed_iter() {
        assert_close(
            value,
            expected_var_760[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock var_4a0 line 3220 DSYMM ({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.i_stack_980_after_line_3244.indexed_iter() {
        assert_close(
            value,
            expected_i_stack_980[[row, col]],
            1.0e-12,
            &format!("x64 get_kfock var_4a0 line 3244 DGEMM ({row},{col})"),
        );
    }

    let wrong_i_stack_920 = array![[1.0, 2.0]];
    assert!(gxtb_get_kfock_apply_var4a0_dsymm_dgemm_segment(
        var_4a0.view(),
        wrong_i_stack_920.view(),
        var_760_scratch.view(),
        i_stack_980_scratch.view(),
    )
    .is_err());
}

#[test]
fn get_kfock_recovered_quarter_scatter_add_matches_line_3283_scalar_fma() {
    let mut target = array![10.0, -2.0, 0.5, 4.0];
    let i_stack_5e0 = array![8.0, -4.0, 0.25];
    let target_indices = [2usize, 0, 3];

    gxtb_get_kfock_apply_recovered_quarter_scatter_add(
        target.view_mut(),
        i_stack_5e0.view(),
        &target_indices,
    )
    .unwrap();

    let expected = array![9.0, -2.0, 2.5, 4.0625];
    for (index, (&value, &expected_value)) in target.iter().zip(expected.iter()).enumerate() {
        assert_close(
            value,
            expected_value,
            1.0e-15,
            &format!("x64 get_kfock line 3283 quarter scatter add target({index})"),
        );
    }
}

#[test]
fn get_kfock_line3283_var4a0_daxpy_and_scatter_preserves_recovered_order() {
    let var_4a0 = array![[0.5, -1.0], [2.0, 0.25], [-0.75, 1.5]];
    let i_stack_580 = array![1.2, -0.4];
    let mut i_stack_628 = array![[1.0, -2.0], [0.5, 3.0], [-1.5, 0.75]];
    let i_stack_5e0 = array![8.0, -2.0, 0.5];
    let target_indices = [5usize, 1, 7];
    let mut scatter_target = array![0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0];

    let mut expected_i_stack_628 = i_stack_628.clone();
    let mut expected_scatter = scatter_target.clone();
    gxtb_get_kfock_apply_var4a0_line3283_daxpy_update(
        &mut expected_i_stack_628,
        var_4a0.view(),
        i_stack_580.view(),
    )
    .unwrap();
    gxtb_get_kfock_apply_recovered_quarter_scatter_add(
        expected_scatter.view_mut(),
        i_stack_5e0.view(),
        &target_indices,
    )
    .unwrap();

    gxtb_get_kfock_apply_var4a0_line3283_daxpy_and_scatter(
        &mut i_stack_628,
        var_4a0.view(),
        i_stack_580.view(),
        scatter_target.view_mut(),
        i_stack_5e0.view(),
        &target_indices,
    )
    .unwrap();

    for ((row, col), &value) in i_stack_628.indexed_iter() {
        assert_close(
            value,
            expected_i_stack_628[[row, col]],
            1.0e-15,
            &format!("line 3283 composed DAXPY iStack_628({row},{col})"),
        );
    }
    for (index, (&value, &expected)) in scatter_target
        .iter()
        .zip(expected_scatter.iter())
        .enumerate()
    {
        assert_close(
            value,
            expected,
            1.0e-15,
            &format!("line 3283 composed scalar scatter target({index})"),
        );
    }

    let wrong_indices = [0usize, 1];
    assert!(gxtb_get_kfock_apply_var4a0_line3283_daxpy_and_scatter(
        &mut i_stack_628,
        var_4a0.view(),
        i_stack_580.view(),
        scatter_target.view_mut(),
        i_stack_5e0.view(),
        &wrong_indices,
    )
    .is_err());
}

#[test]
fn get_kfock_cluster3_post_hadamard_var4a0_sequence_preserves_recovered_order() {
    let var_4a0 = array![[1.2, -0.3, 0.5], [99.0, 0.7, -1.1], [88.0, 77.0, 1.6]];
    let var_760 = array![[0.1, -0.2, 0.3], [0.4, 0.5, -0.6], [0.7, -0.8, 0.9]];
    let i_stack_920 = array![[0.2, -0.4, 0.6], [0.8, 1.0, -1.2], [-1.4, 1.6, 1.8]];
    let i_stack_520 = array![0.5, -1.0, 0.25];
    let i_stack_580 = array![1.5, -0.5, 0.75];
    let i_stack_5e0 = array![2.0, -4.0, 6.0];
    let i_stack_980_scratch = Array2::<Real>::from_elem((3, 3), -8.0);
    let i_stack_628_scratch = Array2::<Real>::from_elem((3, 3), 3.0);
    let scatter_target = array![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    let target_indices = [4usize, 1, 5];

    let actual = gxtb_get_kfock_apply_cluster3_post_hadamard_var4a0_sequence(
        var_760.view(),
        var_4a0.view(),
        i_stack_920.view(),
        i_stack_520.view(),
        i_stack_580.view(),
        i_stack_5e0.view(),
        i_stack_980_scratch.view(),
        i_stack_628_scratch.view(),
        scatter_target.view(),
        &target_indices,
    )
    .unwrap();

    let mut expected_line3211 = var_760.clone();
    gxtb_get_kfock_apply_var4a0_line3211_daxpy_update(
        &mut expected_line3211,
        var_4a0.view(),
        i_stack_520.view(),
    )
    .unwrap();
    let expected_segment = gxtb_get_kfock_apply_var4a0_dsymm_dgemm_segment(
        var_4a0.view(),
        i_stack_920.view(),
        expected_line3211.view(),
        i_stack_980_scratch.view(),
    )
    .unwrap();
    let mut expected_i_stack_628 = i_stack_628_scratch.clone();
    let mut expected_scatter = scatter_target.clone();
    gxtb_get_kfock_apply_var4a0_line3283_daxpy_and_scatter(
        &mut expected_i_stack_628,
        var_4a0.view(),
        i_stack_580.view(),
        expected_scatter.view_mut(),
        i_stack_5e0.view(),
        &target_indices,
    )
    .unwrap();

    for ((row, col), &value) in actual.var_760_after_line_3211.indexed_iter() {
        assert_close(
            value,
            expected_line3211[[row, col]],
            1.0e-15,
            &format!("post-cluster3 line 3211 var_760({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.var_760_after_line_3220.indexed_iter() {
        assert_close(
            value,
            expected_segment.var_760_after_line_3220[[row, col]],
            1.0e-15,
            &format!("post-cluster3 line 3220 var_760({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.i_stack_980_after_line_3244.indexed_iter() {
        assert_close(
            value,
            expected_segment.i_stack_980_after_line_3244[[row, col]],
            1.0e-12,
            &format!("post-cluster3 line 3244 iStack_980({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.i_stack_628_after_line_3283.indexed_iter() {
        assert_close(
            value,
            expected_i_stack_628[[row, col]],
            1.0e-15,
            &format!("post-cluster3 line 3283 iStack_628({row},{col})"),
        );
    }
    for (index, (&value, &expected)) in actual
        .scatter_target_after_line_3297
        .iter()
        .zip(expected_scatter.iter())
        .enumerate()
    {
        assert_close(
            value,
            expected,
            1.0e-15,
            &format!("post-cluster3 line 3297 scatter target({index})"),
        );
    }

    let wrong_indices = [1usize, 2];
    assert!(gxtb_get_kfock_apply_cluster3_post_hadamard_var4a0_sequence(
        var_760.view(),
        var_4a0.view(),
        i_stack_920.view(),
        i_stack_520.view(),
        i_stack_580.view(),
        i_stack_5e0.view(),
        i_stack_980_scratch.view(),
        i_stack_628_scratch.view(),
        scatter_target.view(),
        &wrong_indices,
    )
    .is_err());
}

#[test]
fn onsite_ri_tensor_hadamard_add_applies_decompiled_rank4_layout() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        (10 * row + col) as Real + 0.25
    });
    let mut target = Array2::zeros((basis.nao, basis.nao));
    let mut tensor = Array4::zeros((2, 2, structure.natoms, structure.natoms));

    for atom_a in 0..structure.natoms {
        for local_a in 0..basis.nsh_at[atom_a] {
            for atom_b in 0..structure.natoms {
                for local_b in 0..basis.nsh_at[atom_b] {
                    tensor[[local_b, local_a, atom_b, atom_a]] = 1.0
                        + (1000 * atom_b) as Real
                        + (100 * atom_a) as Real
                        + (10 * local_b) as Real
                        + local_a as Real;
                }
            }
        }
    }

    gxtb_onsite_ri_tensor_hadamard_add(&mut target, source.view(), &basis, tensor.view(), 0.5)
        .unwrap();

    let scale = |atom_b: usize, local_b: usize, atom_a: usize, local_a: usize| {
        0.5 * tensor[[local_b, local_a, atom_b, atom_a]]
    };

    assert_close(
        target[[0, 0]],
        scale(0, 0, 0, 0) * source[[0, 0]],
        1.0e-15,
        "onsite-RI tensor O(s row), O(s col)",
    );
    assert_close(
        target[[1, 0]],
        scale(0, 1, 0, 0) * source[[1, 0]],
        1.0e-14,
        "onsite-RI tensor O(p row), O(s col)",
    );
    assert_close(
        target[[4, 1]],
        scale(1, 0, 0, 1) * source[[4, 1]],
        1.0e-12,
        "onsite-RI tensor H1(s row), O(p col)",
    );
    assert_close(
        target[[1, 4]],
        scale(0, 1, 1, 0) * source[[1, 4]],
        1.0e-12,
        "onsite-RI tensor O(p row), H1(s col)",
    );
    assert_close(
        target[[5, 4]],
        scale(2, 0, 1, 0) * source[[5, 4]],
        1.0e-12,
        "onsite-RI tensor H2(s row), H1(s col)",
    );
}

#[test]
fn get_kfock_line_3297_scatter_indices_follow_recovered_descriptor_formula() {
    let input = GxtbKfockLine3297ScatterIndexInput {
        target_len: 48,
        slot_count: 3,
        outer_index: 5,
        outer_lower_bound: 2,
        outer_stride: 10,
        column_lower_bound: 1,
        column_stride: 4,
        diagonal_lower_bound: 0,
    };

    let indices = gxtb_get_kfock_line_3297_scatter_indices(input).unwrap();
    assert_eq!(
        indices,
        vec![31, 36, 41],
        "x64 lines 3286-3297 use outer_stride*(outer-lower) + column_stride*((slot+1)-lower) + 1 + (slot-diagonal_lower)"
    );

    let mut target = Array2::from_shape_fn((6, 8), |(row, col)| (row * 8 + col) as Real);
    let i_stack_5e0 = array![8.0, -4.0, 0.25];
    gxtb_get_kfock_apply_recovered_quarter_scatter_add(
        target.as_slice_mut().expect("contiguous fixture").into(),
        i_stack_5e0.view(),
        &indices,
    )
    .unwrap();

    assert_close(
        target[[3, 7]],
        31.0 + 0.25 * 8.0,
        0.0,
        "line 3297 descriptor scatter slot 0",
    );
    assert_close(
        target[[4, 4]],
        36.0 + 0.25 * -4.0,
        0.0,
        "line 3297 descriptor scatter slot 1",
    );
    assert_close(
        target[[5, 1]],
        41.0 + 0.25 * 0.25,
        0.0,
        "line 3297 descriptor scatter slot 2",
    );
}

#[test]
fn get_kfock_hadamard_cluster_wrapper_follows_decompiled_helper_sets() {
    assert_eq!(
        GxtbKfockHadamardClusterKind::Cluster1.helper_order(),
        &[
            GxtbKfockHadamardOp::Shell,
            GxtbKfockHadamardOp::Atom,
            GxtbKfockHadamardOp::OnsiteFx,
            GxtbKfockHadamardOp::OnsiteRi,
        ],
        "x64 get_kfock lines 2648-2682 helper order"
    );
    assert_eq!(
        GxtbKfockHadamardClusterKind::Cluster2.helper_order(),
        &[
            GxtbKfockHadamardOp::OnsiteFx,
            GxtbKfockHadamardOp::OnsiteRi,
            GxtbKfockHadamardOp::Shell,
        ],
        "x64 get_kfock lines 2882-2932 helper order"
    );
    assert_eq!(
        GxtbKfockHadamardClusterKind::Cluster3.helper_order(),
        &[
            GxtbKfockHadamardOp::Shell,
            GxtbKfockHadamardOp::OnsiteFx,
            GxtbKfockHadamardOp::OnsiteRi,
        ],
        "x64 get_kfock lines 3120-3175 helper order"
    );

    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let shell_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.25 + (7 * row + col) as Real
    });
    let atom_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.5 + (3 * row + 2 * col) as Real
    });
    let fx_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.75 + (row + 5 * col) as Real
    });
    let ri_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        1.25 + (11 * row + 13 * col) as Real
    });
    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.1 + (10 * row_shell + col_shell) as Real
    });
    let atom_scale = Array2::from_shape_fn(
        (structure.natoms, structure.natoms),
        |(row_atom, col_atom)| -0.2 + (10 * row_atom + col_atom) as Real,
    );
    let mut fx_tensor = Array4::zeros((2, 2, structure.natoms, structure.natoms));
    let mut ri_tensor = Array4::zeros((2, 2, structure.natoms, structure.natoms));
    for atom_a in 0..structure.natoms {
        for local_a in 0..basis.nsh_at[atom_a] {
            for atom_b in 0..structure.natoms {
                for local_b in 0..basis.nsh_at[atom_b] {
                    fx_tensor[[local_b, local_a, atom_b, atom_a]] = 0.4
                        + (1000 * atom_b) as Real
                        + (100 * atom_a) as Real
                        + (10 * local_b) as Real
                        + local_a as Real;
                    ri_tensor[[local_b, local_a, atom_b, atom_a]] = -0.7
                        + (2000 * atom_b) as Real
                        + (200 * atom_a) as Real
                        + (20 * local_b) as Real
                        + local_a as Real;
                }
            }
        }
    }

    let cluster = GxtbKfockHadamardCluster {
        kind: GxtbKfockHadamardClusterKind::Cluster1,
        shell: Some(GxtbKfockShellHadamardTerm {
            source: shell_source.view(),
            scale: shell_scale.view(),
            prefactor: -0.125,
        }),
        atom: Some(GxtbKfockAtomHadamardTerm {
            source: atom_source.view(),
            scale: atom_scale.view(),
            prefactor: 0.25,
        }),
        onsite_fx: Some(GxtbKfockTensorHadamardTerm {
            source: fx_source.view(),
            tensor: fx_tensor.view(),
            prefactor: -0.5,
        }),
        onsite_ri: Some(GxtbKfockTensorHadamardTerm {
            source: ri_source.view(),
            tensor: ri_tensor.view(),
            prefactor: 0.75,
        }),
    };

    let mut actual = Array2::zeros((basis.nao, basis.nao));
    gxtb_get_kfock_hadamard_cluster_add(&mut actual, &basis, &cluster).unwrap();

    let mut expected = Array2::zeros((basis.nao, basis.nao));
    gxtb_shell_hadamard_add(
        &mut expected,
        shell_source.view(),
        &basis,
        shell_scale.view(),
        -0.125,
    )
    .unwrap();
    gxtb_atom_hadamard_add(
        &mut expected,
        atom_source.view(),
        &basis,
        atom_scale.view(),
        0.25,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        fx_source.view(),
        &basis,
        fx_tensor.view(),
        -0.5,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        ri_source.view(),
        &basis,
        ri_tensor.view(),
        0.75,
    )
    .unwrap();

    for ((row, col), &value) in actual.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            1.0e-10,
            &format!("decompiled get_kfock cluster-1 AO F({row},{col})"),
        );
    }

    let invalid_cluster2 = GxtbKfockHadamardCluster {
        kind: GxtbKfockHadamardClusterKind::Cluster2,
        shell: cluster.shell,
        atom: cluster.atom,
        onsite_fx: cluster.onsite_fx,
        onsite_ri: cluster.onsite_ri,
    };
    let mut target = Array2::zeros((basis.nao, basis.nao));
    assert!(
        gxtb_get_kfock_hadamard_cluster_add(&mut target, &basis, &invalid_cluster2).is_err(),
        "cluster 2 must reject an atom Hadamard term because the x64 slice has no atom helper there"
    );
}

#[test]
fn get_kfock_hadamard_cluster_builder_uses_recovered_descriptor_sources() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let var_760 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        1.0 + (row * 10 + col) as Real
    });
    let i_stack_bc0 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -2.0 + (row * 11 + col) as Real
    });
    let i_stack_b60 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        3.0 + (row * 13 + col) as Real
    });
    let i_stack_b00 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -4.0 + (row * 17 + col) as Real
    });
    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.2 + (row_shell * 5 + col_shell) as Real
    });
    let atom_scale = Array2::from_shape_fn(
        (structure.natoms, structure.natoms),
        |(row_atom, col_atom)| 0.3 + (row_atom * 7 + col_atom) as Real,
    );
    let mut fx_tensor = Array4::zeros((2, 2, structure.natoms, structure.natoms));
    let mut ri_tensor = Array4::zeros((2, 2, structure.natoms, structure.natoms));
    for atom_a in 0..structure.natoms {
        for local_a in 0..basis.nsh_at[atom_a] {
            for atom_b in 0..structure.natoms {
                for local_b in 0..basis.nsh_at[atom_b] {
                    fx_tensor[[local_b, local_a, atom_b, atom_a]] = 0.4
                        + (100 * atom_b) as Real
                        + (10 * atom_a) as Real
                        + local_b as Real
                        + 0.1 * local_a as Real;
                    ri_tensor[[local_b, local_a, atom_b, atom_a]] = -0.6
                        + (200 * atom_b) as Real
                        + (20 * atom_a) as Real
                        + local_b as Real
                        + 0.2 * local_a as Real;
                }
            }
        }
    }

    let mut sources = GxtbKfockHadamardDescriptorSources::default();
    sources.var_760 = Some(var_760.view());
    sources.i_stack_bc0 = Some(i_stack_bc0.view());
    sources.i_stack_b60 = Some(i_stack_b60.view());
    sources.i_stack_b00 = Some(i_stack_b00.view());

    let scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: 0.125,
        atom_prefactor: -0.25,
        onsite_fx_prefactor: 0.5,
        onsite_ri_prefactor: -0.75,
    };
    let cluster = gxtb_get_kfock_hadamard_cluster_from_recovered_descriptors(
        GxtbKfockHadamardClusterKind::Cluster2,
        &sources,
        &scales,
    )
    .unwrap();

    assert!(cluster.atom.is_none());
    assert_close(
        cluster.onsite_fx.as_ref().unwrap().source[[0, 0]],
        i_stack_bc0[[0, 0]],
        0.0,
        "cluster 2 onsite-FX source is iStack_bc0",
    );
    assert_close(
        cluster.onsite_ri.as_ref().unwrap().source[[0, 1]],
        i_stack_b60[[0, 1]],
        0.0,
        "cluster 2 onsite-RI source is iStack_b60",
    );
    assert_close(
        cluster.shell.as_ref().unwrap().source[[1, 0]],
        i_stack_b00[[1, 0]],
        0.0,
        "cluster 2 shell source is iStack_b00",
    );

    let mut actual = Array2::zeros((basis.nao, basis.nao));
    gxtb_get_kfock_hadamard_cluster_add(&mut actual, &basis, &cluster).unwrap();

    let mut expected = Array2::zeros((basis.nao, basis.nao));
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        i_stack_bc0.view(),
        &basis,
        fx_tensor.view(),
        0.5,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        i_stack_b60.view(),
        &basis,
        ri_tensor.view(),
        -0.75,
    )
    .unwrap();
    gxtb_shell_hadamard_add(
        &mut expected,
        i_stack_b00.view(),
        &basis,
        shell_scale.view(),
        0.125,
    )
    .unwrap();

    for ((row, col), &value) in actual.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            1.0e-10,
            &format!("descriptor-built cluster 2 AO F({row},{col})"),
        );
    }

    let mut direct = Array2::zeros((basis.nao, basis.nao));
    gxtb_get_kfock_hadamard_cluster_add_from_recovered_descriptors(
        &mut direct,
        &basis,
        GxtbKfockHadamardClusterKind::Cluster2,
        &sources,
        &scales,
    )
    .unwrap();
    for ((row, col), &value) in direct.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            1.0e-10,
            &format!("descriptor-applied cluster 2 AO F({row},{col})"),
        );
    }
}

#[test]
fn get_kfock_hadamard_cluster_contract_records_recovered_sources_and_slots() {
    let cluster1 = GxtbKfockHadamardClusterKind::Cluster1.recovered_call_contract();
    assert_eq!(cluster1.len(), 4);
    assert_eq!(
        cluster1
            .iter()
            .map(|call| call.evidence_line)
            .collect::<Vec<_>>(),
        vec![2648, 2662, 2672, 2682],
        "x64 lines 2648-2682 cluster-1 helper calls"
    );
    assert_eq!(cluster1[0].op, GxtbKfockHadamardOp::Shell);
    assert_eq!(
        cluster1[0].source,
        Some(GxtbKfockRecoveredDescriptor::Var760)
    );
    assert_eq!(
        cluster1[0].target,
        Some(GxtbKfockRecoveredDescriptor::IStack920)
    );
    assert_eq!(
        cluster1[0].object_slot,
        Some(GxtbKfockRecoveredObjectSlot::ShellExtent0x4c)
    );
    assert_eq!(cluster1[0].object_expression, Some("iVar47 + 0x4c"));

    assert_eq!(cluster1[1].op, GxtbKfockHadamardOp::Atom);
    assert_eq!(
        cluster1[1].source,
        Some(GxtbKfockRecoveredDescriptor::Var760)
    );
    assert_eq!(
        cluster1[1].object_slot,
        Some(GxtbKfockRecoveredObjectSlot::AtomBocorr0x350)
    );
    assert_eq!(cluster1[1].literal_selectors, &["obj.__NLITPACK_2.0.3.a"]);
    assert_eq!(cluster1[1].object_expression, Some("iVar43 + 0x350"));

    assert_eq!(cluster1[2].op, GxtbKfockHadamardOp::OnsiteFx);
    assert_eq!(
        cluster1[2].object_slot,
        Some(GxtbKfockRecoveredObjectSlot::OnsiteFx0x1a0)
    );
    assert_eq!(
        cluster1[2].literal_selectors,
        &["obj.__NLITPACK_0.0.3.a", "obj.__NLITPACK_3.0.3.a"]
    );
    assert_eq!(cluster1[2].object_expression, Some("iVar43 + 0x1a0"));

    assert_eq!(cluster1[3].op, GxtbKfockHadamardOp::OnsiteRi);
    assert_eq!(
        cluster1[3].object_slot,
        Some(GxtbKfockRecoveredObjectSlot::OnsiteRi0x290)
    );
    assert_eq!(cluster1[3].literal_selectors, &["obj.__NLITPACK_4.0.3.a"]);
    assert_eq!(cluster1[3].object_expression, Some("iVar43 + 0x290"));

    let cluster2 = GxtbKfockHadamardClusterKind::Cluster2.recovered_call_contract();
    assert_eq!(
        cluster2
            .iter()
            .map(|call| call.evidence_line)
            .collect::<Vec<_>>(),
        vec![2882, 2911, 2932],
        "x64 lines 2882-2932 cluster-2 helper calls"
    );
    assert_eq!(
        cluster2.iter().map(|call| call.source).collect::<Vec<_>>(),
        vec![
            Some(GxtbKfockRecoveredDescriptor::IStackBc0),
            Some(GxtbKfockRecoveredDescriptor::IStackB60),
            Some(GxtbKfockRecoveredDescriptor::IStackB00),
        ],
        "x64 lines 2882-2932 source descriptors"
    );
    assert_eq!(
        cluster2
            .iter()
            .map(|call| call.object_expression)
            .collect::<Vec<_>>(),
        vec![
            Some("iStack_d0 + 0x1a0"),
            Some("iVar55 + 0x290"),
            Some("iVar23 + 0x4c"),
        ],
        "x64 cluster-2 helper object expressions"
    );

    let cluster3 = GxtbKfockHadamardClusterKind::Cluster3.recovered_call_contract();
    assert_eq!(
        cluster3
            .iter()
            .map(|call| call.evidence_line)
            .collect::<Vec<_>>(),
        vec![3120, 3148, 3175],
        "x64 lines 3120-3175 cluster-3 helper calls"
    );
    assert_eq!(
        cluster3.iter().map(|call| call.source).collect::<Vec<_>>(),
        vec![
            Some(GxtbKfockRecoveredDescriptor::IStackAa0),
            Some(GxtbKfockRecoveredDescriptor::IStackA40),
            Some(GxtbKfockRecoveredDescriptor::IStack9e0),
        ],
        "x64 lines 3120-3175 source descriptors"
    );
    assert_eq!(
        cluster3
            .iter()
            .map(|call| call.object_expression)
            .collect::<Vec<_>>(),
        vec![
            Some("iVar53 + 0x4c"),
            Some("iStack_3c0 + 0x1a0"),
            Some("iVar28"),
        ],
        "x64 cluster-3 helper object expressions"
    );
}

#[test]
fn get_kfock_hadamard_literal_prefactors_match_x64_nlitpack_values() {
    let literals = gxtb_get_kfock_hadamard_recovered_literal_prefactors();

    assert_close(
        literals.cluster1.shell_prefactor,
        1.0,
        0.0,
        "cluster1 shell __NLITPACK_1.0.3.a",
    );
    assert_close(
        literals.cluster1.atom_prefactor.unwrap(),
        -4.0,
        0.0,
        "cluster1 atom __NLITPACK_2.0.3.a",
    );
    assert_close(
        literals.cluster1.onsite_fx_prefactor,
        0.5,
        0.0,
        "cluster1 onsite-FX __NLITPACK_0.0.3.a",
    );
    assert_close(
        literals.cluster1.onsite_ri_prefactor,
        -2.0,
        0.0,
        "cluster1 onsite-RI __NLITPACK_4.0.3.a",
    );
    assert_eq!(
        literals.cluster1.onsite_fx_aux_selector,
        Some(-1),
        "cluster1 onsite-FX __NLITPACK_3.0.3.a is an i32 selector, not a Real prefactor"
    );

    for (label, cluster) in [
        ("cluster2", literals.cluster2),
        ("cluster3", literals.cluster3),
    ] {
        assert_close(
            cluster.shell_prefactor,
            1.0,
            0.0,
            &format!("{label} shell __NLITPACK_1.0.3.a"),
        );
        assert_eq!(
            cluster.atom_prefactor, None,
            "{label} has no atom Hadamard helper in the recovered x64 contract"
        );
        assert_close(
            cluster.onsite_fx_prefactor,
            0.5,
            0.0,
            &format!("{label} onsite-FX __NLITPACK_0.0.3.a"),
        );
        assert_close(
            cluster.onsite_ri_prefactor,
            -2.0,
            0.0,
            &format!("{label} onsite-RI __NLITPACK_4.0.3.a"),
        );
        assert_eq!(
            cluster.onsite_fx_aux_selector, None,
            "{label} has no recovered nonzero onsite-FX auxiliary selector"
        );
    }
}

#[test]
fn get_kfock_shell_hadamard_worker_contract_identifies_real_scale_arg4() {
    let contracts = gxtb_get_kfock_shell_hadamard_worker_argument_contracts();

    assert_eq!(contracts.cluster1.evidence_line, 2648);
    assert_eq!(contracts.cluster1.worker_symbol, "fcn.08031839");
    assert_eq!(
        contracts.cluster1.shell_extent_arg1, "iVar47 + 0x4c",
        "cluster1 visible arg1 is the shell loop extent descriptor"
    );
    assert_eq!(
        contracts.cluster1.shell_scale_arg4, "iStack_d0 + 0x140",
        "cluster1 real shell-pair scale is loaded from wrapper arg4"
    );
    assert_eq!(
        contracts.cluster1.source_arg5,
        GxtbKfockRecoveredDescriptor::Var760
    );
    assert_eq!(
        contracts.cluster1.target_hidden_arg,
        GxtbKfockRecoveredDescriptor::IStack920
    );
    assert_eq!(
        contracts.cluster1.prefactor_arg6_literal,
        "obj.__NLITPACK_1.0.3.a"
    );
    assert_eq!(contracts.cluster1.mode_hidden_arg, Some(0));

    assert_eq!(
        contracts.cluster2.shell_extent_arg1, "iVar23 + 0x4c",
        "cluster2 visible arg1 remains the extent descriptor"
    );
    assert_eq!(
        contracts.cluster2.shell_scale_arg4, "iVar55 + 0x140",
        "cluster2 real shell scale comes from the current secondary object"
    );
    assert_eq!(
        contracts.cluster3.shell_extent_arg1, "iVar53 + 0x4c",
        "cluster3 visible arg1 remains the extent descriptor"
    );
    assert_eq!(
        contracts.cluster3.shell_scale_arg4, "iStack_d0 + 0x140",
        "cluster3 real shell scale comes from current iStack_d0 slot 0x140"
    );

    let labels = gxtb_get_kfock_hadamard_recovered_scale_source_labels();
    assert_eq!(
        labels.cluster1.shell_scale,
        Some("iStack_d0 + 0x140"),
        "scale labels must name the real arg4 scale descriptor, not arg1 +0x4c"
    );
    assert_eq!(labels.cluster2.shell_scale, Some("iVar55 + 0x140"));
    assert_eq!(labels.cluster3.shell_scale, Some("iStack_d0 + 0x140"));
}

#[test]
fn get_kfock_shell_scale_arg4_view_follows_worker_stride_arithmetic() {
    let data = (0..64)
        .map(|index| -3.0 + index as Real * 0.25)
        .collect::<Vec<_>>();
    let view = gxtb_get_kfock_shell_scale_arg4_view(
        &data,
        GxtbKfockShellScaleArg4DescriptorInput {
            base_offset: 5,
            shells: 3,
            outer_stride: 7,
            inner_stride: 2,
        },
    )
    .unwrap();

    assert_eq!(view.dim(), (3, 3));
    for outer in 0..3 {
        for inner in 0..3 {
            let expected_index = 5 + outer * 7 + inner * 2;
            assert_close(
                view[[outer, inner]],
                data[expected_index],
                0.0,
                &format!("shell arg4 scale view ({outer},{inner})"),
            );
        }
    }

    let err = gxtb_get_kfock_shell_scale_arg4_view(
        &data,
        GxtbKfockShellScaleArg4DescriptorInput {
            base_offset: 60,
            shells: 3,
            outer_stride: 2,
            inner_stride: 2,
        },
    )
    .expect_err("out-of-bounds shell scale descriptor must reject");
    assert!(
        err.to_string().contains("shell scale arg4"),
        "error should identify shell scale arg4 descriptor: {err}"
    );
}

#[test]
fn get_kfock_hadamard_recovered_literals_build_cluster_scale_set() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let shell_scale_1 = Array2::from_elem((basis.nsh, basis.nsh), 0.11);
    let shell_scale_2 = Array2::from_elem((basis.nsh, basis.nsh), -0.17);
    let shell_scale_3 = Array2::from_elem((basis.nsh, basis.nsh), 0.23);
    let atom_scale_1 = Array2::from_elem((structure.natoms, structure.natoms), -0.29);
    let atom_scale_2 = Array2::from_elem((structure.natoms, structure.natoms), 0.31);
    let atom_scale_3 = Array2::from_elem((structure.natoms, structure.natoms), -0.37);
    let fx_tensor_1 = Array4::from_elem((2, 2, structure.natoms, structure.natoms), 0.41);
    let fx_tensor_2 = Array4::from_elem((2, 2, structure.natoms, structure.natoms), -0.43);
    let fx_tensor_3 = Array4::from_elem((2, 2, structure.natoms, structure.natoms), 0.47);
    let ri_tensor_1 = Array4::from_elem((2, 2, structure.natoms, structure.natoms), -0.53);
    let ri_tensor_2 = Array4::from_elem((2, 2, structure.natoms, structure.natoms), 0.59);
    let ri_tensor_3 = Array4::from_elem((2, 2, structure.natoms, structure.natoms), -0.61);

    let scales = GxtbKfockHadamardClusterScaleSet::from_recovered_literal_prefactors(
        GxtbKfockHadamardScaleViews {
            shell_scale: shell_scale_1.view(),
            atom_scale: atom_scale_1.view(),
            onsite_fx_tensor: fx_tensor_1.view(),
            onsite_ri_tensor: ri_tensor_1.view(),
        },
        GxtbKfockHadamardScaleViews {
            shell_scale: shell_scale_2.view(),
            atom_scale: atom_scale_2.view(),
            onsite_fx_tensor: fx_tensor_2.view(),
            onsite_ri_tensor: ri_tensor_2.view(),
        },
        GxtbKfockHadamardScaleViews {
            shell_scale: shell_scale_3.view(),
            atom_scale: atom_scale_3.view(),
            onsite_fx_tensor: fx_tensor_3.view(),
            onsite_ri_tensor: ri_tensor_3.view(),
        },
    );

    assert_close(
        scales.cluster1.shell_prefactor,
        1.0,
        0.0,
        "cluster1 shell prefactor",
    );
    assert_close(
        scales.cluster1.atom_prefactor,
        -4.0,
        0.0,
        "cluster1 atom prefactor",
    );
    assert_close(
        scales.cluster1.onsite_fx_prefactor,
        0.5,
        0.0,
        "cluster1 onsite-FX prefactor",
    );
    assert_close(
        scales.cluster1.onsite_ri_prefactor,
        -2.0,
        0.0,
        "cluster1 onsite-RI prefactor",
    );
    assert_close(
        scales.cluster2.atom_prefactor,
        0.0,
        0.0,
        "cluster2 inactive atom prefactor",
    );
    assert_close(
        scales.cluster3.atom_prefactor,
        0.0,
        0.0,
        "cluster3 inactive atom prefactor",
    );
    assert_close(
        scales.cluster2.shell_scale[[0, 0]],
        -0.17,
        0.0,
        "cluster2 shell scale view",
    );
    assert_close(
        scales.cluster3.onsite_ri_tensor[[0, 0, 0, 0]],
        -0.61,
        0.0,
        "cluster3 onsite-RI tensor view",
    );
}

#[test]
fn get_kfock_cluster1_scale_fields_from_tables_map_known_object_slots() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let fields = GxtbKfockCluster1ScaleFields::from_gxtb_tables(&structure, &basis).unwrap();
    let expected_bocorr = gxtb_bocorr_damping_matrix_from_tables(&structure).unwrap();
    let expected_fx = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let expected_ri = gxtb_fock_onsite_ri_scaling_tensor_from_tables(&basis).unwrap();

    assert_eq!(fields.atom_bocorr_0x350.dim(), expected_bocorr.dim());
    assert_eq!(fields.onsite_fx_0x1a0.dim(), expected_fx.dim());
    assert_eq!(fields.onsite_ri_0x290.dim(), expected_ri.dim());
    assert_close(
        fields.atom_bocorr_0x350[[0, 1]],
        expected_bocorr[[0, 1]],
        0.0,
        "cluster1 atom BO scale slot 0x350",
    );
    assert_close(
        fields.onsite_fx_0x1a0[[1, 0, 0, 0]],
        expected_fx[[1, 0, 0, 0]],
        0.0,
        "cluster1 onsite-FX tensor slot 0x1a0",
    );
    assert_close(
        fields.onsite_ri_0x290[[0, 0, 2, 1]],
        expected_ri[[0, 0, 2, 1]],
        0.0,
        "cluster1 onsite-RI tensor slot 0x290",
    );

    let shell_scale = Array2::from_elem((basis.nsh, basis.nsh), 0.07);
    let inputs = fields
        .cluster1_scale_inputs_from_recovered_literals(&basis, shell_scale.view())
        .unwrap();
    assert_close(
        inputs.shell_scale[[0, 0]],
        0.07,
        0.0,
        "explicit unresolved cluster1 shell scale arg4 slot 0x140",
    );
    assert_close(
        inputs.atom_prefactor,
        -4.0,
        0.0,
        "cluster1 BO prefactor from recovered literals",
    );
    assert_close(
        inputs.onsite_fx_prefactor,
        0.5,
        0.0,
        "cluster1 onsite-FX prefactor from recovered literals",
    );
    assert_close(
        inputs.onsite_ri_prefactor,
        -2.0,
        0.0,
        "cluster1 onsite-RI prefactor from recovered literals",
    );
    assert_close(
        inputs.atom_scale[[0, 1]],
        expected_bocorr[[0, 1]],
        0.0,
        "cluster1 scale inputs use BO scale slot 0x350",
    );

    let wrong_shell_scale = Array2::zeros((basis.nsh - 1, basis.nsh));
    let err = fields
        .cluster1_scale_inputs_from_recovered_literals(&basis, wrong_shell_scale.view())
        .expect_err("wrong shell-scale shape must be rejected before cluster assembly");
    assert!(
        err.to_string().contains("shell scale arg4 slot 0x140"),
        "shape error should identify unresolved shell-scale arg4 slot 0x140: {err}"
    );
}

#[test]
fn get_kfock_exchange_decision_log_matches_recovered_hadamard_contracts() {
    let log_path = repo_root().join("docs/gxtb-exchange-decision-log.md");
    let log = fs::read_to_string(&log_path).unwrap_or_else(|err| {
        panic!(
            "failed to read exchange decision log {}: {err}",
            log_path.display()
        );
    });

    let rows = [
        (GxtbKfockHadamardClusterKind::Cluster1, "cluster1"),
        (GxtbKfockHadamardClusterKind::Cluster2, "cluster2"),
        (GxtbKfockHadamardClusterKind::Cluster3, "cluster3"),
    ];
    for (kind, label) in rows {
        let calls = kind.recovered_call_contract();
        let helpers = calls
            .iter()
            .map(|call| format!("{:?}", call.op))
            .collect::<Vec<_>>()
            .join(" -> ");
        let evidence = calls
            .iter()
            .map(|call| call.evidence_line.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let objects = calls
            .iter()
            .map(|call| call.object_expression.unwrap_or("none"))
            .collect::<Vec<_>>()
            .join("; ");
        let expected_row = format!("| {label} | {helpers} | {evidence} | {objects} |");
        assert!(
            log.contains(&expected_row),
            "exchange decision log {} must contain recovered row: {expected_row}",
            log_path.display()
        );
    }

    let labels = gxtb_get_kfock_hadamard_recovered_scale_source_labels();
    assert!(
        log.contains(&format!(
            "cluster3 onsite_ri_tensor source remains `{}`",
            labels.cluster3.onsite_ri_tensor.unwrap()
        )),
        "decision log must explicitly preserve the special cluster-3 onsite-RI object source"
    );
    assert!(
        log.contains("Do not rewrite these object expressions from slot names alone"),
        "decision log must warn against replacing recovered object expressions with coarse slots"
    );
    assert!(
        log.contains(
            "`GxtbKfockCluster1ScaleFields` owns cluster-1 slots `0x350`, `0x1a0`, and `0x290`, while shell-scale arg4 slot `0x140` remains explicit"
        ),
        "decision log must pin the cluster-1 known-scale-field boundary"
    );
    assert!(
        log.contains(
            "`gxtb_get_kfock_shell_scale_arg4_view` selects `fcn.08031839` scale values with outer stride from visible arg4 field 10 and inner stride from field 7"
        ),
        "decision log must pin the shell arg4 descriptor-view arithmetic"
    );
    assert!(
        log.contains(
            "`gxtb_get_kfock_outlined_worker_same_index_source_inputs_from_views` and `gxtb_get_kfock_outlined_worker_offdiagonal_source_inputs_from_views` own only the recovered `fcn.08016cf2` source-vector element offsets"
        ),
        "decision log must pin the outlined-worker source-view offset boundary"
    );
    assert!(
        log.contains(
            "`gxtb_get_kfock_outlined_worker_tail_weights_from_views` owns only the recovered `fcn.08016cf2` tail-store weight offsets"
        ),
        "decision log must pin the outlined-worker tail-weight offset boundary"
    );
    assert!(
        log.contains(
            "`gxtb_get_kfock_outlined_worker_apply_source_view_slots` composes recovered `fcn.08016cf2` source-vector and tail-weight views for the SI Eqs. 150-156 dense MFX/OFX full-Fock boundary"
        ),
        "decision log must pin the outlined-worker source/weight composition boundary"
    );
    assert!(
        log.contains(
            "`gxtb_get_kfock_outlined_worker_source_base_roles` owns only the recovered `fcn.08016cf2` pre-loop source-base register/local-stack mapping"
        ),
        "decision log must pin the outlined-worker source-base boundary"
    );
    assert!(
        log.contains(
            "`gxtb_get_kfock_outlined_worker_source_base_seed_roles` owns only the fan-in-derived source-base descriptor ancestry proved by the `fcn.08016cf2` seed block"
        ),
        "decision log must pin the outlined-worker source-base seed boundary"
    );
    assert!(
        log.contains(
            "`gxtb_get_kfock_outlined_worker_mixed_source_base_seed_roles` owns only the recovered mixed cursor descriptor ancestry for `-0x930`, `-0x920`, `-0x928`, and `-0x900`"
        ),
        "decision log must pin the outlined-worker mixed source-base seed boundary"
    );
    assert!(
        log.contains(
            "`gxtb_get_kfock_outlined_worker_source_view_descriptor_roles` owns only the merged source-view descriptor plan for SI Eqs. 150-156"
        ),
        "decision log must pin the outlined-worker source-view descriptor-plan boundary"
    );
    assert!(
        log.contains(
            "`gxtb_get_kfock_outlined_worker_fan_in_source_view_cache_from_pre_worker_stage` owns only fan-in-backed source vectors and outer-source scales"
        ),
        "decision log must pin the outlined-worker fan-in source-view cache boundary"
    );
    for expected_row in [
        "| `__NLITPACK_1.0.3.a` | `Real` | `1.0` | shell Hadamard prefactor for clusters 1, 2, and 3 |",
        "| `__NLITPACK_2.0.3.a` | `Real` | `-4.0` | cluster-1 atom BO-correction prefactor |",
        "| `__NLITPACK_0.0.3.a` | `Real` | `0.5` | onsite-FX prefactor for clusters 1, 2, and 3 |",
        "| `__NLITPACK_4.0.3.a` | `Real` | `-2.0` | onsite-RI prefactor for clusters 1, 2, and 3 |",
        "| `__NLITPACK_3.0.3.a` | `i32` | `-1` | cluster-1 onsite-FX auxiliary selector, not a `Real` prefactor |",
    ] {
        assert!(
            log.contains(expected_row),
            "exchange decision log {} must contain recovered literal row: {expected_row}",
            log_path.display()
        );
    }
}

#[test]
fn get_kfock_recovered_source_stage_composes_line1468_product_and_onsite_sources() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let var_4a0 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        if row <= col {
            1.0 + row as Real * 0.17 - col as Real * 0.09
        } else {
            -99.0
        }
    });
    let var_c80 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.25 + row as Real * 0.11 + col as Real * 0.07
    });
    let var_760_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), 12.5);
    let var_4a8 = Array2::from_shape_fn((basis.nao, 3), |(row, col)| {
        -0.4 + row as Real * 0.13 - col as Real * 0.2
    });
    let i_stack_920_source_factor = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.8 - row as Real * 0.05 + col as Real * 0.03
    });

    let actual = gxtb_get_kfock_recovered_source_stage_from_var4a0(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
        var_4a8.view(),
        2,
        i_stack_920_source_factor.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    let expected_var_760 = gxtb_get_kfock_apply_var4a0_line1468_dsymm_update(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
    )
    .unwrap();
    let expected_i_stack_920 = gxtb_get_kfock_istack920_product_source(
        expected_var_760.view(),
        i_stack_920_source_factor.view(),
    )
    .unwrap();
    let expected_inputs = gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers(
        var_4a8.view(),
        2,
        expected_var_760.view(),
        expected_i_stack_920.view(),
    )
    .unwrap();
    let expected_vectors = gxtb_get_kfock_onsite_fx_source_vectors_from_recovered_producers(
        var_4a8.view(),
        2,
        expected_var_760.view(),
        expected_i_stack_920.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for ((row, col), &value) in actual.var_760_after_line1468.indexed_iter() {
        assert_close(
            value,
            expected_var_760[[row, col]],
            1.0e-14,
            &format!("composed source stage var_760({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.i_stack_920.indexed_iter() {
        assert_close(
            value,
            expected_i_stack_920[[row, col]],
            1.0e-14,
            &format!("composed source stage iStack_920({row},{col})"),
        );
    }
    for index in 0..basis.nao {
        assert_close(
            actual.onsite_fx_inputs.i_stack_800[index],
            expected_inputs.i_stack_800[index],
            0.0,
            &format!("composed source stage iStack_800({index})"),
        );
        assert_close(
            actual.onsite_fx_inputs.i_stack_860[index],
            expected_inputs.i_stack_860[index],
            0.0,
            &format!("composed source stage iStack_860({index})"),
        );
        assert_close(
            actual.onsite_fx_inputs.i_stack_8c0[index],
            expected_inputs.i_stack_8c0[index],
            1.0e-14,
            &format!("composed source stage iStack_8c0({index})"),
        );
        assert_close(
            actual.onsite_fx_vectors.i_stack_520[index],
            expected_vectors.i_stack_520[index],
            1.0e-14,
            &format!("composed source stage iStack_520({index})"),
        );
        assert_close(
            actual.onsite_fx_vectors.i_stack_580[index],
            expected_vectors.i_stack_580[index],
            1.0e-14,
            &format!("composed source stage iStack_580({index})"),
        );
        assert_close(
            actual.onsite_fx_vectors.i_stack_5e0[index],
            expected_vectors.i_stack_5e0[index],
            1.0e-14,
            &format!("composed source stage iStack_5e0({index})"),
        );
    }
    assert_eq!(
        actual.source_column_count,
        var_4a8.ncols(),
        "source stage retains the recovered var_4a8 loop extent"
    );
    assert_eq!(
        actual.one_based_column, 2,
        "source stage retains the recovered one-based var_798 loop column"
    );

    let wrong_product_source = Array2::<Real>::zeros((basis.nao, basis.nao + 1));
    assert!(gxtb_get_kfock_recovered_source_stage_from_var4a0(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
        var_4a8.view(),
        2,
        wrong_product_source.view(),
        &basis,
        tensor.view(),
    )
    .is_err());
}

#[test]
fn get_kfock_recovered_source_stage_uses_var4a0_as_decompiled_product_factor() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let var_4a0 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.75 + row as Real * 0.031 - col as Real * 0.027
    });
    let var_c80 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.2 + row as Real * 0.04 + col as Real * 0.06
    });
    let var_760_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), -3.5);
    let var_4a8 = Array2::from_shape_fn((basis.nao, 2), |(row, col)| {
        0.35 + row as Real * 0.09 - col as Real * 0.15
    });

    let actual = gxtb_get_kfock_recovered_source_stage_with_var4a0_source_factor(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
        var_4a8.view(),
        2,
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_get_kfock_recovered_source_stage_from_var4a0(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
        var_4a8.view(),
        2,
        var_4a0.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for ((row, col), &value) in actual.i_stack_920.indexed_iter() {
        assert_close(
            value,
            expected.i_stack_920[[row, col]],
            1.0e-14,
            &format!("var_4a0-backed source stage iStack_920({row},{col})"),
        );
    }
    for index in 0..basis.nao {
        assert_close(
            actual.onsite_fx_vectors.i_stack_5e0[index],
            expected.onsite_fx_vectors.i_stack_5e0[index],
            1.0e-14,
            &format!("var_4a0-backed source stage iStack_5e0({index})"),
        );
    }
}

#[test]
fn get_kfock_recovered_pre_worker_stage_adds_line2524_zero_dgemm() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let var_4a0 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        if row <= col {
            0.9 + row as Real * 0.07 + col as Real * 0.04
        } else {
            -77.0
        }
    });
    let var_c80 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.15 + row as Real * 0.08 - col as Real * 0.03
    });
    let var_760_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), -4.0);
    let var_4a8 = Array2::from_shape_fn((basis.nao, 2), |(row, col)| {
        0.6 - row as Real * 0.12 + col as Real * 0.21
    });
    let i_stack_920_source_factor = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.35 + row as Real * 0.02 + col as Real * 0.06
    });
    let i_stack_c20_scratch = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        5.0 + row as Real * 0.5 - col as Real * 0.25
    });

    let actual = gxtb_get_kfock_recovered_pre_worker_stage_from_var4a0(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
        var_4a8.view(),
        1,
        i_stack_920_source_factor.view(),
        i_stack_c20_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    let expected_source_stage = gxtb_get_kfock_recovered_source_stage_from_var4a0(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
        var_4a8.view(),
        1,
        i_stack_920_source_factor.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected_i_stack_c20 = gxtb_get_kfock_apply_line2524_zero_dgemm_update(
        expected_source_stage.var_760_after_line1468.view(),
        var_4a0.view(),
        i_stack_c20_scratch.view(),
    )
    .unwrap();

    for ((row, col), &value) in actual.source_stage.var_760_after_line1468.indexed_iter() {
        assert_close(
            value,
            expected_source_stage.var_760_after_line1468[[row, col]],
            1.0e-14,
            &format!("pre-worker source stage var_760({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.i_stack_c20_after_line2524.indexed_iter() {
        assert_close(
            value,
            expected_i_stack_c20[[row, col]],
            0.0,
            &format!("pre-worker line 2524 iStack_c20({row},{col})"),
        );
    }
    assert!(
        actual
            .i_stack_c20_after_line2524
            .iter()
            .all(|value| *value == 0.0),
        "line 2524 remains an explicit zero-scaled DGEMM inside the pre-worker stage"
    );
    for index in 0..basis.nao {
        assert_close(
            actual.source_stage.onsite_fx_inputs.i_stack_800[index],
            expected_source_stage.onsite_fx_inputs.i_stack_800[index],
            0.0,
            &format!("pre-worker source stage iStack_800({index})"),
        );
        assert_close(
            actual.source_stage.onsite_fx_vectors.i_stack_5e0[index],
            expected_source_stage.onsite_fx_vectors.i_stack_5e0[index],
            1.0e-14,
            &format!("pre-worker source stage iStack_5e0({index})"),
        );
    }

    let wrong_i_stack_c20 = Array2::<Real>::zeros((basis.nao + 1, basis.nao));
    assert!(gxtb_get_kfock_recovered_pre_worker_stage_from_var4a0(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
        var_4a8.view(),
        1,
        i_stack_920_source_factor.view(),
        wrong_i_stack_c20.view(),
        &basis,
        tensor.view(),
    )
    .is_err());
}

#[test]
fn get_kfock_recovered_pre_worker_stage_uses_var4a0_as_decompiled_product_factor() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let var_4a0 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.1 + row as Real * 0.02 + col as Real * 0.05
    });
    let var_c80 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.45 - row as Real * 0.07 + col as Real * 0.03
    });
    let var_760_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), 8.0);
    let var_4a8 = Array2::from_shape_fn((basis.nao, 3), |(row, col)| {
        -0.25 + row as Real * 0.08 + col as Real * 0.12
    });
    let i_stack_c20_scratch = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        4.0 - row as Real * 0.4 + col as Real * 0.3
    });

    let actual = gxtb_get_kfock_recovered_pre_worker_stage_with_var4a0_source_factor(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
        var_4a8.view(),
        1,
        i_stack_c20_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_get_kfock_recovered_pre_worker_stage_from_var4a0(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
        var_4a8.view(),
        1,
        var_4a0.view(),
        i_stack_c20_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for ((row, col), &value) in actual.source_stage.i_stack_920.indexed_iter() {
        assert_close(
            value,
            expected.source_stage.i_stack_920[[row, col]],
            1.0e-14,
            &format!("var_4a0-backed pre-worker iStack_920({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.i_stack_c20_after_line2524.indexed_iter() {
        assert_close(
            value,
            expected.i_stack_c20_after_line2524[[row, col]],
            0.0,
            &format!("var_4a0-backed pre-worker iStack_c20({row},{col})"),
        );
    }
}

#[test]
fn get_kfock_pre_worker_stage_maps_line2541_outlined_worker_fan_in() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let var_4a0 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        if row <= col {
            0.7 - row as Real * 0.02 + col as Real * 0.05
        } else {
            -11.0
        }
    });
    let var_c80 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.1 + row as Real * 0.03 - col as Real * 0.04
    });
    let var_760_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), 6.0);
    let var_4a8 = Array2::from_shape_fn((basis.nao, 2), |(row, col)| {
        -0.2 + row as Real * 0.09 + col as Real * 0.14
    });
    let i_stack_920_source_factor = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.45 + row as Real * 0.01 - col as Real * 0.07
    });
    let i_stack_c20_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), -3.0);

    let stage = gxtb_get_kfock_recovered_pre_worker_stage_from_var4a0(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
        var_4a8.view(),
        2,
        i_stack_920_source_factor.view(),
        i_stack_c20_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let fan_in = gxtb_get_kfock_outlined_worker_fan_in_from_pre_worker_stage(&stage);

    assert_eq!(
        gxtb_get_kfock_outlined_worker_flow().inputs,
        &[
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::IStack800,
            GxtbKfockRecoveredDescriptor::IStack860,
            GxtbKfockRecoveredDescriptor::IStack8c0,
        ],
        "line 2541 hidden descriptor fan-in order"
    );
    for ((row, col), &value) in fan_in.var_760.indexed_iter() {
        assert_close(
            value,
            stage.source_stage.var_760_after_line1468[[row, col]],
            0.0,
            &format!("line 2541 fan-in var_760({row},{col})"),
        );
    }
    for index in 0..basis.nao {
        assert_close(
            fan_in.i_stack_800[index],
            stage.source_stage.onsite_fx_inputs.i_stack_800[index],
            0.0,
            &format!("line 2541 fan-in iStack_800({index})"),
        );
        assert_close(
            fan_in.i_stack_860[index],
            stage.source_stage.onsite_fx_inputs.i_stack_860[index],
            0.0,
            &format!("line 2541 fan-in iStack_860({index})"),
        );
        assert_close(
            fan_in.i_stack_8c0[index],
            stage.source_stage.onsite_fx_inputs.i_stack_8c0[index],
            0.0,
            &format!("line 2541 fan-in iStack_8c0({index})"),
        );
    }
}

#[test]
fn get_kfock_hadamard_alias_inputs_from_pre_worker_stage_keeps_late_sources_explicit() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let var_4a0 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        if row <= col {
            0.4 + row as Real * 0.03 - col as Real * 0.02
        } else {
            -5.0
        }
    });
    let var_c80 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.2 + row as Real * 0.04 + col as Real * 0.01
    });
    let var_760_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), 1.5);
    let var_4a8 = Array2::from_shape_fn((basis.nao, 3), |(row, col)| {
        0.8 + row as Real * 0.05 - col as Real * 0.07
    });
    let i_stack_920_source_factor = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.3 + row as Real * 0.02 + col as Real * 0.04
    });
    let i_stack_c20_scratch = Array2::<Real>::zeros((basis.nao, basis.nao));
    let stage = gxtb_get_kfock_recovered_pre_worker_stage_from_var4a0(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
        var_4a8.view(),
        2,
        i_stack_920_source_factor.view(),
        i_stack_c20_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let cluster2_i_stack_d0 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.6 + row as Real * 0.08 + col as Real * 0.03
    });
    let cluster3_var_4a8 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.9 - row as Real * 0.01 + col as Real * 0.09
    });

    let aliases = gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage(
        &stage,
        cluster2_i_stack_d0.view(),
        cluster3_var_4a8.view(),
    )
    .unwrap();
    let sources = gxtb_get_kfock_hadamard_descriptor_sources_from_recovered_aliases(aliases);
    assert_close(
        sources.var_760.unwrap()[[0, 1]],
        stage.source_stage.var_760_after_line1468[[0, 1]],
        0.0,
        "cluster-1 var_760 comes from recovered pre-worker source stage",
    );
    assert_close(
        sources.i_stack_bc0.unwrap()[[1, 0]],
        cluster2_i_stack_d0[[1, 0]],
        0.0,
        "cluster-2 aliases still require the explicit current iStack_d0 source",
    );
    assert_close(
        sources.i_stack_aa0.unwrap()[[1, 1]],
        cluster3_var_4a8[[1, 1]],
        0.0,
        "cluster-3 aliases still require the explicit current var_4a8 source",
    );

    let wrong_cluster2 = Array2::<Real>::zeros((basis.nao + 1, basis.nao));
    assert!(gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage(
        &stage,
        wrong_cluster2.view(),
        cluster3_var_4a8.view(),
    )
    .is_err());
    let wrong_cluster3 = Array2::<Real>::zeros((basis.nao, basis.nao + 1));
    assert!(gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage(
        &stage,
        cluster2_i_stack_d0.view(),
        wrong_cluster3.view(),
    )
    .is_err());
}

#[test]
fn get_kfock_hadamard_alias_inputs_from_recovered_current_descriptors_select_views() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let var_4a0 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        if row <= col {
            0.7 + row as Real * 0.04 + col as Real * 0.01
        } else {
            -9.0
        }
    });
    let var_c80 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.2 - row as Real * 0.03 + col as Real * 0.02
    });
    let var_760_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), -2.0);
    let var_4a8 = Array2::from_shape_fn((basis.nao, 3), |(row, col)| {
        -0.1 + row as Real * 0.06 + col as Real * 0.05
    });
    let i_stack_920_source_factor = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.5 + row as Real * 0.01 - col as Real * 0.04
    });
    let i_stack_c20_scratch = Array2::<Real>::zeros((basis.nao, basis.nao));
    let stage = gxtb_get_kfock_recovered_pre_worker_stage_from_var4a0(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
        var_4a8.view(),
        3,
        i_stack_920_source_factor.view(),
        i_stack_c20_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    let matrix_len = basis.nao * basis.nao;
    let cluster2_data = (0..matrix_len * 4)
        .map(|index| 100.0 + index as Real)
        .collect::<Vec<_>>();
    let cluster3_data = (0..matrix_len * 3)
        .map(|index| -50.0 + index as Real * 0.25)
        .collect::<Vec<_>>();

    let aliases =
        gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage_and_current_source_descriptors(
            &stage,
            &cluster2_data,
            GxtbKfockHadamardCluster2SourceDescriptorInput {
                outer_index: 4,
                outer_lower_bound: 2,
                outer_stride: matrix_len as isize,
                rows: basis.nao,
                cols: basis.nao,
                row_stride: 1,
                col_stride: basis.nao as isize,
            },
            &cluster3_data,
            GxtbKfockHadamardCluster3SourceDescriptorInput {
                one_based_column: 2,
                column_stride: matrix_len as isize,
                rows: basis.nao,
                cols: basis.nao,
                row_stride: 1,
                col_stride: basis.nao as isize,
            },
        )
        .unwrap();
    let sources = gxtb_get_kfock_hadamard_descriptor_sources_from_recovered_aliases(aliases);

    assert_close(
        sources.var_760.unwrap()[[0, 0]],
        stage.source_stage.var_760_after_line1468[[0, 0]],
        0.0,
        "cluster-1 source still comes from the recovered pre-worker stage",
    );
    assert_close(
        sources.i_stack_bc0.unwrap()[[1, 2]],
        cluster2_data[2 * matrix_len + 1 + 2 * basis.nao],
        0.0,
        "cluster-2 descriptor selects the recovered iStack_d0 current matrix",
    );
    assert_close(
        sources.i_stack_aa0.unwrap()[[2, 1]],
        cluster3_data[matrix_len + 2 + basis.nao],
        0.0,
        "cluster-3 descriptor selects the recovered var_4a8 current matrix",
    );

    let wrong_shape =
        gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage_and_current_source_descriptors(
            &stage,
            &cluster2_data,
            GxtbKfockHadamardCluster2SourceDescriptorInput {
                outer_index: 2,
                outer_lower_bound: 2,
                outer_stride: matrix_len as isize,
                rows: basis.nao + 1,
                cols: basis.nao,
                row_stride: 1,
                col_stride: (basis.nao + 1) as isize,
            },
            &cluster3_data,
            GxtbKfockHadamardCluster3SourceDescriptorInput {
                one_based_column: 1,
                column_stride: matrix_len as isize,
                rows: basis.nao,
                cols: basis.nao,
                row_stride: 1,
                col_stride: basis.nao as isize,
            },
        );
    assert!(wrong_shape.is_err());
}

#[test]
fn get_kfock_outlined_worker_call_state_keeps_recovered_scalar_descriptors() {
    let singleton = gxtb_get_kfock_outlined_worker_call_scalars(1, 1).unwrap();
    assert_eq!(singleton.one_based_column, 1);
    assert_close(
        singleton.var_878_scale,
        0.5,
        0.0,
        "line 2541 var_878 scale for a one-column source",
    );
    assert_eq!(singleton.var_720_unit_stride, 1);
    assert_eq!(singleton.var_728_byte_stride, 8);

    let multi_column = gxtb_get_kfock_outlined_worker_call_scalars(3, 2).unwrap();
    assert_eq!(multi_column.one_based_column, 2);
    assert_close(
        multi_column.var_878_scale,
        1.0,
        0.0,
        "line 2541 var_878 scale for multi-column sources",
    );
    assert_eq!(multi_column.var_720_unit_stride, 1);
    assert_eq!(multi_column.var_728_byte_stride, 8);

    assert!(gxtb_get_kfock_outlined_worker_call_scalars(0, 1).is_err());
    assert!(gxtb_get_kfock_outlined_worker_call_scalars(2, 0).is_err());
    assert!(gxtb_get_kfock_outlined_worker_call_scalars(2, 3).is_err());

    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let var_4a0 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        if row <= col {
            0.2 + row as Real * 0.04 + col as Real * 0.03
        } else {
            -9.0
        }
    });
    let var_c80 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.3 + row as Real * 0.05 - col as Real * 0.01
    });
    let var_760_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), 2.0);
    let var_4a8 = Array2::from_shape_fn((basis.nao, 3), |(row, col)| {
        0.1 + row as Real * 0.07 - col as Real * 0.11
    });
    let i_stack_920_source_factor = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.6 + row as Real * 0.02 + col as Real * 0.05
    });
    let i_stack_c20_scratch = Array2::<Real>::zeros((basis.nao, basis.nao));

    let stage = gxtb_get_kfock_recovered_pre_worker_stage_from_var4a0(
        var_4a0.view(),
        var_c80.view(),
        var_760_scratch.view(),
        var_4a8.view(),
        2,
        i_stack_920_source_factor.view(),
        i_stack_c20_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let call_state =
        gxtb_get_kfock_outlined_worker_call_state_from_pre_worker_stage(&stage).unwrap();

    assert_close(
        call_state.fan_in.i_stack_800[0],
        stage.source_stage.onsite_fx_inputs.i_stack_800[0],
        0.0,
        "line 2541 call-state fan-in source",
    );
    assert_eq!(call_state.scalars, multi_column);
}

#[test]
fn get_kfock_hadamard_alias_sources_follow_decompiled_cluster_pointer_groups() {
    let var_760 = array![[1.0, 2.0], [3.0, 4.0]];
    let cluster2_i_stack_d0 = array![[5.0, 6.0], [7.0, 8.0]];
    let cluster3_var_4a8 = array![[9.0, 10.0], [11.0, 12.0]];

    let aliases = gxtb_get_kfock_hadamard_source_aliases();
    assert_eq!(aliases.len(), 2);
    assert_eq!(
        aliases[0].descriptors,
        &[
            GxtbKfockRecoveredDescriptor::IStackBc0,
            GxtbKfockRecoveredDescriptor::IStackB60,
            GxtbKfockRecoveredDescriptor::IStackB00,
        ],
        "x64 lines 2863/2907/2921 compute cluster-2 descriptors from the same iStack_d0 slice"
    );
    assert_eq!(
        aliases[0].source_base,
        GxtbKfockRecoveredDescriptor::IStackD0
    );
    assert_eq!(aliases[0].evidence_lines, &[2863, 2907, 2921]);
    assert_eq!(
        aliases[1].descriptors,
        &[
            GxtbKfockRecoveredDescriptor::IStackAa0,
            GxtbKfockRecoveredDescriptor::IStackA40,
            GxtbKfockRecoveredDescriptor::IStack9e0,
        ],
        "x64 lines 3112/3144/3152 assign cluster-3 descriptors from the same var_4a8 slice"
    );
    assert_eq!(aliases[1].source_base, GxtbKfockRecoveredDescriptor::Var4A8);
    assert_eq!(aliases[1].evidence_lines, &[3102, 3112, 3144, 3152]);

    let sources = gxtb_get_kfock_hadamard_descriptor_sources_from_recovered_aliases(
        GxtbKfockHadamardAliasInputs {
            var_760: Some(var_760.view()),
            cluster2_current_i_stack_d0: Some(cluster2_i_stack_d0.view()),
            cluster3_current_var_4a8: Some(cluster3_var_4a8.view()),
        },
    );

    assert_close(
        sources.var_760.unwrap()[[1, 0]],
        var_760[[1, 0]],
        0.0,
        "cluster-1 var_760 source stays explicit",
    );
    for (name, source) in [
        ("iStack_bc0", sources.i_stack_bc0.unwrap()),
        ("iStack_b60", sources.i_stack_b60.unwrap()),
        ("iStack_b00", sources.i_stack_b00.unwrap()),
    ] {
        assert_close(
            source[[0, 1]],
            cluster2_i_stack_d0[[0, 1]],
            0.0,
            &format!("cluster-2 alias source {name}"),
        );
    }
    for (name, source) in [
        ("iStack_aa0", sources.i_stack_aa0.unwrap()),
        ("iStack_a40", sources.i_stack_a40.unwrap()),
        ("iStack_9e0", sources.i_stack_9e0.unwrap()),
    ] {
        assert_close(
            source[[1, 1]],
            cluster3_var_4a8[[1, 1]],
            0.0,
            &format!("cluster-3 alias source {name}"),
        );
    }
}

#[test]
fn get_kfock_hadamard_current_source_views_follow_recovered_pointer_arithmetic() {
    let cluster2_data = (0..48)
        .map(|index| 10.0 + index as Real)
        .collect::<Vec<_>>();
    let cluster2 = gxtb_get_kfock_hadamard_cluster2_current_i_stack_d0_view(
        &cluster2_data,
        GxtbKfockHadamardCluster2SourceDescriptorInput {
            outer_index: 5,
            outer_lower_bound: 3,
            outer_stride: 12,
            rows: 3,
            cols: 4,
            row_stride: 1,
            col_stride: 3,
        },
    )
    .unwrap();
    assert_eq!(cluster2.shape(), &[3, 4]);
    assert_close(
        cluster2[[2, 3]],
        cluster2_data[24 + 2 + 3 * 3],
        0.0,
        "cluster-2 iStack_d0 current source uses (outer-lower)*stride + base",
    );

    let cluster3_data = (0..64)
        .map(|index| -20.0 + index as Real * 0.5)
        .collect::<Vec<_>>();
    let cluster3 = gxtb_get_kfock_hadamard_cluster3_current_var4a8_view(
        &cluster3_data,
        GxtbKfockHadamardCluster3SourceDescriptorInput {
            one_based_column: 3,
            column_stride: 16,
            rows: 4,
            cols: 4,
            row_stride: 1,
            col_stride: 4,
        },
    )
    .unwrap();
    assert_eq!(cluster3.shape(), &[4, 4]);
    assert_close(
        cluster3[[1, 2]],
        cluster3_data[32 + 1 + 2 * 4],
        0.0,
        "cluster-3 var_4a8 current source uses (one_based_column - 1)*stride + base",
    );

    assert!(gxtb_get_kfock_hadamard_cluster2_current_i_stack_d0_view(
        &cluster2_data,
        GxtbKfockHadamardCluster2SourceDescriptorInput {
            outer_index: 2,
            outer_lower_bound: 3,
            outer_stride: 12,
            rows: 3,
            cols: 4,
            row_stride: 1,
            col_stride: 3,
        },
    )
    .is_err());
    assert!(gxtb_get_kfock_hadamard_cluster3_current_var4a8_view(
        &cluster3_data,
        GxtbKfockHadamardCluster3SourceDescriptorInput {
            one_based_column: 0,
            column_stride: 16,
            rows: 4,
            cols: 4,
            row_stride: 1,
            col_stride: 4,
        },
    )
    .is_err());
}

#[test]
fn get_kfock_cluster2_post_hadamard_copy_moves_i_stack920_then_zeroes_source() {
    let mut i_stack_d0_data = vec![-1.0; 40];
    let mut i_stack_920 = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
    let descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 4,
        outer_lower_bound: 2,
        outer_stride: 12,
        rows: 2,
        cols: 3,
        row_stride: 1,
        col_stride: 2,
    };

    gxtb_get_kfock_apply_cluster2_post_hadamard_copy_and_zero(
        &mut i_stack_d0_data,
        descriptor,
        &mut i_stack_920,
    )
    .unwrap();

    for row in 0..2 {
        for col in 0..3 {
            assert_close(
                i_stack_d0_data[24 + row + col * 2],
                (row * 3 + col + 1) as Real,
                0.0,
                &format!("post-cluster2 copy iStack_d0({row},{col})"),
            );
            assert_close(
                i_stack_920[[row, col]],
                0.0,
                0.0,
                &format!("post-cluster2 zero iStack_920({row},{col})"),
            );
        }
    }

    let mut wrong_shape = array![[1.0, 2.0, 3.0]];
    assert!(gxtb_get_kfock_apply_cluster2_post_hadamard_copy_and_zero(
        &mut i_stack_d0_data,
        descriptor,
        &mut wrong_shape,
    )
    .is_err());
    assert_eq!(
        wrong_shape,
        array![[1.0, 2.0, 3.0]],
        "shape rejection must not zero the source"
    );

    let mut nonfinite = array![[1.0, Real::NAN, 3.0], [4.0, 5.0, 6.0]];
    assert!(gxtb_get_kfock_apply_cluster2_post_hadamard_copy_and_zero(
        &mut i_stack_d0_data,
        descriptor,
        &mut nonfinite,
    )
    .is_err());
    assert!(
        nonfinite[[0, 1]].is_nan(),
        "finite validation must happen before zeroing iStack_920"
    );
}

#[test]
fn get_kfock_hadamard_alias_sequence_applies_recovered_cluster_order() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let var_760 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.2 + (row * 3 + col) as Real
    });
    let cluster2_i_stack_d0 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.4 + (row * 5 + col) as Real
    });
    let cluster3_var_4a8 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.7 - (row * 7 + col) as Real
    });
    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.03 + (row_shell * 2 + col_shell) as Real
    });
    let atom_scale = Array2::from_shape_fn(
        (structure.natoms, structure.natoms),
        |(row_atom, col_atom)| -0.02 + (row_atom * 3 + col_atom) as Real,
    );
    let mut fx_tensor = Array4::zeros((2, 2, structure.natoms, structure.natoms));
    let mut ri_tensor = Array4::zeros((2, 2, structure.natoms, structure.natoms));
    for atom_a in 0..structure.natoms {
        for local_a in 0..basis.nsh_at[atom_a] {
            for atom_b in 0..structure.natoms {
                for local_b in 0..basis.nsh_at[atom_b] {
                    fx_tensor[[local_b, local_a, atom_b, atom_a]] = 0.11
                        + (10 * atom_b) as Real
                        + atom_a as Real
                        + 0.1 * local_b as Real
                        + 0.01 * local_a as Real;
                    ri_tensor[[local_b, local_a, atom_b, atom_a]] = -0.13
                        + (20 * atom_b) as Real
                        + atom_a as Real
                        + 0.2 * local_b as Real
                        + 0.02 * local_a as Real;
                }
            }
        }
    }
    let scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: 0.17,
        atom_prefactor: -0.19,
        onsite_fx_prefactor: 0.23,
        onsite_ri_prefactor: -0.29,
    };
    let alias_inputs = GxtbKfockHadamardAliasInputs {
        var_760: Some(var_760.view()),
        cluster2_current_i_stack_d0: Some(cluster2_i_stack_d0.view()),
        cluster3_current_var_4a8: Some(cluster3_var_4a8.view()),
    };

    let mut actual = Array2::zeros((basis.nao, basis.nao));
    gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases(
        &mut actual,
        &basis,
        alias_inputs,
        &scales,
    )
    .unwrap();

    let mut expected = Array2::zeros((basis.nao, basis.nao));
    gxtb_shell_hadamard_add(
        &mut expected,
        var_760.view(),
        &basis,
        shell_scale.view(),
        0.17,
    )
    .unwrap();
    gxtb_atom_hadamard_add(
        &mut expected,
        var_760.view(),
        &basis,
        atom_scale.view(),
        -0.19,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        var_760.view(),
        &basis,
        fx_tensor.view(),
        0.23,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        var_760.view(),
        &basis,
        ri_tensor.view(),
        -0.29,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        cluster2_i_stack_d0.view(),
        &basis,
        fx_tensor.view(),
        0.23,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        cluster2_i_stack_d0.view(),
        &basis,
        ri_tensor.view(),
        -0.29,
    )
    .unwrap();
    gxtb_shell_hadamard_add(
        &mut expected,
        cluster2_i_stack_d0.view(),
        &basis,
        shell_scale.view(),
        0.17,
    )
    .unwrap();
    gxtb_shell_hadamard_add(
        &mut expected,
        cluster3_var_4a8.view(),
        &basis,
        shell_scale.view(),
        0.17,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        cluster3_var_4a8.view(),
        &basis,
        fx_tensor.view(),
        0.23,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        cluster3_var_4a8.view(),
        &basis,
        ri_tensor.view(),
        -0.29,
    )
    .unwrap();

    for ((row, col), &value) in actual.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            1.0e-10,
            &format!("alias-driven recovered cluster sequence F({row},{col})"),
        );
    }
}

#[test]
fn get_kfock_hadamard_alias_sequence_accepts_cluster_specific_scale_sources() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let var_760 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.19 + (row * 3 + col) as Real
    });
    let cluster2_i_stack_d0 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.31 + (row * 5 + col) as Real
    });
    let cluster3_var_4a8 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.43 - (row * 7 + col) as Real
    });

    let shell_scale_1 = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.02 + (row_shell * 2 + col_shell) as Real
    });
    let shell_scale_2 = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        -0.04 + (row_shell * 3 + col_shell) as Real
    });
    let shell_scale_3 = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.06 - (row_shell * 5 + col_shell) as Real
    });
    let atom_scale_1 = Array2::from_shape_fn(
        (structure.natoms, structure.natoms),
        |(row_atom, col_atom)| -0.03 + (row_atom * 3 + col_atom) as Real,
    );
    let atom_scale_2 = Array2::from_elem((structure.natoms, structure.natoms), 0.71);
    let atom_scale_3 = Array2::from_elem((structure.natoms, structure.natoms), -0.73);

    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap();
    let make_tensor = |base: Real| {
        let mut tensor = Array4::zeros((
            max_local_shells,
            max_local_shells,
            structure.natoms,
            structure.natoms,
        ));
        for atom_a in 0..structure.natoms {
            for local_a in 0..basis.nsh_at[atom_a] {
                for atom_b in 0..structure.natoms {
                    for local_b in 0..basis.nsh_at[atom_b] {
                        tensor[[local_b, local_a, atom_b, atom_a]] = base
                            + (100 * atom_b) as Real
                            + (10 * atom_a) as Real
                            + local_b as Real
                            + 0.1 * local_a as Real;
                    }
                }
            }
        }
        tensor
    };
    let fx_tensor_1 = make_tensor(0.11);
    let fx_tensor_2 = make_tensor(-0.17);
    let fx_tensor_3 = make_tensor(0.23);
    let ri_tensor_1 = make_tensor(-0.29);
    let ri_tensor_2 = make_tensor(0.31);
    let ri_tensor_3 = make_tensor(-0.37);

    let scales = GxtbKfockHadamardClusterScaleSet {
        cluster1: GxtbKfockHadamardScaleInputs {
            shell_scale: shell_scale_1.view(),
            atom_scale: atom_scale_1.view(),
            onsite_fx_tensor: fx_tensor_1.view(),
            onsite_ri_tensor: ri_tensor_1.view(),
            shell_prefactor: 0.13,
            atom_prefactor: -0.17,
            onsite_fx_prefactor: 0.19,
            onsite_ri_prefactor: -0.23,
        },
        cluster2: GxtbKfockHadamardScaleInputs {
            shell_scale: shell_scale_2.view(),
            atom_scale: atom_scale_2.view(),
            onsite_fx_tensor: fx_tensor_2.view(),
            onsite_ri_tensor: ri_tensor_2.view(),
            shell_prefactor: -0.31,
            atom_prefactor: 0.0,
            onsite_fx_prefactor: 0.37,
            onsite_ri_prefactor: -0.41,
        },
        cluster3: GxtbKfockHadamardScaleInputs {
            shell_scale: shell_scale_3.view(),
            atom_scale: atom_scale_3.view(),
            onsite_fx_tensor: fx_tensor_3.view(),
            onsite_ri_tensor: ri_tensor_3.view(),
            shell_prefactor: 0.43,
            atom_prefactor: 0.0,
            onsite_fx_prefactor: -0.47,
            onsite_ri_prefactor: 0.53,
        },
    };
    let alias_inputs = GxtbKfockHadamardAliasInputs {
        var_760: Some(var_760.view()),
        cluster2_current_i_stack_d0: Some(cluster2_i_stack_d0.view()),
        cluster3_current_var_4a8: Some(cluster3_var_4a8.view()),
    };

    let mut actual = Array2::zeros((basis.nao, basis.nao));
    gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases_with_cluster_scales(
        &mut actual,
        &basis,
        alias_inputs,
        &scales,
    )
    .unwrap();

    let mut expected = Array2::zeros((basis.nao, basis.nao));
    gxtb_shell_hadamard_add(
        &mut expected,
        var_760.view(),
        &basis,
        shell_scale_1.view(),
        0.13,
    )
    .unwrap();
    gxtb_atom_hadamard_add(
        &mut expected,
        var_760.view(),
        &basis,
        atom_scale_1.view(),
        -0.17,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        var_760.view(),
        &basis,
        fx_tensor_1.view(),
        0.19,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        var_760.view(),
        &basis,
        ri_tensor_1.view(),
        -0.23,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        cluster2_i_stack_d0.view(),
        &basis,
        fx_tensor_2.view(),
        0.37,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        cluster2_i_stack_d0.view(),
        &basis,
        ri_tensor_2.view(),
        -0.41,
    )
    .unwrap();
    gxtb_shell_hadamard_add(
        &mut expected,
        cluster2_i_stack_d0.view(),
        &basis,
        shell_scale_2.view(),
        -0.31,
    )
    .unwrap();
    gxtb_shell_hadamard_add(
        &mut expected,
        cluster3_var_4a8.view(),
        &basis,
        shell_scale_3.view(),
        0.43,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        cluster3_var_4a8.view(),
        &basis,
        fx_tensor_3.view(),
        -0.47,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        cluster3_var_4a8.view(),
        &basis,
        ri_tensor_3.view(),
        0.53,
    )
    .unwrap();

    for ((row, col), &value) in actual.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            1.0e-10,
            &format!("cluster-specific recovered alias sequence F({row},{col})"),
        );
    }
}

#[test]
fn get_kfock_hadamard_alias_sequence_validates_cluster_scale_source_labels_before_writeback() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let var_760 = Array2::from_elem((basis.nao, basis.nao), 0.2);
    let cluster2_i_stack_d0 = Array2::from_elem((basis.nao, basis.nao), -0.4);
    let cluster3_var_4a8 = Array2::from_elem((basis.nao, basis.nao), 0.7);
    let shell_scale = Array2::from_elem((basis.nsh, basis.nsh), 0.03);
    let atom_scale = Array2::from_elem((structure.natoms, structure.natoms), -0.02);
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap();
    let fx_tensor = Array4::from_elem(
        (
            max_local_shells,
            max_local_shells,
            structure.natoms,
            structure.natoms,
        ),
        0.11,
    );
    let ri_tensor = Array4::from_elem(
        (
            max_local_shells,
            max_local_shells,
            structure.natoms,
            structure.natoms,
        ),
        -0.13,
    );
    let scales = GxtbKfockHadamardClusterScaleSet {
        cluster1: GxtbKfockHadamardScaleInputs {
            shell_scale: shell_scale.view(),
            atom_scale: atom_scale.view(),
            onsite_fx_tensor: fx_tensor.view(),
            onsite_ri_tensor: ri_tensor.view(),
            shell_prefactor: 0.17,
            atom_prefactor: -0.19,
            onsite_fx_prefactor: 0.23,
            onsite_ri_prefactor: -0.29,
        },
        cluster2: GxtbKfockHadamardScaleInputs {
            shell_scale: shell_scale.view(),
            atom_scale: atom_scale.view(),
            onsite_fx_tensor: fx_tensor.view(),
            onsite_ri_tensor: ri_tensor.view(),
            shell_prefactor: 0.31,
            atom_prefactor: 0.0,
            onsite_fx_prefactor: -0.37,
            onsite_ri_prefactor: 0.41,
        },
        cluster3: GxtbKfockHadamardScaleInputs {
            shell_scale: shell_scale.view(),
            atom_scale: atom_scale.view(),
            onsite_fx_tensor: fx_tensor.view(),
            onsite_ri_tensor: ri_tensor.view(),
            shell_prefactor: -0.43,
            atom_prefactor: 0.0,
            onsite_fx_prefactor: 0.47,
            onsite_ri_prefactor: -0.53,
        },
    };
    let alias_inputs = GxtbKfockHadamardAliasInputs {
        var_760: Some(var_760.view()),
        cluster2_current_i_stack_d0: Some(cluster2_i_stack_d0.view()),
        cluster3_current_var_4a8: Some(cluster3_var_4a8.view()),
    };
    let recovered_labels = gxtb_get_kfock_hadamard_recovered_scale_source_labels();
    assert_eq!(
        recovered_labels.cluster3.onsite_ri_tensor,
        Some("iVar28"),
        "x64 cluster-3 onsite-RI helper uses a bare iVar28 object expression, not slot 0x290"
    );

    let mut accepted = Array2::zeros((basis.nao, basis.nao));
    gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases_with_labeled_cluster_scales(
        &mut accepted,
        &basis,
        alias_inputs,
        &scales,
        &recovered_labels,
    )
    .unwrap();

    let mut wrong_labels = recovered_labels;
    wrong_labels.cluster3.onsite_ri_tensor = Some("iStack_3c0 + 0x290");
    let mut rejected = Array2::from_elem((basis.nao, basis.nao), 7.0);
    let before = rejected.clone();
    let err =
        gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases_with_labeled_cluster_scales(
            &mut rejected,
            &basis,
            alias_inputs,
            &scales,
            &wrong_labels,
        )
        .expect_err("mismatched cluster-3 onsite-RI source label must reject before writeback");
    assert!(
        err.to_string().contains("Cluster3")
            && err.to_string().contains("onsite_ri_tensor")
            && err.to_string().contains("iVar28"),
        "error should name the recovered source-label mismatch, got {err}"
    );
    for ((row, col), &value) in rejected.indexed_iter() {
        assert_close(
            value,
            before[[row, col]],
            0.0,
            &format!("target entry ({row},{col}) must remain unchanged after label mismatch"),
        );
    }
}

#[test]
fn get_kfock_hadamard_alias_sequence_rejects_missing_sources_before_writeback() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let var_760 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.5 + (row + col) as Real
    });
    let cluster2_i_stack_d0 = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.25 + (row * 2 + col) as Real
    });
    let shell_scale = Array2::from_elem((basis.nsh, basis.nsh), 0.17);
    let atom_scale = Array2::from_elem((structure.natoms, structure.natoms), -0.19);
    let fx_tensor = Array4::from_elem((2, 2, structure.natoms, structure.natoms), 0.23);
    let ri_tensor = Array4::from_elem((2, 2, structure.natoms, structure.natoms), -0.29);
    let scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: 0.31,
        atom_prefactor: -0.37,
        onsite_fx_prefactor: 0.41,
        onsite_ri_prefactor: -0.43,
    };
    let mut target = Array2::from_elem((basis.nao, basis.nao), 7.0);
    let before = target.clone();

    let err = gxtb_get_kfock_hadamard_clusters_add_from_recovered_aliases(
        &mut target,
        &basis,
        GxtbKfockHadamardAliasInputs {
            var_760: Some(var_760.view()),
            cluster2_current_i_stack_d0: Some(cluster2_i_stack_d0.view()),
            cluster3_current_var_4a8: None,
        },
        &scales,
    )
    .expect_err("missing cluster-3 var_4a8 source must reject before writing output");

    assert!(
        err.to_string().contains("Cluster3"),
        "error should identify the missing recovered cluster, got {err}"
    );
    for ((row, col), &value) in target.indexed_iter() {
        assert_close(
            value,
            before[[row, col]],
            0.0,
            &format!(
                "target entry ({row},{col}) must remain unchanged after rejected alias sequence"
            ),
        );
    }
}

#[test]
fn get_kfock_source_setup_contract_records_decompiled_event_sequence() {
    let events = gxtb_get_kfock_source_setup_events();

    assert_eq!(
        events.iter().map(|event| event.line).collect::<Vec<_>>(),
        vec![1468, 1529, 1582, 2084, 2254, 2505, 2524, 2541, 3211, 3220, 3244, 3283,],
        "x64 get_kfock source setup event lines"
    );
    assert_eq!(
        events.iter().map(|event| event.kind).collect::<Vec<_>>(),
        vec![
            GxtbKfockSourceSetupKind::BlasDsymm,
            GxtbKfockSourceSetupKind::OnsiteFxSymv,
            GxtbKfockSourceSetupKind::OnsiteFxSymv,
            GxtbKfockSourceSetupKind::ElementwiseProduct,
            GxtbKfockSourceSetupKind::ElementwiseProduct,
            GxtbKfockSourceSetupKind::OnsiteFxSymv,
            GxtbKfockSourceSetupKind::BlasDgemm,
            GxtbKfockSourceSetupKind::OutlinedWorker,
            GxtbKfockSourceSetupKind::BlasDaxpy,
            GxtbKfockSourceSetupKind::BlasDsymm,
            GxtbKfockSourceSetupKind::BlasDgemm,
            GxtbKfockSourceSetupKind::BlasDaxpy,
        ],
        "x64 get_kfock source setup event kinds"
    );

    assert_eq!(
        events[0].descriptors,
        &[
            GxtbKfockRecoveredDescriptor::Var4A0,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::VarC80,
        ],
        "line 1468 dsymm descriptors"
    );
    assert_eq!(
        events[3].descriptors,
        &[
            GxtbKfockRecoveredDescriptor::IStack920,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var4A0,
        ],
        "line 2084 elementwise product descriptors"
    );
    assert_eq!(
        events[4].descriptors,
        &[
            GxtbKfockRecoveredDescriptor::IStack920,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var4A0,
        ],
        "line 2254 elementwise product descriptors"
    );
    assert_eq!(
        events[6].descriptors,
        &[
            GxtbKfockRecoveredDescriptor::IStackC20,
            GxtbKfockRecoveredDescriptor::Var760,
        ],
        "line 2524 dgemm descriptors"
    );
    assert_eq!(
        events[7].descriptors,
        &[
            GxtbKfockRecoveredDescriptor::IStack800,
            GxtbKfockRecoveredDescriptor::IStack860,
            GxtbKfockRecoveredDescriptor::IStack8c0,
            GxtbKfockRecoveredDescriptor::IStackD0,
            GxtbKfockRecoveredDescriptor::Var4A8,
            GxtbKfockRecoveredDescriptor::Var4B0,
            GxtbKfockRecoveredDescriptor::Var4B8,
            GxtbKfockRecoveredDescriptor::Var720,
            GxtbKfockRecoveredDescriptor::Var728,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var798,
            GxtbKfockRecoveredDescriptor::Var878,
        ],
        "line 2541 outlined worker descriptors"
    );
    assert_eq!(
        events[8].literal_selectors,
        &["0x3fd0000000000000"],
        "line 3211 daxpy keeps 0.25 scale literal"
    );
    assert!(
        events[8]
            .descriptors
            .contains(&GxtbKfockRecoveredDescriptor::IStack520),
        "line 3211 daxpy keeps the iStack_520 scale source"
    );
    assert!(
        events[8]
            .descriptors
            .contains(&GxtbKfockRecoveredDescriptor::IStack700),
        "line 3211 daxpy keeps the destination descriptor"
    );
    assert!(
        events[8]
            .descriptors
            .contains(&GxtbKfockRecoveredDescriptor::Var4A0),
        "line 3211 daxpy keeps the var_4a0 source descriptor"
    );
    assert_eq!(
        events[9].literal_selectors,
        &["obj.__NLITPACK_0.0.3.a"],
        "line 3220 dsymm literal selectors"
    );
    assert!(
        events[9]
            .descriptors
            .contains(&GxtbKfockRecoveredDescriptor::Var4A0),
        "line 3220 dsymm keeps the var_4a0 symmetric descriptor"
    );
    assert!(
        events[10]
            .descriptors
            .contains(&GxtbKfockRecoveredDescriptor::Var4A0),
        "line 3244 dgemm keeps the var_4a0 rhs descriptor"
    );
    assert_eq!(
        events[10].descriptors,
        &[
            GxtbKfockRecoveredDescriptor::IStack980,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var4A0,
        ],
        "line 3244 dgemm descriptors"
    );
    assert_eq!(
        events[11].literal_selectors,
        &["0x3fe0000000000000"],
        "line 3283 daxpy keeps 0.5 scale literal"
    );
    assert!(
        events[11]
            .descriptors
            .contains(&GxtbKfockRecoveredDescriptor::IStack580),
        "line 3283 daxpy keeps the iStack_580 scale source"
    );
    assert!(
        events[11]
            .descriptors
            .contains(&GxtbKfockRecoveredDescriptor::IStack670),
        "line 3283 daxpy keeps the explicit descriptor argument"
    );
    assert!(
        events[11]
            .descriptors
            .contains(&GxtbKfockRecoveredDescriptor::Var4A0),
        "line 3283 daxpy keeps the var_4a0 source descriptor"
    );
}

#[test]
fn get_kfock_source_setup_contract_keeps_hidden_stack_evidence() {
    let events = gxtb_get_kfock_source_setup_events();

    assert_eq!(
        events[1].hidden_stack_args[0].value, "iVar47",
        "line 1529 onsite_fx_symv hidden basis/work argument"
    );
    assert_eq!(
        events[1].hidden_stack_args[1].value, "&iStack_800",
        "line 1529 onsite_fx_symv source descriptor"
    );
    assert_eq!(
        events[1].hidden_stack_args[2].value, "&iStack_520",
        "line 1529 onsite_fx_symv output descriptor"
    );
    assert_eq!(
        events[7].hidden_stack_args.len(),
        9,
        "line 2541 outlined worker hidden descriptor fan-in"
    );
    assert!(
        events[7]
            .hidden_stack_args
            .iter()
            .any(|arg| arg.value == "&iStack_8c0"),
        "line 2541 outlined worker must retain the third onsite-FX source descriptor"
    );
    assert_eq!(
        events[9].hidden_stack_args[0].value, "obj.__NLITPACK_1.0.3.a",
        "line 3220 dsymm keeps the non-default literal stack value"
    );
}

#[test]
fn get_kfock_outlined_worker_flow_maps_hidden_descriptor_fan_in_and_outputs() {
    let flow = gxtb_get_kfock_outlined_worker_flow();

    assert_eq!(flow.line, 2541);
    assert_eq!(
        flow.inputs,
        &[
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::IStack800,
            GxtbKfockRecoveredDescriptor::IStack860,
            GxtbKfockRecoveredDescriptor::IStack8c0,
        ],
        "x64 hidden stack offsets -0x50..-0x38"
    );
    assert_eq!(
        flow.loop_index,
        GxtbKfockRecoveredDescriptor::Var798,
        "x64 hidden stack offset -0x30 points at var_798h+4"
    );
    assert_eq!(
        flow.scale,
        GxtbKfockRecoveredDescriptor::Var878,
        "x64 hidden stack offset -0x28"
    );
    assert_eq!(
        flow.outputs,
        &[
            GxtbKfockRecoveredDescriptor::Var720,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var728,
        ],
        "x64 hidden stack offsets -0x20..-0x10"
    );
}

#[test]
fn get_kfock_outlined_worker_serial_hidden_stack_roles_match_source_setup_event() {
    let roles = gxtb_get_kfock_outlined_worker_serial_hidden_stack_roles();
    let event = gxtb_get_kfock_source_setup_events()
        .iter()
        .find(|event| event.line == 2541 && event.kind == GxtbKfockSourceSetupKind::OutlinedWorker)
        .expect("line 2541 outlined worker event must stay recorded");

    assert_eq!(
        roles.iter().map(|role| role.label).collect::<Vec<_>>(),
        vec![
            "fan_in_var_760",
            "fan_in_i_stack_800",
            "fan_in_i_stack_860",
            "fan_in_i_stack_8c0",
            "loop_index_var_798",
            "scale_var_878",
            "output_var_720",
            "output_var_760",
            "output_var_728",
        ],
        "serial call must keep reviewed line-2541 hidden argument order"
    );
    assert_eq!(
        roles.iter().map(|role| role.kind).collect::<Vec<_>>(),
        vec![
            GxtbKfockOutlinedWorkerHiddenStackRoleKind::FanIn,
            GxtbKfockOutlinedWorkerHiddenStackRoleKind::FanIn,
            GxtbKfockOutlinedWorkerHiddenStackRoleKind::FanIn,
            GxtbKfockOutlinedWorkerHiddenStackRoleKind::FanIn,
            GxtbKfockOutlinedWorkerHiddenStackRoleKind::LoopIndex,
            GxtbKfockOutlinedWorkerHiddenStackRoleKind::Scale,
            GxtbKfockOutlinedWorkerHiddenStackRoleKind::Output,
            GxtbKfockOutlinedWorkerHiddenStackRoleKind::Output,
            GxtbKfockOutlinedWorkerHiddenStackRoleKind::Output,
        ],
        "roles classify only the call boundary, not final BO/onsite chemistry"
    );
    assert_eq!(
        roles.iter().map(|role| role.descriptor).collect::<Vec<_>>(),
        vec![
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::IStack800,
            GxtbKfockRecoveredDescriptor::IStack860,
            GxtbKfockRecoveredDescriptor::IStack8c0,
            GxtbKfockRecoveredDescriptor::Var798,
            GxtbKfockRecoveredDescriptor::Var878,
            GxtbKfockRecoveredDescriptor::Var720,
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var728,
        ],
        "line 2541 descriptors must bridge the fan-in/loop/scale/output split"
    );
    assert_eq!(
        roles.iter().map(|role| role.stack_arg).collect::<Vec<_>>(),
        event.hidden_stack_args,
        "typed roles must be a lossless view of the decompiled hidden stack args"
    );
}

#[test]
fn get_kfock_outlined_worker_entry_load_roles_match_decompiled_body_prologue() {
    let roles = gxtb_get_kfock_outlined_worker_entry_load_roles();

    assert_eq!(
        roles.iter().map(|role| role.label).collect::<Vec<_>>(),
        vec![
            "explicit_loop_var_798",
            "explicit_var_4b0",
            "explicit_var_4b8",
            "explicit_i_stack_d0",
            "explicit_var_4a8",
            "hidden_fan_in_var_760",
            "hidden_fan_in_i_stack_800",
            "hidden_fan_in_i_stack_860",
            "hidden_fan_in_i_stack_8c0",
            "hidden_loop_index_var_798",
            "hidden_scale_var_878",
            "hidden_output_var_720",
            "hidden_output_var_760",
        ],
        "fcn.08016cf2 entry loads must match the generated x64 slice report"
    );
    assert_eq!(
        roles.iter().map(|role| role.descriptor).collect::<Vec<_>>(),
        vec![
            Some(GxtbKfockRecoveredDescriptor::Var798),
            Some(GxtbKfockRecoveredDescriptor::Var4B0),
            Some(GxtbKfockRecoveredDescriptor::Var4B8),
            Some(GxtbKfockRecoveredDescriptor::IStackD0),
            Some(GxtbKfockRecoveredDescriptor::Var4A8),
            Some(GxtbKfockRecoveredDescriptor::Var760),
            Some(GxtbKfockRecoveredDescriptor::IStack800),
            Some(GxtbKfockRecoveredDescriptor::IStack860),
            Some(GxtbKfockRecoveredDescriptor::IStack8c0),
            Some(GxtbKfockRecoveredDescriptor::Var798),
            Some(GxtbKfockRecoveredDescriptor::Var878),
            Some(GxtbKfockRecoveredDescriptor::Var720),
            Some(GxtbKfockRecoveredDescriptor::Var760),
        ],
        "entry prologue descriptor ownership"
    );
    assert_eq!(
        roles
            .iter()
            .map(|role| (
                role.source_expression,
                role.loaded_value,
                role.local_stack_slot
            ))
            .collect::<Vec<_>>(),
        vec![
            ("%rdi", "i32 *(%rdi)", "none"),
            ("%rdx", "%r13 = *(%rdx)", "none"),
            ("%rcx", "%r12 = *(%rcx)", "none"),
            ("%r8", "%r8 = *(%r8)", "none"),
            ("%r9", "%r14 = *(%r9)", "none"),
            ("0x10(%rbx)", "%rax", "-0xb58"),
            ("0x18(%rbx)", "%r10", "-0xb48"),
            ("0x20(%rbx)", "%r11", "-0xb50"),
            ("0x28(%rbx)", "%r15", "-0xb40"),
            ("0x30(%rbx)", "i64 *(%r11)", "-0xb78"),
            ("0x38(%rbx)", "f64 *(%r10)", "-0xb80"),
            ("0x40(%rbx)", "%r14", "-0xb68"),
            ("0x48(%rbx)", "%rax", "-0xb70"),
        ],
        "entry prologue register/local-stack loads"
    );
    assert!(
        roles
            .iter()
            .all(|role| role.descriptor != Some(GxtbKfockRecoveredDescriptor::Var728)),
        "var_728h is caller-hidden evidence but not yet a recovered entry load"
    );
}

#[test]
fn get_kfock_post_cluster3_worker_call_contract_records_second_outlined_boundary() {
    let call = gxtb_get_kfock_post_cluster3_worker_call_contract();

    assert_eq!(call.worker, "fcn.0801667b");
    assert_eq!(call.serial_line, 3309);
    assert_eq!(call.fork_line, 3317);
    assert_eq!(call.fork_arg_count, 4);
    assert_eq!(
        call.serial_descriptors,
        &[
            GxtbKfockRecoveredDescriptor::Var798,
            GxtbKfockRecoveredDescriptor::Var4B8,
            GxtbKfockRecoveredDescriptor::IStackD0,
            GxtbKfockRecoveredDescriptor::Var798,
        ],
        "x64 serial call keeps the loop/control descriptor pair and two source descriptors"
    );
    assert_eq!(
        call.fork_descriptors,
        &[
            GxtbKfockRecoveredDescriptor::Var4B8,
            GxtbKfockRecoveredDescriptor::IStackD0,
            GxtbKfockRecoveredDescriptor::Var878,
        ],
        "x64 fork call exposes the three explicit OpenMP payload descriptors"
    );
    assert_eq!(
        call.serial_scalar_args,
        &["auVar69._0_8_", "auVar70._0_8_"],
        "the two vector-state scalar payloads stay unlabeled until worker-body recovery"
    );
    assert_eq!(call.loop_index_slot, "(int64_t)&var_798h + 4");
    assert_eq!(
        call.post_call_loop_increment,
        "var_798h._4_4_ = var_798h._4_4_ + 1"
    );
    assert_eq!(
        call.fork_hidden_stack_args,
        &[GxtbKfockRecoveredStackArg {
            offset: "-0x10",
            value: "(int64_t)&var_798h + 4",
        }],
        "fork path passes the same loop-index slot through the hidden stack"
    );
}

#[test]
fn get_kfock_post_cluster3_worker_math_matches_recovered_body_slice() {
    let scales = gxtb_get_kfock_post_cluster3_worker_scales(2.0).unwrap();

    assert_close(
        scales.diagonal,
        -1.0,
        1.0e-15,
        "fcn.0801667b diagonal -0.5 scale",
    );
    assert_close(
        scales.symmetric_pair,
        -0.5,
        1.0e-15,
        "fcn.0801667b symmetric pair -0.25 scale",
    );
    assert_close(
        scales.vector_pair_pre_sign,
        0.5,
        1.0e-15,
        "fcn.0801667b vector pre-sign +0.25 scale",
    );

    let diagonal = gxtb_get_kfock_post_cluster3_worker_apply_diagonal_scale(-3.0, scales).unwrap();
    assert_close(diagonal, 3.0, 1.0e-15, "fcn.0801667b diagonal value");

    let pair_value =
        gxtb_get_kfock_post_cluster3_worker_symmetric_pair_value(10.0, -2.0, scales).unwrap();
    assert_close(
        pair_value,
        -4.0,
        1.0e-15,
        "fcn.0801667b symmetric pair value",
    );

    assert!(gxtb_get_kfock_post_cluster3_worker_scales(Real::NAN).is_err());
    assert!(
        gxtb_get_kfock_post_cluster3_worker_apply_diagonal_scale(Real::INFINITY, scales).is_err()
    );
    assert!(
        gxtb_get_kfock_post_cluster3_worker_symmetric_pair_value(1.0, Real::NAN, scales).is_err()
    );
}

#[test]
fn get_kfock_post_cluster3_worker_applies_symmetric_matrix_update_to_current_slice() {
    let mut actual = array![
        [2.0, 10.0, -4.0, 8.0],
        [6.0, -3.0, 5.0, 1.0],
        [12.0, -7.0, 4.0, 9.0],
        [-2.0, 3.0, -11.0, -6.0],
    ];

    gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(actual.view_mut(), 2.0)
        .unwrap();

    let expected = array![
        [-2.0, -8.0, -4.0, -3.0],
        [-8.0, 3.0, 1.0, -2.0],
        [-4.0, 1.0, -4.0, 1.0],
        [-3.0, -2.0, 1.0, 6.0],
    ];
    for row in 0..expected.nrows() {
        for col in 0..expected.ncols() {
            assert_close(
                actual[[row, col]],
                expected[[row, col]],
                1.0e-15,
                &format!("fcn.0801667b current-slice update ({row},{col})"),
            );
        }
    }

    let mut nonsquare = Array2::<Real>::zeros((2, 3));
    assert!(
        gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(
            nonsquare.view_mut(),
            1.0,
        )
        .is_err()
    );

    let mut nonfinite = array![[1.0, 2.0], [Real::NAN, 4.0]];
    assert!(
        gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(
            nonfinite.view_mut(),
            1.0,
        )
        .is_err()
    );
}

#[test]
fn get_kfock_post_cluster3_worker_current_slice_view_uses_fixed_index_descriptor_offset() {
    let mut data = (0..80).map(|index| 1.0 + index as Real).collect::<Vec<_>>();
    let descriptor = GxtbKfockPostCluster3WorkerSliceDescriptorInput {
        fixed_index: 5,
        fixed_lower_bound: 3,
        fixed_stride: 16,
        dimension: 4,
        row_stride: 1,
        col_stride: 4,
    };

    {
        let mut view =
            gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut(&mut data, descriptor)
                .unwrap();
        assert_eq!(view.shape(), &[4, 4]);
        assert_close(
            view[[2, 3]],
            1.0 + (32 + 2 + 3 * 4) as Real,
            0.0,
            "fcn.0801667b selected arg4 slice",
        );
        gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(view.view_mut(), 2.0)
            .unwrap();
    }

    assert_close(
        data[32],
        -33.0,
        1.0e-15,
        "fcn.0801667b selected-slice diagonal writeback",
    );
    assert_close(
        data[32 + 1],
        -35.5,
        1.0e-15,
        "fcn.0801667b selected-slice lower writeback",
    );
    assert_close(
        data[32 + 4],
        -35.5,
        1.0e-15,
        "fcn.0801667b selected-slice upper writeback",
    );

    assert!(gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut(
        &mut data,
        GxtbKfockPostCluster3WorkerSliceDescriptorInput {
            fixed_index: 2,
            fixed_lower_bound: 3,
            fixed_stride: 16,
            dimension: 4,
            row_stride: 1,
            col_stride: 4,
        },
    )
    .is_err());
}

#[test]
fn get_kfock_post_cluster3_worker_x64_descriptor_fields_select_and_update_slice() {
    let fields = GxtbKfockPostCluster3WorkerX64DescriptorFields {
        extent: 4,
        second_dim_stride_bytes: 32,
        fixed_dim_lower_bound: 3,
        fixed_dim_stride_bytes: 128,
    };

    let descriptor =
        gxtb_get_kfock_post_cluster3_worker_current_slice_descriptor_from_x64_fields(5, fields)
            .unwrap();
    assert_eq!(
        descriptor,
        GxtbKfockPostCluster3WorkerSliceDescriptorInput {
            fixed_index: 5,
            fixed_lower_bound: 3,
            fixed_stride: 16,
            dimension: 4,
            row_stride: 1,
            col_stride: 4,
        },
        "x64 fcn.0801667b offsets 0x400/0x418/0x420 lower byte strides into the explicit selector"
    );

    let mut data = (0..80).map(|index| 1.0 + index as Real).collect::<Vec<_>>();
    gxtb_get_kfock_post_cluster3_worker_update_from_x64_descriptor_fields(
        &mut data, 5, fields, 2.0,
    )
    .unwrap();

    assert_close(
        data[32],
        -33.0,
        1.0e-15,
        "fcn.0801667b x64-field diagonal writeback",
    );
    assert_close(
        data[33],
        -35.5,
        1.0e-15,
        "fcn.0801667b x64-field lower writeback",
    );
    assert_close(
        data[36],
        -35.5,
        1.0e-15,
        "fcn.0801667b x64-field upper writeback",
    );

    assert!(
        gxtb_get_kfock_post_cluster3_worker_current_slice_descriptor_from_x64_fields(
            5,
            GxtbKfockPostCluster3WorkerX64DescriptorFields {
                extent: 4,
                second_dim_stride_bytes: 30,
                fixed_dim_lower_bound: 3,
                fixed_dim_stride_bytes: 128,
            },
        )
        .is_err()
    );
    assert!(
        gxtb_get_kfock_post_cluster3_worker_current_slice_descriptor_from_x64_fields(
            5,
            GxtbKfockPostCluster3WorkerX64DescriptorFields {
                extent: 0,
                second_dim_stride_bytes: 32,
                fixed_dim_lower_bound: 3,
                fixed_dim_stride_bytes: 128,
            },
        )
        .is_err()
    );
    assert!(
        gxtb_get_kfock_post_cluster3_worker_current_slice_descriptor_from_x64_fields(
            5,
            GxtbKfockPostCluster3WorkerX64DescriptorFields {
                extent: 4,
                second_dim_stride_bytes: 32,
                fixed_dim_lower_bound: 3,
                fixed_dim_stride_bytes: -8,
            },
        )
        .is_err()
    );
}

#[test]
fn get_kfock_outlined_worker_semantic_operations_record_store_tail() {
    let operations = gxtb_get_kfock_outlined_worker_semantic_operations();

    assert_eq!(
        operations
            .iter()
            .map(|operation| operation.name)
            .collect::<Vec<_>>(),
        vec![
            "outlined_worker_same_index_accumulators",
            "outlined_worker_offdiagonal_main_accumulator",
            "outlined_worker_diagonal_store",
            "outlined_worker_offdiagonal_store",
        ],
        "x64 fcn.08016cf2 accumulator and tail store operations"
    );
    assert_eq!(
        operations[0].rust_expression,
        "secondary_accumulator = secondary_term.mul_add(secondary_weight, secondary_accumulator); main_accumulator = (-main_term).mul_add(main_weight, main_accumulator);",
        "same-index branch keeps the fused secondary and negative main accumulators"
    );
    assert!(
        operations[0].evidence_addresses.contains(&"0x1bc5638"),
        "same-index branch keeps the secondary-accumulator FMA evidence"
    );
    assert!(
        operations[0].evidence_addresses.contains(&"0x1bc563e"),
        "same-index branch keeps the negative main-accumulator FMA evidence"
    );
    assert_eq!(
        operations[1].rust_expression,
        "main_accumulator = (-main_term).mul_add(main_weight, main_accumulator);",
        "off-diagonal scalar branch keeps the negative main accumulator"
    );
    assert!(
        operations[1].evidence_addresses.contains(&"0x1bc5a4b"),
        "off-diagonal branch keeps the vfnmadd231sd x64 evidence"
    );
    assert_eq!(
        operations[2].rust_expression,
        "primary = secondary_accumulator.mul_add(diagonal_secondary_weight, primary + primary_weight * main_accumulator);",
        "diagonal store keeps the fused secondary accumulator"
    );
    assert!(
        operations[2].evidence_addresses.contains(&"0x1bc650b"),
        "diagonal store keeps the vfmadd231sd x64 evidence"
    );
    assert_eq!(
        operations[3].rust_expression,
        "primary = primary + primary_weight * main_accumulator; mirror = main_accumulator.mul_add(mirror_weight, mirror);",
        "off-diagonal store keeps the paired mirror update"
    );
    assert!(
        operations[3].evidence_addresses.contains(&"0x1bc653b"),
        "off-diagonal store keeps the vfmadd213sd x64 evidence"
    );
}

#[test]
fn get_kfock_outlined_worker_tail_slot_roles_record_store_inputs() {
    let roles = gxtb_get_kfock_outlined_worker_tail_slot_roles();

    assert_eq!(
        roles
            .iter()
            .map(|role| (role.role, role.local_stack_slot, role.register))
            .collect::<Vec<_>>(),
        vec![
            ("mirror_output_cursor", "-0xa50", "%r14"),
            ("primary_weight_cursor", "-0xa38", "%r9"),
            ("diagonal_compare_index", "-0xa08", "%rdi"),
            ("primary_output_base", "-0xa30", "%r8"),
            ("primary_index", "-0xa00", "%rcx"),
            ("diagonal_secondary_weight_base", "-0xa60", "%rsi"),
            ("mirror_weight_base", "-0xa58", "%rsi"),
        ],
        "x64 fcn.08016cf2 tail stack slots feeding the store helper"
    );
    assert!(
        roles[3].evidence_addresses.contains(&"0x1bc6512"),
        "primary output role must include the diagonal primary store"
    );
    assert!(
        roles[3].evidence_addresses.contains(&"0x1bc652d"),
        "primary output role must include the off-diagonal primary store"
    );
    assert!(
        roles[5].evidence_addresses.contains(&"0x1bc650b"),
        "diagonal secondary weight role must include the fused diagonal add"
    );
    assert!(
        roles[6].evidence_addresses.contains(&"0x1bc6534"),
        "mirror weight role must include the off-diagonal mirror load"
    );
}

#[test]
fn get_kfock_outlined_worker_tail_slot_seed_roles_keep_descriptor_ancestry_explicit() {
    let roles = gxtb_get_kfock_outlined_worker_tail_slot_seed_roles();

    assert_eq!(
        roles
            .iter()
            .map(|role| (role.role, role.local_stack_slot))
            .collect::<Vec<_>>(),
        vec![
            ("primary_output_base", "-0xa30"),
            ("mirror_output_cursor", "-0xa50"),
            ("diagonal_secondary_weight_base", "-0xa60"),
            ("primary_weight_cursor", "-0xa38"),
            ("diagonal_compare_index", "-0xa08"),
            ("primary_index", "-0xa00"),
            ("mirror_weight_base", "-0xa58"),
        ],
        "tail seed roles must follow the generated x64 seed report"
    );
    assert_eq!(
        roles
            .iter()
            .map(|role| role.source_descriptors)
            .collect::<Vec<_>>(),
        vec![
            &[GxtbKfockRecoveredDescriptor::IStackD0][..],
            &[GxtbKfockRecoveredDescriptor::IStackD0][..],
            &[GxtbKfockRecoveredDescriptor::IStackD0][..],
            &[GxtbKfockRecoveredDescriptor::IStackD0][..],
            &[][..],
            &[][..],
            &[GxtbKfockRecoveredDescriptor::IStackD0][..],
        ],
        "proven output and weight bases get iStack_d0 descriptor ancestry"
    );
    assert!(
        roles[0].source_expression.contains("-0xb20"),
        "primary output seed must preserve the recovered iStack_d0 base slot"
    );
    assert_eq!(
        roles[1].source_expression, "primary_output_base + 8",
        "mirror output cursor is seeded from the adjacent primary output cursor"
    );
    assert!(
        roles[3]
            .source_expression
            .contains("iStack_d0 mixed weight base"),
        "primary weight cursor must retain its recovered iStack_d0 descriptor arithmetic"
    );
    assert!(
        roles[6]
            .source_expression
            .contains("iStack_d0 mirror weight base"),
        "mirror weight base must retain its recovered iStack_d0 descriptor arithmetic"
    );
    assert!(
        roles.iter().all(|role| !role
            .source_descriptors
            .contains(&GxtbKfockRecoveredDescriptor::Var728)),
        "Var728 remains caller-hidden only; no tail seed source owns it yet"
    );
}

#[test]
fn get_kfock_outlined_worker_tail_weight_views_apply_recovered_store_offsets() {
    let primary_weight = array![10.0, 11.0, 12.0, 13.0];
    let diagonal_secondary_weight = array![20.0, 21.0, 22.0, 23.0, 24.0];
    let mirror_weight = array![30.0, 31.0, 32.0, 33.0, 34.0];

    let weights = gxtb_get_kfock_outlined_worker_tail_weights_from_views(
        GxtbKfockOutlinedWorkerTailWeightViews {
            primary_weight: primary_weight.view(),
            diagonal_secondary_weight: diagonal_secondary_weight.view(),
            mirror_weight: mirror_weight.view(),
        },
        GxtbKfockOutlinedWorkerTailWeightIndexInput {
            primary_weight_cursor_index: 2,
            primary_register_index: 3,
            mirror_weight_index: 2,
        },
    )
    .unwrap();

    assert_close(
        weights.primary_weight,
        12.0,
        0.0,
        "fcn.08016cf2 tail primary weight cursor",
    );
    assert_close(
        weights.diagonal_secondary_weight,
        24.0,
        0.0,
        "fcn.08016cf2 tail diagonal secondary 0x8 offset",
    );
    assert_close(
        weights.mirror_weight,
        33.0,
        0.0,
        "fcn.08016cf2 tail mirror weight 0x8 offset",
    );

    let err = gxtb_get_kfock_outlined_worker_tail_weights_from_views(
        GxtbKfockOutlinedWorkerTailWeightViews {
            primary_weight: primary_weight.view(),
            diagonal_secondary_weight: diagonal_secondary_weight.view(),
            mirror_weight: array![30.0, 31.0, 32.0].view(),
        },
        GxtbKfockOutlinedWorkerTailWeightIndexInput {
            primary_weight_cursor_index: 2,
            primary_register_index: 3,
            mirror_weight_index: 2,
        },
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("mirror_weight"),
        "tail weight view selector should name the failing recovered operand: {err}"
    );
}

#[test]
fn get_kfock_outlined_worker_accumulators_match_recovered_x64_fma_order() {
    let pair =
        gxtb_get_kfock_outlined_worker_accumulate_pair(1.5, -0.75, 2.25, 0.5, -3.0, 1.25).unwrap();

    assert_close(
        pair.secondary,
        (-3.0_f64).mul_add(1.25, -0.75),
        0.0,
        "same-index fcn.08016cf2 secondary accumulator",
    );
    assert_close(
        pair.main,
        (-2.25_f64).mul_add(0.5, 1.5),
        0.0,
        "same-index fcn.08016cf2 main accumulator",
    );

    let main = gxtb_get_kfock_outlined_worker_accumulate_main(1.5, 2.25, 0.5).unwrap();
    assert_close(
        main,
        (-2.25_f64).mul_add(0.5, 1.5),
        0.0,
        "off-diagonal fcn.08016cf2 main accumulator",
    );
}

#[test]
fn get_kfock_outlined_worker_source_terms_match_recovered_scalar_loop_formulas() {
    let same = gxtb_get_kfock_outlined_worker_same_index_source_terms(
        GxtbKfockOutlinedWorkerSameIndexSourceInput {
            primary_source: 1.4,
            primary_weight: -0.25,
            left_column_scale: 0.8,
            left_source: -1.5,
            right_column_scale: -0.6,
            right_source: 2.25,
            quadratic_column_scale: 0.7,
            quadratic_source: -0.4,
            diagonal_source: 1.2,
            secondary_source: -0.9,
            curvature_scale: 0.5,
        },
    )
    .unwrap();

    let primary_product = 1.4 * -0.25;
    let same_linear = 0.8_f64.mul_add(-1.5, primary_product) + -0.6 * 2.25;
    let same_quadratic = 1.2_f64.mul_add(1.2, 0.7 * -0.4);
    assert_close(
        same.main,
        0.5_f64.mul_add(same_quadratic, same_linear),
        0.0,
        "same-index fcn.08016cf2 recovered main source term",
    );
    assert_close(
        same.secondary,
        (1.2 * 0.5_f64).mul_add(-0.9, primary_product),
        0.0,
        "same-index fcn.08016cf2 recovered secondary source term",
    );

    let offdiag = gxtb_get_kfock_outlined_worker_offdiagonal_source_term(
        GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
            left_column_scale: -1.1,
            left_source: 0.75,
            right_column_scale: 0.3,
            right_source: -2.0,
            mixed_source: 1.25,
            mixed_weight: -0.8,
            quadratic_column_scale: 0.6,
            quadratic_source: -0.5,
            diagonal_source: 1.75,
            curvature_scale: -0.2,
        },
    )
    .unwrap();

    let offdiag_linear = -1.1 * 0.75 + 1.25 * -0.8 + 0.3 * -2.0;
    let offdiag_quadratic = 0.6 * -0.5 + 1.75 * 1.75;
    assert_close(
        offdiag,
        (-0.2_f64).mul_add(offdiag_quadratic, offdiag_linear),
        0.0,
        "off-diagonal fcn.08016cf2 recovered main source term",
    );

    assert!(
        gxtb_get_kfock_outlined_worker_offdiagonal_source_term(
            GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
                diagonal_source: Real::INFINITY,
                ..GxtbKfockOutlinedWorkerOffdiagonalSourceInput::default()
            },
        )
        .is_err(),
        "recovered source-term reducers reject non-finite source values"
    );
}

#[test]
fn get_kfock_outlined_worker_source_operand_roles_pin_scalar_field_loads() {
    let roles = gxtb_get_kfock_outlined_worker_source_operand_roles();
    assert_eq!(
        roles.len(),
        21,
        "same-index has 11 source fields and off-diagonal has 10 source fields"
    );

    let same_fields = [
        "primary_source",
        "primary_weight",
        "left_column_scale",
        "left_source",
        "right_column_scale",
        "right_source",
        "quadratic_column_scale",
        "quadratic_source",
        "diagonal_source",
        "secondary_source",
        "curvature_scale",
    ];
    for field in same_fields {
        let matches: Vec<_> = roles
            .iter()
            .filter(|role| {
                role.branch == GxtbKfockOutlinedWorkerTailBranch::SameIndex && role.field == field
            })
            .collect();
        assert_eq!(
            matches.len(),
            1,
            "same-index source field {field} must have one recovered operand role"
        );
    }

    let offdiag_fields = [
        "left_column_scale",
        "left_source",
        "right_column_scale",
        "right_source",
        "mixed_source",
        "mixed_weight",
        "quadratic_column_scale",
        "quadratic_source",
        "diagonal_source",
        "curvature_scale",
    ];
    for field in offdiag_fields {
        let matches: Vec<_> = roles
            .iter()
            .filter(|role| {
                role.branch == GxtbKfockOutlinedWorkerTailBranch::OffDiagonal && role.field == field
            })
            .collect();
        assert_eq!(
            matches.len(),
            1,
            "off-diagonal source field {field} must have one recovered operand role"
        );
    }

    let same_primary = roles
        .iter()
        .find(|role| {
            role.branch == GxtbKfockOutlinedWorkerTailBranch::SameIndex
                && role.field == "primary_source"
        })
        .unwrap();
    assert_eq!(same_primary.operand_expression, "(%r9,%rsi,8)");
    assert!(same_primary.evidence_addresses.contains(&"0x1bc55f0"));

    let same_secondary = roles
        .iter()
        .find(|role| {
            role.branch == GxtbKfockOutlinedWorkerTailBranch::SameIndex
                && role.field == "secondary_source"
        })
        .unwrap();
    assert_eq!(same_secondary.operand_expression, "0x8(%r15,%rsi,8)");
    assert!(same_secondary.evidence_addresses.contains(&"0x1bc562a"));

    let offdiag_mixed = roles
        .iter()
        .find(|role| {
            role.branch == GxtbKfockOutlinedWorkerTailBranch::OffDiagonal
                && role.field == "mixed_source"
        })
        .unwrap();
    assert_eq!(offdiag_mixed.operand_expression, "0x8(%r9,%rsi,8)");
    assert!(offdiag_mixed.evidence_addresses.contains(&"0x1bc5a1e"));

    let offdiag_curvature = roles
        .iter()
        .find(|role| {
            role.branch == GxtbKfockOutlinedWorkerTailBranch::OffDiagonal
                && role.field == "curvature_scale"
        })
        .unwrap();
    assert_eq!(offdiag_curvature.operand_expression, "%xmm8");
    assert!(offdiag_curvature.evidence_addresses.contains(&"0x1bc5a3f"));
}

#[test]
fn get_kfock_outlined_worker_source_base_roles_pin_pre_loop_backing_slots() {
    let roles = gxtb_get_kfock_outlined_worker_source_base_roles();
    assert_eq!(
        roles.len(),
        19,
        "source-base roles cover reviewed array operands plus non-literal scale bases",
    );

    let same_primary = roles
        .iter()
        .find(|role| {
            role.branch == GxtbKfockOutlinedWorkerTailBranch::SameIndex
                && role.field == "primary_source"
        })
        .unwrap();
    assert_eq!(same_primary.base_register, "%r9");
    assert_eq!(same_primary.base_expression, "-0x930 + row offset");
    assert!(same_primary.evidence_addresses.contains(&"0x1bc55a4"));

    let same_secondary = roles
        .iter()
        .find(|role| {
            role.branch == GxtbKfockOutlinedWorkerTailBranch::SameIndex
                && role.field == "secondary_source"
        })
        .unwrap();
    assert_eq!(same_secondary.base_register, "%r15");
    assert_eq!(same_secondary.base_expression, "-0x928 + row offset");

    let offdiag_mixed_source = roles
        .iter()
        .find(|role| {
            role.branch == GxtbKfockOutlinedWorkerTailBranch::OffDiagonal
                && role.field == "mixed_source"
        })
        .unwrap();
    assert_eq!(offdiag_mixed_source.base_register, "%r9");
    assert_eq!(offdiag_mixed_source.base_expression, "-0x920 + row offset");
    assert!(offdiag_mixed_source
        .evidence_addresses
        .contains(&"0x1bc59b6"));

    let offdiag_mixed_weight = roles
        .iter()
        .find(|role| {
            role.branch == GxtbKfockOutlinedWorkerTailBranch::OffDiagonal
                && role.field == "mixed_weight"
        })
        .unwrap();
    assert_eq!(offdiag_mixed_weight.base_register, "%rdi");
    assert_eq!(
        offdiag_mixed_weight.base_expression,
        "-0x930 + column offset",
    );

    let offdiag_diagonal = roles
        .iter()
        .find(|role| {
            role.branch == GxtbKfockOutlinedWorkerTailBranch::OffDiagonal
                && role.field == "diagonal_source"
        })
        .unwrap();
    assert_eq!(offdiag_diagonal.base_register, "%r15");
    assert_eq!(
        offdiag_diagonal.base_expression,
        "-0x900 + outer-source offset",
    );

    let offdiag_left_scale = roles
        .iter()
        .find(|role| {
            role.branch == GxtbKfockOutlinedWorkerTailBranch::OffDiagonal
                && role.field == "left_column_scale"
        })
        .unwrap();
    assert_eq!(offdiag_left_scale.base_register, "%xmm1");
    assert_eq!(
        offdiag_left_scale.base_expression,
        "-0x910 outer-source scale * var_878",
    );

    let offdiag_right_scale = roles
        .iter()
        .find(|role| {
            role.branch == GxtbKfockOutlinedWorkerTailBranch::OffDiagonal
                && role.field == "right_column_scale"
        })
        .unwrap();
    assert_eq!(offdiag_right_scale.base_register, "%xmm2");
    assert_eq!(
        offdiag_right_scale.base_expression,
        "-0x968 outer-source scale * var_878",
    );

    assert!(
        roles
            .iter()
            .all(|role| !role.base_expression.contains("BO")
                && !role.base_expression.contains("onsite")),
        "source-base roles must stay below unresolved chemistry labels",
    );
}

#[test]
fn get_kfock_outlined_worker_source_base_seed_roles_pin_fan_in_ancestry() {
    let roles = gxtb_get_kfock_outlined_worker_source_base_seed_roles();

    assert_eq!(
        roles.len(),
        6,
        "source-base seed roles cover only fan-in-derived slots with proven ancestry",
    );

    let role_for = |slot: &str| {
        roles
            .iter()
            .find(|role| role.local_stack_slot == slot)
            .unwrap_or_else(|| panic!("missing source-base seed role for {slot}"))
    };

    assert_eq!(
        role_for("-0x9c8").source_descriptors,
        &[GxtbKfockRecoveredDescriptor::IStack8c0],
        "left_source base is traced through hidden fan-in iStack_8c0",
    );
    assert_eq!(
        role_for("-0x9b0").source_descriptors,
        &[GxtbKfockRecoveredDescriptor::IStack800],
        "right_source base is traced through hidden fan-in iStack_800",
    );
    assert_eq!(
        role_for("-0x9d0").source_descriptors,
        &[GxtbKfockRecoveredDescriptor::IStack860],
        "quadratic_source row base is traced through hidden fan-in iStack_860",
    );
    assert_eq!(
        role_for("-0x908").source_descriptors,
        &[GxtbKfockRecoveredDescriptor::IStack860],
        "quadratic_column_scale base is traced through hidden fan-in iStack_860",
    );
    assert_eq!(
        role_for("-0x968").source_descriptors,
        &[GxtbKfockRecoveredDescriptor::IStack8c0],
        "right_column_scale base is traced through hidden fan-in iStack_8c0",
    );
    assert_eq!(
        role_for("-0x910").source_descriptors,
        &[GxtbKfockRecoveredDescriptor::IStack800],
        "left_column_scale base is traced through hidden fan-in iStack_800",
    );
    assert!(
        role_for("-0x968")
            .seed_expression
            .contains("outer-source offset"),
        "source-base seed expression must retain recovered loop-offset semantics",
    );
    assert!(role_for("-0x9c8").evidence_addresses.contains(&"0x1bc52e5"));
    assert!(
        roles.iter().all(|role| !role
            .source_descriptors
            .contains(&GxtbKfockRecoveredDescriptor::Var720)
            && !role
                .source_descriptors
                .contains(&GxtbKfockRecoveredDescriptor::Var728)),
        "mixed output cursor descriptors stay unresolved until a separate slice proves them",
    );
    assert!(
        roles
            .iter()
            .all(|role| !role.seed_expression.contains("BO")
                && !role.seed_expression.contains("onsite")),
        "source-base seed roles must stay below chemistry labels",
    );
}

#[test]
fn get_kfock_outlined_worker_mixed_source_base_seed_roles_pin_descriptor_ancestry() {
    let roles = gxtb_get_kfock_outlined_worker_mixed_source_base_seed_roles();

    assert_eq!(
        roles.len(),
        4,
        "mixed source-base seed roles cover the four non-fan-in cursor bases",
    );

    let role_for = |slot: &str| {
        roles
            .iter()
            .find(|role| role.local_stack_slot == slot)
            .unwrap_or_else(|| panic!("missing mixed source-base seed role for {slot}"))
    };

    assert_eq!(
        role_for("-0x930").source_descriptors,
        &[GxtbKfockRecoveredDescriptor::Var4A8],
        "primary/mixed weight base is traced through the explicit var_4a8 descriptor",
    );
    assert_eq!(
        role_for("-0x920").source_descriptors,
        &[GxtbKfockRecoveredDescriptor::IStackD0],
        "primary/mixed source base is traced through the explicit iStack_d0 descriptor",
    );
    assert_eq!(
        role_for("-0x928").source_descriptors,
        &[
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var720,
        ],
        "secondary-source base is traced through hidden var_760/var_720 descriptor arithmetic",
    );
    assert_eq!(
        role_for("-0x900").source_descriptors,
        &[
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var720,
        ],
        "diagonal-source base is traced through hidden var_760/var_720 descriptor arithmetic",
    );
    assert!(
        role_for("-0x930").seed_expression.contains("var_4a8")
            && role_for("-0x920").seed_expression.contains("iStack_d0")
            && role_for("-0x900")
                .seed_expression
                .contains("var_720/var_760"),
        "mixed source-base seed expressions must name only recovered descriptors",
    );
    assert!(role_for("-0x930").evidence_addresses.contains(&"0x1bc5440"));
    assert!(role_for("-0x928").evidence_addresses.contains(&"0x1bc547b"));
    assert!(
        roles.iter().all(|role| !role
            .source_descriptors
            .contains(&GxtbKfockRecoveredDescriptor::Var728)),
        "Var728 remains caller-hidden only; no mixed source-base seed owns it yet",
    );
    assert!(
        roles
            .iter()
            .all(|role| !role.seed_expression.contains("BO")
                && !role.seed_expression.contains("onsite")),
        "mixed source-base seed roles must stay below chemistry labels",
    );
}

#[test]
fn get_kfock_outlined_worker_source_view_descriptor_roles_merge_base_and_seed_ancestry() {
    let roles = gxtb_get_kfock_outlined_worker_source_view_descriptor_roles();

    assert_eq!(
        roles.len(),
        gxtb_get_kfock_outlined_worker_source_base_roles().len(),
        "source-view descriptor roles should cover every recovered source-base role",
    );

    let role_for = |branch: GxtbKfockOutlinedWorkerTailBranch, field: &str| {
        roles
            .iter()
            .find(|role| role.branch == branch && role.field == field)
            .unwrap_or_else(|| panic!("missing source-view descriptor role for {branch:?}.{field}"))
    };

    let same_primary_source = role_for(
        GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        "primary_source",
    );
    assert_eq!(same_primary_source.local_stack_slot, "-0x930");
    assert_eq!(
        same_primary_source.source_descriptors,
        &[GxtbKfockRecoveredDescriptor::Var4A8],
    );
    assert_eq!(same_primary_source.value_offset_rule, "source_index");

    let same_primary_weight = role_for(
        GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        "primary_weight",
    );
    assert_eq!(same_primary_weight.local_stack_slot, "-0x920");
    assert_eq!(
        same_primary_weight.source_descriptors,
        &[GxtbKfockRecoveredDescriptor::IStackD0],
    );
    assert_eq!(same_primary_weight.value_offset_rule, "source_index + 1");

    let same_left_scale = role_for(
        GxtbKfockOutlinedWorkerTailBranch::SameIndex,
        "left_column_scale",
    );
    assert_eq!(same_left_scale.local_stack_slot, "-0x910");
    assert_eq!(
        same_left_scale.source_descriptors,
        &[GxtbKfockRecoveredDescriptor::IStack800],
    );
    assert_eq!(same_left_scale.value_offset_rule, "outer_source_index");

    let off_mixed_source = role_for(
        GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        "mixed_source",
    );
    assert_eq!(off_mixed_source.local_stack_slot, "-0x920");
    assert_eq!(
        off_mixed_source.source_descriptors,
        &[GxtbKfockRecoveredDescriptor::IStackD0],
    );
    assert_eq!(off_mixed_source.value_offset_rule, "source_index + 1");

    let off_mixed_weight = role_for(
        GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        "mixed_weight",
    );
    assert_eq!(off_mixed_weight.local_stack_slot, "-0x930");
    assert_eq!(
        off_mixed_weight.source_descriptors,
        &[GxtbKfockRecoveredDescriptor::Var4A8],
    );
    assert_eq!(off_mixed_weight.value_offset_rule, "source_index");

    let off_diagonal_source = role_for(
        GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        "diagonal_source",
    );
    assert_eq!(off_diagonal_source.local_stack_slot, "-0x900");
    assert_eq!(
        off_diagonal_source.source_descriptors,
        &[
            GxtbKfockRecoveredDescriptor::Var760,
            GxtbKfockRecoveredDescriptor::Var720,
        ],
    );
    assert_eq!(off_diagonal_source.value_offset_rule, "source_index + 1");

    let off_quadratic_scale = role_for(
        GxtbKfockOutlinedWorkerTailBranch::OffDiagonal,
        "quadratic_column_scale",
    );
    assert_eq!(off_quadratic_scale.local_stack_slot, "-0x908");
    assert_eq!(
        off_quadratic_scale.source_descriptors,
        &[GxtbKfockRecoveredDescriptor::IStack860],
    );
    assert_eq!(off_quadratic_scale.value_offset_rule, "outer_source_index");

    for base_role in gxtb_get_kfock_outlined_worker_source_base_roles() {
        let planned = role_for(base_role.branch, base_role.field);
        assert_eq!(
            planned.base_expression, base_role.base_expression,
            "source-view descriptor plan must preserve recovered base expression for {:?}.{}",
            base_role.branch, base_role.field,
        );
    }
    assert!(
        roles.iter().all(|role| !role
            .source_descriptors
            .contains(&GxtbKfockRecoveredDescriptor::Var728)),
        "source-view descriptor roles still must not promote caller-hidden Var728",
    );
    assert!(
        roles
            .iter()
            .all(|role| !role.base_expression.contains("BO")
                && !role.base_expression.contains("onsite")),
        "source-view descriptor roles remain below chemistry labels",
    );
}

#[test]
fn get_kfock_outlined_worker_fan_in_source_view_cache_uses_pre_worker_vectors() {
    let stage = GxtbKfockRecoveredPreWorkerStage {
        source_stage: GxtbKfockRecoveredSourceStage {
            source_column_count: 1,
            one_based_column: 1,
            var_760_after_line1468: Array2::zeros((2, 2)),
            i_stack_920: Array2::zeros((2, 2)),
            onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
                i_stack_800: array![10.0, 11.0, 12.0, 13.0, 14.0],
                i_stack_860: array![20.0, 21.0, 22.0, 23.0, 24.0],
                i_stack_8c0: array![30.0, 31.0, 32.0, 33.0, 34.0],
            },
            onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
                i_stack_520: array![0.0, 0.0],
                i_stack_580: array![0.0, 0.0],
                i_stack_5e0: array![0.0, 0.0],
            },
        },
        i_stack_c20_after_line2524: Array2::zeros((2, 2)),
    };

    let cache = gxtb_get_kfock_outlined_worker_fan_in_source_view_cache_from_pre_worker_stage(
        &stage, 1, 3, 2,
    )
    .unwrap();

    assert_eq!(cache.row_offset_index, 1);
    assert_eq!(cache.outer_source_index, 3);
    assert_eq!(cache.source_count, 2);
    assert_eq!(cache.left_source_i_stack_8c0.to_vec(), vec![31.0, 32.0]);
    assert_eq!(cache.right_source_i_stack_800.to_vec(), vec![11.0, 12.0]);
    assert_eq!(
        cache.quadratic_source_i_stack_860.to_vec(),
        vec![21.0, 22.0]
    );
    assert_close(
        cache.left_column_scale_i_stack_800,
        6.5,
        0.0,
        "left column scale uses -0x910 iStack_800 outer source times recovered var_878",
    );
    assert_close(
        cache.right_column_scale_i_stack_8c0,
        16.5,
        0.0,
        "right column scale uses -0x968 iStack_8c0 outer source times recovered var_878",
    );
    assert_close(
        cache.quadratic_column_scale_i_stack_860,
        23.0,
        0.0,
        "quadratic column scale uses -0x908 iStack_860 outer source without var_878",
    );

    let row_err = gxtb_get_kfock_outlined_worker_fan_in_source_view_cache_from_pre_worker_stage(
        &stage, 4, 1, 2,
    )
    .unwrap_err();
    assert!(
        row_err.to_string().contains("-0x9c8") && row_err.to_string().contains("row-offset"),
        "row-offset bounds errors should name the recovered fan-in slot: {row_err}",
    );

    let outer_err = gxtb_get_kfock_outlined_worker_fan_in_source_view_cache_from_pre_worker_stage(
        &stage, 0, 9, 1,
    )
    .unwrap_err();
    assert!(
        outer_err.to_string().contains("-0x910") && outer_err.to_string().contains("outer-source"),
        "outer-source bounds errors should name the recovered fan-in slot: {outer_err}",
    );
}

#[test]
fn get_kfock_outlined_worker_source_views_apply_decompiled_operand_offsets() {
    let same_primary_source = array![10.0, 11.0, 12.0];
    let same_primary_weight = array![100.0, 101.0, 102.0, 103.0];
    let same_left_source = array![20.0, 21.0, 22.0];
    let same_right_source = array![30.0, 31.0, 32.0];
    let same_quadratic_source = array![40.0, 41.0, 42.0];
    let same_diagonal_source = array![200.0, 201.0, 202.0, 203.0];
    let same_secondary_source = array![300.0, 301.0, 302.0, 303.0];

    let same = gxtb_get_kfock_outlined_worker_same_index_source_inputs_from_views(
        GxtbKfockOutlinedWorkerSameIndexSourceViews {
            source_count: 3,
            primary_source: same_primary_source.view(),
            primary_weight: same_primary_weight.view(),
            left_column_scale: 0.8,
            left_source: same_left_source.view(),
            right_column_scale: -0.6,
            right_source: same_right_source.view(),
            quadratic_column_scale: 0.7,
            quadratic_source: same_quadratic_source.view(),
            diagonal_source: same_diagonal_source.view(),
            secondary_source: same_secondary_source.view(),
            curvature_scale: 0.5,
        },
    )
    .unwrap();

    assert_eq!(same.len(), 3);
    assert_eq!(
        same[0],
        GxtbKfockOutlinedWorkerSameIndexSourceInput {
            primary_source: 10.0,
            primary_weight: 101.0,
            left_column_scale: 0.8,
            left_source: 20.0,
            right_column_scale: -0.6,
            right_source: 30.0,
            quadratic_column_scale: 0.7,
            quadratic_source: 40.0,
            diagonal_source: 201.0,
            secondary_source: 301.0,
            curvature_scale: 0.5,
        },
        "same-index source view must apply the recovered 0x8 offsets"
    );
    assert_eq!(same[2].primary_source, 12.0);
    assert_eq!(same[2].primary_weight, 103.0);
    assert_eq!(same[2].diagonal_source, 203.0);
    assert_eq!(same[2].secondary_source, 303.0);

    let offdiag_left_source = array![1.0, 2.0, 3.0];
    let offdiag_right_source = array![4.0, 5.0, 6.0];
    let offdiag_mixed_source = array![50.0, 51.0, 52.0, 53.0];
    let offdiag_mixed_weight = array![-1.0, -2.0, -3.0];
    let offdiag_quadratic_source = array![7.0, 8.0, 9.0];
    let offdiag_diagonal_source = array![60.0, 61.0, 62.0, 63.0];

    let offdiag = gxtb_get_kfock_outlined_worker_offdiagonal_source_inputs_from_views(
        GxtbKfockOutlinedWorkerOffdiagonalSourceViews {
            source_count: 3,
            left_column_scale: -1.1,
            left_source: offdiag_left_source.view(),
            right_column_scale: 0.3,
            right_source: offdiag_right_source.view(),
            mixed_source: offdiag_mixed_source.view(),
            mixed_weight: offdiag_mixed_weight.view(),
            quadratic_column_scale: 0.6,
            quadratic_source: offdiag_quadratic_source.view(),
            diagonal_source: offdiag_diagonal_source.view(),
            curvature_scale: -0.2,
        },
    )
    .unwrap();

    assert_eq!(offdiag.len(), 3);
    assert_eq!(
        offdiag[0],
        GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
            left_column_scale: -1.1,
            left_source: 1.0,
            right_column_scale: 0.3,
            right_source: 4.0,
            mixed_source: 51.0,
            mixed_weight: -1.0,
            quadratic_column_scale: 0.6,
            quadratic_source: 7.0,
            diagonal_source: 61.0,
            curvature_scale: -0.2,
        },
        "off-diagonal source view must apply the recovered 0x8 offsets"
    );
    assert_eq!(offdiag[2].mixed_source, 53.0);
    assert_eq!(offdiag[2].diagonal_source, 63.0);

    let short_primary_weight = array![100.0, 101.0, 102.0];
    let err = gxtb_get_kfock_outlined_worker_same_index_source_inputs_from_views(
        GxtbKfockOutlinedWorkerSameIndexSourceViews {
            primary_weight: short_primary_weight.view(),
            ..GxtbKfockOutlinedWorkerSameIndexSourceViews {
                source_count: 3,
                primary_source: same_primary_source.view(),
                primary_weight: same_primary_weight.view(),
                left_column_scale: 0.8,
                left_source: same_left_source.view(),
                right_column_scale: -0.6,
                right_source: same_right_source.view(),
                quadratic_column_scale: 0.7,
                quadratic_source: same_quadratic_source.view(),
                diagonal_source: same_diagonal_source.view(),
                secondary_source: same_secondary_source.view(),
                curvature_scale: 0.5,
            }
        },
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("primary_weight"),
        "undersized recovered offset views should report the failing field: {err}"
    );
}

#[test]
fn get_kfock_outlined_worker_store_pair_matches_recovered_x64_tail_formula() {
    let diagonal =
        gxtb_get_kfock_outlined_worker_store_pair(1.25, None, -0.4, 0.75, 9.0, 2.0, -3.0).unwrap();

    assert_close(
        diagonal.primary,
        (-3.0_f64).mul_add(0.75, 1.25 + -0.4 * 2.0),
        0.0,
        "diagonal fcn.08016cf2 store",
    );
    assert_eq!(
        diagonal.mirror, None,
        "diagonal branch writes only the primary output slot"
    );

    let off_diagonal =
        gxtb_get_kfock_outlined_worker_store_pair(1.25, Some(-0.5), -0.4, 0.75, 1.5, 2.0, -3.0)
            .unwrap();

    assert_close(
        off_diagonal.primary,
        1.25 + -0.4 * 2.0,
        0.0,
        "off-diagonal fcn.08016cf2 primary store",
    );
    assert_close(
        off_diagonal.mirror.unwrap(),
        2.0_f64.mul_add(1.5, -0.5),
        0.0,
        "off-diagonal fcn.08016cf2 mirror store",
    );
}

#[test]
fn get_kfock_outlined_worker_store_tail_updates_explicit_output_slices() {
    let mut primary = array![10.0, 1.25, 30.0, -4.0];
    gxtb_get_kfock_outlined_worker_store_tail(
        primary.view_mut(),
        None,
        1,
        0,
        -0.4,
        0.75,
        9.0,
        2.0,
        -3.0,
    )
    .unwrap();

    assert_close(
        primary[1],
        (-3.0_f64).mul_add(0.75, 1.25 + -0.4 * 2.0),
        0.0,
        "diagonal fcn.08016cf2 primary output slice",
    );
    assert_close(
        primary[0],
        10.0,
        0.0,
        "diagonal fcn.08016cf2 leaves unrelated primary slots unchanged",
    );

    let mut primary = array![10.0, 1.25, 30.0, -4.0];
    let mut mirror = array![0.5, -0.5, 2.5];
    gxtb_get_kfock_outlined_worker_store_tail(
        primary.view_mut(),
        Some(mirror.view_mut()),
        1,
        1,
        -0.4,
        0.75,
        1.5,
        2.0,
        -3.0,
    )
    .unwrap();

    assert_close(
        primary[1],
        1.25 + -0.4 * 2.0,
        0.0,
        "off-diagonal fcn.08016cf2 primary output slice",
    );
    assert_close(
        mirror[1],
        2.0_f64.mul_add(1.5, -0.5),
        0.0,
        "off-diagonal fcn.08016cf2 mirror output slice",
    );
    assert_close(
        mirror[0],
        0.5,
        0.0,
        "off-diagonal fcn.08016cf2 leaves unrelated mirror slots unchanged",
    );
}

#[test]
fn get_kfock_outlined_worker_tail_indices_apply_recovered_output_offsets() {
    let same = gxtb_get_kfock_outlined_worker_tail_indices(GxtbKfockOutlinedWorkerTailIndexInput {
        primary_register_index: 0,
        diagonal_compare_index: 0,
        mirror_cursor_index: 4,
    })
    .unwrap();
    assert_eq!(same.branch, GxtbKfockOutlinedWorkerTailBranch::SameIndex);
    assert_eq!(
        same.primary_output_index, 1,
        "0x8(%r8,%rcx,8) maps raw rcx=0 to element index 1"
    );
    assert_eq!(
        same.mirror_output_index, None,
        "same-index branch does not write the mirror cursor"
    );

    let offdiag =
        gxtb_get_kfock_outlined_worker_tail_indices(GxtbKfockOutlinedWorkerTailIndexInput {
            primary_register_index: 2,
            diagonal_compare_index: 0,
            mirror_cursor_index: 3,
        })
        .unwrap();
    assert_eq!(
        offdiag.branch,
        GxtbKfockOutlinedWorkerTailBranch::OffDiagonal
    );
    assert_eq!(
        offdiag.primary_output_index, 3,
        "off-diagonal primary output keeps the same +1 element offset"
    );
    assert_eq!(
        offdiag.mirror_output_index,
        Some(3),
        "off-diagonal mirror output stores at the recovered cursor"
    );

    let mut primary = array![10.0, 1.25, 30.0, -4.0];
    let applied_same = gxtb_get_kfock_outlined_worker_store_tail_from_recovered_indices(
        primary.view_mut(),
        None,
        GxtbKfockOutlinedWorkerTailIndexInput {
            primary_register_index: 0,
            diagonal_compare_index: 0,
            mirror_cursor_index: 0,
        },
        -0.4,
        0.75,
        9.0,
        2.0,
        -3.0,
    )
    .unwrap();
    assert_eq!(applied_same, same);
    assert_close(
        primary[1],
        (-3.0_f64).mul_add(0.75, 1.25 + -0.4 * 2.0),
        0.0,
        "same-index recovered tail indices drive diagonal writeback",
    );

    let mut primary = array![10.0, 1.25, 30.0, -4.0];
    let mut mirror = array![0.5, -0.5, 2.5, 4.0];
    let applied_offdiag = gxtb_get_kfock_outlined_worker_store_tail_from_recovered_indices(
        primary.view_mut(),
        Some(mirror.view_mut()),
        GxtbKfockOutlinedWorkerTailIndexInput {
            primary_register_index: 2,
            diagonal_compare_index: 0,
            mirror_cursor_index: 3,
        },
        -0.4,
        0.75,
        1.5,
        2.0,
        -3.0,
    )
    .unwrap();
    assert_eq!(applied_offdiag, offdiag);
    assert_close(
        primary[3],
        -4.0 + -0.4 * 2.0,
        0.0,
        "off-diagonal recovered tail indices drive primary writeback",
    );
    assert_close(
        mirror[3],
        2.0_f64.mul_add(1.5, 4.0),
        0.0,
        "off-diagonal recovered tail indices drive mirror writeback",
    );

    assert!(
        gxtb_get_kfock_outlined_worker_store_tail_from_recovered_indices(
            primary.view_mut(),
            None,
            GxtbKfockOutlinedWorkerTailIndexInput {
                primary_register_index: 2,
                diagonal_compare_index: 0,
                mirror_cursor_index: 3,
            },
            -0.4,
            0.75,
            1.5,
            2.0,
            -3.0,
        )
        .is_err(),
        "off-diagonal recovered tail indices require a mirror output view"
    );
}

#[test]
fn get_kfock_outlined_worker_tail_index_sequence_follows_recovered_nested_cursor_order() {
    let slots =
        gxtb_get_kfock_outlined_worker_tail_index_sequence(GxtbKfockOutlinedWorkerTailLoopInput {
            slot_count: 3,
            mirror_cursor_start: 7,
        })
        .unwrap();

    assert_eq!(
        slots.len(),
        9,
        "rcx and rdi both iterate over the slot count"
    );

    let raw_triplets: Vec<_> = slots
        .iter()
        .map(|slot| {
            (
                slot.raw.primary_register_index,
                slot.raw.diagonal_compare_index,
                slot.raw.mirror_cursor_index,
            )
        })
        .collect();
    assert_eq!(
        raw_triplets,
        vec![
            (0, 0, 7),
            (0, 1, 8),
            (0, 2, 9),
            (1, 0, 10),
            (1, 1, 11),
            (1, 2, 12),
            (2, 0, 13),
            (2, 1, 14),
            (2, 2, 15),
        ],
        "tail cursor advances rdi/mirror inside each rcx row before rcx increments",
    );

    assert_eq!(
        slots[0].indices.branch,
        GxtbKfockOutlinedWorkerTailBranch::SameIndex
    );
    assert_eq!(slots[0].indices.primary_output_index, 1);
    assert_eq!(slots[0].indices.mirror_output_index, None);
    assert_eq!(
        slots[1].indices.branch,
        GxtbKfockOutlinedWorkerTailBranch::OffDiagonal
    );
    assert_eq!(slots[1].indices.primary_output_index, 1);
    assert_eq!(slots[1].indices.mirror_output_index, Some(8));
    assert_eq!(
        slots[4].indices.branch,
        GxtbKfockOutlinedWorkerTailBranch::SameIndex
    );
    assert_eq!(slots[8].indices.primary_output_index, 3);
    assert_eq!(slots[8].indices.mirror_output_index, None);

    let empty =
        gxtb_get_kfock_outlined_worker_tail_index_sequence(GxtbKfockOutlinedWorkerTailLoopInput {
            slot_count: 0,
            mirror_cursor_start: 4,
        })
        .unwrap();
    assert!(
        empty.is_empty(),
        "non-positive binary loop bound skips the tail loop"
    );
}

#[test]
fn get_kfock_outlined_worker_slot_helpers_compose_accumulators_and_tail_writeback() {
    let mut primary = array![10.0, 1.25, 30.0];
    let same = gxtb_get_kfock_outlined_worker_store_same_index_slot(
        primary.view_mut(),
        1,
        -0.4,
        0.75,
        1.5,
        -0.75,
        2.25,
        0.5,
        -3.0,
        1.25,
    )
    .unwrap();

    let expected_same_main = (-2.25_f64).mul_add(0.5, 1.5);
    let expected_same_secondary = (-3.0_f64).mul_add(1.25, -0.75);
    assert_close(
        same.main,
        expected_same_main,
        0.0,
        "same-index fcn.08016cf2 composed main accumulator",
    );
    assert_close(
        same.secondary,
        expected_same_secondary,
        0.0,
        "same-index fcn.08016cf2 composed secondary accumulator",
    );
    assert_close(
        primary[1],
        expected_same_secondary.mul_add(0.75, 1.25 + -0.4 * expected_same_main),
        0.0,
        "same-index fcn.08016cf2 composed tail writeback",
    );

    let mut primary = array![10.0, 1.25, 30.0];
    let mut mirror = array![0.5, -0.5, 2.5];
    let offdiag = gxtb_get_kfock_outlined_worker_store_offdiagonal_slot(
        primary.view_mut(),
        mirror.view_mut(),
        1,
        1,
        -0.4,
        1.5,
        1.5,
        2.25,
        0.5,
    )
    .unwrap();

    let expected_offdiag_main = (-2.25_f64).mul_add(0.5, 1.5);
    assert_close(
        offdiag,
        expected_offdiag_main,
        0.0,
        "off-diagonal fcn.08016cf2 composed main accumulator",
    );
    assert_close(
        primary[1],
        1.25 + -0.4 * expected_offdiag_main,
        0.0,
        "off-diagonal fcn.08016cf2 composed primary writeback",
    );
    assert_close(
        mirror[1],
        expected_offdiag_main.mul_add(1.5, -0.5),
        0.0,
        "off-diagonal fcn.08016cf2 composed mirror writeback",
    );
}

#[test]
fn get_kfock_outlined_worker_source_slot_helpers_compose_source_terms_and_writeback() {
    let same_input = GxtbKfockOutlinedWorkerSameIndexSourceInput {
        primary_source: 1.4,
        primary_weight: -0.25,
        left_column_scale: 0.8,
        left_source: -1.5,
        right_column_scale: -0.6,
        right_source: 2.25,
        quadratic_column_scale: 0.7,
        quadratic_source: -0.4,
        diagonal_source: 1.2,
        secondary_source: -0.9,
        curvature_scale: 0.5,
    };
    let same_terms = gxtb_get_kfock_outlined_worker_same_index_source_terms(same_input).unwrap();
    let mut expected_primary = array![10.0, 1.25, 30.0];
    let expected_same = gxtb_get_kfock_outlined_worker_store_same_index_slot(
        expected_primary.view_mut(),
        1,
        -0.4,
        0.75,
        1.5,
        -0.75,
        same_terms.main,
        0.5,
        same_terms.secondary,
        1.25,
    )
    .unwrap();

    let mut actual_primary = array![10.0, 1.25, 30.0];
    let actual_same = gxtb_get_kfock_outlined_worker_store_same_index_source_slot(
        actual_primary.view_mut(),
        1,
        -0.4,
        0.75,
        1.5,
        -0.75,
        same_input,
        0.5,
        1.25,
    )
    .unwrap();

    assert_close(
        actual_same.main,
        expected_same.main,
        0.0,
        "same-index source-slot composed main accumulator",
    );
    assert_close(
        actual_same.secondary,
        expected_same.secondary,
        0.0,
        "same-index source-slot composed secondary accumulator",
    );
    assert_close(
        actual_primary[1],
        expected_primary[1],
        0.0,
        "same-index source-slot composed primary writeback",
    );

    let offdiag_input = GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
        left_column_scale: -1.1,
        left_source: 0.75,
        right_column_scale: 0.3,
        right_source: -2.0,
        mixed_source: 1.25,
        mixed_weight: -0.8,
        quadratic_column_scale: 0.6,
        quadratic_source: -0.5,
        diagonal_source: 1.75,
        curvature_scale: -0.2,
    };
    let offdiag_term =
        gxtb_get_kfock_outlined_worker_offdiagonal_source_term(offdiag_input).unwrap();
    let mut expected_primary = array![10.0, 1.25, 30.0];
    let mut expected_mirror = array![0.5, -0.5, 2.5];
    let expected_offdiag = gxtb_get_kfock_outlined_worker_store_offdiagonal_slot(
        expected_primary.view_mut(),
        expected_mirror.view_mut(),
        1,
        1,
        -0.4,
        1.5,
        1.5,
        offdiag_term,
        0.5,
    )
    .unwrap();

    let mut actual_primary = array![10.0, 1.25, 30.0];
    let mut actual_mirror = array![0.5, -0.5, 2.5];
    let actual_offdiag = gxtb_get_kfock_outlined_worker_store_offdiagonal_source_slot(
        actual_primary.view_mut(),
        actual_mirror.view_mut(),
        1,
        1,
        -0.4,
        1.5,
        1.5,
        offdiag_input,
        0.5,
    )
    .unwrap();

    assert_close(
        actual_offdiag,
        expected_offdiag,
        0.0,
        "off-diagonal source-slot composed main accumulator",
    );
    assert_close(
        actual_primary[1],
        expected_primary[1],
        0.0,
        "off-diagonal source-slot composed primary writeback",
    );
    assert_close(
        actual_mirror[1],
        expected_mirror[1],
        0.0,
        "off-diagonal source-slot composed mirror writeback",
    );
}

#[test]
fn get_kfock_outlined_worker_source_slices_accumulate_before_recovered_tail_writeback() {
    let same_inputs = [
        GxtbKfockOutlinedWorkerSameIndexSourceInput {
            primary_source: 1.4,
            primary_weight: -0.25,
            left_column_scale: 0.8,
            left_source: -1.5,
            right_column_scale: -0.6,
            right_source: 2.25,
            quadratic_column_scale: 0.7,
            quadratic_source: -0.4,
            diagonal_source: 1.2,
            secondary_source: -0.9,
            curvature_scale: 0.5,
        },
        GxtbKfockOutlinedWorkerSameIndexSourceInput {
            primary_source: -0.3,
            primary_weight: 0.6,
            left_column_scale: -0.4,
            left_source: 0.25,
            right_column_scale: 1.1,
            right_source: -0.75,
            quadratic_column_scale: -0.2,
            quadratic_source: 0.9,
            diagonal_source: -1.4,
            secondary_source: 0.35,
            curvature_scale: -0.8,
        },
    ];

    let mut expected_accumulators = GxtbKfockOutlinedWorkerAccumulatorResult {
        main: 1.5,
        secondary: -0.75,
    };
    for input in same_inputs {
        let terms = gxtb_get_kfock_outlined_worker_same_index_source_terms(input).unwrap();
        expected_accumulators = gxtb_get_kfock_outlined_worker_accumulate_pair(
            expected_accumulators.main,
            expected_accumulators.secondary,
            terms.main,
            0.5,
            terms.secondary,
            1.25,
        )
        .unwrap();
    }
    let same_indices = GxtbKfockOutlinedWorkerTailIndexInput {
        primary_register_index: 0,
        diagonal_compare_index: 0,
        mirror_cursor_index: 99,
    };
    let mut expected_primary = array![10.0, 1.25, 30.0, -4.0];
    let expected_tail = gxtb_get_kfock_outlined_worker_store_tail_from_recovered_indices(
        expected_primary.view_mut(),
        None,
        same_indices,
        -0.4,
        0.75,
        0.0,
        expected_accumulators.main,
        expected_accumulators.secondary,
    )
    .unwrap();

    let mut actual_primary = array![10.0, 1.25, 30.0, -4.0];
    let actual_same =
        gxtb_get_kfock_outlined_worker_store_same_index_source_slice_from_recovered_indices(
            actual_primary.view_mut(),
            same_indices,
            -0.4,
            0.75,
            1.5,
            -0.75,
            &same_inputs,
            0.5,
            1.25,
        )
        .unwrap();

    assert_eq!(actual_same.tail_indices, expected_tail);
    assert_close(
        actual_same.accumulators.main,
        expected_accumulators.main,
        0.0,
        "same-index source slice accumulates main term before tail store",
    );
    assert_close(
        actual_same.accumulators.secondary,
        expected_accumulators.secondary,
        0.0,
        "same-index source slice accumulates secondary term before tail store",
    );
    assert_eq!(actual_primary, expected_primary);

    let offdiag_inputs = [
        GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
            left_column_scale: -1.1,
            left_source: 0.75,
            right_column_scale: 0.3,
            right_source: -2.0,
            mixed_source: 1.25,
            mixed_weight: -0.8,
            quadratic_column_scale: 0.6,
            quadratic_source: -0.5,
            diagonal_source: 1.75,
            curvature_scale: -0.2,
        },
        GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
            left_column_scale: 0.45,
            left_source: -1.25,
            right_column_scale: -0.7,
            right_source: 0.5,
            mixed_source: -0.9,
            mixed_weight: 0.4,
            quadratic_column_scale: -1.2,
            quadratic_source: 0.2,
            diagonal_source: -0.6,
            curvature_scale: 0.3,
        },
    ];
    let mut expected_main = 1.5;
    for input in offdiag_inputs {
        let term = gxtb_get_kfock_outlined_worker_offdiagonal_source_term(input).unwrap();
        expected_main =
            gxtb_get_kfock_outlined_worker_accumulate_main(expected_main, term, 0.5).unwrap();
    }
    let offdiag_indices = GxtbKfockOutlinedWorkerTailIndexInput {
        primary_register_index: 2,
        diagonal_compare_index: 0,
        mirror_cursor_index: 3,
    };
    let mut expected_primary = array![10.0, 1.25, 30.0, -4.0];
    let mut expected_mirror = array![0.5, -0.5, 2.5, 4.0];
    let expected_tail = gxtb_get_kfock_outlined_worker_store_tail_from_recovered_indices(
        expected_primary.view_mut(),
        Some(expected_mirror.view_mut()),
        offdiag_indices,
        -0.4,
        0.0,
        1.5,
        expected_main,
        0.0,
    )
    .unwrap();

    let mut actual_primary = array![10.0, 1.25, 30.0, -4.0];
    let mut actual_mirror = array![0.5, -0.5, 2.5, 4.0];
    let actual_offdiag =
        gxtb_get_kfock_outlined_worker_store_offdiagonal_source_slice_from_recovered_indices(
            actual_primary.view_mut(),
            actual_mirror.view_mut(),
            offdiag_indices,
            -0.4,
            1.5,
            1.5,
            &offdiag_inputs,
            0.5,
        )
        .unwrap();

    assert_eq!(actual_offdiag.tail_indices, expected_tail);
    assert_close(
        actual_offdiag.main_accumulator,
        expected_main,
        0.0,
        "off-diagonal source slice accumulates main term before tail store",
    );
    assert_eq!(actual_primary, expected_primary);
    assert_eq!(actual_mirror, expected_mirror);
}

#[test]
fn get_kfock_outlined_worker_expanded_source_slots_apply_recovered_loop_order() {
    let same00_sources = [GxtbKfockOutlinedWorkerSameIndexSourceInput {
        primary_source: 1.4,
        primary_weight: -0.25,
        left_column_scale: 0.8,
        left_source: -1.5,
        right_column_scale: -0.6,
        right_source: 2.25,
        quadratic_column_scale: 0.7,
        quadratic_source: -0.4,
        diagonal_source: 1.2,
        secondary_source: -0.9,
        curvature_scale: 0.5,
    }];
    let off01_sources = [GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
        left_column_scale: -1.1,
        left_source: 0.75,
        right_column_scale: 0.3,
        right_source: -2.0,
        mixed_source: 1.25,
        mixed_weight: -0.8,
        quadratic_column_scale: 0.6,
        quadratic_source: -0.5,
        diagonal_source: 1.75,
        curvature_scale: -0.2,
    }];
    let off10_sources = [
        GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
            left_column_scale: 0.45,
            left_source: -1.25,
            right_column_scale: -0.7,
            right_source: 0.5,
            mixed_source: -0.9,
            mixed_weight: 0.4,
            quadratic_column_scale: -1.2,
            quadratic_source: 0.2,
            diagonal_source: -0.6,
            curvature_scale: 0.3,
        },
        GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
            left_column_scale: -0.15,
            left_source: 0.8,
            right_column_scale: 0.9,
            right_source: -0.35,
            mixed_source: 0.6,
            mixed_weight: -0.25,
            quadratic_column_scale: 0.4,
            quadratic_source: -0.7,
            diagonal_source: 0.55,
            curvature_scale: -0.45,
        },
    ];
    let same11_sources = [GxtbKfockOutlinedWorkerSameIndexSourceInput {
        primary_source: -0.3,
        primary_weight: 0.6,
        left_column_scale: -0.4,
        left_source: 0.25,
        right_column_scale: 1.1,
        right_source: -0.75,
        quadratic_column_scale: -0.2,
        quadratic_source: 0.9,
        diagonal_source: -1.4,
        secondary_source: 0.35,
        curvature_scale: -0.8,
    }];

    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 2,
        mirror_cursor_start: 0,
    };
    let expanded_slots = [
        GxtbKfockOutlinedWorkerExpandedSlot::SameIndex(
            GxtbKfockOutlinedWorkerSameIndexExpandedSlot {
                source_inputs: &same00_sources,
                primary_weight: -0.4,
                diagonal_secondary_weight: 0.75,
                main_accumulator: 0.0,
                secondary_accumulator: 0.0,
                main_weight: 0.5,
                secondary_weight: 1.25,
            },
        ),
        GxtbKfockOutlinedWorkerExpandedSlot::OffDiagonal(
            GxtbKfockOutlinedWorkerOffdiagonalExpandedSlot {
                source_inputs: &off01_sources,
                primary_weight: -0.2,
                mirror_weight: 1.5,
                main_accumulator: 0.1,
                main_weight: 0.75,
            },
        ),
        GxtbKfockOutlinedWorkerExpandedSlot::OffDiagonal(
            GxtbKfockOutlinedWorkerOffdiagonalExpandedSlot {
                source_inputs: &off10_sources,
                primary_weight: 0.3,
                mirror_weight: -0.8,
                main_accumulator: -0.2,
                main_weight: 0.25,
            },
        ),
        GxtbKfockOutlinedWorkerExpandedSlot::SameIndex(
            GxtbKfockOutlinedWorkerSameIndexExpandedSlot {
                source_inputs: &same11_sources,
                primary_weight: 0.6,
                diagonal_secondary_weight: -0.5,
                main_accumulator: 0.25,
                secondary_accumulator: -0.3,
                main_weight: 0.4,
                secondary_weight: -0.6,
            },
        ),
    ];

    let sequence = gxtb_get_kfock_outlined_worker_tail_index_sequence(loop_input).unwrap();
    let mut expected_primary = array![10.0, 1.25, -4.0];
    let mut expected_mirror = array![0.5, -0.5, 2.5, 4.0];
    for (slot, tail_slot) in expanded_slots.iter().zip(sequence.iter()) {
        match slot {
            GxtbKfockOutlinedWorkerExpandedSlot::SameIndex(slot) => {
                gxtb_get_kfock_outlined_worker_store_same_index_source_slice_from_recovered_indices(
                    expected_primary.view_mut(),
                    tail_slot.raw,
                    slot.primary_weight,
                    slot.diagonal_secondary_weight,
                    slot.main_accumulator,
                    slot.secondary_accumulator,
                    slot.source_inputs,
                    slot.main_weight,
                    slot.secondary_weight,
                )
                .unwrap();
            }
            GxtbKfockOutlinedWorkerExpandedSlot::OffDiagonal(slot) => {
                gxtb_get_kfock_outlined_worker_store_offdiagonal_source_slice_from_recovered_indices(
                    expected_primary.view_mut(),
                    expected_mirror.view_mut(),
                    tail_slot.raw,
                    slot.primary_weight,
                    slot.mirror_weight,
                    slot.main_accumulator,
                    slot.source_inputs,
                    slot.main_weight,
                )
                .unwrap();
            }
        }
    }

    let mut actual_primary = array![10.0, 1.25, -4.0];
    let mut actual_mirror = array![0.5, -0.5, 2.5, 4.0];
    let results = gxtb_get_kfock_outlined_worker_apply_expanded_source_slots(
        actual_primary.view_mut(),
        actual_mirror.view_mut(),
        loop_input,
        &expanded_slots,
    )
    .unwrap();

    assert_eq!(results.len(), sequence.len());
    assert_eq!(results[0].tail_indices, sequence[0].indices);
    assert!(results[0].secondary_accumulator.is_some());
    assert_eq!(results[1].tail_indices, sequence[1].indices);
    assert_eq!(results[1].secondary_accumulator, None);
    assert_eq!(results[3].tail_indices, sequence[3].indices);
    assert!(results[3].secondary_accumulator.is_some());
    assert_eq!(actual_primary, expected_primary);
    assert_eq!(actual_mirror, expected_mirror);

    let mismatched = [
        expanded_slots[1],
        expanded_slots[0],
        expanded_slots[2],
        expanded_slots[3],
    ];
    assert!(
        gxtb_get_kfock_outlined_worker_apply_expanded_source_slots(
            actual_primary.view_mut(),
            actual_mirror.view_mut(),
            loop_input,
            &mismatched,
        )
        .is_err(),
        "expanded source slots must follow the recovered branch order",
    );
}

#[test]
fn get_kfock_outlined_worker_source_view_slots_expand_into_recovered_loop_order() {
    let same00_sources = [GxtbKfockOutlinedWorkerSameIndexSourceInput {
        primary_source: 1.4,
        primary_weight: -0.25,
        left_column_scale: 0.8,
        left_source: -1.5,
        right_column_scale: -0.6,
        right_source: 2.25,
        quadratic_column_scale: 0.7,
        quadratic_source: -0.4,
        diagonal_source: 1.2,
        secondary_source: -0.9,
        curvature_scale: 0.5,
    }];
    let off01_sources = [GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
        left_column_scale: -1.1,
        left_source: 0.75,
        right_column_scale: 0.3,
        right_source: -2.0,
        mixed_source: 1.25,
        mixed_weight: -0.8,
        quadratic_column_scale: 0.6,
        quadratic_source: -0.5,
        diagonal_source: 1.75,
        curvature_scale: -0.2,
    }];
    let off10_sources = [
        GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
            left_column_scale: 0.45,
            left_source: -1.25,
            right_column_scale: -0.7,
            right_source: 0.5,
            mixed_source: -0.9,
            mixed_weight: 0.4,
            quadratic_column_scale: -1.2,
            quadratic_source: 0.2,
            diagonal_source: -0.6,
            curvature_scale: 0.3,
        },
        GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
            left_column_scale: 0.45,
            left_source: 0.8,
            right_column_scale: -0.7,
            right_source: -0.35,
            mixed_source: 0.6,
            mixed_weight: -0.25,
            quadratic_column_scale: -1.2,
            quadratic_source: -0.7,
            diagonal_source: 0.55,
            curvature_scale: 0.3,
        },
    ];
    let same11_sources = [GxtbKfockOutlinedWorkerSameIndexSourceInput {
        primary_source: -0.3,
        primary_weight: 0.6,
        left_column_scale: -0.4,
        left_source: 0.25,
        right_column_scale: 1.1,
        right_source: -0.75,
        quadratic_column_scale: -0.2,
        quadratic_source: 0.9,
        diagonal_source: -1.4,
        secondary_source: 0.35,
        curvature_scale: -0.8,
    }];

    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 2,
        mirror_cursor_start: 0,
    };
    let expanded_slots = [
        GxtbKfockOutlinedWorkerExpandedSlot::SameIndex(
            GxtbKfockOutlinedWorkerSameIndexExpandedSlot {
                source_inputs: &same00_sources,
                primary_weight: -0.4,
                diagonal_secondary_weight: 0.75,
                main_accumulator: 0.0,
                secondary_accumulator: 0.0,
                main_weight: 0.5,
                secondary_weight: 1.25,
            },
        ),
        GxtbKfockOutlinedWorkerExpandedSlot::OffDiagonal(
            GxtbKfockOutlinedWorkerOffdiagonalExpandedSlot {
                source_inputs: &off01_sources,
                primary_weight: -0.2,
                mirror_weight: 1.5,
                main_accumulator: 0.1,
                main_weight: 0.75,
            },
        ),
        GxtbKfockOutlinedWorkerExpandedSlot::OffDiagonal(
            GxtbKfockOutlinedWorkerOffdiagonalExpandedSlot {
                source_inputs: &off10_sources,
                primary_weight: 0.3,
                mirror_weight: -0.8,
                main_accumulator: -0.2,
                main_weight: 0.25,
            },
        ),
        GxtbKfockOutlinedWorkerExpandedSlot::SameIndex(
            GxtbKfockOutlinedWorkerSameIndexExpandedSlot {
                source_inputs: &same11_sources,
                primary_weight: 0.6,
                diagonal_secondary_weight: -0.5,
                main_accumulator: 0.25,
                secondary_accumulator: -0.3,
                main_weight: 0.4,
                secondary_weight: -0.6,
            },
        ),
    ];
    let mut expected_primary = array![10.0, 1.25, -4.0];
    let mut expected_mirror = array![0.5, -0.5, 2.5, 4.0];
    let expected_results = gxtb_get_kfock_outlined_worker_apply_expanded_source_slots(
        expected_primary.view_mut(),
        expected_mirror.view_mut(),
        loop_input,
        &expanded_slots,
    )
    .unwrap();

    let same00_primary_source = array![1.4];
    let same00_primary_weight = array![99.0, -0.25];
    let same00_left_source = array![-1.5];
    let same00_right_source = array![2.25];
    let same00_quadratic_source = array![-0.4];
    let same00_diagonal_source = array![99.0, 1.2];
    let same00_secondary_source = array![99.0, -0.9];
    let off01_left_source = array![0.75];
    let off01_right_source = array![-2.0];
    let off01_mixed_source = array![99.0, 1.25];
    let off01_mixed_weight = array![-0.8];
    let off01_quadratic_source = array![-0.5];
    let off01_diagonal_source = array![99.0, 1.75];
    let off10_left_source = array![-1.25, 0.8];
    let off10_right_source = array![0.5, -0.35];
    let off10_mixed_source = array![99.0, -0.9, 0.6];
    let off10_mixed_weight = array![0.4, -0.25];
    let off10_quadratic_source = array![0.2, -0.7];
    let off10_diagonal_source = array![99.0, -0.6, 0.55];
    let same11_primary_source = array![-0.3];
    let same11_primary_weight = array![99.0, 0.6];
    let same11_left_source = array![0.25];
    let same11_right_source = array![-0.75];
    let same11_quadratic_source = array![0.9];
    let same11_diagonal_source = array![99.0, -1.4];
    let same11_secondary_source = array![99.0, 0.35];
    let primary_weight = array![-0.4, -0.2, 0.3, 0.6];
    let diagonal_secondary_weight = array![99.0, 0.75, -0.5];
    let mirror_weight = array![99.0, 1.5, -0.8];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: primary_weight.view(),
        diagonal_secondary_weight: diagonal_secondary_weight.view(),
        mirror_weight: mirror_weight.view(),
    };
    let source_view_slots = [
        GxtbKfockOutlinedWorkerSourceViewSlot::SameIndex(
            GxtbKfockOutlinedWorkerSameIndexSourceViewSlot {
                source_views: GxtbKfockOutlinedWorkerSameIndexSourceViews {
                    source_count: 1,
                    primary_source: same00_primary_source.view(),
                    primary_weight: same00_primary_weight.view(),
                    left_column_scale: 0.8,
                    left_source: same00_left_source.view(),
                    right_column_scale: -0.6,
                    right_source: same00_right_source.view(),
                    quadratic_column_scale: 0.7,
                    quadratic_source: same00_quadratic_source.view(),
                    diagonal_source: same00_diagonal_source.view(),
                    secondary_source: same00_secondary_source.view(),
                    curvature_scale: 0.5,
                },
                tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                    primary_weight_cursor_index: 0,
                    primary_register_index: 0,
                    mirror_weight_index: usize::MAX,
                },
                main_accumulator: 0.0,
                secondary_accumulator: 0.0,
                main_weight: 0.5,
                secondary_weight: 1.25,
            },
        ),
        GxtbKfockOutlinedWorkerSourceViewSlot::OffDiagonal(
            GxtbKfockOutlinedWorkerOffdiagonalSourceViewSlot {
                source_views: GxtbKfockOutlinedWorkerOffdiagonalSourceViews {
                    source_count: 1,
                    left_column_scale: -1.1,
                    left_source: off01_left_source.view(),
                    right_column_scale: 0.3,
                    right_source: off01_right_source.view(),
                    mixed_source: off01_mixed_source.view(),
                    mixed_weight: off01_mixed_weight.view(),
                    quadratic_column_scale: 0.6,
                    quadratic_source: off01_quadratic_source.view(),
                    diagonal_source: off01_diagonal_source.view(),
                    curvature_scale: -0.2,
                },
                tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                    primary_weight_cursor_index: 1,
                    primary_register_index: 0,
                    mirror_weight_index: 0,
                },
                main_accumulator: 0.1,
                main_weight: 0.75,
            },
        ),
        GxtbKfockOutlinedWorkerSourceViewSlot::OffDiagonal(
            GxtbKfockOutlinedWorkerOffdiagonalSourceViewSlot {
                source_views: GxtbKfockOutlinedWorkerOffdiagonalSourceViews {
                    source_count: 2,
                    left_column_scale: 0.45,
                    left_source: off10_left_source.view(),
                    right_column_scale: -0.7,
                    right_source: off10_right_source.view(),
                    mixed_source: off10_mixed_source.view(),
                    mixed_weight: off10_mixed_weight.view(),
                    quadratic_column_scale: -1.2,
                    quadratic_source: off10_quadratic_source.view(),
                    diagonal_source: off10_diagonal_source.view(),
                    curvature_scale: 0.3,
                },
                tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                    primary_weight_cursor_index: 2,
                    primary_register_index: 1,
                    mirror_weight_index: 1,
                },
                main_accumulator: -0.2,
                main_weight: 0.25,
            },
        ),
        GxtbKfockOutlinedWorkerSourceViewSlot::SameIndex(
            GxtbKfockOutlinedWorkerSameIndexSourceViewSlot {
                source_views: GxtbKfockOutlinedWorkerSameIndexSourceViews {
                    source_count: 1,
                    primary_source: same11_primary_source.view(),
                    primary_weight: same11_primary_weight.view(),
                    left_column_scale: -0.4,
                    left_source: same11_left_source.view(),
                    right_column_scale: 1.1,
                    right_source: same11_right_source.view(),
                    quadratic_column_scale: -0.2,
                    quadratic_source: same11_quadratic_source.view(),
                    diagonal_source: same11_diagonal_source.view(),
                    secondary_source: same11_secondary_source.view(),
                    curvature_scale: -0.8,
                },
                tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                    primary_weight_cursor_index: 3,
                    primary_register_index: 1,
                    mirror_weight_index: usize::MAX,
                },
                main_accumulator: 0.25,
                secondary_accumulator: -0.3,
                main_weight: 0.4,
                secondary_weight: -0.6,
            },
        ),
    ];

    let mut actual_primary = array![10.0, 1.25, -4.0];
    let mut actual_mirror = array![0.5, -0.5, 2.5, 4.0];
    let actual_results = gxtb_get_kfock_outlined_worker_apply_source_view_slots(
        actual_primary.view_mut(),
        actual_mirror.view_mut(),
        loop_input,
        tail_weight_views.clone(),
        &source_view_slots,
    )
    .unwrap();

    assert_eq!(actual_results, expected_results);
    assert_eq!(actual_primary, expected_primary);
    assert_eq!(actual_mirror, expected_mirror);

    let mismatched = [
        source_view_slots[1].clone(),
        source_view_slots[0].clone(),
        source_view_slots[2].clone(),
        source_view_slots[3].clone(),
    ];
    assert!(
        gxtb_get_kfock_outlined_worker_apply_source_view_slots(
            actual_primary.view_mut(),
            actual_mirror.view_mut(),
            loop_input,
            tail_weight_views.clone(),
            &mismatched,
        )
        .is_err(),
        "source-view slots must follow the recovered branch order",
    );

    let bad_primary_slot = match source_view_slots[0].clone() {
        GxtbKfockOutlinedWorkerSourceViewSlot::SameIndex(mut slot) => {
            slot.tail_weight_indices = GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 1,
                mirror_weight_index: usize::MAX,
            };
            GxtbKfockOutlinedWorkerSourceViewSlot::SameIndex(slot)
        }
        GxtbKfockOutlinedWorkerSourceViewSlot::OffDiagonal(_) => {
            unreachable!("first recovered source-view slot is same-index")
        }
    };
    let bad_primary_register = [
        bad_primary_slot,
        source_view_slots[1].clone(),
        source_view_slots[2].clone(),
        source_view_slots[3].clone(),
    ];
    let err = gxtb_get_kfock_outlined_worker_apply_source_view_slots(
        actual_primary.view_mut(),
        actual_mirror.view_mut(),
        loop_input,
        tail_weight_views,
        &bad_primary_register,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("primary_register_index"),
        "source-view composition must bind tail weights to recovered rcx: {err}",
    );
}

#[test]
fn mfx_ofx_dense_fock_default_constructor_uses_recovered_exchange_tables() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let expected_gamma =
        GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();
    let expected_lambda =
        GxtbOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();

    let direct =
        GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();

    assert_close(
        direct.mfx().gamma()[[1, 4]],
        expected_gamma.gamma()[[1, 4]],
        1.0e-15,
        "combined dense exchange MFX gamma with recovered defaults",
    );
    assert_close(
        direct.ofx().lambda()[[1, 2]],
        expected_lambda.lambda()[[1, 2]],
        1.0e-16,
        "combined dense exchange OFX Lambda with recovered defaults",
    );
    assert_close(
        direct.term_weights().mfx,
        1.0,
        0.0,
        "combined dense exchange keeps SI Sec. 1.15 MFX active",
    );
    assert_close(
        direct.term_weights().ofx,
        1.0,
        0.0,
        "combined dense exchange keeps SI Sec. 1.16 OFX active",
    );
    assert_close(
        direct.term_weights().recovered_kfock_hadamard,
        GXTB_EXCHANGE_BINARY_INACTIVE_RECOVERED_KFOCK_HADAMARD_SCALE,
        0.0,
        "recovered get_kfock Hadamard correction is explicit but zero-scaled until source producers are wired",
    );

    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let positions = model.positions_from_structure(&structure).unwrap();
    let translations = array![[0.0, 0.0, 0.0]];
    let coordination_numbers = GxtbCoordinationNumberInput {
        eeqbc: &[0.0, 0.0, 0.0],
        qvszp: &[0.0, 0.0, 0.0],
        internal: &[0.0, 0.0, 0.0],
        d4s_rev: &[0.0, 0.0, 0.0],
    };
    let state = model
        .pre_scf_state(
            positions.view(),
            translations.view(),
            coordination_numbers,
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
        )
        .unwrap();
    let from_model = model
        .mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(&structure, &basis, &state)
        .unwrap();

    assert_close(
        from_model.mfx().gamma()[[4, 1]],
        expected_gamma.gamma()[[4, 1]],
        1.0e-15,
        "model combined dense exchange MFX gamma with recovered defaults",
    );
    assert_close(
        from_model.ofx().lambda()[[1, 2]],
        expected_lambda.lambda()[[1, 2]],
        1.0e-16,
        "model combined dense exchange OFX Lambda with recovered defaults",
    );
}

#[test]
fn bocorr_damping_from_tables_uses_recovered_constructor_defaults() {
    let structure = water_structure();

    let damping = gxtb_bocorr_damping_matrix_from_tables(&structure).unwrap();

    assert_close(damping[[0, 0]], 0.0, 0.0, "BO table damping diagonal");
    assert_close(
        damping[[1, 0]],
        -0.011_813_968_199_354_279,
        1.0e-17,
        "BO table damping O-H from x64 R0/cscale/crad/erf-scalar defaults",
    );
    assert_close(
        damping[[2, 0]],
        -0.011_813_968_199_354_279,
        1.0e-17,
        "BO table damping symmetric O-H geometry",
    );
    assert_close(
        damping[[2, 1]],
        -0.005_889_867_811_469_779,
        1.0e-18,
        "BO table damping H-H from x64 R0/cscale/crad/erf-scalar defaults",
    );
    assert_close(
        damping[[0, 1]],
        damping[[1, 0]],
        0.0,
        "BO table damping symmetric writeback",
    );
}

#[test]
fn bocorr_periodic_table_wrapper_with_central_translation_matches_0d_tables() {
    let structure = water_structure();
    let translations = array![[0.0, 0.0, 0.0]];

    let periodic =
        gxtb_bocorr_damping_matrix_periodic_images_from_tables(&structure, translations.view())
            .unwrap();
    let finite = gxtb_bocorr_damping_matrix_from_tables(&structure).unwrap();

    for ((iat, jat), &value) in periodic.indexed_iter() {
        assert_close(
            value,
            finite[[iat, jat]],
            1.0e-17,
            &format!("table-backed periodic BO central image ({iat},{jat})"),
        );
    }
}

#[test]
fn bocorr_damping_matrix_matches_decompiled_get_gbocorr_0d_formula() {
    let positions = array![[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let reference_distances = array![[0.0, 1.2, 1.3], [1.2, 0.0, 1.0], [1.3, 1.0, 0.0]];
    let pair_strength = array![[0.0, 2.0, 1.5], [2.0, 0.0, 0.9], [1.5, 0.9, 0.0]];
    let pair_width = array![[1.0, 0.5, 0.4], [0.5, 1.0, 0.7], [0.4, 0.7, 1.0]];

    let damping = gxtb_bocorr_damping_matrix(
        positions.view(),
        reference_distances.view(),
        pair_strength.view(),
        pair_width.view(),
        0.8,
    )
    .unwrap();

    assert_close(damping[[0, 0]], 0.0, 0.0, "BO correction diagonal");
    assert_close(
        damping[[1, 0]],
        0.650_874_005_204_417_3,
        1.0e-15,
        "BO correction 0D pair 1-0 follows 0.5*cscale*(1+erf(-kq*(R-R0)/crad))",
    );
    assert_close(
        damping[[2, 0]],
        1.202_892_068_135_944_5,
        1.0e-15,
        "BO correction 0D pair 2-0 with distance below R0",
    );
    assert_close(
        damping[[2, 1]],
        0.109_909_241_859_544_8,
        1.0e-15,
        "BO correction 0D pair 2-1",
    );
    assert_close(
        damping[[0, 1]],
        damping[[1, 0]],
        0.0,
        "BO correction symmetric writeback 0-1",
    );
    assert_close(
        damping[[0, 2]],
        damping[[2, 0]],
        0.0,
        "BO correction symmetric writeback 0-2",
    );
    assert_close(
        damping[[1, 2]],
        damping[[2, 1]],
        0.0,
        "BO correction symmetric writeback 1-2",
    );
}

#[test]
fn bocorr_periodic_images_with_central_translation_reduce_to_0d_formula() {
    let positions = array![[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let reference_distances = array![[0.0, 1.2, 1.3], [1.2, 0.0, 1.0], [1.3, 1.0, 0.0]];
    let pair_strength = array![[0.4, 2.0, 1.5], [2.0, 0.6, 0.9], [1.5, 0.9, 0.8]];
    let pair_width = array![[0.9, 0.5, 0.4], [0.5, 1.1, 0.7], [0.4, 0.7, 1.2]];
    let translations = array![[0.0, 0.0, 0.0]];

    let periodic = gxtb_bocorr_damping_matrix_periodic_images(
        positions.view(),
        translations.view(),
        reference_distances.view(),
        pair_strength.view(),
        pair_width.view(),
        0.8,
    )
    .unwrap();
    let finite = gxtb_bocorr_damping_matrix(
        positions.view(),
        reference_distances.view(),
        pair_strength.view(),
        pair_width.view(),
        0.8,
    )
    .unwrap();

    for ((iat, jat), &value) in periodic.indexed_iter() {
        assert_close(
            value,
            finite[[iat, jat]],
            1.0e-15,
            &format!("periodic BO central image reduces to 0D ({iat},{jat})"),
        );
    }
}

#[test]
fn bocorr_periodic_images_sum_offsite_and_self_image_terms() {
    let positions = array![[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]];
    let reference_distances = array![[0.0, 1.2], [1.2, 0.0]];
    let pair_strength = array![[0.4, 2.0], [2.0, 0.6]];
    let pair_width = array![[0.9, 0.5], [0.5, 1.1]];
    let translations = array![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]];
    let kq = 0.8;
    let damp = |distance: Real, reference: Real, strength: Real, width: Real| {
        0.5 * strength * (1.0 + libm::erf(-kq * (distance - reference) / width))
    };

    let periodic = gxtb_bocorr_damping_matrix_periodic_images(
        positions.view(),
        translations.view(),
        reference_distances.view(),
        pair_strength.view(),
        pair_width.view(),
        kq,
    )
    .unwrap();

    let offsite = damp(1.4, 1.2, 2.0, 0.5) + damp(0.6, 1.2, 2.0, 0.5) + damp(3.4, 1.2, 2.0, 0.5);
    let self_0 = 2.0 * damp(2.0, 0.0, 0.4, 0.9);
    let self_1 = 2.0 * damp(2.0, 0.0, 0.6, 1.1);

    assert_close(
        periodic[[0, 1]],
        offsite,
        1.0e-15,
        "periodic BO offsite pair sums central and translated images",
    );
    assert_close(
        periodic[[1, 0]],
        offsite,
        1.0e-15,
        "periodic BO offsite symmetric image sum",
    );
    assert_close(
        periodic[[0, 0]],
        self_0,
        1.0e-15,
        "periodic BO self-image damping for atom 0 skips only central self",
    );
    assert_close(
        periodic[[1, 1]],
        self_1,
        1.0e-15,
        "periodic BO self-image damping for atom 1 skips only central self",
    );
}
