use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use tb::xtb::gxtb;

use mctc::env::Real;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::{array, Array1, Array2, Array3, Array4, ArrayView1};
use tb::audit::binary::exchange::{gxtb_eq155_released_binary_shell_class_fixture_panel, gxtb_get_gons_wrapper_contract, gxtb_get_gons_write_completed_source_fields, gxtb_get_gons_zero_and_write_completed_source_fields, gxtb_get_kfock_ao_fock_cache_delta, gxtb_get_kfock_ao_fock_cache_delta_summary, gxtb_get_kfock_apply_cluster2_post_hadamard_copy_and_zero, gxtb_get_kfock_apply_cluster3_post_hadamard_symmetric_source_sequence, gxtb_get_kfock_apply_onsite_fx_observed_sp_target_update, gxtb_get_kfock_apply_onsite_ri_observed_p_diagonal_target_update, gxtb_get_kfock_atom_bond_order_scale_descriptor_contract, gxtb_get_kfock_dense_exchange_product_source_handoff_contract, gxtb_get_kfock_dense_exchange_product_source_residual_from_loop_entry, gxtb_get_kfock_descriptor_square_prefix_view, gxtb_get_kfock_hadamard_alias_closure_from_density_overlap, gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage, gxtb_get_kfock_hadamard_cluster2_current_exchange_source_view, gxtb_get_kfock_hadamard_cluster3_current_density_source_view, gxtb_get_kfock_hadamard_cluster_add, gxtb_get_kfock_hadamard_cluster_add_from_released_descriptors, gxtb_get_kfock_hadamard_cluster_from_released_descriptors, gxtb_get_kfock_hadamard_complete_sources_from_released_aliases, gxtb_get_kfock_hadamard_descriptor_sources_from_released_aliases, gxtb_get_kfock_hadamard_released_scale_source_labels, gxtb_get_kfock_hadamard_source_aliases, gxtb_get_kfock_onsite_fx_source_fields, gxtb_get_kfock_onsite_fx_source_vectors_from_released_producers, gxtb_get_kfock_outlined_worker_accumulate_main, gxtb_get_kfock_outlined_worker_accumulate_pair, gxtb_get_kfock_outlined_worker_apply_source_view_slots, gxtb_get_kfock_outlined_worker_call_scalars, gxtb_get_kfock_outlined_worker_call_state_from_pre_worker_stage, gxtb_get_kfock_outlined_worker_fan_in_from_pre_worker_stage, gxtb_get_kfock_outlined_worker_flow, gxtb_get_kfock_outlined_worker_offdiagonal_source_inputs_from_views, gxtb_get_kfock_outlined_worker_offdiagonal_source_term, gxtb_get_kfock_outlined_worker_same_index_source_inputs_from_views, gxtb_get_kfock_outlined_worker_same_index_source_terms, gxtb_get_kfock_outlined_worker_store_offdiagonal_slot, gxtb_get_kfock_outlined_worker_store_offdiagonal_source_slot, gxtb_get_kfock_outlined_worker_store_pair, gxtb_get_kfock_outlined_worker_store_same_index_slot, gxtb_get_kfock_outlined_worker_store_same_index_source_slot, gxtb_get_kfock_outlined_worker_store_tail, gxtb_get_kfock_outlined_worker_store_tail_from_released_indices, gxtb_get_kfock_outlined_worker_tail_indices, gxtb_get_kfock_outlined_worker_tail_weights_from_views, gxtb_get_kfock_post_cluster3_ao_cache_update_contract, gxtb_get_kfock_post_cluster3_worker_apply_diagonal_scale, gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update, gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut, gxtb_get_kfock_post_cluster3_worker_scales, gxtb_get_kfock_post_cluster3_worker_symmetric_pair_value, gxtb_get_kfock_post_cluster3_worker_update_from_x64_descriptor_fields, gxtb_get_kfock_recover_dense_exchange_product_source_from_loop_entry, gxtb_get_kfock_replay_post_third_onsite_ri_sequence, gxtb_get_kfock_shell_scale_arg4_descriptor_from_square_prefix_layout, gxtb_get_kfock_shell_scale_arg4_view, gxtb_get_kfock_spin_scale_placement, gxtb_get_kfock_third_onsite_ri_propagation_from_cache290, gxtb_get_kfock_third_onsite_ri_propagation_from_cache290_for_nspin, gxtb_get_kfock_third_onsite_ri_propagation_from_shell_charges, gxtb_kfock_alias_inputs_from_descriptors, gxtb_kfock_cluster1_bo_from_density_overlap, gxtb_kfock_cluster1_bo_then_onsite_from_density_overlap, gxtb_kfock_cluster1_onsite_from_density_overlap, gxtb_kfock_cluster1_onsite_fx_from_density_overlap, gxtb_kfock_cluster1_onsite_ri_from_density_overlap, gxtb_kfock_compare_onsite_fx_x6_to_eq155_lambda, gxtb_kfock_complete_sources_from_callsite, gxtb_kfock_dense_handoff_density_overlap_s_callsite_x64_sym, gxtb_kfock_dense_handoff_fold3_post_sym, gxtb_kfock_dense_handoff_fold3_product_sym, gxtb_kfock_dense_handoff_stage_product_sym, gxtb_kfock_dense_handoff_stage_sym, gxtb_kfock_dense_handoff_sym, gxtb_kfock_dense_loop_entry_global_source_producer_sym, gxtb_kfock_dense_loop_entry_stage, gxtb_kfock_descriptor_producer_tracklist, gxtb_kfock_descriptor_producer_unresolved_tracklist, gxtb_kfock_eq153_gamma_density_product_source_from_ao_gamma, gxtb_kfock_fold3, gxtb_kfock_fold3_caches, gxtb_kfock_fold3_complete, gxtb_kfock_fold3_density_overlap_factor, gxtb_kfock_fold3_density_overlap_s, gxtb_kfock_fold3_density_overlap_s_callsite, gxtb_kfock_fold3_density_overlap_s_complete, gxtb_kfock_fold3_matrices, gxtb_kfock_fold3_matrices_complete, gxtb_kfock_fold3_post, gxtb_kfock_fold3_post_caches, gxtb_kfock_fold3_post_caches_x64, gxtb_kfock_fold3_post_density_overlap_factor, gxtb_kfock_fold3_post_density_overlap_factor_x64, gxtb_kfock_fold3_post_density_overlap_s, gxtb_kfock_fold3_post_density_overlap_s_callsite, gxtb_kfock_fold3_post_density_overlap_s_callsite_x64, gxtb_kfock_fold3_post_density_overlap_s_complete, gxtb_kfock_fold3_post_density_overlap_s_complete_x64, gxtb_kfock_fold3_post_density_overlap_s_x64, gxtb_kfock_fold3_post_matrices, gxtb_kfock_fold3_post_matrices_complete, gxtb_kfock_fold3_post_matrices_complete_x64, gxtb_kfock_fold3_post_matrices_x64, gxtb_kfock_fold3_post_x64, gxtb_kfock_global_upstream_element_shell_source_producer_product_source, gxtb_kfock_global_upstream_element_shell_source_producer_rules, gxtb_kfock_hadamard_add_aliases, gxtb_kfock_hadamard_add_aliases_labeled_scales, gxtb_kfock_hadamard_add_aliases_scaled, gxtb_kfock_hadamard_add_complete, gxtb_kfock_hadamard_add_complete_scaled, gxtb_kfock_hadamard_sources_complete, gxtb_kfock_observed_bo_onsite_from_sources, gxtb_kfock_observed_onsite_from_sources, gxtb_kfock_observed_onsite_target_update, gxtb_kfock_parameter_table_from_element_shell_rules, gxtb_kfock_post3_slice_desc_x64, gxtb_kfock_post3_slice_desc_x64_full, gxtb_kfock_post3_update_x64_full, gxtb_kfock_pre_stage_density_overlap, gxtb_kfock_pre_stage_density_overlap_factor, gxtb_kfock_pre_stage_density_overlap_s, gxtb_kfock_pre_stage_matrices, gxtb_kfock_pre_stage_symmetric_factor, gxtb_kfock_product_candidate_from_callsite_handoff, gxtb_kfock_product_candidate_from_fold3, gxtb_kfock_product_candidate_from_fold3_post, gxtb_kfock_product_candidate_from_stage, gxtb_kfock_product_residual_from_callsite_handoff, gxtb_kfock_product_residual_from_fold3, gxtb_kfock_product_residual_from_fold3_post, gxtb_kfock_product_residual_from_stage, gxtb_kfock_product_residual_vs_bo_onsite_target, gxtb_kfock_product_residual_vs_callsite_handoff, gxtb_kfock_product_residual_vs_candidate, gxtb_kfock_product_residual_vs_local_target, gxtb_kfock_rewrite_ao_fock, gxtb_kfock_rewrite_ao_fock_caches, gxtb_kfock_rewrite_ao_fock_density_overlap_factor, gxtb_kfock_rewrite_ao_fock_density_overlap_s, gxtb_kfock_rewrite_ao_fock_matrices, gxtb_kfock_stage_density_overlap, gxtb_kfock_stage_density_overlap_factor, gxtb_kfock_stage_density_overlap_s, gxtb_kfock_stage_matrices, gxtb_kfock_stage_symmetric_factor, gxtb_kfock_worker_current_cache_from_matrices, gxtb_kfock_worker_fanin_cache_from_pre_stage, gxtb_kfock_worker_offdiag_views_from_caches, gxtb_kfock_worker_same_views_from_caches, gxtb_kfock_worker_slots_from_caches, gxtb_kfock_worker_slots_from_matrices, gxtb_kfock_worker_store_offdiag_source_slice, gxtb_kfock_worker_store_same_source_slice, gxtb_ofx_eq155_get_gons_onecenter_tensors_from_shell_charges, gxtb_ofx_eq155_get_gons_spin_resolved_onecenter_tensors_from_charge_source_windows, gxtb_onsite_fx_tensor_hadamard_add, gxtb_onsite_fx_tensor_symv, gxtb_onsite_ri_tensor_hadamard_add, gxtb_released_binary_open_shell_spin_fixture_panel, GxtbEq155OnsiteExchangeShellClass, GxtbGetGonsOutputViewsMut, GxtbKfockAtomHadamardTerm, GxtbKfockCallsiteSourceFamilyDenseExchangeAoCacheHandoffOutput, GxtbKfockDescriptor, GxtbKfockDescriptorProducerComponent, GxtbKfockDescriptorProducerStatus, GxtbKfockHadamardAliasInputs, GxtbKfockHadamardCluster, GxtbKfockHadamardCluster2SourceDescriptorInput, GxtbKfockHadamardCluster3SourceDescriptorInput, GxtbKfockHadamardClusterKind, GxtbKfockHadamardClusterScaleSet, GxtbKfockHadamardCompleteSourceInputs, GxtbKfockHadamardDescriptorSources, GxtbKfockHadamardOp, GxtbKfockOutlinedWorkerAccumulatorResult, GxtbKfockOutlinedWorkerCurrentSourceMatrixInput, GxtbKfockOutlinedWorkerCurrentSourceViewCache, GxtbKfockOutlinedWorkerFanInSourceViewCache, GxtbKfockOutlinedWorkerOffdiagonalSourceInput, GxtbKfockOutlinedWorkerSameIndexSourceInput, GxtbKfockOutlinedWorkerSameIndexSourceViewSlot, GxtbKfockOutlinedWorkerSameIndexSourceViews, GxtbKfockOutlinedWorkerSourceViewSlot, GxtbKfockOutlinedWorkerSourceViewSlotCacheInput, GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput, GxtbKfockOutlinedWorkerTailBranch, GxtbKfockOutlinedWorkerTailIndexInput, GxtbKfockOutlinedWorkerTailLoopInput, GxtbKfockOutlinedWorkerTailWeightIndexInput, GxtbKfockOutlinedWorkerTailWeightViews, GxtbKfockPostCluster3SymmetricSourceFields, GxtbKfockPostCluster3WorkerSliceDescriptorInput, GxtbKfockPostCluster3WorkerX64DescriptorFields, GxtbKfockPostCluster3WorkerX64FullDescriptorFields, GxtbKfockPostThirdOnsiteRiSequenceInput, GxtbKfockPreWorkerStage, GxtbKfockShellHadamardTerm, GxtbKfockShellScaleArg4DescriptorInput, GxtbKfockTensorHadamardTerm, GxtbKfockThreeClusterDescriptorFoldOutput, GxtbKfockThreeClusterPostWorkerFoldOutput};
#[cfg(feature = "slow-tests")]
use tb::audit::exchange::gxtb_kfock_default_parameter_table;
use tb::audit::exchange::{
    gxtb_apply_exchange_sources_to_fock, gxtb_atom_hadamard_add, gxtb_bocorr_damping_matrix,
    gxtb_bocorr_damping_matrix_from_tables, gxtb_bocorr_damping_matrix_periodic_images,
    gxtb_bocorr_damping_matrix_periodic_images_from_tables,
    gxtb_bocorr_pair_radius_from_atom_parameters, gxtb_bocorr_pair_strength_from_atom_parameters,
    gxtb_bocorr_periodic_kmatrix, gxtb_exchange_source_generator_from_gxtb_tables,
    gxtb_fock_charge_exchange_scaling_by_atom_shell, gxtb_fock_offdiagonal_scaling_by_atom_shell,
    gxtb_fock_onecenter_exchange_tensor_from_tables,
    gxtb_fock_onsite_fx_scaling_tensor_from_tables, gxtb_fock_onsite_ri_scaling_tensor_from_tables,
    gxtb_get_kfock_apply_density_overlap_dsymm_update,
    gxtb_get_kfock_apply_line2524_zero_dgemm_update, gxtb_get_kfock_apply_released_daxpy_updates,
    gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment,
    gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_and_scatter,
    gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_update,
    gxtb_get_kfock_density_current_column_source, gxtb_get_kfock_density_overlap_diagonal_source,
    gxtb_get_kfock_density_overlap_product_factor_view,
    gxtb_get_kfock_density_overlap_product_source,
    gxtb_get_kfock_density_overlap_product_source_from_factor_descriptor,
    gxtb_get_kfock_line_3297_scatter_indices, gxtb_get_kfock_product_row_sum_source,
    gxtb_get_kfock_spin_scale, gxtb_kfock_add_diagonal_scatter,
    gxtb_kfock_add_symmetric_onsite_source,
    gxtb_kfock_ao_cache_from_eq156_dual_density_charge_source,
    gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table,
    gxtb_kfock_apply_two_sided_overlap_transform, gxtb_kfock_assemble_cache_from_scale_vectors_sym,
    gxtb_kfock_assemble_cache_from_source_stage_sym, gxtb_kfock_assemble_cache_sym,
    gxtb_kfock_cache_scale_vectors, gxtb_kfock_charge_scaled_onecenter_tensor_from_dual_density,
    gxtb_kfock_charge_scaled_onecenter_tensor_from_shell_charges, gxtb_kfock_density_products,
    gxtb_kfock_eq156_get_gons_source_window_and_onecenter_tensor, gxtb_kfock_hadamard_prefactors,
    gxtb_kfock_hadamard_sources_from_density_overlap, gxtb_kfock_onsite_fx_input_vectors,
    gxtb_kfock_onsite_ri_bo_replay_sources_from_density_overlap,
    gxtb_kfock_parameter_table_from_ao_gamma, gxtb_kfock_product_source_from_parameter_table,
    gxtb_kfock_product_sources, gxtb_kfock_shell_sources_from_density_overlap,
    gxtb_kfock_spin_resolved_ao_cache_from_eq156_dual_density_charge_source_and_parameter_table,
    gxtb_kfock_spin_resolved_ao_cache_from_onecenter_tensor_and_parameter_table,
    gxtb_kfock_stage_density_overlap_s_onecenter, gxtb_mfx_ao_gamma_from_tables,
    gxtb_mfx_ao_gamma_from_tables_periodic_images, gxtb_mfx_atom_parameters_from_tables,
    gxtb_mfx_average_exponent, gxtb_mfx_coefficient_radius, gxtb_mfx_coefficient_scale,
    gxtb_mfx_effective_pair_hardness, gxtb_mfx_reference_distances_from_tables,
    gxtb_mfx_shell_hardness, gxtb_ofx_dual_density_charge_source_window,
    gxtb_ofx_eq155_eq159_onecenter_tensor_from_direct_s_row_and_symv_samples,
    gxtb_ofx_eq156_eq155_complete_molecular_onecenter_tensor_from_onsite_fx_symv_sample_sets,
    gxtb_ofx_eq156_eq155_molecular_onecenter_tensor_from_onsite_fx_symv_sample_sets,
    gxtb_ofx_eq156_eq155_onecenter_tensor_from_onsite_fx_symv_samples,
    gxtb_ofx_eq156_spin_resolved_dual_density_charge_source_windows,
    gxtb_ofx_lambda_from_onecenter_table, gxtb_onecenter_exchange_integral,
    gxtb_onsite_exchange_angular_normalization, gxtb_onsite_exchange_cache_from_shell_charges,
    gxtb_onsite_exchange_column_fields, gxtb_onsite_exchange_normalized_fields,
    gxtb_onsite_exchange_source_products, gxtb_onsite_ri_hadamard_add,
    gxtb_onsite_source_tensors_from_charge_window,
    gxtb_shell_hadamard_add,
    gxtb_source_field_daxpy, gxtb_source_field_dgemm, gxtb_source_field_dsymm,
    gxtb_source_field_elementwise_product, gxtb_source_field_onsite_fx_symv_columns,
    gxtb_source_field_scaled_column_daxpy, mfx_average, mfx_energy_from_fock,
    mfx_fock_matrix_assembly, mfx_fock_matrix_compact, mfx_screened_gamma,
    mfx_screened_gamma_from_effective_hardness, ofx_dual_density, ofx_energy_from_dual_density,
    ofx_fock_from_dual_density, ofx_fock_matrix_assembly, GxtbExchangeTermWeights,
    GxtbKfockCacheAssembly, GxtbKfockDenseFock, GxtbKfockHadamardScaleInputs,
    GxtbKfockHadamardScaleViews, GxtbKfockLine3297ScatterIndexInput,
    GxtbKfockLocalCorrectionScales, GxtbKfockOnsiteFxInputVectors, GxtbKfockOnsiteFxSourceVectors,
    GxtbKfockSourceFactorDescriptorInput, GxtbKfockSourceStage, GxtbOfxEq156Eq155SymvAtomSampleSet,
    GxtbSourceFieldSymmSide, GxtbSourceFieldTranspose, GxtbSourceFieldTriangle,
    GXTB_COMBINED_EXCHANGE_SCALE_DEFAULT,
};
use tb::basis::r#type::Cgto;
use tb::basis::BasisSet;
use tb::integral::overlap::compute_overlap;
use tb::xtb::gxtb::environment::CoordinationView as GxtbCoordinationNumberInput;

use tb::xtb::gxtb_xtb_param_data;

const MCTC_BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockFixture {
    schema_version: u32,
    name: String,
    method: String,
    nao: usize,
    source: GxtbMfxGetKfockSource,
    cache_scan: GxtbMfxGetKfockCacheScan,
    density: Vec<Vec<Real>>,
    overlap: Vec<Vec<Real>>,
    ao_fock_cache: Vec<Vec<Real>>,
    ao_fock_cache_entry: Vec<Vec<Real>>,
    ao_fock_cache_delta: Vec<Vec<Real>>,
    ao_fock_cache_before_final_symmetrization: Vec<Vec<Real>>,
    ao_fock_cache_after_final_symmetrization: Vec<Vec<Real>>,
    current_source_candidate_base_prefix: Vec<Vec<Real>>,
    working_ao_fock_delta: Vec<Vec<Real>>,
    working_ao_fock_delta_stack_window_delta: Vec<Vec<Real>>,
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

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetBocorrKmatrixFixture {
    schema_version: u32,
    name: String,
    method: String,
    nat: usize,
    source: GxtbMfxGetBocorrKmatrixSource,
    branch: String,
    object_scan: GxtbMfxGetBocorrKmatrixObjectScan,
    strength_species_matrix: Vec<Vec<Real>>,
    width_species_matrix: Vec<Vec<Real>>,
    mfx_reference_species_matrix: Vec<Vec<Real>>,
    bocorr_reference_species_matrix: Vec<Vec<Real>>,
    charge_exchange_scale_raw_prefix: Vec<Real>,
    result_delta: Vec<Vec<Real>>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetBocorrKmatrixSource {
    raw_dump: String,
    probe: String,
    call_index: usize,
    symbol: String,
    binary: String,
    note: String,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetBocorrKmatrixObjectScan {
    mfx_reference_descriptor_offset: String,
    bocorr_reference_descriptor_offset: String,
    charge_exchange_scale_descriptor_offset: String,
    strength_descriptor_offset: String,
    width_descriptor_offset: String,
    steepness_scalar_offset: String,
    steepness: Real,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbOnsiteFxSymvCapture {
    fixture: String,
    args: Vec<String>,
    event_count: usize,
    events: Vec<GxtbOnsiteFxSymvCaptureEvent>,
    stdout_tail: String,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbOnsiteFxSymvCaptureEvent {
    ordinal: usize,
    entry_addr: String,
    ret_addr: String,
    stack1: GxtbOnsiteFxSymvCaptureVector,
    stack2: GxtbOnsiteFxSymvCaptureVector,
    stack3: GxtbOnsiteFxSymvCaptureVector,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbOnsiteFxSymvCaptureVector {
    ptr: String,
    extent: usize,
    stride: usize,
    before: Vec<Real>,
    after: Vec<Real>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockCacheScan {
    ao_fock_cache_aliases: Vec<String>,
    ao_fock_cache_base_addresses: Vec<String>,
    ao_fock_cache_exact_return_matches: Vec<GxtbMfxGetKfockExactMatrixMatch>,
    ao_fock_cache_exact_delta_matches: Vec<GxtbMfxGetKfockExactMatrixMatch>,
    final_symmetrization_pre_snapshot: GxtbMfxGetKfockInternalSnapshotMatch,
    final_symmetrization_post_snapshot: GxtbMfxGetKfockInternalSnapshotMatch,
    current_source_candidate_descriptor: String,
    current_source_candidate_aliases: Vec<String>,
    current_source_candidate_base_addresses: Vec<String>,
    unchanged_nonzero_base_groups: Vec<GxtbMfxGetKfockCacheScanBaseGroup>,
    unchanged_square_prefix_base_groups: Vec<GxtbMfxGetKfockSquarePrefixBaseGroup>,
    working_ao_fock_delta_aliases: Vec<String>,
    working_ao_fock_delta_base_addresses: Vec<String>,
    working_ao_fock_delta_exact_return_matches: Vec<GxtbMfxGetKfockExactMatrixMatch>,
    working_ao_fock_delta_exact_delta_matches: Vec<GxtbMfxGetKfockExactMatrixMatch>,
    working_ao_fock_delta_source_descriptor: String,
    working_ao_fock_delta_stack_descriptor: GxtbMfxGetKfockStackDescriptorWindow,
    shell_scale_callsite_snapshots: Option<Vec<GxtbMfxGetKfockShellScaleCallsiteSnapshot>>,
    atom_hadamard_callsite_snapshots: Option<Vec<GxtbMfxGetKfockAtomHadamardCallsiteSnapshot>>,
    bo_scale_producer_snapshots: Option<Vec<GxtbMfxGetKfockBoScaleProducerSnapshot>>,
    onsite_hadamard_callsite_snapshots: Option<Vec<GxtbMfxGetKfockOnsiteHadamardCallsiteSnapshot>>,
    source_setup_callsite_snapshots: Option<Vec<GxtbMfxGetKfockSourceSetupCallsiteSnapshot>>,
    post_cluster3_loop_snapshots: Option<Vec<GxtbMfxGetKfockPostCluster3LoopSnapshot>>,
    post_cluster3_daxpy_callsite_snapshots:
        Option<Vec<GxtbMfxGetKfockPostCluster3DaxpyCallsiteSnapshot>>,
    post_cluster3_scatter_snapshots: Option<Vec<GxtbMfxGetKfockPostCluster3ScatterSnapshot>>,
    nonzero_delta_descriptors: Vec<String>,
}

#[derive(Debug, serde::Deserialize, PartialEq, Eq)]
struct GxtbMfxGetKfockExactMatrixMatch {
    section: String,
    name: String,
    value_offset: usize,
}

#[derive(Debug, serde::Deserialize, PartialEq, Eq)]
struct GxtbMfxGetKfockInternalSnapshotMatch {
    snapshot_index: usize,
    snapshot_address_hex: String,
    cache_descriptor_name: String,
    section: String,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockPostCluster3LoopSnapshot {
    snapshot_index: usize,
    snapshot_address_hex: String,
    cache_descriptor_name: String,
    section: String,
    ao_fock_cache_delta: Vec<Vec<Real>>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockPostCluster3DaxpyCallsiteSnapshot {
    before_snapshot_index: usize,
    after_snapshot_index: usize,
    callsite_address_hex: String,
    after_snapshot_address_hex: String,
    source_register: String,
    target_register: String,
    scale_descriptor_register: String,
    source_base_address_hex: String,
    target_base_address_hex: String,
    target_value_offset: usize,
    scale: Real,
    source_vector: Vec<Real>,
    target_before_vector: Vec<Real>,
    target_after_vector: Vec<Real>,
    target_delta_vector: Vec<Real>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockPostCluster3ScatterSnapshot {
    before_snapshot_index: usize,
    after_snapshot_index: usize,
    callsite_address_hex: String,
    after_snapshot_address_hex: String,
    source_register: String,
    target_index_register: String,
    source_base_address_hex: String,
    source_value_offset: usize,
    target_value_offset: usize,
    source_value: Real,
    target_before: Real,
    target_after: Real,
    target_delta: Real,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockSourceSetupCallsiteSnapshot {
    before_snapshot_index: usize,
    after_snapshot_index: usize,
    source_line: usize,
    kind: String,
    callsite_address_hex: String,
    after_snapshot_address_hex: String,
    source_stack_name: String,
    target_stack_name: String,
    source_register: String,
    source_base_address_hex: String,
    source_vector: Vec<Real>,
    producer_kind: Option<String>,
    producer_source_frame_slot: Option<String>,
    producer_source_stack_slot: Option<String>,
    producer_source_base_address_hex: Option<String>,
    producer_source_offset: Option<isize>,
    producer_source_stride: Option<usize>,
    producer_target_frame_slot: Option<String>,
    producer_target_stack_slot: Option<String>,
    producer_target_base_address_hex: Option<String>,
    producer_target_offset: Option<isize>,
    producer_selected_offsets: Option<Vec<usize>>,
    producer_matrix: Option<Vec<Vec<Real>>>,
    source_vector_from_producer: Option<Vec<Real>>,
    target_stack_slot: String,
    target_base_address_hex: String,
    target_value_count: usize,
    target_before_vector: Vec<Real>,
    target_after_vector: Vec<Real>,
    target_delta_vector: Vec<Real>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockShellScaleCallsiteSnapshot {
    cluster: String,
    object_slot: String,
    snapshot_address_hex: String,
    shell_scale_arg4_register: String,
    shell_scale_arg4_descriptor: GxtbMfxGetKfockCallsiteDescriptor,
    source_arg5_register: String,
    source_arg5_descriptor: GxtbMfxGetKfockCallsiteDescriptor,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockAtomHadamardCallsiteSnapshot {
    cluster: String,
    #[serde(default)]
    phase: Option<String>,
    #[serde(default)]
    callsite_address_hex: Option<String>,
    snapshot_address_hex: String,
    source_register: String,
    source_descriptor: GxtbMfxGetKfockCallsiteDescriptor,
    scale_register: String,
    scale_descriptor: GxtbMfxGetKfockCallsiteDescriptor,
    scale_trailing_cache_base_address_hex: Option<String>,
    scale_trailing_cache_entry_aliases: Option<Vec<String>>,
    scale_trailing_cache_return_aliases: Option<Vec<String>>,
    scale_trailing_cache_descriptor_name: Option<String>,
    scale_trailing_cache_entry_prefix: Option<Vec<Vec<Real>>>,
    scale_trailing_cache_return_prefix: Option<Vec<Vec<Real>>>,
    target_stack_descriptor: GxtbMfxGetKfockCallsiteDescriptor,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockBoScaleProducerSnapshot {
    cluster: String,
    label: String,
    object_slot: String,
    snapshot_address_hex: String,
    #[serde(default)]
    register_addresses_hex: BTreeMap<String, String>,
    register_descriptors: BTreeMap<String, GxtbMfxGetKfockCallsiteDescriptor>,
    callsite_snapshot_address_hex: Option<String>,
    callsite_address_hex: Option<String>,
    callsite_scale_register: Option<String>,
    callsite_scale_address_hex: Option<String>,
    callsite_scale_descriptor: Option<GxtbMfxGetKfockCallsiteDescriptor>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockOnsiteHadamardCallsiteSnapshot {
    cluster: String,
    helper: String,
    #[serde(default)]
    phase: Option<String>,
    #[serde(default)]
    callsite_address_hex: Option<String>,
    snapshot_address_hex: String,
    source_register: String,
    source_descriptor: GxtbMfxGetKfockCallsiteDescriptor,
    scale_register: String,
    scale_descriptor: GxtbMfxGetKfockCallsiteDescriptor,
    secondary_register: String,
    secondary_descriptor: GxtbMfxGetKfockCallsiteDescriptor,
    target_stack_descriptor: GxtbMfxGetKfockCallsiteDescriptor,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockCallsiteDescriptor {
    name: String,
    base_address_hex: Option<String>,
    base_word_index: Option<usize>,
    extent_candidates: Vec<usize>,
    layout: Option<GxtbMfxGetKfockDescriptorLayout>,
    #[serde(default)]
    header_words_hex: Vec<String>,
    first_doubles: Vec<Option<Real>>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockStackDescriptorWindow {
    name: String,
    base_address_hex: String,
    header_words: Option<Vec<u64>>,
    extent_candidates: Option<Vec<usize>>,
    layout: Option<GxtbMfxGetKfockDescriptorLayout>,
    value_offset: usize,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockDescriptorLayout {
    base_address_hex: String,
    signed_offset: i64,
    element_length: u64,
    dtype_word: u64,
    rank: usize,
    type_code: usize,
    dimension_triplets: Vec<[u64; 3]>,
    trailing_words: Vec<u64>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockCacheScanBaseGroup {
    base_address: String,
    aliases: Vec<String>,
    base_prefix: Vec<Vec<Real>>,
    descriptor_start_alias: Option<String>,
    descriptor_start_header_words: Option<Vec<u64>>,
    descriptor_start_extent_candidates: Option<Vec<usize>>,
    descriptor_start_layout: Option<GxtbMfxGetKfockDescriptorLayout>,
    max_abs: Real,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbMfxGetKfockSquarePrefixBaseGroup {
    base_address: String,
    aliases: Vec<String>,
    descriptor_start_alias: String,
    descriptor_start_header_words: Option<Vec<u64>>,
    descriptor_start_extent_candidates: Option<Vec<usize>>,
    descriptor_start_layout: Option<GxtbMfxGetKfockDescriptorLayout>,
    square_dimension: usize,
    square_prefix: Vec<Vec<Real>>,
    max_abs: Real,
}

fn assert_close(actual: Real, expected: Real, tolerance: Real, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, tolerance={tolerance:.1e}"
    );
}

fn assert_matrix_close(
    actual: ndarray::ArrayView2<'_, Real>,
    expected: ndarray::ArrayView2<'_, Real>,
    tolerance: Real,
    label: &str,
) {
    assert_eq!(actual.dim(), expected.dim(), "{label}: dimensions");
    for ((row, col), &value) in actual.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            tolerance,
            &format!("{label}({row},{col})"),
        );
    }
}

fn assert_rank4_close(
    actual: ndarray::ArrayView4<'_, Real>,
    expected: ndarray::ArrayView4<'_, Real>,
    tolerance: Real,
    label: &str,
) {
    assert_eq!(actual.dim(), expected.dim(), "{label}: dimensions");
    for ((i, j, k, l), &value) in actual.indexed_iter() {
        assert_close(
            value,
            expected[[i, j, k, l]],
            tolerance,
            &format!("{label}({i},{j},{k},{l})"),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn assert_gxtb_mfx_kfock_descriptor_layout(
    actual: &GxtbMfxGetKfockDescriptorLayout,
    base_address_hex: &str,
    signed_offset: i64,
    element_length: u64,
    dtype_word: u64,
    rank: usize,
    type_code: usize,
    dimension_triplets: &[[u64; 3]],
    trailing_words: &[u64],
    label: &str,
) {
    assert_eq!(
        actual.base_address_hex, base_address_hex,
        "{label}: base address"
    );
    assert_eq!(actual.signed_offset, signed_offset, "{label}: offset");
    assert_eq!(
        actual.element_length, element_length,
        "{label}: element length"
    );
    assert_eq!(actual.dtype_word, dtype_word, "{label}: dtype word");
    assert_eq!(actual.rank, rank, "{label}: rank");
    assert_eq!(actual.type_code, type_code, "{label}: type code");
    assert_eq!(
        actual.dimension_triplets.as_slice(),
        dimension_triplets,
        "{label}: dimension triplets"
    );
    assert_eq!(
        actual.trailing_words.as_slice(),
        trailing_words,
        "{label}: trailing words"
    );
}

fn gxtb_fixture_root(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb")
        .join(name)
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

fn onecenter_shell_tensor_from_current_source_candidate(
    fixture: &GxtbMfxGetKfockFixture,
    basis: &BasisSet,
) -> Array3<Real> {
    let max_shells = basis.nsh_at.iter().copied().max().unwrap_or(0);
    let nat = basis.nsh_at.len();
    assert!(max_shells > 0, "basis must contain atom-local shells");
    let flat = fixture
        .current_source_candidate_base_prefix
        .iter()
        .flat_map(|row| row.iter().copied())
        .collect::<Vec<_>>();
    let needed = max_shells * max_shells * nat;
    assert!(
        flat.len() >= needed,
        "current source candidate prefix has {} values, expected at least {needed}",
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

fn matrix_from_callsite_descriptor_prefix(
    descriptor: &GxtbMfxGetKfockCallsiteDescriptor,
    rows: usize,
    cols: usize,
    name: &str,
) -> Array2<Real> {
    let count = rows * cols;
    assert!(
        descriptor.first_doubles.len() >= count,
        "{name} descriptor has {} doubles, expected at least {count}",
        descriptor.first_doubles.len()
    );
    let values = descriptor
        .first_doubles
        .iter()
        .take(count)
        .enumerate()
        .map(|(index, value)| {
            value.unwrap_or_else(|| panic!("{name} descriptor prefix has null at {index}"))
        })
        .collect::<Vec<_>>();
    Array2::from_shape_vec((rows, cols), values).unwrap()
}

fn logical_matrix_from_fortran_callsite_descriptor_prefix(
    descriptor: &GxtbMfxGetKfockCallsiteDescriptor,
    rows: usize,
    cols: usize,
    name: &str,
) -> Array2<Real> {
    // Debugger payloads preserve Fortran column-major storage.  The low-level
    // row-major materializer above therefore returns the transpose of the
    // logical matrix used by the recovered Rust implementation.
    matrix_from_callsite_descriptor_prefix(descriptor, rows, cols, name)
        .reversed_axes()
        .to_owned()
}

fn callsite_descriptor_base_hex<'a>(
    descriptor: &'a GxtbMfxGetKfockCallsiteDescriptor,
    name: &str,
) -> &'a str {
    descriptor
        .base_address_hex
        .as_deref()
        .unwrap_or_else(|| panic!("{name} descriptor base address is unavailable"))
}

fn callsite_descriptor_base_word_index(
    descriptor: &GxtbMfxGetKfockCallsiteDescriptor,
    name: &str,
) -> usize {
    descriptor
        .base_word_index
        .unwrap_or_else(|| panic!("{name} descriptor base word index is unavailable"))
}

fn is_before_atom_hadamard_snapshot(
    snapshot: &GxtbMfxGetKfockAtomHadamardCallsiteSnapshot,
) -> bool {
    snapshot.phase.as_deref().unwrap_or("before") == "before"
}

fn is_before_onsite_hadamard_snapshot(
    snapshot: &GxtbMfxGetKfockOnsiteHadamardCallsiteSnapshot,
) -> bool {
    snapshot.phase.as_deref().unwrap_or("before") == "before"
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

fn magnetite_fe3o4_shell_shape_basis(structure: &Structure) -> BasisSet {
    let atoms = structure
        .elements
        .iter()
        .map(|element| match element {
            Element::Iron => vec![
                Cgto {
                    angular: 2,
                    nprim: 1,
                    exponents: vec![1.15],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![0.95],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.80],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ],
            Element::Oxygen => vec![
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.40],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.85],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ],
            other => panic!("unexpected Fe3O4 element in test basis: {other:?}"),
        })
        .collect::<Vec<_>>();
    BasisSet::from_atom_cgtos(structure, atoms).unwrap()
}

fn cecl3_spin_probe_structure() -> Structure {
    let mut structure = Structure::new(
        vec![
            Element::Cerium,
            Element::Chlorine,
            Element::Chlorine,
            Element::Chlorine,
        ],
        vec![
            Point3::new(0.000, 0.000, 0.000),
            Point3::new(4.950, 0.000, 0.000),
            Point3::new(-2.475, 4.287, 0.000),
            Point3::new(-2.475, -4.287, 0.000),
        ],
    )
    .unwrap();
    // Ce(III)-like f1 probe: not a production charge model, just a synthetic
    // unrestricted source shape that exercises f/d/p/s AO-shell routing.
    structure.num_unpaired = 1;
    structure
}

fn cecl3_shell_shape_basis(structure: &Structure) -> BasisSet {
    let atoms = structure
        .elements
        .iter()
        .map(|element| match element {
            Element::Cerium => vec![
                Cgto {
                    angular: 3,
                    nprim: 1,
                    exponents: vec![0.72],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 2,
                    nprim: 1,
                    exponents: vec![0.96],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.18],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.83],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ],
            Element::Chlorine => vec![
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.26],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.91],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 2,
                    nprim: 1,
                    exponents: vec![0.67],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ],
            other => panic!("unexpected CeCl3 element in test basis: {other:?}"),
        })
        .collect::<Vec<_>>();
    BasisSet::from_atom_cgtos(structure, atoms).unwrap()
}

fn synthetic_rectangular_source(
    nao: usize,
    base: Real,
    row_scale: Real,
    col_scale: Real,
) -> Array2<Real> {
    Array2::from_shape_fn((nao, nao), |(row, col)| {
        base + row_scale * (row as Real + 1.0) - col_scale * (col as Real + 0.5)
            + 0.0007 * ((row * 3 + col * 5) % 17) as Real
    })
}

fn synthetic_shell_pair_scale(basis: &BasisSet, base: Real) -> Array2<Real> {
    Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        base + 0.011 * (row_shell as Real + 1.0) - 0.007 * (col_shell as Real + 0.5)
    })
}

fn synthetic_atom_pair_scale(nat: usize, base: Real) -> Array2<Real> {
    Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        base + 0.031 * (row_atom as Real + 1.0) - 0.019 * (col_atom as Real + 0.5)
    })
}

fn synthetic_rank4_atom_shell_tensor(basis: &BasisSet, base: Real) -> Array4<Real> {
    let max_shells = basis.nsh_at.iter().copied().max().unwrap_or(0);
    let nat = basis.nsh_at.len();
    Array4::from_shape_fn(
        (max_shells, max_shells, nat, nat),
        |(local_row, local_col, row_atom, col_atom)| {
            base + 0.013 * (local_row as Real + 1.0) - 0.017 * (local_col as Real + 0.5)
                + 0.023 * (row_atom as Real + 1.0)
                - 0.029 * (col_atom as Real + 0.5)
        },
    )
}

fn manual_shell_hadamard_update(
    target: &mut Array2<Real>,
    source: &Array2<Real>,
    basis: &BasisSet,
    shell_pair_scale: &Array2<Real>,
    prefactor: Real,
) {
    for col_shell in 0..basis.nsh {
        let col_start = basis.iao_sh[col_shell];
        let col_end = col_start + basis.nao_sh[col_shell];
        for row_shell in 0..basis.nsh {
            let row_start = basis.iao_sh[row_shell];
            let row_end = row_start + basis.nao_sh[row_shell];
            let effective_scale = prefactor * shell_pair_scale[[row_shell, col_shell]];
            if effective_scale.abs() < f64::EPSILON {
                continue;
            }
            for mu in row_start..row_end {
                for nu in col_start..col_end {
                    target[[mu, nu]] += effective_scale * source[[mu, nu]];
                }
            }
        }
    }
}

fn manual_atom_hadamard_update(
    target: &mut Array2<Real>,
    source: &Array2<Real>,
    basis: &BasisSet,
    atom_pair_scale: &Array2<Real>,
    prefactor: Real,
) {
    let nat = basis.nsh_at.len();
    for col_atom in 0..nat {
        for row_atom in 0..nat {
            let effective_scale = prefactor * atom_pair_scale[[row_atom, col_atom]];
            if effective_scale.abs() < f64::EPSILON {
                continue;
            }
            for local_col in 0..basis.nsh_at[col_atom] {
                let col_shell = basis.ish_at[col_atom] + local_col;
                let col_start = basis.iao_sh[col_shell];
                let col_end = col_start + basis.nao_sh[col_shell];
                for local_row in 0..basis.nsh_at[row_atom] {
                    let row_shell = basis.ish_at[row_atom] + local_row;
                    let row_start = basis.iao_sh[row_shell];
                    let row_end = row_start + basis.nao_sh[row_shell];
                    for mu in row_start..row_end {
                        for nu in col_start..col_end {
                            target[[mu, nu]] += effective_scale * source[[mu, nu]];
                        }
                    }
                }
            }
        }
    }
}

fn manual_rank4_atom_shell_hadamard_update(
    target: &mut Array2<Real>,
    source: &Array2<Real>,
    basis: &BasisSet,
    tensor: &Array4<Real>,
    prefactor: Real,
) {
    let nat = basis.nsh_at.len();
    for col_atom in 0..nat {
        for local_col in 0..basis.nsh_at[col_atom] {
            let col_shell = basis.ish_at[col_atom] + local_col;
            let col_start = basis.iao_sh[col_shell];
            let col_end = col_start + basis.nao_sh[col_shell];
            for row_atom in 0..nat {
                for local_row in 0..basis.nsh_at[row_atom] {
                    let row_shell = basis.ish_at[row_atom] + local_row;
                    let row_start = basis.iao_sh[row_shell];
                    let row_end = row_start + basis.nao_sh[row_shell];
                    let effective_scale =
                        prefactor * tensor[[local_row, local_col, row_atom, col_atom]];
                    if effective_scale.abs() < f64::EPSILON {
                        continue;
                    }
                    for mu in row_start..row_end {
                        for nu in col_start..col_end {
                            target[[mu, nu]] += effective_scale * source[[mu, nu]];
                        }
                    }
                }
            }
        }
    }
}

fn central_translation() -> Array2<Real> {
    array![[0.0, 0.0, 0.0]]
}

fn cubic_nearest_translations(a: Real) -> Array2<Real> {
    array![
        [0.0, 0.0, 0.0],
        [a, 0.0, 0.0],
        [-a, 0.0, 0.0],
        [0.0, a, 0.0],
        [0.0, -a, 0.0],
        [0.0, 0.0, a],
        [0.0, 0.0, -a]
    ]
}

fn synthetic_symmetric_matrix(
    nao: usize,
    diagonal_base: Real,
    offdiag_scale: Real,
) -> Array2<Real> {
    let mut matrix = Array2::<Real>::zeros((nao, nao));
    for row in 0..nao {
        for col in 0..=row {
            let value = if row == col {
                diagonal_base + 0.01 * ((row % 7) as Real)
            } else {
                offdiag_scale * (((row + 2 * col) % 11) as Real - 5.0)
                    / (1.0 + (row as Real - col as Real).abs())
            };
            matrix[[row, col]] = value;
            matrix[[col, row]] = value;
        }
    }
    matrix
}

fn synthetic_shell_constant_gamma_for_basis(basis: &BasisSet) -> Array2<Real> {
    let mut gamma = Array2::<Real>::zeros((basis.nao(), basis.nao()));
    for row_shell in 0..basis.nsh {
        let row_start = basis.iao_sh[row_shell];
        let row_end = row_start + basis.nao_sh[row_shell];
        for col_shell in 0..basis.nsh {
            let col_start = basis.iao_sh[col_shell];
            let col_end = col_start + basis.nao_sh[col_shell];
            let value =
                0.18 + 0.003 * (row_shell as Real + 1.0) + 0.002 * (col_shell as Real + 0.5);
            for mu in row_start..row_end {
                for nu in col_start..col_end {
                    gamma[[mu, nu]] = value;
                }
            }
        }
    }
    gamma
}

fn assert_tensor3_close(
    actual: ndarray::ArrayView3<'_, Real>,
    expected: ndarray::ArrayView3<'_, Real>,
    tolerance: Real,
    label: &str,
) {
    assert_eq!(actual.dim(), expected.dim(), "{label}: dimensions");
    for ((i, j, k), &value) in actual.indexed_iter() {
        assert_close(
            value,
            expected[[i, j, k]],
            tolerance,
            &format!("{label}({i},{j},{k})"),
        );
    }
}

fn synthetic_onecenter_tensor_for_basis(basis: &BasisSet) -> Array3<Real> {
    let max_shells = basis.nsh_at.iter().copied().max().unwrap_or(0);
    let nat = basis.nsh_at.len();
    let mut tensor = Array3::<Real>::zeros((max_shells, max_shells, nat));
    for atom in 0..nat {
        for local_target in 0..basis.nsh_at[atom] {
            for local_source in 0..basis.nsh_at[atom] {
                tensor[[local_target, local_source, atom]] = 0.015 * (1.0 + atom as Real)
                    + 0.004 * local_target as Real
                    + 0.002 * local_source as Real;
            }
        }
    }
    tensor
}

fn synthetic_complete_symv_sample_sets_for_basis(
    basis: &BasisSet,
    expected_tensor: &Array3<Real>,
) -> Vec<GxtbOfxEq156Eq155SymvAtomSampleSet> {
    let mut sample_sets = Vec::<GxtbOfxEq156Eq155SymvAtomSampleSet>::new();
    for atom in 0..basis.nsh_at.len() {
        let nlocal = basis.nsh_at[atom];
        let mut source_samples = Vec::<Array1<Real>>::new();
        let mut target_samples = Vec::<Array1<Real>>::new();

        for sample in 0..nlocal {
            let mut source = Array1::<Real>::zeros(basis.nao());
            let mut target = Array1::<Real>::zeros(basis.nao());

            for local_source in 0..nlocal {
                let shell = basis.ish_at[atom] + local_source;
                let nao = basis.nao_sh[shell];
                let first_ao = basis.iao_sh[shell];
                let shell_sum = if sample == local_source { 1.0 } else { 0.0 };
                let ao_value = shell_sum / nao as Real;
                for ao in first_ao..first_ao + nao {
                    source[ao] = ao_value;
                }
            }

            for local_target in 0..nlocal {
                let shell = basis.ish_at[atom] + local_target;
                let nao = basis.nao_sh[shell];
                let first_ao = basis.iao_sh[shell];
                let target_mean = expected_tensor[[local_target, sample, atom]];
                for ao in first_ao..first_ao + nao {
                    target[ao] = target_mean;
                }
            }

            source_samples.push(source);
            target_samples.push(target);
        }

        sample_sets.push(GxtbOfxEq156Eq155SymvAtomSampleSet {
            current_atom: atom,
            source_samples,
            target_samples,
        });
    }
    sample_sets
}

fn structure_from_linear_elements(elements: Vec<Element>) -> Structure {
    let positions = elements
        .iter()
        .enumerate()
        .map(|(index, _)| Point3::new(2.2 * index as Real, 0.37 * (index % 2) as Real, 0.0))
        .collect::<Vec<_>>();
    Structure::new(elements, positions).unwrap()
}

fn shell_shape_basis_from_angulars(
    structure: &Structure,
    angulars_by_atom: &[Vec<usize>],
) -> BasisSet {
    assert_eq!(
        structure.natoms,
        angulars_by_atom.len(),
        "one shell-shape row per atom"
    );
    let atoms = angulars_by_atom
        .iter()
        .enumerate()
        .map(|(atom, angulars)| {
            angulars
                .iter()
                .enumerate()
                .map(|(slot, &angular)| Cgto {
                    angular,
                    nprim: 1,
                    exponents: vec![
                        1.35 - 0.08 * angular as Real + 0.015 * slot as Real + 0.006 * atom as Real,
                    ],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    BasisSet::from_atom_cgtos(structure, atoms).unwrap()
}

const GXTB_ONSITE_FX_SYMV_SOURCE_SETUP_RETURNS: [&str; 3] = ["0x1bcf503", "0x1bcf632", "0x1bd05ab"];
const GXTB_ONSITE_FX_SYMV_FINAL_RETURNS: [&str; 5] = [
    "0x1bcf503",
    "0x1bcf632",
    "0x1bd05ab",
    "0x1beca06",
    "0x1becb55",
];

fn load_onsite_fx_symv_capture(fixture: &str) -> GxtbOnsiteFxSymvCapture {
    load_json(gxtb_fixture_root(fixture).join("onsite_fx_symv_capture.json"))
}

fn binary_pcl3_shell_class_basis() -> BasisSet {
    let structure = structure_from_linear_elements(vec![
        Element::Phosphorus,
        Element::Chlorine,
        Element::Chlorine,
        Element::Chlorine,
    ]);
    shell_shape_basis_from_angulars(
        &structure,
        &[vec![0, 1, 2], vec![0, 1, 2], vec![0, 1, 2], vec![0, 1, 2]],
    )
}

fn binary_uo2cl2_shell_class_basis() -> BasisSet {
    let structure = structure_from_linear_elements(vec![
        Element::Uranium,
        Element::Oxygen,
        Element::Oxygen,
        Element::Chlorine,
        Element::Chlorine,
    ]);
    shell_shape_basis_from_angulars(
        &structure,
        &[
            vec![0, 1, 2, 3],
            vec![0, 1],
            vec![0, 1],
            vec![0, 1, 2],
            vec![0, 1, 2],
        ],
    )
}

fn binary_fecl2_high_spin_basis() -> BasisSet {
    let mut structure =
        structure_from_linear_elements(vec![Element::Iron, Element::Chlorine, Element::Chlorine]);
    structure.num_unpaired = 4;
    shell_shape_basis_from_angulars(&structure, &[vec![0, 1, 2], vec![0, 1, 2], vec![0, 1, 2]])
}

fn final_capture_events_by_return<'a>(
    capture: &'a GxtbOnsiteFxSymvCapture,
    returns: &[&str],
) -> Vec<&'a GxtbOnsiteFxSymvCaptureEvent> {
    returns
        .iter()
        .filter_map(|ret| {
            capture
                .events
                .iter()
                .filter(|event| event.ret_addr == *ret)
                .max_by_key(|event| event.ordinal)
        })
        .collect::<Vec<_>>()
}

fn assert_capture_layout(capture: &GxtbOnsiteFxSymvCapture, expected_nao: usize, label: &str) {
    assert!(
        !capture.fixture.is_empty(),
        "{label}: fixture name must be recorded"
    );
    assert!(
        !capture.args.is_empty(),
        "{label}: released-binary argv must be recorded"
    );
    assert_eq!(
        capture.event_count,
        capture.events.len(),
        "{label}: event_count should match event vector length"
    );
    assert!(
        capture.stdout_tail.contains("normal termination of xtb"),
        "{label}: released binary trace must come from a normally terminated run"
    );
    for event in &capture.events {
        assert_eq!(
            event.entry_addr, "0x1bd5760",
            "{label}: onsite_fx_symv .A entry"
        );
        assert!(
            event.stack1.ptr.starts_with("0x")
                && event.stack2.ptr.starts_with("0x")
                && event.stack3.ptr.starts_with("0x"),
            "{label}: all captured descriptors should keep their binary pointer identities"
        );
        assert_eq!(
            event.stack2.before.len(),
            expected_nao,
            "{label}: source AO vector length at ordinal {}",
            event.ordinal
        );
        assert_eq!(
            event.stack3.before.len(),
            expected_nao,
            "{label}: target AO vector length at ordinal {}",
            event.ordinal
        );
        assert_eq!(
            event.stack3.after.len(),
            expected_nao,
            "{label}: target-after AO vector length at ordinal {}",
            event.ordinal
        );
        assert_eq!(
            event.stack2.extent, expected_nao,
            "{label}: source descriptor extent"
        );
        assert_eq!(
            event.stack3.extent, expected_nao,
            "{label}: target descriptor extent"
        );
        assert_eq!(
            event.stack2.stride, 8,
            "{label}: source descriptor stride is real*8"
        );
        assert_eq!(
            event.stack3.stride, 8,
            "{label}: target descriptor stride is real*8"
        );
    }
}

fn symv_source_and_delta_samples_from_events(
    events: &[&GxtbOnsiteFxSymvCaptureEvent],
) -> (Vec<Array1<Real>>, Vec<Array1<Real>>) {
    let mut sources = Vec::with_capacity(events.len());
    let mut deltas = Vec::with_capacity(events.len());
    for event in events {
        sources.push(Array1::from_vec(event.stack2.before.clone()));
        let delta = event
            .stack3
            .after
            .iter()
            .zip(event.stack3.before.iter())
            .map(|(after, before)| after - before)
            .collect::<Vec<_>>();
        deltas.push(Array1::from_vec(delta));
    }
    (sources, deltas)
}

fn complete_symv_sample_sets_from_shared_events(
    basis: &BasisSet,
    source_samples: &[Array1<Real>],
    target_delta_samples: &[Array1<Real>],
) -> Vec<GxtbOfxEq156Eq155SymvAtomSampleSet> {
    (0..basis.nsh_at.len())
        .map(|atom| GxtbOfxEq156Eq155SymvAtomSampleSet {
            current_atom: atom,
            source_samples: source_samples.to_vec(),
            target_samples: target_delta_samples.to_vec(),
        })
        .collect::<Vec<_>>()
}

fn partial_symv_sample_sets_from_shared_events(
    atoms: &[usize],
    source_samples: &[Array1<Real>],
    target_delta_samples: &[Array1<Real>],
) -> Vec<GxtbOfxEq156Eq155SymvAtomSampleSet> {
    atoms
        .iter()
        .map(|&atom| GxtbOfxEq156Eq155SymvAtomSampleSet {
            current_atom: atom,
            source_samples: source_samples.to_vec(),
            target_samples: target_delta_samples.to_vec(),
        })
        .collect::<Vec<_>>()
}

fn rank4_from_molecular_onecenter_tensor(basis: &BasisSet, tensor: &Array3<Real>) -> Array4<Real> {
    let max_shells = basis.nsh_at.iter().copied().max().unwrap_or(0);
    let nat = basis.nsh_at.len();
    let mut rank4 = Array4::<Real>::zeros((max_shells, max_shells, nat, nat));
    for atom in 0..nat {
        for target in 0..basis.nsh_at[atom] {
            for source in 0..basis.nsh_at[atom] {
                rank4[[target, source, atom, atom]] = tensor[[target, source, atom]];
            }
        }
    }
    rank4
}

fn assert_symv_replays_capture_events(
    basis: &BasisSet,
    tensor: &Array3<Real>,
    events: &[&GxtbOnsiteFxSymvCaptureEvent],
    tolerance: Real,
    label: &str,
) {
    let rank4 = rank4_from_molecular_onecenter_tensor(basis, tensor);
    for event in events {
        let mut predicted = vec![0.0; basis.nao()];
        gxtb_onsite_fx_tensor_symv(
            &mut predicted,
            event.stack2.before.as_slice(),
            basis,
            rank4.view(),
        )
        .unwrap_or_else(|err| panic!("{label}: replay failed at ordinal {}: {err}", event.ordinal));
        for (ao, actual) in event
            .stack3
            .after
            .iter()
            .zip(event.stack3.before.iter())
            .map(|(after, before)| after - before)
            .enumerate()
        {
            assert_close(
                predicted[ao],
                actual,
                tolerance,
                &format!("{label}: replay delta ordinal {} AO {ao}", event.ordinal),
            );
        }
    }
}

fn shell_sums_for_atom(sample: &Array1<Real>, basis: &BasisSet, atom: usize) -> Vec<Real> {
    (0..basis.nsh_at[atom])
        .map(|local_shell| {
            let shell = basis.ish_at[atom] + local_shell;
            let start = basis.iao_sh[shell];
            let end = start + basis.nao_sh[shell];
            sample
                .iter()
                .skip(start)
                .take(end - start)
                .copied()
                .sum::<Real>()
        })
        .collect::<Vec<_>>()
}

fn target_shell_means_for_atom(sample: &Array1<Real>, basis: &BasisSet, atom: usize) -> Vec<Real> {
    (0..basis.nsh_at[atom])
        .map(|local_shell| {
            let shell = basis.ish_at[atom] + local_shell;
            let start = basis.iao_sh[shell];
            let end = start + basis.nao_sh[shell];
            sample
                .iter()
                .skip(start)
                .take(end - start)
                .copied()
                .sum::<Real>()
                / (end - start) as Real
        })
        .collect::<Vec<_>>()
}

fn gaussian_rank(mut matrix: Vec<Vec<Real>>, tolerance: Real) -> usize {
    if matrix.is_empty() {
        return 0;
    }
    let nrows = matrix.len();
    let ncols = matrix[0].len();
    let mut rank = 0usize;
    let mut row = 0usize;
    for col in 0..ncols {
        let mut pivot = row;
        let mut pivot_abs = 0.0;
        for candidate in row..nrows {
            let value_abs = matrix[candidate][col].abs();
            if value_abs > pivot_abs {
                pivot_abs = value_abs;
                pivot = candidate;
            }
        }
        if pivot_abs <= tolerance {
            continue;
        }
        matrix.swap(row, pivot);
        let pivot_value = matrix[row][col];
        for item in matrix[row].iter_mut().skip(col) {
            *item /= pivot_value;
        }
        for candidate in 0..nrows {
            if candidate == row {
                continue;
            }
            let factor = matrix[candidate][col];
            if factor.abs() <= tolerance {
                continue;
            }
            for c in col..ncols {
                matrix[candidate][c] -= factor * matrix[row][c];
            }
        }
        rank += 1;
        row += 1;
        if row == nrows {
            break;
        }
    }
    rank
}

fn source_shell_sum_rank_for_atom(
    source_samples: &[Array1<Real>],
    basis: &BasisSet,
    atom: usize,
) -> usize {
    let rows = source_samples
        .iter()
        .map(|sample| shell_sums_for_atom(sample, basis, atom))
        .collect::<Vec<_>>();
    gaussian_rank(rows, 1.0e-10)
}

fn shell_population_difference_by_atom(
    lhs: &[Real],
    rhs: &[Real],
    basis: &BasisSet,
    atom: usize,
) -> Vec<Real> {
    assert_eq!(lhs.len(), basis.nao(), "lhs alpha/beta descriptor length");
    assert_eq!(rhs.len(), basis.nao(), "rhs alpha/beta descriptor length");
    (0..basis.nsh_at[atom])
        .map(|local_shell| {
            let shell = basis.ish_at[atom] + local_shell;
            let start = basis.iao_sh[shell];
            let end = start + basis.nao_sh[shell];
            (start..end).map(|ao| lhs[ao] - rhs[ao]).sum::<Real>()
        })
        .collect::<Vec<_>>()
}

fn hadamard_product(lhs: &Array2<Real>, rhs: &Array2<Real>) -> Array2<Real> {
    assert_eq!(lhs.dim(), rhs.dim());
    let mut out = Array2::<Real>::zeros(lhs.dim());
    for ((row, col), value) in out.indexed_iter_mut() {
        *value = lhs[[row, col]] * rhs[[row, col]];
    }
    out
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
        5.157_588_792_2,
        1.0e-15,
        "O ps_fock_shell_hubbard(s)",
    );
    assert_close(
        gxtb_xtb_param_data::FOCK_SHELL_HUBBARD[7][1],
        1.760_433_608_6,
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
        1.594_383_170_169_322,
        1.0e-15,
        "H MFX shell Hubbard from get_shell_hardness_exchange",
    );
    assert_close(
        gxtb_mfx_shell_hardness(8, 0).unwrap(),
        3.027_084_948_021_379,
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
        -0.009_863_249_2,
        1.0e-18,
        "H pa_fock_cscale from x64 add_exchange copy",
    );
    assert_close(
        gxtb_mfx_coefficient_radius(1).unwrap(),
        14.383_925_900_1,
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
        2.799_633_655_7,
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
    let pair_radius = gxtb_bocorr_pair_radius_from_atom_parameters(&atom_parameters).unwrap();

    assert_eq!(pair_strength.dim(), (3, 3));
    assert_eq!(pair_radius.dim(), (3, 3));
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
        pair_radius[[0, 0]],
        2.799_633_655_7,
        1.0e-15,
        "BO pair radius O-O: geometric pa_fock_crad",
    );
    assert_close(
        pair_radius[[0, 1]],
        6.345_842_974_027_555,
        1.0e-15,
        "BO pair radius O-H: geometric pa_fock_crad",
    );
    assert_close(
        pair_radius[[1, 2]],
        14.383_925_900_1,
        1.0e-13,
        "BO pair radius H-H: geometric pa_fock_crad",
    );
}

#[test]
fn mfx_screened_gamma_matches_si_eq_149() {
    let parameters = gxtb::exchange::mulliken::Kernel {
        fock_exchange_fraction: 0.22,
        range_separation: 0.35,
        screening_intercept: 0.44,
        screening_reference_distance_slope: 0.07,
        radial_power: 1.0,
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
            + (-(parameters.screening_intercept
                + parameters.screening_reference_distance_slope * reference_distance)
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
    let parameters =
        gxtb::exchange::mulliken::Kernel::with_gxtb_2025_range_defaults(1.23, -0.04, 1.0);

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
        parameters.screening_intercept,
        1.23,
        0.0,
        "caller-supplied SI Eq. 149 k_MFX,1",
    );
    assert_close(
        parameters.screening_reference_distance_slope,
        -0.04,
        0.0,
        "caller-supplied SI Eq. 149 k_MFX,2",
    );
}

#[test]
fn mfx_kernel_defaults_match_x64_get_gmulliken_screening_slots() {
    let parameters = gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults();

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
        parameters.screening_intercept,
        -0.2960502355,
        1.0e-14,
        "x64 new_exchange_fock slot 0x318 / recovered screening intercept",
    );
    assert_close(
        parameters.screening_reference_distance_slope,
        0.018511538388678535,
        1.0e-18,
        "x64 new_exchange_fock slot 0x320 / recovered R0 slope",
    );
    assert_close(
        parameters.radial_power,
        1.0,
        0.0,
        "x64 new_exchange_fock slot 0x328 / generalized radial power",
    );

    let distance = 1.7804493814764855;
    let reference_distance = 1.65;
    let expected_screening =
        libm::exp(-(-0.2960502355 + 0.018511538388678535 * reference_distance) * distance);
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
fn released_get_gmulliken_scalar_producer_matches_spdf_periodic_table_panel() {
    let parameters = gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults();
    let cases: &[(usize, &[&[Real]])] = &[
        (1, &[&[0.3306734082415171]]),
        (
            6,
            &[
                &[0.22464510832841703, 0.05856021026018089],
                &[0.05856021026018089, 0.233_468_825_154_751_9],
            ],
        ),
        (
            13,
            &[
                &[
                    0.14552124762514046,
                    0.03783160754296305,
                    0.00111665163497506,
                ],
                &[
                    0.03783160754296305,
                    0.150_419_378_991_749_9,
                    0.00789977921887495,
                ],
                &[
                    0.00111665163497506,
                    0.00789977921887495,
                    0.00221673495676221,
                ],
            ],
        ),
        (
            26,
            &[
                &[
                    0.115_879_188_365_531_9,
                    0.02300433834253285,
                    0.04825237067050522,
                ],
                &[
                    0.02300433834253285,
                    0.06984489320110843,
                    0.264_891_647_235_350_1,
                ],
                &[
                    0.04825237067050522,
                    0.264_891_647_235_350_1,
                    0.30729286420436785,
                ],
            ],
        ),
        (
            92,
            &[
                &[
                    0.12291786108038545,
                    0.00631064442491453,
                    0.01852468100389842,
                    0.04349553102000391,
                ],
                &[
                    0.00631064442491453,
                    0.01371669827350783,
                    0.03754217540654373,
                    0.046_871_328_266_627_9,
                ],
                &[
                    0.01852468100389842,
                    0.03754217540654373,
                    0.04269795657723087,
                    0.181_269_896_977_066_9,
                ],
                &[
                    0.04349553102000391,
                    0.046_871_328_266_627_9,
                    0.181_269_896_977_066_9,
                    0.235_393_729_422_020_8,
                ],
            ],
        ),
        (
            103,
            &[
                &[
                    0.06439793125142419,
                    0.01271173439301962,
                    0.01759730346543539,
                    0.04733782849540043,
                ],
                &[
                    0.01271173439301962,
                    0.040_481_033_937_600_3,
                    0.09441719357061826,
                    0.13604033319226172,
                ],
                &[
                    0.01759730346543539,
                    0.09441719357061826,
                    0.07354293199548541,
                    0.357_707_335_335_753,
                ],
                &[
                    0.04733782849540043,
                    0.13604033319226172,
                    0.357_707_335_335_753,
                    0.532_188_342_273_892,
                ],
            ],
        ),
    ];

    for &(atomic_number, expected) in cases {
        for (local_i, expected_row) in expected.iter().enumerate() {
            for (local_j, &reference) in expected_row.iter().enumerate() {
                let ui = gxtb_mfx_shell_hardness(atomic_number, local_i).unwrap();
                let uj = gxtb_mfx_shell_hardness(atomic_number, local_j).unwrap();
                let xi = gxtb_mfx_average_exponent(atomic_number, local_i)
                    .unwrap()
                    .max(gxtb_mfx_average_exponent(atomic_number, local_j).unwrap());
                let effective = gxtb_mfx_effective_pair_hardness(
                    ui,
                    uj,
                    xi,
                    local_i,
                    local_j,
                    local_i == local_j,
                )
                .unwrap();
                let actual =
                    mfx_screened_gamma_from_effective_hardness(0.0, 0.0, effective, parameters)
                        .unwrap();
                assert_close(
                    actual,
                    reference,
                    2.0e-14,
                    &format!(
                        "released onsite gamma for Z={atomic_number}, shells ({local_i},{local_j})"
                    ),
                );
            }
        }
    }
}

#[test]
fn gxtb_mfx_ao_gamma_from_tables_expands_shell_pairs_to_ao_pairs() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let reference_distances = array![[0.0, 1.65, 1.65], [1.65, 0.0, 1.8], [1.65, 1.8, 0.0]];
    let parameters =
        gxtb::exchange::mulliken::Kernel::with_gxtb_2025_range_defaults(0.44, 0.07, 1.0);

    let gamma =
        gxtb_mfx_ao_gamma_from_tables(&structure, &basis, reference_distances.view(), parameters)
            .unwrap();

    let oxygen_p_hydrogen_distance = (1.4_f64 * 1.4 + 1.1_f64 * 1.1).sqrt();
    let oxygen_p_hydrogen_hardness = gxtb_mfx_effective_pair_hardness(
        gxtb_mfx_shell_hardness(8, 1).unwrap(),
        gxtb_mfx_shell_hardness(1, 0).unwrap(),
        1.0,
        1,
        0,
        false,
    )
    .unwrap();
    let oxygen_p_hydrogen = mfx_screened_gamma_from_effective_hardness(
        oxygen_p_hydrogen_distance,
        1.65,
        oxygen_p_hydrogen_hardness,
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

    let oxygen_sp_hardness = gxtb_mfx_effective_pair_hardness(
        gxtb_mfx_shell_hardness(8, 0).unwrap(),
        gxtb_mfx_shell_hardness(8, 1).unwrap(),
        1.0,
        0,
        1,
        false,
    )
    .unwrap();
    let oxygen_sp_onsite =
        mfx_screened_gamma_from_effective_hardness(0.0, 0.0, oxygen_sp_hardness, parameters)
            .unwrap();
    assert_close(
        gamma[[0, 1]],
        oxygen_sp_onsite,
        1.0e-15,
        "onsite O(s)-O(p) AO-expanded gamma",
    );
}

#[test]
fn kfock_parameter_table_replay_gamma_density_source() {
    let structure = magnetite_fe3o4_pbc_structure();
    let basis = magnetite_fe3o4_shell_shape_basis(&structure);
    let reference_distances = gxtb_mfx_reference_distances_from_tables(&structure).unwrap();
    let gamma = gxtb_mfx_ao_gamma_from_tables_periodic_images(
        &structure,
        &basis,
        reference_distances.view(),
        gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults(),
        central_translation().view(),
    )
    .unwrap();

    let density = synthetic_symmetric_matrix(basis.nao(), 0.42, 0.006);
    let source_family = gxtb_kfock_product_sources(&basis, density.view(), density.view()).unwrap();
    let parameter_table = gxtb_kfock_parameter_table_from_ao_gamma(&basis, gamma.view()).unwrap();

    let produced =
        gxtb_kfock_product_source_from_parameter_table(&basis, &source_family, &parameter_table)
            .unwrap();
    let expected = hadamard_product(&gamma, &density);
    assert_matrix_close(
        produced.view(),
        expected.view(),
        1.0e-12,
        "PBC Fe3O4 lambda-kappa source-producer gamma-density source",
    );
}

#[test]
fn kfock_source_producer_exposes_eq153_eq159_paper_planes() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = synthetic_symmetric_matrix(basis.nao(), 0.37, 0.011);
    let overlap = synthetic_symmetric_matrix(basis.nao(), 0.91, 0.004);

    let source_family =
        gxtb_kfock_density_products(&basis, density.view(), overlap.view()).unwrap();

    let density_overlap_product = density.dot(&overlap);
    let overlap_density_product = overlap.dot(&density);
    let expected_dual_density = ofx_dual_density(density.view(), overlap.view()).unwrap();
    let expected_half_overlap_density_overlap_product = overlap.dot(&density).dot(&overlap) * 0.5;

    assert_matrix_close(
        source_family.density_overlap_product.view(),
        density_overlap_product.view(),
        1.0e-14,
        "SI Eq. 153 source-family P*S plane",
    );
    assert_matrix_close(
        source_family.overlap_density_product.view(),
        overlap_density_product.view(),
        1.0e-14,
        "SI Eq. 153 source-family S*P plane",
    );
    assert_matrix_close(
        source_family.dual_density.view(),
        expected_dual_density.view(),
        1.0e-14,
        "SI Eq. 156/159 source-family Ptilde plane",
    );
    assert_matrix_close(
        source_family.half_overlap_density_overlap_product.view(),
        expected_half_overlap_density_overlap_product.view(),
        1.0e-14,
        "line-3220 source-family 0.5*S*P*S plane",
    );
    assert_matrix_close(
        source_family.density.view(),
        density.view(),
        0.0,
        "SI Eq. 153 source-family P plane",
    );
    assert_matrix_close(
        source_family.general.density_overlap_product.view(),
        source_family.density_overlap_product.view(),
        0.0,
        "paper source-family exposes the existing general PS producer plane",
    );
    assert_matrix_close(
        source_family
            .general
            .half_overlap_density_overlap_product
            .view(),
        source_family.half_overlap_density_overlap_product.view(),
        0.0,
        "paper source-family exposes the existing general 0.5*SPS producer plane",
    );
    assert_matrix_close(
        source_family.general.density.view(),
        source_family.density.view(),
        0.0,
        "paper source-family exposes the existing general P producer plane",
    );
}

#[test]
fn kfock_eq153_gamma_density_source_uses_paper_density_not_lambda0() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let reference_distances = gxtb_mfx_reference_distances_from_tables(&structure).unwrap();
    let gamma = gxtb_mfx_ao_gamma_from_tables(
        &structure,
        &basis,
        reference_distances.view(),
        gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults(),
    )
    .unwrap();
    let density = synthetic_symmetric_matrix(basis.nao(), 0.42, 0.006);
    let overlap = synthetic_symmetric_matrix(basis.nao(), 0.87, 0.009);

    let produced = gxtb_kfock_eq153_gamma_density_product_source_from_ao_gamma(
        &basis,
        density.view(),
        overlap.view(),
        gamma.view(),
    )
    .unwrap();
    let expected = hadamard_product(&gamma, &density);

    assert_matrix_close(
        produced.view(),
        expected.view(),
        1.0e-12,
        "SI Eq. 153 source producer gamma o P uses the density plane, not Eq. 155 Lambda0",
    );
}

#[test]
fn kfock_onsite_fx_x6_is_live_descriptor_not_eq155_lambda0_table() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let live_x6 = matrix_from_rows(
        &fixture.current_source_candidate_base_prefix,
        "current onsite-FX x6",
    );
    let eq155_lambda = gxtb_ofx_lambda_from_onecenter_table(&structure, &basis, 0.15).unwrap();

    let comparison = gxtb_kfock_compare_onsite_fx_x6_to_eq155_lambda(
        &basis,
        live_x6.view(),
        eq155_lambda.view(),
        1.0e-12,
    )
    .unwrap();

    assert!(
        comparison.paper_term.contains("Eq. 155/159"),
        "comparison should identify the paper onsite-FX Lambda term"
    );
    assert!(
        !comparison.matches_eq155_lambda,
        "water call-2 onsite-FX x6 must remain a live descriptor payload, not a Lambda0 retune"
    );
    assert!(
        comparison.max_abs_delta_to_eq155_lambda > 5.0e-4,
        "live onsite-FX x6 should differ materially from alpha*Eq.155 Lambda0, max delta = {}",
        comparison.max_abs_delta_to_eq155_lambda
    );
    assert!(
        (live_x6[[0, 1]] - eq155_lambda[[0, 1]]).abs() > 5.0e-4,
        "O-local s/p x6 value should not be reassigned to Eq. 155 Lambda0"
    );
    assert_close(
        GXTB_COMBINED_EXCHANGE_SCALE_DEFAULT,
        1.0,
        0.0,
        "released get_kfock replay is the default exclusive whole-SCF exchange owner",
    );
}

#[test]
fn kfock_onsite_fx_x6_family_uses_fixed_lambda0_and_pg_fock_kq_inputs() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let eq155_lambda = gxtb_ofx_lambda_from_onecenter_table(&structure, &basis, 0.15).unwrap();
    let charge_exchange = gxtb_fock_charge_exchange_scaling_by_atom_shell(&basis).unwrap();

    let live_x6_group = fixture
        .cache_scan
        .unchanged_nonzero_base_groups
        .iter()
        .find(|group| group.base_address == "0x101f15960")
        .expect("live onsite-FX x6 descriptor family");
    let negative_lambda_kq_group = fixture
        .cache_scan
        .unchanged_nonzero_base_groups
        .iter()
        .find(|group| group.base_address == "0x101f159c0")
        .expect("adjacent negative Lambda0*pg_fock_kq producer family");
    let live_x6 = matrix_from_rows(&live_x6_group.base_prefix, "live onsite-FX x6 group");
    let negative_lambda_kq = matrix_from_rows(
        &negative_lambda_kq_group.base_prefix,
        "negative Lambda0*pg_fock_kq group",
    );

    assert_eq!(
        live_x6_group.aliases, fixture.cache_scan.current_source_candidate_aliases,
        "current live x6 group must remain the reviewed unchanged descriptor family"
    );
    assert!(
        negative_lambda_kq_group
            .aliases
            .iter()
            .any(|alias| alias == "cache_plus_0x1a0"),
        "neighboring producer group should preserve the raw cache+0x1a0 alias evidence"
    );

    let o_p_charge_exchange = charge_exchange[[1, 0]];
    assert_close(
        negative_lambda_kq[[0, 1]],
        -eq155_lambda[[0, 1]] * o_p_charge_exchange,
        1.0e-15,
        "adjacent x6-family O(s,p) field = -alpha * Lambda0_sp * pg_fock_kq_p",
    );
    assert_close(
        negative_lambda_kq[[0, 2]],
        -eq155_lambda[[0, 2]] * o_p_charge_exchange,
        1.0e-15,
        "adjacent x6-family O(s,p_y) field = -alpha * Lambda0_sp * pg_fock_kq_p",
    );
    assert_close(
        negative_lambda_kq[[0, 5]],
        -eq155_lambda[[0, 1]] * 0.5 * o_p_charge_exchange,
        1.0e-15,
        "adjacent x6-family lower local-shell branch retains the half-scaled Lambda0*pg_fock_kq evidence",
    );
    assert!(
        live_x6[[0, 1]] > eq155_lambda[[0, 1]],
        "live x6 is a runtime get_gons output built from Lambda0 plus runtime source data, not the bare Eq.155 table"
    );
    assert!(
        (live_x6[[0, 1]] - negative_lambda_kq[[0, 1]]).abs() > 3.0e-2,
        "the live x6 output and the adjacent negative Lambda0*pg_fock_kq field must remain separate binary producer fields"
    );
}

#[test]
fn kfock_spin_resolved_product_source_path_runs_for_pbc_fe3o4() {
    let structure = magnetite_fe3o4_pbc_structure();
    assert_eq!(structure.periodic, PeriodicBoundary::Bulk);
    assert_eq!(structure.num_unpaired, 4);

    let basis = magnetite_fe3o4_shell_shape_basis(&structure);
    let reference_distances = gxtb_mfx_reference_distances_from_tables(&structure).unwrap();
    let finite_gamma = gxtb_mfx_ao_gamma_from_tables(
        &structure,
        &basis,
        reference_distances.view(),
        gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults(),
    )
    .unwrap();
    let pbc_central_gamma = gxtb_mfx_ao_gamma_from_tables_periodic_images(
        &structure,
        &basis,
        reference_distances.view(),
        gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults(),
        central_translation().view(),
    )
    .unwrap();
    assert_matrix_close(
        pbc_central_gamma.view(),
        finite_gamma.view(),
        1.0e-13,
        "PBC central-image MFX gamma parity with finite helper",
    );

    let a = structure.lattice.as_ref().unwrap().vectors[(0, 0)];
    let pbc_image_gamma = gxtb_mfx_ao_gamma_from_tables_periodic_images(
        &structure,
        &basis,
        reference_distances.view(),
        gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults(),
        cubic_nearest_translations(a).view(),
    )
    .unwrap();
    let mut max_image_delta: Real = 0.0;
    for ((row, col), &value) in pbc_image_gamma.indexed_iter() {
        max_image_delta = max_image_delta.max((value - pbc_central_gamma[[row, col]]).abs());
    }
    assert!(
        max_image_delta > 1.0e-12,
        "nearest-image PBC gamma should differ from the central-only source"
    );

    let overlap = synthetic_symmetric_matrix(basis.nao(), 1.0, 0.003);
    let alpha_density = synthetic_symmetric_matrix(basis.nao(), 0.70, 0.005);
    let beta_density = synthetic_symmetric_matrix(basis.nao(), 0.46, -0.004);
    let onecenter = synthetic_onecenter_tensor_for_basis(&basis);
    let parameter_table =
        gxtb_kfock_parameter_table_from_ao_gamma(&basis, pbc_image_gamma.view()).unwrap();

    let spin_cache = gxtb_kfock_spin_resolved_ao_cache_from_onecenter_tensor_and_parameter_table(
        &structure,
        &basis,
        overlap.view(),
        alpha_density.view(),
        beta_density.view(),
        onecenter.clone(),
        parameter_table.clone(),
    )
    .unwrap();

    let alpha_single = gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table(
        &structure,
        &basis,
        overlap.view(),
        alpha_density.view(),
        onecenter.clone(),
        parameter_table.clone(),
    )
    .unwrap()
        * 2.0;
    let beta_single = gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table(
        &structure,
        &basis,
        overlap.view(),
        beta_density.view(),
        onecenter,
        parameter_table,
    )
    .unwrap()
        * 2.0;

    assert_matrix_close(
        spin_cache.alpha.view(),
        alpha_single.view(),
        1.0e-10,
        "PBC Fe3O4 unrestricted alpha get_kfock cache",
    );
    assert_matrix_close(
        spin_cache.beta.view(),
        beta_single.view(),
        1.0e-10,
        "PBC Fe3O4 unrestricted beta get_kfock cache",
    );

    let mut max_spin_split: Real = 0.0;
    for ((row, col), &value) in spin_cache.alpha.indexed_iter() {
        max_spin_split = max_spin_split.max((value - spin_cache.beta[[row, col]]).abs());
    }
    assert!(
        max_spin_split > 1.0e-10,
        "unrestricted alpha/beta get_kfock caches should remain distinct"
    );
}

#[test]
fn kfock_hadamard_complete_scaled_matches_manual_block_formula_for_synthetic_cecl3() {
    let structure = cecl3_spin_probe_structure();
    assert_eq!(structure.num_unpaired, 1);
    let basis = cecl3_shell_shape_basis(&structure);
    assert_eq!(
        basis.nao_sh[0], 7,
        "synthetic CeCl3 probe must expose a Ce f-shell AO block"
    );
    let nao = basis.nao;
    let nat = structure.natoms;

    let var760 = synthetic_rectangular_source(nao, 1.10, 0.021, 0.013);
    let c2_shell = synthetic_rectangular_source(nao, -0.70, 0.017, -0.011);
    let c2_atom = synthetic_rectangular_source(nao, 0.40, -0.015, 0.019);
    let c2_onsite = synthetic_rectangular_source(nao, 0.90, 0.009, 0.023);
    let c3_shell = synthetic_rectangular_source(nao, -1.20, -0.014, 0.008);
    let c3_atom = synthetic_rectangular_source(nao, 0.55, 0.025, -0.016);
    let c3_onsite = synthetic_rectangular_source(nao, -0.35, -0.012, -0.018);

    let shell1 = synthetic_shell_pair_scale(&basis, 0.17);
    let shell2 = synthetic_shell_pair_scale(&basis, -0.23);
    let shell3 = synthetic_shell_pair_scale(&basis, 0.31);
    let atom1 = synthetic_atom_pair_scale(nat, -0.19);
    let atom2 = synthetic_atom_pair_scale(nat, 0.29);
    let atom3 = synthetic_atom_pair_scale(nat, -0.37);
    let fx1 = synthetic_rank4_atom_shell_tensor(&basis, 0.41);
    let fx2 = synthetic_rank4_atom_shell_tensor(&basis, -0.43);
    let fx3 = synthetic_rank4_atom_shell_tensor(&basis, 0.47);
    let ri1 = synthetic_rank4_atom_shell_tensor(&basis, -0.53);
    let ri2 = synthetic_rank4_atom_shell_tensor(&basis, 0.59);
    let ri3 = synthetic_rank4_atom_shell_tensor(&basis, -0.61);

    let descriptor_sources = GxtbKfockHadamardDescriptorSources {
        density_overlap_source_matrix: Some(var760.view()),
        cluster2_shell_source: Some(c2_shell.view()),
        cluster2_atom_source: Some(c2_atom.view()),
        cluster2_onsite_source: Some(c2_onsite.view()),
        cluster3_shell_source: Some(c3_shell.view()),
        cluster3_atom_source: Some(c3_atom.view()),
        cluster3_onsite_source: Some(c3_onsite.view()),
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_released_literal_prefactors(
        GxtbKfockHadamardScaleViews {
            shell_scale: shell1.view(),
            atom_scale: atom1.view(),
            onsite_fx_tensor: fx1.view(),
            onsite_ri_tensor: ri1.view(),
        },
        GxtbKfockHadamardScaleViews {
            shell_scale: shell2.view(),
            atom_scale: atom2.view(),
            onsite_fx_tensor: fx2.view(),
            onsite_ri_tensor: ri2.view(),
        },
        GxtbKfockHadamardScaleViews {
            shell_scale: shell3.view(),
            atom_scale: atom3.view(),
            onsite_fx_tensor: fx3.view(),
            onsite_ri_tensor: ri3.view(),
        },
    );

    let mut actual = Array2::<Real>::zeros((nao, nao));
    gxtb_kfock_hadamard_add_complete_scaled(&mut actual, &basis, &descriptor_sources, &scales)
        .unwrap();

    let mut expected = Array2::<Real>::zeros((nao, nao));
    manual_shell_hadamard_update(
        &mut expected,
        &var760,
        &basis,
        &shell1,
        scales.overlap_density_terms.shell_prefactor,
    );
    manual_atom_hadamard_update(
        &mut expected,
        &var760,
        &basis,
        &atom1,
        scales.overlap_density_terms.atom_prefactor,
    );
    manual_rank4_atom_shell_hadamard_update(
        &mut expected,
        &var760,
        &basis,
        &fx1,
        scales.overlap_density_terms.onsite_fx_prefactor,
    );
    manual_rank4_atom_shell_hadamard_update(
        &mut expected,
        &var760,
        &basis,
        &ri1,
        scales.overlap_density_terms.onsite_ri_prefactor,
    );

    manual_rank4_atom_shell_hadamard_update(
        &mut expected,
        &c2_shell,
        &basis,
        &fx2,
        scales.sandwiched_density_terms.onsite_fx_prefactor,
    );
    manual_rank4_atom_shell_hadamard_update(
        &mut expected,
        &c2_atom,
        &basis,
        &ri2,
        scales.sandwiched_density_terms.onsite_ri_prefactor,
    );
    manual_shell_hadamard_update(
        &mut expected,
        &c2_onsite,
        &basis,
        &shell2,
        scales.sandwiched_density_terms.shell_prefactor,
    );

    manual_shell_hadamard_update(
        &mut expected,
        &c3_shell,
        &basis,
        &shell3,
        scales.density_terms.shell_prefactor,
    );
    manual_rank4_atom_shell_hadamard_update(
        &mut expected,
        &c3_atom,
        &basis,
        &fx3,
        scales.density_terms.onsite_fx_prefactor,
    );
    manual_rank4_atom_shell_hadamard_update(
        &mut expected,
        &c3_onsite,
        &basis,
        &ri3,
        scales.density_terms.onsite_ri_prefactor,
    );

    assert_matrix_close(
        actual.view(),
        expected.view(),
        1.0e-12,
        "synthetic CeCl3 descriptor-complete get_kfock Hadamard helper branch",
    );

    let ce_f_ao = basis.iao_sh[0] + basis.nao_sh[0] - 1;
    let first_cl_d_shell = basis.ish_at[1] + 2;
    let cl_d_ao = basis.iao_sh[first_cl_d_shell] + basis.nao_sh[first_cl_d_shell] - 1;
    assert!(
        actual[[ce_f_ao, cl_d_ao]].abs() > 1.0e-8,
        "Ce f to Cl d AO block must be actively routed through shell/tensor Hadamard helpers"
    );
}

#[test]
fn kfock_runtime_weighted_energy_matches_spin_pbc_fe3o4_cache_branch() {
    let structure = magnetite_fe3o4_pbc_structure();
    let basis = magnetite_fe3o4_shell_shape_basis(&structure);
    let reference_distances = gxtb_mfx_reference_distances_from_tables(&structure).unwrap();
    let a = structure.lattice.as_ref().unwrap().vectors[(0, 0)];
    let pbc_image_gamma = gxtb_mfx_ao_gamma_from_tables_periodic_images(
        &structure,
        &basis,
        reference_distances.view(),
        gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults(),
        cubic_nearest_translations(a).view(),
    )
    .unwrap();

    let overlap = synthetic_symmetric_matrix(basis.nao(), 1.0, 0.003);
    let alpha_density = synthetic_symmetric_matrix(basis.nao(), 0.70, 0.005);
    let beta_density = synthetic_symmetric_matrix(basis.nao(), 0.46, -0.004);
    let onecenter = synthetic_onecenter_tensor_for_basis(&basis);
    let parameter_table =
        gxtb_kfock_parameter_table_from_ao_gamma(&basis, pbc_image_gamma.view()).unwrap();

    let alpha_cache = gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table(
        &structure,
        &basis,
        overlap.view(),
        alpha_density.view(),
        onecenter.clone(),
        parameter_table.clone(),
    )
    .unwrap();
    let beta_cache = gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table(
        &structure,
        &basis,
        overlap.view(),
        beta_density.view(),
        onecenter.clone(),
        parameter_table.clone(),
    )
    .unwrap();
    let expected_recovered = 2.0
        * (mfx_energy_from_fock(alpha_cache.view(), alpha_density.view()).unwrap()
            + mfx_energy_from_fock(beta_cache.view(), beta_density.view()).unwrap());

    let kfock = GxtbKfockDenseFock::from_onecenter_shell_tensor_and_parameter_table(
        onecenter,
        parameter_table,
    )
    .unwrap();
    let mut contribution = gxtb::exchange::Fock::with_kfock_runtime(
        gxtb::exchange::mulliken::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap(),
        gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap(),
        kfock,
        GxtbExchangeTermWeights {
            mfx: 0.0,
            ofx: 0.0,
            combined_exchange: 1.0,
            same_center_mfx: 1.0,
            open_shell_same_center_mfx: 1.0,
        },
    )
    .unwrap();

    let densities = vec![alpha_density.clone(), beta_density.clone()];
    let energy = contribution
        .component_energy_for_density(&structure, &basis, &overlap, &densities, 2)
        .unwrap();

    assert_close(
        energy.combined_exchange,
        expected_recovered,
        1.0e-10,
        "weighted recovered get_kfock energy equals explicit Fe3O4 spin/PBC cache contraction",
    );
    assert_close(
        energy.separate_exchange_total,
        0.0,
        1.0e-14,
        "zero MFX/OFX weights leave no paper-owned dense-exchange scalar",
    );
    assert_close(
        energy.total,
        expected_recovered,
        1.0e-10,
        "zero MFX/OFX weights leave recovered Fe3O4 get_kfock branch as the dense-exchange runtime scalar",
    );
    assert!(
        (alpha_cache - beta_cache)
            .iter()
            .fold(0.0 as Real, |acc, value| acc.max(value.abs()))
            > 1.0e-10,
        "magnetized Fe3O4 alpha/beta recovered get_kfock caches must remain split"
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

#[test]
fn ofx_eq156_spin_resolved_windows_follow_charge_magnetization_variables() {
    let structure = cecl3_spin_probe_structure();
    let basis = cecl3_shell_shape_basis(&structure);
    let overlap = synthetic_symmetric_matrix(basis.nao(), 1.0, 0.002);
    let alpha_density = synthetic_symmetric_matrix(basis.nao(), 0.72, 0.004);
    let beta_density = synthetic_symmetric_matrix(basis.nao(), 0.39, -0.003);

    let spin_windows = gxtb_ofx_eq156_spin_resolved_dual_density_charge_source_windows(
        &basis,
        overlap.view(),
        alpha_density.view(),
        beta_density.view(),
    )
    .expect("build unrestricted SI Eq.156 alpha/beta descriptors");

    let charge_density = &alpha_density + &beta_density;
    let magnetization_density = &alpha_density - &beta_density;
    let charge_expected =
        gxtb_ofx_dual_density_charge_source_window(&basis, overlap.view(), charge_density.view())
            .unwrap();
    let magnetization_expected = gxtb_ofx_dual_density_charge_source_window(
        &basis,
        overlap.view(),
        magnetization_density.view(),
    )
    .unwrap();

    assert_matrix_close(
        spin_windows.charge.dual_density.view(),
        charge_expected.dual_density.view(),
        1.0e-12,
        "SI Eq.119 charge dual-density descriptor",
    );
    assert_tensor3_close(
        spin_windows.magnetization.shell_pair_charge_window.view(),
        magnetization_expected.shell_pair_charge_window.view(),
        1.0e-12,
        "SI Eq.119 shell-pair magnetization descriptor",
    );
    assert!(
        (&spin_windows.alpha.dual_density - &spin_windows.beta.dual_density)
            .iter()
            .fold(0.0 as Real, |acc, value| acc.max(value.abs()))
            > 1.0e-8,
        "unrestricted Eq.156 alpha and beta descriptors should remain distinct"
    );
}

#[test]
fn get_gons_eq155_spin_resolved_windows_keep_same_spin_channels_separate() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let shape = gxtb_fock_onecenter_exchange_tensor_from_tables(&structure, &basis)
        .unwrap()
        .dim();

    let alpha_source = Array3::from_shape_fn(shape, |(target, source, atom)| {
        0.05 + 0.013 * target as Real - 0.007 * source as Real + 0.002 * atom as Real
    });
    let beta_source = Array3::from_shape_fn(shape, |(target, source, atom)| {
        -0.02 + 0.004 * target as Real + 0.011 * source as Real - 0.001 * atom as Real
    });

    let spin = gxtb_ofx_eq155_get_gons_spin_resolved_onecenter_tensors_from_charge_source_windows(
        &structure,
        &basis,
        alpha_source.view(),
        beta_source.view(),
    )
    .expect("build spin-resolved SI Eq.155/159 one-center tensors");
    let alpha =
        gxtb_onsite_source_tensors_from_charge_window(&structure, &basis, alpha_source.view())
            .unwrap();
    let beta =
        gxtb_onsite_source_tensors_from_charge_window(&structure, &basis, beta_source.view())
            .unwrap();

    assert_tensor3_close(
        spin.alpha.source_charge_scaled_lambda.view(),
        alpha.source_charge_scaled_lambda.view(),
        1.0e-14,
        "spin-resolved alpha Eq.155 live tensor",
    );
    assert_tensor3_close(
        spin.beta.source_charge_scaled_lambda.view(),
        beta.source_charge_scaled_lambda.view(),
        1.0e-14,
        "spin-resolved beta Eq.155 live tensor",
    );
    assert_tensor3_close(
        spin.charge_eq155_lambda.view(),
        (&alpha.source_charge_scaled_lambda + &beta.source_charge_scaled_lambda).view(),
        1.0e-14,
        "SI Eq.119 charge Eq.155 tensor",
    );
    assert!(
        (&spin.alpha.source_charge_scaled_lambda - &spin.beta.source_charge_scaled_lambda)
            .iter()
            .fold(0.0 as Real, |acc, value| acc.max(value.abs()))
            > 1.0e-10,
        "alpha/beta Eq.155 tensors should not collapse in an unrestricted descriptor"
    );
}

#[test]
fn kfock_spin_resolved_eq156_replay_matches_channelwise_d4_off_replay() {
    let structure = cecl3_spin_probe_structure();
    let basis = cecl3_shell_shape_basis(&structure);
    let overlap = synthetic_symmetric_matrix(basis.nao(), 1.0, 0.002);
    let alpha_density = synthetic_symmetric_matrix(basis.nao(), 0.61, 0.003);
    let beta_density = synthetic_symmetric_matrix(basis.nao(), 0.42, -0.002);
    let gamma = synthetic_shell_constant_gamma_for_basis(&basis);
    let parameter_table = gxtb_kfock_parameter_table_from_ao_gamma(&basis, gamma.view()).unwrap();

    let spin = gxtb_kfock_spin_resolved_ao_cache_from_eq156_dual_density_charge_source_and_parameter_table(
        &structure,
        &basis,
        overlap.view(),
        alpha_density.view(),
        beta_density.view(),
        parameter_table.clone(),
    )
    .expect("replay unrestricted Eq.156 -> Eq.155/159 -> get_kfock cache");

    let alpha_onecenter = gxtb_kfock_charge_scaled_onecenter_tensor_from_dual_density(
        &structure,
        &basis,
        overlap.view(),
        alpha_density.view(),
    )
    .unwrap();
    let beta_onecenter = gxtb_kfock_charge_scaled_onecenter_tensor_from_dual_density(
        &structure,
        &basis,
        overlap.view(),
        beta_density.view(),
    )
    .unwrap();
    let alpha_expected = gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table(
        &structure,
        &basis,
        overlap.view(),
        alpha_density.view(),
        alpha_onecenter,
        parameter_table.clone(),
    )
    .unwrap();
    let beta_expected = gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table(
        &structure,
        &basis,
        overlap.view(),
        beta_density.view(),
        beta_onecenter,
        parameter_table,
    )
    .unwrap();

    assert_matrix_close(
        spin.alpha.view(),
        alpha_expected.view(),
        1.0e-12,
        "unrestricted alpha Eq.156 K-Fock replay",
    );
    assert_matrix_close(
        spin.beta.view(),
        beta_expected.view(),
        1.0e-12,
        "unrestricted beta Eq.156 K-Fock replay",
    );
    assert!(
        (&spin.alpha - &spin.beta)
            .iter()
            .fold(0.0 as Real, |acc, value| acc.max(value.abs()))
            > 1.0e-10,
        "unrestricted Eq.156 K-Fock replay must keep alpha/beta AO caches split"
    );
}

fn current_water_mfx_plus_ofx_fixture_exchange(
    structure: &Structure,
    basis: &BasisSet,
    overlap: Array2<Real>,
    density: Array2<Real>,
) -> Array2<Real> {
    let contribution =
        gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_defaults(structure, basis).unwrap();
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
fn kfock_water_ao_fock_cache_fixture_records_current_exchange_gap() {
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
    assert!(
        summary.max_abs < 5.0e-2,
        "the recovered scalar producer and SP source should reduce the historical water cache residual below 0.05; got {:.16e}",
        summary.max_abs
    );
    assert_eq!(summary.max_row, 0);
    assert_eq!(summary.max_col, 0);
    assert_close(
        summary.expected_at_max - summary.actual_at_max,
        -3.991_948_685_855_934e-2,
        5.0e-13,
        "water get_kfock AO-cache fixture recovered-source residual at F(0,0)",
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
fn kfock_ao_cache_from_onecenter_tensor_matches_gxtb_binary_ao_cache() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");
    let expected = matrix_from_rows(&fixture.ao_fock_cache, "MFX binary AO Fock cache");
    let onecenter_shell_tensor =
        onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);

    let parameter_table = gxtb_kfock_parameter_table_from_element_shell_rules(
        &structure,
        &basis,
        gxtb_kfock_global_upstream_element_shell_source_producer_rules(),
    )
    .expect("materialize explicit historical water source table");
    let actual = gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table(
        &structure,
        &basis,
        overlap.view(),
        density.view(),
        onecenter_shell_tensor,
        parameter_table,
    )
    .expect("replay recovered finite get_kfock MFX path");

    assert_matrix_close(
        actual.view(),
        expected.view(),
        1.0e-8,
        "recovered finite get_kfock MFX path against g-xTB binary AO cache",
    );
}

#[test]
fn kfock_table_onecenter_tensor_and_parameter_source_domain_cover_non_ho_shells() {
    let alpha = gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults().fock_exchange_fraction;

    let cecl3 = cecl3_spin_probe_structure();
    let cecl3_basis = cecl3_shell_shape_basis(&cecl3);
    let cecl3_runtime = GxtbKfockDenseFock::from_gxtb_tables(&cecl3, &cecl3_basis)
        .expect("build Ce/Cl f-d-p-s table-derived one-center source tensor");
    let cecl3_tensor = cecl3_runtime.onecenter_shell_tensor();
    assert_eq!(cecl3_tensor.dim(), (4, 4, 4));
    assert_close(
        cecl3_tensor[[0, 0, 0]],
        alpha * gxtb_onecenter_exchange_integral(58, 3, 3).unwrap(),
        1.0e-15,
        "Ce(f)-Ce(f) scaled one-center source tensor",
    );
    assert_close(
        cecl3_tensor[[0, 1, 0]],
        alpha * gxtb_onecenter_exchange_integral(58, 3, 2).unwrap(),
        1.0e-15,
        "Ce(f)-Ce(d) scaled one-center source tensor",
    );
    assert_close(
        cecl3_tensor[[2, 2, 1]],
        alpha * gxtb_onecenter_exchange_integral(17, 2, 2).unwrap(),
        1.0e-15,
        "Cl(d)-Cl(d) scaled one-center source tensor",
    );
    assert_close(
        cecl3_tensor[[3, 0, 1]],
        0.0,
        0.0,
        "unused Cl local-shell slot remains zero in max-shell tensor",
    );

    let structure = magnetite_fe3o4_pbc_structure();
    let basis = magnetite_fe3o4_shell_shape_basis(&structure);
    let runtime = GxtbKfockDenseFock::from_gxtb_tables(&structure, &basis)
        .expect("build Fe/O table-derived one-center source tensor");
    let onecenter = runtime.onecenter_shell_tensor();
    assert_eq!(onecenter.dim(), (3, 3, 7));
    assert_close(
        onecenter[[0, 0, 0]],
        alpha * gxtb_onecenter_exchange_integral(26, 2, 2).unwrap(),
        1.0e-15,
        "Fe(d)-Fe(d) scaled one-center source tensor",
    );
    assert_close(
        onecenter[[0, 1, 0]],
        alpha * gxtb_onecenter_exchange_integral(26, 2, 0).unwrap(),
        1.0e-15,
        "Fe(d)-Fe(s) scaled one-center source tensor",
    );
    assert_close(
        onecenter[[2, 0, 3]],
        0.0,
        0.0,
        "unused O local-shell slot remains zero in Fe3O4 max-shell tensor",
    );

    let reference_distances = gxtb_mfx_reference_distances_from_tables(&structure).unwrap();
    let gamma = gxtb_mfx_ao_gamma_from_tables_periodic_images(
        &structure,
        &basis,
        reference_distances.view(),
        gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults(),
        central_translation().view(),
    )
    .unwrap();
    let parameter_table = gxtb_kfock_parameter_table_from_ao_gamma(&basis, gamma.view())
        .expect("build non-H/O source-producer parameter table from shell gamma");
    let runtime = runtime.with_parameter_table(parameter_table);
    let overlap = synthetic_symmetric_matrix(basis.nao(), 1.0, 0.003);
    let density = synthetic_symmetric_matrix(basis.nao(), 0.42, 0.006);

    let cache = runtime
        .fock_matrix_for_density(&structure, &basis, overlap.view(), density.view())
        .expect("run non-H/O table one-center plus parameter-table source producer");

    assert_eq!(cache.dim(), (basis.nao(), basis.nao()));
    let mut max_abs: Real = 0.0;
    for ((row, col), &value) in cache.indexed_iter() {
        assert!(
            value.is_finite(),
            "non-H/O get_kfock table path cache({row},{col}) must be finite, got {value}"
        );
        max_abs = max_abs.max(value.abs());
    }
    assert!(
        max_abs > 1.0e-10,
        "non-H/O get_kfock table path should produce a finite nonzero AO cache"
    );

    let mut contribution =
        gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
            .expect("build default non-H/O combined dense exchange");
    let inactive = contribution.inactive_exchange_terms();
    assert!(
        inactive.is_empty(),
        "released get_kfock owner should leave no inactive exchange branch in the default runtime: {:?}",
        inactive
    );
    let qsh = Array1::zeros(basis.nsh);
    let densities = vec![density];
    let sources = contribution
        .source_generator_for_density_with_shell_charges(
            &structure,
            &basis,
            &overlap,
            &densities,
            1,
            Some(qsh.view()),
        )
        .expect("default non-H/O combined dense exchange should use the AO-gamma parameter table");
    let mut fock = vec![Array2::<Real>::zeros((basis.nao(), basis.nao()))];
    gxtb_apply_exchange_sources_to_fock(&basis, &overlap, &sources, &mut fock, 1)
        .expect("apply default non-H/O exchange sources");
    assert!(
        fock[0].iter().all(|value| value.is_finite()),
        "default non-H/O combined dense exchange Fock must stay finite",
    );
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: exhaustive 103-element exchange-table sweep; run with --features slow-tests --release
fn gxtb_exchange_source_tables_cover_supported_elements() {
    for atomic_number in 1..=103 {
        for lhs_angular in 0..4 {
            for rhs_angular in 0..4 {
                let value = gxtb_onecenter_exchange_integral(
                    atomic_number,
                    lhs_angular,
                    rhs_angular,
                )
                .unwrap_or_else(|| {
                    panic!(
                        "missing released one-center exchange row Z={atomic_number}, l=({lhs_angular},{rhs_angular})"
                    )
                });
                assert!(
                    value.is_finite(),
                    "released one-center exchange row Z={atomic_number}, l=({lhs_angular},{rhs_angular}) must be finite"
                );
            }
        }

        let shell_count = (0..4)
            .take_while(|&local_shell| {
                gxtb_mfx_shell_hardness(atomic_number, local_shell).is_some()
                    && gxtb_mfx_average_exponent(atomic_number, local_shell).is_some()
            })
            .count();
        assert!(
            shell_count > 0,
            "released source tables need at least one shell for Z={atomic_number}"
        );
        let element = Element::from_atomic_number(atomic_number as u8)
            .unwrap_or_else(|_| panic!("missing element enum for Z={atomic_number}"));
        let structure = structure_from_linear_elements(vec![element]);
        let angulars = (0..shell_count).collect::<Vec<_>>();
        let basis = shell_shape_basis_from_angulars(&structure, &[angulars]);
        let onecenter = gxtb_fock_onecenter_exchange_tensor_from_tables(&structure, &basis)
            .unwrap_or_else(|error| {
                panic!("one-center source constructor failed for Z={atomic_number}: {error}")
            });
        assert!(
            onecenter.iter().all(|value| value.is_finite()),
            "one-center source tensor must be finite for Z={atomic_number}"
        );

        let reference_distances = gxtb_mfx_reference_distances_from_tables(&structure)
            .unwrap_or_else(|error| {
                panic!("source-table reference distances failed for Z={atomic_number}: {error}")
            });
        let gamma = gxtb_mfx_ao_gamma_from_tables(
            &structure,
            &basis,
            reference_distances.view(),
            gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults(),
        )
        .unwrap_or_else(|error| {
            panic!("released-indexed AO gamma failed for Z={atomic_number}: {error}")
        });
        let source_table =
            gxtb_kfock_default_parameter_table(&structure, &basis).unwrap_or_else(|error| {
                panic!("default product-source table failed for Z={atomic_number}: {error}")
            });
        let expected = gxtb_kfock_parameter_table_from_ao_gamma(&basis, gamma.view())
            .unwrap_or_else(|error| {
                panic!("AO-gamma shell lowering failed for Z={atomic_number}: {error}")
            });

        assert_matrix_close(
            source_table.density.view(),
            expected.density.view(),
            0.0,
            &format!(
                "default source table uses the released-indexed AO-gamma owner for Z={atomic_number}"
            ),
        );
        assert!(source_table.density.iter().all(|value| value.is_finite()));
        assert!(
            source_table
                .density_overlap_product
                .iter()
                .chain(source_table.half_overlap_density_overlap_product.iter())
                .all(|value| *value == 0.0),
            "Eq.153 AO-gamma source selects only the density plane for Z={atomic_number}"
        );
    }
}

#[test]
fn kfock_eq155_159_shell_charge_source_builds_onecenter_tensor_from_source_shells() {
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    assert_eq!(
        basis.nsh, 4,
        "water fixture shell order is O(s,p), H(s), H(s)"
    );

    let shell_charges = array![0.25, -0.40, 0.10, -0.20];
    let tensor = gxtb_kfock_charge_scaled_onecenter_tensor_from_shell_charges(
        &structure,
        &basis,
        shell_charges.view(),
    )
    .expect("build SI Eq.155/159 charge-scaled one-center source tensor");
    let lambda0 = gxtb_fock_onecenter_exchange_tensor_from_tables(&structure, &basis)
        .expect("build fixed SI Eq.155 Lambda0 table");
    let charge_exchange = gxtb_fock_charge_exchange_scaling_by_atom_shell(&basis)
        .expect("build pg_fock_kq atom-shell descriptor");
    let alpha = gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults().fock_exchange_fraction;

    for atom in 0..structure.natoms {
        let shell_start = basis.ish_at[atom];
        for local_source in 0..basis.nsh_at[atom] {
            let q_shell = shell_charges[shell_start + local_source];
            let kq = charge_exchange[[local_source, atom]];
            for local_target in 0..basis.nsh_at[atom] {
                let expected =
                    alpha * lambda0[[local_target, local_source, atom]] * (1.0 - kq * q_shell);
                assert_close(
                    tensor[[local_target, local_source, atom]],
                    expected,
                    1.0e-15,
                    &format!(
                        "SI Eq.155/159 one-center source tensor ({local_target},{local_source},{atom})"
                    ),
                );
            }
        }
    }

    let table_only = GxtbKfockDenseFock::from_gxtb_tables(&structure, &basis)
        .expect("build fixed Eq.155 table-only get_kfock diagnostic");
    assert!(
        (tensor[[0, 1, 0]] - table_only.onecenter_shell_tensor()[[0, 1, 0]]).abs() > 1.0e-6,
        "nonzero source-shell charge must move the O(s,p) Eq.155/159 tensor entry"
    );
    assert_close(
        tensor[[1, 0, 1]],
        0.0,
        0.0,
        "unused local target slot on H atom remains zero",
    );
}

#[test]
fn get_gons_eq155_onecenter_tensors_recover_live_shell_charge_outputs() {
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let shell_charges = array![0.25, -0.40, 0.10, -0.20];

    let tensors = gxtb_ofx_eq155_get_gons_onecenter_tensors_from_shell_charges(
        &structure,
        &basis,
        shell_charges.view(),
    )
    .expect("recover tensor-level get_gons Eq.155/159 outputs from live shell charges");
    let lambda0 = gxtb_fock_onecenter_exchange_tensor_from_tables(&structure, &basis)
        .expect("build fixed SI Eq.155 Lambda0 table");
    let charge_exchange = gxtb_fock_charge_exchange_scaling_by_atom_shell(&basis)
        .expect("build pg_fock_kq atom-shell descriptor");
    let alpha = gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults().fock_exchange_fraction;

    assert_eq!(tensors.source_charge_scaled_lambda.dim(), lambda0.dim());
    assert_eq!(
        tensors.negative_lambda_charge_derivative.dim(),
        lambda0.dim()
    );
    assert_eq!(tensors.normalized_charge_scaled_lambda.dim(), lambda0.dim());
    assert_eq!(
        tensors.normalized_negative_lambda_charge_derivative.dim(),
        lambda0.dim()
    );

    for atom in 0..structure.natoms {
        let shell_start = basis.ish_at[atom];
        for local_source in 0..basis.nsh_at[atom] {
            let source_shell = shell_start + local_source;
            let angular = (basis.nao_sh[source_shell] - 1) / 2;
            let normalization = gxtb_onsite_exchange_angular_normalization(angular).unwrap_or(0.0);
            let q_shell = shell_charges[source_shell];
            let kq = charge_exchange[[local_source, atom]];
            for local_target in 0..basis.nsh_at[atom] {
                let lambda0_value = lambda0[[local_target, local_source, atom]];
                let expected_lambda = alpha * lambda0_value * (1.0 - kq * q_shell);
                let expected_derivative = -alpha * lambda0_value * kq;

                assert_close(
                    tensors.source_charge_scaled_lambda[[local_target, local_source, atom]],
                    expected_lambda,
                    1.0e-15,
                    &format!(
                        "tensor-level get_gons Eq.155 live Lambda ({local_target},{local_source},{atom})"
                    ),
                );
                assert_close(
                    tensors.negative_lambda_charge_derivative
                        [[local_target, local_source, atom]],
                    expected_derivative,
                    1.0e-15,
                    &format!(
                        "tensor-level get_gons Eq.159 derivative Lambda ({local_target},{local_source},{atom})"
                    ),
                );
                assert_close(
                    tensors.normalized_charge_scaled_lambda
                        [[local_target, local_source, atom]],
                    expected_lambda * normalization,
                    1.0e-15,
                    &format!(
                        "tensor-level get_gons normalized live Lambda ({local_target},{local_source},{atom})"
                    ),
                );
                assert_close(
                    tensors
                        .normalized_negative_lambda_charge_derivative
                        [[local_target, local_source, atom]],
                    expected_derivative * normalization,
                    1.0e-15,
                    &format!(
                        "tensor-level get_gons normalized derivative Lambda ({local_target},{local_source},{atom})"
                    ),
                );
            }
        }
    }

    assert_close(
        tensors.normalized_charge_scaled_lambda[[0, 0, 0]],
        0.0,
        0.0,
        "s-shell get_gons normalized output stays zero after wrapper zeroing",
    );
    assert!(
        tensors.normalized_charge_scaled_lambda[[0, 1, 0]].abs() > 1.0e-6,
        "p-shell get_gons normalized output must be recovered"
    );
}

#[test]
fn ofx_eq156_dual_density_charge_source_window_matches_binary_water_source_setup() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary Eq.156 density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary Eq.156 overlap");

    let window = gxtb_ofx_dual_density_charge_source_window(&basis, overlap.view(), density.view())
        .expect("build paper SI Eq.156 dual-density source window");

    let snapshots = fixture
        .cache_scan
        .source_setup_callsite_snapshots
        .as_deref()
        .expect("curated water fixture should preserve Eq.156 source setup snapshots");
    let diagonal_snapshot = snapshots
        .iter()
        .find(|snapshot| snapshot.source_line == 1582)
        .expect("line-1582 Eq.156 diagonal source setup snapshot");
    let column_sum_snapshot = snapshots
        .iter()
        .find(|snapshot| snapshot.source_line == 2505)
        .expect("line-2505 Eq.156 overlap-weighted column-sum source setup snapshot");

    let expected_density_overlap = matrix_from_rows(
        diagonal_snapshot
            .producer_matrix
            .as_deref()
            .expect("line-1582 producer should expose P*S"),
        "line-1582 producer matrix P*S",
    );
    let expected_overlap_weighted = matrix_from_rows(
        column_sum_snapshot
            .producer_matrix
            .as_deref()
            .expect("line-2505 producer should expose (P*S) o S"),
        "line-2505 producer matrix (P*S) o S",
    );

    assert_matrix_close(
        window.density_overlap.view(),
        expected_density_overlap.view(),
        5.0e-13,
        "SI Eq.156 binary producer P*S",
    );
    assert_matrix_close(
        window.overlap_weighted_density_overlap.view(),
        expected_overlap_weighted.view(),
        5.0e-13,
        "SI Eq.156 binary producer (P*S) o S",
    );

    for (idx, &actual) in window.dual_density_diagonal_source.iter().enumerate() {
        assert_close(
            actual,
            diagonal_snapshot
                .source_vector_from_producer
                .as_ref()
                .unwrap()[idx],
            5.0e-13,
            &format!("SI Eq.156 diag(P*S) source vector {idx}"),
        );
    }
    for (idx, &actual) in window.overlap_weighted_column_sum_source.iter().enumerate() {
        assert_close(
            actual,
            column_sum_snapshot
                .source_vector_from_producer
                .as_ref()
                .unwrap()[idx],
            5.0e-13,
            &format!("SI Eq.156 column-sum((P*S) o S) source vector {idx}"),
        );
    }

    for atom in 0..structure.natoms {
        let shell_start = basis.ish_at[atom];
        for local_target in 0..basis.nsh_at[atom] {
            for local_source in 0..basis.nsh_at[atom] {
                let target_shell = shell_start + local_target;
                let source_shell = shell_start + local_source;
                let target_start = basis.iao_sh[target_shell];
                let target_end = target_start + basis.nao_sh[target_shell];
                let source_start = basis.iao_sh[source_shell];
                let source_end = source_start + basis.nao_sh[source_shell];
                let mut expected = 0.0;
                for mu in target_start..target_end {
                    for nu in source_start..source_end {
                        expected += window.dual_density[[mu, nu]];
                    }
                }
                expected /= ((target_end - target_start) * (source_end - source_start)) as Real;
                assert_close(
                    window.shell_pair_charge_window
                        [[local_target, local_source, atom]],
                    expected,
                    1.0e-14,
                    &format!(
                        "SI Eq.156 shell-pair AO-block projection ({local_target},{local_source},{atom})"
                    ),
                );
            }
        }
    }
}

#[test]
fn ofx_eq156_dual_density_get_gons_window_covers_spdf_shell_topologies() {
    let structure = cecl3_spin_probe_structure();
    let basis = cecl3_shell_shape_basis(&structure);
    let density = synthetic_symmetric_matrix(basis.nao(), 0.31, 0.0027);
    let overlap = synthetic_symmetric_matrix(basis.nao(), 0.94, 0.0019);

    let (window, onecenter_tensor) = gxtb_kfock_eq156_get_gons_source_window_and_onecenter_tensor(
        &structure,
        &basis,
        overlap.view(),
        density.view(),
    )
    .expect("build universal Eq.156 -> Eq.155/159 all-shell handoff");

    assert_eq!(
        window.shell_pair_charge_window.dim(),
        onecenter_tensor.dim(),
        "Eq.156 source window and Eq.155 one-center tensor share target/source/atom layout",
    );

    let mut saw_s = false;
    let mut saw_p = false;
    let mut saw_d = false;
    let mut saw_f = false;
    for shell in 0..basis.nsh {
        match (basis.nao_sh[shell] - 1) / 2 {
            0 => saw_s = true,
            1 => saw_p = true,
            2 => saw_d = true,
            3 => saw_f = true,
            other => panic!("unexpected angular momentum in test shell {shell}: {other}"),
        }
    }
    assert!(
        saw_s && saw_p && saw_d && saw_f,
        "CeCl3 smoke basis must cover s/p/d/f"
    );

    for atom in 0..structure.natoms {
        for local_target in 0..basis.nsh_at[atom] {
            for local_source in 0..basis.nsh_at[atom] {
                let q_ts = window.shell_pair_charge_window[[local_target, local_source, atom]];
                let q_st = window.shell_pair_charge_window[[local_source, local_target, atom]];
                assert_close(
                    q_ts,
                    q_st,
                    1.0e-12,
                    &format!(
                        "SI Eq.156 shell-pair source is symmetric after AO-block projection ({local_target},{local_source},{atom})"
                    ),
                );
                assert!(
                    q_ts.is_finite(),
                    "SI Eq.156 shell-pair source ({local_target},{local_source},{atom}) must be finite"
                );
                assert!(
                    onecenter_tensor[[local_target, local_source, atom]].is_finite(),
                    "Eq.155 tensor from Eq.156 source ({local_target},{local_source},{atom}) must be finite"
                );
            }
        }
    }
}

#[test]
fn get_gons_eq156_charge_source_window_round_trips_eq155_formula() {
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = synthetic_symmetric_matrix(basis.nao(), 0.33, 0.006);
    let overlap = synthetic_symmetric_matrix(basis.nao(), 0.88, 0.004);
    let window = gxtb_ofx_dual_density_charge_source_window(&basis, overlap.view(), density.view())
        .expect("build SI Eq.156 source window");

    let tensors = gxtb_onsite_source_tensors_from_charge_window(
        &structure,
        &basis,
        window.shell_pair_charge_window.view(),
    )
    .expect("feed Eq.156 source window into get_gons Eq.155/159 producer");
    let lambda0 = gxtb_fock_onecenter_exchange_tensor_from_tables(&structure, &basis)
        .expect("build fixed SI Eq.155 Lambda0 table");
    let charge_exchange = gxtb_fock_charge_exchange_scaling_by_atom_shell(&basis)
        .expect("build pg_fock_kq atom-shell descriptor");
    let alpha = gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults().fock_exchange_fraction;

    for atom in 0..structure.natoms {
        for local_source in 0..basis.nsh_at[atom] {
            let kq = charge_exchange[[local_source, atom]];
            for local_target in 0..basis.nsh_at[atom] {
                let q_source = window.shell_pair_charge_window[[local_target, local_source, atom]];
                let expected =
                    alpha * lambda0[[local_target, local_source, atom]] * (1.0 - kq * q_source);
                assert_close(
                    tensors.source_charge_scaled_lambda[[local_target, local_source, atom]],
                    expected,
                    1.0e-14,
                    &format!(
                        "SI Eq.156 -> Eq.155 Lambda round trip ({local_target},{local_source},{atom})"
                    ),
                );
            }
        }
    }
}

#[test]
fn kfock_eq156_dual_density_source_replay_runs_with_d4_off() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary Eq.156 density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary Eq.156 overlap");

    let onecenter_tensor = gxtb_kfock_charge_scaled_onecenter_tensor_from_dual_density(
        &structure,
        &basis,
        overlap.view(),
        density.view(),
    )
    .expect("build Eq.156-derived one-center tensor");
    let cache = gxtb_kfock_ao_cache_from_eq156_dual_density_charge_source(
        &structure,
        &basis,
        overlap.view(),
        density.view(),
    )
    .expect("run recovered Eq.156 -> Eq.155/159 -> get_kfock replay");

    assert_eq!(onecenter_tensor.dim().2, structure.natoms);
    assert_eq!(cache.dim(), (basis.nao(), basis.nao()));
    let mut max_abs = 0.0;
    for ((row, col), &value) in cache.indexed_iter() {
        assert!(
            value.is_finite(),
            "D4-off Eq.156 K-Fock replay cache({row},{col}) must be finite, got {value}"
        );
        max_abs = value.abs().max(max_abs);
    }
    assert!(
        max_abs > 1.0e-12,
        "D4-off Eq.156 K-Fock replay should have a visible AO-cache effect"
    );
}

fn released_eq156_eq155_symv_samples_from_water_fixture(
    fixture: &GxtbMfxGetKfockFixture,
) -> (Vec<Array1<Real>>, Vec<Array1<Real>>) {
    let snapshots = fixture
        .cache_scan
        .source_setup_callsite_snapshots
        .as_deref()
        .expect("water fixture should preserve Eq.156 onsite-FX symv source-setup samples");
    let line_1582 = snapshots
        .iter()
        .find(|snapshot| snapshot.source_line == 1582)
        .expect("line-1582 diag(P*S) onsite-FX symv sample");
    let line_2505 = snapshots
        .iter()
        .find(|snapshot| snapshot.source_line == 2505)
        .expect("line-2505 colsum((P*S) o S) onsite-FX symv sample");

    (
        vec![
            Array1::from(line_1582.source_vector.clone()),
            Array1::from(line_2505.source_vector.clone()),
        ],
        vec![
            Array1::from(line_1582.target_after_vector.clone()),
            Array1::from(line_2505.target_after_vector.clone()),
        ],
    )
}

#[test]
fn ofx_eq156_eq155_symv_inversion_recovers_water_live_x6_tensor() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let (source_samples, target_samples) =
        released_eq156_eq155_symv_samples_from_water_fixture(&fixture);
    let source_views = source_samples
        .iter()
        .map(|sample| sample.view())
        .collect::<Vec<_>>();
    let target_views = target_samples
        .iter()
        .map(|sample| sample.view())
        .collect::<Vec<_>>();

    let recovered = gxtb_ofx_eq156_eq155_onecenter_tensor_from_onsite_fx_symv_samples(
        &basis,
        0,
        &source_views,
        &target_views,
    )
    .expect("invert live Eq.155/159 one-center tensor from Eq.156 onsite-FX symv samples");
    let expected = onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);

    for ((local_target, local_source, atom), &actual) in
        recovered.onecenter_shell_tensor.indexed_iter()
    {
        assert_close(
            actual,
            expected[[local_target, local_source, atom]],
            1.0e-13,
            &format!(
                "Eq.156/Eq.155 symv-inverted live x6 tensor ({local_target},{local_source},{atom})"
            ),
        );
    }
    assert_close(
        recovered.max_abs_residual,
        0.0,
        1.0e-13,
        "Eq.156/Eq.155 symv inversion residual for water",
    );
    assert_close(
        recovered.max_target_shell_spread,
        0.0,
        1.0e-14,
        "onsite-FX symv target values are constant inside each target shell",
    );
}

#[test]
fn kfock_eq156_eq155_symv_inverted_live_x6_replays_water_fixture_with_d4_off() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary Eq.156 density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary Eq.156 overlap");

    let (source_samples, target_samples) =
        released_eq156_eq155_symv_samples_from_water_fixture(&fixture);
    let source_views = source_samples
        .iter()
        .map(|sample| sample.view())
        .collect::<Vec<_>>();
    let target_views = target_samples
        .iter()
        .map(|sample| sample.view())
        .collect::<Vec<_>>();
    let recovered = gxtb_ofx_eq156_eq155_onecenter_tensor_from_onsite_fx_symv_samples(
        &basis,
        0,
        &source_views,
        &target_views,
    )
    .expect("invert live Eq.155/159 one-center tensor from Eq.156 source-stage samples");

    let parameter_table = gxtb_kfock_parameter_table_from_element_shell_rules(
        &structure,
        &basis,
        gxtb_kfock_global_upstream_element_shell_source_producer_rules(),
    )
    .expect("materialize explicit historical water source table");
    let actual_cache = gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table(
        &structure,
        &basis,
        overlap.view(),
        density.view(),
        recovered.onecenter_shell_tensor,
        parameter_table,
    )
    .expect("replay D4-off K-Fock AO cache from symv-inverted live x6 tensor");
    let expected_cache = matrix_from_rows(&fixture.ao_fock_cache, "binary get_kfock AO cache");

    assert_matrix_close(
        actual_cache.view(),
        expected_cache.view(),
        5.0e-12,
        "D4-off Eq.156 -> onsite-FX symv inversion -> recovered get_kfock AO-cache parity",
    );
    assert_close(
        GXTB_COMBINED_EXCHANGE_SCALE_DEFAULT,
        1.0,
        0.0,
        "symv inversion closes the released KFOCK owner while paper OFX remains mutually exclusive",
    );
}

#[test]
fn ofx_eq156_eq155_symv_inversion_covers_spdf_shell_topologies() {
    let structure = cecl3_spin_probe_structure();
    let basis = cecl3_shell_shape_basis(&structure);
    let expected_tensor = synthetic_onecenter_tensor_for_basis(&basis);
    let current_atom = 0;
    let nlocal = basis.nsh_at[current_atom];

    // Four independent SI Eq.156 source-stage shell sums for the Ce f/d/s/p shell
    // topology. The AO values are constant inside each source shell only so that
    // shell summation, not AO indexing, controls the recovered descriptor.
    let source_shell_sums: [[Real; 4]; 4] = [
        [1.0, 0.2, -0.1, 0.3],
        [0.4, 1.1, 0.2, -0.2],
        [-0.3, 0.5, 1.2, 0.1],
        [0.2, -0.4, 0.3, 1.3],
    ];

    let mut source_samples = Vec::<Array1<Real>>::new();
    let mut target_samples = Vec::<Array1<Real>>::new();

    for sample in 0..nlocal {
        let mut source = Array1::<Real>::zeros(basis.nao());
        let mut target = Array1::<Real>::zeros(basis.nao());

        for local_source in 0..nlocal {
            let shell = basis.ish_at[current_atom] + local_source;
            let nao = basis.nao_sh[shell];
            let first_ao = basis.iao_sh[shell];
            let ao_value = source_shell_sums[sample][local_source] / nao as Real;
            for ao in first_ao..first_ao + nao {
                source[ao] = ao_value;
            }
        }

        for local_target in 0..nlocal {
            let shell = basis.ish_at[current_atom] + local_target;
            let nao = basis.nao_sh[shell];
            let first_ao = basis.iao_sh[shell];
            let target_mean = (0..nlocal).fold(0.0, |acc, local_source| {
                acc + expected_tensor[[local_target, local_source, current_atom]]
                    * source_shell_sums[sample][local_source]
            });
            for ao in first_ao..first_ao + nao {
                target[ao] = target_mean;
            }
        }

        source_samples.push(source);
        target_samples.push(target);
    }

    let source_views = source_samples
        .iter()
        .map(|sample| sample.view())
        .collect::<Vec<_>>();
    let target_views = target_samples
        .iter()
        .map(|sample| sample.view())
        .collect::<Vec<_>>();

    let recovered = gxtb_ofx_eq156_eq155_onecenter_tensor_from_onsite_fx_symv_samples(
        &basis,
        current_atom,
        &source_views,
        &target_views,
    )
    .expect("invert Eq.156/Eq.155 symv tensor over an s/p/d/f shell topology");

    for local_target in 0..nlocal {
        for local_source in 0..nlocal {
            assert_close(
                recovered.onecenter_shell_tensor[[local_target, local_source, current_atom]],
                expected_tensor[[local_target, local_source, current_atom]],
                1.0e-12,
                &format!("s/p/d/f Eq.156/Eq.155 symv tensor ({local_target},{local_source})"),
            );
        }
    }
    assert_close(
        recovered.max_abs_residual,
        0.0,
        1.0e-12,
        "s/p/d/f Eq.156/Eq.155 symv inversion residual",
    );
    assert_close(
        recovered.max_target_shell_spread,
        0.0,
        1.0e-14,
        "s/p/d/f target samples remain shell-constant",
    );
}

#[test]
fn ofx_eq156_eq155_complete_molecular_symv_inversion_expands_element_panels() {
    let panels: Vec<(&str, Structure, Vec<Vec<usize>>)> = vec![
        (
            "H/O water regression",
            binary_water_structure(),
            vec![vec![0, 1], vec![0], vec![0]],
        ),
        (
            "C/N/O/F first-row p-shell panel",
            structure_from_linear_elements(vec![
                Element::Carbon,
                Element::Nitrogen,
                Element::Oxygen,
                Element::Fluorine,
            ]),
            vec![vec![0, 1], vec![0, 1], vec![0, 1], vec![0, 1]],
        ),
        (
            "P/S/Cl third-row polarization panel",
            structure_from_linear_elements(vec![
                Element::Phosphorus,
                Element::Sulfur,
                Element::Chlorine,
            ]),
            vec![vec![0, 1, 2], vec![0, 1, 2], vec![0, 1, 2]],
        ),
        (
            "Br/I heavy p-block panel",
            structure_from_linear_elements(vec![Element::Bromine, Element::Iodine]),
            vec![vec![0, 1, 2], vec![0, 1, 2]],
        ),
        (
            "Ti/Fe/Ni transition-metal d-shell panel",
            structure_from_linear_elements(vec![Element::Titanium, Element::Iron, Element::Nickel]),
            vec![vec![2, 0, 1], vec![2, 0, 1], vec![2, 0, 1]],
        ),
        (
            "Ce/U f-shell smoke panel",
            structure_from_linear_elements(vec![Element::Cerium, Element::Uranium]),
            vec![vec![3, 2, 0, 1], vec![3, 2, 0, 1]],
        ),
    ];

    for (label, structure, angulars) in panels {
        let basis = shell_shape_basis_from_angulars(&structure, &angulars);
        let expected_tensor = synthetic_onecenter_tensor_for_basis(&basis);
        let sample_sets = synthetic_complete_symv_sample_sets_for_basis(&basis, &expected_tensor);
        let recovered =
            gxtb_ofx_eq156_eq155_complete_molecular_onecenter_tensor_from_onsite_fx_symv_sample_sets(
                &basis,
                &sample_sets,
            )
            .unwrap_or_else(|err| panic!("{label}: complete molecular symv inversion failed: {err}"));

        assert_eq!(
            recovered.recovered_atoms,
            (0..structure.natoms).collect::<Vec<_>>(),
            "{label}: every atom should be recovered by the complete molecule-level descriptor producer"
        );
        assert_close(
            recovered.max_abs_residual,
            0.0,
            1.0e-13,
            &format!("{label}: complete molecule-level symv residual"),
        );
        assert_close(
            recovered.max_target_shell_spread,
            0.0,
            1.0e-14,
            &format!("{label}: synthetic targets remain shell-constant"),
        );

        for atom in 0..structure.natoms {
            for local_target in 0..basis.nsh_at[atom] {
                for local_source in 0..basis.nsh_at[atom] {
                    assert_close(
                        recovered.onecenter_shell_tensor[[local_target, local_source, atom]],
                        expected_tensor[[local_target, local_source, atom]],
                        1.0e-12,
                        &format!(
                            "{label}: recovered molecule-level Eq.155/159 tensor ({local_target},{local_source},{atom})"
                        ),
                    );
                }
            }
        }
    }
}

#[test]
fn ofx_eq156_eq155_molecular_symv_inversion_marks_fixture_limited_atoms() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let expected = onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);
    let (source_samples, target_samples) =
        released_eq156_eq155_symv_samples_from_water_fixture(&fixture);

    let recovered =
        gxtb_ofx_eq156_eq155_molecular_onecenter_tensor_from_onsite_fx_symv_sample_sets(
            &basis,
            &[GxtbOfxEq156Eq155SymvAtomSampleSet {
                current_atom: 0,
                source_samples,
                target_samples,
            }],
        )
        .expect("recover molecule-level tensor from the fixture-limited water O sample set");

    assert_eq!(
        recovered.recovered_atoms,
        vec![0],
        "water binary fixture currently captures only the O-centered late symv descriptor"
    );
    for local_target in 0..basis.nsh_at[0] {
        for local_source in 0..basis.nsh_at[0] {
            assert_close(
                recovered.onecenter_shell_tensor[[local_target, local_source, 0]],
                expected[[local_target, local_source, 0]],
                1.0e-13,
                &format!("fixture-limited molecule tensor O ({local_target},{local_source})"),
            );
        }
    }
    for atom in 1..structure.natoms {
        for local_target in 0..basis.nsh_at[atom] {
            for local_source in 0..basis.nsh_at[atom] {
                assert_close(
                    recovered.onecenter_shell_tensor[[local_target, local_source, atom]],
                    0.0,
                    0.0,
                    &format!(
                        "fixture-limited molecule tensor leaves atom {atom} explicitly unrecovered"
                    ),
                );
            }
        }
    }

    let complete_error =
        gxtb_ofx_eq156_eq155_complete_molecular_onecenter_tensor_from_onsite_fx_symv_sample_sets(
            &basis,
            &[GxtbOfxEq156Eq155SymvAtomSampleSet {
                current_atom: 0,
                source_samples: released_eq156_eq155_symv_samples_from_water_fixture(&fixture).0,
                target_samples: released_eq156_eq155_symv_samples_from_water_fixture(&fixture).1,
            }],
        )
        .expect_err(
            "complete molecule-level recovery must reject the fixture-limited water sample set",
        );
    assert!(
        complete_error
            .to_string()
            .contains("recovered 1 atoms but basis has 3 atoms"),
        "unexpected complete-recovery error: {complete_error}"
    );
}

#[test]
fn kfock_released_binary_non_ho_onsite_fx_symv_internal_samples_recover_pcl3_fecl2_and_uo2cl2() {
    let pcl3_capture = load_onsite_fx_symv_capture("pcl3_shell_class_panel");
    let pcl3_basis = binary_pcl3_shell_class_basis();
    assert_capture_layout(
        &pcl3_capture,
        pcl3_basis.nao(),
        "PCl3 onsite_fx_symv capture",
    );
    let pcl3_source_setup_events =
        final_capture_events_by_return(&pcl3_capture, &GXTB_ONSITE_FX_SYMV_SOURCE_SETUP_RETURNS);
    assert_eq!(
        pcl3_source_setup_events.len(),
        GXTB_ONSITE_FX_SYMV_SOURCE_SETUP_RETURNS.len(),
        "PCl3 should expose all three Eq.156 source-setup callsites"
    );
    let pcl3_events =
        final_capture_events_by_return(&pcl3_capture, &GXTB_ONSITE_FX_SYMV_FINAL_RETURNS);
    assert_eq!(
        pcl3_events.len(),
        GXTB_ONSITE_FX_SYMV_FINAL_RETURNS.len(),
        "PCl3 should expose the three Eq.156 source-setup samples and two final symv samples"
    );
    let (pcl3_sources, pcl3_deltas) = symv_source_and_delta_samples_from_events(&pcl3_events);
    for atom in 0..pcl3_basis.nsh_at.len() {
        assert_eq!(
            source_shell_sum_rank_for_atom(&pcl3_sources, &pcl3_basis, atom),
            pcl3_basis.nsh_at[atom],
            "PCl3 atom {atom} final binary samples should uniquely determine X[t,s,A]"
        );
    }
    let pcl3_recovered =
        gxtb_ofx_eq156_eq155_complete_molecular_onecenter_tensor_from_onsite_fx_symv_sample_sets(
            &pcl3_basis,
            &complete_symv_sample_sets_from_shared_events(&pcl3_basis, &pcl3_sources, &pcl3_deltas),
        )
        .expect(
            "PCl3 final binary onsite_fx_symv samples should recover a complete molecule tensor",
        );
    assert_close(
        pcl3_recovered.max_abs_residual,
        0.0,
        3.0e-13,
        "PCl3 recovered X[t,s,A] residual",
    );
    assert_close(
        pcl3_recovered.max_target_shell_spread,
        0.0,
        1.0e-12,
        "PCl3 target shells remain shell-constant in the released-binary symv output",
    );
    assert_symv_replays_capture_events(
        &pcl3_basis,
        &pcl3_recovered.onecenter_shell_tensor,
        &pcl3_events,
        5.0e-13,
        "PCl3 recovered onsite_fx_symv",
    );

    let fe_capture = load_onsite_fx_symv_capture("fecl2_high_spin");
    let fe_basis = binary_fecl2_high_spin_basis();
    assert_capture_layout(&fe_capture, fe_basis.nao(), "FeCl2 onsite_fx_symv capture");
    let fe_events = final_capture_events_by_return(&fe_capture, &GXTB_ONSITE_FX_SYMV_FINAL_RETURNS);
    assert_eq!(
        fe_events.len(),
        GXTB_ONSITE_FX_SYMV_FINAL_RETURNS.len(),
        "FeCl2 should expose the three Eq.156 source-setup samples and two final spin/current samples"
    );
    let (fe_sources, fe_deltas) = symv_source_and_delta_samples_from_events(&fe_events);
    for atom in 0..fe_basis.nsh_at.len() {
        assert_eq!(
            source_shell_sum_rank_for_atom(&fe_sources, &fe_basis, atom),
            fe_basis.nsh_at[atom],
            "FeCl2 atom {atom} final binary samples should uniquely determine X[t,s,A]"
        );
    }
    let fe_recovered =
        gxtb_ofx_eq156_eq155_complete_molecular_onecenter_tensor_from_onsite_fx_symv_sample_sets(
            &fe_basis,
            &complete_symv_sample_sets_from_shared_events(&fe_basis, &fe_sources, &fe_deltas),
        )
        .expect(
            "FeCl2 final binary onsite_fx_symv samples should recover a complete molecule tensor",
        );
    assert_close(
        fe_recovered.max_abs_residual,
        0.0,
        5.0e-12,
        "FeCl2 recovered X[t,s,A] residual",
    );
    assert_close(
        fe_recovered.max_target_shell_spread,
        0.0,
        1.0e-12,
        "FeCl2 target shells remain shell-constant in the released-binary symv output",
    );
    assert_symv_replays_capture_events(
        &fe_basis,
        &fe_recovered.onecenter_shell_tensor,
        &fe_events,
        5.0e-12,
        "FeCl2 recovered onsite_fx_symv",
    );

    let uo_capture = load_onsite_fx_symv_capture("uo2cl2_shell_class_panel");
    let uo_basis = binary_uo2cl2_shell_class_basis();
    assert_capture_layout(&uo_capture, uo_basis.nao(), "UO2Cl2 onsite_fx_symv capture");
    let uo_events = final_capture_events_by_return(&uo_capture, &GXTB_ONSITE_FX_SYMV_FINAL_RETURNS);
    assert_eq!(
        uo_events.len(),
        GXTB_ONSITE_FX_SYMV_FINAL_RETURNS.len(),
        "UO2Cl2 should expose the three Eq.156 source-setup samples and two final symv samples"
    );
    let (uo_sources, uo_deltas) = symv_source_and_delta_samples_from_events(&uo_events);
    assert_eq!(
        source_shell_sum_rank_for_atom(&uo_sources, &uo_basis, 0),
        3,
        "the final UO2Cl2 capture remains rank 3 if the direct Eq.155 s-row descriptor is ignored"
    );
    let reduced_u_rows = uo_sources
        .iter()
        .map(|sample| {
            shell_sums_for_atom(sample, &uo_basis, 0)
                .into_iter()
                .skip(1)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert_eq!(
        gaussian_rank(reduced_u_rows, 1.0e-10),
        uo_basis.nsh_at[0] - 1,
        "after direct s-row recovery, the U(p,d,f) reduced sample matrix must have full rank"
    );

    let direct_u_s_row = Array1::from_vec(uo_events[0].stack1.before.clone());
    assert_eq!(
        direct_u_s_row.len(),
        uo_basis.nsh_at[0],
        "UO2Cl2 stack1 descriptor should be the central-U direct Eq.155 s-row"
    );
    assert_close(
        direct_u_s_row[0],
        0.0,
        0.0,
        "UO2Cl2 direct Eq.155 s-s descriptor is the omitted shell-class slot",
    );
    assert_close(
        direct_u_s_row[1],
        0.002_244_168_657_459_442_3,
        5.0e-18,
        "UO2Cl2 direct Eq.155 s-p descriptor",
    );
    assert_close(
        direct_u_s_row[2],
        0.001_365_724_190_487_936_2,
        5.0e-18,
        "UO2Cl2 direct Eq.155 s-d descriptor",
    );
    assert_close(
        direct_u_s_row[3],
        0.000_167_944_824_694_699_33,
        5.0e-18,
        "UO2Cl2 direct Eq.155 s-f descriptor",
    );
    for event in &uo_events {
        assert_eq!(
            event.stack1.before,
            direct_u_s_row.to_vec(),
            "all final UO2Cl2 symv events should carry the same direct Eq.155 s-row descriptor"
        );
    }
    for (sample, source) in uo_sources.iter().enumerate() {
        let source_shell_sums = shell_sums_for_atom(source, &uo_basis, 0);
        let target_shell_means = target_shell_means_for_atom(&uo_deltas[sample], &uo_basis, 0);
        let predicted_s_target = source_shell_sums
            .iter()
            .zip(direct_u_s_row.iter())
            .map(|(source, row)| source * row)
            .sum::<Real>();
        assert_close(
            predicted_s_target,
            target_shell_means[0],
            5.0e-12,
            &format!("UO2Cl2 direct Eq.155 s-row predicts final central-U target sample {sample}"),
        );
    }

    let source_views = uo_sources
        .iter()
        .map(|sample| sample.view())
        .collect::<Vec<_>>();
    let target_views = uo_deltas
        .iter()
        .map(|sample| sample.view())
        .collect::<Vec<_>>();
    let uo_u_recovered = gxtb_ofx_eq155_eq159_onecenter_tensor_from_direct_s_row_and_symv_samples(
        &uo_basis,
        0,
        direct_u_s_row.view(),
        &source_views,
        &target_views,
    )
    .expect("UO2Cl2 central U tensor should recover once the direct s-row descriptor is used");
    assert_close(
        uo_u_recovered.max_abs_residual,
        0.0,
        5.0e-12,
        "UO2Cl2 direct-s-row recovered central-U X[t,s,A] residual",
    );
    assert_close(
        uo_u_recovered.max_target_shell_spread,
        0.0,
        1.0e-12,
        "UO2Cl2 central-U target shell spread",
    );
    for local_target in 0..uo_basis.nsh_at[0] {
        for local_source in 0..uo_basis.nsh_at[0] {
            assert_close(
                uo_u_recovered.onecenter_shell_tensor[[local_target, local_source, 0]],
                uo_u_recovered.onecenter_shell_tensor[[local_source, local_target, 0]],
                2.0e-14,
                &format!("UO2Cl2 recovered central-U closed-shell tensor symmetry {local_target},{local_source}"),
            );
        }
    }

    let uo_ligand_recovered =
        gxtb_ofx_eq156_eq155_molecular_onecenter_tensor_from_onsite_fx_symv_sample_sets(
            &uo_basis,
            &partial_symv_sample_sets_from_shared_events(&[1, 2, 3, 4], &uo_sources, &uo_deltas),
        )
        .expect("UO2Cl2 O/Cl ligand atoms have full-rank final sample sets");
    assert_eq!(
        uo_ligand_recovered.recovered_atoms,
        vec![1, 2, 3, 4],
        "UO2Cl2 fixture should recover ligand O/Cl tensors through the ordinary full-rank path"
    );

    let mut complete_uo_tensor = uo_ligand_recovered.onecenter_shell_tensor.clone();
    for local_target in 0..uo_basis.nsh_at[0] {
        for local_source in 0..uo_basis.nsh_at[0] {
            complete_uo_tensor[[local_target, local_source, 0]] =
                uo_u_recovered.onecenter_shell_tensor[[local_target, local_source, 0]];
        }
    }
    assert_symv_replays_capture_events(
        &uo_basis,
        &complete_uo_tensor,
        &uo_events,
        5.0e-12,
        "UO2Cl2 direct-s-row complete onsite_fx_symv replay",
    );
}

#[test]
fn kfock_released_binary_fecl2_internal_alpha_beta_spin_descriptor_parity() {
    let capture = load_onsite_fx_symv_capture("fecl2_high_spin");
    let basis = binary_fecl2_high_spin_basis();
    assert_capture_layout(&capture, basis.nao(), "FeCl2 alpha/beta descriptor capture");

    let mut alpha_beta_candidates = capture
        .events
        .iter()
        .filter(|event| event.ret_addr == "0x1beca06")
        .collect::<Vec<_>>();
    alpha_beta_candidates.sort_by_key(|event| event.ordinal);
    assert_eq!(
        alpha_beta_candidates.len(),
        2,
        "FeCl2 high-spin run should expose two alpha/beta internal source descriptors at ret 0x1beca06"
    );

    let first_total = alpha_beta_candidates[0]
        .stack2
        .before
        .iter()
        .copied()
        .sum::<Real>();
    let second_total = alpha_beta_candidates[1]
        .stack2
        .before
        .iter()
        .copied()
        .sum::<Real>();
    let (alpha, beta) = if first_total >= second_total {
        (
            alpha_beta_candidates[0].stack2.before.as_slice(),
            alpha_beta_candidates[1].stack2.before.as_slice(),
        )
    } else {
        (
            alpha_beta_candidates[1].stack2.before.as_slice(),
            alpha_beta_candidates[0].stack2.before.as_slice(),
        )
    };

    let total_magnetization = alpha.iter().sum::<Real>() - beta.iter().sum::<Real>();
    assert_close(
        total_magnetization,
        4.0,
        5.0e-11,
        "FeCl2 internal alpha/beta descriptor total magnetization",
    );

    let fe_shell_magnetization = shell_population_difference_by_atom(alpha, beta, &basis, 0);
    let expected = [
        -0.080_986_392_219_049_85,
        -0.012_551_275_515_115_784,
        3.905_987_732_346_257_5,
    ];
    for (shell, (&actual, &want)) in fe_shell_magnetization
        .iter()
        .zip(expected.iter())
        .enumerate()
    {
        assert_close(
            actual,
            want,
            2.0e-9,
            &format!("FeCl2 internal alpha/beta Fe shell {shell} magnetization"),
        );
    }
    assert_close(
        fe_shell_magnetization.iter().sum::<Real>(),
        3.812_450_064_612_092,
        2.0e-9,
        "FeCl2 internal alpha/beta Fe atom magnetization",
    );
}

fn released_kfock_only_exchange(structure: &Structure, basis: &BasisSet) -> gxtb::exchange::Fock {
    let mfx = gxtb::exchange::mulliken::Fock::from_gxtb_tables_with_gxtb_defaults(structure, basis)
        .expect("MFX table object");
    let parameter_table = gxtb_kfock_parameter_table_from_ao_gamma(basis, mfx.gamma())
        .expect("KFOCK parameter table");
    let kfock = GxtbKfockDenseFock::from_gxtb_tables_with_live_shell_charges(structure, basis)
        .expect("live KFOCK runtime")
        .with_parameter_table(parameter_table);
    let ofx = gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(structure, basis)
        .expect("OFX table object");
    gxtb::exchange::Fock::with_kfock_runtime(
        mfx,
        ofx,
        kfock,
        GxtbExchangeTermWeights {
            mfx: 0.0,
            ofx: 0.0,
            combined_exchange: 1.0,
            same_center_mfx: 1.0,
            open_shell_same_center_mfx: 1.0,
        },
    )
    .expect("recovered KFOCK-only exchange object")
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn released_get_kfock_gradients_are_translation_invariant() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let nao = basis.nao();
    let overlap = compute_overlap(&basis, &structure, None).expect("base overlap");
    let density = synthetic_symmetric_matrix(nao, 0.47, -0.004);
    let densities = vec![density];
    let shell_charges = Array1::from_iter(
        (0..basis.nsh).map(|ish| 0.03 * (ish as Real + 1.0) - 0.02 * (ish as Real % 2.0)),
    );

    let mut complete_exchange = released_kfock_only_exchange(&structure, &basis);
    let (complete_gradient, _) = complete_exchange
        .exchange_gradient_sigma_for_density_with_shell_charges(
            &structure,
            &basis,
            &overlap,
            &densities,
            1,
            Some(shell_charges.view()),
        )
        .expect("complete recovered KFOCK gradient");

    let mut split_exchange = released_kfock_only_exchange(&structure, &basis);
    let split = split_exchange
        .kfock_derivative_split_for_density_with_shell_charges(
            &structure,
            &basis,
            &overlap,
            &densities,
            1,
            Some(shell_charges.view()),
        )
        .expect("released recovered KFOCK derivative split");
    let frozen_gradient =
        &split.explicit_mulliken_bocorr_gradient + &split.overlap_handoff_gradient;
    for direction in 0..3 {
        let frozen_total = (0..structure.natoms)
            .map(|atom| frozen_gradient[[atom, direction]])
            .sum::<Real>();
        let complete_total = (0..structure.natoms)
            .map(|atom| complete_gradient[[atom, direction]])
            .sum::<Real>();
        assert_close(
            frozen_total,
            0.0,
            5.0e-9,
            &format!("frozen-qsh recovered KFOCK translation direction {direction}"),
        );
        assert_close(
            complete_total,
            0.0,
            5.0e-9,
            &format!("live-qsh recovered KFOCK translation direction {direction}"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_diagnostic_gate_review_has_no_d4_off_descriptor_blockers() {
    let unresolved = gxtb_kfock_descriptor_producer_unresolved_tracklist();

    assert!(
        unresolved.is_empty(),
        "all D4-off electronic exchange descriptor producers should be closed before production gate review; unresolved={unresolved:?}"
    );
    let tracklist = gxtb_kfock_descriptor_producer_tracklist();
    assert!(
        tracklist.iter().any(|item| {
            item.component == GxtbKfockDescriptorProducerComponent::RevD4DispersionDescriptorPanel
                && item.status == GxtbKfockDescriptorProducerStatus::ExcludedFromD4OffParity
        }),
        "revD4 remains visible but excluded from this D4-off production-gate proof"
    );
    assert_close(
        GXTB_COMBINED_EXCHANGE_SCALE_DEFAULT,
        1.0,
        0.0,
        "descriptor recovery is closed for the default released KFOCK exchange owner",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_descriptor_producer_tracklist_has_no_hidden_diagnostic_gap() {
    let tracklist = gxtb_kfock_descriptor_producer_tracklist();
    assert_eq!(
        tracklist.len(),
        17,
        "descriptor-producer tracklist should enumerate every current exchange producer/gap"
    );

    let required_components = [
        GxtbKfockDescriptorProducerComponent::Eq153MfxSourceFamily,
        GxtbKfockDescriptorProducerComponent::Eq156DensityOverlapProduct,
        GxtbKfockDescriptorProducerComponent::Eq156DualDensityMatrix,
        GxtbKfockDescriptorProducerComponent::Eq156OverlapWeightedColumnSum,
        GxtbKfockDescriptorProducerComponent::Eq155Eq156OnsiteFxSymvSamples,
        GxtbKfockDescriptorProducerComponent::Eq155Eq159LiveOnecenterTensor,
        GxtbKfockDescriptorProducerComponent::Eq155Eq159MoleculeLevelLiveTensor,
        GxtbKfockDescriptorProducerComponent::Eq155Eq159PaperShellTopologyPanel,
        GxtbKfockDescriptorProducerComponent::Cluster23CurrentSourceWindows,
        GxtbKfockDescriptorProducerComponent::ShellHadamardRealScaleDescriptor,
        GxtbKfockDescriptorProducerComponent::PostCluster3DenseProductSource,
        GxtbKfockDescriptorProducerComponent::PostCluster3DaxpyScatterScales,
        GxtbKfockDescriptorProducerComponent::DefaultPaperShellClassBinaryFixturePanel,
        GxtbKfockDescriptorProducerComponent::OpenShellSpinResolvedDescriptorPanel,
        GxtbKfockDescriptorProducerComponent::RevD4DispersionDescriptorPanel,
        GxtbKfockDescriptorProducerComponent::NuclearGradientDescriptorPanel,
        GxtbKfockDescriptorProducerComponent::CoordinateGradientAssemblyPanel,
    ];
    for component in required_components {
        assert!(
            tracklist.iter().any(|item| item.component == component),
            "missing descriptor-producer tracklist component: {component:?}"
        );
    }

    assert!(
        tracklist
            .iter()
            .all(|item| item.paper_equations.starts_with("SI Eq.")),
        "every descriptor producer should remain anchored to SI equations"
    );
    assert_eq!(
        tracklist
            .iter()
            .filter(
                |item| item.status == GxtbKfockDescriptorProducerStatus::BinaryParityClosed
            )
            .count(),
        13,
        "thirteen descriptor producers are closed by current binary parity after the UO2Cl2 direct s-row live-tensor recovery"
    );
    assert_eq!(
        tracklist
            .iter()
            .filter(
                |item| item.status == GxtbKfockDescriptorProducerStatus::RequiresRecovery
            )
            .count(),
        0,
        "no descriptor producer should remain hidden as an untested RequiresRecovery row"
    );
    assert_eq!(
        tracklist
            .iter()
            .filter(|item| item.status == GxtbKfockDescriptorProducerStatus::FixtureLimited)
            .count(),
        0,
        "no D4-off electronic exchange descriptor rows should remain fixture-limited after UO2Cl2 direct s-row recovery"
    );

    let unresolved = gxtb_kfock_descriptor_producer_unresolved_tracklist();
    assert!(
        unresolved.is_empty(),
        "tracklist should expose no D4-off electronic descriptor blockers after UO2Cl2 direct s-row recovery; unresolved={unresolved:?}"
    );
    assert!(
        tracklist.iter().any(|item| {
            item.component == GxtbKfockDescriptorProducerComponent::RevD4DispersionDescriptorPanel
                && item.status == GxtbKfockDescriptorProducerStatus::ExcludedFromD4OffParity
        }),
        "revD4 must stay visible but excluded from the D4-off exchange parity track"
    );
    assert_close(
        GXTB_COMBINED_EXCHANGE_SCALE_DEFAULT,
        1.0,
        0.0,
        "tracklist documents that D4-off descriptors are closed and the released KFOCK owner is enabled",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_released_binary_shell_class_panel_covers_paper_eq155_classes() {
    let panel = gxtb_eq155_released_binary_shell_class_fixture_panel();
    assert_eq!(
        panel.len(),
        9,
        "SI Eq.155 one-center exchange constants define nine shell classes"
    );

    let mut labels = panel
        .iter()
        .map(|row| row.shell_class.paper_label())
        .collect::<Vec<_>>();
    labels.sort_unstable();
    assert_eq!(
        labels,
        vec!["d-d'", "d-f", "f-f'", "p-d", "p-f", "p-p'", "s-d", "s-f", "s-p"],
        "released-binary panel must cover the paper shell classes, not element pairs"
    );

    assert!(panel.iter().any(|row| {
        row.shell_class == GxtbEq155OnsiteExchangeShellClass::SMinusP
            && row.fixture_name == "water"
            && row.central_atomic_number == 8
            && row.required_angular_momenta == [0, 1]
    }));
    assert!(panel.iter().any(|row| {
        row.shell_class == GxtbEq155OnsiteExchangeShellClass::DMinusDPrime
            && row.fixture_name == "pcl3_shell_class_panel"
            && row.central_symbol == "P"
    }));
    assert!(panel.iter().any(|row| {
        row.shell_class == GxtbEq155OnsiteExchangeShellClass::FMinusFPrime
            && row.fixture_name == "uo2cl2_shell_class_panel"
            && row.central_symbol == "U"
    }));

    for fixture_name in ["pcl3_shell_class_panel", "uo2cl2_shell_class_panel"] {
        let fixture: serde_json::Value =
            load_json(gxtb_fixture_root(fixture_name).join("fixture.json"));
        assert_eq!(fixture["method"], "gxtb");
        assert_eq!(fixture["runs"][0]["return_code"], 0);
        assert_eq!(fixture["runs"][0]["expected_failure"], false);
        let fixture_classes = fixture["paper_shell_classes"]
            .as_array()
            .expect("fixture should list paper shell classes")
            .iter()
            .map(|value| value.as_str().unwrap())
            .collect::<Vec<_>>();
        for row in panel.iter().filter(|row| row.fixture_name == fixture_name) {
            assert!(
                fixture_classes.contains(&row.shell_class.paper_label()),
                "{fixture_name} should advertise {} coverage",
                row.shell_class.paper_label()
            );
        }
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_released_binary_open_shell_spin_panel_tracks_transition_metal_fixture() {
    let panel = gxtb_released_binary_open_shell_spin_fixture_panel();
    assert_eq!(panel.len(), 1);
    let fixture_row = panel[0];
    assert_eq!(fixture_row.fixture_name, "fecl2_high_spin");
    assert_eq!(fixture_row.central_atomic_number, 26);
    assert_eq!(fixture_row.central_symbol, "Fe");
    assert_eq!(fixture_row.unpaired_electrons, 4);
    assert_eq!(fixture_row.dominant_shell_label, "d");
    assert_close(
        fixture_row.expected_total_magnetization,
        4.0,
        0.0,
        "released-binary high-spin FeCl2 fixture pins quartet-like spin count",
    );

    let fixture: serde_json::Value =
        load_json(gxtb_fixture_root("fecl2_high_spin").join("fixture.json"));
    assert_eq!(fixture["input"]["unpaired"], 4);
    assert_eq!(fixture["runs"][0]["return_code"], 0);
    let magnetizations = fixture["runs"][0]["parsed"]["shell_magnetizations"]
        .as_array()
        .expect("FeCl2 fixture should include shell magnetizations");
    let total_magnetization = magnetizations
        .iter()
        .map(|row| row["magnetization"].as_f64().unwrap())
        .sum::<Real>();
    assert_close(
        total_magnetization,
        4.0,
        1.0e-6,
        "released-binary FeCl2 total atom magnetization",
    );
    let fe = &magnetizations[0];
    assert_eq!(fe["symbol"], "Fe");
    assert!(
        fe["shell_magnetizations"][2].as_f64().unwrap() > 3.9,
        "Fe d-shell should carry the dominant high-spin magnetization"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_eq156_projection_records_live_x6_residual_as_diagnostic_not_gate_blocker() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary Eq.156 density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary Eq.156 overlap");
    let expected_tensor = onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);

    let (_, actual_tensor) = gxtb_kfock_eq156_get_gons_source_window_and_onecenter_tensor(
        &structure,
        &basis,
        overlap.view(),
        density.view(),
    )
    .expect("build universal Eq.156 shell-pair projection tensor");

    let mut max_tensor_delta: Real = 0.0;
    for ((local_target, local_source, atom), &actual) in actual_tensor.indexed_iter() {
        max_tensor_delta = max_tensor_delta
            .max((actual - expected_tensor[[local_target, local_source, atom]]).abs());
    }
    assert_close(
        max_tensor_delta,
        4.633_697_474_371_634e-3,
        1.0e-14,
        "remaining water binary live-x6 delta after universal Eq.156 shell-pair projection",
    );

    let parameter_table = gxtb_kfock_parameter_table_from_element_shell_rules(
        &structure,
        &basis,
        gxtb_kfock_global_upstream_element_shell_source_producer_rules(),
    )
    .expect("materialize explicit historical water source table");
    let actual_cache =
        GxtbKfockDenseFock::from_gxtb_tables_with_dual_density_charge_source(&structure, &basis)
            .expect("build Eq.156-projected K-Fock replay")
            .with_parameter_table(parameter_table)
            .fock_matrix_for_density(&structure, &basis, overlap.view(), density.view())
            .expect("run Eq.156-projected K-Fock replay");
    let expected_cache = matrix_from_rows(&fixture.ao_fock_cache, "binary get_kfock AO cache");
    let mut max_cache_delta: Real = 0.0;
    for ((row, col), &actual) in actual_cache.indexed_iter() {
        max_cache_delta = max_cache_delta.max((actual - expected_cache[[row, col]]).abs());
    }
    assert_close(
        max_cache_delta,
        3.915_175_300_142_404e-3,
        1.0e-12,
        "remaining water binary AO-cache delta after universal Eq.156 shell-pair projection",
    );
    assert_close(
        GXTB_COMBINED_EXCHANGE_SCALE_DEFAULT,
        1.0,
        0.0,
        "the live-shell-charge released KFOCK owner is enabled; the remaining projection residual stays explicitly tested",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_default_replay_path_accepts_eq155_159_shell_charge_source() {
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let shell_charges = array![0.10, -0.25, 0.05, -0.15];

    let runtime = GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(
        &structure,
        &basis,
        shell_charges.view(),
    )
    .expect("wire SI Eq.155/159 charge-channel shell source into get_kfock replay");
    let expected_fields =
        gxtb_onsite_exchange_cache_from_shell_charges(&structure, &basis, shell_charges.view())
            .expect("build expected released get_gons charge-scaled source fields");
    let expected_tensor = expected_fields.charge_scaled_lambda;

    assert_eq!(
        runtime.onecenter_shell_tensor().dim(),
        expected_tensor.dim()
    );
    for ((local_target, local_source, atom), &value) in
        runtime.onecenter_shell_tensor().indexed_iter()
    {
        assert_close(
            value,
            expected_tensor[[local_target, local_source, atom]],
            1.0e-15,
            &format!(
                "default get_kfock replay released get_gons tensor ({local_target},{local_source},{atom})"
            ),
        );
    }

    let table_only = GxtbKfockDenseFock::from_gxtb_tables(&structure, &basis)
        .expect("build fixed Eq.155 table-only get_kfock diagnostic");
    assert!(
        (runtime.onecenter_shell_tensor()[[0, 1, 0]]
            - table_only.onecenter_shell_tensor()[[0, 1, 0]])
        .abs()
            > 1.0e-6,
        "charge-channel replay tensor must differ from fixed Lambda0 table-only diagnostics"
    );

    let overlap = synthetic_symmetric_matrix(basis.nao(), 1.0, 0.004);
    let density = synthetic_symmetric_matrix(basis.nao(), 0.36, 0.007);
    let cache = runtime
        .fock_matrix_for_density(&structure, &basis, overlap.view(), density.view())
        .expect("run get_kfock replay with SI Eq.155/159 charge-channel source");

    assert_eq!(cache.dim(), (basis.nao(), basis.nao()));
    let mut max_abs: Real = 0.0;
    for ((row, col), &value) in cache.indexed_iter() {
        assert!(
            value.is_finite(),
            "charge-channel get_kfock replay cache({row},{col}) must be finite, got {value}"
        );
        max_abs = max_abs.max(value.abs());
    }
    assert!(
        max_abs > 1.0e-10,
        "charge-channel get_kfock replay should produce a finite nonzero AO cache"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_live_onsite_ri_bo_sources_feed_post_cluster3_replay() {
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let shell_charges = array![0.10, -0.25, 0.05, -0.15];
    let overlap = synthetic_symmetric_matrix(basis.nao(), 1.0, 0.004);
    let density = synthetic_symmetric_matrix(basis.nao(), 0.36, 0.007);
    let runtime = GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(
        &structure,
        &basis,
        shell_charges.view(),
    )
    .expect("build live Eq.155/159 dense get_kfock replay");

    let replay = runtime
        .evaluate_density(&structure, &basis, overlap.view(), density.view())
        .expect("recover onsite-RI/BO sources through post-cluster3 replay");
    let expected_sources = gxtb_kfock_onsite_ri_bo_replay_sources_from_density_overlap(
        &structure,
        &basis,
        density.view(),
        overlap.view(),
    )
    .expect("build paper-named onsite-RI/BO source bundle");

    assert_matrix_close(
        replay
            .onsite_ri_bo_sources
            .source_families
            .overlap_density_source
            .view(),
        expected_sources
            .source_families
            .overlap_density_source
            .view(),
        0.0,
        "cluster-1 onsite-RI/BO S*P source",
    );
    assert_matrix_close(
        replay
            .onsite_ri_bo_sources
            .source_families
            .half_overlap_density_overlap_source
            .view(),
        expected_sources
            .source_families
            .half_overlap_density_overlap_source
            .view(),
        0.0,
        "cluster-2 onsite-RI source family 0.5*S*P*S",
    );
    assert_matrix_close(
        replay
            .onsite_ri_bo_sources
            .source_families
            .untransformed_density_source
            .view(),
        expected_sources
            .source_families
            .untransformed_density_source
            .view(),
        0.0,
        "cluster-3 onsite-RI source family P",
    );
    assert_matrix_close(
        replay
            .onsite_ri_bo_sources
            .local_correction_scales
            .atom_bond_order_damping_matrix
            .view(),
        gxtb_bocorr_damping_matrix_from_tables(&structure)
            .expect("build table-backed BO damping matrix")
            .view(),
        0.0,
        "cluster-1 BO damping matrix",
    );
    assert_rank4_close(
        replay
            .onsite_ri_bo_sources
            .local_correction_scales
            .onsite_rotational_invariance_tensor
            .view(),
        gxtb_fock_onsite_ri_scaling_tensor_from_tables(&basis)
            .expect("build table-backed onsite-RI tensor")
            .view(),
        0.0,
        "onsite-RI tensor",
    );
    assert_rank4_close(
        replay
            .onsite_ri_bo_sources
            .local_correction_scales
            .onsite_fock_exchange_tensor
            .view(),
        gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis)
            .expect("build table-backed onsite-FX tensor")
            .view(),
        0.0,
        "onsite-FX tensor paired with onsite-RI replay",
    );

    let scatter_indices = (0..basis.nao())
        .map(|slot| slot * (basis.nao() + 1))
        .collect::<Vec<_>>();
    let expected_post_cluster3 = gxtb_kfock_assemble_cache_from_source_stage_sym(
        replay.dense_exchange_loop_entry.view(),
        overlap.view(),
        &replay.source_stage,
        &scatter_indices,
        0.5,
    )
    .expect("replay post-cluster3 AO-cache mutation from recovered source stage");
    assert_matrix_close(
        replay.cache_assembly.before_final_symmetrization.view(),
        expected_post_cluster3.before_final_symmetrization.view(),
        0.0,
        "post-cluster3 AO cache before final symmetrization",
    );
    assert_matrix_close(
        replay.cache_assembly.final_cache.view(),
        expected_post_cluster3.final_cache.view(),
        0.0,
        "post-cluster3 final AO cache",
    );

    let direct_cache = runtime
        .fock_matrix_for_density(&structure, &basis, overlap.view(), density.view())
        .expect("run direct final-cache replay");
    assert_matrix_close(
        replay.cache_assembly.final_cache.view(),
        direct_cache.view(),
        0.0,
        "dense replay final cache uses post-cluster3 replay output",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_table_derived_runtime_records_fixed_tensor_residual() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");
    let expected = matrix_from_rows(&fixture.ao_fock_cache, "MFX binary AO Fock cache");

    let parameter_table = gxtb_kfock_parameter_table_from_element_shell_rules(
        &structure,
        &basis,
        gxtb_kfock_global_upstream_element_shell_source_producer_rules(),
    )
    .expect("materialize explicit historical water source table");
    let runtime = GxtbKfockDenseFock::from_gxtb_tables(&structure, &basis)
        .expect("build table-derived recovered get_kfock runtime")
        .with_parameter_table(parameter_table);
    let actual = runtime
        .fock_matrix_for_density(&structure, &basis, overlap.view(), density.view())
        .expect("replay table-derived recovered finite get_kfock path");

    let f00_delta = expected[[0, 0]] - actual[[0, 0]];
    assert_close(
        f00_delta,
        -6.143_850_659_936_501e-4,
        5.0e-16,
        "table-derived default get_kfock source still misses water F(0,0)",
    );
    assert!(
        f00_delta.abs() > 1.0e-8,
        "the fixed table-derived tensor remains a diagnostic residual, not the active live-shell-charge production source"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_full_ao_cache_from_onecenter_tensor_matches_gxtb_binary_offsite_cache() {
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
        "ref/xtb-gxtb/gxtb_arm64_parity_test/bin/xtb"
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
    let onecenter_shell_tensor =
        onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);

    let parameter_table = gxtb_kfock_parameter_table_from_element_shell_rules(
        &structure,
        &basis,
        gxtb_kfock_global_upstream_element_shell_source_producer_rules(),
    )
    .expect("materialize explicit historical water source table");
    let actual = gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table(
        &structure,
        &basis,
        overlap.view(),
        density.view(),
        onecenter_shell_tensor,
        parameter_table,
    )
    .expect("replay recovered full get_kfock AO-cache path");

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
#[cfg(feature = "diagnostic-tests")]
fn kfock_water_cache_scan_fixture_records_final_cache_aliases() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));

    assert_eq!(
        fixture.cache_scan.ao_fock_cache_aliases,
        vec![
            "cache_plus_0x318".to_string(),
            "cache_plus_0x328".to_string(),
            "cache_plus_0x340".to_string(),
            "cache_plus_0x368".to_string(),
        ],
        "raw LLDB cache scan should record every descriptor alias of the final AO cache"
    );
    assert_eq!(
        fixture.cache_scan.ao_fock_cache_base_addresses,
        vec!["0x101f18950".to_string()],
        "final AO-cache aliases must share the same return-state backing allocation"
    );
    assert_eq!(
        fixture.cache_scan.ao_fock_cache_exact_return_matches,
        vec![
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptors_return".to_string(),
                name: "cache_plus_0x318".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptors_return".to_string(),
                name: "cache_plus_0x328".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptors_return".to_string(),
                name: "cache_plus_0x340".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptors_return".to_string(),
                name: "cache_plus_0x368".to_string(),
                value_offset: 0,
            },
        ],
        "the final AO-cache matrix should appear only as return-state cache-scan aliases in the current raw capture"
    );
    assert_eq!(
        fixture.cache_scan.ao_fock_cache_exact_delta_matches,
        vec![
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptor_deltas".to_string(),
                name: "cache_plus_0x318".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptor_deltas".to_string(),
                name: "cache_plus_0x328".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptor_deltas".to_string(),
                name: "cache_plus_0x340".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptor_deltas".to_string(),
                name: "cache_plus_0x368".to_string(),
                value_offset: 0,
            },
        ],
        "the final AO-cache return-minus-entry matrix should be exact only for the final cache-scan delta aliases"
    );
    assert_eq!(
        fixture.cache_scan.nonzero_delta_descriptors,
        vec![
            "cache_plus_0x318".to_string(),
            "cache_plus_0x328".to_string(),
            "cache_plus_0x340".to_string(),
            "cache_plus_0x368".to_string(),
            "cache_plus_0x388".to_string(),
            "cache_plus_0x398".to_string(),
            "cache_plus_0x3b0".to_string(),
            "cache_plus_0x3d8".to_string(),
        ],
        "raw LLDB cache scan should keep smaller nonzero return-delta descriptors visible"
    );
    assert_eq!(
        fixture.cache_scan.working_ao_fock_delta_aliases,
        vec![
            "cache_plus_0x388".to_string(),
            "cache_plus_0x398".to_string(),
            "cache_plus_0x3b0".to_string(),
            "cache_plus_0x3d8".to_string(),
        ],
        "raw LLDB cache scan should keep the changed working AO-Fock descriptor family separate from final AO-cache aliases"
    );
    assert_eq!(
        fixture.cache_scan.working_ao_fock_delta_base_addresses,
        vec!["0x8c4c00d80".to_string()],
        "working AO-Fock delta aliases must stay on their separate return-state backing allocation"
    );
    assert_eq!(
        fixture
            .cache_scan
            .working_ao_fock_delta_exact_return_matches,
        vec![
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_descriptors_return".to_string(),
                name: "cache_ao_fock_0x3b0".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptors_return".to_string(),
                name: "cache_plus_0x388".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptors_return".to_string(),
                name: "cache_plus_0x398".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptors_return".to_string(),
                name: "cache_plus_0x3b0".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptors_return".to_string(),
                name: "cache_plus_0x3d8".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "stack_descriptors_return".to_string(),
                name: "sp_plus_0x68".to_string(),
                value_offset: 4,
            },
        ],
        "the working AO-Fock delta should remain tied to its direct cache descriptor and stack-owner window"
    );
    assert_eq!(
        fixture.cache_scan.working_ao_fock_delta_exact_delta_matches,
        vec![
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_descriptor_deltas".to_string(),
                name: "cache_ao_fock_0x3b0".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptor_deltas".to_string(),
                name: "cache_plus_0x388".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptor_deltas".to_string(),
                name: "cache_plus_0x398".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptor_deltas".to_string(),
                name: "cache_plus_0x3b0".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "cache_scan_descriptor_deltas".to_string(),
                name: "cache_plus_0x3d8".to_string(),
                value_offset: 0,
            },
            GxtbMfxGetKfockExactMatrixMatch {
                section: "stack_descriptor_deltas".to_string(),
                name: "sp_plus_0x68".to_string(),
                value_offset: 4,
            },
        ],
        "the working AO-Fock return-minus-entry delta should remain exact for the direct cache descriptor, cache aliases, and stack-owner window"
    );
    assert_eq!(
        fixture.cache_scan.current_source_candidate_descriptor, "cache_plus_0x140",
        "current-source candidate must stay tied to the reviewed raw cache-scan descriptor"
    );
    assert_eq!(
        fixture.cache_scan.current_source_candidate_aliases,
        vec![
            "cache_plus_0x130".to_string(),
            "cache_plus_0x140".to_string(),
            "cache_plus_0x158".to_string(),
            "cache_plus_0x180".to_string(),
        ],
        "raw LLDB cache scan should record every alias of the unchanged current-source candidate family"
    );
    assert_eq!(
        fixture.cache_scan.current_source_candidate_base_addresses,
        vec!["0x101f15960".to_string()],
        "current-source candidate aliases must share the same raw backing allocation"
    );
    assert!(
        fixture
            .cache_scan
            .current_source_candidate_aliases
            .iter()
            .all(|name| !fixture.cache_scan.nonzero_delta_descriptors.contains(name)),
        "current-source candidate aliases are unchanged across get_kfock entry/return"
    );
    let unchanged_group_bases: Vec<&str> = fixture
        .cache_scan
        .unchanged_nonzero_base_groups
        .iter()
        .map(|group| group.base_address.as_str())
        .collect();
    assert_eq!(
        unchanged_group_bases,
        vec![
            "0x101f15960",
            "0x101f159c0",
            "0x101f15a40",
            "0x101f15a80",
            "0x101f15de0",
            "0x101f15ee0",
        ],
        "raw cache-scan fixture should preserve every sane unchanged nonzero base group"
    );
    let current_group = fixture
        .cache_scan
        .unchanged_nonzero_base_groups
        .iter()
        .find(|group| group.base_address == "0x101f15960")
        .expect("current-source candidate base group");
    assert_eq!(
        current_group.aliases, fixture.cache_scan.current_source_candidate_aliases,
        "the explicit current-source candidate should be the first unchanged nonzero base group"
    );
    assert_eq!(
        current_group.descriptor_start_alias.as_deref(),
        Some("cache_plus_0x180"),
        "current-source candidate group should identify the descriptor-start alias"
    );
    assert_eq!(
        current_group.descriptor_start_header_words.as_deref(),
        Some(
            [
                4_327_561_568,
                18_446_744_073_709_551_609,
                8,
                3_311_419_785_216,
                8,
                1,
                1,
                2,
                2,
                1,
                2,
                4,
            ]
            .as_slice()
        ),
        "current-source descriptor-start header words should preserve the raw LLDB shape evidence"
    );
    assert_eq!(
        current_group.descriptor_start_extent_candidates.as_deref(),
        Some([8, 8, 1, 1, 2, 2, 1, 2, 4].as_slice()),
        "current-source descriptor-start extent candidates should stay tied to the start alias"
    );
    assert_gxtb_mfx_kfock_descriptor_layout(
        current_group
            .descriptor_start_layout
            .as_ref()
            .expect("current-source descriptor-start layout"),
        "0x101f15960",
        -7,
        8,
        3_311_419_785_216,
        3,
        3,
        &[[8, 1, 1], [2, 2, 1]],
        &[2, 4],
        "current-source descriptor-start layout",
    );
    assert_close(
        current_group.max_abs,
        2.507_610_218_483_300_6e-2,
        1.0e-15,
        "current-source candidate base group max_abs",
    );
    let late_group = fixture
        .cache_scan
        .unchanged_nonzero_base_groups
        .iter()
        .find(|group| group.base_address == "0x101f15de0")
        .expect("late stable cache-scan source base group");
    assert_eq!(
        late_group.aliases,
        vec![
            "cache_plus_0x880".to_string(),
            "cache_plus_0x898".to_string(),
            "cache_plus_0x8c0".to_string(),
        ],
        "late unchanged source group aliases should stay grouped by backing base"
    );
    assert_eq!(
        late_group.descriptor_start_alias.as_deref(),
        Some("cache_plus_0x8c0"),
        "late unchanged source group should identify its descriptor-start alias"
    );
    assert_eq!(
        late_group.descriptor_start_header_words.as_deref(),
        Some(
            [
                4_327_562_720,
                18_446_744_073_709_551_613,
                40,
                5_506_148_073_472,
                40,
                1,
                1,
                2,
                2,
                1,
                3,
                4_327_562_976,
            ]
            .as_slice()
        ),
        "late descriptor-start header words should preserve the raw LLDB shape evidence"
    );
    assert_eq!(
        late_group.descriptor_start_extent_candidates.as_deref(),
        Some([40, 40, 1, 1, 2, 2, 1, 3].as_slice()),
        "late descriptor-start extent candidates should stay tied to the start alias"
    );
    assert_gxtb_mfx_kfock_descriptor_layout(
        late_group
            .descriptor_start_layout
            .as_ref()
            .expect("late descriptor-start layout"),
        "0x101f15de0",
        -3,
        40,
        5_506_148_073_472,
        2,
        5,
        &[[40, 1, 1], [2, 2, 1]],
        &[3, 4_327_562_976],
        "late descriptor-start layout",
    );
    assert_close(
        late_group.max_abs,
        1.194_930_441_312_666_5,
        1.0e-15,
        "late stable source group max_abs",
    );
    let truncated_group = fixture
        .cache_scan
        .unchanged_nonzero_base_groups
        .iter()
        .find(|group| group.base_address == "0x101f15ee0")
        .expect("truncated stable cache-scan source base group");
    assert_eq!(
        truncated_group.descriptor_start_alias, None,
        "last unchanged source group is truncated by the 0x900-byte cache scan and must not invent a descriptor-start alias"
    );
    assert_eq!(
        truncated_group.descriptor_start_header_words, None,
        "truncated stable source group must not invent descriptor-start header words"
    );
    assert_eq!(
        truncated_group.descriptor_start_extent_candidates, None,
        "truncated stable source group must not invent descriptor-start extent candidates"
    );
    assert!(
        truncated_group.descriptor_start_layout.is_none(),
        "truncated stable source group must not invent descriptor-start layout metadata"
    );
    let square_prefix_group_bases: Vec<&str> = fixture
        .cache_scan
        .unchanged_square_prefix_base_groups
        .iter()
        .map(|group| group.base_address.as_str())
        .collect();
    assert_eq!(
        square_prefix_group_bases,
        vec!["0x101f13af0", "0x101f13b70"],
        "raw cache-scan fixture should preserve stable non-AO square-prefix source groups"
    );
    let shell_pair_group = fixture
        .cache_scan
        .unchanged_square_prefix_base_groups
        .iter()
        .find(|group| group.base_address == "0x101f13af0")
        .expect("stable 4x4 square-prefix source group");
    assert_eq!(
        shell_pair_group.aliases,
        vec![
            "cache_plus_0xd8".to_string(),
            "cache_plus_0xe8".to_string(),
            "cache_plus_0x100".to_string(),
            "cache_plus_0x128".to_string(),
        ],
        "stable 4x4 square-prefix aliases should stay grouped by backing base"
    );
    assert_eq!(
        shell_pair_group.descriptor_start_alias, "cache_plus_0x128",
        "stable 4x4 square-prefix source should identify the descriptor-start alias"
    );
    assert_eq!(
        shell_pair_group.descriptor_start_header_words.as_deref(),
        Some(
            [
                4_327_553_776,
                18_446_744_073_709_551_611,
                8,
                3_307_124_817_920,
                8,
                1,
                1,
                4,
                4,
                1,
                4,
                4_327_561_568,
            ]
            .as_slice()
        ),
        "stable 4x4 square-prefix header should preserve the raw LLDB descriptor words"
    );
    assert_eq!(
        shell_pair_group
            .descriptor_start_extent_candidates
            .as_deref(),
        Some([8, 8, 1, 1, 4, 4, 1, 4].as_slice()),
        "stable 4x4 square-prefix extent candidates should stay tied to the start alias"
    );
    assert_gxtb_mfx_kfock_descriptor_layout(
        shell_pair_group
            .descriptor_start_layout
            .as_ref()
            .expect("stable 4x4 square-prefix descriptor layout"),
        "0x101f13af0",
        -5,
        8,
        3_307_124_817_920,
        2,
        3,
        &[[8, 1, 1], [4, 4, 1]],
        &[4, 4_327_561_568],
        "stable 4x4 square-prefix descriptor layout",
    );
    assert_eq!(
        shell_pair_group.square_dimension, 4,
        "stable shell-pair square prefix should expose its 4x4 finite payload separately from AO matrices"
    );
    assert_ne!(
        shell_pair_group.square_dimension, fixture.nao,
        "stable shell-pair square prefix is a non-AO descriptor payload and must not be promoted as a 6x6 AO cache"
    );
    let shell_pair_prefix = matrix_from_rows(
        &shell_pair_group.square_prefix,
        "stable 4x4 square-prefix payload",
    );
    assert_eq!(shell_pair_prefix.dim(), (4, 4));
    assert_close(
        shell_pair_prefix[[0, 0]],
        0.627_814_264_178_743_2,
        1.0e-15,
        "stable 4x4 square-prefix value (0,0)",
    );
    assert_close(
        shell_pair_prefix[[0, 1]],
        0.093_790_174_304_990_79,
        1.0e-15,
        "stable 4x4 square-prefix value (0,1)",
    );
    assert_close(
        shell_pair_prefix[[2, 3]],
        0.024_422_853_574_691_79,
        1.0e-15,
        "stable 4x4 square-prefix value (2,3)",
    );
    assert_close(
        shell_pair_prefix[[3, 3]],
        0.330_673_408_241_517_03,
        1.0e-15,
        "stable 4x4 square-prefix value (3,3)",
    );
    assert_close(
        shell_pair_group.max_abs,
        0.627_814_264_178_743_2,
        1.0e-15,
        "stable 4x4 square-prefix source max_abs",
    );
    let small_prefix_group = fixture
        .cache_scan
        .unchanged_square_prefix_base_groups
        .iter()
        .find(|group| group.base_address == "0x101f13b70")
        .expect("stable 2x2 square-prefix source group");
    assert_eq!(
        small_prefix_group.aliases,
        vec![
            "cache_plus_0x210".to_string(),
            "cache_plus_0x220".to_string(),
            "cache_plus_0x238".to_string(),
            "cache_plus_0x260".to_string(),
        ],
        "stable 2x2 square-prefix aliases should stay grouped by backing base"
    );
    assert_eq!(
        small_prefix_group.descriptor_start_alias, "cache_plus_0x260",
        "stable 2x2 square-prefix source should identify the descriptor-start alias"
    );
    assert_gxtb_mfx_kfock_descriptor_layout(
        small_prefix_group
            .descriptor_start_layout
            .as_ref()
            .expect("stable 2x2 square-prefix descriptor layout"),
        "0x101f13b70",
        -3,
        8,
        3_307_124_817_920,
        2,
        3,
        &[[8, 1, 1], [2, 2, 1]],
        &[3, 4_327_561_792],
        "stable 2x2 square-prefix descriptor layout",
    );
    assert_eq!(
        small_prefix_group.square_dimension, 2,
        "stable small square prefix should expose its 2x2 finite payload separately from AO matrices"
    );
    assert_ne!(
        small_prefix_group.square_dimension, fixture.nao,
        "stable small square prefix is a non-AO descriptor payload and must not be promoted as a 6x6 AO cache"
    );
    let small_prefix = matrix_from_rows(
        &small_prefix_group.square_prefix,
        "stable 2x2 square-prefix payload",
    );
    assert_eq!(small_prefix.dim(), (2, 2));
    assert_close(
        small_prefix[[0, 1]],
        0.001_456_901_742_771_521,
        1.0e-18,
        "stable 2x2 square-prefix value (0,1)",
    );
    assert_close(
        small_prefix[[1, 0]],
        0.0,
        0.0,
        "stable 2x2 square-prefix value (1,0)",
    );
    assert_close(
        small_prefix_group.max_abs,
        0.001_456_901_742_771_521,
        1.0e-18,
        "stable 2x2 square-prefix source max_abs",
    );
    let shell_pair_base =
        usize::from_str_radix(shell_pair_group.base_address.trim_start_matches("0x"), 16)
            .expect("stable 4x4 square-prefix base must be hex");
    let small_prefix_base =
        usize::from_str_radix(small_prefix_group.base_address.trim_start_matches("0x"), 16)
            .expect("stable 2x2 square-prefix base must be hex");
    assert_eq!(
        small_prefix_base - shell_pair_base,
        shell_pair_prefix.len() * std::mem::size_of::<Real>(),
        "stable 2x2 square-prefix base should begin immediately after the preserved 4x4 payload, proving it is a contiguous non-AO source suballocation"
    );
    assert_eq!(
        fixture.cache_scan.working_ao_fock_delta_source_descriptor,
        "cache_ao_fock_0x3b0",
        "working AO-Fock delta must stay anchored to the direct return descriptor used to derive it"
    );
    assert_eq!(
        fixture
            .cache_scan
            .working_ao_fock_delta_stack_descriptor
            .name,
        "sp_plus_0x68",
        "working AO-Fock delta must stay tied to the stack descriptor that owns its backing window"
    );
    assert_eq!(
        fixture
            .cache_scan
            .working_ao_fock_delta_stack_descriptor
            .base_address_hex,
        "0x8c4c00d60",
        "working AO-Fock stack descriptor base must match the raw LLDB capture"
    );
    assert_eq!(
        fixture
            .cache_scan
            .working_ao_fock_delta_stack_descriptor
            .header_words
            .as_deref(),
        Some(
            [
                37_660_659_040,
                18_446_744_073_709_551_615,
                8,
                3_302_829_850_624,
                8,
                1,
                1,
                3,
                6_171_892_928,
                6_171_893_552,
                4_327_546_208,
                0,
            ]
            .as_slice()
        ),
        "working AO-Fock stack owner should preserve the raw sp_plus_0x68 header words"
    );
    assert_eq!(
        fixture
            .cache_scan
            .working_ao_fock_delta_stack_descriptor
            .extent_candidates
            .as_deref(),
        Some([8, 8, 1, 1, 3].as_slice()),
        "working AO-Fock stack owner should preserve raw extent candidates"
    );
    assert_gxtb_mfx_kfock_descriptor_layout(
        fixture
            .cache_scan
            .working_ao_fock_delta_stack_descriptor
            .layout
            .as_ref()
            .expect("working AO-Fock stack owner layout"),
        "0x8c4c00d60",
        -1,
        8,
        3_302_829_850_624,
        1,
        3,
        &[[8, 1, 1]],
        &[3, 6_171_892_928, 6_171_893_552, 4_327_546_208, 0],
        "working AO-Fock stack owner layout",
    );
    assert_eq!(
        fixture
            .cache_scan
            .working_ao_fock_delta_stack_descriptor
            .value_offset,
        4,
        "working AO-Fock cache base must begin four doubles after the owning stack descriptor base"
    );
    let stack_base = usize::from_str_radix(
        fixture
            .cache_scan
            .working_ao_fock_delta_stack_descriptor
            .base_address_hex
            .trim_start_matches("0x"),
        16,
    )
    .expect("working AO-Fock stack base must be hex");
    let working_base = usize::from_str_radix(
        fixture.cache_scan.working_ao_fock_delta_base_addresses[0].trim_start_matches("0x"),
        16,
    )
    .expect("working AO-Fock cache base must be hex");
    assert_eq!(
        stack_base
            + fixture
                .cache_scan
                .working_ao_fock_delta_stack_descriptor
                .value_offset
                * std::mem::size_of::<Real>(),
        working_base,
        "stack descriptor base plus value_offset doubles must point at the working AO-Fock allocation"
    );
    assert!(
        fixture
            .cache_scan
            .working_ao_fock_delta_aliases
            .iter()
            .all(|name| !fixture.cache_scan.ao_fock_cache_aliases.contains(name)),
        "working AO-Fock delta aliases must not be treated as final AO-cache aliases"
    );
    assert!(
        fixture
            .cache_scan
            .ao_fock_cache_aliases
            .contains(&fixture.source.cache_descriptor_name),
        "curated AO-cache descriptor must be one of the exact final-cache aliases"
    );

    let working_delta = matrix_from_rows(
        &fixture.working_ao_fock_delta,
        "binary get_kfock working AO-Fock delta",
    );
    let stack_window_delta = matrix_from_rows(
        &fixture.working_ao_fock_delta_stack_window_delta,
        "binary get_kfock working AO-Fock stack-window delta",
    );
    let final_cache = matrix_from_rows(&fixture.ao_fock_cache, "binary get_kfock final AO cache");
    let final_cache_entry = matrix_from_rows(
        &fixture.ao_fock_cache_entry,
        "binary get_kfock final AO-cache entry matrix",
    );
    let final_cache_delta = matrix_from_rows(
        &fixture.ao_fock_cache_delta,
        "binary get_kfock final AO-cache return-minus-entry delta",
    );
    let current_source_candidate_base_prefix = matrix_from_rows(
        &fixture.current_source_candidate_base_prefix,
        "binary get_kfock current-source candidate base prefix",
    );
    let current_group_base_prefix = matrix_from_rows(
        &current_group.base_prefix,
        "binary get_kfock current-source candidate group base prefix",
    );
    assert_eq!(
        final_cache_delta, final_cache,
        "final AO-cache return-minus-entry delta must match the curated final AO cache for water call 2"
    );
    assert!(
        final_cache_entry.iter().all(|value| *value == 0.0),
        "water call-2 final AO-cache aliases must enter get_kfock as zero matrices"
    );
    assert_eq!(
        &final_cache_entry + &final_cache_delta,
        final_cache,
        "final AO-cache entry plus return-minus-entry delta must reconstruct the curated final AO cache"
    );
    assert_eq!(
        working_delta.dim(),
        final_cache.dim(),
        "working AO-Fock delta must be captured at the same AO shape as the final cache"
    );
    assert_eq!(
        current_source_candidate_base_prefix.dim(),
        final_cache.dim(),
        "current-source candidate base prefix is captured as a square prefix for fixture comparison"
    );
    assert_close(
        current_source_candidate_base_prefix[[0, 1]],
        2.507_610_218_483_300_6e-2,
        1.0e-15,
        "current-source candidate base-prefix value (0,1) from cache_plus_0x140 alias family",
    );
    assert_close(
        current_source_candidate_base_prefix[[2, 1]],
        -1.345_574_175e-2,
        1.0e-15,
        "current-source candidate base-prefix value (2,1) from cache_plus_0x140 alias family",
    );
    assert_eq!(
        current_group_base_prefix, current_source_candidate_base_prefix,
        "current-source candidate top-level prefix must mirror the grouped base-prefix evidence"
    );
    assert_close(
        working_delta[[0, 0]],
        2.361_044_686_018_306_7e-2,
        1.0e-15,
        "working AO-Fock delta F(0,0) from cache_ao_fock_0x3b0",
    );
    assert_eq!(
        stack_window_delta, working_delta,
        "stack descriptor return-minus-entry window must match the curated working AO-Fock delta"
    );
    assert_ne!(
        working_delta, final_cache,
        "working AO-Fock delta is an intermediate descriptor payload, not the final AO cache"
    );
    assert_ne!(
        current_source_candidate_base_prefix, final_cache,
        "current-source candidate base prefix is an unchanged source-family payload, not the final AO cache"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_decoded_descriptor_layout_reconstructs_square_prefix_views() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));

    let shell_pair_group = fixture
        .cache_scan
        .unchanged_square_prefix_base_groups
        .iter()
        .find(|group| group.base_address == "0x101f13af0")
        .expect("stable 4x4 square-prefix source group");
    let shell_pair_layout = shell_pair_group
        .descriptor_start_layout
        .as_ref()
        .expect("stable 4x4 square-prefix descriptor layout");
    let shell_pair_values = shell_pair_group
        .square_prefix
        .iter()
        .flatten()
        .copied()
        .collect::<Vec<_>>();

    let shell_pair_view = gxtb_get_kfock_descriptor_square_prefix_view(
        &shell_pair_values,
        shell_pair_layout.element_length,
        shell_pair_layout.rank,
        shell_pair_layout.type_code,
        shell_pair_layout.dimension_triplets.as_slice(),
    )
    .expect("lower stable 4x4 descriptor layout into a square-prefix view");

    assert_eq!(
        shell_pair_view.dim(),
        (4, 4),
        "stable shell-pair descriptor layout should lower to its 4x4 prefix view"
    );
    assert_close(
        shell_pair_view[[0, 1]],
        9.379_017_430_499_079e-2,
        1.0e-15,
        "stable shell-pair square-prefix view (0,1)",
    );
    assert_close(
        shell_pair_view[[3, 3]],
        3.306_734_082_415_170_3e-1,
        1.0e-15,
        "stable shell-pair square-prefix view (3,3)",
    );

    let current_group = fixture
        .cache_scan
        .unchanged_nonzero_base_groups
        .iter()
        .find(|group| group.base_address == "0x101f15960")
        .expect("current-source candidate base group");
    let current_layout = current_group
        .descriptor_start_layout
        .as_ref()
        .expect("current-source descriptor-start layout");
    let current_values = current_group
        .base_prefix
        .iter()
        .flatten()
        .copied()
        .collect::<Vec<_>>();

    let current_view = gxtb_get_kfock_descriptor_square_prefix_view(
        &current_values,
        current_layout.element_length,
        current_layout.rank,
        current_layout.type_code,
        current_layout.dimension_triplets.as_slice(),
    )
    .expect("lower current-source descriptor layout into a square-prefix view");

    assert_eq!(
        current_view.dim(),
        (2, 2),
        "current-source descriptor layout should expose the raw 2x2 square prefix"
    );
    assert_close(
        current_view[[0, 1]],
        current_group.base_prefix[0][1],
        0.0,
        "current-source square-prefix view follows contiguous raw descriptor storage",
    );
    assert_close(
        current_view[[1, 0]],
        current_group.base_prefix[0][2],
        0.0,
        "current-source square-prefix view is not the top-left of the AO-shaped preview",
    );

    let late_group = fixture
        .cache_scan
        .unchanged_nonzero_base_groups
        .iter()
        .find(|group| group.base_address == "0x101f15de0")
        .expect("late stable non-Real descriptor group");
    let late_layout = late_group
        .descriptor_start_layout
        .as_ref()
        .expect("late descriptor-start layout");
    let late_values = late_group
        .base_prefix
        .iter()
        .flatten()
        .copied()
        .collect::<Vec<_>>();
    let err = gxtb_get_kfock_descriptor_square_prefix_view(
        &late_values,
        late_layout.element_length,
        late_layout.rank,
        late_layout.type_code,
        late_layout.dimension_triplets.as_slice(),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("real*8"),
        "non-real descriptor layout should not be lowered as a square Real matrix: {err}"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_decoded_shell_scale_descriptor_selects_stable_square_prefix_arg4() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));

    let shell_pair_group = fixture
        .cache_scan
        .unchanged_square_prefix_base_groups
        .iter()
        .find(|group| group.base_address == "0x101f13af0")
        .expect("stable 4x4 square-prefix source group");
    let shell_pair_layout = shell_pair_group
        .descriptor_start_layout
        .as_ref()
        .expect("stable 4x4 square-prefix descriptor layout");
    let shell_pair_data = shell_pair_group
        .square_prefix
        .iter()
        .flatten()
        .copied()
        .collect::<Vec<_>>();

    let descriptor = gxtb_get_kfock_shell_scale_arg4_descriptor_from_square_prefix_layout(
        basis.nsh,
        shell_pair_layout.element_length,
        shell_pair_layout.rank,
        shell_pair_layout.type_code,
        shell_pair_layout.dimension_triplets.as_slice(),
    )
    .expect("stable 4x4 square-prefix layout should lower to a shell-scale arg4 descriptor");
    assert_eq!(
        descriptor,
        GxtbKfockShellScaleArg4DescriptorInput {
            base_offset: 0,
            shells: basis.nsh,
            outer_stride: basis.nsh as isize,
            inner_stride: 1,
        },
        "decoded descriptor-start layout should preserve contiguous shell-pair arg4 strides"
    );

    let shell_scale = gxtb_get_kfock_shell_scale_arg4_view(&shell_pair_data, descriptor)
        .expect("stable square-prefix source should be selectable as an arg4 shell-scale view");
    assert_eq!(shell_scale.dim(), (basis.nsh, basis.nsh));
    for ((row, col), &value) in shell_scale.indexed_iter() {
        assert_close(
            value,
            shell_pair_group.square_prefix[row][col],
            0.0,
            &format!("stable square-prefix arg4 shell-scale view ({row},{col})"),
        );
    }

    let current_group = fixture
        .cache_scan
        .unchanged_nonzero_base_groups
        .iter()
        .find(|group| group.base_address == "0x101f15960")
        .expect("current-source candidate base group");
    let current_layout = current_group
        .descriptor_start_layout
        .as_ref()
        .expect("current-source descriptor-start layout");
    let err = gxtb_get_kfock_shell_scale_arg4_descriptor_from_square_prefix_layout(
        basis.nsh,
        current_layout.element_length,
        current_layout.rank,
        current_layout.type_code,
        current_layout.dimension_triplets.as_slice(),
    )
    .expect_err("2x2 current-source prefix must not become a water nsh=4 shell-scale view");
    assert!(
        err.to_string().contains("shell count"),
        "dimension mismatch should identify shell count ownership: {err}"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_water_fixture_preserves_shell_scale_callsite_arg4_evidence() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let shell_pair_group = fixture
        .cache_scan
        .unchanged_square_prefix_base_groups
        .iter()
        .find(|group| group.base_address == "0x101f13af0")
        .expect("stable 4x4 square-prefix source group");
    let expected_shell_scale = shell_pair_group
        .square_prefix
        .iter()
        .flatten()
        .copied()
        .collect::<Vec<_>>();

    let snapshots = fixture
        .cache_scan
        .shell_scale_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve live shell-helper callsite snapshots");
    assert_eq!(
        snapshots.len(),
        3,
        "water call 2 should capture the three serial shell-helper callsites"
    );
    let shared_arg4_base = snapshots[0]
        .shell_scale_arg4_descriptor
        .base_address_hex
        .as_deref()
        .expect("shell-scale arg4 base address");
    assert!(
        shared_arg4_base.starts_with("0x"),
        "shell-scale arg4 base should remain a raw runtime address"
    );

    let expected_callsites = [
        ("cluster1", "0x1000cb8b0"),
        ("cluster2", "0x1000cbbcc"),
        ("cluster3", "0x1000cbcc0"),
    ];
    for (snapshot, (cluster, address)) in snapshots.iter().zip(expected_callsites) {
        assert_eq!(snapshot.cluster, cluster, "shell callsite cluster label");
        assert_eq!(
            snapshot.snapshot_address_hex, address,
            "{cluster} shell-helper callsite address"
        );
        assert_eq!(snapshot.object_slot, "ShellPairScaleDescriptor");
        assert_eq!(snapshot.shell_scale_arg4_register, "x3");
        assert_eq!(snapshot.source_arg5_register, "x4");
        assert_eq!(
            snapshot.shell_scale_arg4_descriptor.name,
            "arg4_shell_scale_x3"
        );
        assert_eq!(
            callsite_descriptor_base_hex(
                &snapshot.shell_scale_arg4_descriptor,
                &format!("{cluster} shell-scale arg4"),
            ),
            shared_arg4_base,
            "{cluster} should share the same live arg4 shell-scale descriptor"
        );
        assert_eq!(
            callsite_descriptor_base_word_index(
                &snapshot.shell_scale_arg4_descriptor,
                &format!("{cluster} shell-scale arg4"),
            ),
            0
        );
        assert_eq!(
            snapshot.shell_scale_arg4_descriptor.extent_candidates,
            vec![8, 8, 1, 1, 4, 4, 1, 4],
            "{cluster} arg4 descriptor extents should expose the 4x4 shell-scale layout"
        );
        assert!(
            snapshot.shell_scale_arg4_descriptor.first_doubles.len() >= expected_shell_scale.len(),
            "{cluster} arg4 descriptor should preserve the full water shell-scale prefix"
        );
        for (idx, (actual, &expected)) in snapshot
            .shell_scale_arg4_descriptor
            .first_doubles
            .iter()
            .zip(expected_shell_scale.iter())
            .enumerate()
        {
            assert_close(
                actual.expect("shell-scale arg4 prefix should be finite"),
                expected,
                0.0,
                &format!("{cluster} shell-scale arg4 double {idx}"),
            );
        }
        assert_eq!(
            snapshot.source_arg5_descriptor.name, "arg5_source_x4",
            "{cluster} should also preserve the visible source operand descriptor"
        );
        assert_eq!(
            callsite_descriptor_base_word_index(
                &snapshot.source_arg5_descriptor,
                &format!("{cluster} source arg5"),
            ),
            0,
            "{cluster} source arg5 descriptor should point at its payload start"
        );
        assert!(
            snapshot
                .source_arg5_descriptor
                .extent_candidates
                .contains(&6),
            "{cluster} source arg5 descriptor should expose AO-shaped source extents"
        );
        assert!(
            snapshot
                .source_arg5_descriptor
                .first_doubles
                .iter()
                .flatten()
                .any(|value| value.abs() > 1.0e-12),
            "{cluster} source arg5 descriptor should preserve nonzero source values"
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn released_x64_cluster1_sources_are_sp_and_reject_ps_orientation() {
    #[derive(Debug, serde::Deserialize)]
    struct Fixture {
        cases: Vec<Case>,
    }
    #[derive(Debug, serde::Deserialize)]
    struct Case {
        system: String,
        spin: usize,
        nspin: usize,
        #[serde(rename = "P")]
        density: Vec<Vec<Real>>,
        #[serde(rename = "S")]
        overlap: Vec<Vec<Real>>,
        cluster1_source: Vec<Vec<Real>>,
    }

    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/kfock_source_recovery/released_x64.json");
    let fixture: Fixture = load_json(path);
    assert_eq!(fixture.cases.len(), 6);

    for case in fixture.cases {
        let density = matrix_from_rows(&case.density, "released KFOCK density");
        let overlap = matrix_from_rows(&case.overlap, "released KFOCK overlap");
        let expected = matrix_from_rows(&case.cluster1_source, "released cluster-1 source");
        let sources =
            gxtb_kfock_hadamard_sources_from_density_overlap(density.view(), overlap.view())
                .unwrap();

        assert_matrix_close(
            sources.overlap_density_source.view(),
            expected.view(),
            2.0e-15,
            &format!(
                "{} spin {} released cluster-1 S*P source",
                case.system, case.spin
            ),
        );

        let old_ps = density.dot(&overlap);
        let max_old_error = old_ps
            .iter()
            .zip(expected.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, Real::max);
        assert!(
            max_old_error > 1.0e-2,
            "{} spin {} old P*S source must remain detectably wrong; max error={max_old_error:e}",
            case.system,
            case.spin
        );

        let expected_scale = if case.nspin == 1 { 0.5 } else { 1.0 };
        assert_close(
            gxtb_get_kfock_spin_scale(case.nspin).unwrap(),
            expected_scale,
            0.0,
            &format!("{} spin {} final worker spin scale", case.system, case.spin),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_shell_sources_density_overlap_match_snapshots() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");
    let nao = fixture.nao;

    let sources = gxtb_kfock_shell_sources_from_density_overlap(density.view(), overlap.view())
        .expect("build binary-observed shell callsite source matrices");

    let expected_cluster1 = overlap.dot(&density);
    let expected_cluster2 = overlap.dot(&density).dot(&overlap) * 0.5;
    assert_matrix_close(
        sources.overlap_density_source.view(),
        expected_cluster1.view(),
        1.0e-14,
        "cluster1 shell source is S*D",
    );
    assert_matrix_close(
        sources.half_overlap_density_overlap_source.view(),
        expected_cluster2.view(),
        1.0e-14,
        "cluster2 shell source is 0.5*S*D*S",
    );
    assert_matrix_close(
        sources.untransformed_density_source.view(),
        density.view(),
        0.0,
        "cluster3 shell source is D",
    );

    let snapshots = fixture
        .cache_scan
        .shell_scale_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve shell-helper callsite snapshots");
    for snapshot in snapshots {
        let expected = match snapshot.cluster.as_str() {
            "cluster1" => sources.overlap_density_source.view(),
            "cluster2" => sources.half_overlap_density_overlap_source.view(),
            "cluster3" => sources.untransformed_density_source.view(),
            other => panic!("unexpected shell callsite cluster {other}"),
        };
        let actual = logical_matrix_from_fortran_callsite_descriptor_prefix(
            &snapshot.source_arg5_descriptor,
            nao,
            nao,
            &format!("{} source arg5", snapshot.cluster),
        );
        assert_matrix_close(
            actual.view(),
            expected,
            1.0e-13,
            &format!("{} binary source arg5 descriptor", snapshot.cluster),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_onsite_hadamard_callsite_source_x7_matches_density_overlap_producers() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");
    let nao = fixture.nao;

    let sources = gxtb_kfock_shell_sources_from_density_overlap(density.view(), overlap.view())
        .expect("build binary-observed get_kfock callsite source matrices");

    let snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");
    let before_snapshots = snapshots
        .iter()
        .filter(|snapshot| is_before_onsite_hadamard_snapshot(snapshot))
        .collect::<Vec<_>>();
    assert_eq!(
        before_snapshots.len(),
        6,
        "water call 2 should capture the six onsite-FX/RI Hadamard callsites"
    );

    let expected_callsites = [
        ("cluster1", "onsite_fx", "0x1000cb908"),
        ("cluster1", "onsite_ri", "0x1000cb930"),
        ("cluster2", "onsite_fx", "0x1000cbab8"),
        ("cluster2", "onsite_ri", "0x1000cbb4c"),
        ("cluster3", "onsite_fx", "0x1000cbd20"),
        ("cluster3", "onsite_ri", "0x1000cbd80"),
    ];
    let mut onsite_fx_scale_base: Option<&str> = None;
    let mut onsite_ri_scale_base: Option<&str> = None;

    for (snapshot, (cluster, helper, address)) in before_snapshots.iter().zip(expected_callsites) {
        assert_eq!(snapshot.cluster, cluster, "onsite callsite cluster label");
        assert_eq!(snapshot.helper, helper, "{cluster} onsite helper label");
        assert_eq!(
            snapshot.snapshot_address_hex, address,
            "{cluster} {helper} callsite address"
        );
        assert_eq!(
            snapshot.source_register, "x7",
            "{cluster} {helper} source operand register"
        );
        assert_eq!(
            snapshot.scale_register, "x6",
            "{cluster} {helper} scale operand register"
        );
        assert_eq!(
            snapshot.source_descriptor.name, "x7",
            "{cluster} {helper} source descriptor label"
        );
        assert_eq!(
            snapshot.scale_descriptor.name, "x6",
            "{cluster} {helper} scale descriptor label"
        );
        assert_eq!(
            callsite_descriptor_base_word_index(
                &snapshot.source_descriptor,
                &format!("{cluster} {helper} source x7"),
            ),
            0,
            "{cluster} {helper} source descriptor should point at the payload start"
        );
        assert!(
            snapshot.source_descriptor.extent_candidates.contains(&6),
            "{cluster} {helper} source descriptor should expose AO-shaped source extents"
        );

        let expected = match cluster {
            "cluster1" => sources.overlap_density_source.view(),
            "cluster2" => sources.half_overlap_density_overlap_source.view(),
            "cluster3" => sources.untransformed_density_source.view(),
            other => panic!("unexpected onsite callsite cluster {other}"),
        };
        let actual = logical_matrix_from_fortran_callsite_descriptor_prefix(
            &snapshot.source_descriptor,
            nao,
            nao,
            &format!("{cluster} {helper} source x7"),
        );
        assert_matrix_close(
            actual.view(),
            expected,
            1.0e-13,
            &format!("{cluster} {helper} binary source x7 descriptor"),
        );

        let scale_base = callsite_descriptor_base_hex(
            &snapshot.scale_descriptor,
            &format!("{cluster} {helper} scale x6"),
        );
        assert!(
            scale_base.starts_with("0x"),
            "{cluster} {helper} scale descriptor base should remain a raw runtime address"
        );
        match helper {
            "onsite_fx" => match onsite_fx_scale_base {
                Some(base) => assert_eq!(
                    scale_base, base,
                    "{cluster} onsite-FX calls should share the same scale descriptor"
                ),
                None => onsite_fx_scale_base = Some(scale_base),
            },
            "onsite_ri" => match onsite_ri_scale_base {
                Some(base) => assert_eq!(
                    scale_base, base,
                    "{cluster} onsite-RI calls should share the same scale descriptor"
                ),
                None => onsite_ri_scale_base = Some(scale_base),
            },
            other => panic!("unexpected onsite helper {other}"),
        }
    }

    for cluster in ["cluster1", "cluster2", "cluster3"] {
        let fx = snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_fx"
                    && is_before_onsite_hadamard_snapshot(snapshot)
            })
            .expect("cluster should have an onsite-FX snapshot");
        let ri = snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_ri"
                    && is_before_onsite_hadamard_snapshot(snapshot)
            })
            .expect("cluster should have an onsite-RI snapshot");
        assert_eq!(
            callsite_descriptor_base_hex(&fx.source_descriptor, "onsite-FX source x7"),
            callsite_descriptor_base_hex(&ri.source_descriptor, "onsite-RI source x7"),
            "{cluster} onsite-FX and onsite-RI calls should reuse the same x7 source descriptor"
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_complete_sources_from_callsite_sources_use_binary_sources() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");

    let sources = gxtb_kfock_hadamard_sources_from_density_overlap(density.view(), overlap.view())
        .expect("build binary-observed Hadamard source families");
    let complete_sources = gxtb_kfock_complete_sources_from_callsite(&sources)
        .expect("build descriptor-complete sources from callsite source families");

    assert_matrix_close(
        complete_sources.cluster2_shell_source,
        sources.half_overlap_density_overlap_source.view(),
        1.0e-14,
        "cluster-2 complete source iStack_bc0 from binary source family",
    );
    assert_matrix_close(
        complete_sources.cluster2_atom_source,
        sources.half_overlap_density_overlap_source.view(),
        1.0e-14,
        "cluster-2 complete source iStack_b60 from binary source family",
    );
    assert_matrix_close(
        complete_sources.cluster2_onsite_source,
        sources.half_overlap_density_overlap_source.view(),
        1.0e-14,
        "cluster-2 complete source iStack_b00 from binary source family",
    );
    assert_matrix_close(
        complete_sources.cluster3_shell_source,
        sources.untransformed_density_source.view(),
        0.0,
        "cluster-3 complete source iStack_aa0 from binary source family",
    );
    assert_matrix_close(
        complete_sources.cluster3_atom_source,
        sources.untransformed_density_source.view(),
        0.0,
        "cluster-3 complete source iStack_a40 from binary source family",
    );
    assert_matrix_close(
        complete_sources.cluster3_onsite_source,
        sources.untransformed_density_source.view(),
        0.0,
        "cluster-3 complete source iStack_9e0 from binary source family",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_atom_source_x7_fortran_payload_matches_cluster1_overlap_density() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");
    let nao = fixture.nao;

    let sources = gxtb_kfock_hadamard_sources_from_density_overlap(density.view(), overlap.view())
        .expect("build binary-observed get_kfock Hadamard callsite source matrices");

    let atom_snapshots = fixture
        .cache_scan
        .atom_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve atom-helper callsite snapshots");
    let atom = atom_snapshots
        .iter()
        .find(|snapshot| is_before_atom_hadamard_snapshot(snapshot))
        .expect("cluster1 atom helper before snapshot missing");
    assert_eq!(atom.cluster, "cluster1", "atom helper cluster");
    assert_eq!(
        atom.snapshot_address_hex, "0x1000cb8d8",
        "cluster1 atom helper callsite address"
    );
    assert_eq!(atom.source_register, "x7", "atom helper source register");
    assert_eq!(
        atom.source_descriptor.name, "x7",
        "atom helper source descriptor"
    );
    assert_eq!(
        callsite_descriptor_base_word_index(&atom.source_descriptor, "cluster1 atom source x7"),
        0,
        "cluster1 atom source descriptor should point at the payload start"
    );

    let actual = matrix_from_callsite_descriptor_prefix(
        &atom.source_descriptor,
        nao,
        nao,
        "cluster1 atom source x7",
    );
    // The debugger records the Fortran column-major payload as a linear
    // sequence, while `matrix_from_callsite_descriptor_prefix` materializes it
    // in Rust row-major order.  The raw debugger matrix is therefore the
    // transpose of the logical Fortran source.  This is exactly the distinction
    // that previously made the binary SP source appear as PS.
    assert_matrix_close(
        actual.view(),
        sources.overlap_density_source.t(),
        1.0e-13,
        "cluster1 atom binary source x7 Fortran descriptor",
    );

    let onsite_snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");
    let cluster1_onsite_fx = onsite_snapshots
        .iter()
        .find(|snapshot| {
            snapshot.cluster == "cluster1"
                && snapshot.helper == "onsite_fx"
                && is_before_onsite_hadamard_snapshot(snapshot)
        })
        .expect("cluster1 onsite-FX before snapshot missing");
    assert_ne!(
        callsite_descriptor_base_hex(&atom.source_descriptor, "cluster1 atom source x7"),
        callsite_descriptor_base_hex(
            &cluster1_onsite_fx.source_descriptor,
            "cluster1 onsite-FX source x7",
        ),
        "cluster1 atom helper receives the same D*S payload through distinct runtime storage"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_atom_hadamard_callsite_scale_x6_matches_table_backed_bond_order_damping() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();

    let atom_snapshots = fixture
        .cache_scan
        .atom_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve atom-helper callsite snapshots");
    let atom = atom_snapshots
        .iter()
        .find(|snapshot| is_before_atom_hadamard_snapshot(snapshot))
        .expect("cluster1 atom helper before snapshot missing");
    assert_eq!(atom.cluster, "cluster1", "atom helper cluster");
    assert_eq!(
        atom.scale_register, "x6",
        "cluster1 atom helper BO scale register"
    );
    assert_eq!(
        atom.scale_descriptor.name, "x6",
        "cluster1 atom helper BO scale descriptor"
    );
    assert!(
        atom.scale_descriptor
            .extent_candidates
            .contains(&structure.natoms),
        "cluster1 atom BO scale descriptor should expose atom-pair extents"
    );
    assert_gxtb_mfx_kfock_descriptor_layout(
        atom.scale_descriptor
            .layout
            .as_ref()
            .expect("cluster1 atom x6 BO scale layout"),
        "0x101f2da80",
        -4,
        8,
        3_307_124_817_920,
        2,
        3,
        &[[8, 1, 1], [3, 3, 1]],
        &[3, 4_327_672_144],
        "cluster1 atom x6 BO scale layout",
    );
    assert_eq!(
        atom.scale_trailing_cache_base_address_hex.as_deref(),
        Some("0x101f30950"),
        "cluster1 atom x6 trailer aliases the same-run cache descriptor base"
    );
    let entry_aliases = atom
        .scale_trailing_cache_entry_aliases
        .as_ref()
        .expect("cluster1 atom x6 trailing entry aliases")
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    assert_eq!(
        entry_aliases,
        [
            "cache_plus_0x318",
            "cache_plus_0x328",
            "cache_plus_0x340",
            "cache_plus_0x368",
        ],
        "cluster1 atom x6 trailing entry aliases"
    );
    let return_aliases = atom
        .scale_trailing_cache_return_aliases
        .as_ref()
        .expect("cluster1 atom x6 trailing return aliases")
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    assert_eq!(
        return_aliases,
        [
            "cache_plus_0x318",
            "cache_plus_0x328",
            "cache_plus_0x340",
            "cache_plus_0x368",
        ],
        "cluster1 atom x6 trailing return aliases"
    );
    assert_eq!(
        atom.scale_trailing_cache_descriptor_name.as_deref(),
        Some("cache_plus_0x368"),
        "cluster1 atom x6 trailing canonical cache descriptor"
    );
    let entry_prefix = matrix_from_rows(
        atom.scale_trailing_cache_entry_prefix
            .as_deref()
            .expect("cluster1 atom x6 trailing cache entry prefix"),
        "cluster1 atom x6 trailing cache entry prefix",
    );
    let zero_entry_prefix = Array2::<Real>::zeros((fixture.nao, fixture.nao));
    assert_matrix_close(
        entry_prefix.view(),
        zero_entry_prefix.view(),
        0.0,
        "cluster1 atom x6 trailing cache entry prefix",
    );
    let return_prefix = matrix_from_rows(
        atom.scale_trailing_cache_return_prefix
            .as_deref()
            .expect("cluster1 atom x6 trailing cache return prefix"),
        "cluster1 atom x6 trailing cache return prefix",
    );
    let final_cache = matrix_from_rows(&fixture.ao_fock_cache, "binary get_kfock final AO cache");
    assert_matrix_close(
        return_prefix.view(),
        final_cache.view(),
        0.0,
        "cluster1 atom x6 trailing cache return prefix",
    );

    let actual = matrix_from_callsite_descriptor_prefix(
        &atom.scale_descriptor,
        structure.natoms,
        structure.natoms,
        "cluster1 atom BO scale x6",
    );
    let current_damped = gxtb_bocorr_damping_matrix_from_tables(&structure)
        .expect("build current table-backed finite BO damping matrix");
    let atom_parameters = gxtb_mfx_atom_parameters_from_tables(&structure)
        .expect("build atom-ordered BO pair parameters");
    let pair_strength = gxtb_bocorr_pair_strength_from_atom_parameters(&atom_parameters)
        .expect("build raw BO pair-strength matrix");

    assert_close(
        actual[[0, 1]],
        -1.381_394_568_187_494_8e-2,
        1.0e-16,
        "cluster1 atom x6 O-H observed scale",
    );
    assert_close(
        actual[[1, 2]],
        pair_strength[[1, 2]],
        1.0e-15,
        "cluster1 atom x6 H-H reaches raw BO pair strength",
    );
    assert_close(
        actual[[0, 1]] - current_damped[[0, 1]],
        0.0,
        1.0e-16,
        "cluster1 atom x6 O-H matches table-backed finite BO damping",
    );
    assert_close(
        pair_strength[[0, 1]] - actual[[0, 1]],
        -2.675_881_812_505_128e-5,
        1.0e-16,
        "cluster1 atom x6 O-H is close to but not exactly raw BO pair strength",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_cluster1_atom_bo_hadamard_density_overlap_matches_delta() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");

    let atom_snapshots = fixture
        .cache_scan
        .atom_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve atom-helper callsite snapshots");
    let before = atom_snapshots
        .iter()
        .find(|snapshot| is_before_atom_hadamard_snapshot(snapshot))
        .expect("cluster1 atom helper before snapshot missing");
    let after = atom_snapshots
        .iter()
        .find(|snapshot| snapshot.phase.as_deref() == Some("after"))
        .expect("cluster1 atom helper after snapshot missing");

    let mut actual = logical_matrix_from_fortran_callsite_descriptor_prefix(
        &before.target_stack_descriptor,
        fixture.nao,
        fixture.nao,
        "cluster1 atom target before",
    );
    let expected = logical_matrix_from_fortran_callsite_descriptor_prefix(
        &after.target_stack_descriptor,
        fixture.nao,
        fixture.nao,
        "cluster1 atom target after",
    );

    gxtb_kfock_cluster1_bo_from_density_overlap(
        &mut actual,
        density.view(),
        overlap.view(),
        &structure,
        &basis,
    )
    .expect("apply cluster-1 BO atom Hadamard update from density/overlap");

    assert_matrix_close(
        actual.view(),
        expected.view(),
        1.0e-13,
        "cluster1 atom BO Hadamard update from density/overlap and finite BO scale",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_cluster1_bo_then_onsite_corr_density_overlap_matches_delta() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");
    let onecenter_scale_matrix = matrix_from_rows(
        &fixture.current_source_candidate_base_prefix,
        "onsite-FX current-center one-center scale matrix",
    );
    let shell_scale_group = fixture
        .cache_scan
        .unchanged_square_prefix_base_groups
        .iter()
        .find(|group| group.square_dimension == 2 && group.max_abs < 0.01)
        .expect("water call 2 should preserve the onsite-RI shell-scale matrix");
    let shell_scale_matrix = matrix_from_rows(
        &shell_scale_group.square_prefix,
        "onsite-RI shell-scale matrix",
    );

    let atom_snapshots = fixture
        .cache_scan
        .atom_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve atom-helper callsite snapshots");
    let atom_before = atom_snapshots
        .iter()
        .find(|snapshot| is_before_atom_hadamard_snapshot(snapshot))
        .expect("cluster1 atom helper before snapshot missing");
    let atom_after = atom_snapshots
        .iter()
        .find(|snapshot| snapshot.phase.as_deref() == Some("after"))
        .expect("cluster1 atom helper after snapshot missing");
    let onsite_snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");
    let fx_before = onsite_snapshots
        .iter()
        .find(|snapshot| {
            snapshot.cluster == "cluster1"
                && snapshot.helper == "onsite_fx"
                && is_before_onsite_hadamard_snapshot(snapshot)
        })
        .expect("cluster1 onsite-FX before snapshot missing");
    let ri_after = onsite_snapshots
        .iter()
        .find(|snapshot| {
            snapshot.cluster == "cluster1"
                && snapshot.helper == "onsite_ri"
                && snapshot.phase.as_deref() == Some("after")
        })
        .expect("cluster1 onsite-RI after snapshot missing");

    assert_matrix_close(
        logical_matrix_from_fortran_callsite_descriptor_prefix(
            &atom_after.target_stack_descriptor,
            fixture.nao,
            fixture.nao,
            "cluster1 atom target after",
        )
        .view(),
        logical_matrix_from_fortran_callsite_descriptor_prefix(
            &fx_before.target_stack_descriptor,
            fixture.nao,
            fixture.nao,
            "cluster1 onsite-FX target before",
        )
        .view(),
        0.0,
        "cluster1 atom BO after target feeds onsite-FX before target",
    );

    let mut actual = logical_matrix_from_fortran_callsite_descriptor_prefix(
        &atom_before.target_stack_descriptor,
        fixture.nao,
        fixture.nao,
        "cluster1 local correction target before atom BO",
    );
    let expected = logical_matrix_from_fortran_callsite_descriptor_prefix(
        &ri_after.target_stack_descriptor,
        fixture.nao,
        fixture.nao,
        "cluster1 local correction target after onsite-RI",
    );

    gxtb_kfock_cluster1_bo_then_onsite_from_density_overlap(
        &mut actual,
        density.view(),
        overlap.view(),
        &structure,
        onecenter_scale_matrix.view(),
        shell_scale_matrix.view(),
        &basis,
        0,
    )
    .expect("apply cluster-1 BO then onsite exchange correction from density/overlap");

    assert_matrix_close(
        actual.view(),
        expected.view(),
        1.0e-13,
        "cluster1 BO then onsite exchange correction from density/overlap and scale matrices",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn bocorr_kmatrix_water_fixture_pins_live_finite_bo_source_boundary() {
    let fixture: GxtbMfxGetBocorrKmatrixFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_bocorr_kmatrix.json"));
    let structure = binary_water_structure();

    assert_eq!(fixture.schema_version, 1);
    assert_eq!(fixture.name, "water mfx get_bocorr_kmatrix call 1");
    assert_eq!(fixture.method, "g-xTB");
    assert_eq!(fixture.nat, structure.natoms);
    assert_eq!(
        fixture.source.raw_dump,
        "tmp/gxtb_h0_dump/lldb/water_mfx_get_bocorr_kmatrix.json"
    );
    assert_eq!(fixture.source.probe, "mfx-get-bocorr-kmatrix");
    assert_eq!(fixture.source.call_index, 1);
    assert_eq!(
        fixture.source.symbol,
        "___tblite_exchange_fock_MOD_get_bocorr_kmatrix"
    );
    assert!(
        fixture
            .source
            .binary
            .ends_with("ref/xtb-gxtb/gxtb_arm64_parity_test/bin/xtb"),
        "fixture should identify the ARM64 parity-test binary"
    );
    assert!(
        fixture.source.note.contains("source-boundary finite BO"),
        "fixture note should identify the source-boundary BO capture"
    );
    assert!(
        fixture
            .source
            .note
            .contains("not the BO reference-distance descriptor"),
        "fixture note should identify the adjacent charge-exchange scale descriptor"
    );
    assert_eq!(fixture.branch, "finite");
    assert_eq!(fixture.object_scan.mfx_reference_descriptor_offset, "0x2d8");
    assert_eq!(
        fixture.object_scan.bocorr_reference_descriptor_offset,
        "0x2d8"
    );
    assert_eq!(
        fixture.object_scan.charge_exchange_scale_descriptor_offset,
        "0x330"
    );
    assert_eq!(fixture.object_scan.strength_descriptor_offset, "0x388");
    assert_eq!(fixture.object_scan.width_descriptor_offset, "0x3e8");
    assert_eq!(fixture.object_scan.steepness_scalar_offset, "0x3e0");
    assert_close(
        fixture.object_scan.steepness,
        MCTC_BOHR_PER_ANGSTROM,
        1.0e-15,
        "live get_bocorr_kmatrix steepness scalar",
    );

    let strength = matrix_from_rows(
        &fixture.strength_species_matrix,
        "live BO strength species matrix",
    );
    let radius = matrix_from_rows(
        &fixture.width_species_matrix,
        "live BO radius species matrix",
    );
    let mfx_reference = matrix_from_rows(
        &fixture.mfx_reference_species_matrix,
        "live MFX reference species matrix",
    );
    let bocorr_reference = matrix_from_rows(
        &fixture.bocorr_reference_species_matrix,
        "live BO reference species matrix",
    );
    let result = matrix_from_rows(&fixture.result_delta, "live BO K-matrix delta");

    let atom_parameters = gxtb_mfx_atom_parameters_from_tables(&structure)
        .expect("build atom-ordered BO pair parameters");
    let pair_strength = gxtb_bocorr_pair_strength_from_atom_parameters(&atom_parameters)
        .expect("build table-backed BO pair strength");
    let pair_radius = gxtb_bocorr_pair_radius_from_atom_parameters(&atom_parameters)
        .expect("build table-backed BO pair radius");
    let current_damped = gxtb_bocorr_damping_matrix_from_tables(&structure)
        .expect("build current table-backed finite BO damping matrix");
    let current_mfx_reference =
        gxtb_mfx_reference_distances_from_tables(&structure).expect("build table-backed MFX R0");

    assert_close(
        strength[[0, 1]],
        pair_strength[[0, 1]],
        1.0e-18,
        "live BO O-H strength matches table-backed pa_fock_cscale average",
    );
    assert_close(
        strength[[1, 1]],
        pair_strength[[1, 2]],
        1.0e-18,
        "live BO H-H strength matches table-backed pa_fock_cscale average",
    );
    assert_close(
        radius[[0, 1]],
        pair_radius[[0, 1]],
        1.0e-15,
        "live BO O-H radius matches table-backed pa_fock_crad average",
    );
    assert_close(
        radius[[1, 1]],
        pair_radius[[1, 2]],
        1.0e-13,
        "live BO H-H radius matches table-backed pa_fock_crad average",
    );
    assert_close(
        mfx_reference[[0, 1]],
        current_mfx_reference[[0, 1]],
        1.0e-14,
        "live object MFX reference candidate matches table-backed R0",
    );
    assert_close(
        bocorr_reference[[0, 1]],
        current_mfx_reference[[0, 1]],
        1.0e-14,
        "live ARM64 BO reference descriptor is the D3 R0 descriptor at +0x2d8",
    );
    assert!(
        fixture
            .charge_exchange_scale_raw_prefix
            .iter()
            .any(|value| value.abs() > 1.0e100),
        "adjacent charge-exchange scale descriptor preserves the saturated-value provenance"
    );
    assert_close(
        fixture.charge_exchange_scale_raw_prefix[0],
        gxtb_xtb_param_data::FOCK_CHARGE_EXCHANGE_SCALE[0],
        1.0e-15,
        "adjacent charge-exchange scale descriptor first shell scale",
    );
    assert_close(
        fixture.charge_exchange_scale_raw_prefix[1],
        gxtb_xtb_param_data::FOCK_CHARGE_EXCHANGE_SCALE[1],
        1.0e-15,
        "adjacent charge-exchange scale descriptor second shell scale",
    );

    assert_close(
        result[[0, 1]],
        -1.381_394_568_187_494_8e-2,
        1.0e-16,
        "live get_bocorr_kmatrix O-H result",
    );
    assert_close(
        result[[1, 2]],
        pair_strength[[1, 2]],
        1.0e-15,
        "live get_bocorr_kmatrix H-H saturates to raw BO pair strength",
    );
    assert_close(
        result[[0, 1]] - current_damped[[0, 1]],
        0.0,
        1.0e-16,
        "live source-boundary BO result matches table-backed crad/R0 damping",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn bocorr_damping_from_tables_matches_live_finite_source_boundary_for_binary_water() {
    let fixture: GxtbMfxGetBocorrKmatrixFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_bocorr_kmatrix.json"));
    let structure = binary_water_structure();

    let damping = gxtb_bocorr_damping_matrix_from_tables(&structure)
        .expect("build table-backed finite BO damping matrix");
    let expected = matrix_from_rows(&fixture.result_delta, "live BO K-matrix delta");

    assert_matrix_close(
        damping.view(),
        expected.view(),
        1.0e-16,
        "table-backed finite BO damping should match live get_bocorr_kmatrix",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_atom_hadamard_scale_x6_matches_bo_producer_descriptor() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let contract = gxtb_get_kfock_atom_bond_order_scale_descriptor_contract();

    let atom_snapshots = fixture
        .cache_scan
        .atom_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve atom-helper callsite snapshots");
    let atom = atom_snapshots
        .iter()
        .find(|snapshot| is_before_atom_hadamard_snapshot(snapshot))
        .expect("cluster1 atom helper before snapshot missing");

    let producer_snapshots = fixture
        .cache_scan
        .bo_scale_producer_snapshots
        .as_deref()
        .expect("curated fixture should preserve atom BO-scale producer snapshots");
    assert_eq!(
        producer_snapshots.len(),
        2,
        "water call 2 should capture the atom x6 producer store and post-store snapshots"
    );
    let producer = producer_snapshots
        .iter()
        .find(|snapshot| snapshot.snapshot_address_hex == contract.frame_store_address_hex)
        .expect("cluster1 atom x6 producer store snapshot missing");
    let producer_after = producer_snapshots
        .iter()
        .find(|snapshot| snapshot.snapshot_address_hex == contract.post_store_address_hex)
        .expect("cluster1 atom x6 producer post-store snapshot missing");

    for snapshot in [producer, producer_after] {
        assert_eq!(snapshot.cluster, "cluster1", "producer cluster");
        assert_eq!(snapshot.label, contract.label, "producer label");
        assert_eq!(
            snapshot.object_slot, "AtomBondOrderCorrectionScaleDescriptor",
            "producer candidate object slot label"
        );
        let producer_x0_hex = snapshot
            .register_addresses_hex
            .get("x0")
            .map(String::as_str)
            .expect("producer x0 descriptor pointer");
        let producer_x28_hex = snapshot
            .register_addresses_hex
            .get("x28")
            .map(String::as_str)
            .expect("producer x28 object base pointer");
        assert_eq!(
            producer_x0_hex, "0x101fed770",
            "producer x0 descriptor pointer"
        );
        assert_eq!(
            producer_x28_hex, "0x101fed460",
            "producer x28 object base pointer"
        );
        let producer_x0 = u64::from_str_radix(producer_x0_hex.trim_start_matches("0x"), 16)
            .expect("parse producer x0 address");
        let producer_x28 = u64::from_str_radix(producer_x28_hex.trim_start_matches("0x"), 16)
            .expect("parse producer x28 address");
        assert_eq!(
            producer_x0 - producer_x28,
            contract.descriptor_offset as u64,
            "ARM64 producer materializes x0 = x28 + 0x310"
        );
        assert_eq!(
            snapshot.callsite_snapshot_address_hex.as_deref(),
            Some(contract.callsite_address_hex),
            "same-run atom helper snapshot address"
        );
        assert_eq!(
            snapshot.callsite_address_hex.as_deref(),
            Some(contract.callsite_address_hex),
            "same-run atom helper callsite address"
        );
        assert_eq!(
            snapshot.callsite_scale_register.as_deref(),
            Some(contract.callsite_scale_register),
            "same-run atom helper scale register"
        );
        assert_eq!(
            snapshot.callsite_scale_address_hex.as_deref(),
            Some("0x101fed770"),
            "same-run atom helper x6 descriptor pointer"
        );

        let producer_x0 = snapshot
            .register_descriptors
            .get("x0")
            .expect("producer x0 descriptor");
        let callsite_x6 = snapshot
            .callsite_scale_descriptor
            .as_ref()
            .expect("same-run atom callsite x6 descriptor");
        assert_eq!(
            producer_x0.header_words_hex, callsite_x6.header_words_hex,
            "producer x0 descriptor header matches same-run atom callsite x6"
        );
        assert_gxtb_mfx_kfock_descriptor_layout(
            producer_x0
                .layout
                .as_ref()
                .expect("producer x0 BO scale layout"),
            "0x101feda80",
            -4,
            8,
            3_307_124_817_920,
            2,
            3,
            &[[8, 1, 1], [3, 3, 1]],
            &[3, 4_328_458_576],
            "producer x0 BO scale layout",
        );
        let producer_scale = matrix_from_callsite_descriptor_prefix(
            producer_x0,
            structure.natoms,
            structure.natoms,
            "producer x0 BO scale",
        );
        let same_run_callsite_scale = matrix_from_callsite_descriptor_prefix(
            callsite_x6,
            structure.natoms,
            structure.natoms,
            "same-run atom callsite x6 BO scale",
        );
        let atom_scale = matrix_from_callsite_descriptor_prefix(
            &atom.scale_descriptor,
            structure.natoms,
            structure.natoms,
            "atom callsite x6 BO scale",
        );
        assert_matrix_close(
            producer_scale.view(),
            same_run_callsite_scale.view(),
            0.0,
            "producer x0 BO scale equals same-run atom callsite x6 scale",
        );
        assert_matrix_close(
            producer_scale.view(),
            atom_scale.view(),
            0.0,
            "producer x0 BO scale equals curated atom callsite x6 scale",
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_onsite_fx_x6_matches_current_source_candidate_prefix() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let candidate = matrix_from_rows(
        &fixture.current_source_candidate_base_prefix,
        "current x6 candidate",
    );
    let nao = fixture.nao;

    let snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");
    let onsite_fx_snapshots = snapshots
        .iter()
        .filter(|snapshot| {
            snapshot.helper == "onsite_fx" && is_before_onsite_hadamard_snapshot(snapshot)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        onsite_fx_snapshots.len(),
        3,
        "water call 2 should capture onsite-FX x6 for all three clusters"
    );

    for snapshot in onsite_fx_snapshots {
        assert_eq!(
            snapshot.secondary_register, "x6",
            "{} onsite-FX secondary operand register",
            snapshot.cluster
        );
        assert_eq!(
            callsite_descriptor_base_hex(
                &snapshot.secondary_descriptor,
                &format!("{} onsite-FX secondary x6", snapshot.cluster),
            ),
            callsite_descriptor_base_hex(
                &snapshot.scale_descriptor,
                &format!("{} onsite-FX scale x6", snapshot.cluster),
            ),
            "{} onsite-FX keeps x6 secondary alias tied to the legacy scale descriptor",
            snapshot.cluster
        );
        let actual = matrix_from_callsite_descriptor_prefix(
            &snapshot.secondary_descriptor,
            nao,
            nao,
            &format!("{} onsite-FX secondary x6", snapshot.cluster),
        );
        assert_matrix_close(
            actual.view(),
            candidate.view(),
            0.0,
            &format!(
                "{} onsite-FX x6 current-source candidate prefix",
                snapshot.cluster
            ),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_onsite_ri_x6_matches_square_prefix_candidate() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let candidate_group = fixture
        .cache_scan
        .unchanged_square_prefix_base_groups
        .iter()
        .find(|group| group.square_dimension == 2 && group.max_abs < 0.01)
        .expect("water call 2 should preserve the small onsite-RI x6 square-prefix group");
    let candidate = matrix_from_rows(
        &candidate_group.square_prefix,
        "onsite-RI x6 square-prefix candidate",
    );

    let snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");
    let onsite_ri_snapshots = snapshots
        .iter()
        .filter(|snapshot| {
            snapshot.helper == "onsite_ri" && is_before_onsite_hadamard_snapshot(snapshot)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        onsite_ri_snapshots.len(),
        3,
        "water call 2 should capture onsite-RI x6 for all three clusters"
    );

    for snapshot in onsite_ri_snapshots {
        assert_eq!(
            snapshot.secondary_register, "x6",
            "{} onsite-RI secondary operand register",
            snapshot.cluster
        );
        assert_eq!(
            callsite_descriptor_base_hex(
                &snapshot.secondary_descriptor,
                &format!("{} onsite-RI secondary x6", snapshot.cluster),
            ),
            callsite_descriptor_base_hex(
                &snapshot.scale_descriptor,
                &format!("{} onsite-RI scale x6", snapshot.cluster),
            ),
            "{} onsite-RI keeps x6 secondary alias tied to the legacy scale descriptor",
            snapshot.cluster
        );
        assert!(
            snapshot.secondary_descriptor.extent_candidates.contains(&2),
            "{} onsite-RI x6 descriptor should expose the 2x2 candidate extents",
            snapshot.cluster
        );
        let actual = matrix_from_callsite_descriptor_prefix(
            &snapshot.secondary_descriptor,
            candidate_group.square_dimension,
            candidate_group.square_dimension,
            &format!("{} onsite-RI secondary x6", snapshot.cluster),
        );
        assert_matrix_close(
            actual.view(),
            candidate.view(),
            0.0,
            &format!("{} onsite-RI x6 square-prefix candidate", snapshot.cluster),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_atom_hadamard_after_callsite_target_delta_matches_capture() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;

    let snapshots = fixture
        .cache_scan
        .atom_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve atom-helper callsite snapshots");
    assert_eq!(
        snapshots.len(),
        2,
        "water call 2 should capture cluster1 atom_hadamard_add before and after snapshots"
    );

    let before = snapshots
        .iter()
        .find(|snapshot| is_before_atom_hadamard_snapshot(snapshot))
        .expect("cluster1 atom helper before snapshot missing");
    let after = snapshots
        .iter()
        .find(|snapshot| snapshot.phase.as_deref() == Some("after"))
        .expect("cluster1 atom helper after snapshot missing");
    assert_eq!(before.cluster, "cluster1", "atom helper before cluster");
    assert_eq!(after.cluster, "cluster1", "atom helper after cluster");
    assert_eq!(
        before.callsite_address_hex.as_deref(),
        Some("0x1000cb8d8"),
        "atom helper before original callsite address"
    );
    assert_eq!(
        after.callsite_address_hex.as_deref(),
        Some("0x1000cb8d8"),
        "atom helper after original callsite address"
    );
    assert_eq!(
        before.snapshot_address_hex, "0x1000cb8d8",
        "atom helper before snapshot address"
    );
    assert_eq!(
        after.snapshot_address_hex, "0x1000cb8dc",
        "atom helper after snapshot address"
    );
    assert_eq!(before.source_register, "x7", "atom helper source register");
    assert_eq!(before.scale_register, "x6", "atom helper scale register");
    assert_eq!(
        before.source_descriptor.name, "x7",
        "atom helper source descriptor"
    );
    assert_eq!(
        before.scale_descriptor.name, "x6",
        "atom helper scale descriptor"
    );
    assert!(
        before.source_descriptor.extent_candidates.contains(&nao),
        "atom helper source descriptor should expose AO-shaped extents"
    );
    assert!(
        before.scale_descriptor.extent_candidates.contains(&3),
        "atom helper scale descriptor should expose atom-pair extents"
    );
    assert_eq!(
        callsite_descriptor_base_hex(
            &before.target_stack_descriptor,
            "cluster1 atom target before",
        ),
        callsite_descriptor_base_hex(&after.target_stack_descriptor, "cluster1 atom target after"),
        "cluster1 atom helper target backing base"
    );

    let before_target = matrix_from_callsite_descriptor_prefix(
        &before.target_stack_descriptor,
        nao,
        nao,
        "cluster1 atom target before",
    );
    let after_target = matrix_from_callsite_descriptor_prefix(
        &after.target_stack_descriptor,
        nao,
        nao,
        "cluster1 atom target after",
    );
    let delta = after_target - before_target;
    let expected_entries = [
        ((0usize, 4usize), 4.077_280_855_106_653e-2),
        ((0, 5), 4.077_280_855_106_66e-2),
        ((2, 4), 2.1385803051244615e-2),
        ((2, 5), 2.138_580_305_124_463e-2),
        ((3, 4), 4.143_706_162_637_413e-2),
        ((3, 5), -4.143_706_162_637_417e-2),
        ((4, 0), 2.8969110596500203e-2),
        ((4, 2), 1.5293766184986526e-2),
        ((4, 3), 3.2293403093153185e-2),
        ((4, 5), 4.766_490_325_942_115e-3),
        ((5, 0), 2.896_911_059_650_026e-2),
        ((5, 2), 1.5293766184986537e-2),
        ((5, 3), -3.2293403093153206e-2),
        ((5, 4), 4.7664903259421335e-3),
    ];

    for row in 0..nao {
        for col in 0..nao {
            let expected_value = expected_entries
                .iter()
                .find_map(|&((expected_row, expected_col), value)| {
                    (expected_row == row && expected_col == col).then_some(value)
                })
                .unwrap_or(0.0);
            assert_close(
                delta[[row, col]],
                expected_value,
                1.0e-14,
                &format!("cluster1 atom helper target delta({row},{col})"),
            );
        }
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_post3_loop_snapshots_pin_prefinal_cache_owner() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));

    let snapshots = fixture
        .cache_scan
        .post_cluster3_loop_snapshots
        .as_deref()
        .expect("curated fixture should preserve post-cluster3 loop snapshots");
    assert_eq!(
        snapshots.len(),
        26,
        "water call 2 should capture the post-cluster3 loop entry, six loop bodies, and exit"
    );
    let expected_address_counts = [
        ("0x1000cbfa8", 1usize),
        ("0x1000cc020", 6),
        ("0x1000cc0ac", 6),
        ("0x1000cc0b0", 6),
        ("0x1000cc0e8", 6),
        ("0x1000cc108", 1),
    ];
    for (address, expected_count) in expected_address_counts {
        let actual_count = snapshots
            .iter()
            .filter(|snapshot| snapshot.snapshot_address_hex == address)
            .count();
        assert_eq!(
            actual_count, expected_count,
            "post-cluster3 loop snapshot count for {address}"
        );
    }
    for (expected_index, snapshot) in snapshots.iter().enumerate() {
        assert_eq!(
            snapshot.snapshot_index, expected_index,
            "post-cluster3 loop snapshot index"
        );
        assert_eq!(
            snapshot.cache_descriptor_name, "cache_plus_0x368",
            "post-cluster3 loop cache descriptor"
        );
        assert_eq!(
            snapshot.section, "cache_scan_descriptor_deltas_from_entry",
            "post-cluster3 loop source section"
        );
    }

    assert_eq!(
        snapshots[0].snapshot_address_hex, "0x1000cbfa8",
        "first post-cluster3 snapshot address"
    );
    assert_eq!(
        snapshots[3].snapshot_address_hex, "0x1000cc0b0",
        "first after-DAXPY snapshot address"
    );
    assert_eq!(
        snapshots[5].snapshot_address_hex, "0x1000cc020",
        "second loop-head snapshot address"
    );
    assert_eq!(
        snapshots[25].snapshot_address_hex, "0x1000cc108",
        "post-cluster3 exit snapshot address"
    );

    let first = matrix_from_rows(
        &snapshots[0].ao_fock_cache_delta,
        "post-cluster3 loop first cache delta",
    );
    let after_first_daxpy = matrix_from_rows(
        &snapshots[3].ao_fock_cache_delta,
        "post-cluster3 loop first after-DAXPY cache delta",
    );
    let after_first_scatter = matrix_from_rows(
        &snapshots[5].ao_fock_cache_delta,
        "post-cluster3 loop second-head cache delta",
    );
    let exit = matrix_from_rows(
        &snapshots[25].ao_fock_cache_delta,
        "post-cluster3 loop exit cache delta",
    );
    let before_final_sym = matrix_from_rows(
        &fixture.ao_fock_cache_before_final_symmetrization,
        "AO Fock cache before final symmetrization",
    );

    assert_close(
        first[[0, 0]],
        1.8169307541999444,
        1.0e-15,
        "post-cluster3 loop entry cache(0,0)",
    );
    assert_close(
        after_first_daxpy[[0, 0]] - first[[0, 0]],
        6.467_489_837_879_02e-2,
        1.0e-15,
        "post-cluster3 first line-3283 DAXPY cache(0,0) contribution",
    );
    assert_close(
        after_first_scatter[[0, 0]] - after_first_daxpy[[0, 0]],
        3.616_587_702_762_227e-2,
        1.0e-15,
        "post-cluster3 first line-3297 scalar scatter cache(0,0) contribution",
    );
    assert_matrix_close(
        exit.view(),
        before_final_sym.view(),
        0.0,
        "post-cluster3 exit equals pre-final-symmetrization cache",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_post3_loop_operand_snapshots_replay_binary_updates() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;

    let daxpy_snapshots = fixture
        .cache_scan
        .post_cluster3_daxpy_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve post-cluster3 DAXPY operands");
    assert_eq!(
        daxpy_snapshots.len(),
        nao,
        "water call 2 should capture one line-3283 DAXPY operand record per AO"
    );
    let expected_daxpy_scales = [
        6.467_489_837_879_01e-2,
        3.8879776057075065e-2,
        3.8879776057075065e-2,
        3.8879776057075065e-2,
        0.0,
        0.0,
    ];
    for (slot, snapshot) in daxpy_snapshots.iter().enumerate() {
        assert_eq!(
            snapshot.before_snapshot_index,
            2 + 4 * slot,
            "line-3283 DAXPY before snapshot index"
        );
        assert_eq!(
            snapshot.after_snapshot_index,
            snapshot.before_snapshot_index + 1,
            "line-3283 DAXPY after snapshot index"
        );
        assert_eq!(
            snapshot.callsite_address_hex, "0x1000cc0ac",
            "line-3283 DAXPY callsite address"
        );
        assert_eq!(
            snapshot.after_snapshot_address_hex, "0x1000cc0b0",
            "line-3283 DAXPY after-call address"
        );
        assert_eq!(snapshot.source_register, "x0", "line-3283 source register");
        assert_eq!(snapshot.target_register, "x1", "line-3283 target register");
        assert_eq!(
            snapshot.scale_descriptor_register, "x2",
            "line-3283 scale descriptor register"
        );
        assert!(
            snapshot.source_base_address_hex.starts_with("0x"),
            "line-3283 source base address should remain raw runtime evidence"
        );
        assert!(
            snapshot.target_base_address_hex.starts_with("0x"),
            "line-3283 target base address should remain raw runtime evidence"
        );
        assert_eq!(
            snapshot.target_value_offset,
            slot * nao,
            "line-3283 target slice offset"
        );
        assert_close(
            snapshot.scale,
            expected_daxpy_scales[slot],
            1.0e-16,
            &format!("line-3283 DAXPY scale {slot}"),
        );
        assert_eq!(
            snapshot.source_vector.len(),
            nao,
            "line-3283 DAXPY source vector length"
        );
        assert_eq!(
            snapshot.target_before_vector.len(),
            nao,
            "line-3283 DAXPY target-before vector length"
        );
        assert_eq!(
            snapshot.target_after_vector.len(),
            nao,
            "line-3283 DAXPY target-after vector length"
        );
        assert_eq!(
            snapshot.target_delta_vector.len(),
            nao,
            "line-3283 DAXPY target-delta vector length"
        );
        for index in 0..nao {
            assert_close(
                snapshot.target_delta_vector[index],
                snapshot.target_after_vector[index] - snapshot.target_before_vector[index],
                1.0e-14,
                &format!("line-3283 DAXPY recorded delta {slot}:{index}"),
            );
            assert_close(
                snapshot.target_delta_vector[index],
                snapshot.scale * snapshot.source_vector[index],
                1.0e-14,
                &format!("line-3283 DAXPY replayed delta {slot}:{index}"),
            );
        }
    }

    let scatter_snapshots = fixture
        .cache_scan
        .post_cluster3_scatter_snapshots
        .as_deref()
        .expect("curated fixture should preserve post-cluster3 scatter operands");
    assert_eq!(
        scatter_snapshots.len(),
        nao,
        "water call 2 should capture one line-3297 scatter record per AO"
    );
    for (slot, snapshot) in scatter_snapshots.iter().enumerate() {
        assert_eq!(
            snapshot.before_snapshot_index,
            4 + 4 * slot,
            "line-3297 scatter before snapshot index"
        );
        assert_eq!(
            snapshot.after_snapshot_index,
            if slot + 1 == nao {
                25
            } else {
                snapshot.before_snapshot_index + 1
            },
            "line-3297 scatter after snapshot index"
        );
        assert_eq!(
            snapshot.callsite_address_hex, "0x1000cc0e8",
            "line-3297 scatter callsite address"
        );
        assert_eq!(
            snapshot.after_snapshot_address_hex,
            if slot + 1 == nao {
                "0x1000cc108"
            } else {
                "0x1000cc020"
            },
            "line-3297 scatter after-store address"
        );
        assert_eq!(
            snapshot.source_register, "x0",
            "line-3297 scatter source register"
        );
        assert_eq!(
            snapshot.target_index_register, "x2",
            "line-3297 scatter target-index register"
        );
        assert!(
            snapshot.source_base_address_hex.starts_with("0x"),
            "line-3297 source base address should remain raw runtime evidence"
        );
        assert_eq!(
            snapshot.source_value_offset,
            slot + 1,
            "line-3297 scatter source vector offset"
        );
        assert_eq!(
            snapshot.target_value_offset,
            slot * (nao + 1),
            "line-3297 scatter diagonal target offset"
        );
        assert_close(
            snapshot.target_delta,
            snapshot.target_after - snapshot.target_before,
            1.0e-14,
            &format!("line-3297 scatter recorded delta {slot}"),
        );
        assert_close(
            snapshot.target_delta,
            0.25 * snapshot.source_value,
            1.0e-14,
            &format!("line-3297 scatter replayed delta {slot}"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_post3_loop_operands_pin_overlap_sources_and_unmapped_late_scales() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");

    let daxpy_snapshots = fixture
        .cache_scan
        .post_cluster3_daxpy_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve post-cluster3 DAXPY operands");
    assert_eq!(
        daxpy_snapshots.len(),
        nao,
        "water call 2 should capture one line-3283 DAXPY operand record per AO"
    );
    for (slot, snapshot) in daxpy_snapshots.iter().enumerate() {
        for index in 0..nao {
            assert_close(
                snapshot.source_vector[index],
                overlap[[slot, index]],
                0.0,
                &format!("line-3283 DAXPY overlap source vector slot {slot} index {index}"),
            );
        }
    }

    let expected_onsite_fx_density_overlap_diagonal = [
        1.293_497_967_575_802e-1,
        7.775_955_211_415_013e-2,
        7.775_955_211_415_013e-2,
        7.775_955_211_415_013e-2,
        0.0,
        0.0,
    ];
    for (slot, snapshot) in daxpy_snapshots.iter().enumerate() {
        assert_close(
            2.0 * snapshot.scale,
            expected_onsite_fx_density_overlap_diagonal[slot],
            1.0e-16,
            &format!("line-3283 binary iStack_580 scale source slot {slot}"),
        );
    }

    let expected_onsite_fx_product_row_sum = [
        1.4466350811048945e-1,
        9.636_697_856_170_676e-2,
        9.636_697_856_170_676e-2,
        9.636_697_856_170_676e-2,
        0.0,
        0.0,
    ];
    let scatter_snapshots = fixture
        .cache_scan
        .post_cluster3_scatter_snapshots
        .as_deref()
        .expect("curated fixture should preserve post-cluster3 scatter operands");
    assert_eq!(
        scatter_snapshots.len(),
        nao,
        "water call 2 should capture one line-3297 scatter record per AO"
    );
    for (slot, snapshot) in scatter_snapshots.iter().enumerate() {
        assert_close(
            snapshot.source_value,
            expected_onsite_fx_product_row_sum[slot],
            1.0e-16,
            &format!("line-3297 binary iStack_5e0 source slot {slot}"),
        );
    }

    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let density_overlap_scratch = Array2::<Real>::zeros((nao, nao));
    let stage = gxtb_kfock_stage_density_overlap_s(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        1,
        &basis,
        tensor.view(),
    )
    .unwrap();
    for (slot, snapshot) in scatter_snapshots.iter().enumerate() {
        assert!(
            (0.5 * stage.onsite_fx_vectors.onsite_fx_density_overlap_diagonal[slot] - daxpy_snapshots[slot].scale).abs()
                > 1.0e-1,
            "line-3283 scale slot {slot} must not be relabeled as the current overlap-source recovered iStack_580 vector"
        );
        assert!(
            (stage.onsite_fx_vectors.onsite_fx_product_row_sum[slot] - snapshot.source_value).abs() > 1.0,
            "line-3297 scatter slot {slot} must not be relabeled as the current overlap-source recovered iStack_5e0 vector"
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_source_setup_callsite_outputs_pin_late_scale_producers() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;

    let source_setup = fixture
        .cache_scan
        .source_setup_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve source-setup onsite_fx_symv producers");
    assert_eq!(
        source_setup.len(),
        2,
        "water call 2 should capture line-1582 and line-2505 source-setup producers"
    );

    let line_1582 = source_setup
        .iter()
        .find(|snapshot| snapshot.source_line == 1582)
        .expect("line-1582 iStack_860 -> iStack_580 producer");
    assert_eq!(line_1582.before_snapshot_index, 0);
    assert_eq!(line_1582.after_snapshot_index, 1);
    assert_eq!(line_1582.kind, "onsite_fx_symv");
    assert_eq!(line_1582.callsite_address_hex, "0x1000cb4dc");
    assert_eq!(line_1582.after_snapshot_address_hex, "0x1000cb4e0");
    assert_eq!(line_1582.source_stack_name, "iStack_860");
    assert_eq!(line_1582.target_stack_name, "iStack_580");
    assert_eq!(line_1582.source_register, "x7");
    assert_eq!(line_1582.source_vector.len(), nao);
    assert_eq!(line_1582.target_stack_slot, "sp_plus_0x0");
    assert!(line_1582.target_base_address_hex.starts_with("0x"));
    assert_eq!(line_1582.target_value_count, nao);
    assert_eq!(
        line_1582.producer_kind.as_deref(),
        Some("raw_matrix_diagonal_copy")
    );
    assert_eq!(
        line_1582.producer_source_frame_slot.as_deref(),
        Some("fp_plus_0x360")
    );
    assert_eq!(
        line_1582.producer_source_stack_slot.as_deref(),
        Some("sp_plus_0x370")
    );
    assert!(line_1582
        .producer_source_base_address_hex
        .as_deref()
        .is_some_and(|address| address.starts_with("0x")));
    assert_eq!(
        line_1582.producer_target_frame_slot.as_deref(),
        Some("fp_plus_0x2e0")
    );
    assert_eq!(
        line_1582.producer_target_stack_slot.as_deref(),
        Some("sp_plus_0x2f0")
    );
    assert_eq!(
        line_1582.producer_target_base_address_hex.as_deref(),
        Some(line_1582.source_base_address_hex.as_str())
    );
    assert_eq!(
        line_1582.producer_source_offset,
        Some(-((nao + 1) as isize))
    );
    assert_eq!(line_1582.producer_source_stride, Some(nao));
    assert_eq!(line_1582.producer_target_offset, Some(-1));

    let line_2505 = source_setup
        .iter()
        .find(|snapshot| snapshot.source_line == 2505)
        .expect("line-2505 iStack_8c0 -> iStack_5e0 producer");
    assert_eq!(line_2505.before_snapshot_index, 2);
    assert_eq!(line_2505.after_snapshot_index, 3);
    assert_eq!(line_2505.kind, "onsite_fx_symv");
    assert_eq!(line_2505.callsite_address_hex, "0x1000cb728");
    assert_eq!(line_2505.after_snapshot_address_hex, "0x1000cb72c");
    assert_eq!(line_2505.source_stack_name, "iStack_8c0");
    assert_eq!(line_2505.target_stack_name, "iStack_5e0");
    assert_eq!(line_2505.source_register, "x7");
    assert_eq!(line_2505.source_vector.len(), nao);
    assert_eq!(line_2505.target_stack_slot, "sp_plus_0x0");
    assert!(line_2505.target_base_address_hex.starts_with("0x"));
    assert_eq!(line_2505.target_value_count, nao);
    assert_eq!(
        line_2505.producer_kind.as_deref(),
        Some("raw_matrix_column_sum")
    );
    assert_eq!(
        line_2505.producer_source_frame_slot.as_deref(),
        Some("fp_plus_0xc0")
    );
    assert_eq!(
        line_2505.producer_source_stack_slot.as_deref(),
        Some("sp_plus_0xd0")
    );
    assert!(line_2505
        .producer_source_base_address_hex
        .as_deref()
        .is_some_and(|address| address.starts_with("0x")));
    assert_eq!(
        line_2505.producer_target_frame_slot.as_deref(),
        Some("fp_plus_0x320")
    );
    assert_eq!(
        line_2505.producer_target_stack_slot.as_deref(),
        Some("sp_plus_0x330")
    );
    assert_eq!(
        line_2505.producer_target_base_address_hex.as_deref(),
        Some(line_2505.source_base_address_hex.as_str())
    );

    let line_1582_matrix = line_1582
        .producer_matrix
        .as_ref()
        .expect("line-1582 record should preserve its raw producer matrix");
    let line_1582_from_producer = line_1582
        .source_vector_from_producer
        .as_ref()
        .expect("line-1582 record should preserve producer-selected source");
    let line_1582_offsets = line_1582
        .producer_selected_offsets
        .as_ref()
        .expect("line-1582 record should preserve producer-selected offsets");
    assert_eq!(line_1582_matrix.len(), nao);
    assert_eq!(line_1582_from_producer.len(), nao);
    assert_eq!(line_1582_offsets.len(), nao);
    for row in line_1582_matrix {
        assert_eq!(row.len(), nao);
    }

    let line_2505_matrix = line_2505
        .producer_matrix
        .as_ref()
        .expect("line-2505 record should preserve its raw producer matrix");
    let line_2505_from_producer = line_2505
        .source_vector_from_producer
        .as_ref()
        .expect("line-2505 record should preserve producer-selected source");
    assert_eq!(line_2505_matrix.len(), nao);
    assert_eq!(line_2505_from_producer.len(), nao);
    for row in line_2505_matrix {
        assert_eq!(row.len(), nao);
    }

    let daxpy_snapshots = fixture
        .cache_scan
        .post_cluster3_daxpy_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve post-cluster3 DAXPY operands");
    let scatter_snapshots = fixture
        .cache_scan
        .post_cluster3_scatter_snapshots
        .as_deref()
        .expect("curated fixture should preserve post-cluster3 scatter operands");
    assert_eq!(daxpy_snapshots.len(), nao);
    assert_eq!(scatter_snapshots.len(), nao);

    for slot in 0..nao {
        assert_eq!(
            line_1582_offsets[slot],
            slot * (nao + 1),
            "line-1582 raw source matrix diagonal offset {slot}"
        );
        assert_close(
            line_1582_matrix[slot][slot],
            line_1582.source_vector[slot],
            0.0,
            &format!("line-1582 iStack_860 source diagonal producer slot {slot}"),
        );
        assert_close(
            line_1582_from_producer[slot],
            line_1582.source_vector[slot],
            0.0,
            &format!("line-1582 producer-selected source slot {slot}"),
        );
        assert!(
            line_1582.source_vector[slot].is_finite(),
            "line-1582 iStack_860 source slot {slot} should be finite"
        );
        assert_close(
            line_1582.target_before_vector[slot],
            0.0,
            0.0,
            &format!("line-1582 iStack_580 target before slot {slot}"),
        );
        assert_close(
            line_1582.target_after_vector[slot],
            line_1582.target_delta_vector[slot],
            0.0,
            &format!("line-1582 iStack_580 target delta slot {slot}"),
        );
        assert_close(
            line_1582.target_after_vector[slot],
            2.0 * daxpy_snapshots[slot].scale,
            1.0e-16,
            &format!("line-1582 producer feeds line-3283 iStack_580 slot {slot}"),
        );

        assert!(
            line_2505.source_vector[slot].is_finite(),
            "line-2505 iStack_8c0 source slot {slot} should be finite"
        );
        let column_sum = (0..nao)
            .map(|row| line_2505_matrix[row][slot])
            .sum::<Real>();
        assert_close(
            column_sum,
            line_2505.source_vector[slot],
            1.0e-14,
            &format!("line-2505 iStack_8c0 source column-sum producer slot {slot}"),
        );
        assert_close(
            line_2505_from_producer[slot],
            line_2505.source_vector[slot],
            1.0e-14,
            &format!("line-2505 producer-selected source slot {slot}"),
        );
        assert_close(
            line_2505.target_before_vector[slot],
            0.0,
            0.0,
            &format!("line-2505 iStack_5e0 target before slot {slot}"),
        );
        assert_close(
            line_2505.target_after_vector[slot],
            line_2505.target_delta_vector[slot],
            0.0,
            &format!("line-2505 iStack_5e0 target delta slot {slot}"),
        );
        assert_close(
            line_2505.target_after_vector[slot],
            scatter_snapshots[slot].source_value,
            1.0e-16,
            &format!("line-2505 producer feeds line-3297 iStack_5e0 slot {slot}"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_density_overlap_source_stage_matches_source_setup_producer_matrices() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let source_setup = fixture
        .cache_scan
        .source_setup_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve source-setup onsite_fx_symv producers");
    let line_1582 = source_setup
        .iter()
        .find(|snapshot| snapshot.source_line == 1582)
        .expect("line-1582 iStack_860 producer");
    let line_2505 = source_setup
        .iter()
        .find(|snapshot| snapshot.source_line == 2505)
        .expect("line-2505 iStack_8c0 producer");
    let line_1582_matrix = matrix_from_rows(
        line_1582
            .producer_matrix
            .as_ref()
            .expect("line-1582 producer matrix"),
        "line-1582 source-setup producer matrix",
    );
    let line_2505_matrix = matrix_from_rows(
        line_2505
            .producer_matrix
            .as_ref()
            .expect("line-2505 producer matrix"),
        "line-2505 source-setup producer matrix",
    );

    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let density_overlap_scratch = Array2::<Real>::zeros((nao, nao));
    let stage = gxtb_kfock_stage_density_overlap_s(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        1,
        &basis,
        tensor.view(),
    )
    .unwrap();

    let expected_density_overlap_source = density.dot(&overlap);
    for ((row, col), &value) in stage.density_overlap_workspace.indexed_iter() {
        assert_close(
            value,
            expected_density_overlap_source[[row, col]],
            1.0e-14,
            &format!("density/overlap source-stage var_760 formula ({row},{col})"),
        );
        assert_close(
            value,
            line_1582_matrix[[row, col]],
            1.0e-14,
            &format!("line-1582 producer matrix from density/overlap ({row},{col})"),
        );
        assert_close(
            stage.density_overlap_product[[row, col]],
            line_2505_matrix[[row, col]],
            1.0e-14,
            &format!("line-2505 producer matrix from overlap product ({row},{col})"),
        );
        assert_close(
            stage.density_overlap_product[[row, col]],
            expected_density_overlap_source[[row, col]] * overlap[[row, col]],
            1.0e-14,
            &format!("density/overlap source-stage iStack_920 formula ({row},{col})"),
        );
    }
    for slot in 0..nao {
        assert_close(
            stage.onsite_fx_inputs.density_overlap_diagonal_source[slot],
            line_1582.source_vector[slot],
            1.0e-14,
            &format!("line-1582 source vector from recovered source stage slot {slot}"),
        );
        assert_close(
            stage.onsite_fx_inputs.product_row_sum_source[slot],
            line_2505.source_vector[slot],
            1.0e-14,
            &format!("line-2505 source vector from recovered source stage slot {slot}"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_released_source_stage_matches_current_center_source_setup_outputs() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let source_setup = fixture
        .cache_scan
        .source_setup_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve source-setup onsite_fx_symv producers");
    let line_1582 = source_setup
        .iter()
        .find(|snapshot| snapshot.source_line == 1582)
        .expect("line-1582 iStack_860 -> iStack_580 producer");
    let line_2505 = source_setup
        .iter()
        .find(|snapshot| snapshot.source_line == 2505)
        .expect("line-2505 iStack_8c0 -> iStack_5e0 producer");

    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let onecenter_shell_tensor =
        onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);
    let density_overlap_scratch = Array2::<Real>::zeros((nao, nao));
    let stage = gxtb_kfock_stage_density_overlap_s_onecenter(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        1,
        &basis,
        onecenter_shell_tensor.view(),
    )
    .unwrap();

    for slot in 0..nao {
        assert_close(
            stage.onsite_fx_vectors.onsite_fx_density_overlap_diagonal[slot],
            line_1582.target_after_vector[slot],
            1.0e-14,
            &format!("line-1582 current-center onsite-FX source output iStack_580({slot})"),
        );
        assert_close(
            stage.onsite_fx_vectors.onsite_fx_product_row_sum[slot],
            line_2505.target_after_vector[slot],
            1.0e-14,
            &format!("line-2505 current-center onsite-FX source output iStack_5e0({slot})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_onsite_fx_target_stack_delta_matches_callsite_capture() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;

    let snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");
    let before_snapshots = snapshots
        .iter()
        .filter(|snapshot| is_before_onsite_hadamard_snapshot(snapshot))
        .collect::<Vec<_>>();
    assert_eq!(
        before_snapshots.len(),
        6,
        "water call 2 should capture onsite-FX and onsite-RI callsites for all three clusters"
    );

    let expected = [
        (
            "cluster1",
            [
                ((0usize, 2usize), -4.585_115_774_044_829e-3),
                ((1, 1), 8.741_410_456_411_303e-3),
                ((2, 0), -4.615_031_350_519_834e-3),
                ((2, 2), 7.897_588_012_073_242e-3),
                ((3, 3), 5.9063647942209085e-3),
            ],
        ),
        (
            "cluster2",
            [
                ((0usize, 2usize), -5.562_096_444_671_047e-4),
                ((1, 1), 4.370_705_228_205_645e-3),
                ((2, 0), -5.562_096_444_671_041e-4),
                ((2, 2), 4.268_343_105_958_433e-3),
                ((3, 3), 3.968_205_109_460_642e-3),
            ],
        ),
        (
            "cluster3",
            [
                ((0usize, 2usize), -6.771_412_605_765_005e-3),
                ((1, 1), 8.741_410_456_411_303e-3),
                ((2, 0), -6.771_412_605_765_005e-3),
                ((2, 2), 7.498_669_049_622_209e-3),
                ((3, 3), 4.395_582_400_622_683e-3),
            ],
        ),
    ];

    for (cluster_index, (cluster, expected_entries)) in expected.iter().enumerate() {
        let fx = before_snapshots[2 * cluster_index];
        let ri = before_snapshots[2 * cluster_index + 1];
        assert_eq!(fx.cluster, *cluster, "{cluster} onsite-FX snapshot order");
        assert_eq!(fx.helper, "onsite_fx", "{cluster} first onsite helper");
        assert_eq!(ri.cluster, *cluster, "{cluster} onsite-RI snapshot order");
        assert_eq!(ri.helper, "onsite_ri", "{cluster} second onsite helper");
        assert_eq!(
            fx.target_stack_descriptor.name, ri.target_stack_descriptor.name,
            "{cluster} onsite helper target stack descriptor name"
        );
        assert_eq!(
            callsite_descriptor_base_hex(
                &fx.target_stack_descriptor,
                &format!("{cluster} onsite-FX target stack"),
            ),
            callsite_descriptor_base_hex(
                &ri.target_stack_descriptor,
                &format!("{cluster} onsite-RI target stack"),
            ),
            "{cluster} onsite helper target backing base"
        );
        assert!(
            fx.target_stack_descriptor.extent_candidates.contains(&nao)
                && ri.target_stack_descriptor.extent_candidates.contains(&nao),
            "{cluster} onsite helper target descriptor should expose AO-shaped extents"
        );

        let before = matrix_from_callsite_descriptor_prefix(
            &fx.target_stack_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-FX target stack before"),
        );
        let after = matrix_from_callsite_descriptor_prefix(
            &ri.target_stack_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-FX target stack after"),
        );
        let delta = after - before;

        for row in 0..nao {
            for col in 0..nao {
                let expected_value = expected_entries
                    .iter()
                    .find_map(|&((expected_row, expected_col), value)| {
                        (expected_row == row && expected_col == col).then_some(value)
                    })
                    .unwrap_or(0.0);
                assert_close(
                    delta[[row, col]],
                    expected_value,
                    1.0e-14,
                    &format!("{cluster} onsite-FX target delta({row},{col})"),
                );
            }
        }
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_onsite_ri_after_callsite_target_delta_matches_capture() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;

    let snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");
    assert_eq!(
        snapshots.len(),
        12,
        "water call 2 should capture before and after snapshots for all six onsite helpers"
    );

    let expected = [
        (
            "cluster1",
            "0x1000cb930",
            "0x1000cb934",
            [
                ((1usize, 1usize), -5.8276069709408684e-3),
                ((2, 2), -5.265_058_674_715_495e-3),
                ((3, 3), -3.937_576_529_480_624e-3),
            ],
        ),
        (
            "cluster2",
            "0x1000cbb4c",
            "0x1000cbb50",
            [
                ((1usize, 1usize), -2.913_803_485_470_43e-3),
                ((2, 2), -2.845_562_070_638_955e-3),
                ((3, 3), -2.645_470_072_973_761e-3),
            ],
        ),
        (
            "cluster3",
            "0x1000cbd80",
            "0x1000cbd84",
            [
                ((1usize, 1usize), -5.8276069709408684e-3),
                ((2, 2), -4.9991126997481206e-3),
                ((3, 3), -2.9303882670817794e-3),
            ],
        ),
    ];

    for (cluster, callsite_address, after_address, expected_entries) in expected {
        let before = snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_ri"
                    && snapshot.phase.as_deref() == Some("before")
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-RI before snapshot missing"));
        let after = snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_ri"
                    && snapshot.phase.as_deref() == Some("after")
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-RI after snapshot missing"));
        assert_eq!(
            before.callsite_address_hex.as_deref(),
            Some(callsite_address),
            "{cluster} onsite-RI before callsite address"
        );
        assert_eq!(
            after.callsite_address_hex.as_deref(),
            Some(callsite_address),
            "{cluster} onsite-RI after original callsite address"
        );
        assert_eq!(
            before.snapshot_address_hex, callsite_address,
            "{cluster} onsite-RI before snapshot address"
        );
        assert_eq!(
            after.snapshot_address_hex, after_address,
            "{cluster} onsite-RI after snapshot address"
        );
        assert_eq!(
            callsite_descriptor_base_hex(
                &before.target_stack_descriptor,
                &format!("{cluster} onsite-RI target before"),
            ),
            callsite_descriptor_base_hex(
                &after.target_stack_descriptor,
                &format!("{cluster} onsite-RI target after"),
            ),
            "{cluster} onsite-RI target backing base"
        );

        let before_target = matrix_from_callsite_descriptor_prefix(
            &before.target_stack_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-RI target before"),
        );
        let after_target = matrix_from_callsite_descriptor_prefix(
            &after.target_stack_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-RI target after"),
        );
        let delta = after_target - before_target;

        for row in 0..nao {
            for col in 0..nao {
                let expected_value = expected_entries
                    .iter()
                    .find_map(|&((expected_row, expected_col), value)| {
                        (expected_row == row && expected_col == col).then_some(value)
                    })
                    .unwrap_or(0.0);
                assert_close(
                    delta[[row, col]],
                    expected_value,
                    1.0e-14,
                    &format!("{cluster} onsite-RI target delta({row},{col})"),
                );
            }
        }
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_onsite_ri_observed_p_diagonal_update_replays_target_stack_delta() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let basis = water_qvszp_shell_shape_basis(&binary_water_structure());
    let nao = fixture.nao;

    let snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");

    for cluster in ["cluster1", "cluster2", "cluster3"] {
        let before = snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_ri"
                    && snapshot.phase.as_deref() == Some("before")
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-RI before snapshot missing"));
        let after = snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_ri"
                    && snapshot.phase.as_deref() == Some("after")
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-RI after snapshot missing"));

        let source = matrix_from_callsite_descriptor_prefix(
            &before.source_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-RI source x7"),
        );
        let secondary = matrix_from_callsite_descriptor_prefix(
            &before.secondary_descriptor,
            2,
            2,
            &format!("{cluster} onsite-RI secondary x6"),
        );
        let mut actual = matrix_from_callsite_descriptor_prefix(
            &before.target_stack_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-RI target stack before"),
        );
        let expected = matrix_from_callsite_descriptor_prefix(
            &after.target_stack_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-RI target stack after"),
        );

        gxtb_get_kfock_apply_onsite_ri_observed_p_diagonal_target_update(
            &mut actual,
            source.view(),
            secondary.view(),
            &basis,
            0,
        )
        .expect("replay observed onsite-RI p diagonal target update");
        assert_matrix_close(
            actual.view(),
            expected.view(),
            1.0e-14,
            &format!("{cluster} observed onsite-RI target update"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_cluster1_onsite_ri_hadamard_density_overlap_matches_delta() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let basis = water_qvszp_shell_shape_basis(&binary_water_structure());
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");
    let shell_scale_group = fixture
        .cache_scan
        .unchanged_square_prefix_base_groups
        .iter()
        .find(|group| group.square_dimension == 2 && group.max_abs < 0.01)
        .expect("water call 2 should preserve the onsite-RI shell-scale matrix");
    let shell_scale_matrix = matrix_from_rows(
        &shell_scale_group.square_prefix,
        "onsite-RI shell-scale matrix",
    );

    let snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");
    let before = snapshots
        .iter()
        .find(|snapshot| {
            snapshot.cluster == "cluster1"
                && snapshot.helper == "onsite_ri"
                && snapshot.phase.as_deref() == Some("before")
        })
        .expect("cluster1 onsite-RI before snapshot missing");
    let after = snapshots
        .iter()
        .find(|snapshot| {
            snapshot.cluster == "cluster1"
                && snapshot.helper == "onsite_ri"
                && snapshot.phase.as_deref() == Some("after")
        })
        .expect("cluster1 onsite-RI after snapshot missing");

    let mut actual = matrix_from_callsite_descriptor_prefix(
        &before.target_stack_descriptor,
        fixture.nao,
        fixture.nao,
        "cluster1 onsite-RI target before",
    );
    let expected = matrix_from_callsite_descriptor_prefix(
        &after.target_stack_descriptor,
        fixture.nao,
        fixture.nao,
        "cluster1 onsite-RI target after",
    );

    gxtb_kfock_cluster1_onsite_ri_from_density_overlap(
        &mut actual,
        density.view(),
        overlap.view(),
        shell_scale_matrix.view(),
        &basis,
        0,
    )
    .expect("apply cluster-1 onsite-RI Hadamard update from density/overlap");

    assert_matrix_close(
        actual.view(),
        expected.view(),
        1.0e-14,
        "cluster1 onsite-RI Hadamard update from density/overlap and shell-scale matrix",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_onsite_fx_observed_sp_update_replays_target_stack_delta() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let basis = water_qvszp_shell_shape_basis(&binary_water_structure());
    let nao = fixture.nao;

    let snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");
    let before_snapshots = snapshots
        .iter()
        .filter(|snapshot| is_before_onsite_hadamard_snapshot(snapshot))
        .collect::<Vec<_>>();

    for (cluster_index, cluster) in ["cluster1", "cluster2", "cluster3"].iter().enumerate() {
        let fx = before_snapshots[2 * cluster_index];
        let ri = before_snapshots[2 * cluster_index + 1];
        assert_eq!(fx.cluster, *cluster, "{cluster} onsite-FX snapshot order");
        assert_eq!(fx.helper, "onsite_fx", "{cluster} first onsite helper");
        assert_eq!(ri.cluster, *cluster, "{cluster} onsite-RI snapshot order");
        assert_eq!(ri.helper, "onsite_ri", "{cluster} second onsite helper");

        let source = matrix_from_callsite_descriptor_prefix(
            &fx.source_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-FX source x7"),
        );
        let secondary = matrix_from_callsite_descriptor_prefix(
            &fx.secondary_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-FX secondary x6"),
        );
        let mut actual = matrix_from_callsite_descriptor_prefix(
            &fx.target_stack_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-FX target stack before"),
        );
        let expected = matrix_from_callsite_descriptor_prefix(
            &ri.target_stack_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-FX target stack after"),
        );

        gxtb_get_kfock_apply_onsite_fx_observed_sp_target_update(
            &mut actual,
            source.view(),
            secondary.view(),
            &basis,
            0,
        )
        .expect("replay observed onsite-FX s/p target update");
        assert_matrix_close(
            actual.view(),
            expected.view(),
            1.0e-14,
            &format!("{cluster} observed onsite-FX target update"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_observed_onsite_corr_replays_fx_then_ri_target_delta() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let basis = water_qvszp_shell_shape_basis(&binary_water_structure());
    let nao = fixture.nao;

    let snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");

    for cluster in ["cluster1", "cluster2", "cluster3"] {
        let fx_before = snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_fx"
                    && is_before_onsite_hadamard_snapshot(snapshot)
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-FX before snapshot missing"));
        let ri_before = snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_ri"
                    && is_before_onsite_hadamard_snapshot(snapshot)
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-RI before snapshot missing"));
        let ri_after = snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_ri"
                    && snapshot.phase.as_deref() == Some("after")
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-RI after snapshot missing"));

        let source = matrix_from_callsite_descriptor_prefix(
            &fx_before.source_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite exchange-correction source"),
        );
        let ri_source = matrix_from_callsite_descriptor_prefix(
            &ri_before.source_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-RI source"),
        );
        assert_matrix_close(
            source.view(),
            ri_source.view(),
            0.0,
            &format!("{cluster} observed onsite FX/RI source family"),
        );
        let onsite_fx_secondary = matrix_from_callsite_descriptor_prefix(
            &fx_before.secondary_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-FX secondary scale matrix"),
        );
        let onsite_ri_secondary = matrix_from_callsite_descriptor_prefix(
            &ri_before.secondary_descriptor,
            2,
            2,
            &format!("{cluster} onsite-RI secondary shell-scale matrix"),
        );
        let mut actual = matrix_from_callsite_descriptor_prefix(
            &fx_before.target_stack_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite correction target before FX"),
        );
        let expected = matrix_from_callsite_descriptor_prefix(
            &ri_after.target_stack_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite correction target after RI"),
        );

        gxtb_kfock_observed_onsite_target_update(
            &mut actual,
            source.view(),
            onsite_fx_secondary.view(),
            onsite_ri_secondary.view(),
            &basis,
            0,
        )
        .expect("replay observed onsite exchange-correction target update");

        assert_matrix_close(
            actual.view(),
            expected.view(),
            1.0e-14,
            &format!("{cluster} observed onsite exchange-correction target update"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_observed_onsite_corr_density_overlap_sources_replays_delta() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let basis = water_qvszp_shell_shape_basis(&binary_water_structure());
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");
    let nao = fixture.nao;

    let snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");

    let source_families = [
        ("cluster1", GxtbKfockHadamardClusterKind::Cluster1),
        ("cluster2", GxtbKfockHadamardClusterKind::Cluster2),
        ("cluster3", GxtbKfockHadamardClusterKind::Cluster3),
    ];

    for (cluster, source_family) in source_families {
        let fx_before = snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_fx"
                    && is_before_onsite_hadamard_snapshot(snapshot)
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-FX before snapshot missing"));
        let ri_after = snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_ri"
                    && snapshot.phase.as_deref() == Some("after")
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-RI after snapshot missing"));

        let onsite_fx_secondary = matrix_from_callsite_descriptor_prefix(
            &fx_before.secondary_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-FX secondary scale matrix"),
        );
        let ri_before = snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_ri"
                    && is_before_onsite_hadamard_snapshot(snapshot)
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-RI before snapshot missing"));
        let onsite_ri_secondary = matrix_from_callsite_descriptor_prefix(
            &ri_before.secondary_descriptor,
            2,
            2,
            &format!("{cluster} onsite-RI secondary shell-scale matrix"),
        );
        let mut actual = logical_matrix_from_fortran_callsite_descriptor_prefix(
            &fx_before.target_stack_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite correction target before FX"),
        );
        let expected = logical_matrix_from_fortran_callsite_descriptor_prefix(
            &ri_after.target_stack_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite correction target after RI"),
        );

        gxtb_kfock_observed_onsite_from_sources(
            &mut actual,
            density.view(),
            overlap.view(),
            source_family,
            onsite_fx_secondary.view(),
            onsite_ri_secondary.view(),
            &basis,
            0,
        )
        .expect("replay observed onsite exchange correction from density/overlap source family");

        assert_matrix_close(
            actual.view(),
            expected.view(),
            1.0e-14,
            &format!("{cluster} density/overlap onsite exchange-correction source family"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_observed_bo_onsite_density_overlap_sources_replays_delta() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");
    let nao = fixture.nao;

    let atom_snapshots = fixture
        .cache_scan
        .atom_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve atom-helper callsite snapshots");
    let cluster1_atom_before = atom_snapshots
        .iter()
        .find(|snapshot| is_before_atom_hadamard_snapshot(snapshot))
        .expect("cluster1 atom helper before snapshot missing");
    let cluster1_atom_after = atom_snapshots
        .iter()
        .find(|snapshot| snapshot.phase.as_deref() == Some("after"))
        .expect("cluster1 atom helper after snapshot missing");
    let onsite_snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");

    let source_families = [
        ("cluster1", GxtbKfockHadamardClusterKind::Cluster1),
        ("cluster2", GxtbKfockHadamardClusterKind::Cluster2),
        ("cluster3", GxtbKfockHadamardClusterKind::Cluster3),
    ];

    for (cluster, source_family) in source_families {
        let fx_before = onsite_snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_fx"
                    && is_before_onsite_hadamard_snapshot(snapshot)
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-FX before snapshot missing"));
        let ri_before = onsite_snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_ri"
                    && is_before_onsite_hadamard_snapshot(snapshot)
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-RI before snapshot missing"));
        let ri_after = onsite_snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_ri"
                    && snapshot.phase.as_deref() == Some("after")
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-RI after snapshot missing"));

        let onsite_fx_secondary = matrix_from_callsite_descriptor_prefix(
            &fx_before.secondary_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-FX secondary scale matrix"),
        );
        let onsite_ri_secondary = matrix_from_callsite_descriptor_prefix(
            &ri_before.secondary_descriptor,
            2,
            2,
            &format!("{cluster} onsite-RI secondary shell-scale matrix"),
        );
        let mut actual = if source_family == GxtbKfockHadamardClusterKind::Cluster1 {
            assert_matrix_close(
                logical_matrix_from_fortran_callsite_descriptor_prefix(
                    &cluster1_atom_after.target_stack_descriptor,
                    nao,
                    nao,
                    "cluster1 atom target after",
                )
                .view(),
                logical_matrix_from_fortran_callsite_descriptor_prefix(
                    &fx_before.target_stack_descriptor,
                    nao,
                    nao,
                    "cluster1 onsite-FX target before",
                )
                .view(),
                0.0,
                "cluster1 BO after target feeds onsite-FX before target",
            );
            logical_matrix_from_fortran_callsite_descriptor_prefix(
                &cluster1_atom_before.target_stack_descriptor,
                nao,
                nao,
                "cluster1 local correction target before atom BO",
            )
        } else {
            logical_matrix_from_fortran_callsite_descriptor_prefix(
                &fx_before.target_stack_descriptor,
                nao,
                nao,
                &format!("{cluster} local correction target before onsite-FX"),
            )
        };
        let expected = logical_matrix_from_fortran_callsite_descriptor_prefix(
            &ri_after.target_stack_descriptor,
            nao,
            nao,
            &format!("{cluster} local correction target after onsite-RI"),
        );

        gxtb_kfock_observed_bo_onsite_from_sources(
            &mut actual,
            density.view(),
            overlap.view(),
            source_family,
            &structure,
            onsite_fx_secondary.view(),
            onsite_ri_secondary.view(),
            &basis,
            0,
        )
        .expect("replay observed BO/onsite exchange correction from density/overlap source family");

        assert_matrix_close(
            actual.view(),
            expected.view(),
            1.0e-13,
            &format!("{cluster} observed BO/onsite exchange-correction source family"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_cluster1_onsite_corr_density_overlap_matches_delta() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let basis = water_qvszp_shell_shape_basis(&binary_water_structure());
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");
    let onecenter_scale_matrix = matrix_from_rows(
        &fixture.current_source_candidate_base_prefix,
        "onsite-FX current-center one-center scale matrix",
    );
    let shell_scale_group = fixture
        .cache_scan
        .unchanged_square_prefix_base_groups
        .iter()
        .find(|group| group.square_dimension == 2 && group.max_abs < 0.01)
        .expect("water call 2 should preserve the onsite-RI shell-scale matrix");
    let shell_scale_matrix = matrix_from_rows(
        &shell_scale_group.square_prefix,
        "onsite-RI shell-scale matrix",
    );

    let snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");
    let fx = snapshots
        .iter()
        .find(|snapshot| {
            snapshot.cluster == "cluster1"
                && snapshot.helper == "onsite_fx"
                && is_before_onsite_hadamard_snapshot(snapshot)
        })
        .expect("cluster1 onsite-FX before snapshot missing");
    let ri_after = snapshots
        .iter()
        .find(|snapshot| {
            snapshot.cluster == "cluster1"
                && snapshot.helper == "onsite_ri"
                && snapshot.phase.as_deref() == Some("after")
        })
        .expect("cluster1 onsite-RI after snapshot missing");

    let mut actual = logical_matrix_from_fortran_callsite_descriptor_prefix(
        &fx.target_stack_descriptor,
        fixture.nao,
        fixture.nao,
        "cluster1 onsite correction target before FX",
    );
    let expected = logical_matrix_from_fortran_callsite_descriptor_prefix(
        &ri_after.target_stack_descriptor,
        fixture.nao,
        fixture.nao,
        "cluster1 onsite correction target after RI",
    );

    gxtb_kfock_cluster1_onsite_from_density_overlap(
        &mut actual,
        density.view(),
        overlap.view(),
        onecenter_scale_matrix.view(),
        shell_scale_matrix.view(),
        &basis,
        0,
    )
    .expect("apply cluster-1 onsite exchange correction from density/overlap");

    assert_matrix_close(
        actual.view(),
        expected.view(),
        1.0e-14,
        "cluster1 onsite exchange correction from density/overlap and scale matrices",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_cluster1_onsite_fx_hadamard_density_overlap_matches_delta() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let basis = water_qvszp_shell_shape_basis(&binary_water_structure());
    let density = matrix_from_rows(&fixture.density, "MFX binary density");
    let overlap = matrix_from_rows(&fixture.overlap, "MFX binary overlap");
    let onecenter_scale_matrix = matrix_from_rows(
        &fixture.current_source_candidate_base_prefix,
        "onsite-FX current-center one-center scale matrix",
    );

    let snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");
    let fx = snapshots
        .iter()
        .find(|snapshot| {
            snapshot.cluster == "cluster1"
                && snapshot.helper == "onsite_fx"
                && is_before_onsite_hadamard_snapshot(snapshot)
        })
        .expect("cluster1 onsite-FX before snapshot missing");
    let ri = snapshots
        .iter()
        .find(|snapshot| {
            snapshot.cluster == "cluster1"
                && snapshot.helper == "onsite_ri"
                && is_before_onsite_hadamard_snapshot(snapshot)
        })
        .expect("cluster1 onsite-RI before snapshot missing");

    let mut actual = logical_matrix_from_fortran_callsite_descriptor_prefix(
        &fx.target_stack_descriptor,
        fixture.nao,
        fixture.nao,
        "cluster1 onsite-FX target before",
    );
    let expected = logical_matrix_from_fortran_callsite_descriptor_prefix(
        &ri.target_stack_descriptor,
        fixture.nao,
        fixture.nao,
        "cluster1 onsite-FX target after",
    );

    gxtb_kfock_cluster1_onsite_fx_from_density_overlap(
        &mut actual,
        density.view(),
        overlap.view(),
        onecenter_scale_matrix.view(),
        &basis,
        0,
    )
    .expect("apply cluster-1 onsite-FX Hadamard update from density/overlap");

    assert_matrix_close(
        actual.view(),
        expected.view(),
        1.0e-14,
        "cluster1 onsite-FX Hadamard update from density/overlap and one-center scale matrix",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_water_internal_final_symmetrization_snapshot_matches_worker() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));

    assert_eq!(
        fixture.cache_scan.final_symmetrization_pre_snapshot,
        GxtbMfxGetKfockInternalSnapshotMatch {
            snapshot_index: 1,
            snapshot_address_hex: "0x1000cc108".to_string(),
            cache_descriptor_name: "cache_plus_0x368".to_string(),
            section: "cache_scan_descriptor_deltas_from_entry".to_string(),
        },
        "pre-final snapshot should be the cache state immediately before the final get_kfock._omp_fn.1 worker"
    );
    assert_eq!(
        fixture.cache_scan.final_symmetrization_post_snapshot,
        GxtbMfxGetKfockInternalSnapshotMatch {
            snapshot_index: 2,
            snapshot_address_hex: "0x1000cc134".to_string(),
            cache_descriptor_name: "cache_plus_0x368".to_string(),
            section: "cache_scan_descriptor_deltas_from_entry".to_string(),
        },
        "post-final snapshot should be the cache state immediately after the final get_kfock._omp_fn.1 worker"
    );

    let mut transformed = matrix_from_rows(
        &fixture.ao_fock_cache_before_final_symmetrization,
        "binary get_kfock AO Fock cache before final symmetrization",
    );
    let post_worker = matrix_from_rows(
        &fixture.ao_fock_cache_after_final_symmetrization,
        "binary get_kfock AO Fock cache after final symmetrization",
    );
    let final_cache = matrix_from_rows(&fixture.ao_fock_cache, "binary get_kfock final AO cache");
    assert_close(
        transformed[[0, 0]],
        1.917_771_529_606_356_9,
        1.0e-15,
        "pre-final get_kfock._omp_fn.1 AO-cache diagonal",
    );
    assert_close(
        final_cache[[0, 0]],
        -4.794_428_824_015_892e-1,
        1.0e-15,
        "post-final get_kfock._omp_fn.1 AO-cache diagonal",
    );

    gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(transformed.view_mut(), 0.5)
        .expect("apply final get_kfock._omp_fn.1 symmetrization");

    assert_eq!(
        post_worker, final_cache,
        "post-final internal snapshot must match the curated final AO cache"
    );
    assert_eq!(
        transformed.dim(),
        final_cache.dim(),
        "transformed pre-final cache must preserve the AO-cache shape"
    );
    for row in 0..final_cache.nrows() {
        for col in 0..final_cache.ncols() {
            assert_close(
                transformed[[row, col]],
                final_cache[[row, col]],
                1.0e-14,
                &format!("final get_kfock._omp_fn.1 symmetrized AO-cache F({row},{col})"),
            );
        }
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_post3_ao_cache_update_and_final_symmetrization_matches_binary() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let final_cache = matrix_from_rows(&fixture.ao_fock_cache, "binary get_kfock final AO cache");
    let before_final_sym = matrix_from_rows(
        &fixture.ao_fock_cache_before_final_symmetrization,
        "binary get_kfock AO Fock cache before final symmetrization",
    );
    let snapshots = fixture
        .cache_scan
        .post_cluster3_loop_snapshots
        .as_deref()
        .expect("curated fixture should preserve post-cluster3 loop snapshots");
    let loop_entry = matrix_from_rows(
        &snapshots[0].ao_fock_cache_delta,
        "post-cluster3 loop-entry AO Fock cache",
    );
    let daxpy_snapshots = fixture
        .cache_scan
        .post_cluster3_daxpy_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve post-cluster3 DAXPY operands");
    let scatter_snapshots = fixture
        .cache_scan
        .post_cluster3_scatter_snapshots
        .as_deref()
        .expect("curated fixture should preserve post-cluster3 scatter operands");
    assert_eq!(daxpy_snapshots.len(), nao);
    assert_eq!(scatter_snapshots.len(), nao);

    let onsite_fx_density_overlap_diagonal =
        Array1::from_iter(daxpy_snapshots.iter().map(|snapshot| 2.0 * snapshot.scale));
    let onsite_fx_product_row_sum = Array1::from_iter(
        scatter_snapshots
            .iter()
            .map(|snapshot| snapshot.source_value),
    );
    let scatter_indices = scatter_snapshots
        .iter()
        .map(|snapshot| snapshot.target_value_offset)
        .collect::<Vec<_>>();

    let actual = gxtb_kfock_assemble_cache_sym(
        loop_entry.view(),
        overlap.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        &scatter_indices,
        0.5,
    )
    .expect("replay post-cluster3 AO-cache update and final symmetrization");

    assert_matrix_close(
        actual.before_final_symmetrization.view(),
        before_final_sym.view(),
        1.0e-14,
        "post-cluster3 AO-cache update before final symmetrization",
    );
    assert_matrix_close(
        actual.final_cache.view(),
        final_cache.view(),
        1.0e-14,
        "post-cluster3 AO-cache update after final symmetrization",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_post3_ao_cache_update_consumes_late_scale_vectors() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let final_cache = matrix_from_rows(&fixture.ao_fock_cache, "binary get_kfock final AO cache");
    let before_final_sym = matrix_from_rows(
        &fixture.ao_fock_cache_before_final_symmetrization,
        "binary get_kfock AO Fock cache before final symmetrization",
    );
    let snapshots = fixture
        .cache_scan
        .post_cluster3_loop_snapshots
        .as_deref()
        .expect("curated fixture should preserve post-cluster3 loop snapshots");
    let loop_entry = matrix_from_rows(
        &snapshots[0].ao_fock_cache_delta,
        "post-cluster3 loop-entry AO Fock cache",
    );
    let source_setup = fixture
        .cache_scan
        .source_setup_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve source-setup onsite_fx_symv producers");
    let line_1582 = source_setup
        .iter()
        .find(|snapshot| snapshot.source_line == 1582)
        .expect("line-1582 iStack_580 late scale producer");
    let line_2505 = source_setup
        .iter()
        .find(|snapshot| snapshot.source_line == 2505)
        .expect("line-2505 iStack_5e0 late scale producer");
    let scatter_indices = fixture
        .cache_scan
        .post_cluster3_scatter_snapshots
        .as_deref()
        .expect("curated fixture should preserve post-cluster3 scatter operands")
        .iter()
        .map(|snapshot| snapshot.target_value_offset)
        .collect::<Vec<_>>();

    assert_eq!(line_1582.target_after_vector.len(), nao);
    assert_eq!(line_2505.target_after_vector.len(), nao);
    let late_scales = gxtb_kfock_cache_scale_vectors(
        ArrayView1::from(&line_1582.target_after_vector),
        ArrayView1::from(&line_2505.target_after_vector),
    )
    .expect("source-setup output vectors should form post-cluster3 late scales");
    for slot in 0..nao {
        assert_close(
            late_scales.onsite_fx_density_overlap_diagonal[slot],
            line_1582.target_after_vector[slot],
            0.0,
            &format!("line-1582 source-setup output iStack_580 late scale {slot}"),
        );
        assert_close(
            late_scales.onsite_fx_product_row_sum[slot],
            line_2505.target_after_vector[slot],
            0.0,
            &format!("line-2505 source-setup output iStack_5e0 late scale {slot}"),
        );
    }

    let actual = gxtb_kfock_assemble_cache_from_scale_vectors_sym(
        loop_entry.view(),
        overlap.view(),
        &late_scales,
        &scatter_indices,
        0.5,
    )
    .expect("replay post-cluster3 AO-cache update from source-setup late scales");

    assert_matrix_close(
        actual.before_final_symmetrization.view(),
        before_final_sym.view(),
        1.0e-14,
        "source-setup late scales before final symmetrization",
    );
    assert_matrix_close(
        actual.final_cache.view(),
        final_cache.view(),
        1.0e-14,
        "source-setup late scales after final symmetrization",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_post3_ao_cache_update_consumes_onecenter_source_stage() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let final_cache = matrix_from_rows(&fixture.ao_fock_cache, "binary get_kfock final AO cache");
    let before_final_sym = matrix_from_rows(
        &fixture.ao_fock_cache_before_final_symmetrization,
        "binary get_kfock AO Fock cache before final symmetrization",
    );
    let snapshots = fixture
        .cache_scan
        .post_cluster3_loop_snapshots
        .as_deref()
        .expect("curated fixture should preserve post-cluster3 loop snapshots");
    let loop_entry = matrix_from_rows(
        &snapshots[0].ao_fock_cache_delta,
        "post-cluster3 loop-entry AO Fock cache",
    );
    let scatter_indices = fixture
        .cache_scan
        .post_cluster3_scatter_snapshots
        .as_deref()
        .expect("curated fixture should preserve post-cluster3 scatter operands")
        .iter()
        .map(|snapshot| snapshot.target_value_offset)
        .collect::<Vec<_>>();
    let onecenter_shell_tensor =
        onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);
    let source_stage = gxtb_kfock_stage_density_overlap_s_onecenter(
        density.view(),
        overlap.view(),
        Array2::<Real>::zeros((nao, nao)).view(),
        1,
        &basis,
        onecenter_shell_tensor.view(),
    )
    .expect("build recovered one-center source stage");

    let actual = gxtb_kfock_assemble_cache_from_source_stage_sym(
        loop_entry.view(),
        overlap.view(),
        &source_stage,
        &scatter_indices,
        0.5,
    )
    .expect("replay post-cluster3 AO-cache update from recovered source stage");

    assert_matrix_close(
        actual.before_final_symmetrization.view(),
        before_final_sym.view(),
        1.0e-14,
        "one-center source stage before final symmetrization",
    );
    assert_matrix_close(
        actual.final_cache.view(),
        final_cache.view(),
        1.0e-14,
        "one-center source stage after final symmetrization",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_dense_handoff_with_released_product_source_replays_binary_cache() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let final_cache = matrix_from_rows(&fixture.ao_fock_cache, "binary get_kfock final AO cache");
    let before_final_sym = matrix_from_rows(
        &fixture.ao_fock_cache_before_final_symmetrization,
        "binary get_kfock AO Fock cache before final symmetrization",
    );
    let loop_entry = matrix_from_rows(
        &fixture
            .cache_scan
            .post_cluster3_loop_snapshots
            .as_deref()
            .expect("curated fixture should preserve post-cluster3 loop snapshots")[0]
            .ao_fock_cache_delta,
        "binary post-cluster3 loop-entry AO cache",
    );
    let scatter_indices = fixture
        .cache_scan
        .post_cluster3_scatter_snapshots
        .as_deref()
        .expect("curated fixture should preserve post-cluster3 scatter operands")
        .iter()
        .map(|snapshot| snapshot.target_value_offset)
        .collect::<Vec<_>>();
    let onecenter_shell_tensor =
        onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);
    let source_stage = gxtb_kfock_stage_density_overlap_s_onecenter(
        density.view(),
        overlap.view(),
        Array2::<Real>::zeros((nao, nao)).view(),
        1,
        &basis,
        onecenter_shell_tensor.view(),
    )
    .expect("build recovered one-center source stage");
    let recovered_product_source =
        gxtb_get_kfock_recover_dense_exchange_product_source_from_loop_entry(
            overlap.view(),
            loop_entry.view(),
        )
        .expect("recover binary-required dense-exchange product source");

    let actual = gxtb_kfock_dense_handoff_stage_product_sym(
        overlap.view(),
        &source_stage,
        recovered_product_source.view(),
        Array2::<Real>::zeros((nao, nao)).view(),
        &scatter_indices,
        0.5,
    )
    .expect("replay dense-exchange handoff with recovered product source");

    assert_matrix_close(
        actual.before_final_symmetrization.view(),
        before_final_sym.view(),
        1.0e-12,
        "recovered product-source handoff before final symmetrization",
    );
    assert_matrix_close(
        actual.final_cache.view(),
        final_cache.view(),
        1.0e-12,
        "recovered product-source handoff after final symmetrization",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_complete_sources_stay_distinct() {
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let nao = basis.nao;
    let shell_scale = Array2::<Real>::ones((basis.nsh, basis.nsh));
    let scale_fields =
        GxtbKfockLocalCorrectionScales::from_gxtb_tables(&structure, &basis).unwrap();
    let scales = scale_fields
        .scale_inputs_with_prefactors(&basis, shell_scale.view())
        .unwrap();

    let density_overlap_source_matrix = Array2::<Real>::from_elem((nao, nao), 1.0);
    let cluster2_shell_source = Array2::<Real>::from_elem((nao, nao), 2.0);
    let cluster2_atom_source = Array2::<Real>::from_elem((nao, nao), 3.0);
    let cluster2_onsite_source = Array2::<Real>::from_elem((nao, nao), 4.0);
    let cluster3_shell_source = Array2::<Real>::from_elem((nao, nao), 5.0);
    let cluster3_atom_source = Array2::<Real>::from_elem((nao, nao), 6.0);
    let cluster3_onsite_source = Array2::<Real>::from_elem((nao, nao), 7.0);
    let descriptor_sources = GxtbKfockHadamardDescriptorSources {
        density_overlap_source_matrix: Some(density_overlap_source_matrix.view()),
        cluster2_shell_source: Some(cluster2_shell_source.view()),
        cluster2_atom_source: Some(cluster2_atom_source.view()),
        cluster2_onsite_source: Some(cluster2_onsite_source.view()),
        cluster3_shell_source: Some(cluster3_shell_source.view()),
        cluster3_atom_source: Some(cluster3_atom_source.view()),
        cluster3_onsite_source: Some(cluster3_onsite_source.view()),
    };

    let sandwiched_density_terms = gxtb_get_kfock_hadamard_cluster_from_released_descriptors(
        GxtbKfockHadamardClusterKind::Cluster2,
        &descriptor_sources,
        &scales,
    )
    .unwrap();
    assert_close(
        sandwiched_density_terms.onsite_fx.as_ref().unwrap().source[[0, 0]],
        2.0,
        0.0,
        "cluster2 onsite-FX uses iStack_bc0, not collapsed iStack_d0",
    );
    assert_close(
        sandwiched_density_terms.onsite_ri.as_ref().unwrap().source[[0, 0]],
        3.0,
        0.0,
        "cluster2 onsite-RI uses iStack_b60, not collapsed iStack_d0",
    );
    assert_close(
        sandwiched_density_terms.shell.as_ref().unwrap().source[[0, 0]],
        4.0,
        0.0,
        "cluster2 shell uses iStack_b00, not collapsed iStack_d0",
    );

    let density_terms = gxtb_get_kfock_hadamard_cluster_from_released_descriptors(
        GxtbKfockHadamardClusterKind::Cluster3,
        &descriptor_sources,
        &scales,
    )
    .unwrap();
    assert_close(
        density_terms.shell.as_ref().unwrap().source[[0, 0]],
        5.0,
        0.0,
        "cluster3 shell uses iStack_aa0, not collapsed var_4a8",
    );
    assert_close(
        density_terms.onsite_fx.as_ref().unwrap().source[[0, 0]],
        6.0,
        0.0,
        "cluster3 onsite-FX uses iStack_a40, not collapsed var_4a8",
    );
    assert_close(
        density_terms.onsite_ri.as_ref().unwrap().source[[0, 0]],
        7.0,
        0.0,
        "cluster3 onsite-RI uses iStack_9e0, not collapsed var_4a8",
    );

    let mut target = Array2::<Real>::zeros((nao, nao));
    gxtb_kfock_hadamard_add_complete(&mut target, &basis, &descriptor_sources, &scales).unwrap();
    assert!(
        target.iter().all(|value| value.is_finite()),
        "descriptor-complete source path should produce finite AO updates"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_descriptor_sources_from_pre_stage_preserve_complete_sources() {
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.2 + row as Real * 0.03 - col as Real * 0.01
    });
    let overlap = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        if row <= col {
            0.6 - row as Real * 0.02 + col as Real * 0.015
        } else {
            0.6 - col as Real * 0.02 + row as Real * 0.015
        }
    });
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let density_overlap_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), -0.25);
    let zero_dgemm_workspace_scratch = Array2::<Real>::zeros((basis.nao, basis.nao));
    let stage = gxtb_kfock_pre_stage_density_overlap_s(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        1,
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    let cluster2_shell_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        2.0 + row as Real * 0.1 + col as Real * 0.01
    });
    let cluster2_atom_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        3.0 + row as Real * 0.2 + col as Real * 0.02
    });
    let cluster2_onsite_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        4.0 + row as Real * 0.3 + col as Real * 0.03
    });
    let cluster3_shell_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        5.0 + row as Real * 0.4 + col as Real * 0.04
    });
    let cluster3_atom_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        6.0 + row as Real * 0.5 + col as Real * 0.05
    });
    let cluster3_onsite_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        7.0 + row as Real * 0.6 + col as Real * 0.06
    });

    let sources = gxtb_kfock_hadamard_sources_complete(
        &stage,
        GxtbKfockHadamardCompleteSourceInputs {
            cluster2_shell_source: cluster2_shell_source.view(),
            cluster2_atom_source: cluster2_atom_source.view(),
            cluster2_onsite_source: cluster2_onsite_source.view(),
            cluster3_shell_source: cluster3_shell_source.view(),
            cluster3_atom_source: cluster3_atom_source.view(),
            cluster3_onsite_source: cluster3_onsite_source.view(),
        },
    )
    .unwrap();

    assert_close(
        sources.density_overlap_source_matrix.unwrap()[[0, 1]],
        stage.source_stage.density_overlap_workspace[[0, 1]],
        0.0,
        "cluster-1 var_760 comes from the recovered pre-worker stage",
    );
    for (label, source, expected) in [
        (
            "iStack_bc0",
            sources.cluster2_shell_source.unwrap(),
            cluster2_shell_source.view(),
        ),
        (
            "iStack_b60",
            sources.cluster2_atom_source.unwrap(),
            cluster2_atom_source.view(),
        ),
        (
            "iStack_b00",
            sources.cluster2_onsite_source.unwrap(),
            cluster2_onsite_source.view(),
        ),
        (
            "iStack_aa0",
            sources.cluster3_shell_source.unwrap(),
            cluster3_shell_source.view(),
        ),
        (
            "iStack_a40",
            sources.cluster3_atom_source.unwrap(),
            cluster3_atom_source.view(),
        ),
        (
            "iStack_9e0",
            sources.cluster3_onsite_source.unwrap(),
            cluster3_onsite_source.view(),
        ),
    ] {
        assert_close(
            source[[1, 2]],
            expected[[1, 2]],
            0.0,
            &format!("complete descriptor source {label} stays distinct"),
        );
    }

    let wrong = Array2::<Real>::zeros((basis.nao + 1, basis.nao));
    let err = gxtb_kfock_hadamard_sources_complete(
        &stage,
        GxtbKfockHadamardCompleteSourceInputs {
            cluster2_shell_source: wrong.view(),
            cluster2_atom_source: cluster2_atom_source.view(),
            cluster2_onsite_source: cluster2_onsite_source.view(),
            cluster3_shell_source: cluster3_shell_source.view(),
            cluster3_atom_source: cluster3_atom_source.view(),
            cluster3_onsite_source: cluster3_onsite_source.view(),
        },
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("iStack_bc0"),
        "complete source builder should name the invalid source: {err}"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_density_overlap_fixture_maps_binary_roles_to_source_stage() {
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
    let density_overlap_scratch = Array2::<Real>::from_elem((fixture.nao, fixture.nao), -9.0);
    let density_overlap_product_factor =
        Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
            0.55 + row as Real * 0.03 - col as Real * 0.02
        });
    let one_based_density_column = 2;

    let actual = gxtb_kfock_stage_density_overlap(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        density_overlap_product_factor.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    let expected = gxtb_kfock_stage_matrices(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        density.view(),
        one_based_density_column,
        density_overlap_product_factor.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    assert_eq!(actual.source_column_count, density.ncols());
    assert_eq!(actual.one_based_column, one_based_density_column);
    assert_close(
        actual.onsite_fx_inputs.density_column_source[0],
        density[[0, 0]],
        0.0,
        "binary register x3 density feeds recovered var_4a8 diagonal source",
    );
    for ((row, col), &value) in actual.density_overlap_workspace.indexed_iter() {
        assert_close(
            value,
            expected.density_overlap_workspace[[row, col]],
            1.0e-14,
            &format!("density/overlap source-stage var_760({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.density_overlap_product.indexed_iter() {
        assert_close(
            value,
            expected.density_overlap_product[[row, col]],
            1.0e-14,
            &format!("density/overlap source-stage iStack_920({row},{col})"),
        );
    }
    for index in 0..fixture.nao {
        assert_close(
            actual.onsite_fx_vectors.onsite_fx_density_column[index],
            expected.onsite_fx_vectors.onsite_fx_density_column[index],
            1.0e-14,
            &format!("density/overlap source-stage iStack_520({index})"),
        );
        assert_close(
            actual.onsite_fx_vectors.onsite_fx_density_overlap_diagonal[index],
            expected
                .onsite_fx_vectors
                .onsite_fx_density_overlap_diagonal[index],
            1.0e-14,
            &format!("density/overlap source-stage iStack_580({index})"),
        );
        assert_close(
            actual.onsite_fx_vectors.onsite_fx_product_row_sum[index],
            expected.onsite_fx_vectors.onsite_fx_product_row_sum[index],
            1.0e-14,
            &format!("density/overlap source-stage iStack_5e0({index})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_density_overlap_source_stage_accepts_descriptor_product_factor() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let density_overlap_scratch = Array2::<Real>::from_elem((fixture.nao, fixture.nao), 1.5);
    let descriptor = GxtbKfockSourceFactorDescriptorInput {
        base_offset: 11,
        rows: fixture.nao,
        cols: fixture.nao,
        row_stride: 3,
        col_stride: 19,
    };
    let mut source_factor_data = vec![-101.0; 128];
    let density_overlap_product_factor =
        Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
            let value = 0.45 + row as Real * 0.015 - col as Real * 0.03;
            source_factor_data[descriptor.base_offset
                + row * descriptor.row_stride as usize
                + col * descriptor.col_stride as usize] = value;
            value
        });
    let one_based_density_column = 2;

    let actual = gxtb_kfock_stage_density_overlap_factor(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        &source_factor_data,
        descriptor,
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_stage_density_overlap(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        density_overlap_product_factor.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for ((row, col), &value) in actual.density_overlap_product.indexed_iter() {
        assert_close(
            value,
            expected.density_overlap_product[[row, col]],
            1.0e-14,
            &format!("descriptor-selected density/overlap iStack_920({row},{col})"),
        );
    }
    for index in 0..fixture.nao {
        assert_close(
            actual.onsite_fx_vectors.onsite_fx_product_row_sum[index],
            expected.onsite_fx_vectors.onsite_fx_product_row_sum[index],
            1.0e-14,
            &format!("descriptor-selected density/overlap iStack_5e0({index})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_density_overlap_source_stage_uses_s_factor() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let density_overlap_scratch = Array2::<Real>::from_elem((fixture.nao, fixture.nao), -4.5);
    let one_based_density_column = 2;

    let actual = gxtb_kfock_stage_density_overlap_s(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_stage_matrices(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        density.view(),
        one_based_density_column,
        overlap.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    assert_eq!(actual.source_column_count, density.ncols());
    assert_eq!(actual.one_based_column, one_based_density_column);
    for ((row, col), &value) in actual.density_overlap_workspace.indexed_iter() {
        assert_close(
            value,
            expected.density_overlap_workspace[[row, col]],
            1.0e-14,
            &format!("overlap-source density/overlap source-stage var_760({row},{col})"),
        );
        assert_close(
            actual.density_overlap_product[[row, col]],
            value * overlap[[row, col]],
            1.0e-14,
            &format!("overlap-source density/overlap source-stage iStack_920 product({row},{col})"),
        );
        assert_close(
            actual.density_overlap_product[[row, col]],
            expected.density_overlap_product[[row, col]],
            1.0e-14,
            &format!("overlap-source density/overlap source-stage iStack_920({row},{col})"),
        );
    }
    for index in 0..fixture.nao {
        assert_close(
            actual.onsite_fx_vectors.onsite_fx_product_row_sum[index],
            expected.onsite_fx_vectors.onsite_fx_product_row_sum[index],
            1.0e-14,
            &format!("overlap-source density/overlap source-stage iStack_5e0({index})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_density_overlap_fixture_maps_binary_roles_to_pre_stage() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let density_overlap_scratch = Array2::<Real>::from_elem((fixture.nao, fixture.nao), 4.0);
    let density_overlap_product_factor =
        Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
            -0.35 + row as Real * 0.015 + col as Real * 0.025
        });
    let zero_dgemm_workspace_scratch =
        Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
            2.0 + row as Real * 0.2 - col as Real * 0.1
        });
    let one_based_density_column = 1;

    let actual = gxtb_kfock_pre_stage_density_overlap(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        density_overlap_product_factor.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_pre_stage_matrices(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        density.view(),
        one_based_density_column,
        density_overlap_product_factor.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for ((row, col), &value) in actual.source_stage.density_overlap_workspace.indexed_iter() {
        assert_close(
            value,
            expected.source_stage.density_overlap_workspace[[row, col]],
            1.0e-14,
            &format!("density/overlap pre-worker var_760({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.zero_dgemm_workspace_after_line2524.indexed_iter() {
        assert_close(
            value,
            expected.zero_dgemm_workspace_after_line2524[[row, col]],
            0.0,
            &format!("density/overlap pre-worker iStack_c20({row},{col})"),
        );
    }
    assert!(
        actual
            .zero_dgemm_workspace_after_line2524
            .iter()
            .all(|value| *value == 0.0),
        "line 2524 remains the decompiled explicit-zero DGEMM after role mapping"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_density_overlap_pre_worker_uses_s_factor() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let density_overlap_scratch = Array2::<Real>::from_elem((fixture.nao, fixture.nao), 6.25);
    let zero_dgemm_workspace_scratch =
        Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
            -0.75 + row as Real * 0.06 - col as Real * 0.025
        });
    let one_based_density_column = 1;

    let actual = gxtb_kfock_pre_stage_density_overlap_s(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_pre_stage_matrices(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        density.view(),
        one_based_density_column,
        overlap.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for ((row, col), &value) in actual.source_stage.density_overlap_workspace.indexed_iter() {
        assert_close(
            value,
            expected.source_stage.density_overlap_workspace[[row, col]],
            1.0e-14,
            &format!("overlap-source density/overlap pre-worker var_760({row},{col})"),
        );
        assert_close(
            actual.source_stage.density_overlap_product[[row, col]],
            value * overlap[[row, col]],
            1.0e-14,
            &format!("overlap-source density/overlap pre-worker iStack_920 product({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.zero_dgemm_workspace_after_line2524.indexed_iter() {
        assert_close(
            value,
            expected.zero_dgemm_workspace_after_line2524[[row, col]],
            0.0,
            &format!("overlap-source density/overlap pre-worker iStack_c20({row},{col})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_density_overlap_pre_worker_accepts_descriptor_product_factor() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let density_overlap_scratch = Array2::<Real>::from_elem((fixture.nao, fixture.nao), -2.0);
    let zero_dgemm_workspace_scratch =
        Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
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
    let density_overlap_product_factor =
        Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
            let value = -0.2 + row as Real * 0.02 + col as Real * 0.01;
            source_factor_data[descriptor.base_offset
                + row * descriptor.row_stride as usize
                + col * descriptor.col_stride as usize] = value;
            value
        });
    let one_based_density_column = 1;

    let actual = gxtb_kfock_pre_stage_density_overlap_factor(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        &source_factor_data,
        descriptor,
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_pre_stage_density_overlap(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        density_overlap_product_factor.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for ((row, col), &value) in actual.source_stage.density_overlap_product.indexed_iter() {
        assert_close(
            value,
            expected.source_stage.density_overlap_product[[row, col]],
            1.0e-14,
            &format!("descriptor-selected density/overlap pre-worker iStack_920({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.zero_dgemm_workspace_after_line2524.indexed_iter() {
        assert_close(
            value,
            expected.zero_dgemm_workspace_after_line2524[[row, col]],
            0.0,
            &format!("descriptor-selected density/overlap pre-worker iStack_c20({row},{col})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_line2541_work_fock_rewrite_density_overlap_matches_pre_worker_bridge() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let density_overlap_scratch = Array2::<Real>::from_elem((fixture.nao, fixture.nao), 3.5);
    let zero_dgemm_workspace_scratch =
        Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
            0.4 + row as Real * 0.03 - col as Real * 0.02
        });
    let descriptor = GxtbKfockSourceFactorDescriptorInput {
        base_offset: 9,
        rows: fixture.nao,
        cols: fixture.nao,
        row_stride: 6,
        col_stride: 18,
    };
    let mut source_factor_data = vec![-19.0; 160];
    for row in 0..fixture.nao {
        for col in 0..fixture.nao {
            source_factor_data[descriptor.base_offset
                + row * descriptor.row_stride as usize
                + col * descriptor.col_stride as usize] =
                -0.12 + row as Real * 0.025 + col as Real * 0.015;
        }
    }
    let one_based_density_column = 2;
    let current_exchange_source =
        Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
            -0.6 + row as Real * 0.04 + col as Real * 0.05
        });
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 2,
        mirror_cursor_start: 4,
    };
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.35,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: 0.02,
            secondary_accumulator: -0.04,
            main_weight: 0.7,
            secondary_weight: -0.3,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::OffDiagonal {
            row_offset_index: 0,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.15,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 1,
                primary_register_index: 0,
                mirror_weight_index: 0,
            },
            main_accumulator: -0.08,
            main_weight: 0.45,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::OffDiagonal {
            row_offset_index: 1,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.18,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 2,
                primary_register_index: 1,
                mirror_weight_index: 1,
            },
            main_accumulator: 0.06,
            main_weight: -0.25,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 1,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.21,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 3,
                primary_register_index: 1,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: -0.03,
            secondary_accumulator: 0.05,
            main_weight: 0.55,
            secondary_weight: 0.25,
        },
    ];
    let primary_weight = array![0.11, -0.23, 0.37, -0.41];
    let diagonal_secondary_weight = array![99.0, 0.29, -0.31];
    let mirror_weight = array![99.0, -0.43, 0.47];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: primary_weight.view(),
        diagonal_secondary_weight: diagonal_secondary_weight.view(),
        mirror_weight: mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
        0.08 + 0.004 * (row * fixture.nao + col) as Real
    });

    let stage = gxtb_kfock_pre_stage_density_overlap_factor(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        &source_factor_data,
        descriptor,
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_rewrite_ao_fock_matrices(
        working_ao_fock_before.view(),
        &stage,
        density.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_workspace.view(),
        loop_input,
        tail_weight_views.clone(),
        &slot_inputs,
    )
    .unwrap();
    let actual = gxtb_kfock_rewrite_ao_fock_density_overlap_factor(
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        &source_factor_data,
        descriptor,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        &basis,
        tensor.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
    )
    .unwrap();

    assert_ne!(
        expected, working_ao_fock_before,
        "density/overlap line-2541 fixture must exercise the recovered worker rewrite"
    );
    for ((row, col), &expected_value) in expected.indexed_iter() {
        assert_close(
            actual[[row, col]],
            expected_value,
            1.0e-14,
            &format!("density/overlap line-2541 var_710({row},{col})"),
        );
    }

    let mismatched = [
        slot_inputs[1],
        slot_inputs[0],
        slot_inputs[2],
        slot_inputs[3],
    ];
    let err = gxtb_kfock_rewrite_ao_fock_density_overlap_factor(
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        &source_factor_data,
        descriptor,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        &basis,
        tensor.view(),
        loop_input,
        GxtbKfockOutlinedWorkerTailWeightViews {
            primary_weight: primary_weight.view(),
            diagonal_secondary_weight: diagonal_secondary_weight.view(),
            mirror_weight: mirror_weight.view(),
        },
        &mismatched,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("branch"),
        "density/overlap line-2541 bridge should reject branch-order mismatches after building the recovered pre-worker stage: {err}",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_line2541_work_fock_rewrite_density_overlap_uses_s_factor() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let density_overlap_scratch = Array2::<Real>::from_elem((fixture.nao, fixture.nao), 3.5);
    let zero_dgemm_workspace_scratch =
        Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
            0.4 + row as Real * 0.03 - col as Real * 0.02
        });
    let one_based_density_column = 2;
    let current_exchange_source =
        Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
            -0.6 + row as Real * 0.04 + col as Real * 0.05
        });
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 2,
        mirror_cursor_start: 4,
    };
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.35,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: 0.02,
            secondary_accumulator: -0.04,
            main_weight: 0.7,
            secondary_weight: -0.3,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::OffDiagonal {
            row_offset_index: 0,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.15,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 1,
                primary_register_index: 0,
                mirror_weight_index: 0,
            },
            main_accumulator: -0.08,
            main_weight: 0.45,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::OffDiagonal {
            row_offset_index: 1,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.18,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 2,
                primary_register_index: 1,
                mirror_weight_index: 1,
            },
            main_accumulator: 0.06,
            main_weight: -0.25,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 1,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.21,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 3,
                primary_register_index: 1,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: -0.03,
            secondary_accumulator: 0.05,
            main_weight: 0.55,
            secondary_weight: 0.25,
        },
    ];
    let primary_weight = array![0.11, -0.23, 0.37, -0.41];
    let diagonal_secondary_weight = array![99.0, 0.29, -0.31];
    let mirror_weight = array![99.0, -0.43, 0.47];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: primary_weight.view(),
        diagonal_secondary_weight: diagonal_secondary_weight.view(),
        mirror_weight: mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((fixture.nao, fixture.nao), |(row, col)| {
        0.08 + 0.004 * (row * fixture.nao + col) as Real
    });

    let stage = gxtb_kfock_pre_stage_matrices(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        density.view(),
        one_based_density_column,
        overlap.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_rewrite_ao_fock_matrices(
        working_ao_fock_before.view(),
        &stage,
        density.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_workspace.view(),
        loop_input,
        tail_weight_views.clone(),
        &slot_inputs,
    )
    .unwrap();
    let actual = gxtb_kfock_rewrite_ao_fock_density_overlap_s(
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        &basis,
        tensor.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
    )
    .unwrap();

    assert_ne!(
        expected, working_ao_fock_before,
        "overlap-source line-2541 fixture must exercise the recovered worker rewrite"
    );
    for ((row, col), &expected_value) in expected.indexed_iter() {
        assert_close(
            actual[[row, col]],
            expected_value,
            1.0e-14,
            &format!("overlap-source line-2541 var_710({row},{col})"),
        );
        assert_close(
            stage.source_stage.density_overlap_product[[row, col]],
            stage.source_stage.density_overlap_workspace[[row, col]] * overlap[[row, col]],
            1.0e-14,
            &format!("overlap-source iStack_920 product({row},{col})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_post_density_overlap_matches_bridge() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let nao = fixture.nao;
    let nat = structure.natoms;
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let density_overlap_scratch = Array2::<Real>::from_elem((nao, nao), 2.75);
    let zero_dgemm_workspace_scratch = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.25 + row as Real * 0.05 - col as Real * 0.04
    });
    let source_factor = GxtbKfockSourceFactorDescriptorInput {
        base_offset: 13,
        rows: nao,
        cols: nao,
        row_stride: 7,
        col_stride: 20,
    };
    let mut source_factor_data = vec![-31.0; 220];
    for row in 0..nao {
        for col in 0..nao {
            source_factor_data[source_factor.base_offset
                + row * source_factor.row_stride as usize
                + col * source_factor.col_stride as usize] =
                -0.18 + row as Real * 0.017 + col as Real * 0.023;
        }
    }
    let one_based_density_column = 2;
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.45 + row as Real * 0.031 + col as Real * 0.027
    });
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 2,
        mirror_cursor_start: 4,
    };
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.14,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: 0.03,
            secondary_accumulator: -0.02,
            main_weight: 0.61,
            secondary_weight: -0.37,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::OffDiagonal {
            row_offset_index: 0,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.09,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 1,
                primary_register_index: 0,
                mirror_weight_index: 0,
            },
            main_accumulator: -0.06,
            main_weight: 0.43,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::OffDiagonal {
            row_offset_index: 1,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.19,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 2,
                primary_register_index: 1,
                mirror_weight_index: 1,
            },
            main_accumulator: 0.04,
            main_weight: -0.28,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 1,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.24,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 3,
                primary_register_index: 1,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: -0.01,
            secondary_accumulator: 0.07,
            main_weight: 0.52,
            secondary_weight: 0.33,
        },
    ];
    let tail_primary_weight = array![0.17, -0.21, 0.34, -0.39];
    let tail_diagonal_secondary_weight = array![99.0, 0.26, -0.32];
    let tail_mirror_weight = array![99.0, -0.44, 0.48];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.04 + 0.005 * (row * nao + col) as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.19 + 0.004 * row_shell as Real - 0.003 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.11 + 0.006 * row_atom as Real - 0.005 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for atom_a in 0..nat {
        for local_a in 0..basis.nsh_at[atom_a] {
            for atom_b in 0..nat {
                for local_b in 0..basis.nsh_at[atom_b] {
                    fx_tensor[[local_b, local_a, atom_b, atom_a]] = 0.017 + 0.004 * local_b as Real
                        - 0.003 * local_a as Real
                        + 0.009 * atom_b as Real
                        + 0.006 * atom_a as Real;
                    ri_tensor[[local_b, local_a, atom_b, atom_a]] =
                        -0.014 + 0.005 * local_b as Real + 0.002 * local_a as Real
                            - 0.008 * atom_b as Real
                            + 0.007 * atom_a as Real;
                }
            }
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.29,
        atom_prefactor: 0.16,
        onsite_fx_prefactor: -0.41,
        onsite_ri_prefactor: 0.27,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_data = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_data.push(0.13 + 0.014 * (row + 9 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.85);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 1.15);
    let scatter_target = Array1::from_shape_fn(nao + 3, |index| -2.0 + index as Real);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();
    let post_worker_fields = GxtbKfockPostCluster3WorkerX64DescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        fixed_dim_lower_bound: 6,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
    };
    let post_worker_fixed_index = 7;
    let post_worker_scale = -2.2;
    let mut post_worker_data = Vec::with_capacity(2 * nao * nao);
    for fixed in 0..2 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(0.6 + 0.015 * (row + 11 * col + 100 * fixed) as Real);
            }
        }
    }

    let stage = gxtb_kfock_pre_stage_density_overlap_factor(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        &source_factor_data,
        source_factor,
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_fold3_post_matrices(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        density.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_workspace.view(),
        loop_input,
        tail_weight_views.clone(),
        &slot_inputs,
        &scales,
        exchange_source_data.clone(),
        cluster2_descriptor,
        overlap.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_post_density_overlap_factor(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        &source_factor_data,
        source_factor,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_data,
        cluster2_descriptor,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_ne!(
        expected
            .descriptor_fold
            .working_ao_fock_after_line2541_worker,
        working_ao_fock_before,
        "density/overlap post-worker fixture must exercise line-2541 rewriting"
    );
    assert_ne!(
        expected.post_cluster3_worker_data_after_update, post_worker_data,
        "density/overlap post-worker fixture must exercise fcn.0801667b selected-slice rewriting"
    );
    assert_eq!(actual, expected);

    let mismatched = [
        slot_inputs[1],
        slot_inputs[0],
        slot_inputs[2],
        slot_inputs[3],
    ];
    let err = gxtb_kfock_fold3_post_density_overlap_factor(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        &source_factor_data,
        source_factor,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        GxtbKfockOutlinedWorkerTailWeightViews {
            primary_weight: tail_primary_weight.view(),
            diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
            mirror_weight: tail_mirror_weight.view(),
        },
        &mismatched,
        &scales,
        Vec::new(),
        cluster2_descriptor,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data,
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("branch"),
        "density/overlap post-worker bridge should reject line-2541 branch mismatches before cluster writes: {err}",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_density_overlap_matches_bridge() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.2 + 0.03 * row as Real - 0.02 * col as Real
    });
    let overlap = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.5 + 0.01 * row as Real + 0.02 * col as Real
        } else {
            0.5 + 0.01 * col as Real + 0.02 * row as Real
        }
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((nao, nao), 0.25);
    let zero_dgemm_workspace_scratch = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.15 + 0.04 * row as Real + 0.03 * col as Real
    });
    let source_factor = GxtbKfockSourceFactorDescriptorInput {
        base_offset: 3,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let mut source_factor_data = vec![-13.0; 32];
    for row in 0..nao {
        for col in 0..nao {
            source_factor_data
                [source_factor.base_offset + row + col * source_factor.col_stride as usize] =
                -0.18 + row as Real * 0.017 + col as Real * 0.023;
        }
    }
    let one_based_density_column = 1;
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.45 + row as Real * 0.031 + col as Real * 0.027
    });
    let mut tensor = Array4::zeros((basis.nsh_at[0], basis.nsh_at[0], nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            tensor[[local_b, local_a, 0, 0]] =
                0.017 + 0.004 * local_b as Real - 0.003 * local_a as Real;
        }
    }
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 1,
        mirror_cursor_start: 0,
    };
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.14,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: 0.03,
            secondary_accumulator: -0.02,
            main_weight: 0.61,
            secondary_weight: -0.37,
        },
    ];
    let tail_primary_weight = array![0.17];
    let tail_diagonal_secondary_weight = array![99.0, 0.26];
    let tail_mirror_weight = array![99.0];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.04 + 0.005 * (row * nao + col) as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.19 + 0.004 * row_shell as Real - 0.003 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.11 + 0.006 * row_atom as Real - 0.005 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                0.017 + 0.004 * local_b as Real - 0.003 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                -0.014 + 0.005 * local_b as Real + 0.002 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.29,
        atom_prefactor: 0.16,
        onsite_fx_prefactor: -0.41,
        onsite_ri_prefactor: 0.27,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_data = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_data.push(0.13 + 0.014 * (row + 9 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.85);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 1.15);
    let scatter_target = Array1::from_shape_fn(nao + 3, |index| -2.0 + index as Real);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();

    let stage = gxtb_kfock_pre_stage_density_overlap_factor(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        &source_factor_data,
        source_factor,
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_fold3_matrices(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        density.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_workspace.view(),
        loop_input,
        tail_weight_views.clone(),
        &slot_inputs,
        &scales,
        exchange_source_data.clone(),
        cluster2_descriptor,
        overlap.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_density_overlap_factor(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        &source_factor_data,
        source_factor,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_data,
        cluster2_descriptor,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();

    assert_eq!(actual, expected);
    assert_ne!(
        expected.working_ao_fock_after_line2541_worker, working_ao_fock_before,
        "density/overlap fold fixture must exercise line-2541 rewriting"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_density_overlap_uses_s_factor() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.18 + 0.025 * row as Real - 0.015 * col as Real
    });
    let overlap = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.6 + 0.013 * row as Real + 0.017 * col as Real
        } else {
            0.6 + 0.013 * col as Real + 0.017 * row as Real
        }
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((nao, nao), -0.75);
    let zero_dgemm_workspace_scratch = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.22 - 0.035 * row as Real + 0.045 * col as Real
    });
    let one_based_density_column = 1;
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.37 + row as Real * 0.021 + col as Real * 0.033
    });
    let mut tensor = Array4::zeros((basis.nsh_at[0], basis.nsh_at[0], nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            tensor[[local_b, local_a, 0, 0]] =
                0.021 + 0.005 * local_b as Real - 0.002 * local_a as Real;
        }
    }
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 1,
        mirror_cursor_start: 0,
    };
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: -0.12,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: -0.04,
            secondary_accumulator: 0.03,
            main_weight: 0.57,
            secondary_weight: -0.29,
        },
    ];
    let tail_primary_weight = array![0.19];
    let tail_diagonal_secondary_weight = array![99.0, -0.24];
    let tail_mirror_weight = array![99.0];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.02 + 0.006 * (row * nao + col) as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        -0.17 + 0.006 * row_shell as Real + 0.004 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.09 + 0.003 * row_atom as Real + 0.004 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                0.018 + 0.006 * local_b as Real - 0.004 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                -0.011 + 0.007 * local_b as Real + 0.003 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: 0.31,
        atom_prefactor: -0.14,
        onsite_fx_prefactor: 0.37,
        onsite_ri_prefactor: -0.22,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_data = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_data.push(-0.08 + 0.019 * (row + 7 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), 0.95);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), -1.05);
    let scatter_target = Array1::from_shape_fn(nao + 3, |index| 1.5 - index as Real);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();

    let stage = gxtb_kfock_pre_stage_matrices(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        density.view(),
        one_based_density_column,
        overlap.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_fold3_matrices(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        density.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_workspace.view(),
        loop_input,
        tail_weight_views.clone(),
        &slot_inputs,
        &scales,
        exchange_source_data.clone(),
        cluster2_descriptor,
        overlap.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_density_overlap_s(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_data,
        cluster2_descriptor,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();

    assert_eq!(actual, expected);
    assert_ne!(
        expected.working_ao_fock_after_line2541_worker, working_ao_fock_before,
        "overlap-backed density/overlap fold fixture must exercise line-2541 rewriting"
    );
    for ((row, col), &value) in stage.source_stage.density_overlap_product.indexed_iter() {
        assert_close(
            value,
            stage.source_stage.density_overlap_workspace[[row, col]] * overlap[[row, col]],
            1.0e-14,
            &format!("overlap-backed iStack_920({row},{col})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_density_overlap_complete_uses_s_factor() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.16 + 0.027 * row as Real - 0.011 * col as Real
    });
    let overlap = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.52 + 0.019 * row as Real + 0.014 * col as Real
        } else {
            0.52 + 0.019 * col as Real + 0.014 * row as Real
        }
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((nao, nao), -0.63);
    let zero_dgemm_workspace_scratch = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.18 + 0.031 * row as Real + 0.026 * col as Real
    });
    let one_based_density_column = 1;
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.28 - row as Real * 0.017 + col as Real * 0.029
    });
    let mut tensor = Array4::zeros((basis.nsh_at[0], basis.nsh_at[0], nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            tensor[[local_b, local_a, 0, 0]] =
                0.024 + 0.004 * local_b as Real - 0.003 * local_a as Real;
        }
    }
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 1,
        mirror_cursor_start: 0,
    };
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.16,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: 0.02,
            secondary_accumulator: -0.05,
            main_weight: -0.44,
            secondary_weight: 0.27,
        },
    ];
    let tail_primary_weight = array![0.21];
    let tail_diagonal_secondary_weight = array![99.0, -0.36];
    let tail_mirror_weight = array![99.0];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.04 - 0.008 * row as Real + 0.006 * col as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.15 + 0.005 * row_shell as Real - 0.003 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        -0.04 + 0.002 * row_atom as Real + 0.006 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                0.016 + 0.005 * local_b as Real + 0.004 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                -0.014 + 0.006 * local_b as Real - 0.002 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.26,
        atom_prefactor: 0.18,
        onsite_fx_prefactor: -0.34,
        onsite_ri_prefactor: 0.23,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_data = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_data.push(0.06 - 0.014 * (row + 5 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let cluster2_shell_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        1.3 + 0.04 * row as Real + 0.01 * col as Real
    });
    let cluster2_atom_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        2.3 + 0.05 * row as Real + 0.02 * col as Real
    });
    let cluster2_onsite_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        3.3 + 0.06 * row as Real + 0.03 * col as Real
    });
    let cluster3_shell_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        4.3 + 0.07 * row as Real + 0.04 * col as Real
    });
    let cluster3_atom_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        5.3 + 0.08 * row as Real + 0.05 * col as Real
    });
    let cluster3_onsite_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        6.3 + 0.09 * row as Real + 0.06 * col as Real
    });
    let complete_sources = GxtbKfockHadamardCompleteSourceInputs {
        cluster2_shell_source: cluster2_shell_source.view(),
        cluster2_atom_source: cluster2_atom_source.view(),
        cluster2_onsite_source: cluster2_onsite_source.view(),
        cluster3_shell_source: cluster3_shell_source.view(),
        cluster3_atom_source: cluster3_atom_source.view(),
        cluster3_onsite_source: cluster3_onsite_source.view(),
    };
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.84);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 0.92);
    let scatter_target = Array1::from_shape_fn(nao + 3, |index| -0.7 + index as Real * 0.4);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();

    let stage = gxtb_kfock_pre_stage_matrices(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        density.view(),
        one_based_density_column,
        overlap.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_fold3_matrices_complete(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        density.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_workspace.view(),
        loop_input,
        tail_weight_views.clone(),
        &slot_inputs,
        &scales,
        exchange_source_data.clone(),
        cluster2_descriptor,
        complete_sources,
        overlap.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_density_overlap_s_complete(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_data,
        cluster2_descriptor,
        complete_sources,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();

    assert_eq!(actual, expected);
    assert_ne!(
        expected.working_ao_fock_after_line2541_worker, working_ao_fock_before,
        "overlap-backed complete-late fold fixture must exercise line-2541 rewriting"
    );
    for ((row, col), &value) in stage.source_stage.density_overlap_product.indexed_iter() {
        assert_close(
            value,
            stage.source_stage.density_overlap_workspace[[row, col]] * overlap[[row, col]],
            1.0e-14,
            &format!("complete-late overlap-backed iStack_920({row},{col})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_density_overlap_callsite_sources_match_complete_path() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.11 + 0.021 * row as Real - 0.017 * col as Real
    });
    let overlap = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.48 + 0.013 * row as Real + 0.016 * col as Real
        } else {
            0.48 + 0.013 * col as Real + 0.016 * row as Real
        }
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((nao, nao), -0.42);
    let zero_dgemm_workspace_scratch = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.08 + 0.025 * row as Real + 0.019 * col as Real
    });
    let one_based_density_column = 1;
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.22 - 0.018 * row as Real + 0.027 * col as Real
    });
    let mut tensor = Array4::zeros((basis.nsh_at[0], basis.nsh_at[0], nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            tensor[[local_b, local_a, 0, 0]] =
                0.017 + 0.004 * local_b as Real - 0.002 * local_a as Real;
        }
    }
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 0,
        mirror_cursor_start: 0,
    };
    let empty = Array1::<Real>::zeros(0);
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: empty.view(),
        diagonal_secondary_weight: empty.view(),
        mirror_weight: empty.view(),
    };
    let slot_inputs: Vec<GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput> = Vec::new();
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.06 + 0.012 * row as Real + 0.007 * col as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.14 + 0.006 * row_shell as Real - 0.004 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        -0.03 + 0.005 * row_atom as Real + 0.002 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                0.012 + 0.003 * local_b as Real + 0.005 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                -0.011 + 0.004 * local_b as Real - 0.003 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.24,
        atom_prefactor: 0.17,
        onsite_fx_prefactor: -0.29,
        onsite_ri_prefactor: 0.21,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_data = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_data.push(0.04 - 0.012 * (row + 3 * col) as Real);
        }
    }
    let initial_exchange_source_data = exchange_source_data.clone();
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.58);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 0.77);
    let scatter_target = Array1::from_shape_fn(nao + 2, |index| -0.3 + index as Real * 0.31);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();

    let callsite_sources =
        gxtb_kfock_hadamard_sources_from_density_overlap(density.view(), overlap.view()).unwrap();
    let complete_sources = gxtb_kfock_complete_sources_from_callsite(&callsite_sources).unwrap();
    let expected = gxtb_kfock_fold3_density_overlap_s_complete(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views.clone(),
        &slot_inputs,
        &scales,
        exchange_source_data.clone(),
        cluster2_descriptor,
        complete_sources,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_density_overlap_s_callsite(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_data,
        cluster2_descriptor,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();

    assert_eq!(actual, expected);
    assert_ne!(
        actual.dense_exchange_product_after_cluster3_hadamard,
        actual.dense_exchange_product_after_cluster2_zero,
        "callsite source-family fold must exercise cluster-3 P source ownership"
    );
    assert_ne!(
        actual.exchange_source_after_cluster2_copy, initial_exchange_source_data,
        "callsite source-family fold must exercise cluster-2 source copyback"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_post_density_overlap_callsite_sources_match_complete_path() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.15 + 0.019 * row as Real + 0.014 * col as Real
    });
    let overlap = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.45 + 0.015 * row as Real + 0.011 * col as Real
        } else {
            0.45 + 0.015 * col as Real + 0.011 * row as Real
        }
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((nao, nao), 0.34);
    let zero_dgemm_workspace_scratch = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.12 - 0.021 * row as Real + 0.016 * col as Real
    });
    let one_based_density_column = 1;
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.26 + 0.017 * row as Real - 0.023 * col as Real
    });
    let mut tensor = Array4::zeros((basis.nsh_at[0], basis.nsh_at[0], nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            tensor[[local_b, local_a, 0, 0]] =
                0.015 + 0.003 * local_b as Real - 0.004 * local_a as Real;
        }
    }
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 0,
        mirror_cursor_start: 0,
    };
    let empty = Array1::<Real>::zeros(0);
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: empty.view(),
        diagonal_secondary_weight: empty.view(),
        mirror_weight: empty.view(),
    };
    let slot_inputs: Vec<GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput> = Vec::new();
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.09 - 0.006 * row as Real + 0.008 * col as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.13 + 0.007 * row_shell as Real - 0.005 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        -0.02 + 0.004 * row_atom as Real + 0.003 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                -0.016 + 0.004 * local_b as Real + 0.006 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                0.013 - 0.005 * local_b as Real + 0.002 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: 0.27,
        atom_prefactor: -0.19,
        onsite_fx_prefactor: 0.33,
        onsite_ri_prefactor: -0.22,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_data = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_data.push(-0.05 + 0.013 * (row + 5 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), 0.51);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), -0.67);
    let scatter_target = Array1::from_shape_fn(nao + 2, |index| 0.2 + index as Real * 0.29);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();
    let post_worker_fields = GxtbKfockPostCluster3WorkerX64DescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        fixed_dim_lower_bound: 2,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
    };
    let post_worker_fixed_index = 3;
    let post_worker_scale = 1.4;
    let mut post_worker_data = Vec::with_capacity(2 * nao * nao);
    for fixed in 0..2 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(0.18 - 0.011 * (row + 11 * col + 100 * fixed) as Real);
            }
        }
    }

    let callsite_sources =
        gxtb_kfock_hadamard_sources_from_density_overlap(density.view(), overlap.view()).unwrap();
    let complete_sources = gxtb_kfock_complete_sources_from_callsite(&callsite_sources).unwrap();
    let expected = gxtb_kfock_fold3_post_density_overlap_s_complete(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views.clone(),
        &slot_inputs,
        &scales,
        exchange_source_data.clone(),
        cluster2_descriptor,
        complete_sources,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_post_density_overlap_s_callsite(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_data,
        cluster2_descriptor,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_eq!(actual, expected);
    assert_ne!(
        actual.post_cluster3_worker_data_after_update, post_worker_data,
        "callsite source-family post-worker fold must exercise fcn.0801667b selected-slice rewriting"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_post_density_overlap_complete_uses_s_factor() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.12 + 0.021 * row as Real + 0.013 * col as Real
    });
    let overlap = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.47 + 0.018 * row as Real + 0.012 * col as Real
        } else {
            0.47 + 0.018 * col as Real + 0.012 * row as Real
        }
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((nao, nao), 0.57);
    let zero_dgemm_workspace_scratch = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.19 - 0.023 * row as Real + 0.017 * col as Real
    });
    let one_based_density_column = 1;
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.33 + row as Real * 0.019 - col as Real * 0.026
    });
    let mut tensor = Array4::zeros((basis.nsh_at[0], basis.nsh_at[0], nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            tensor[[local_b, local_a, 0, 0]] =
                0.018 + 0.005 * local_b as Real - 0.004 * local_a as Real;
        }
    }
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 1,
        mirror_cursor_start: 0,
    };
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: -0.21,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: 0.06,
            secondary_accumulator: -0.02,
            main_weight: 0.48,
            secondary_weight: -0.34,
        },
    ];
    let tail_primary_weight = array![-0.24];
    let tail_diagonal_secondary_weight = array![99.0, 0.39];
    let tail_mirror_weight = array![99.0];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.13 - 0.005 * row as Real + 0.007 * col as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.16 + 0.004 * row_shell as Real - 0.009 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        -0.09 + 0.006 * row_atom as Real + 0.003 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                -0.021 + 0.004 * local_b as Real + 0.006 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                0.017 - 0.003 * local_b as Real + 0.005 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: 0.31,
        atom_prefactor: -0.2,
        onsite_fx_prefactor: 0.37,
        onsite_ri_prefactor: -0.25,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_data = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_data.push(-0.09 + 0.015 * (row + 7 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let cluster2_shell_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -1.4 + 0.05 * row as Real + 0.01 * col as Real
    });
    let cluster2_atom_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -2.4 + 0.06 * row as Real + 0.02 * col as Real
    });
    let cluster2_onsite_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -3.4 + 0.07 * row as Real + 0.03 * col as Real
    });
    let cluster3_shell_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        1.4 + 0.08 * row as Real + 0.04 * col as Real
    });
    let cluster3_atom_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        2.4 + 0.09 * row as Real + 0.05 * col as Real
    });
    let cluster3_onsite_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        3.4 + 0.10 * row as Real + 0.06 * col as Real
    });
    let complete_sources = GxtbKfockHadamardCompleteSourceInputs {
        cluster2_shell_source: cluster2_shell_source.view(),
        cluster2_atom_source: cluster2_atom_source.view(),
        cluster2_onsite_source: cluster2_onsite_source.view(),
        cluster3_shell_source: cluster3_shell_source.view(),
        cluster3_atom_source: cluster3_atom_source.view(),
        cluster3_onsite_source: cluster3_onsite_source.view(),
    };
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), 0.78);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), -0.86);
    let scatter_target = Array1::from_shape_fn(nao + 3, |index| 0.4 + index as Real * 0.35);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();
    let post_worker_fields = GxtbKfockPostCluster3WorkerX64DescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        fixed_dim_lower_bound: 2,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
    };
    let post_worker_fixed_index = 3;
    let post_worker_scale = 1.6;
    let mut post_worker_data = Vec::with_capacity(2 * nao * nao);
    for fixed in 0..2 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(-0.27 + 0.014 * (row + 13 * col + 100 * fixed) as Real);
            }
        }
    }

    let stage = gxtb_kfock_pre_stage_matrices(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        density.view(),
        one_based_density_column,
        overlap.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_fold3_post_matrices_complete(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        density.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_workspace.view(),
        loop_input,
        tail_weight_views.clone(),
        &slot_inputs,
        &scales,
        exchange_source_data.clone(),
        cluster2_descriptor,
        complete_sources,
        overlap.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_post_density_overlap_s_complete(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_data,
        cluster2_descriptor,
        complete_sources,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_eq!(actual, expected);
    assert_ne!(
        actual.post_cluster3_worker_data_after_update, post_worker_data,
        "overlap-backed complete-late post-worker fixture must exercise fcn.0801667b selected-slice rewriting"
    );
    for ((row, col), &value) in stage.source_stage.density_overlap_product.indexed_iter() {
        assert_close(
            value,
            stage.source_stage.density_overlap_workspace[[row, col]] * overlap[[row, col]],
            1.0e-14,
            &format!("complete-late post-worker overlap-backed iStack_920({row},{col})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_post_density_overlap_complete_x64_uses_s_factor() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.18 - 0.024 * row as Real + 0.016 * col as Real
    });
    let overlap = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.43 + 0.014 * row as Real + 0.019 * col as Real
        } else {
            0.43 + 0.014 * col as Real + 0.019 * row as Real
        }
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((nao, nao), -0.29);
    let zero_dgemm_workspace_scratch = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.22 + 0.015 * row as Real - 0.018 * col as Real
    });
    let one_based_density_column = 1;
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.36 - row as Real * 0.021 + col as Real * 0.017
    });
    let mut tensor = Array4::zeros((basis.nsh_at[0], basis.nsh_at[0], nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            tensor[[local_b, local_a, 0, 0]] =
                -0.015 + 0.006 * local_b as Real + 0.004 * local_a as Real;
        }
    }
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 1,
        mirror_cursor_start: 0,
    };
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.18,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: -0.03,
            secondary_accumulator: 0.07,
            main_weight: -0.45,
            secondary_weight: 0.31,
        },
    ];
    let tail_primary_weight = array![0.26];
    let tail_diagonal_secondary_weight = array![99.0, -0.42];
    let tail_mirror_weight = array![99.0];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.05 + 0.008 * row as Real - 0.003 * col as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        -0.18 + 0.006 * row_shell as Real + 0.004 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.08 - 0.002 * row_atom as Real + 0.005 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                0.019 - 0.005 * local_b as Real + 0.003 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                -0.016 + 0.004 * local_b as Real - 0.006 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.27,
        atom_prefactor: 0.17,
        onsite_fx_prefactor: -0.33,
        onsite_ri_prefactor: 0.21,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_data = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_data.push(0.07 - 0.012 * (row + 6 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let cluster2_shell_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        1.7 + 0.04 * row as Real + 0.01 * col as Real
    });
    let cluster2_atom_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        2.7 + 0.05 * row as Real + 0.02 * col as Real
    });
    let cluster2_onsite_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        3.7 + 0.06 * row as Real + 0.03 * col as Real
    });
    let cluster3_shell_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -1.7 + 0.07 * row as Real + 0.04 * col as Real
    });
    let cluster3_atom_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -2.7 + 0.08 * row as Real + 0.05 * col as Real
    });
    let cluster3_onsite_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -3.7 + 0.09 * row as Real + 0.06 * col as Real
    });
    let complete_sources = GxtbKfockHadamardCompleteSourceInputs {
        cluster2_shell_source: cluster2_shell_source.view(),
        cluster2_atom_source: cluster2_atom_source.view(),
        cluster2_onsite_source: cluster2_onsite_source.view(),
        cluster3_shell_source: cluster3_shell_source.view(),
        cluster3_atom_source: cluster3_atom_source.view(),
        cluster3_onsite_source: cluster3_onsite_source.view(),
    };
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.71);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 0.83);
    let scatter_target = Array1::from_shape_fn(nao + 2, |index| -1.1 + index as Real * 0.55);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();
    let full_fields = GxtbKfockPostCluster3WorkerX64FullDescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        second_dim_lower_bound: 10,
        fixed_dim_lower_bound: 4,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
        diagonal_lower_bound: 5,
    };
    let fixed_index = 7;
    let post_worker_scale = -1.5;
    let mut post_worker_data = Vec::with_capacity(4 * nao * nao);
    for fixed in 0..4 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(0.22 + 0.016 * (row + 12 * col + 100 * fixed) as Real);
            }
        }
    }

    let stage = gxtb_kfock_pre_stage_matrices(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        density.view(),
        one_based_density_column,
        overlap.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_fold3_post_matrices_complete_x64(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        density.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_workspace.view(),
        loop_input,
        tail_weight_views.clone(),
        &slot_inputs,
        &scales,
        exchange_source_data.clone(),
        cluster2_descriptor,
        complete_sources,
        overlap.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        fixed_index,
        full_fields,
        post_worker_scale,
    )
    .unwrap();
    assert_eq!(
        expected
            .post_cluster3_worker_descriptor
            .base_offset_adjustment,
        -40,
        "test fixture must exercise recovered full-x64 lower-bound adjustment"
    );
    let actual = gxtb_kfock_fold3_post_density_overlap_s_complete_x64(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_data,
        cluster2_descriptor,
        complete_sources,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        fixed_index,
        full_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_eq!(actual, expected);
    assert_ne!(
        actual.post_cluster3_worker_data_after_update, post_worker_data,
        "overlap-backed complete-late full-x64 post-worker fixture must exercise fcn.0801667b selected-slice rewriting"
    );
    for ((row, col), &value) in stage.source_stage.density_overlap_product.indexed_iter() {
        assert_close(
            value,
            stage.source_stage.density_overlap_workspace[[row, col]] * overlap[[row, col]],
            1.0e-14,
            &format!("complete-late full-x64 overlap-backed iStack_920({row},{col})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_post_density_overlap_callsite_sources_x64_match_complete_path() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.14 - 0.018 * row as Real + 0.012 * col as Real
    });
    let overlap = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.41 + 0.016 * row as Real + 0.013 * col as Real
        } else {
            0.41 + 0.016 * col as Real + 0.013 * row as Real
        }
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((nao, nao), -0.24);
    let zero_dgemm_workspace_scratch = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.11 + 0.017 * row as Real - 0.014 * col as Real
    });
    let one_based_density_column = 1;
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.31 - 0.022 * row as Real + 0.015 * col as Real
    });
    let mut tensor = Array4::zeros((basis.nsh_at[0], basis.nsh_at[0], nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            tensor[[local_b, local_a, 0, 0]] =
                -0.013 + 0.005 * local_b as Real + 0.003 * local_a as Real;
        }
    }
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 0,
        mirror_cursor_start: 0,
    };
    let empty = Array1::<Real>::zeros(0);
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: empty.view(),
        diagonal_secondary_weight: empty.view(),
        mirror_weight: empty.view(),
    };
    let slot_inputs: Vec<GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput> = Vec::new();
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.08 + 0.007 * row as Real - 0.004 * col as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        -0.15 + 0.005 * row_shell as Real + 0.006 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.06 - 0.003 * row_atom as Real + 0.004 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                0.017 - 0.004 * local_b as Real + 0.002 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                -0.015 + 0.003 * local_b as Real - 0.005 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.25,
        atom_prefactor: 0.16,
        onsite_fx_prefactor: -0.31,
        onsite_ri_prefactor: 0.19,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_data = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_data.push(0.06 - 0.011 * (row + 4 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.64);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 0.79);
    let scatter_target = Array1::from_shape_fn(nao + 2, |index| -0.6 + index as Real * 0.41);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();
    let full_fields = GxtbKfockPostCluster3WorkerX64FullDescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        second_dim_lower_bound: 10,
        fixed_dim_lower_bound: 4,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
        diagonal_lower_bound: 5,
    };
    let fixed_index = 7;
    let post_worker_scale = -1.35;
    let mut post_worker_data = Vec::with_capacity(4 * nao * nao);
    for fixed in 0..4 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(0.19 + 0.013 * (row + 9 * col + 100 * fixed) as Real);
            }
        }
    }

    let callsite_sources =
        gxtb_kfock_hadamard_sources_from_density_overlap(density.view(), overlap.view()).unwrap();
    let complete_sources = gxtb_kfock_complete_sources_from_callsite(&callsite_sources).unwrap();
    let expected = gxtb_kfock_fold3_post_density_overlap_s_complete_x64(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views.clone(),
        &slot_inputs,
        &scales,
        exchange_source_data.clone(),
        cluster2_descriptor,
        complete_sources,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        fixed_index,
        full_fields,
        post_worker_scale,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_post_density_overlap_s_callsite_x64(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_data,
        cluster2_descriptor,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        fixed_index,
        full_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_eq!(
        actual
            .post_cluster3_worker_descriptor
            .base_offset_adjustment,
        -40,
        "callsite source-family full-x64 path must preserve lower-bound adjustment"
    );
    assert_eq!(actual, expected);
    assert_ne!(
        actual.post_cluster3_worker_data_after_update, post_worker_data,
        "callsite source-family full-x64 post-worker fixture must exercise selected-slice rewriting"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_dense_handoff_density_overlap_callsite_sources_x64_matches_two_step_path() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.16 - 0.019 * row as Real + 0.014 * col as Real
    });
    let overlap = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.44 + 0.015 * row as Real + 0.017 * col as Real
        } else {
            0.44 + 0.015 * col as Real + 0.017 * row as Real
        }
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((nao, nao), -0.31);
    let zero_dgemm_workspace_scratch = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.09 + 0.016 * row as Real - 0.012 * col as Real
    });
    let one_based_density_column = 1;
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.28 - 0.019 * row as Real + 0.013 * col as Real
    });
    let mut tensor = Array4::zeros((basis.nsh_at[0], basis.nsh_at[0], nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            tensor[[local_b, local_a, 0, 0]] =
                -0.014 + 0.004 * local_b as Real + 0.002 * local_a as Real;
        }
    }
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 0,
        mirror_cursor_start: 0,
    };
    let empty = Array1::<Real>::zeros(0);
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: empty.view(),
        diagonal_secondary_weight: empty.view(),
        mirror_weight: empty.view(),
    };
    let slot_inputs: Vec<GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput> = Vec::new();
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.04 + 0.006 * row as Real - 0.005 * col as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        -0.13 + 0.004 * row_shell as Real + 0.005 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.05 - 0.002 * row_atom as Real + 0.003 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                0.015 - 0.003 * local_b as Real + 0.002 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                -0.013 + 0.002 * local_b as Real - 0.004 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.23,
        atom_prefactor: 0.14,
        onsite_fx_prefactor: -0.29,
        onsite_ri_prefactor: 0.17,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_data = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_data.push(0.05 - 0.01 * (row + 3 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let post_cluster3_product_scratch = Array2::from_elem((nao, nao), -0.61);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 0.74);
    let scatter_target = Array1::from_shape_fn(nao + 2, |index| -0.5 + index as Real * 0.37);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();
    let full_fields = GxtbKfockPostCluster3WorkerX64FullDescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        second_dim_lower_bound: 10,
        fixed_dim_lower_bound: 4,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
        diagonal_lower_bound: 5,
    };
    let fixed_index = 7;
    let post_worker_scale = -1.25;
    let mut post_worker_data = Vec::with_capacity(4 * nao * nao);
    for fixed in 0..4 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(0.17 + 0.012 * (row + 8 * col + 100 * fixed) as Real);
            }
        }
    }
    let dense_exchange_product_scratch = Array2::<Real>::from_elem((nao, nao), 0.93);
    let final_worker_scale = 0.75;

    let source_stage = gxtb_kfock_stage_density_overlap_s(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected_post_worker = gxtb_kfock_fold3_post_density_overlap_s_callsite_x64(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views.clone(),
        &slot_inputs,
        &scales,
        exchange_source_data.clone(),
        cluster2_descriptor,
        post_cluster3_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        fixed_index,
        full_fields,
        post_worker_scale,
    )
    .unwrap();
    let expected_handoff = gxtb_kfock_dense_handoff_fold3_post_sym(
        overlap.view(),
        &source_stage,
        &expected_post_worker,
        post_cluster3_product_scratch.view(),
        &scatter_indices,
        final_worker_scale,
    )
    .unwrap();

    let actual = gxtb_kfock_dense_handoff_density_overlap_s_callsite_x64_sym(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_data,
        cluster2_descriptor,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data,
        fixed_index,
        full_fields,
        post_worker_scale,
        dense_exchange_product_scratch.view(),
        final_worker_scale,
    )
    .unwrap();

    assert_eq!(actual.post_worker_fold, expected_post_worker);
    assert_matrix_close(
        actual.ao_cache_handoff.before_final_symmetrization.view(),
        expected_handoff.before_final_symmetrization.view(),
        1.0e-14,
        "callsite-source-family full-x64 dense-exchange handoff before final symmetrization",
    );
    assert_matrix_close(
        actual.ao_cache_handoff.final_cache.view(),
        expected_handoff.final_cache.view(),
        1.0e-14,
        "callsite-source-family full-x64 dense-exchange handoff after final symmetrization",
    );
    assert_ne!(
        actual.ao_cache_handoff.before_final_symmetrization,
        actual
            .post_worker_fold
            .descriptor_fold
            .cluster3_post
            .two_sided_overlap_product,
        "dense-exchange handoff must apply the reviewed late AO-cache mutation after the product-source owner"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_post_density_overlap_uses_s_factor() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.14 + 0.031 * row as Real + 0.019 * col as Real
    });
    let overlap = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.55 + 0.015 * row as Real + 0.021 * col as Real
        } else {
            0.55 + 0.015 * col as Real + 0.021 * row as Real
        }
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((nao, nao), 0.42);
    let zero_dgemm_workspace_scratch = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.31 + 0.025 * row as Real - 0.029 * col as Real
    });
    let one_based_density_column = 1;
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.27 - row as Real * 0.017 + col as Real * 0.023
    });
    let mut tensor = Array4::zeros((basis.nsh_at[0], basis.nsh_at[0], nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            tensor[[local_b, local_a, 0, 0]] =
                -0.016 + 0.004 * local_b as Real + 0.003 * local_a as Real;
        }
    }
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 1,
        mirror_cursor_start: 0,
    };
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.16,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: 0.05,
            secondary_accumulator: -0.01,
            main_weight: -0.49,
            secondary_weight: 0.33,
        },
    ];
    let tail_primary_weight = array![-0.18];
    let tail_diagonal_secondary_weight = array![99.0, 0.27];
    let tail_mirror_weight = array![99.0];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.09 - 0.004 * (row * nao + col) as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.12 - 0.005 * row_shell as Real + 0.007 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        -0.07 + 0.002 * row_atom as Real - 0.003 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                0.013 + 0.005 * local_b as Real + 0.002 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                -0.019 + 0.003 * local_b as Real - 0.004 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.28,
        atom_prefactor: 0.19,
        onsite_fx_prefactor: -0.36,
        onsite_ri_prefactor: 0.24,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_data = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_data.push(0.11 - 0.016 * (row + 5 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.64);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 0.73);
    let scatter_target = Array1::from_shape_fn(nao + 3, |index| -1.2 + index as Real * 0.5);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();
    let post_worker_fields = GxtbKfockPostCluster3WorkerX64DescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        fixed_dim_lower_bound: 3,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
    };
    let post_worker_fixed_index = 4;
    let post_worker_scale = 1.7;
    let mut post_worker_data = Vec::with_capacity(2 * nao * nao);
    for fixed in 0..2 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(-0.4 + 0.012 * (row + 13 * col + 100 * fixed) as Real);
            }
        }
    }

    let stage = gxtb_kfock_pre_stage_matrices(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        density.view(),
        one_based_density_column,
        overlap.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_fold3_post_matrices(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        density.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_workspace.view(),
        loop_input,
        tail_weight_views.clone(),
        &slot_inputs,
        &scales,
        exchange_source_data.clone(),
        cluster2_descriptor,
        overlap.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_post_density_overlap_s(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_data,
        cluster2_descriptor,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_eq!(actual, expected);
    assert_ne!(
        expected
            .descriptor_fold
            .working_ao_fock_after_line2541_worker,
        working_ao_fock_before,
        "overlap-backed post-worker fold fixture must exercise line-2541 rewriting"
    );
    assert_ne!(
        expected.post_cluster3_worker_data_after_update, post_worker_data,
        "overlap-backed post-worker fold fixture must exercise fcn.0801667b selected-slice rewriting"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_post_density_overlap_s_factor_x64_matches_bridge() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.21 - 0.022 * row as Real + 0.018 * col as Real
    });
    let overlap = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.48 + 0.019 * row as Real + 0.011 * col as Real
        } else {
            0.48 + 0.019 * col as Real + 0.011 * row as Real
        }
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((nao, nao), -0.33);
    let zero_dgemm_workspace_scratch = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.37 + 0.018 * row as Real - 0.026 * col as Real
    });
    let one_based_density_column = 1;
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.52 + row as Real * 0.024 - col as Real * 0.015
    });
    let mut tensor = Array4::zeros((basis.nsh_at[0], basis.nsh_at[0], nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            tensor[[local_b, local_a, 0, 0]] =
                0.014 - 0.003 * local_b as Real + 0.005 * local_a as Real;
        }
    }
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 1,
        mirror_cursor_start: 0,
    };
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: -0.18,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: -0.02,
            secondary_accumulator: 0.04,
            main_weight: 0.51,
            secondary_weight: -0.35,
        },
    ];
    let tail_primary_weight = array![0.22];
    let tail_diagonal_secondary_weight = array![99.0, -0.31];
    let tail_mirror_weight = array![99.0];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.07 + 0.003 * (row * nao + col) as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        -0.13 + 0.008 * row_shell as Real - 0.006 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.05 - 0.004 * row_atom as Real + 0.002 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                -0.017 + 0.006 * local_b as Real + 0.003 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                0.015 - 0.004 * local_b as Real + 0.005 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: 0.26,
        atom_prefactor: -0.21,
        onsite_fx_prefactor: 0.34,
        onsite_ri_prefactor: -0.17,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_data = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_data.push(-0.12 + 0.011 * (row + 6 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), 0.88);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), -0.92);
    let scatter_target = Array1::from_shape_fn(nao + 3, |index| 2.0 - index as Real * 0.4);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();
    let post_worker_fields = GxtbKfockPostCluster3WorkerX64FullDescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        second_dim_lower_bound: 10,
        fixed_dim_lower_bound: 4,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
        diagonal_lower_bound: 5,
    };
    let post_worker_fixed_index = 7;
    let post_worker_scale = -1.9;
    let mut post_worker_data = Vec::with_capacity(4 * nao * nao);
    for fixed in 0..4 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(0.25 + 0.013 * (row + 17 * col + 100 * fixed) as Real);
            }
        }
    }

    let stage = gxtb_kfock_pre_stage_matrices(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        density.view(),
        one_based_density_column,
        overlap.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_fold3_post_matrices_x64(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        density.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_workspace.view(),
        loop_input,
        tail_weight_views.clone(),
        &slot_inputs,
        &scales,
        exchange_source_data.clone(),
        cluster2_descriptor,
        overlap.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_post_density_overlap_s_x64(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_data,
        cluster2_descriptor,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data,
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_eq!(actual, expected);
    assert_eq!(
        actual
            .post_cluster3_worker_descriptor
            .base_offset_adjustment,
        -40,
        "overlap-backed full-field bridge must preserve recovered 0x408/0x3f0 adjustment"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_post_density_overlap_x64_matches_bridge() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.2 + 0.03 * row as Real - 0.02 * col as Real
    });
    let overlap = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.5 + 0.01 * row as Real + 0.02 * col as Real
        } else {
            0.5 + 0.01 * col as Real + 0.02 * row as Real
        }
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((nao, nao), 0.25);
    let zero_dgemm_workspace_scratch = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.15 + 0.04 * row as Real + 0.03 * col as Real
    });
    let source_factor = GxtbKfockSourceFactorDescriptorInput {
        base_offset: 3,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let mut source_factor_data = vec![-13.0; 32];
    for row in 0..nao {
        for col in 0..nao {
            source_factor_data
                [source_factor.base_offset + row + col * source_factor.col_stride as usize] =
                -0.18 + row as Real * 0.017 + col as Real * 0.023;
        }
    }
    let one_based_density_column = 1;
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.45 + row as Real * 0.031 + col as Real * 0.027
    });
    let mut tensor = Array4::zeros((basis.nsh_at[0], basis.nsh_at[0], nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            tensor[[local_b, local_a, 0, 0]] =
                0.017 + 0.004 * local_b as Real - 0.003 * local_a as Real;
        }
    }
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 1,
        mirror_cursor_start: 0,
    };
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.14,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: 0.03,
            secondary_accumulator: -0.02,
            main_weight: 0.61,
            secondary_weight: -0.37,
        },
    ];
    let tail_primary_weight = array![0.17];
    let tail_diagonal_secondary_weight = array![99.0, 0.26];
    let tail_mirror_weight = array![99.0];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.04 + 0.005 * (row * nao + col) as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.19 + 0.004 * row_shell as Real - 0.003 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.11 + 0.006 * row_atom as Real - 0.005 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                0.017 + 0.004 * local_b as Real - 0.003 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                -0.014 + 0.005 * local_b as Real + 0.002 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.29,
        atom_prefactor: 0.16,
        onsite_fx_prefactor: -0.41,
        onsite_ri_prefactor: 0.27,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_data = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_data.push(0.13 + 0.014 * (row + 9 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.85);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 1.15);
    let scatter_target = Array1::from_shape_fn(nao + 3, |index| -2.0 + index as Real);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();
    let post_worker_fields = GxtbKfockPostCluster3WorkerX64FullDescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        second_dim_lower_bound: 10,
        fixed_dim_lower_bound: 4,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
        diagonal_lower_bound: 5,
    };
    let post_worker_fixed_index = 7;
    let post_worker_scale = -2.2;
    let mut post_worker_data = Vec::with_capacity(4 * nao * nao);
    for fixed in 0..4 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(0.6 + 0.015 * (row + 11 * col + 100 * fixed) as Real);
            }
        }
    }

    let stage = gxtb_kfock_pre_stage_density_overlap_factor(
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        &source_factor_data,
        source_factor,
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_fold3_post_matrices_x64(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        density.view(),
        current_exchange_source.view(),
        stage.source_stage.density_overlap_workspace.view(),
        loop_input,
        tail_weight_views.clone(),
        &slot_inputs,
        &scales,
        exchange_source_data.clone(),
        cluster2_descriptor,
        overlap.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_post_density_overlap_factor_x64(
        &basis,
        working_ao_fock_before.view(),
        density.view(),
        overlap.view(),
        density_overlap_scratch.view(),
        one_based_density_column,
        &source_factor_data,
        source_factor,
        zero_dgemm_workspace_scratch.view(),
        current_exchange_source.view(),
        tensor.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_data,
        cluster2_descriptor,
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_eq!(actual, expected);
    assert_ne!(
        expected
            .descriptor_fold
            .working_ao_fock_after_line2541_worker,
        working_ao_fock_before,
        "density full-field fixture must exercise line-2541 rewriting"
    );
    assert_eq!(
        actual
            .post_cluster3_worker_descriptor
            .base_offset_adjustment,
        -40,
        "density full-field bridge must preserve recovered 0x408/0x3f0 adjustment"
    );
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
        0.039_991_1,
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
        0.15 * 0.039_991_1,
        1.0e-16,
        "O Lambda(px,py) = alpha * Lambda0(p,p')",
    );
    assert_close(
        lambda[[2, 2]],
        0.15 * 0.039_991_1,
        1.0e-16,
        "O Lambda(py,py) uses shell-resolved p,p' channel for SI Eq. 155",
    );
    assert_close(lambda[[0, 0]], 0.0, 0.0, "O Lambda(s,s)");
}

#[test]
fn ofx_dense_fock_default_constructor_uses_released_onecenter_table() {
    let structure =
        Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
    let basis = single_atom_sp_basis();
    let expected = gxtb_ofx_lambda_from_onecenter_table(&structure, &basis, 0.15).unwrap();

    let direct =
        gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
            .unwrap();

    assert_close(
        direct.lambda()[[0, 1]],
        expected[[0, 1]],
        1.0e-16,
        "direct dense OFX Lambda with recovered g-xTB defaults",
    );

    let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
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
        (0, 1, 0.136_725_0),
        (1, 2, 0.207_923_4),
        (2, 3, 0.227_001_2),
        (3, 0, 0.064_852_5),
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
    let parameters = gxtb::exchange::mulliken::Kernel {
        fock_exchange_fraction: 0.22,
        range_separation: 0.35,
        screening_intercept: 0.44,
        screening_reference_distance_slope: 0.07,
        radial_power: 1.0,
    };

    let expected_gamma =
        gxtb_mfx_ao_gamma_from_tables(&structure, &basis, reference_distances.view(), parameters)
            .unwrap();

    let direct = gxtb::exchange::mulliken::Fock::from_gxtb_tables(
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

    let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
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
fn mfx_dense_fock_default_constructor_uses_released_gxtb_r0_and_kernel() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let reference_distances = gxtb_mfx_reference_distances_from_tables(&structure).unwrap();
    let parameters = gxtb::exchange::mulliken::Kernel::gxtb_2025_defaults();
    let expected_gamma =
        gxtb_mfx_ao_gamma_from_tables(&structure, &basis, reference_distances.view(), parameters)
            .unwrap();

    let direct =
        gxtb::exchange::mulliken::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
            .unwrap();

    assert_close(
        direct.gamma()[[1, 4]],
        expected_gamma[[1, 4]],
        1.0e-15,
        "direct dense MFX gamma with recovered g-xTB defaults",
    );

    let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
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
#[cfg(feature = "diagnostic-tests")]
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
#[cfg(feature = "diagnostic-tests")]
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_onsite_fx_source_fields_match_released_descriptor_triples() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let density_column_source = Array2::from_shape_fn((basis.nao, 3), |(row, col)| {
        0.1 + (row as Real) * 0.25 - (col as Real) * 0.5
    });
    let density_overlap_diagonal_source = Array2::from_shape_fn((basis.nao, 3), |(row, col)| {
        -0.2 + (row as Real) * 0.4 + (col as Real) * 0.125
    });
    let product_row_sum_source = Array2::from_shape_fn((basis.nao, 3), |(row, col)| {
        0.7 - (row as Real) * 0.1 + (col as Real) * 0.3
    });

    let fields = gxtb_get_kfock_onsite_fx_source_fields(
        density_column_source.view(),
        density_overlap_diagonal_source.view(),
        product_row_sum_source.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    let mut expected_520 = Array2::zeros(density_column_source.dim());
    let mut expected_580 = Array2::zeros(density_overlap_diagonal_source.dim());
    let mut expected_5e0 = Array2::zeros(product_row_sum_source.dim());
    gxtb_source_field_onsite_fx_symv_columns(
        &mut expected_520,
        density_column_source.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    gxtb_source_field_onsite_fx_symv_columns(
        &mut expected_580,
        density_overlap_diagonal_source.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    gxtb_source_field_onsite_fx_symv_columns(
        &mut expected_5e0,
        product_row_sum_source.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for ((row, col), &value) in fields.onsite_fx_density_column.indexed_iter() {
        assert_close(
            value,
            expected_520[[row, col]],
            1.0e-15,
            &format!("line 1529 iStack_800 -> iStack_520 source field ({row},{col})"),
        );
    }
    for ((row, col), &value) in fields.onsite_fx_density_overlap_diagonal.indexed_iter() {
        assert_close(
            value,
            expected_580[[row, col]],
            1.0e-15,
            &format!("line 1582 iStack_860 -> iStack_580 source field ({row},{col})"),
        );
    }
    for ((row, col), &value) in fields.onsite_fx_product_row_sum.indexed_iter() {
        assert_close(
            value,
            expected_5e0[[row, col]],
            1.0e-15,
            &format!("line 2505 iStack_8c0 -> iStack_5e0 source field ({row},{col})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_density_current_column_source_matches_line_1529_copy() {
    let density_source_matrix = array![
        [0.1, -0.2, 0.3],
        [1.4, 1.5, -1.6],
        [-2.7, 2.8, 2.9],
        [3.1, -3.2, 3.3]
    ];

    let source =
        gxtb_get_kfock_density_current_column_source(density_source_matrix.view(), 2).unwrap();

    assert_eq!(source.len(), density_source_matrix.nrows());
    for row in 0..density_source_matrix.nrows() {
        assert_close(
            source[row],
            density_source_matrix[[row, 1]],
            0.0,
            &format!("x64 get_kfock line 1529 iStack_800 source row {row}"),
        );
    }

    assert!(gxtb_get_kfock_density_current_column_source(density_source_matrix.view(), 0).is_err());
    assert!(gxtb_get_kfock_density_current_column_source(density_source_matrix.view(), 4).is_err());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_density_overlap_diagonal_source_matches_line_1582_copy() {
    let density_overlap_source_matrix = array![
        [0.11, -0.12, 0.13, 0.14],
        [-1.21, 1.22, -1.23, 1.24],
        [2.31, -2.32, 2.33, -2.34],
        [-3.41, 3.42, -3.43, 3.44]
    ];

    let source =
        gxtb_get_kfock_density_overlap_diagonal_source(density_overlap_source_matrix.view())
            .unwrap();

    assert_eq!(source.len(), density_overlap_source_matrix.nrows());
    for index in 0..density_overlap_source_matrix.nrows() {
        assert_close(
            source[index],
            density_overlap_source_matrix[[index, index]],
            0.0,
            &format!("x64 get_kfock line 1582 iStack_860 source diagonal {index}"),
        );
    }

    let nonsquare = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
    assert!(gxtb_get_kfock_density_overlap_diagonal_source(nonsquare.view()).is_err());

    let nonfinite = array![[1.0, 0.0], [0.0, Real::NAN]];
    assert!(gxtb_get_kfock_density_overlap_diagonal_source(nonfinite.view()).is_err());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_product_row_sum_source_matches_line_2505_copy() {
    let density_overlap_product = array![
        [0.1, -0.2, 0.3, 0.4],
        [1.5, 1.6, -1.7, 1.8],
        [-2.1, 2.2, 2.3, -2.4]
    ];

    let source = gxtb_get_kfock_product_row_sum_source(density_overlap_product.view()).unwrap();

    assert_eq!(source.len(), density_overlap_product.ncols());
    for column in 0..density_overlap_product.ncols() {
        let expected = density_overlap_product.column(column).sum();
        assert_close(
            source[column],
            expected,
            1.0e-15,
            &format!("x64 get_kfock line 2505 iStack_8c0 source column {column}"),
        );
    }

    let empty_rows = Array2::<Real>::zeros((0, 4));
    let zero_source = gxtb_get_kfock_product_row_sum_source(empty_rows.view()).unwrap();
    assert_eq!(zero_source.to_vec(), vec![0.0; 4]);

    let nonfinite = array![[1.0, 2.0], [Real::INFINITY, 3.0]];
    assert!(gxtb_get_kfock_product_row_sum_source(nonfinite.view()).is_err());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_released_input_vectors_match_worker_fan_in_sources() {
    let basis = water_qvszp_shell_shape_basis(&water_structure());
    let density_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.5 + row as Real * 0.21 + col as Real * 0.17
    });
    let density_overlap_source_matrix =
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            0.3 - row as Real * 0.08 + col as Real * 0.04
        });
    let density_overlap_product = Array2::from_shape_fn((3, basis.nao), |(row, col)| {
        -0.7 + row as Real * 0.12 - col as Real * 0.09
    });

    let inputs = gxtb_kfock_onsite_fx_input_vectors(
        density_source_matrix.view(),
        3,
        density_overlap_source_matrix.view(),
        density_overlap_product.view(),
    )
    .unwrap();

    let expected_800 =
        gxtb_get_kfock_density_overlap_diagonal_source(density_source_matrix.view()).unwrap();
    let expected_860 =
        gxtb_get_kfock_density_overlap_diagonal_source(density_overlap_source_matrix.view())
            .unwrap();
    let expected_8c0 =
        gxtb_get_kfock_product_row_sum_source(density_overlap_product.view()).unwrap();
    for index in 0..basis.nao {
        assert_close(
            inputs.density_column_source[index],
            expected_800[index],
            0.0,
            &format!("outlined worker fan-in iStack_800({index})"),
        );
        assert_close(
            inputs.density_overlap_diagonal_source[index],
            expected_860[index],
            0.0,
            &format!("outlined worker fan-in iStack_860({index})"),
        );
        assert_close(
            inputs.product_row_sum_source[index],
            expected_8c0[index],
            1.0e-15,
            &format!("outlined worker fan-in iStack_8c0({index})"),
        );
    }

    let zero_column_inputs = gxtb_kfock_onsite_fx_input_vectors(
        density_source_matrix.view(),
        0,
        density_overlap_source_matrix.view(),
        density_overlap_product.view(),
    )
    .unwrap();
    assert_eq!(zero_column_inputs, inputs);
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_released_source_vectors_feed_three_onsite_fx_symv_calls() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let density_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.2 + row as Real * 0.17 - col as Real
    });
    let density_overlap_source_matrix =
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            -0.3 + row as Real * 0.11 + col as Real * 0.07
        });
    let density_overlap_product = Array2::from_shape_fn((4, basis.nao), |(row, col)| {
        0.5 - row as Real * 0.13 + col as Real * 0.19
    });

    let vectors = gxtb_get_kfock_onsite_fx_source_vectors_from_released_producers(
        density_source_matrix.view(),
        2,
        density_overlap_source_matrix.view(),
        density_overlap_product.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    let source_800 =
        gxtb_get_kfock_density_overlap_diagonal_source(density_source_matrix.view()).unwrap();
    let source_860 =
        gxtb_get_kfock_density_overlap_diagonal_source(density_overlap_source_matrix.view())
            .unwrap();
    let source_8c0 = gxtb_get_kfock_product_row_sum_source(density_overlap_product.view()).unwrap();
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
            vectors.onsite_fx_density_column[index],
            expected_520[index],
            1.0e-15,
            &format!("line 1529 recovered source-stage iStack_520 AO {index}"),
        );
        assert_close(
            vectors.onsite_fx_density_overlap_diagonal[index],
            expected_580[index],
            1.0e-15,
            &format!("line 1582 recovered source-stage iStack_580 AO {index}"),
        );
        assert_close(
            vectors.onsite_fx_product_row_sum[index],
            expected_5e0[index],
            1.0e-15,
            &format!("line 2505 recovered source-stage iStack_5e0 AO {index}"),
        );
    }

    let wrong_density_overlap_product = Array2::<Real>::zeros((2, basis.nao + 1));
    assert!(
        gxtb_get_kfock_onsite_fx_source_vectors_from_released_producers(
            density_source_matrix.view(),
            2,
            density_overlap_source_matrix.view(),
            wrong_density_overlap_product.view(),
            &basis,
            tensor.view(),
        )
        .is_err()
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn source_field_elementwise_product_matches_density_overlap_to_product_store() {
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_density_overlap_product_source_names_released_elementwise_stores() {
    let density_overlap_source_matrix = array![[0.25, -1.5, 2.0], [3.0, -4.0, 0.125]];
    let source_factor = array![[4.0, -2.0, 0.5], [-0.25, 1.25, 8.0]];

    let density_overlap_product = gxtb_get_kfock_density_overlap_product_source(
        density_overlap_source_matrix.view(),
        source_factor.view(),
    )
    .unwrap();

    for ((row, col), &actual) in density_overlap_product.indexed_iter() {
        assert_close(
            actual,
            density_overlap_source_matrix[[row, col]] * source_factor[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock iStack_920 product-source ({row},{col})"),
        );
    }

    let wrong_shape = array![[1.0, 2.0, 3.0]];
    assert!(gxtb_get_kfock_density_overlap_product_source(
        density_overlap_source_matrix.view(),
        wrong_shape.view()
    )
    .is_err());

    let nonfinite = array![[1.0, Real::NAN, 3.0], [4.0, 5.0, 6.0]];
    assert!(gxtb_get_kfock_density_overlap_product_source(
        density_overlap_source_matrix.view(),
        nonfinite.view()
    )
    .is_err());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_product_factor_selects_symmetric_operand() {
    let density_overlap_source_matrix = array![
        [0.25, -1.5, 2.0, 0.75],
        [3.0, -4.0, 0.125, -0.5],
        [1.25, 0.5, -2.5, 4.0]
    ];
    let descriptor = GxtbKfockSourceFactorDescriptorInput {
        base_offset: 5,
        rows: density_overlap_source_matrix.nrows(),
        cols: density_overlap_source_matrix.ncols(),
        row_stride: 2,
        col_stride: 7,
    };
    let mut backing = vec![-99.0; 34];
    let expected_source =
        Array2::from_shape_fn(density_overlap_source_matrix.dim(), |(row, col)| {
            let value = 0.5 + row as Real * 1.25 - col as Real * 0.375;
            backing[descriptor.base_offset
                + row * descriptor.row_stride as usize
                + col * descriptor.col_stride as usize] = value;
            value
        });

    let source = gxtb_get_kfock_density_overlap_product_factor_view(&backing, descriptor).unwrap();
    for ((row, col), &actual) in source.indexed_iter() {
        assert_close(
            actual,
            expected_source[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock var_4a0h source-factor view ({row},{col})"),
        );
    }

    let density_overlap_product =
        gxtb_get_kfock_density_overlap_product_source_from_factor_descriptor(
            density_overlap_source_matrix.view(),
            &backing,
            descriptor,
        )
        .unwrap();
    for ((row, col), &actual) in density_overlap_product.indexed_iter() {
        assert_close(
            actual,
            density_overlap_source_matrix[[row, col]] * expected_source[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock descriptor-selected iStack_920 ({row},{col})"),
        );
    }

    let mut too_short = backing.clone();
    too_short.truncate(30);
    assert!(gxtb_get_kfock_density_overlap_product_factor_view(&too_short, descriptor).is_err());

    let zero_stride = GxtbKfockSourceFactorDescriptorInput {
        row_stride: 0,
        ..descriptor
    };
    assert!(gxtb_get_kfock_density_overlap_product_factor_view(&backing, zero_stride).is_err());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn get_gons_source_products_match_released_worker_literals() {
    let lhs = array![[1.0, -2.0, 0.5], [4.0, -1.25, 0.25]];
    let rhs = array![[0.25, -1.5, 2.0], [0.125, 3.0, -4.0]];
    let scale: Real = 1.75;

    let products = gxtb_onsite_exchange_source_products(lhs.view(), rhs.view(), scale).unwrap();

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
#[cfg(feature = "diagnostic-tests")]
fn get_gons_angular_normalization_matches_released_worker_branch() {
    assert_eq!(
        gxtb_onsite_exchange_angular_normalization(0),
        None,
        "x64 get_gons jumps over the angular-normalization stores for l=0"
    );

    for (angular, expected) in [(1, 1.0 / 6.0), (2, 1.0 / 10.0), (3, 1.0 / 14.0)] {
        assert_close(
            gxtb_onsite_exchange_angular_normalization(angular).unwrap(),
            expected,
            1.0e-15,
            &format!("x64 get_gons angular normalization for l={angular}"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn get_gons_completed_source_fields_match_released_scalar_store_sequence() {
    let lhs = array![[0.25, -1.5], [2.0, 0.5]];
    let rhs = array![[0.4, -0.2], [0.125, 1.5]];
    let auxiliary = array![[1.2, -0.75], [0.5, 2.0]];
    let scale = 1.75;
    let angular = 2;

    let fields = gxtb_onsite_exchange_normalized_fields(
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
        gxtb_onsite_exchange_normalized_fields(lhs.view(), rhs.view(), auxiliary.view(), 0, scale)
            .unwrap();
    assert!(s_fields.normalized_scaled_auxiliary_complement.is_none());
    assert!(s_fields.normalized_negative_scaled_lhs_auxiliary.is_none());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn ofx_eq155_charge_scaled_lambda_fields_match_runtime_shell_charge_transform() {
    let charge_exchange_scale = array![[0.55, 1.10], [0.275, 0.90]];
    let onsite_shell_charge_source = array![[-0.10, 0.20], [0.0, -0.30]];
    let lambda0 = array![[0.163_099_9, 0.054_713_6], [0.012, 0.20]];
    let exchange_fraction = 0.15;
    let angular = 1;

    let fields = gxtb_onsite_exchange_column_fields(
        charge_exchange_scale.view(),
        onsite_shell_charge_source.view(),
        lambda0.view(),
        angular,
        exchange_fraction,
    )
    .unwrap();

    let normalized = fields.normalized_charge_scaled_lambda.as_ref().unwrap();
    let normalized_derivative = fields
        .normalized_negative_lambda_charge_derivative
        .as_ref()
        .unwrap();
    let normalization = 1.0 / 6.0;

    for ((row, col), &kq) in charge_exchange_scale.indexed_iter() {
        let q_shell = onsite_shell_charge_source[[row, col]];
        let lambda0_value = lambda0[[row, col]];
        let expected_lambda = exchange_fraction * lambda0_value * (1.0 - kq * q_shell);
        let expected_derivative = -exchange_fraction * lambda0_value * kq;

        assert_close(
            fields.source_charge_scaled_lambda[[row, col]],
            expected_lambda,
            1.0e-15,
            &format!("SI Eq.155 charge-scaled onsite-FX Lambda field ({row},{col})"),
        );
        assert_close(
            fields.negative_lambda_charge_derivative[[row, col]],
            expected_derivative,
            1.0e-15,
            &format!("SI Eq.159 negative shell-charge derivative Lambda field ({row},{col})"),
        );
        assert_close(
            normalized[[row, col]],
            expected_lambda * normalization,
            1.0e-15,
            &format!("SI Eq.159 normalized charge-scaled Lambda field ({row},{col})"),
        );
        assert_close(
            normalized_derivative[[row, col]],
            expected_derivative * normalization,
            1.0e-15,
            &format!(
                "SI Eq.159 normalized negative shell-charge derivative Lambda field ({row},{col})"
            ),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn get_gons_write_completed_source_fields_updates_explicit_output_descriptors() {
    let lhs = array![[0.25, -1.5], [2.0, 0.5]];
    let rhs = array![[0.4, -0.2], [0.125, 1.5]];
    let auxiliary = array![[1.2, -0.75], [0.5, 2.0]];
    let fields =
        gxtb_onsite_exchange_normalized_fields(lhs.view(), rhs.view(), auxiliary.view(), 1, 1.75)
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
#[cfg(feature = "diagnostic-tests")]
fn get_gons_zero_and_write_preserves_wrapper_zeroing_for_skipped_normalized_branch() {
    let lhs = array![[0.25, -1.5], [2.0, 0.5]];
    let rhs = array![[0.4, -0.2], [0.125, 1.5]];
    let auxiliary = array![[1.2, -0.75], [0.5, 2.0]];
    let fields =
        gxtb_onsite_exchange_normalized_fields(lhs.view(), rhs.view(), auxiliary.view(), 0, 1.75)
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
#[cfg(feature = "diagnostic-tests")]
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
#[cfg(feature = "diagnostic-tests")]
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
#[cfg(feature = "diagnostic-tests")]
fn source_field_scaled_column_daxpy_matches_kfock_column_setup() {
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_released_daxpy_updates_apply_decompiled_literals() {
    let source_025 = array![[1.0, -2.0], [0.5, 4.0], [-1.5, 0.25]];
    let source_05 = array![[-0.25, 2.0], [3.0, -1.0], [0.75, 1.5]];
    let mut target_025 = array![[0.25, 1.0], [-0.5, 2.0], [3.0, -1.0]];
    let mut target_05 = array![[1.5, -0.75], [0.5, 0.25], [-2.0, 4.0]];
    let onsite_fx_density_column = array![2.0, -0.5];
    let onsite_fx_density_overlap_diagonal = array![-1.25, 0.75];

    let mut expected_025 = target_025.clone();
    let mut expected_05 = target_05.clone();
    gxtb_source_field_scaled_column_daxpy(
        &mut expected_025,
        source_025.view(),
        onsite_fx_density_column.view(),
        0.25,
    )
    .unwrap();
    gxtb_source_field_scaled_column_daxpy(
        &mut expected_05,
        source_05.view(),
        onsite_fx_density_overlap_diagonal.view(),
        0.5,
    )
    .unwrap();

    gxtb_get_kfock_apply_released_daxpy_updates(
        &mut target_025,
        source_025.view(),
        onsite_fx_density_column.view(),
        &mut target_05,
        source_05.view(),
        onsite_fx_density_overlap_diagonal.view(),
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_symmetric_source_line3211_daxpy_update_uses_density_column_scale() {
    let symmetric_source_matrix = array![[1.2, -0.4, 2.0], [-3.0, 0.5, 0.25]];
    let mut density_overlap_source_matrix = array![[0.1, 1.0, -2.0], [4.0, -0.75, 3.5]];
    let onsite_fx_density_column = array![2.0, -1.5, 0.25];

    let mut expected = density_overlap_source_matrix.clone();
    gxtb_source_field_scaled_column_daxpy(
        &mut expected,
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        0.25,
    )
    .unwrap();

    gxtb_kfock_add_symmetric_onsite_source(
        &mut density_overlap_source_matrix,
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
    )
    .unwrap();

    for ((row, col), &value) in density_overlap_source_matrix.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock line 3211 var_4a0 DAXPY ({row},{col})"),
        );
    }

    let wrong_symmetric_source_matrix = array![[1.0, 2.0]];
    assert!(gxtb_kfock_add_symmetric_onsite_source(
        &mut density_overlap_source_matrix,
        wrong_symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
    )
    .is_err());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_line3283_daxpy_uses_diag_scale() {
    let symmetric_source_matrix = array![[0.25, -1.25], [2.0, 0.5], [-0.75, 1.5]];
    let mut half_daxpy_workspace = array![[1.0, -0.5], [0.25, 2.5], [-3.0, 0.75]];
    let onsite_fx_density_overlap_diagonal = array![-1.2, 0.75];

    let mut expected = half_daxpy_workspace.clone();
    gxtb_source_field_scaled_column_daxpy(
        &mut expected,
        symmetric_source_matrix.view(),
        onsite_fx_density_overlap_diagonal.view(),
        0.5,
    )
    .unwrap();

    gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_update(
        &mut half_daxpy_workspace,
        symmetric_source_matrix.view(),
        onsite_fx_density_overlap_diagonal.view(),
    )
    .unwrap();

    for ((row, col), &value) in half_daxpy_workspace.indexed_iter() {
        assert_close(
            value,
            expected[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock line 3283 var_4a0 DAXPY ({row},{col})"),
        );
    }

    let wrong_scales = array![1.0, 2.0, 3.0];
    assert!(gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_update(
        &mut half_daxpy_workspace,
        symmetric_source_matrix.view(),
        wrong_scales.view(),
    )
    .is_err());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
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
#[cfg(feature = "diagnostic-tests")]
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
#[cfg(feature = "diagnostic-tests")]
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_density_overlap_dsymm_update_uses_default_alpha_beta() {
    let symmetric_source_matrix = array![[1.5, -0.25, 0.5], [99.0, 0.75, -1.25], [88.0, 77.0, 2.0]];
    let right_source_matrix = array![[0.4, -1.2], [1.1, 0.6], [-0.3, 2.5]];
    let density_overlap_scratch = Array2::<Real>::from_elem((3, 2), -99.0);

    let actual = gxtb_get_kfock_apply_density_overlap_dsymm_update(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
    )
    .unwrap();

    let expected = gxtb_source_field_dsymm(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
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

    let wrong_right_source_matrix = array![[1.0, 2.0]];
    assert!(gxtb_get_kfock_apply_density_overlap_dsymm_update(
        symmetric_source_matrix.view(),
        wrong_right_source_matrix.view(),
        density_overlap_scratch.view(),
    )
    .is_err());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_line2524_dgemm_keeps_explicit_zero_alpha_update() {
    let density_overlap_source_matrix = array![[1.0, -2.0, 0.5], [0.25, 3.0, -4.0]];
    let symmetric_source_matrix = array![[0.5, 4.0], [-1.5, -2.0], [0.125, 0.75]];
    let zero_dgemm_workspace = array![[9.0, -8.0], [7.0, 6.0]];

    let actual = gxtb_get_kfock_apply_line2524_zero_dgemm_update(
        density_overlap_source_matrix.view(),
        symmetric_source_matrix.view(),
        zero_dgemm_workspace.view(),
    )
    .unwrap();

    let expected = gxtb_source_field_dgemm(
        density_overlap_source_matrix.view(),
        symmetric_source_matrix.view(),
        zero_dgemm_workspace.view(),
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
        density_overlap_source_matrix.view(),
        wrong_rhs.view(),
        zero_dgemm_workspace.view(),
    )
    .is_err());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_released_dsymm_dgemm_segment_applies_line_3220_3244_defaults() {
    let symmetric_upper = array![[2.0, 0.5, -0.25], [99.0, 1.5, 0.75], [88.0, 77.0, 0.8]];
    let density_overlap_product = array![[0.5, -1.0], [1.5, 0.25], [-0.75, 2.0]];
    let density_overlap_scratch = array![[9.0, 8.0], [7.0, 6.0], [5.0, 4.0]];
    let dgemm_rhs = array![[0.2, -1.0, 0.4], [1.1, 0.3, -0.2]];
    let dense_exchange_product_scratch =
        array![[3.0, 4.0, 5.0], [6.0, 7.0, 8.0], [9.0, 10.0, 11.0]];

    let actual = gxtb_kfock_apply_two_sided_overlap_transform(
        symmetric_upper.view(),
        density_overlap_product.view(),
        density_overlap_scratch.view(),
        dgemm_rhs.view(),
        dense_exchange_product_scratch.view(),
    )
    .unwrap();

    let symmetric = array![[2.0, 0.5, -0.25], [0.5, 1.5, 0.75], [-0.25, 0.75, 0.8]];
    let expected_density_overlap_source = symmetric.dot(&density_overlap_product);
    let expected_dense_exchange_product = expected_density_overlap_source.dot(&dgemm_rhs);

    for ((row, col), &value) in actual.left_overlap_product.indexed_iter() {
        assert_close(
            value,
            expected_density_overlap_source[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock line 3220 DSYMM var_760({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.two_sided_overlap_product.indexed_iter() {
        assert_close(
            value,
            expected_dense_exchange_product[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock line 3244 DGEMM iStack_980({row},{col})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_symmetric_source_dsymm_dgemm_segment_uses_same_released_descriptor() {
    let symmetric_source_matrix = array![[1.5, -0.25, 0.5], [99.0, 0.75, -1.25], [88.0, 77.0, 2.0]];
    let density_overlap_product = array![[0.4, -1.2, 0.8], [1.1, 0.6, -0.4], [-0.3, 2.5, 1.7]];
    let density_overlap_scratch = Array2::<Real>::from_elem((3, 3), -99.0);
    let dense_exchange_product_scratch = Array2::<Real>::from_elem((3, 3), 77.0);

    let actual = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        symmetric_source_matrix.view(),
        density_overlap_product.view(),
        density_overlap_scratch.view(),
        dense_exchange_product_scratch.view(),
    )
    .unwrap();

    let symmetric_source_fixture =
        array![[1.5, -0.25, 0.5], [-0.25, 0.75, -1.25], [0.5, -1.25, 2.0]];
    let expected_density_overlap_source = symmetric_source_fixture.dot(&density_overlap_product);
    let expected_dense_exchange_product =
        expected_density_overlap_source.dot(&symmetric_source_matrix);

    for ((row, col), &value) in actual.left_overlap_product.indexed_iter() {
        assert_close(
            value,
            expected_density_overlap_source[[row, col]],
            1.0e-15,
            &format!("x64 get_kfock var_4a0 line 3220 DSYMM ({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.two_sided_overlap_product.indexed_iter() {
        assert_close(
            value,
            expected_dense_exchange_product[[row, col]],
            1.0e-12,
            &format!("x64 get_kfock var_4a0 line 3244 DGEMM ({row},{col})"),
        );
    }

    let wrong_density_overlap_product = array![[1.0, 2.0]];
    assert!(gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        symmetric_source_matrix.view(),
        wrong_density_overlap_product.view(),
        density_overlap_scratch.view(),
        dense_exchange_product_scratch.view(),
    )
    .is_err());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_released_quarter_scatter_add_matches_line_3283_scalar_fma() {
    let mut target = array![10.0, -2.0, 0.5, 4.0];
    let onsite_fx_product_row_sum = array![8.0, -4.0, 0.25];
    let target_indices = [2usize, 0, 3];

    gxtb_kfock_add_diagonal_scatter(
        target.view_mut(),
        onsite_fx_product_row_sum.view(),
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_line3283_symmetric_source_daxpy_and_scatter_preserves_released_order() {
    let symmetric_source_matrix = array![[0.5, -1.0], [2.0, 0.25], [-0.75, 1.5]];
    let onsite_fx_density_overlap_diagonal = array![1.2, -0.4];
    let mut half_daxpy_workspace = array![[1.0, -2.0], [0.5, 3.0], [-1.5, 0.75]];
    let onsite_fx_product_row_sum = array![8.0, -2.0, 0.5];
    let target_indices = [5usize, 1, 7];
    let mut scatter_target = array![0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0];

    let mut expected_half_daxpy_workspace = half_daxpy_workspace.clone();
    let mut expected_scatter = scatter_target.clone();
    gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_update(
        &mut expected_half_daxpy_workspace,
        symmetric_source_matrix.view(),
        onsite_fx_density_overlap_diagonal.view(),
    )
    .unwrap();
    gxtb_kfock_add_diagonal_scatter(
        expected_scatter.view_mut(),
        onsite_fx_product_row_sum.view(),
        &target_indices,
    )
    .unwrap();

    gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_and_scatter(
        &mut half_daxpy_workspace,
        symmetric_source_matrix.view(),
        onsite_fx_density_overlap_diagonal.view(),
        scatter_target.view_mut(),
        onsite_fx_product_row_sum.view(),
        &target_indices,
    )
    .unwrap();

    for ((row, col), &value) in half_daxpy_workspace.indexed_iter() {
        assert_close(
            value,
            expected_half_daxpy_workspace[[row, col]],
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
    assert!(
        gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_and_scatter(
            &mut half_daxpy_workspace,
            symmetric_source_matrix.view(),
            onsite_fx_density_overlap_diagonal.view(),
            scatter_target.view_mut(),
            onsite_fx_product_row_sum.view(),
            &wrong_indices,
        )
        .is_err()
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_cluster3_post_symmetric_sequence_order() {
    let symmetric_source_matrix = array![[1.2, -0.3, 0.5], [99.0, 0.7, -1.1], [88.0, 77.0, 1.6]];
    let density_overlap_source_matrix =
        array![[0.1, -0.2, 0.3], [0.4, 0.5, -0.6], [0.7, -0.8, 0.9]];
    let density_overlap_product = array![[0.2, -0.4, 0.6], [0.8, 1.0, -1.2], [-1.4, 1.6, 1.8]];
    let onsite_fx_density_column = array![0.5, -1.0, 0.25];
    let onsite_fx_density_overlap_diagonal = array![1.5, -0.5, 0.75];
    let onsite_fx_product_row_sum = array![2.0, -4.0, 6.0];
    let dense_exchange_product_scratch = Array2::<Real>::from_elem((3, 3), -8.0);
    let half_daxpy_workspace_scratch = Array2::<Real>::from_elem((3, 3), 3.0);
    let scatter_target = array![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    let target_indices = [4usize, 1, 5];

    let actual = gxtb_get_kfock_apply_cluster3_post_hadamard_symmetric_source_sequence(
        density_overlap_source_matrix.view(),
        symmetric_source_matrix.view(),
        density_overlap_product.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &target_indices,
    )
    .unwrap();

    let mut expected_line3211 = density_overlap_source_matrix.clone();
    gxtb_kfock_add_symmetric_onsite_source(
        &mut expected_line3211,
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
    )
    .unwrap();
    let expected_segment = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        symmetric_source_matrix.view(),
        density_overlap_product.view(),
        expected_line3211.view(),
        dense_exchange_product_scratch.view(),
    )
    .unwrap();
    let mut expected_half_daxpy_workspace = half_daxpy_workspace_scratch.clone();
    let mut expected_scatter = scatter_target.clone();
    gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_and_scatter(
        &mut expected_half_daxpy_workspace,
        symmetric_source_matrix.view(),
        onsite_fx_density_overlap_diagonal.view(),
        expected_scatter.view_mut(),
        onsite_fx_product_row_sum.view(),
        &target_indices,
    )
    .unwrap();

    for ((row, col), &value) in actual.source_accumulator_after_line_3211.indexed_iter() {
        assert_close(
            value,
            expected_line3211[[row, col]],
            1.0e-15,
            &format!("post-cluster3 line 3211 var_760({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.left_overlap_product.indexed_iter() {
        assert_close(
            value,
            expected_segment.left_overlap_product[[row, col]],
            1.0e-15,
            &format!("post-cluster3 line 3220 var_760({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.two_sided_overlap_product.indexed_iter() {
        assert_close(
            value,
            expected_segment.two_sided_overlap_product[[row, col]],
            1.0e-12,
            &format!("post-cluster3 line 3244 iStack_980({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.half_daxpy_workspace_after_line_3283.indexed_iter() {
        assert_close(
            value,
            expected_half_daxpy_workspace[[row, col]],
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
    assert!(
        gxtb_get_kfock_apply_cluster3_post_hadamard_symmetric_source_sequence(
            density_overlap_source_matrix.view(),
            symmetric_source_matrix.view(),
            density_overlap_product.view(),
            onsite_fx_density_column.view(),
            onsite_fx_density_overlap_diagonal.view(),
            onsite_fx_product_row_sum.view(),
            dense_exchange_product_scratch.view(),
            half_daxpy_workspace_scratch.view(),
            scatter_target.view(),
            &wrong_indices,
        )
        .is_err()
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_dense_exchange_ao_cache_handoff_updates_final_symmetric_cache() {
    let overlap = array![[1.2, -0.3, 0.5], [99.0, 0.7, -1.1], [88.0, 77.0, 1.6]];
    let dense_exchange_workspace = array![[0.1, -0.2, 0.3], [0.4, 0.5, -0.6], [0.7, -0.8, 0.9]];
    let density_overlap_source = array![[0.2, -0.4, 0.6], [0.8, 1.0, -1.2], [-1.4, 1.6, 1.8]];
    let source_setup_column_scales = array![0.5, -1.0, 0.25];
    let late_ao_cache_row_scales = array![1.5, -0.5, 0.75];
    let late_ao_cache_scatter_source = array![2.0, -4.0, 6.0];
    let dense_exchange_product_scratch = Array2::<Real>::from_elem((3, 3), -8.0);
    let target_indices = [0usize, 4, 8];
    let final_worker_scale = 0.5;

    let actual = gxtb_kfock_dense_handoff_sym(
        dense_exchange_workspace.view(),
        overlap.view(),
        density_overlap_source.view(),
        source_setup_column_scales.view(),
        late_ao_cache_row_scales.view(),
        late_ao_cache_scatter_source.view(),
        dense_exchange_product_scratch.view(),
        &target_indices,
        final_worker_scale,
    )
    .unwrap();

    // Binary evidence: line 3211 updates `var_760` from `var_4a0h` using
    // `iStack_520`; line 3244 then provides the AO-cache loop entry.
    let mut expected_line3211 = dense_exchange_workspace.clone();
    gxtb_kfock_add_symmetric_onsite_source(
        &mut expected_line3211,
        overlap.view(),
        source_setup_column_scales.view(),
    )
    .unwrap();
    let expected_segment = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        overlap.view(),
        density_overlap_source.view(),
        expected_line3211.view(),
        dense_exchange_product_scratch.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_assemble_cache_sym(
        expected_segment.two_sided_overlap_product.view(),
        overlap.view(),
        late_ao_cache_row_scales.view(),
        late_ao_cache_scatter_source.view(),
        &target_indices,
        final_worker_scale,
    )
    .unwrap();

    assert_matrix_close(
        actual.before_final_symmetrization.view(),
        expected.before_final_symmetrization.view(),
        1.0e-14,
        "linked line-3244 AO-cache loop-entry before final symmetrization",
    );
    assert_matrix_close(
        actual.final_cache.view(),
        expected.final_cache.view(),
        1.0e-14,
        "linked line-3244 AO-cache loop-entry after final symmetrization",
    );
    assert_ne!(
        actual.before_final_symmetrization, expected_segment.two_sided_overlap_product,
        "line-3283/3297 must mutate the line-3244 AO-cache loop-entry"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_dense_exchange_ao_cache_loop_entry_consumes_released_source_stage() {
    let dense_exchange_workspace = array![[0.4, -0.2, 0.1], [0.7, 0.5, -0.3], [-0.6, 0.2, 0.9]];
    let overlap = array![[1.2, -0.3, 0.5], [99.0, 0.7, -1.1], [88.0, 77.0, 1.6]];
    let density_overlap_source = array![[0.2, -0.4, 0.6], [0.8, 1.0, -1.2], [-1.4, 1.6, 1.8]];
    let onsite_fx_density_column = array![0.5, -1.0, 0.25];
    let dense_exchange_product_scratch = Array2::<Real>::from_elem((3, 3), -8.0);

    let source_stage = GxtbKfockSourceStage {
        source_column_count: 1,
        one_based_column: 1,
        density_overlap_workspace: dense_exchange_workspace.clone(),
        density_overlap_product: density_overlap_source.clone(),
        onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
            density_column_source: Array1::zeros(3),
            density_overlap_diagonal_source: Array1::zeros(3),
            product_row_sum_source: Array1::zeros(3),
        },
        onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
            onsite_fx_density_column: onsite_fx_density_column.clone(),
            onsite_fx_density_overlap_diagonal: Array1::zeros(3),
            onsite_fx_product_row_sum: Array1::zeros(3),
        },
    };

    let actual = gxtb_kfock_dense_loop_entry_stage(
        overlap.view(),
        &source_stage,
        dense_exchange_product_scratch.view(),
    )
    .unwrap();

    let mut expected_line3211 = dense_exchange_workspace.clone();
    gxtb_kfock_add_symmetric_onsite_source(
        &mut expected_line3211,
        overlap.view(),
        onsite_fx_density_column.view(),
    )
    .unwrap();
    let expected_segment = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        overlap.view(),
        density_overlap_source.view(),
        expected_line3211.view(),
        dense_exchange_product_scratch.view(),
    )
    .unwrap();

    assert_matrix_close(
        actual.view(),
        expected_segment.two_sided_overlap_product.view(),
        1.0e-14,
        "source-stage dense-exchange line-3244 AO-cache loop-entry candidate",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_dense_full_source_producer_loop_entry_matches_binary_post3_loop_entry() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let loop_entry = matrix_from_rows(
        &fixture
            .cache_scan
            .post_cluster3_loop_snapshots
            .as_deref()
            .expect("curated fixture should preserve post-cluster3 loop snapshots")[0]
            .ao_fock_cache_delta,
        "binary post-cluster3 loop-entry AO cache",
    );
    let onecenter_shell_tensor =
        onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);
    let source_stage = gxtb_kfock_stage_density_overlap_s_onecenter(
        density.view(),
        overlap.view(),
        Array2::<Real>::zeros((nao, nao)).view(),
        1,
        &basis,
        onecenter_shell_tensor.view(),
    )
    .expect("build recovered one-center source stage");

    let actual = gxtb_kfock_dense_loop_entry_global_source_producer_sym(
        &structure,
        &basis,
        density.view(),
        overlap.view(),
        &source_stage,
        Array2::<Real>::zeros((nao, nao)).view(),
    )
    .expect("build recovered full-source-producer post-cluster3 loop-entry candidate");

    assert_matrix_close(
        actual.view(),
        loop_entry.view(),
        5.0e-12,
        "full recovered get_kfock source-producer loop-entry candidate against binary",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_dense_exchange_loop_entry_recovers_required_product_source() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let loop_entry = matrix_from_rows(
        &fixture
            .cache_scan
            .post_cluster3_loop_snapshots
            .as_deref()
            .expect("curated fixture should preserve post-cluster3 loop snapshots")[0]
            .ao_fock_cache_delta,
        "binary post-cluster3 loop-entry AO cache",
    );
    let onecenter_shell_tensor =
        onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);
    let source_stage = gxtb_kfock_stage_density_overlap_s_onecenter(
        density.view(),
        overlap.view(),
        Array2::<Real>::zeros((nao, nao)).view(),
        1,
        &basis,
        onecenter_shell_tensor.view(),
    )
    .expect("build recovered one-center source stage");

    let required_product_source =
        gxtb_get_kfock_recover_dense_exchange_product_source_from_loop_entry(
            overlap.view(),
            loop_entry.view(),
        )
        .expect("recover line-3220 dense-exchange product source from binary loop-entry");
    let replayed = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        overlap.view(),
        required_product_source.view(),
        Array2::<Real>::zeros((nao, nao)).view(),
        Array2::<Real>::zeros((nao, nao)).view(),
    )
    .expect("replay recovered line-3220 source through line-3244");

    assert_matrix_close(
        replayed.two_sided_overlap_product.view(),
        loop_entry.view(),
        1.0e-12,
        "binary loop-entry recovered product source replay",
    );
    assert_close(
        required_product_source[[0, 0]],
        4.236_160_260_484_364,
        1.0e-12,
        "binary-required dense-exchange product source (0,0)",
    );
    assert_close(
        source_stage.density_overlap_product[[0, 0]],
        1.302_787_225_380_609_2,
        1.0e-14,
        "source-stage-only dense-exchange product source (0,0)",
    );
    let mut max_abs_diff = 0.0;
    let mut max_abs_diff_slot = (0usize, 0usize);
    for ((row, col), &required) in required_product_source.indexed_iter() {
        let diff = (required - source_stage.density_overlap_product[[row, col]]).abs();
        if diff > max_abs_diff {
            max_abs_diff = diff;
            max_abs_diff_slot = (row, col);
        }
    }
    assert_eq!(
        max_abs_diff_slot,
        (0, 0),
        "largest source-stage/product-source gap should stay pinned"
    );
    assert_close(
        max_abs_diff,
        2.933_373_035_103_754_6,
        1.0e-12,
        "binary-required vs source-stage-only product-source max diff",
    );
    assert!(
        (required_product_source[[0, 0]] - source_stage.density_overlap_product[[0, 0]]).abs() > 1.0e-1,
        "binary-required line-3220 product source must remain distinct from source-stage-only iStack_920"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_product_source_residual_pins_three_cluster_boundary() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let loop_entry = matrix_from_rows(
        &fixture
            .cache_scan
            .post_cluster3_loop_snapshots
            .as_deref()
            .expect("curated fixture should preserve post-cluster3 loop snapshots")[0]
            .ao_fock_cache_delta,
        "binary post-cluster3 loop-entry AO cache",
    );
    let onecenter_shell_tensor =
        onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);
    let source_stage = gxtb_kfock_stage_density_overlap_s_onecenter(
        density.view(),
        overlap.view(),
        Array2::<Real>::zeros((nao, nao)).view(),
        1,
        &basis,
        onecenter_shell_tensor.view(),
    )
    .expect("build recovered one-center source stage");

    let product_source_residual =
        gxtb_get_kfock_dense_exchange_product_source_residual_from_loop_entry(
            overlap.view(),
            loop_entry.view(),
            source_stage.density_overlap_product.view(),
        )
        .expect("summarize binary-required dense-exchange product-source residual");

    assert_eq!(
        product_source_residual.required_product_source.dim(),
        (nao, nao),
        "binary-required dense-exchange product source should stay AO-sized"
    );
    assert_eq!(
        product_source_residual.candidate_product_source.dim(),
        (nao, nao),
        "source-stage candidate dense-exchange product source should stay AO-sized"
    );
    assert_eq!(
        product_source_residual.residual.dim(),
        (nao, nao),
        "dense-exchange product-source residual should stay AO-sized"
    );
    assert_close(
        product_source_residual.required_product_source[[0, 0]],
        4.236_160_260_484_364,
        1.0e-12,
        "binary-required dense-exchange product source (0,0)",
    );
    assert_close(
        product_source_residual.candidate_product_source[[0, 0]],
        1.302_787_225_380_609_2,
        1.0e-14,
        "source-stage dense-exchange product-source candidate (0,0)",
    );
    assert_close(
        product_source_residual.residual[[0, 0]],
        2.933_373_035_103_754_6,
        1.0e-12,
        "binary-required minus source-stage product-source residual (0,0)",
    );
    assert_eq!(
        (
            product_source_residual.max_abs_residual_row,
            product_source_residual.max_abs_residual_col
        ),
        (0, 0),
        "largest dense-exchange product-source residual should stay pinned"
    );
    assert_close(
        product_source_residual.max_abs_residual,
        2.933_373_035_103_754_6,
        1.0e-12,
        "binary-required minus source-stage product-source residual max abs",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_product_source_candidate_and_residual_accept_released_source_stage() {
    let overlap = array![[1.4, 0.2], [9.0, 1.1]];
    let required_product_source = array![[2.0, -0.5], [1.2, 0.7]];
    let source_stage_candidate = array![[1.5, -0.25], [0.8, 0.9]];
    let loop_entry = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        overlap.view(),
        required_product_source.view(),
        Array2::<Real>::zeros((2, 2)).view(),
        Array2::<Real>::zeros((2, 2)).view(),
    )
    .unwrap()
    .two_sided_overlap_product;
    let source_stage = GxtbKfockSourceStage {
        source_column_count: 1,
        one_based_column: 1,
        density_overlap_workspace: Array2::<Real>::zeros((2, 2)),
        density_overlap_product: source_stage_candidate.clone(),
        onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
            density_column_source: Array1::zeros(2),
            density_overlap_diagonal_source: Array1::zeros(2),
            product_row_sum_source: Array1::zeros(2),
        },
        onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
            onsite_fx_density_column: Array1::zeros(2),
            onsite_fx_density_overlap_diagonal: Array1::zeros(2),
            onsite_fx_product_row_sum: Array1::zeros(2),
        },
    };

    let candidate = gxtb_kfock_product_candidate_from_stage(&source_stage);
    assert_matrix_close(
        candidate,
        source_stage_candidate.view(),
        1.0e-14,
        "source-stage product-source candidate accessor",
    );

    let expected = gxtb_get_kfock_dense_exchange_product_source_residual_from_loop_entry(
        overlap.view(),
        loop_entry.view(),
        source_stage_candidate.view(),
    )
    .unwrap();
    let actual =
        gxtb_kfock_product_residual_from_stage(overlap.view(), loop_entry.view(), &source_stage)
            .unwrap();

    assert_matrix_close(
        actual.required_product_source.view(),
        expected.required_product_source.view(),
        1.0e-12,
        "source-stage residual required product source",
    );
    assert_matrix_close(
        actual.candidate_product_source.view(),
        source_stage_candidate.view(),
        1.0e-14,
        "source-stage residual candidate comes from iStack_920",
    );
    assert_matrix_close(
        actual.residual.view(),
        expected.residual.view(),
        1.0e-12,
        "source-stage product-source residual",
    );
    assert_close(
        actual.max_abs_residual,
        expected.max_abs_residual,
        1.0e-12,
        "source-stage product-source max residual",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_product_source_residual_cmp_reports_candidate_progress() {
    let overlap = array![[1.4, 0.2], [9.0, 1.1]];
    let required_product_source = array![[2.0, -0.5], [1.2, 0.7]];
    let source_stage_candidate = array![[1.5, -0.25], [0.8, 0.9]];
    let current_candidate = array![[1.7, -0.4], [1.0, 0.75]];
    let loop_entry = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        overlap.view(),
        required_product_source.view(),
        Array2::<Real>::zeros((2, 2)).view(),
        Array2::<Real>::zeros((2, 2)).view(),
    )
    .unwrap()
    .two_sided_overlap_product;
    let source_stage = GxtbKfockSourceStage {
        source_column_count: 1,
        one_based_column: 1,
        density_overlap_workspace: Array2::<Real>::zeros((2, 2)),
        density_overlap_product: source_stage_candidate.clone(),
        onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
            density_column_source: Array1::zeros(2),
            density_overlap_diagonal_source: Array1::zeros(2),
            product_row_sum_source: Array1::zeros(2),
        },
        onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
            onsite_fx_density_column: Array1::zeros(2),
            onsite_fx_density_overlap_diagonal: Array1::zeros(2),
            onsite_fx_product_row_sum: Array1::zeros(2),
        },
    };

    let expected_source_stage =
        gxtb_get_kfock_dense_exchange_product_source_residual_from_loop_entry(
            overlap.view(),
            loop_entry.view(),
            source_stage_candidate.view(),
        )
        .unwrap();
    let expected_current = gxtb_get_kfock_dense_exchange_product_source_residual_from_loop_entry(
        overlap.view(),
        loop_entry.view(),
        current_candidate.view(),
    )
    .unwrap();
    let actual = gxtb_kfock_product_residual_vs_candidate(
        overlap.view(),
        loop_entry.view(),
        &source_stage,
        current_candidate.view(),
    )
    .unwrap();

    assert_matrix_close(
        actual.source_stage.residual.view(),
        expected_source_stage.residual.view(),
        1.0e-12,
        "source-stage product-source residual comparison baseline",
    );
    assert_matrix_close(
        actual.current.residual.view(),
        expected_current.residual.view(),
        1.0e-12,
        "current product-source residual comparison candidate",
    );
    assert_close(
        actual.max_abs_residual_delta,
        -0.2,
        1.0e-12,
        "current candidate max residual minus source-stage max residual",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_product_residual_rejects_local_target() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let loop_entry = matrix_from_rows(
        &fixture
            .cache_scan
            .post_cluster3_loop_snapshots
            .as_deref()
            .expect("curated fixture should preserve post-cluster3 loop snapshots")[0]
            .ao_fock_cache_delta,
        "binary post-cluster3 loop-entry AO cache",
    );
    let onecenter_shell_tensor =
        onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);
    let source_stage = gxtb_kfock_stage_density_overlap_s_onecenter(
        density.view(),
        overlap.view(),
        Array2::<Real>::zeros((nao, nao)).view(),
        1,
        &basis,
        onecenter_shell_tensor.view(),
    )
    .expect("build recovered one-center source stage");
    let onsite_snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");
    let cluster3_ri_after = onsite_snapshots
        .iter()
        .find(|snapshot| {
            snapshot.cluster == "cluster3"
                && snapshot.helper == "onsite_ri"
                && snapshot.phase.as_deref() == Some("after")
        })
        .expect("cluster3 onsite-RI after snapshot missing");
    let observed_local_correction_target = matrix_from_callsite_descriptor_prefix(
        &cluster3_ri_after.target_stack_descriptor,
        nao,
        nao,
        "cluster3 observed local correction target after onsite-RI",
    );

    let expected = gxtb_kfock_product_residual_vs_candidate(
        overlap.view(),
        loop_entry.view(),
        &source_stage,
        observed_local_correction_target.view(),
    )
    .unwrap();
    let actual = gxtb_kfock_product_residual_vs_local_target(
        overlap.view(),
        loop_entry.view(),
        &source_stage,
        observed_local_correction_target.view(),
    )
    .unwrap();

    assert_matrix_close(
        actual.current.candidate_product_source.view(),
        observed_local_correction_target.view(),
        1.0e-14,
        "observed local correction target diagnostic candidate",
    );
    assert_matrix_close(
        actual.current.residual.view(),
        expected.current.residual.view(),
        1.0e-12,
        "observed local correction target product-source residual",
    );
    assert_close(
        actual.max_abs_residual_delta,
        6.911_661_823_330_939e-1,
        1.0e-12,
        "observed local correction target residual minus source-stage residual",
    );
    assert!(
        actual.max_abs_residual_delta > 0.0,
        "observed local correction target must remain distinct from the line-3220 product-source owner"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_product_residual_rejects_bo_onsite_target() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let loop_entry = matrix_from_rows(
        &fixture
            .cache_scan
            .post_cluster3_loop_snapshots
            .as_deref()
            .expect("curated fixture should preserve post-cluster3 loop snapshots")[0]
            .ao_fock_cache_delta,
        "binary post-cluster3 loop-entry AO cache",
    );
    let onecenter_shell_tensor =
        onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);
    let source_stage = gxtb_kfock_stage_density_overlap_s_onecenter(
        density.view(),
        overlap.view(),
        Array2::<Real>::zeros((nao, nao)).view(),
        1,
        &basis,
        onecenter_shell_tensor.view(),
    )
    .expect("build recovered one-center source stage");
    let atom_snapshots = fixture
        .cache_scan
        .atom_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve atom-helper callsite snapshots");
    let cluster1_atom_before = atom_snapshots
        .iter()
        .find(|snapshot| is_before_atom_hadamard_snapshot(snapshot))
        .expect("cluster1 atom helper before snapshot missing");
    let cluster1_atom_after = atom_snapshots
        .iter()
        .find(|snapshot| snapshot.phase.as_deref() == Some("after"))
        .expect("cluster1 atom helper after snapshot missing");
    let onsite_snapshots = fixture
        .cache_scan
        .onsite_hadamard_callsite_snapshots
        .as_deref()
        .expect("curated fixture should preserve onsite-helper callsite snapshots");

    for (cluster, source_family) in [
        ("cluster1", GxtbKfockHadamardClusterKind::Cluster1),
        ("cluster2", GxtbKfockHadamardClusterKind::Cluster2),
        ("cluster3", GxtbKfockHadamardClusterKind::Cluster3),
    ] {
        let fx_before = onsite_snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_fx"
                    && is_before_onsite_hadamard_snapshot(snapshot)
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-FX before snapshot missing"));
        let ri_before = onsite_snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_ri"
                    && is_before_onsite_hadamard_snapshot(snapshot)
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-RI before snapshot missing"));
        let ri_after = onsite_snapshots
            .iter()
            .find(|snapshot| {
                snapshot.cluster == cluster
                    && snapshot.helper == "onsite_ri"
                    && snapshot.phase.as_deref() == Some("after")
            })
            .unwrap_or_else(|| panic!("{cluster} onsite-RI after snapshot missing"));

        let onsite_fx_secondary = matrix_from_callsite_descriptor_prefix(
            &fx_before.secondary_descriptor,
            nao,
            nao,
            &format!("{cluster} onsite-FX secondary scale matrix"),
        );
        let onsite_ri_secondary = matrix_from_callsite_descriptor_prefix(
            &ri_before.secondary_descriptor,
            2,
            2,
            &format!("{cluster} onsite-RI secondary shell-scale matrix"),
        );
        let target_before = if source_family == GxtbKfockHadamardClusterKind::Cluster1 {
            assert_matrix_close(
                logical_matrix_from_fortran_callsite_descriptor_prefix(
                    &cluster1_atom_after.target_stack_descriptor,
                    nao,
                    nao,
                    "cluster1 atom target after",
                )
                .view(),
                logical_matrix_from_fortran_callsite_descriptor_prefix(
                    &fx_before.target_stack_descriptor,
                    nao,
                    nao,
                    "cluster1 onsite-FX target before",
                )
                .view(),
                0.0,
                "cluster1 BO after target feeds onsite-FX before target",
            );
            logical_matrix_from_fortran_callsite_descriptor_prefix(
                &cluster1_atom_before.target_stack_descriptor,
                nao,
                nao,
                "cluster1 local correction target before atom BO",
            )
        } else {
            logical_matrix_from_fortran_callsite_descriptor_prefix(
                &fx_before.target_stack_descriptor,
                nao,
                nao,
                &format!("{cluster} local correction target before onsite-FX"),
            )
        };
        let expected_target = logical_matrix_from_fortran_callsite_descriptor_prefix(
            &ri_after.target_stack_descriptor,
            nao,
            nao,
            &format!("{cluster} local correction target after onsite-RI"),
        );
        let expected = gxtb_kfock_product_residual_vs_local_target(
            overlap.view(),
            loop_entry.view(),
            &source_stage,
            expected_target.view(),
        )
        .expect("compare fixture-observed local correction target");

        let actual = gxtb_kfock_product_residual_vs_bo_onsite_target(
            overlap.view(),
            loop_entry.view(),
            &source_stage,
            target_before.view(),
            density.view(),
            overlap.view(),
            source_family,
            &structure,
            onsite_fx_secondary.view(),
            onsite_ri_secondary.view(),
            &basis,
            0,
        )
        .expect("compare density/overlap observed BO/onsite local correction target");

        assert_matrix_close(
            actual.current.candidate_product_source.view(),
            expected_target.view(),
            1.0e-13,
            &format!("{cluster} density/overlap observed BO/onsite target candidate"),
        );
        assert_matrix_close(
            actual.current.residual.view(),
            expected.current.residual.view(),
            1.0e-12,
            &format!("{cluster} density/overlap observed BO/onsite target residual"),
        );

        if cluster == "cluster3" {
            assert_close(
                actual.max_abs_residual_delta,
                6.911_661_823_330_939e-1,
                1.0e-12,
                "cluster3 density/overlap observed BO/onsite target residual minus source-stage residual",
            );
            assert!(
                actual.max_abs_residual_delta > 0.0,
                "cluster3 density/overlap observed BO/onsite target must stay rejected as the line-3220 product-source owner"
            );
        }
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_global_upstream_source_producer_recovers_more_of_water_loop_entry() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let loop_entry = matrix_from_rows(
        &fixture
            .cache_scan
            .post_cluster3_loop_snapshots
            .as_deref()
            .expect("curated fixture should preserve post-cluster3 loop snapshots")[0]
            .ao_fock_cache_delta,
        "binary post-cluster3 loop-entry AO cache",
    );
    let onecenter_shell_tensor =
        onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);
    let source_stage = gxtb_kfock_stage_density_overlap_s_onecenter(
        density.view(),
        overlap.view(),
        Array2::<Real>::zeros((nao, nao)).view(),
        1,
        &basis,
        onecenter_shell_tensor.view(),
    )
    .expect("build recovered one-center source stage");
    let source_family = gxtb_kfock_product_sources(&basis, density.view(), overlap.view())
        .expect("build source families for decoded producer");
    let produced_product_source =
        gxtb_kfock_global_upstream_element_shell_source_producer_product_source(
            &structure,
            &basis,
            &source_family,
        )
        .expect("materialize decoded H/O source producer");

    let comparison = gxtb_kfock_product_residual_vs_candidate(
        overlap.view(),
        loop_entry.view(),
        &source_stage,
        produced_product_source.view(),
    )
    .expect("compare decoded producer against binary loop-entry owner");

    assert!(
        comparison.current.max_abs_residual < comparison.source_stage.max_abs_residual,
        "decoded producer should reduce the line-3220 product-source residual: source-stage={:.16e}, decoded={:.16e}",
        comparison.source_stage.max_abs_residual,
        comparison.current.max_abs_residual
    );
    assert_close(
        comparison.current.max_abs_residual,
        0.0,
        5.0e-12,
        "decoded H/O source producer residual against water loop-entry",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_global_upstream_source_producer_feeds_post_cluster3_loop_entry() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let loop_entry = matrix_from_rows(
        &fixture
            .cache_scan
            .post_cluster3_loop_snapshots
            .as_deref()
            .expect("curated fixture should preserve post-cluster3 loop snapshots")[0]
            .ao_fock_cache_delta,
        "binary post-cluster3 loop-entry AO cache",
    );
    let onecenter_shell_tensor =
        onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);
    let source_stage = gxtb_kfock_stage_density_overlap_s_onecenter(
        density.view(),
        overlap.view(),
        Array2::<Real>::zeros((nao, nao)).view(),
        1,
        &basis,
        onecenter_shell_tensor.view(),
    )
    .expect("build recovered one-center source stage");

    let actual = gxtb_kfock_dense_loop_entry_global_source_producer_sym(
        &structure,
        &basis,
        density.view(),
        overlap.view(),
        &source_stage,
        Array2::<Real>::zeros((nao, nao)).view(),
    )
    .expect("decoded global source producer should feed the post-cluster3 loop-entry handoff");

    assert_matrix_close(
        actual.view(),
        loop_entry.view(),
        5.0e-12,
        "decoded global source producer through post-cluster3 loop-entry handoff",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_pre_line3220_product_source_has_ao_cache_parity_boundary() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let nao = fixture.nao;
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let loop_entry = matrix_from_rows(
        &fixture
            .cache_scan
            .post_cluster3_loop_snapshots
            .as_deref()
            .expect("curated fixture should preserve post-cluster3 loop snapshots")[0]
            .ao_fock_cache_delta,
        "binary post-cluster3 loop-entry AO cache",
    );
    let onecenter_shell_tensor =
        onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);
    let source_stage = gxtb_kfock_stage_density_overlap_s_onecenter(
        density.view(),
        overlap.view(),
        Array2::<Real>::zeros((nao, nao)).view(),
        1,
        &basis,
        onecenter_shell_tensor.view(),
    )
    .expect("build recovered one-center source stage");
    let source_family = gxtb_kfock_product_sources(&basis, density.view(), overlap.view())
        .expect("build source families for decoded producer");
    let product_source = gxtb_kfock_global_upstream_element_shell_source_producer_product_source(
        &structure,
        &basis,
        &source_family,
    )
    .expect("materialize decoded pre-line-3220 product source");

    let residual = gxtb_get_kfock_dense_exchange_product_source_residual_from_loop_entry(
        overlap.view(),
        loop_entry.view(),
        product_source.view(),
    )
    .expect("recover product-source residual from binary AO-cache loop-entry");
    assert_matrix_close(
        residual.required_product_source.view(),
        product_source.view(),
        5.0e-12,
        "decoded pre-line-3220 product source equals AO-cache recovered owner",
    );
    assert_close(
        residual.max_abs_residual,
        0.0,
        5.0e-12,
        "decoded pre-line-3220 product source residual at AO-cache boundary",
    );

    let replay = gxtb_kfock_dense_loop_entry_global_source_producer_sym(
        &structure,
        &basis,
        density.view(),
        overlap.view(),
        &source_stage,
        Array2::<Real>::zeros((nao, nao)).view(),
    )
    .expect("replay decoded product source through line-3220/3244 handoff");
    assert_matrix_close(
        replay.view(),
        loop_entry.view(),
        5.0e-12,
        "pre-line-3220 decoded product source replays to binary AO-cache loop-entry",
    );

    let handoff_contract = gxtb_get_kfock_dense_exchange_product_source_handoff_contract();
    assert_eq!(
        handoff_contract.product_source_descriptor_name,
        "iStack_920"
    );
    assert_eq!(handoff_contract.ao_cache_owner_descriptor_offset, 0x3b0);
    assert!(
        handoff_contract
            .si_context
            .contains("SI Eq. 153/159 dense exchange source handoff"),
        "pre-line-3220 parity must stay tied to the SI Eq.153/159 source handoff"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_dense_runtime_replay_wires_full_source_producer_ao_cache_parity() {
    let fixture: GxtbMfxGetKfockFixture =
        load_json(gxtb_fixture_root("water").join("mfx_get_kfock_call2.json"));
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = matrix_from_rows(&fixture.density, "binary get_kfock density");
    let overlap = matrix_from_rows(&fixture.overlap, "binary get_kfock overlap");
    let loop_entry = matrix_from_rows(
        &fixture
            .cache_scan
            .post_cluster3_loop_snapshots
            .as_deref()
            .expect("curated fixture should preserve post-cluster3 loop snapshots")[0]
            .ao_fock_cache_delta,
        "binary post-cluster3 loop-entry AO cache",
    );
    let expected_ao_cache = matrix_from_rows(
        &fixture.ao_fock_cache_after_final_symmetrization,
        "binary get_kfock final AO cache",
    );
    let onecenter_shell_tensor =
        onecenter_shell_tensor_from_current_source_candidate(&fixture, &basis);
    let historical_water_parameter_table = gxtb_kfock_parameter_table_from_element_shell_rules(
        &structure,
        &basis,
        gxtb_kfock_global_upstream_element_shell_source_producer_rules(),
    )
    .expect("materialize explicit historical water source-producer table");
    let runtime = GxtbKfockDenseFock::from_onecenter_shell_tensor(onecenter_shell_tensor)
        .expect("build recovered get_kfock dense runtime from live one-center source")
        .with_parameter_table(historical_water_parameter_table);

    let replay = runtime
        .evaluate_density(&structure, &basis, overlap.view(), density.view())
        .expect("runtime replay should wire source producer through AO-cache handoff");
    let expected_source_family = gxtb_kfock_product_sources(&basis, density.view(), overlap.view())
        .expect("build expected SI Eq.153/159 source-family");
    let expected_product_source =
        gxtb_kfock_global_upstream_element_shell_source_producer_product_source(
            &structure,
            &basis,
            &expected_source_family,
        )
        .expect("build expected pre-line-3220 product source");
    let required_product_source =
        gxtb_get_kfock_recover_dense_exchange_product_source_from_loop_entry(
            overlap.view(),
            loop_entry.view(),
        )
        .expect("recover product source from binary AO-cache loop-entry");

    assert_matrix_close(
        replay
            .source_producer_source_family
            .density_overlap_product
            .view(),
        expected_source_family.density_overlap_product.view(),
        1.0e-14,
        "runtime replay SI Eq.153 P*S source plane",
    );
    assert_matrix_close(
        replay
            .source_producer_source_family
            .half_overlap_density_overlap_product
            .view(),
        expected_source_family
            .half_overlap_density_overlap_product
            .view(),
        1.0e-14,
        "runtime replay SI Eq.159 half S*P*S source plane",
    );
    assert_matrix_close(
        replay.source_producer_source_family.density.view(),
        expected_source_family.density.view(),
        1.0e-14,
        "runtime replay SI Eq.153 density source plane",
    );
    assert_matrix_close(
        replay.dense_exchange_product_source.view(),
        expected_product_source.view(),
        5.0e-12,
        "runtime replay decoded pre-line-3220 product source",
    );
    assert_matrix_close(
        replay.dense_exchange_product_source.view(),
        required_product_source.view(),
        5.0e-12,
        "runtime replay product source equals binary AO-cache recovered owner",
    );
    assert_matrix_close(
        replay.dense_exchange_loop_entry.view(),
        loop_entry.view(),
        5.0e-12,
        "runtime replay source producer reaches binary line-3220/3244 AO-cache entry",
    );
    assert_matrix_close(
        replay.cache_assembly.final_cache.view(),
        expected_ao_cache.view(),
        1.0e-8,
        "runtime replay post-cluster3 AO-cache parity",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_product_source_residual_accepts_three_cluster_hadamard_fold() {
    let overlap = array![[1.4, 0.2], [9.0, 1.1]];
    let required_product_source = array![[2.0, -0.5], [1.2, 0.7]];
    let three_cluster_candidate_product_source = array![[1.5, -0.25], [0.8, 0.9]];
    let loop_entry = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        overlap.view(),
        required_product_source.view(),
        Array2::<Real>::zeros((2, 2)).view(),
        Array2::<Real>::zeros((2, 2)).view(),
    )
    .unwrap()
    .two_sided_overlap_product;
    let zero_matrix = Array2::<Real>::zeros((2, 2));
    let zero_vector = Array1::<Real>::zeros(2);
    let three_cluster_fold = GxtbKfockThreeClusterDescriptorFoldOutput {
        working_ao_fock_after_line2541_worker: zero_matrix.clone(),
        dense_exchange_product_after_cluster1_hadamard: zero_matrix.clone(),
        working_ao_fock_after_cluster1_copyback: zero_matrix.clone(),
        exchange_source_after_cluster2_copy: vec![0.0; 4],
        dense_exchange_product_after_cluster2_zero: zero_matrix.clone(),
        dense_exchange_product_after_cluster3_hadamard: three_cluster_candidate_product_source
            .clone(),
        cluster3_post: GxtbKfockPostCluster3SymmetricSourceFields {
            source_accumulator_after_line_3211: zero_matrix.clone(),
            left_overlap_product: zero_matrix.clone(),
            two_sided_overlap_product: zero_matrix.clone(),
            half_daxpy_workspace_after_line_3283: zero_matrix,
            scatter_target_after_line_3297: zero_vector,
        },
    };

    let expected = gxtb_get_kfock_dense_exchange_product_source_residual_from_loop_entry(
        overlap.view(),
        loop_entry.view(),
        three_cluster_candidate_product_source.view(),
    )
    .unwrap();
    let actual = gxtb_kfock_product_residual_from_fold3(
        overlap.view(),
        loop_entry.view(),
        &three_cluster_fold,
    )
    .unwrap();

    assert_matrix_close(
        actual.required_product_source.view(),
        expected.required_product_source.view(),
        1.0e-12,
        "three-cluster residual required product source",
    );
    assert_matrix_close(
        actual.candidate_product_source.view(),
        three_cluster_candidate_product_source.view(),
        1.0e-14,
        "three-cluster fold candidate product source",
    );
    assert_matrix_close(
        actual.residual.view(),
        expected.residual.view(),
        1.0e-12,
        "three-cluster fold product-source residual",
    );
    assert_eq!(
        (actual.max_abs_residual_row, actual.max_abs_residual_col),
        (0, 0),
        "largest product-source residual should come from the explicit candidate gap"
    );
    assert_close(
        actual.max_abs_residual,
        0.5,
        1.0e-12,
        "three-cluster fold product-source max residual",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_product_source_residual_accepts_fold3_post() {
    let overlap = array![[1.4, 0.2], [9.0, 1.1]];
    let required_product_source = array![[2.0, -0.5], [1.2, 0.7]];
    let three_cluster_candidate_product_source = array![[1.5, -0.25], [0.8, 0.9]];
    let loop_entry = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        overlap.view(),
        required_product_source.view(),
        Array2::<Real>::zeros((2, 2)).view(),
        Array2::<Real>::zeros((2, 2)).view(),
    )
    .unwrap()
    .two_sided_overlap_product;
    let zero_matrix = Array2::<Real>::zeros((2, 2));
    let zero_vector = Array1::<Real>::zeros(2);
    let descriptor_fold = GxtbKfockThreeClusterDescriptorFoldOutput {
        working_ao_fock_after_line2541_worker: zero_matrix.clone(),
        dense_exchange_product_after_cluster1_hadamard: zero_matrix.clone(),
        working_ao_fock_after_cluster1_copyback: zero_matrix.clone(),
        exchange_source_after_cluster2_copy: vec![0.0; 4],
        dense_exchange_product_after_cluster2_zero: zero_matrix.clone(),
        dense_exchange_product_after_cluster3_hadamard: three_cluster_candidate_product_source
            .clone(),
        cluster3_post: GxtbKfockPostCluster3SymmetricSourceFields {
            source_accumulator_after_line_3211: zero_matrix.clone(),
            left_overlap_product: zero_matrix.clone(),
            two_sided_overlap_product: zero_matrix.clone(),
            half_daxpy_workspace_after_line_3283: zero_matrix.clone(),
            scatter_target_after_line_3297: zero_vector,
        },
    };
    let post_worker_fold = GxtbKfockThreeClusterPostWorkerFoldOutput {
        descriptor_fold: descriptor_fold.clone(),
        post_cluster3_worker_descriptor: GxtbKfockPostCluster3WorkerSliceDescriptorInput {
            fixed_index: 1,
            fixed_lower_bound: 1,
            fixed_stride: 4,
            base_offset_adjustment: 0,
            dimension: 2,
            row_stride: 1,
            col_stride: 2,
        },
        post_cluster3_worker_data_after_update: vec![7.0, 8.0, 9.0, 10.0],
    };

    let expected =
        gxtb_kfock_product_residual_from_fold3(overlap.view(), loop_entry.view(), &descriptor_fold)
            .unwrap();
    let actual = gxtb_kfock_product_residual_from_fold3_post(
        overlap.view(),
        loop_entry.view(),
        &post_worker_fold,
    )
    .unwrap();

    assert_matrix_close(
        actual.required_product_source.view(),
        expected.required_product_source.view(),
        1.0e-12,
        "post-worker residual required product source",
    );
    assert_matrix_close(
        actual.candidate_product_source.view(),
        three_cluster_candidate_product_source.view(),
        1.0e-14,
        "post-worker fold candidate product source comes from descriptor fold",
    );
    assert_matrix_close(
        actual.residual.view(),
        expected.residual.view(),
        1.0e-12,
        "post-worker fold product-source residual",
    );
    assert_eq!(
        (actual.max_abs_residual_row, actual.max_abs_residual_col),
        (0, 0),
        "largest product-source residual should match descriptor-fold bridge"
    );
    assert_close(
        actual.max_abs_residual,
        expected.max_abs_residual,
        1.0e-12,
        "post-worker fold product-source max residual",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_product_source_candidate_accepts_three_cluster_hadamard_fold() {
    let three_cluster_candidate_product_source = array![[1.5, -0.25], [0.8, 0.9]];
    let zero_matrix = Array2::<Real>::zeros((2, 2));
    let zero_vector = Array1::<Real>::zeros(2);
    let descriptor_fold = GxtbKfockThreeClusterDescriptorFoldOutput {
        working_ao_fock_after_line2541_worker: zero_matrix.clone(),
        dense_exchange_product_after_cluster1_hadamard: zero_matrix.clone(),
        working_ao_fock_after_cluster1_copyback: zero_matrix.clone(),
        exchange_source_after_cluster2_copy: vec![0.0; 4],
        dense_exchange_product_after_cluster2_zero: zero_matrix.clone(),
        dense_exchange_product_after_cluster3_hadamard: three_cluster_candidate_product_source
            .clone(),
        cluster3_post: GxtbKfockPostCluster3SymmetricSourceFields {
            source_accumulator_after_line_3211: zero_matrix.clone(),
            left_overlap_product: zero_matrix.clone(),
            two_sided_overlap_product: zero_matrix.clone(),
            half_daxpy_workspace_after_line_3283: zero_matrix,
            scatter_target_after_line_3297: zero_vector,
        },
    };

    let actual = gxtb_kfock_product_candidate_from_fold3(&descriptor_fold);

    assert_matrix_close(
        actual,
        three_cluster_candidate_product_source.view(),
        1.0e-14,
        "three-cluster fold product-source candidate",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_product_source_candidate_accepts_fold3_post() {
    let three_cluster_candidate_product_source = array![[1.5, -0.25], [0.8, 0.9]];
    let zero_matrix = Array2::<Real>::zeros((2, 2));
    let zero_vector = Array1::<Real>::zeros(2);
    let descriptor_fold = GxtbKfockThreeClusterDescriptorFoldOutput {
        working_ao_fock_after_line2541_worker: zero_matrix.clone(),
        dense_exchange_product_after_cluster1_hadamard: zero_matrix.clone(),
        working_ao_fock_after_cluster1_copyback: zero_matrix.clone(),
        exchange_source_after_cluster2_copy: vec![0.0; 4],
        dense_exchange_product_after_cluster2_zero: zero_matrix.clone(),
        dense_exchange_product_after_cluster3_hadamard: three_cluster_candidate_product_source
            .clone(),
        cluster3_post: GxtbKfockPostCluster3SymmetricSourceFields {
            source_accumulator_after_line_3211: zero_matrix.clone(),
            left_overlap_product: zero_matrix.clone(),
            two_sided_overlap_product: zero_matrix.clone(),
            half_daxpy_workspace_after_line_3283: zero_matrix,
            scatter_target_after_line_3297: zero_vector,
        },
    };
    let post_worker_fold = GxtbKfockThreeClusterPostWorkerFoldOutput {
        descriptor_fold,
        post_cluster3_worker_descriptor: GxtbKfockPostCluster3WorkerSliceDescriptorInput {
            fixed_index: 1,
            fixed_lower_bound: 1,
            fixed_stride: 4,
            base_offset_adjustment: 0,
            dimension: 2,
            row_stride: 1,
            col_stride: 2,
        },
        post_cluster3_worker_data_after_update: vec![7.0, 8.0, 9.0, 10.0],
    };

    let actual = gxtb_kfock_product_candidate_from_fold3_post(&post_worker_fold);

    assert_matrix_close(
        actual,
        three_cluster_candidate_product_source.view(),
        1.0e-14,
        "post-worker fold product-source candidate",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_product_source_candidate_accepts_callsite_sources_handoff_output() {
    let three_cluster_candidate_product_source = array![[1.5, -0.25], [0.8, 0.9]];
    let zero_matrix = Array2::<Real>::zeros((2, 2));
    let zero_vector = Array1::<Real>::zeros(2);
    let descriptor_fold = GxtbKfockThreeClusterDescriptorFoldOutput {
        working_ao_fock_after_line2541_worker: zero_matrix.clone(),
        dense_exchange_product_after_cluster1_hadamard: zero_matrix.clone(),
        working_ao_fock_after_cluster1_copyback: zero_matrix.clone(),
        exchange_source_after_cluster2_copy: vec![0.0; 4],
        dense_exchange_product_after_cluster2_zero: zero_matrix.clone(),
        dense_exchange_product_after_cluster3_hadamard: three_cluster_candidate_product_source
            .clone(),
        cluster3_post: GxtbKfockPostCluster3SymmetricSourceFields {
            source_accumulator_after_line_3211: zero_matrix.clone(),
            left_overlap_product: zero_matrix.clone(),
            two_sided_overlap_product: zero_matrix.clone(),
            half_daxpy_workspace_after_line_3283: zero_matrix,
            scatter_target_after_line_3297: zero_vector,
        },
    };
    let handoff_output = GxtbKfockCallsiteSourceFamilyDenseExchangeAoCacheHandoffOutput {
        post_worker_fold: GxtbKfockThreeClusterPostWorkerFoldOutput {
            descriptor_fold,
            post_cluster3_worker_descriptor: GxtbKfockPostCluster3WorkerSliceDescriptorInput {
                fixed_index: 1,
                fixed_lower_bound: 1,
                fixed_stride: 4,
                base_offset_adjustment: 0,
                dimension: 2,
                row_stride: 1,
                col_stride: 2,
            },
            post_cluster3_worker_data_after_update: vec![7.0, 8.0, 9.0, 10.0],
        },
        ao_cache_handoff: GxtbKfockCacheAssembly {
            before_final_symmetrization: Array2::<Real>::from_elem((2, 2), 3.0),
            final_cache: Array2::<Real>::from_elem((2, 2), 4.0),
        },
    };

    let actual = gxtb_kfock_product_candidate_from_callsite_handoff(&handoff_output);

    assert_matrix_close(
        actual,
        three_cluster_candidate_product_source.view(),
        1.0e-14,
        "callsite-source-family output product-source candidate",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_product_source_residual_accepts_callsite_sources_handoff_output() {
    let overlap = array![[1.4, 0.2], [9.0, 1.1]];
    let required_product_source = array![[2.0, -0.5], [1.2, 0.7]];
    let three_cluster_candidate_product_source = array![[1.5, -0.25], [0.8, 0.9]];
    let loop_entry = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        overlap.view(),
        required_product_source.view(),
        Array2::<Real>::zeros((2, 2)).view(),
        Array2::<Real>::zeros((2, 2)).view(),
    )
    .unwrap()
    .two_sided_overlap_product;
    let zero_matrix = Array2::<Real>::zeros((2, 2));
    let zero_vector = Array1::<Real>::zeros(2);
    let descriptor_fold = GxtbKfockThreeClusterDescriptorFoldOutput {
        working_ao_fock_after_line2541_worker: zero_matrix.clone(),
        dense_exchange_product_after_cluster1_hadamard: zero_matrix.clone(),
        working_ao_fock_after_cluster1_copyback: zero_matrix.clone(),
        exchange_source_after_cluster2_copy: vec![0.0; 4],
        dense_exchange_product_after_cluster2_zero: zero_matrix.clone(),
        dense_exchange_product_after_cluster3_hadamard: three_cluster_candidate_product_source
            .clone(),
        cluster3_post: GxtbKfockPostCluster3SymmetricSourceFields {
            source_accumulator_after_line_3211: zero_matrix.clone(),
            left_overlap_product: zero_matrix.clone(),
            two_sided_overlap_product: zero_matrix.clone(),
            half_daxpy_workspace_after_line_3283: zero_matrix.clone(),
            scatter_target_after_line_3297: zero_vector,
        },
    };
    let post_worker_fold = GxtbKfockThreeClusterPostWorkerFoldOutput {
        descriptor_fold,
        post_cluster3_worker_descriptor: GxtbKfockPostCluster3WorkerSliceDescriptorInput {
            fixed_index: 1,
            fixed_lower_bound: 1,
            fixed_stride: 4,
            base_offset_adjustment: 0,
            dimension: 2,
            row_stride: 1,
            col_stride: 2,
        },
        post_cluster3_worker_data_after_update: vec![7.0, 8.0, 9.0, 10.0],
    };
    let handoff_output = GxtbKfockCallsiteSourceFamilyDenseExchangeAoCacheHandoffOutput {
        post_worker_fold: post_worker_fold.clone(),
        ao_cache_handoff: GxtbKfockCacheAssembly {
            before_final_symmetrization: Array2::<Real>::from_elem((2, 2), 3.0),
            final_cache: Array2::<Real>::from_elem((2, 2), 4.0),
        },
    };

    let expected = gxtb_kfock_product_residual_from_fold3_post(
        overlap.view(),
        loop_entry.view(),
        &post_worker_fold,
    )
    .unwrap();
    let actual = gxtb_kfock_product_residual_from_callsite_handoff(
        overlap.view(),
        loop_entry.view(),
        &handoff_output,
    )
    .unwrap();

    assert_matrix_close(
        actual.required_product_source.view(),
        expected.required_product_source.view(),
        1.0e-12,
        "callsite-source-family output residual required product source",
    );
    assert_matrix_close(
        actual.candidate_product_source.view(),
        three_cluster_candidate_product_source.view(),
        1.0e-14,
        "callsite-source-family output residual candidate comes from embedded fold",
    );
    assert_matrix_close(
        actual.residual.view(),
        expected.residual.view(),
        1.0e-12,
        "callsite-source-family output product-source residual",
    );
    assert_close(
        actual.max_abs_residual,
        expected.max_abs_residual,
        1.0e-12,
        "callsite-source-family output product-source max residual",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_product_source_residual_cmp_accepts_callsite_sources_handoff_output() {
    let overlap = array![[1.4, 0.2], [9.0, 1.1]];
    let required_product_source = array![[2.0, -0.5], [1.2, 0.7]];
    let source_stage_candidate = array![[1.5, -0.25], [0.8, 0.9]];
    let three_cluster_candidate_product_source = array![[1.7, -0.4], [1.0, 0.75]];
    let loop_entry = gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment(
        overlap.view(),
        required_product_source.view(),
        Array2::<Real>::zeros((2, 2)).view(),
        Array2::<Real>::zeros((2, 2)).view(),
    )
    .unwrap()
    .two_sided_overlap_product;
    let source_stage = GxtbKfockSourceStage {
        source_column_count: 1,
        one_based_column: 1,
        density_overlap_workspace: Array2::<Real>::zeros((2, 2)),
        density_overlap_product: source_stage_candidate.clone(),
        onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
            density_column_source: Array1::zeros(2),
            density_overlap_diagonal_source: Array1::zeros(2),
            product_row_sum_source: Array1::zeros(2),
        },
        onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
            onsite_fx_density_column: Array1::zeros(2),
            onsite_fx_density_overlap_diagonal: Array1::zeros(2),
            onsite_fx_product_row_sum: Array1::zeros(2),
        },
    };
    let zero_matrix = Array2::<Real>::zeros((2, 2));
    let zero_vector = Array1::<Real>::zeros(2);
    let descriptor_fold = GxtbKfockThreeClusterDescriptorFoldOutput {
        working_ao_fock_after_line2541_worker: zero_matrix.clone(),
        dense_exchange_product_after_cluster1_hadamard: zero_matrix.clone(),
        working_ao_fock_after_cluster1_copyback: zero_matrix.clone(),
        exchange_source_after_cluster2_copy: vec![0.0; 4],
        dense_exchange_product_after_cluster2_zero: zero_matrix.clone(),
        dense_exchange_product_after_cluster3_hadamard: three_cluster_candidate_product_source
            .clone(),
        cluster3_post: GxtbKfockPostCluster3SymmetricSourceFields {
            source_accumulator_after_line_3211: zero_matrix.clone(),
            left_overlap_product: zero_matrix.clone(),
            two_sided_overlap_product: zero_matrix.clone(),
            half_daxpy_workspace_after_line_3283: zero_matrix.clone(),
            scatter_target_after_line_3297: zero_vector,
        },
    };
    let handoff_output = GxtbKfockCallsiteSourceFamilyDenseExchangeAoCacheHandoffOutput {
        post_worker_fold: GxtbKfockThreeClusterPostWorkerFoldOutput {
            descriptor_fold,
            post_cluster3_worker_descriptor: GxtbKfockPostCluster3WorkerSliceDescriptorInput {
                fixed_index: 1,
                fixed_lower_bound: 1,
                fixed_stride: 4,
                base_offset_adjustment: 0,
                dimension: 2,
                row_stride: 1,
                col_stride: 2,
            },
            post_cluster3_worker_data_after_update: vec![7.0, 8.0, 9.0, 10.0],
        },
        ao_cache_handoff: GxtbKfockCacheAssembly {
            before_final_symmetrization: Array2::<Real>::from_elem((2, 2), 3.0),
            final_cache: Array2::<Real>::from_elem((2, 2), 4.0),
        },
    };

    let expected = gxtb_kfock_product_residual_vs_candidate(
        overlap.view(),
        loop_entry.view(),
        &source_stage,
        three_cluster_candidate_product_source.view(),
    )
    .unwrap();
    let actual = gxtb_kfock_product_residual_vs_callsite_handoff(
        overlap.view(),
        loop_entry.view(),
        &source_stage,
        &handoff_output,
    )
    .unwrap();

    assert_matrix_close(
        actual.source_stage.residual.view(),
        expected.source_stage.residual.view(),
        1.0e-12,
        "callsite-source-family comparison source-stage residual",
    );
    assert_matrix_close(
        actual.current.candidate_product_source.view(),
        three_cluster_candidate_product_source.view(),
        1.0e-14,
        "callsite-source-family comparison current candidate comes from embedded fold",
    );
    assert_matrix_close(
        actual.current.residual.view(),
        expected.current.residual.view(),
        1.0e-12,
        "callsite-source-family comparison current residual",
    );
    assert_close(
        actual.max_abs_residual_delta,
        -0.2,
        1.0e-12,
        "callsite-source-family current max residual minus source-stage max residual",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_dense_exchange_ao_cache_handoff_consumes_released_source_stage() {
    let dense_exchange_workspace = array![[0.4, -0.2, 0.1], [0.7, 0.5, -0.3], [-0.6, 0.2, 0.9]];
    let overlap = array![[1.2, -0.3, 0.5], [99.0, 0.7, -1.1], [88.0, 77.0, 1.6]];
    let density_overlap_source = array![[0.2, -0.4, 0.6], [0.8, 1.0, -1.2], [-1.4, 1.6, 1.8]];
    let onsite_fx_density_column = array![0.5, -1.0, 0.25];
    let onsite_fx_density_overlap_diagonal = array![1.5, -0.5, 0.75];
    let onsite_fx_product_row_sum = array![2.0, -4.0, 6.0];
    let dense_exchange_product_scratch = Array2::<Real>::from_elem((3, 3), -8.0);
    let target_indices = [0usize, 4, 8];
    let final_worker_scale = 0.5;

    let source_stage = GxtbKfockSourceStage {
        source_column_count: 1,
        one_based_column: 1,
        density_overlap_workspace: dense_exchange_workspace.clone(),
        density_overlap_product: density_overlap_source.clone(),
        onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
            density_column_source: Array1::zeros(3),
            density_overlap_diagonal_source: Array1::zeros(3),
            product_row_sum_source: Array1::zeros(3),
        },
        onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
            onsite_fx_density_column: onsite_fx_density_column.clone(),
            onsite_fx_density_overlap_diagonal: onsite_fx_density_overlap_diagonal.clone(),
            onsite_fx_product_row_sum: onsite_fx_product_row_sum.clone(),
        },
    };

    let expected = gxtb_kfock_dense_handoff_sym(
        dense_exchange_workspace.view(),
        overlap.view(),
        density_overlap_source.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        &target_indices,
        final_worker_scale,
    )
    .unwrap();

    let actual = gxtb_kfock_dense_handoff_stage_sym(
        overlap.view(),
        &source_stage,
        dense_exchange_product_scratch.view(),
        &target_indices,
        final_worker_scale,
    )
    .unwrap();

    assert_matrix_close(
        actual.before_final_symmetrization.view(),
        expected.before_final_symmetrization.view(),
        1.0e-14,
        "source-stage dense-exchange AO-cache handoff before final symmetrization",
    );
    assert_matrix_close(
        actual.final_cache.view(),
        expected.final_cache.view(),
        1.0e-14,
        "source-stage dense-exchange AO-cache handoff after final symmetrization",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_dense_exchange_ao_cache_handoff_accepts_released_product_source() {
    let dense_exchange_workspace = array![[0.4, -0.2, 0.1], [0.7, 0.5, -0.3], [-0.6, 0.2, 0.9]];
    let overlap = array![[1.2, -0.3, 0.5], [99.0, 0.7, -1.1], [88.0, 77.0, 1.6]];
    let source_stage_product = array![[0.2, -0.4, 0.6], [0.8, 1.0, -1.2], [-1.4, 1.6, 1.8]];
    let recovered_product_source = array![[1.2, 0.3, -0.8], [-0.6, 0.9, 0.4], [0.7, -1.1, 0.5]];
    let onsite_fx_density_column = array![0.5, -1.0, 0.25];
    let onsite_fx_density_overlap_diagonal = array![1.5, -0.5, 0.75];
    let onsite_fx_product_row_sum = array![2.0, -4.0, 6.0];
    let dense_exchange_product_scratch = Array2::<Real>::from_elem((3, 3), -8.0);
    let target_indices = [0usize, 4, 8];
    let final_worker_scale = 0.5;

    let source_stage = GxtbKfockSourceStage {
        source_column_count: 1,
        one_based_column: 1,
        density_overlap_workspace: dense_exchange_workspace.clone(),
        density_overlap_product: source_stage_product,
        onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
            density_column_source: Array1::zeros(3),
            density_overlap_diagonal_source: Array1::zeros(3),
            product_row_sum_source: Array1::zeros(3),
        },
        onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
            onsite_fx_density_column: onsite_fx_density_column.clone(),
            onsite_fx_density_overlap_diagonal: onsite_fx_density_overlap_diagonal.clone(),
            onsite_fx_product_row_sum: onsite_fx_product_row_sum.clone(),
        },
    };

    let expected = gxtb_kfock_dense_handoff_sym(
        dense_exchange_workspace.view(),
        overlap.view(),
        recovered_product_source.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        &target_indices,
        final_worker_scale,
    )
    .unwrap();

    let actual = gxtb_kfock_dense_handoff_stage_product_sym(
        overlap.view(),
        &source_stage,
        recovered_product_source.view(),
        dense_exchange_product_scratch.view(),
        &target_indices,
        final_worker_scale,
    )
    .unwrap();

    assert_matrix_close(
        actual.before_final_symmetrization.view(),
        expected.before_final_symmetrization.view(),
        1.0e-14,
        "recovered product-source dense-exchange AO-cache handoff before final symmetrization",
    );
    assert_matrix_close(
        actual.final_cache.view(),
        expected.final_cache.view(),
        1.0e-14,
        "recovered product-source dense-exchange AO-cache handoff after final symmetrization",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_dense_handoff_accepts_three_cluster_hadamard_product_source() {
    let dense_exchange_workspace = array![[0.4, -0.2, 0.1], [0.7, 0.5, -0.3], [-0.6, 0.2, 0.9]];
    let overlap = array![[1.2, -0.3, 0.5], [99.0, 0.7, -1.1], [88.0, 77.0, 1.6]];
    let source_stage_product = array![[0.2, -0.4, 0.6], [0.8, 1.0, -1.2], [-1.4, 1.6, 1.8]];
    let three_cluster_product_source = array![[1.2, 0.3, -0.8], [-0.6, 0.9, 0.4], [0.7, -1.1, 0.5]];
    let onsite_fx_density_column = array![0.5, -1.0, 0.25];
    let onsite_fx_density_overlap_diagonal = array![1.5, -0.5, 0.75];
    let onsite_fx_product_row_sum = array![2.0, -4.0, 6.0];
    let dense_exchange_product_scratch = Array2::<Real>::from_elem((3, 3), -8.0);
    let target_indices = [0usize, 4, 8];
    let final_worker_scale = 0.5;

    let source_stage = GxtbKfockSourceStage {
        source_column_count: 1,
        one_based_column: 1,
        density_overlap_workspace: dense_exchange_workspace.clone(),
        density_overlap_product: source_stage_product,
        onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
            density_column_source: Array1::zeros(3),
            density_overlap_diagonal_source: Array1::zeros(3),
            product_row_sum_source: Array1::zeros(3),
        },
        onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
            onsite_fx_density_column: onsite_fx_density_column.clone(),
            onsite_fx_density_overlap_diagonal: onsite_fx_density_overlap_diagonal.clone(),
            onsite_fx_product_row_sum: onsite_fx_product_row_sum.clone(),
        },
    };
    let zero_matrix = Array2::<Real>::zeros((3, 3));
    let zero_vector = Array1::<Real>::zeros(3);
    let three_cluster_fold = GxtbKfockThreeClusterDescriptorFoldOutput {
        working_ao_fock_after_line2541_worker: zero_matrix.clone(),
        dense_exchange_product_after_cluster1_hadamard: zero_matrix.clone(),
        working_ao_fock_after_cluster1_copyback: zero_matrix.clone(),
        exchange_source_after_cluster2_copy: vec![0.0; 9],
        dense_exchange_product_after_cluster2_zero: zero_matrix.clone(),
        dense_exchange_product_after_cluster3_hadamard: three_cluster_product_source.clone(),
        cluster3_post: GxtbKfockPostCluster3SymmetricSourceFields {
            source_accumulator_after_line_3211: zero_matrix.clone(),
            left_overlap_product: zero_matrix.clone(),
            two_sided_overlap_product: zero_matrix.clone(),
            half_daxpy_workspace_after_line_3283: zero_matrix,
            scatter_target_after_line_3297: zero_vector,
        },
    };

    let expected = gxtb_kfock_dense_handoff_stage_product_sym(
        overlap.view(),
        &source_stage,
        three_cluster_product_source.view(),
        dense_exchange_product_scratch.view(),
        &target_indices,
        final_worker_scale,
    )
    .unwrap();

    let actual = gxtb_kfock_dense_handoff_fold3_product_sym(
        overlap.view(),
        &source_stage,
        &three_cluster_fold,
        dense_exchange_product_scratch.view(),
        &target_indices,
        final_worker_scale,
    )
    .unwrap();

    assert_matrix_close(
        actual.before_final_symmetrization.view(),
        expected.before_final_symmetrization.view(),
        1.0e-14,
        "three-cluster Hadamard product-source dense-exchange AO-cache handoff before final symmetrization",
    );
    assert_matrix_close(
        actual.final_cache.view(),
        expected.final_cache.view(),
        1.0e-14,
        "three-cluster Hadamard product-source dense-exchange AO-cache handoff after final symmetrization",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_dense_handoff_accepts_fold3_post() {
    let dense_exchange_workspace = array![[0.4, -0.2, 0.1], [0.7, 0.5, -0.3], [-0.6, 0.2, 0.9]];
    let overlap = array![[1.2, -0.3, 0.5], [99.0, 0.7, -1.1], [88.0, 77.0, 1.6]];
    let source_stage_product = array![[0.2, -0.4, 0.6], [0.8, 1.0, -1.2], [-1.4, 1.6, 1.8]];
    let three_cluster_product_source = array![[1.2, 0.3, -0.8], [-0.6, 0.9, 0.4], [0.7, -1.1, 0.5]];
    let onsite_fx_density_column = array![0.5, -1.0, 0.25];
    let onsite_fx_density_overlap_diagonal = array![1.5, -0.5, 0.75];
    let onsite_fx_product_row_sum = array![2.0, -4.0, 6.0];
    let dense_exchange_product_scratch = Array2::<Real>::from_elem((3, 3), -8.0);
    let target_indices = [0usize, 4, 8];
    let final_worker_scale = 0.5;

    let source_stage = GxtbKfockSourceStage {
        source_column_count: 1,
        one_based_column: 1,
        density_overlap_workspace: dense_exchange_workspace,
        density_overlap_product: source_stage_product,
        onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
            density_column_source: Array1::zeros(3),
            density_overlap_diagonal_source: Array1::zeros(3),
            product_row_sum_source: Array1::zeros(3),
        },
        onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
            onsite_fx_density_column,
            onsite_fx_density_overlap_diagonal,
            onsite_fx_product_row_sum,
        },
    };
    let zero_matrix = Array2::<Real>::zeros((3, 3));
    let zero_vector = Array1::<Real>::zeros(3);
    let descriptor_fold = GxtbKfockThreeClusterDescriptorFoldOutput {
        working_ao_fock_after_line2541_worker: zero_matrix.clone(),
        dense_exchange_product_after_cluster1_hadamard: zero_matrix.clone(),
        working_ao_fock_after_cluster1_copyback: zero_matrix.clone(),
        exchange_source_after_cluster2_copy: vec![0.0; 9],
        dense_exchange_product_after_cluster2_zero: zero_matrix.clone(),
        dense_exchange_product_after_cluster3_hadamard: three_cluster_product_source,
        cluster3_post: GxtbKfockPostCluster3SymmetricSourceFields {
            source_accumulator_after_line_3211: zero_matrix.clone(),
            left_overlap_product: zero_matrix.clone(),
            two_sided_overlap_product: zero_matrix.clone(),
            half_daxpy_workspace_after_line_3283: zero_matrix,
            scatter_target_after_line_3297: zero_vector,
        },
    };
    let post_worker_fold = GxtbKfockThreeClusterPostWorkerFoldOutput {
        descriptor_fold: descriptor_fold.clone(),
        post_cluster3_worker_descriptor: GxtbKfockPostCluster3WorkerSliceDescriptorInput {
            fixed_index: 1,
            fixed_lower_bound: 1,
            fixed_stride: 4,
            base_offset_adjustment: 0,
            dimension: 3,
            row_stride: 1,
            col_stride: 3,
        },
        post_cluster3_worker_data_after_update: vec![7.0; 9],
    };

    let expected = gxtb_kfock_dense_handoff_fold3_product_sym(
        overlap.view(),
        &source_stage,
        &descriptor_fold,
        dense_exchange_product_scratch.view(),
        &target_indices,
        final_worker_scale,
    )
    .unwrap();

    let actual = gxtb_kfock_dense_handoff_fold3_post_sym(
        overlap.view(),
        &source_stage,
        &post_worker_fold,
        dense_exchange_product_scratch.view(),
        &target_indices,
        final_worker_scale,
    )
    .unwrap();

    assert_matrix_close(
        actual.before_final_symmetrization.view(),
        expected.before_final_symmetrization.view(),
        1.0e-14,
        "three-cluster post-worker dense-exchange AO-cache handoff before final symmetrization",
    );
    assert_matrix_close(
        actual.final_cache.view(),
        expected.final_cache.view(),
        1.0e-14,
        "three-cluster post-worker dense-exchange AO-cache handoff after final symmetrization",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_with_post3_worker_rewrites_selected_slice() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let nao = basis.nao;
    let nat = structure.natoms;

    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.05 + 0.009 * (row * nao + col + 1) as Real
    });
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 1,
        mirror_cursor_start: 0,
    };
    let worker_primary_source = array![0.42];
    let worker_primary_weight_source = array![99.0, -0.35];
    let worker_left_source = array![-0.18];
    let worker_right_source = array![0.73];
    let worker_quadratic_source = array![-0.51];
    let worker_diagonal_source = array![99.0, 0.44];
    let worker_secondary_source = array![99.0, -0.27];
    let worker_tail_primary_weight = array![0.31];
    let worker_tail_diagonal_secondary_weight = array![99.0, -0.63];
    let worker_tail_mirror_weight = array![99.0];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: worker_tail_primary_weight.view(),
        diagonal_secondary_weight: worker_tail_diagonal_secondary_weight.view(),
        mirror_weight: worker_tail_mirror_weight.view(),
    };
    let source_slots = [GxtbKfockOutlinedWorkerSourceViewSlot::SameIndex(
        GxtbKfockOutlinedWorkerSameIndexSourceViewSlot {
            source_views: GxtbKfockOutlinedWorkerSameIndexSourceViews {
                source_count: 1,
                primary_source: worker_primary_source.view(),
                primary_weight: worker_primary_weight_source.view(),
                left_column_scale: -0.8,
                left_source: worker_left_source.view(),
                right_column_scale: 0.45,
                right_source: worker_right_source.view(),
                quadratic_column_scale: -0.22,
                quadratic_source: worker_quadratic_source.view(),
                diagonal_source: worker_diagonal_source.view(),
                secondary_source: worker_secondary_source.view(),
                curvature_scale: 0.17,
            },
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: 0.12,
            secondary_accumulator: -0.09,
            main_weight: 0.58,
            secondary_weight: -0.41,
        },
    )];
    let expected_working_ao_fock_after_line2541 = gxtb_kfock_rewrite_ao_fock(
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views.clone(),
        &source_slots,
    )
    .unwrap();
    assert!(
        (expected_working_ao_fock_after_line2541[[0, 1]] - working_ao_fock_before[[0, 1]]).abs()
            > 1.0e-15,
        "fold fixture must exercise the line-2541 var_710 rewrite"
    );

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.23 + 0.006 * (row_shell + 3 * col_shell) as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.12 - 0.008 * (row_atom + 2 * col_atom) as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for atom_a in 0..nat {
        for local_a in 0..basis.nsh_at[atom_a] {
            for atom_b in 0..nat {
                for local_b in 0..basis.nsh_at[atom_b] {
                    fx_tensor[[local_b, local_a, atom_b, atom_a]] = 0.021 + 0.005 * local_b as Real
                        - 0.004 * local_a as Real
                        + 0.013 * atom_b as Real
                        + 0.007 * atom_a as Real;
                    ri_tensor[[local_b, local_a, atom_b, atom_a]] =
                        -0.018 + 0.006 * local_b as Real + 0.002 * local_a as Real
                            - 0.011 * atom_b as Real
                            + 0.009 * atom_a as Real;
                }
            }
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.31,
        atom_prefactor: 0.17,
        onsite_fx_prefactor: -0.43,
        onsite_ri_prefactor: 0.29,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);

    let mut exchange_source_initial = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_initial.push(0.2 + 0.017 * (row + 7 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };

    let cluster3_current_density_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.15 + 0.011 * (2 * row + 5 * col) as Real
    });
    let symmetric_source_matrix = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.07 + 0.015 * (row + 3 * col) as Real
        } else {
            0.07 + 0.015 * (col + 3 * row) as Real
        }
    });
    let onsite_fx_density_column = Array1::from_shape_fn(nao, |index| -0.11 + 0.02 * index as Real);
    let onsite_fx_density_overlap_diagonal =
        Array1::from_shape_fn(nao, |index| 0.06 - 0.03 * index as Real);
    let onsite_fx_product_row_sum = Array1::from_shape_fn(nao, |index| 0.8 + 0.1 * index as Real);
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -1.25);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 1.75);
    let scatter_target = Array1::from_shape_fn(nao + 4, |index| -4.0 + index as Real);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();

    let post_worker_fields = GxtbKfockPostCluster3WorkerX64DescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        fixed_dim_lower_bound: 3,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
    };
    let post_worker_fixed_index = 4;
    let post_worker_scale = 2.5;
    let mut post_worker_data = Vec::with_capacity(2 * nao * nao);
    for fixed in 0..2 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(1.0 + 0.01 * (row + 10 * col + 100 * fixed) as Real);
            }
        }
    }

    let descriptor =
        gxtb_kfock_post3_slice_desc_x64(post_worker_fixed_index, post_worker_fields).unwrap();
    let mut expected_post_worker_data = post_worker_data.clone();
    {
        let selected = gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut(
            &mut expected_post_worker_data,
            descriptor,
        )
        .unwrap();
        gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(
            selected,
            post_worker_scale,
        )
        .unwrap();
    }

    let actual = gxtb_kfock_fold3_post(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views.clone(),
        &source_slots,
        &scales,
        exchange_source_initial,
        cluster2_descriptor,
        cluster3_current_density_source.view(),
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_eq!(
        actual.post_cluster3_worker_descriptor, descriptor,
        "post-cluster3 fcn.0801667b x64 descriptor is preserved in the folded output"
    );
    for ((row, col), &value) in actual
        .descriptor_fold
        .working_ao_fock_after_line2541_worker
        .indexed_iter()
    {
        assert_close(
            value,
            expected_working_ao_fock_after_line2541[[row, col]],
            1.0e-15,
            &format!("folded line-2541 var_710({row},{col})"),
        );
    }
    assert!(
        actual
            .descriptor_fold
            .dense_exchange_product_after_cluster3_hadamard
            .iter()
            .any(|value| value.abs() > 1.0e-15),
        "post-worker fold must still execute the three-cluster producer before fcn.0801667b"
    );
    for (index, (&value, &expected)) in actual
        .post_cluster3_worker_data_after_update
        .iter()
        .zip(expected_post_worker_data.iter())
        .enumerate()
    {
        assert_close(
            value,
            expected,
            1.0e-15,
            &format!("post-cluster3 worker folded storage data({index})"),
        );
    }
    assert_eq!(
        actual.post_cluster3_worker_data_after_update[..nao * nao],
        post_worker_data[..nao * nao],
        "fcn.0801667b fixed-index update must leave the unselected descriptor slice untouched"
    );

    let selected_offset = nao * nao;
    assert_close(
        actual.post_cluster3_worker_data_after_update[selected_offset],
        -0.5 * post_worker_scale * post_worker_data[selected_offset],
        1.0e-15,
        "fcn.0801667b folded diagonal scale",
    );
    assert_close(
        actual.post_cluster3_worker_data_after_update[selected_offset + 1],
        -0.25
            * post_worker_scale
            * (post_worker_data[selected_offset + 1] + post_worker_data[selected_offset + nao]),
        1.0e-15,
        "fcn.0801667b folded symmetric off-diagonal pair",
    );

    assert!(
        gxtb_kfock_fold3_post(
            &basis,
            working_ao_fock_before.view(),
            loop_input,
            tail_weight_views,
            &source_slots,
            &scales,
            Vec::new(),
            cluster2_descriptor,
            cluster3_current_density_source.view(),
            symmetric_source_matrix.view(),
            onsite_fx_density_column.view(),
            onsite_fx_density_overlap_diagonal.view(),
            onsite_fx_product_row_sum.view(),
            dense_exchange_product_scratch.view(),
            half_daxpy_workspace_scratch.view(),
            scatter_target.view(),
            &scatter_indices,
            post_worker_data,
            post_worker_fixed_index,
            post_worker_fields,
            post_worker_scale,
        )
        .is_err(),
        "post-worker orchestration must not hide an invalid earlier three-cluster source"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_with_complete_sources_preserves_descriptor_sources() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();

    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.08 + 0.013 * row as Real - 0.009 * col as Real
    });
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 0,
        mirror_cursor_start: 0,
    };
    let empty = Array1::<Real>::zeros(0);
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: empty.view(),
        diagonal_secondary_weight: empty.view(),
        mirror_weight: empty.view(),
    };
    let source_slots: Vec<GxtbKfockOutlinedWorkerSourceViewSlot<'_>> = Vec::new();

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.19 + 0.011 * row_shell as Real - 0.004 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.31 + 0.02 * row_atom as Real + 0.015 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for atom_a in 0..nat {
        for local_a in 0..basis.nsh_at[atom_a] {
            for atom_b in 0..nat {
                for local_b in 0..basis.nsh_at[atom_b] {
                    fx_tensor[[local_b, local_a, atom_b, atom_a]] = 0.07 + 0.01 * local_b as Real
                        - 0.006 * local_a as Real
                        + 0.004 * atom_b as Real
                        + 0.003 * atom_a as Real;
                    ri_tensor[[local_b, local_a, atom_b, atom_a]] =
                        -0.05 + 0.008 * local_b as Real + 0.005 * local_a as Real
                            - 0.002 * atom_b as Real
                            + 0.009 * atom_a as Real;
                }
            }
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.37,
        atom_prefactor: 0.23,
        onsite_fx_prefactor: -0.41,
        onsite_ri_prefactor: 0.29,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);

    let exchange_source_initial: Vec<Real> = (0..nao * nao)
        .map(|index| -0.4 + 0.017 * index as Real)
        .collect();
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };

    let cluster2_shell_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        2.0 + 0.1 * row as Real + 0.01 * col as Real
    });
    let cluster2_atom_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        3.0 + 0.2 * row as Real + 0.02 * col as Real
    });
    let cluster2_onsite_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        4.0 + 0.3 * row as Real + 0.03 * col as Real
    });
    let cluster3_shell_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        5.0 + 0.4 * row as Real + 0.04 * col as Real
    });
    let cluster3_atom_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        6.0 + 0.5 * row as Real + 0.05 * col as Real
    });
    let cluster3_onsite_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        7.0 + 0.6 * row as Real + 0.06 * col as Real
    });
    let complete_sources = GxtbKfockHadamardCompleteSourceInputs {
        cluster2_shell_source: cluster2_shell_source.view(),
        cluster2_atom_source: cluster2_atom_source.view(),
        cluster2_onsite_source: cluster2_onsite_source.view(),
        cluster3_shell_source: cluster3_shell_source.view(),
        cluster3_atom_source: cluster3_atom_source.view(),
        cluster3_onsite_source: cluster3_onsite_source.view(),
    };
    let descriptor_sources = GxtbKfockHadamardDescriptorSources {
        density_overlap_source_matrix: Some(working_ao_fock_before.view()),
        cluster2_shell_source: Some(cluster2_shell_source.view()),
        cluster2_atom_source: Some(cluster2_atom_source.view()),
        cluster2_onsite_source: Some(cluster2_onsite_source.view()),
        cluster3_shell_source: Some(cluster3_shell_source.view()),
        cluster3_atom_source: Some(cluster3_atom_source.view()),
        cluster3_onsite_source: Some(cluster3_onsite_source.view()),
    };

    let symmetric_source_matrix = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.11 + 0.014 * row as Real + 0.021 * col as Real
        } else {
            0.11 + 0.014 * col as Real + 0.021 * row as Real
        }
    });
    let onsite_fx_density_column = Array1::from_shape_fn(nao, |index| -0.07 + 0.03 * index as Real);
    let onsite_fx_density_overlap_diagonal =
        Array1::from_shape_fn(nao, |index| 0.09 - 0.02 * index as Real);
    let onsite_fx_product_row_sum = Array1::from_shape_fn(nao, |index| 0.7 + 0.08 * index as Real);
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.6);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 0.8);
    let scatter_target = Array1::from_shape_fn(nao + 2, |index| 0.5 + index as Real);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();

    let mut expected_density_overlap_product = Array2::<Real>::zeros((nao, nao));
    gxtb_get_kfock_hadamard_cluster_add_from_released_descriptors(
        &mut expected_density_overlap_product,
        &basis,
        GxtbKfockHadamardClusterKind::Cluster1,
        &descriptor_sources,
        &shared_scales,
    )
    .unwrap();
    let expected_cluster1 = expected_density_overlap_product.clone();
    let expected_working_ao_fock_copyback = expected_cluster1.clone();

    gxtb_get_kfock_hadamard_cluster_add_from_released_descriptors(
        &mut expected_density_overlap_product,
        &basis,
        GxtbKfockHadamardClusterKind::Cluster2,
        &descriptor_sources,
        &shared_scales,
    )
    .unwrap();
    let mut expected_exchange_source = exchange_source_initial.clone();
    gxtb_get_kfock_apply_cluster2_post_hadamard_copy_and_zero(
        &mut expected_exchange_source,
        cluster2_descriptor,
        &mut expected_density_overlap_product,
    )
    .unwrap();
    let expected_cluster2_zero = expected_density_overlap_product.clone();

    gxtb_get_kfock_hadamard_cluster_add_from_released_descriptors(
        &mut expected_density_overlap_product,
        &basis,
        GxtbKfockHadamardClusterKind::Cluster3,
        &descriptor_sources,
        &shared_scales,
    )
    .unwrap();
    let expected_cluster3 = expected_density_overlap_product.clone();
    let expected_cluster3_post =
        gxtb_get_kfock_apply_cluster3_post_hadamard_symmetric_source_sequence(
            expected_working_ao_fock_copyback.view(),
            symmetric_source_matrix.view(),
            expected_density_overlap_product.view(),
            onsite_fx_density_column.view(),
            onsite_fx_density_overlap_diagonal.view(),
            onsite_fx_product_row_sum.view(),
            dense_exchange_product_scratch.view(),
            half_daxpy_workspace_scratch.view(),
            scatter_target.view(),
            &scatter_indices,
        )
        .unwrap();

    let actual = gxtb_kfock_fold3_complete(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views,
        &source_slots,
        &scales,
        exchange_source_initial,
        cluster2_descriptor,
        complete_sources,
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();

    assert_eq!(
        actual.working_ao_fock_after_line2541_worker,
        working_ao_fock_before
    );
    assert_eq!(
        actual.dense_exchange_product_after_cluster1_hadamard,
        expected_cluster1
    );
    assert_eq!(
        actual.working_ao_fock_after_cluster1_copyback,
        expected_working_ao_fock_copyback
    );
    assert_eq!(
        actual.exchange_source_after_cluster2_copy,
        expected_exchange_source
    );
    assert_eq!(
        actual.dense_exchange_product_after_cluster2_zero,
        expected_cluster2_zero
    );
    assert_eq!(
        actual.dense_exchange_product_after_cluster3_hadamard,
        expected_cluster3
    );
    assert_eq!(actual.cluster3_post, expected_cluster3_post);
    assert_close(
        actual.exchange_source_after_cluster2_copy[0],
        expected_exchange_source[0],
        0.0,
        "complete late-source fold copies descriptor-driven cluster2 result",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_from_matrices_with_complete_sources_matches_slots() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 1,
        mirror_cursor_start: 0,
    };
    let stage = GxtbKfockPreWorkerStage {
        source_stage: GxtbKfockSourceStage {
            source_column_count: 1,
            one_based_column: 1,
            density_overlap_workspace: Array2::from_shape_fn((nao, nao), |(row, col)| {
                0.4 + 0.03 * row as Real - 0.02 * col as Real
            }),
            density_overlap_product: Array2::zeros((nao, nao)),
            onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
                density_column_source: array![0.7, -0.2],
                density_overlap_diagonal_source: array![0.3, 0.5],
                product_row_sum_source: array![-0.4, 0.9],
            },
            onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
                onsite_fx_density_column: Array1::from_shape_fn(nao, |index| {
                    -0.08 + 0.025 * index as Real
                }),
                onsite_fx_density_overlap_diagonal: Array1::from_shape_fn(nao, |index| {
                    0.06 - 0.015 * index as Real
                }),
                onsite_fx_product_row_sum: Array1::from_shape_fn(nao, |index| {
                    0.9 + 0.04 * index as Real
                }),
            },
        },
        zero_dgemm_workspace_after_line2524: Array2::zeros((nao, nao)),
    };
    let current_density_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.21 + 0.04 * row as Real + 0.01 * col as Real
    });
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.33 - 0.02 * row as Real + 0.03 * col as Real
    });
    let current_density_overlap_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.12 + 0.05 * row as Real - 0.01 * col as Real
    });
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: -0.35,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: 0.11,
            secondary_accumulator: -0.07,
            main_weight: 0.43,
            secondary_weight: -0.29,
        },
    ];
    let tail_primary_weight = array![0.24];
    let tail_diagonal_secondary_weight = array![99.0, -0.61];
    let tail_mirror_weight = array![99.0];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.09 + 0.012 * row as Real - 0.007 * col as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.18 + 0.009 * row_shell as Real + 0.004 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.27 + 0.01 * row_atom as Real + 0.02 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for atom_a in 0..nat {
        for local_a in 0..basis.nsh_at[atom_a] {
            for atom_b in 0..nat {
                for local_b in 0..basis.nsh_at[atom_b] {
                    fx_tensor[[local_b, local_a, atom_b, atom_a]] = 0.03 + 0.006 * local_b as Real
                        - 0.004 * local_a as Real
                        + 0.002 * atom_b as Real
                        + 0.005 * atom_a as Real;
                    ri_tensor[[local_b, local_a, atom_b, atom_a]] =
                        -0.02 + 0.007 * local_b as Real + 0.003 * local_a as Real
                            - 0.006 * atom_b as Real
                            + 0.001 * atom_a as Real;
                }
            }
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.33,
        atom_prefactor: 0.19,
        onsite_fx_prefactor: -0.47,
        onsite_ri_prefactor: 0.31,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);

    let exchange_source_initial: Vec<Real> = (0..nao * nao)
        .map(|index| 0.14 + 0.013 * index as Real)
        .collect();
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };

    let cluster2_shell_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        1.0 + 0.07 * row as Real + 0.01 * col as Real
    });
    let cluster2_atom_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        2.0 + 0.08 * row as Real + 0.02 * col as Real
    });
    let cluster2_onsite_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        3.0 + 0.09 * row as Real + 0.03 * col as Real
    });
    let cluster3_shell_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        4.0 + 0.10 * row as Real + 0.04 * col as Real
    });
    let cluster3_atom_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        5.0 + 0.11 * row as Real + 0.05 * col as Real
    });
    let cluster3_onsite_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        6.0 + 0.12 * row as Real + 0.06 * col as Real
    });
    let complete_sources = GxtbKfockHadamardCompleteSourceInputs {
        cluster2_shell_source: cluster2_shell_source.view(),
        cluster2_atom_source: cluster2_atom_source.view(),
        cluster2_onsite_source: cluster2_onsite_source.view(),
        cluster3_shell_source: cluster3_shell_source.view(),
        cluster3_atom_source: cluster3_atom_source.view(),
        cluster3_onsite_source: cluster3_onsite_source.view(),
    };

    let symmetric_source_matrix = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            -0.04 + 0.011 * row as Real + 0.018 * col as Real
        } else {
            -0.04 + 0.011 * col as Real + 0.018 * row as Real
        }
    });
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.75);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 0.95);
    let scatter_target = Array1::from_shape_fn(nao + 2, |index| -1.0 + index as Real);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();

    let explicit_slots = gxtb_kfock_worker_slots_from_matrices(
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        &slot_inputs,
    )
    .unwrap();
    let expected = gxtb_kfock_fold3_complete(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views.clone(),
        &explicit_slots,
        &scales,
        exchange_source_initial.clone(),
        cluster2_descriptor,
        complete_sources,
        symmetric_source_matrix.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_matrices_complete(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_initial,
        cluster2_descriptor,
        complete_sources,
        symmetric_source_matrix.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();

    assert!(
        expected
            .working_ao_fock_after_line2541_worker
            .iter()
            .zip(working_ao_fock_before.iter())
            .any(|(&after, &before)| (after - before).abs() > 1.0e-15),
        "matrix-backed complete-late fold fixture must exercise line-2541 rewriting"
    );
    assert_eq!(actual, expected);

    let err = gxtb_kfock_fold3_matrices_complete(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        GxtbKfockOutlinedWorkerTailWeightViews {
            primary_weight: tail_primary_weight.view(),
            diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
            mirror_weight: tail_mirror_weight.view(),
        },
        &[],
        &scales,
        Vec::new(),
        cluster2_descriptor,
        complete_sources,
        symmetric_source_matrix.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("source-view slot count"),
        "matrix-backed complete-late fold should reject slot-shape errors before Hadamard writes: {err}",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_post_from_matrices_with_complete_sources_matches_slots() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 1,
        mirror_cursor_start: 0,
    };
    let stage = GxtbKfockPreWorkerStage {
        source_stage: GxtbKfockSourceStage {
            source_column_count: 1,
            one_based_column: 1,
            density_overlap_workspace: Array2::from_shape_fn((nao, nao), |(row, col)| {
                -0.35 + 0.024 * row as Real + 0.017 * col as Real
            }),
            density_overlap_product: Array2::zeros((nao, nao)),
            onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
                density_column_source: array![0.4, -0.1],
                density_overlap_diagonal_source: array![-0.3, 0.6],
                product_row_sum_source: array![0.8, -0.5],
            },
            onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
                onsite_fx_density_column: Array1::from_shape_fn(nao, |index| {
                    0.04 + 0.018 * index as Real
                }),
                onsite_fx_density_overlap_diagonal: Array1::from_shape_fn(nao, |index| {
                    -0.03 + 0.021 * index as Real
                }),
                onsite_fx_product_row_sum: Array1::from_shape_fn(nao, |index| {
                    0.72 - 0.026 * index as Real
                }),
            },
        },
        zero_dgemm_workspace_after_line2524: Array2::zeros((nao, nao)),
    };
    let current_density_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.26 - 0.019 * row as Real + 0.031 * col as Real
    });
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.18 + 0.027 * row as Real - 0.014 * col as Real
    });
    let current_density_overlap_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.44 + 0.013 * row as Real - 0.025 * col as Real
    });
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.23,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: -0.04,
            secondary_accumulator: 0.09,
            main_weight: -0.37,
            secondary_weight: 0.41,
        },
    ];
    let tail_primary_weight = array![0.28];
    let tail_diagonal_secondary_weight = array![99.0, -0.57];
    let tail_mirror_weight = array![99.0];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.06 + 0.009 * row as Real + 0.004 * col as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        -0.22 + 0.012 * row_shell as Real - 0.006 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.17 - 0.008 * row_atom as Real + 0.005 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for atom_a in 0..nat {
        for local_a in 0..basis.nsh_at[atom_a] {
            for atom_b in 0..nat {
                for local_b in 0..basis.nsh_at[atom_b] {
                    fx_tensor[[local_b, local_a, atom_b, atom_a]] =
                        -0.03 + 0.004 * local_b as Real + 0.007 * local_a as Real
                            - 0.002 * atom_b as Real
                            + 0.006 * atom_a as Real;
                    ri_tensor[[local_b, local_a, atom_b, atom_a]] = 0.02 - 0.005 * local_b as Real
                        + 0.003 * local_a as Real
                        + 0.004 * atom_b as Real
                        - 0.001 * atom_a as Real;
                }
            }
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: 0.29,
        atom_prefactor: -0.18,
        onsite_fx_prefactor: 0.38,
        onsite_ri_prefactor: -0.24,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);

    let exchange_source_initial: Vec<Real> = (0..nao * nao)
        .map(|index| -0.11 + 0.016 * index as Real)
        .collect();
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };

    let cluster2_shell_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -1.0 + 0.03 * row as Real + 0.02 * col as Real
    });
    let cluster2_atom_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -2.0 + 0.04 * row as Real + 0.03 * col as Real
    });
    let cluster2_onsite_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -3.0 + 0.05 * row as Real + 0.04 * col as Real
    });
    let cluster3_shell_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        1.2 + 0.06 * row as Real + 0.01 * col as Real
    });
    let cluster3_atom_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        2.2 + 0.07 * row as Real + 0.02 * col as Real
    });
    let cluster3_onsite_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        3.2 + 0.08 * row as Real + 0.03 * col as Real
    });
    let complete_sources = GxtbKfockHadamardCompleteSourceInputs {
        cluster2_shell_source: cluster2_shell_source.view(),
        cluster2_atom_source: cluster2_atom_source.view(),
        cluster2_onsite_source: cluster2_onsite_source.view(),
        cluster3_shell_source: cluster3_shell_source.view(),
        cluster3_atom_source: cluster3_atom_source.view(),
        cluster3_onsite_source: cluster3_onsite_source.view(),
    };

    let symmetric_source_matrix = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.08 + 0.017 * row as Real - 0.011 * col as Real
        } else {
            0.08 + 0.017 * col as Real - 0.011 * row as Real
        }
    });
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), 0.67);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), -0.82);
    let scatter_target = Array1::from_shape_fn(nao + 3, |index| 1.3 - index as Real * 0.25);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();
    let post_worker_fields = GxtbKfockPostCluster3WorkerX64DescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        fixed_dim_lower_bound: 2,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
    };
    let post_worker_fixed_index = 3;
    let post_worker_scale = -1.4;
    let mut post_worker_data = Vec::with_capacity(2 * nao * nao);
    for fixed in 0..2 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(0.31 + 0.015 * (row + 11 * col + 100 * fixed) as Real);
            }
        }
    }

    let explicit_slots = gxtb_kfock_worker_slots_from_matrices(
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        &slot_inputs,
    )
    .unwrap();
    let expected_descriptor_fold = gxtb_kfock_fold3_complete(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views.clone(),
        &explicit_slots,
        &scales,
        exchange_source_initial.clone(),
        cluster2_descriptor,
        complete_sources,
        symmetric_source_matrix.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();
    let expected_post_worker_descriptor =
        gxtb_kfock_post3_slice_desc_x64(post_worker_fixed_index, post_worker_fields).unwrap();
    let mut expected_post_worker_data = post_worker_data.clone();
    {
        let selected = gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut(
            &mut expected_post_worker_data,
            expected_post_worker_descriptor,
        )
        .unwrap();
        gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(
            selected,
            post_worker_scale,
        )
        .unwrap();
    }

    let actual = gxtb_kfock_fold3_post_matrices_complete(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_initial,
        cluster2_descriptor,
        complete_sources,
        symmetric_source_matrix.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_eq!(actual.descriptor_fold, expected_descriptor_fold);
    assert_eq!(
        actual.post_cluster3_worker_descriptor,
        expected_post_worker_descriptor
    );
    assert_eq!(
        actual.post_cluster3_worker_data_after_update,
        expected_post_worker_data
    );
    assert_ne!(
        actual.post_cluster3_worker_data_after_update, post_worker_data,
        "complete-late post-worker fold fixture must exercise fcn.0801667b selected-slice rewriting"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_post_from_matrices_complete_x64_matches_slots() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 1,
        mirror_cursor_start: 0,
    };
    let stage = GxtbKfockPreWorkerStage {
        source_stage: GxtbKfockSourceStage {
            source_column_count: 1,
            one_based_column: 1,
            density_overlap_workspace: Array2::from_shape_fn((nao, nao), |(row, col)| {
                0.22 - 0.021 * row as Real + 0.018 * col as Real
            }),
            density_overlap_product: Array2::zeros((nao, nao)),
            onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
                density_column_source: array![0.5, -0.4],
                density_overlap_diagonal_source: array![0.2, 0.7],
                product_row_sum_source: array![-0.6, 0.3],
            },
            onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
                onsite_fx_density_column: Array1::from_shape_fn(nao, |index| {
                    -0.07 + 0.019 * index as Real
                }),
                onsite_fx_density_overlap_diagonal: Array1::from_shape_fn(nao, |index| {
                    0.08 - 0.013 * index as Real
                }),
                onsite_fx_product_row_sum: Array1::from_shape_fn(nao, |index| {
                    0.65 + 0.027 * index as Real
                }),
            },
        },
        zero_dgemm_workspace_after_line2524: Array2::zeros((nao, nao)),
    };
    let current_density_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.31 + 0.025 * row as Real + 0.014 * col as Real
    });
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.24 - 0.018 * row as Real + 0.022 * col as Real
    });
    let current_density_overlap_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.42 + 0.016 * row as Real - 0.019 * col as Real
    });
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: -0.19,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: 0.03,
            secondary_accumulator: -0.08,
            main_weight: 0.46,
            secondary_weight: -0.32,
        },
    ];
    let tail_primary_weight = array![0.34];
    let tail_diagonal_secondary_weight = array![99.0, -0.48];
    let tail_mirror_weight = array![99.0];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.02 + 0.006 * row as Real - 0.005 * col as Real
    });

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.14 - 0.007 * row_shell as Real + 0.005 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.11 + 0.003 * row_atom as Real - 0.004 * col_atom as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for atom_a in 0..nat {
        for local_a in 0..basis.nsh_at[atom_a] {
            for atom_b in 0..nat {
                for local_b in 0..basis.nsh_at[atom_b] {
                    fx_tensor[[local_b, local_a, atom_b, atom_a]] = 0.015 - 0.004 * local_b as Real
                        + 0.006 * local_a as Real
                        + 0.003 * atom_b as Real
                        - 0.002 * atom_a as Real;
                    ri_tensor[[local_b, local_a, atom_b, atom_a]] =
                        -0.012 + 0.005 * local_b as Real - 0.003 * local_a as Real
                            + 0.002 * atom_b as Real
                            + 0.001 * atom_a as Real;
                }
            }
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.23,
        atom_prefactor: 0.16,
        onsite_fx_prefactor: -0.35,
        onsite_ri_prefactor: 0.22,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);

    let exchange_source_initial: Vec<Real> = (0..nao * nao)
        .map(|index| 0.13 - 0.014 * index as Real)
        .collect();
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let cluster2_shell_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        1.6 + 0.03 * row as Real + 0.01 * col as Real
    });
    let cluster2_atom_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        2.6 + 0.04 * row as Real + 0.02 * col as Real
    });
    let cluster2_onsite_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        3.6 + 0.05 * row as Real + 0.03 * col as Real
    });
    let cluster3_shell_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -1.6 + 0.06 * row as Real + 0.04 * col as Real
    });
    let cluster3_atom_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -2.6 + 0.07 * row as Real + 0.05 * col as Real
    });
    let cluster3_onsite_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -3.6 + 0.08 * row as Real + 0.06 * col as Real
    });
    let complete_sources = GxtbKfockHadamardCompleteSourceInputs {
        cluster2_shell_source: cluster2_shell_source.view(),
        cluster2_atom_source: cluster2_atom_source.view(),
        cluster2_onsite_source: cluster2_onsite_source.view(),
        cluster3_shell_source: cluster3_shell_source.view(),
        cluster3_atom_source: cluster3_atom_source.view(),
        cluster3_onsite_source: cluster3_onsite_source.view(),
    };
    let symmetric_source_matrix = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            -0.02 + 0.012 * row as Real + 0.015 * col as Real
        } else {
            -0.02 + 0.012 * col as Real + 0.015 * row as Real
        }
    });
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.69);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 0.81);
    let scatter_target = Array1::from_shape_fn(nao + 2, |index| -0.5 + index as Real * 0.45);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();
    let full_fields = GxtbKfockPostCluster3WorkerX64FullDescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        second_dim_lower_bound: 10,
        fixed_dim_lower_bound: 4,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
        diagonal_lower_bound: 5,
    };
    let fixed_index = 7;
    let post_worker_scale = 1.8;
    let mut post_worker_data = Vec::with_capacity(4 * nao * nao);
    for fixed in 0..4 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(-0.19 + 0.017 * (row + 9 * col + 100 * fixed) as Real);
            }
        }
    }

    let explicit_slots = gxtb_kfock_worker_slots_from_matrices(
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        &slot_inputs,
    )
    .unwrap();
    let expected_descriptor_fold = gxtb_kfock_fold3_complete(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views.clone(),
        &explicit_slots,
        &scales,
        exchange_source_initial.clone(),
        cluster2_descriptor,
        complete_sources,
        symmetric_source_matrix.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();
    let expected_post_worker_descriptor =
        gxtb_kfock_post3_slice_desc_x64_full(fixed_index, full_fields).unwrap();
    assert_eq!(
        expected_post_worker_descriptor.base_offset_adjustment, -40,
        "test fixture must exercise recovered full-x64 lower-bound adjustment"
    );
    let mut expected_post_worker_data = post_worker_data.clone();
    {
        let selected = gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut(
            &mut expected_post_worker_data,
            expected_post_worker_descriptor,
        )
        .unwrap();
        gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(
            selected,
            post_worker_scale,
        )
        .unwrap();
    }

    let actual = gxtb_kfock_fold3_post_matrices_complete_x64(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_initial,
        cluster2_descriptor,
        complete_sources,
        symmetric_source_matrix.view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_column
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_density_overlap_diagonal
            .view(),
        stage
            .source_stage
            .onsite_fx_vectors
            .onsite_fx_product_row_sum
            .view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        fixed_index,
        full_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_eq!(actual.descriptor_fold, expected_descriptor_fold);
    assert_eq!(
        actual.post_cluster3_worker_descriptor,
        expected_post_worker_descriptor
    );
    assert_eq!(
        actual.post_cluster3_worker_data_after_update,
        expected_post_worker_data
    );
    let unit_lower_base = (fixed_index - full_fields.fixed_dim_lower_bound) as usize * nao * nao;
    assert_eq!(
        &actual.post_cluster3_worker_data_after_update[unit_lower_base..unit_lower_base + nao],
        &post_worker_data[unit_lower_base..unit_lower_base + nao],
        "unit-lower-bound slice start must remain untouched when full fields shift the base"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_post_x64_shift_selected_slice() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();

    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.04 + 0.01 * (row + 3 * col) as Real
    });
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 1,
        mirror_cursor_start: 0,
    };
    let primary_source = array![0.42];
    let primary_weight_source = array![99.0, -0.35];
    let left_source = array![-0.18];
    let right_source = array![0.73];
    let quadratic_source = array![-0.51];
    let diagonal_source = array![99.0, 0.44];
    let secondary_source = array![99.0, -0.27];
    let tail_primary_weight = array![0.31];
    let tail_diagonal_secondary_weight = array![99.0, -0.63];
    let tail_mirror_weight = array![99.0];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let source_slots = [GxtbKfockOutlinedWorkerSourceViewSlot::SameIndex(
        GxtbKfockOutlinedWorkerSameIndexSourceViewSlot {
            source_views: GxtbKfockOutlinedWorkerSameIndexSourceViews {
                source_count: 1,
                primary_source: primary_source.view(),
                primary_weight: primary_weight_source.view(),
                left_column_scale: -0.8,
                left_source: left_source.view(),
                right_column_scale: 0.45,
                right_source: right_source.view(),
                quadratic_column_scale: -0.22,
                quadratic_source: quadratic_source.view(),
                diagonal_source: diagonal_source.view(),
                secondary_source: secondary_source.view(),
                curvature_scale: 0.17,
            },
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: 0.12,
            secondary_accumulator: -0.09,
            main_weight: 0.58,
            secondary_weight: -0.41,
        },
    )];

    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.31 + 0.02 * row_shell as Real - 0.01 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.18 + 0.01 * (row_atom + col_atom) as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                0.04 + 0.01 * local_b as Real - 0.005 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                -0.03 + 0.008 * local_b as Real + 0.006 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.27,
        atom_prefactor: 0.19,
        onsite_fx_prefactor: -0.33,
        onsite_ri_prefactor: 0.21,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);

    let mut exchange_source_initial = Vec::with_capacity(4 * nao * nao);
    for fixed in 0..4 {
        for col in 0..nao {
            for row in 0..nao {
                exchange_source_initial.push(-0.1 + 0.012 * (row + 5 * col + 100 * fixed) as Real);
            }
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 2,
        outer_lower_bound: 2,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let cluster3_current_density_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.2 + 0.04 * row as Real + 0.01 * col as Real
    });
    let symmetric_source_matrix = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.09 + 0.02 * row as Real + 0.01 * col as Real
        } else {
            0.09 + 0.02 * col as Real + 0.01 * row as Real
        }
    });
    let onsite_fx_density_column = Array1::from_shape_fn(nao, |index| 0.05 + 0.01 * index as Real);
    let onsite_fx_density_overlap_diagonal =
        Array1::from_shape_fn(nao, |index| -0.06 + 0.02 * index as Real);
    let onsite_fx_product_row_sum = Array1::from_shape_fn(nao, |index| 0.7 + 0.03 * index as Real);
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.75);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 0.95);
    let scatter_target = Array1::from_shape_fn(nao + 2, |index| 2.0 + index as Real);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();

    let full_fields = GxtbKfockPostCluster3WorkerX64FullDescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        second_dim_lower_bound: 10,
        fixed_dim_lower_bound: 4,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
        diagonal_lower_bound: 5,
    };
    let fixed_index = 7;
    let post_worker_scale = -1.7;
    let mut post_worker_data = Vec::with_capacity(4 * nao * nao);
    for fixed in 0..4 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(0.4 + 0.02 * (row + 10 * col + 100 * fixed) as Real);
            }
        }
    }

    let descriptor = gxtb_kfock_post3_slice_desc_x64_full(fixed_index, full_fields).unwrap();
    assert_eq!(
        descriptor.base_offset_adjustment, -40,
        "test fixture must exercise the recovered 0x408/0x3f0 lower-bound adjustment"
    );
    let mut expected_post_worker_data = post_worker_data.clone();
    {
        let selected = gxtb_get_kfock_post_cluster3_worker_current_slice_view_mut(
            &mut expected_post_worker_data,
            descriptor,
        )
        .unwrap();
        gxtb_get_kfock_post_cluster3_worker_apply_symmetric_matrix_update(
            selected,
            post_worker_scale,
        )
        .unwrap();
    }

    let actual = gxtb_kfock_fold3_post_x64(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views,
        &source_slots,
        &scales,
        exchange_source_initial,
        cluster2_descriptor,
        cluster3_current_density_source.view(),
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        fixed_index,
        full_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_eq!(actual.post_cluster3_worker_descriptor, descriptor);
    assert_eq!(
        actual.post_cluster3_worker_data_after_update, expected_post_worker_data,
        "fold-level full x64 descriptor fields must select the shifted fcn.0801667b slice"
    );

    let unit_lower_base = (fixed_index - full_fields.fixed_dim_lower_bound) as usize * nao * nao;
    assert_eq!(
        &actual.post_cluster3_worker_data_after_update[unit_lower_base..unit_lower_base + nao],
        &post_worker_data[unit_lower_base..unit_lower_base + nao],
        "unit-lower-bound slice start must remain untouched when 0x408/0x3f0 shift the base"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_line_3297_scatter_indices_follow_released_descriptor_formula() {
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
    let onsite_fx_product_row_sum = array![8.0, -4.0, 0.25];
    gxtb_kfock_add_diagonal_scatter(
        target.as_slice_mut().expect("contiguous fixture").into(),
        onsite_fx_product_row_sum.view(),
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_cluster_wrapper_follows_decompiled_helper_sets() {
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_cluster_builder_uses_released_descriptor_sources() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density_overlap_source_matrix =
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            1.0 + (row * 10 + col) as Real
        });
    let cluster2_shell_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -2.0 + (row * 11 + col) as Real
    });
    let cluster2_atom_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        3.0 + (row * 13 + col) as Real
    });
    let cluster2_onsite_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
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

    let sources = GxtbKfockHadamardDescriptorSources {
        density_overlap_source_matrix: Some(density_overlap_source_matrix.view()),
        cluster2_shell_source: Some(cluster2_shell_source.view()),
        cluster2_atom_source: Some(cluster2_atom_source.view()),
        cluster2_onsite_source: Some(cluster2_onsite_source.view()),
        ..GxtbKfockHadamardDescriptorSources::default()
    };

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
    let cluster = gxtb_get_kfock_hadamard_cluster_from_released_descriptors(
        GxtbKfockHadamardClusterKind::Cluster2,
        &sources,
        &scales,
    )
    .unwrap();

    assert!(cluster.atom.is_none());
    assert_close(
        cluster.onsite_fx.as_ref().unwrap().source[[0, 0]],
        cluster2_shell_source[[0, 0]],
        0.0,
        "cluster 2 onsite-FX source is iStack_bc0",
    );
    assert_close(
        cluster.onsite_ri.as_ref().unwrap().source[[0, 1]],
        cluster2_atom_source[[0, 1]],
        0.0,
        "cluster 2 onsite-RI source is iStack_b60",
    );
    assert_close(
        cluster.shell.as_ref().unwrap().source[[1, 0]],
        cluster2_onsite_source[[1, 0]],
        0.0,
        "cluster 2 shell source is iStack_b00",
    );

    let mut actual = Array2::zeros((basis.nao, basis.nao));
    gxtb_get_kfock_hadamard_cluster_add(&mut actual, &basis, &cluster).unwrap();

    let mut expected = Array2::zeros((basis.nao, basis.nao));
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        cluster2_shell_source.view(),
        &basis,
        fx_tensor.view(),
        0.5,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        cluster2_atom_source.view(),
        &basis,
        ri_tensor.view(),
        -0.75,
    )
    .unwrap();
    gxtb_shell_hadamard_add(
        &mut expected,
        cluster2_onsite_source.view(),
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
    gxtb_get_kfock_hadamard_cluster_add_from_released_descriptors(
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_literal_prefactors_match_x64_nlitpack_values() {
    let literals = gxtb_kfock_hadamard_prefactors();

    assert_close(
        literals.overlap_density_terms.shell_prefactor,
        1.0,
        0.0,
        "cluster1 shell __NLITPACK_1.0.3.a",
    );
    assert_close(
        literals.overlap_density_terms.atom_prefactor.unwrap(),
        -4.0,
        0.0,
        "cluster1 atom __NLITPACK_2.0.3.a",
    );
    assert_close(
        literals.overlap_density_terms.onsite_fx_prefactor,
        0.5,
        0.0,
        "cluster1 onsite-FX __NLITPACK_0.0.3.a",
    );
    assert_close(
        literals.overlap_density_terms.onsite_ri_prefactor,
        -2.0,
        0.0,
        "cluster1 onsite-RI __NLITPACK_4.0.3.a",
    );
    assert_eq!(
        literals.overlap_density_terms.onsite_fx_aux_selector,
        Some(-1),
        "cluster1 onsite-FX __NLITPACK_3.0.3.a is an i32 selector, not a Real prefactor"
    );

    for (label, cluster) in [
        ("cluster2", literals.sandwiched_density_terms),
        ("cluster3", literals.density_terms),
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_shell_scale_arg4_view_follows_worker_stride_arithmetic() {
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_released_literals_build_cluster_scale_set() {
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

    let scales = GxtbKfockHadamardClusterScaleSet::from_released_literal_prefactors(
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
        scales.overlap_density_terms.shell_prefactor,
        1.0,
        0.0,
        "cluster1 shell prefactor",
    );
    assert_close(
        scales.overlap_density_terms.atom_prefactor,
        -4.0,
        0.0,
        "cluster1 atom prefactor",
    );
    assert_close(
        scales.overlap_density_terms.onsite_fx_prefactor,
        0.5,
        0.0,
        "cluster1 onsite-FX prefactor",
    );
    assert_close(
        scales.overlap_density_terms.onsite_ri_prefactor,
        -2.0,
        0.0,
        "cluster1 onsite-RI prefactor",
    );
    assert_close(
        scales.sandwiched_density_terms.atom_prefactor,
        0.0,
        0.0,
        "cluster2 inactive atom prefactor",
    );
    assert_close(
        scales.density_terms.atom_prefactor,
        0.0,
        0.0,
        "cluster3 inactive atom prefactor",
    );
    assert_close(
        scales.sandwiched_density_terms.shell_scale[[0, 0]],
        -0.17,
        0.0,
        "cluster2 shell scale view",
    );
    assert_close(
        scales.density_terms.onsite_ri_tensor[[0, 0, 0, 0]],
        -0.61,
        0.0,
        "cluster3 onsite-RI tensor view",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_cluster1_scale_fields_from_tables_map_table_backed_candidate_slots() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let fields = GxtbKfockLocalCorrectionScales::from_gxtb_tables(&structure, &basis).unwrap();
    let expected_bocorr = gxtb_bocorr_damping_matrix_from_tables(&structure).unwrap();
    let expected_fx = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let expected_ri = gxtb_fock_onsite_ri_scaling_tensor_from_tables(&basis).unwrap();

    assert_eq!(
        fields.atom_bond_order_damping_matrix.dim(),
        expected_bocorr.dim()
    );
    assert_eq!(fields.onsite_fock_exchange_tensor.dim(), expected_fx.dim());
    assert_eq!(
        fields.onsite_rotational_invariance_tensor.dim(),
        expected_ri.dim()
    );
    assert_close(
        fields.atom_bond_order_damping_matrix[[0, 1]],
        expected_bocorr[[0, 1]],
        0.0,
        "cluster1 atom BO table-backed candidate slot 0x350",
    );
    assert_close(
        fields.onsite_fock_exchange_tensor[[1, 0, 0, 0]],
        expected_fx[[1, 0, 0, 0]],
        0.0,
        "cluster1 onsite-FX tensor slot 0x1a0",
    );
    assert_close(
        fields.onsite_rotational_invariance_tensor[[0, 0, 2, 1]],
        expected_ri[[0, 0, 2, 1]],
        0.0,
        "cluster1 onsite-RI tensor slot 0x290",
    );

    let shell_scale = Array2::from_elem((basis.nsh, basis.nsh), 0.07);
    let inputs = fields
        .scale_inputs_with_prefactors(&basis, shell_scale.view())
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
        "cluster1 scale inputs use BO table-backed candidate slot 0x350",
    );

    let wrong_shell_scale = Array2::zeros((basis.nsh - 1, basis.nsh));
    let err = fields
        .scale_inputs_with_prefactors(&basis, wrong_shell_scale.view())
        .expect_err("wrong shell-scale shape must be rejected before cluster assembly");
    assert!(
        err.to_string().contains("shell scale arg4 slot 0x140"),
        "shape error should identify unresolved shell-scale arg4 slot 0x140: {err}"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_released_source_stage_composes_line1468_product_and_onsite_sources() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let symmetric_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        if row <= col {
            1.0 + row as Real * 0.17 - col as Real * 0.09
        } else {
            -99.0
        }
    });
    let right_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.25 + row as Real * 0.11 + col as Real * 0.07
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), 12.5);
    let density_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.4 + row as Real * 0.13 - col as Real * 0.2
    });
    let density_overlap_product_factor =
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            0.8 - row as Real * 0.05 + col as Real * 0.03
        });

    let actual = gxtb_kfock_stage_matrices(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
        density_source_matrix.view(),
        2,
        density_overlap_product_factor.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    let expected_density_overlap_source = gxtb_get_kfock_apply_density_overlap_dsymm_update(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
    )
    .unwrap();
    let expected_density_overlap_product = gxtb_get_kfock_density_overlap_product_source(
        expected_density_overlap_source.view(),
        density_overlap_product_factor.view(),
    )
    .unwrap();
    let expected_inputs = gxtb_kfock_onsite_fx_input_vectors(
        density_source_matrix.view(),
        2,
        expected_density_overlap_source.view(),
        expected_density_overlap_product.view(),
    )
    .unwrap();
    let expected_vectors = gxtb_get_kfock_onsite_fx_source_vectors_from_released_producers(
        density_source_matrix.view(),
        2,
        expected_density_overlap_source.view(),
        expected_density_overlap_product.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for ((row, col), &value) in actual.density_overlap_workspace.indexed_iter() {
        assert_close(
            value,
            expected_density_overlap_source[[row, col]],
            1.0e-14,
            &format!("composed source stage var_760({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.density_overlap_product.indexed_iter() {
        assert_close(
            value,
            expected_density_overlap_product[[row, col]],
            1.0e-14,
            &format!("composed source stage iStack_920({row},{col})"),
        );
    }
    for index in 0..basis.nao {
        assert_close(
            actual.onsite_fx_inputs.density_column_source[index],
            expected_inputs.density_column_source[index],
            0.0,
            &format!("composed source stage iStack_800({index})"),
        );
        assert_close(
            actual.onsite_fx_inputs.density_overlap_diagonal_source[index],
            expected_inputs.density_overlap_diagonal_source[index],
            0.0,
            &format!("composed source stage iStack_860({index})"),
        );
        assert_close(
            actual.onsite_fx_inputs.product_row_sum_source[index],
            expected_inputs.product_row_sum_source[index],
            1.0e-14,
            &format!("composed source stage iStack_8c0({index})"),
        );
        assert_close(
            actual.onsite_fx_vectors.onsite_fx_density_column[index],
            expected_vectors.onsite_fx_density_column[index],
            1.0e-14,
            &format!("composed source stage iStack_520({index})"),
        );
        assert_close(
            actual.onsite_fx_vectors.onsite_fx_density_overlap_diagonal[index],
            expected_vectors.onsite_fx_density_overlap_diagonal[index],
            1.0e-14,
            &format!("composed source stage iStack_580({index})"),
        );
        assert_close(
            actual.onsite_fx_vectors.onsite_fx_product_row_sum[index],
            expected_vectors.onsite_fx_product_row_sum[index],
            1.0e-14,
            &format!("composed source stage iStack_5e0({index})"),
        );
    }
    assert_eq!(
        actual.source_column_count,
        density_source_matrix.ncols(),
        "source stage retains the recovered var_4a8 loop extent"
    );
    assert_eq!(
        actual.one_based_column, 2,
        "source stage retains the recovered one-based var_798 loop column"
    );

    let wrong_product_source = Array2::<Real>::zeros((basis.nao, basis.nao + 1));
    assert!(gxtb_kfock_stage_matrices(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
        density_source_matrix.view(),
        2,
        wrong_product_source.view(),
        &basis,
        tensor.view(),
    )
    .is_err());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_released_source_stage_uses_symmetric_source_as_decompiled_product_factor() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let symmetric_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.75 + row as Real * 0.031 - col as Real * 0.027
    });
    let right_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.2 + row as Real * 0.04 + col as Real * 0.06
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), -3.5);
    let density_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.35 + row as Real * 0.09 - col as Real * 0.15
    });

    let actual = gxtb_kfock_stage_symmetric_factor(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
        density_source_matrix.view(),
        2,
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_stage_matrices(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
        density_source_matrix.view(),
        2,
        symmetric_source_matrix.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for ((row, col), &value) in actual.density_overlap_product.indexed_iter() {
        assert_close(
            value,
            expected.density_overlap_product[[row, col]],
            1.0e-14,
            &format!("var_4a0-backed source stage iStack_920({row},{col})"),
        );
    }
    for index in 0..basis.nao {
        assert_close(
            actual.onsite_fx_vectors.onsite_fx_product_row_sum[index],
            expected.onsite_fx_vectors.onsite_fx_product_row_sum[index],
            1.0e-14,
            &format!("var_4a0-backed source stage iStack_5e0({index})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_released_pre_stage_adds_line2524_zero_dgemm() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let symmetric_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        if row <= col {
            0.9 + row as Real * 0.07 + col as Real * 0.04
        } else {
            -77.0
        }
    });
    let right_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.15 + row as Real * 0.08 - col as Real * 0.03
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), -4.0);
    let density_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.6 - row as Real * 0.12 + col as Real * 0.21
    });
    let density_overlap_product_factor =
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            -0.35 + row as Real * 0.02 + col as Real * 0.06
        });
    let zero_dgemm_workspace_scratch =
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            5.0 + row as Real * 0.5 - col as Real * 0.25
        });

    let actual = gxtb_kfock_pre_stage_matrices(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
        density_source_matrix.view(),
        1,
        density_overlap_product_factor.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    let expected_source_stage = gxtb_kfock_stage_matrices(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
        density_source_matrix.view(),
        1,
        density_overlap_product_factor.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected_zero_dgemm_workspace = gxtb_get_kfock_apply_line2524_zero_dgemm_update(
        expected_source_stage.density_overlap_workspace.view(),
        symmetric_source_matrix.view(),
        zero_dgemm_workspace_scratch.view(),
    )
    .unwrap();

    for ((row, col), &value) in actual.source_stage.density_overlap_workspace.indexed_iter() {
        assert_close(
            value,
            expected_source_stage.density_overlap_workspace[[row, col]],
            1.0e-14,
            &format!("pre-worker source stage var_760({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.zero_dgemm_workspace_after_line2524.indexed_iter() {
        assert_close(
            value,
            expected_zero_dgemm_workspace[[row, col]],
            0.0,
            &format!("pre-worker line 2524 iStack_c20({row},{col})"),
        );
    }
    assert!(
        actual
            .zero_dgemm_workspace_after_line2524
            .iter()
            .all(|value| *value == 0.0),
        "line 2524 remains an explicit zero-scaled DGEMM inside the pre-worker stage"
    );
    for index in 0..basis.nao {
        assert_close(
            actual.source_stage.onsite_fx_inputs.density_column_source[index],
            expected_source_stage.onsite_fx_inputs.density_column_source[index],
            0.0,
            &format!("pre-worker source stage iStack_800({index})"),
        );
        assert_close(
            actual
                .source_stage
                .onsite_fx_vectors
                .onsite_fx_product_row_sum[index],
            expected_source_stage
                .onsite_fx_vectors
                .onsite_fx_product_row_sum[index],
            1.0e-14,
            &format!("pre-worker source stage iStack_5e0({index})"),
        );
    }

    let wrong_zero_dgemm_workspace = Array2::<Real>::zeros((basis.nao + 1, basis.nao));
    assert!(gxtb_kfock_pre_stage_matrices(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
        density_source_matrix.view(),
        1,
        density_overlap_product_factor.view(),
        wrong_zero_dgemm_workspace.view(),
        &basis,
        tensor.view(),
    )
    .is_err());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_released_pre_stage_uses_symmetric_source_as_decompiled_product_factor() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let symmetric_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.1 + row as Real * 0.02 + col as Real * 0.05
    });
    let right_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.45 - row as Real * 0.07 + col as Real * 0.03
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), 8.0);
    let density_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.25 + row as Real * 0.08 + col as Real * 0.12
    });
    let zero_dgemm_workspace_scratch =
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            4.0 - row as Real * 0.4 + col as Real * 0.3
        });

    let actual = gxtb_kfock_pre_stage_symmetric_factor(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
        density_source_matrix.view(),
        1,
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let expected = gxtb_kfock_pre_stage_matrices(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
        density_source_matrix.view(),
        1,
        symmetric_source_matrix.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    for ((row, col), &value) in actual.source_stage.density_overlap_product.indexed_iter() {
        assert_close(
            value,
            expected.source_stage.density_overlap_product[[row, col]],
            1.0e-14,
            &format!("var_4a0-backed pre-worker iStack_920({row},{col})"),
        );
    }
    for ((row, col), &value) in actual.zero_dgemm_workspace_after_line2524.indexed_iter() {
        assert_close(
            value,
            expected.zero_dgemm_workspace_after_line2524[[row, col]],
            0.0,
            &format!("var_4a0-backed pre-worker iStack_c20({row},{col})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_pre_stage_maps_line2541_worker_fan_in() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let symmetric_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        if row <= col {
            0.7 - row as Real * 0.02 + col as Real * 0.05
        } else {
            -11.0
        }
    });
    let right_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.1 + row as Real * 0.03 - col as Real * 0.04
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), 6.0);
    let density_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.2 + row as Real * 0.09 + col as Real * 0.14
    });
    let density_overlap_product_factor =
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            0.45 + row as Real * 0.01 - col as Real * 0.07
        });
    let zero_dgemm_workspace_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), -3.0);

    let stage = gxtb_kfock_pre_stage_matrices(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
        density_source_matrix.view(),
        2,
        density_overlap_product_factor.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let fan_in = gxtb_get_kfock_outlined_worker_fan_in_from_pre_worker_stage(&stage);

    assert_eq!(
        gxtb_get_kfock_outlined_worker_flow().inputs,
        &[
            GxtbKfockDescriptor::Var760,
            GxtbKfockDescriptor::IStack800,
            GxtbKfockDescriptor::IStack860,
            GxtbKfockDescriptor::IStack8c0,
        ],
        "line 2541 hidden descriptor fan-in order"
    );
    for ((row, col), &value) in fan_in.density_overlap_source_matrix.indexed_iter() {
        assert_close(
            value,
            stage.source_stage.density_overlap_workspace[[row, col]],
            0.0,
            &format!("line 2541 fan-in var_760({row},{col})"),
        );
    }
    for index in 0..basis.nao {
        assert_close(
            fan_in.density_column_source[index],
            stage.source_stage.onsite_fx_inputs.density_column_source[index],
            0.0,
            &format!("line 2541 fan-in iStack_800({index})"),
        );
        assert_close(
            fan_in.density_overlap_diagonal_source[index],
            stage
                .source_stage
                .onsite_fx_inputs
                .density_overlap_diagonal_source[index],
            0.0,
            &format!("line 2541 fan-in iStack_860({index})"),
        );
        assert_close(
            fan_in.product_row_sum_source[index],
            stage.source_stage.onsite_fx_inputs.product_row_sum_source[index],
            0.0,
            &format!("line 2541 fan-in iStack_8c0({index})"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_alias_inputs_from_pre_stage_keeps_late_sources_explicit() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let symmetric_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        if row <= col {
            0.4 + row as Real * 0.03 - col as Real * 0.02
        } else {
            -5.0
        }
    });
    let right_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.2 + row as Real * 0.04 + col as Real * 0.01
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), 1.5);
    let density_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.8 + row as Real * 0.05 - col as Real * 0.07
    });
    let density_overlap_product_factor =
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            0.3 + row as Real * 0.02 + col as Real * 0.04
        });
    let zero_dgemm_workspace_scratch = Array2::<Real>::zeros((basis.nao, basis.nao));
    let stage = gxtb_kfock_pre_stage_matrices(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
        density_source_matrix.view(),
        2,
        density_overlap_product_factor.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let cluster2_exchange_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.6 + row as Real * 0.08 + col as Real * 0.03
    });
    let cluster3_density_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.9 - row as Real * 0.01 + col as Real * 0.09
    });

    let aliases = gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage(
        &stage,
        cluster2_exchange_source.view(),
        cluster3_density_source.view(),
    )
    .unwrap();
    let sources = gxtb_get_kfock_hadamard_descriptor_sources_from_released_aliases(aliases);
    assert_close(
        sources.density_overlap_source_matrix.unwrap()[[0, 1]],
        stage.source_stage.density_overlap_workspace[[0, 1]],
        0.0,
        "cluster-1 var_760 comes from recovered pre-worker source stage",
    );
    assert_close(
        sources.cluster2_shell_source.unwrap()[[1, 0]],
        cluster2_exchange_source[[1, 0]],
        0.0,
        "cluster-2 aliases still require the explicit current iStack_d0 source",
    );
    assert_close(
        sources.cluster3_shell_source.unwrap()[[1, 1]],
        cluster3_density_source[[1, 1]],
        0.0,
        "cluster-3 aliases still require the explicit current var_4a8 source",
    );

    let wrong_cluster2 = Array2::<Real>::zeros((basis.nao + 1, basis.nao));
    assert!(gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage(
        &stage,
        wrong_cluster2.view(),
        cluster3_density_source.view(),
    )
    .is_err());
    let wrong_cluster3 = Array2::<Real>::zeros((basis.nao, basis.nao + 1));
    assert!(gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage(
        &stage,
        cluster2_exchange_source.view(),
        wrong_cluster3.view(),
    )
    .is_err());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_alias_inputs_from_released_current_descriptors_select_views() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let symmetric_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        if row <= col {
            0.7 + row as Real * 0.04 + col as Real * 0.01
        } else {
            -9.0
        }
    });
    let right_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.2 - row as Real * 0.03 + col as Real * 0.02
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), -2.0);
    let density_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.1 + row as Real * 0.06 + col as Real * 0.05
    });
    let density_overlap_product_factor =
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            0.5 + row as Real * 0.01 - col as Real * 0.04
        });
    let zero_dgemm_workspace_scratch = Array2::<Real>::zeros((basis.nao, basis.nao));
    let stage = gxtb_kfock_pre_stage_matrices(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
        density_source_matrix.view(),
        3,
        density_overlap_product_factor.view(),
        zero_dgemm_workspace_scratch.view(),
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

    let aliases = gxtb_kfock_alias_inputs_from_descriptors(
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
    let sources = gxtb_get_kfock_hadamard_descriptor_sources_from_released_aliases(aliases);

    assert_close(
        sources.density_overlap_source_matrix.unwrap()[[0, 0]],
        stage.source_stage.density_overlap_workspace[[0, 0]],
        0.0,
        "cluster-1 source still comes from the recovered pre-worker stage",
    );
    assert_close(
        sources.cluster2_shell_source.unwrap()[[1, 2]],
        cluster2_data[2 * matrix_len + 1 + 2 * basis.nao],
        0.0,
        "cluster-2 descriptor selects the recovered iStack_d0 current matrix",
    );
    assert_close(
        sources.cluster3_shell_source.unwrap()[[2, 1]],
        cluster3_data[matrix_len + 2 + basis.nao],
        0.0,
        "cluster-3 descriptor selects the recovered var_4a8 current matrix",
    );

    let wrong_shape = gxtb_kfock_alias_inputs_from_descriptors(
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_complete_sources_from_released_aliases_reuses_current_views() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let symmetric_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        if row <= col {
            0.5 + row as Real * 0.02 + col as Real * 0.03
        } else {
            -1.0
        }
    });
    let right_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.4 + row as Real * 0.01 + col as Real * 0.04
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), 0.75);
    let density_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.2 + row as Real * 0.03 - col as Real * 0.02
    });
    let density_overlap_product_factor =
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            0.7 - row as Real * 0.02 + col as Real * 0.01
        });
    let zero_dgemm_workspace_scratch = Array2::<Real>::zeros((basis.nao, basis.nao));
    let stage = gxtb_kfock_pre_stage_matrices(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
        density_source_matrix.view(),
        2,
        density_overlap_product_factor.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();

    let matrix_len = basis.nao * basis.nao;
    let cluster2_data = (0..matrix_len * 4)
        .map(|index| 20.0 + index as Real * 0.5)
        .collect::<Vec<_>>();
    let cluster3_data = (0..matrix_len * 3)
        .map(|index| -8.0 + index as Real * 0.125)
        .collect::<Vec<_>>();
    let aliases = gxtb_kfock_alias_inputs_from_descriptors(
        &stage,
        &cluster2_data,
        GxtbKfockHadamardCluster2SourceDescriptorInput {
            outer_index: 5,
            outer_lower_bound: 3,
            outer_stride: matrix_len as isize,
            rows: basis.nao,
            cols: basis.nao,
            row_stride: 1,
            col_stride: basis.nao as isize,
        },
        &cluster3_data,
        GxtbKfockHadamardCluster3SourceDescriptorInput {
            one_based_column: 3,
            column_stride: matrix_len as isize,
            rows: basis.nao,
            cols: basis.nao,
            row_stride: 1,
            col_stride: basis.nao as isize,
        },
    )
    .unwrap();

    let complete_sources =
        gxtb_get_kfock_hadamard_complete_sources_from_released_aliases(&stage, aliases).unwrap();
    assert_close(
        complete_sources.cluster2_shell_source[[2, 1]],
        cluster2_data[2 * matrix_len + 2 + basis.nao],
        0.0,
        "iStack_bc0 reuses the recovered current iStack_d0 alias",
    );
    assert_close(
        complete_sources.cluster2_atom_source[[2, 1]],
        complete_sources.cluster2_shell_source[[2, 1]],
        0.0,
        "iStack_b60 reuses the same cluster-2 current alias",
    );
    assert_close(
        complete_sources.cluster2_onsite_source[[2, 1]],
        complete_sources.cluster2_shell_source[[2, 1]],
        0.0,
        "iStack_b00 reuses the same cluster-2 current alias",
    );
    assert_close(
        complete_sources.cluster3_shell_source[[1, 2]],
        cluster3_data[2 * matrix_len + 1 + 2 * basis.nao],
        0.0,
        "iStack_aa0 reuses the recovered current var_4a8 alias",
    );
    assert_close(
        complete_sources.cluster3_atom_source[[1, 2]],
        complete_sources.cluster3_shell_source[[1, 2]],
        0.0,
        "iStack_a40 reuses the same cluster-3 current alias",
    );
    assert_close(
        complete_sources.cluster3_onsite_source[[1, 2]],
        complete_sources.cluster3_shell_source[[1, 2]],
        0.0,
        "iStack_9e0 reuses the same cluster-3 current alias",
    );

    let descriptor_sources =
        gxtb_kfock_hadamard_sources_complete(&stage, complete_sources).unwrap();
    assert_close(
        descriptor_sources.cluster2_atom_source.unwrap()[[2, 1]],
        complete_sources.cluster2_shell_source[[2, 1]],
        0.0,
        "alias-backed complete sources feed the descriptor-complete builder",
    );
    assert_close(
        descriptor_sources.cluster3_onsite_source.unwrap()[[1, 2]],
        complete_sources.cluster3_shell_source[[1, 2]],
        0.0,
        "cluster-3 alias-backed complete sources feed the descriptor-complete builder",
    );

    let wrong_shape = Array2::<Real>::zeros((basis.nao + 1, basis.nao));
    let err = gxtb_get_kfock_hadamard_complete_sources_from_released_aliases(
        &stage,
        GxtbKfockHadamardAliasInputs {
            density_overlap_source_matrix: Some(
                stage.source_stage.density_overlap_workspace.view(),
            ),
            cluster2_current_exchange_source: Some(wrong_shape.view()),
            cluster3_current_density_source: Some(complete_sources.cluster3_shell_source),
        },
    )
    .unwrap_err();
    assert!(
        format!("{err}").contains("cluster-2 current iStack_d0 alias"),
        "shape errors should identify the recovered alias source, got {err}"
    );

    let missing = gxtb_get_kfock_hadamard_complete_sources_from_released_aliases(
        &stage,
        GxtbKfockHadamardAliasInputs {
            density_overlap_source_matrix: Some(
                stage.source_stage.density_overlap_workspace.view(),
            ),
            cluster2_current_exchange_source: Some(complete_sources.cluster2_shell_source),
            cluster3_current_density_source: None,
        },
    )
    .unwrap_err();
    assert!(
        format!("{missing}").contains("cluster-3 current var_4a8 alias"),
        "missing-source errors should identify the recovered alias source, got {missing}"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_worker_call_state_keeps_released_scalar_descriptors() {
    let singleton = gxtb_get_kfock_outlined_worker_call_scalars(1, 1).unwrap();
    assert_eq!(singleton.one_based_column, 1);
    assert_close(
        singleton.source_symmetry_scale,
        0.5,
        0.0,
        "line 2541 var_878 scale for a one-column source",
    );
    assert_eq!(singleton.unit_stride, 1);
    assert_eq!(singleton.real_byte_stride, 8);

    let multi_column = gxtb_get_kfock_outlined_worker_call_scalars(3, 2).unwrap();
    assert_eq!(multi_column.one_based_column, 2);
    assert_close(
        multi_column.source_symmetry_scale,
        1.0,
        0.0,
        "line 2541 var_878 scale for multi-column sources",
    );
    assert_eq!(multi_column.unit_stride, 1);
    assert_eq!(multi_column.real_byte_stride, 8);

    assert!(gxtb_get_kfock_outlined_worker_call_scalars(0, 1).is_err());
    assert!(gxtb_get_kfock_outlined_worker_call_scalars(2, 0).is_err());
    assert!(gxtb_get_kfock_outlined_worker_call_scalars(2, 3).is_err());

    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let tensor = gxtb_fock_onsite_fx_scaling_tensor_from_tables(&structure, &basis).unwrap();
    let symmetric_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        if row <= col {
            0.2 + row as Real * 0.04 + col as Real * 0.03
        } else {
            -9.0
        }
    });
    let right_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.3 + row as Real * 0.05 - col as Real * 0.01
    });
    let density_overlap_scratch = Array2::<Real>::from_elem((basis.nao, basis.nao), 2.0);
    let density_source_matrix = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.1 + row as Real * 0.07 - col as Real * 0.11
    });
    let density_overlap_product_factor =
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            -0.6 + row as Real * 0.02 + col as Real * 0.05
        });
    let zero_dgemm_workspace_scratch = Array2::<Real>::zeros((basis.nao, basis.nao));

    let stage = gxtb_kfock_pre_stage_matrices(
        symmetric_source_matrix.view(),
        right_source_matrix.view(),
        density_overlap_scratch.view(),
        density_source_matrix.view(),
        2,
        density_overlap_product_factor.view(),
        zero_dgemm_workspace_scratch.view(),
        &basis,
        tensor.view(),
    )
    .unwrap();
    let call_state =
        gxtb_get_kfock_outlined_worker_call_state_from_pre_worker_stage(&stage).unwrap();

    assert_close(
        call_state.fan_in.density_column_source[0],
        stage.source_stage.onsite_fx_inputs.density_column_source[0],
        0.0,
        "line 2541 call-state fan-in source",
    );
    assert_eq!(call_state.scalars, multi_column);
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_alias_sources_follow_decompiled_cluster_pointer_groups() {
    let density_overlap_source_matrix = array![[1.0, 2.0], [3.0, 4.0]];
    let cluster2_exchange_source = array![[5.0, 6.0], [7.0, 8.0]];
    let cluster3_density_source = array![[9.0, 10.0], [11.0, 12.0]];

    let aliases = gxtb_get_kfock_hadamard_source_aliases();
    assert_eq!(aliases.len(), 2);
    assert_eq!(
        aliases[0].descriptors,
        &[
            GxtbKfockDescriptor::IStackBc0,
            GxtbKfockDescriptor::IStackB60,
            GxtbKfockDescriptor::IStackB00,
        ],
        "x64 lines 2863/2907/2921 compute cluster-2 descriptors from the same iStack_d0 slice"
    );
    assert_eq!(aliases[0].source_base, GxtbKfockDescriptor::IStackD0);
    assert_eq!(aliases[0].evidence_lines, &[2863, 2907, 2921]);
    assert_eq!(
        aliases[1].descriptors,
        &[
            GxtbKfockDescriptor::IStackAa0,
            GxtbKfockDescriptor::IStackA40,
            GxtbKfockDescriptor::IStack9e0,
        ],
        "x64 lines 3112/3144/3152 assign cluster-3 descriptors from the same var_4a8 slice"
    );
    assert_eq!(aliases[1].source_base, GxtbKfockDescriptor::Var4A8);
    assert_eq!(aliases[1].evidence_lines, &[3102, 3112, 3144, 3152]);

    let sources = gxtb_get_kfock_hadamard_descriptor_sources_from_released_aliases(
        GxtbKfockHadamardAliasInputs {
            density_overlap_source_matrix: Some(density_overlap_source_matrix.view()),
            cluster2_current_exchange_source: Some(cluster2_exchange_source.view()),
            cluster3_current_density_source: Some(cluster3_density_source.view()),
        },
    );

    assert_close(
        sources.density_overlap_source_matrix.unwrap()[[1, 0]],
        density_overlap_source_matrix[[1, 0]],
        0.0,
        "cluster-1 var_760 source stays explicit",
    );
    for (name, source) in [
        ("iStack_bc0", sources.cluster2_shell_source.unwrap()),
        ("iStack_b60", sources.cluster2_atom_source.unwrap()),
        ("iStack_b00", sources.cluster2_onsite_source.unwrap()),
    ] {
        assert_close(
            source[[0, 1]],
            cluster2_exchange_source[[0, 1]],
            0.0,
            &format!("cluster-2 alias source {name}"),
        );
    }
    for (name, source) in [
        ("iStack_aa0", sources.cluster3_shell_source.unwrap()),
        ("iStack_a40", sources.cluster3_atom_source.unwrap()),
        ("iStack_9e0", sources.cluster3_onsite_source.unwrap()),
    ] {
        assert_close(
            source[[1, 1]],
            cluster3_density_source[[1, 1]],
            0.0,
            &format!("cluster-3 alias source {name}"),
        );
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_current_views_follow_released_pointer_arithmetic() {
    let cluster2_data = (0..48)
        .map(|index| 10.0 + index as Real)
        .collect::<Vec<_>>();
    let sandwiched_density_terms = gxtb_get_kfock_hadamard_cluster2_current_exchange_source_view(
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
    assert_eq!(sandwiched_density_terms.shape(), &[3, 4]);
    assert_close(
        sandwiched_density_terms[[2, 3]],
        cluster2_data[24 + 2 + 3 * 3],
        0.0,
        "cluster-2 iStack_d0 current source uses (outer-lower)*stride + base",
    );

    let cluster3_data = (0..64)
        .map(|index| -20.0 + index as Real * 0.5)
        .collect::<Vec<_>>();
    let density_terms = gxtb_get_kfock_hadamard_cluster3_current_density_source_view(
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
    assert_eq!(density_terms.shape(), &[4, 4]);
    assert_close(
        density_terms[[1, 2]],
        cluster3_data[32 + 1 + 2 * 4],
        0.0,
        "cluster-3 var_4a8 current source uses (one_based_column - 1)*stride + base",
    );

    assert!(
        gxtb_get_kfock_hadamard_cluster2_current_exchange_source_view(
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
        .is_err()
    );
    assert!(
        gxtb_get_kfock_hadamard_cluster3_current_density_source_view(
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
        .is_err()
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_cluster2_post_copy_moves_product_then_zeroes() {
    let mut exchange_source_data = vec![-1.0; 40];
    let mut density_overlap_product = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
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
        &mut exchange_source_data,
        descriptor,
        &mut density_overlap_product,
    )
    .unwrap();

    for row in 0..2 {
        for col in 0..3 {
            assert_close(
                exchange_source_data[24 + row + col * 2],
                (row * 3 + col + 1) as Real,
                0.0,
                &format!("post-cluster2 copy iStack_d0({row},{col})"),
            );
            assert_close(
                density_overlap_product[[row, col]],
                0.0,
                0.0,
                &format!("post-cluster2 zero iStack_920({row},{col})"),
            );
        }
    }

    let mut wrong_shape = array![[1.0, 2.0, 3.0]];
    assert!(gxtb_get_kfock_apply_cluster2_post_hadamard_copy_and_zero(
        &mut exchange_source_data,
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
        &mut exchange_source_data,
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_alias_sequence_applies_released_cluster_order() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density_overlap_source_matrix =
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            0.2 + (row * 3 + col) as Real
        });
    let cluster2_exchange_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.4 + (row * 5 + col) as Real
    });
    let cluster3_density_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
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
        density_overlap_source_matrix: Some(density_overlap_source_matrix.view()),
        cluster2_current_exchange_source: Some(cluster2_exchange_source.view()),
        cluster3_current_density_source: Some(cluster3_density_source.view()),
    };

    let mut actual = Array2::zeros((basis.nao, basis.nao));
    gxtb_kfock_hadamard_add_aliases(&mut actual, &basis, alias_inputs, &scales).unwrap();

    let mut expected = Array2::zeros((basis.nao, basis.nao));
    gxtb_shell_hadamard_add(
        &mut expected,
        density_overlap_source_matrix.view(),
        &basis,
        shell_scale.view(),
        0.17,
    )
    .unwrap();
    gxtb_atom_hadamard_add(
        &mut expected,
        density_overlap_source_matrix.view(),
        &basis,
        atom_scale.view(),
        -0.19,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        density_overlap_source_matrix.view(),
        &basis,
        fx_tensor.view(),
        0.23,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        density_overlap_source_matrix.view(),
        &basis,
        ri_tensor.view(),
        -0.29,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        cluster2_exchange_source.view(),
        &basis,
        fx_tensor.view(),
        0.23,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        cluster2_exchange_source.view(),
        &basis,
        ri_tensor.view(),
        -0.29,
    )
    .unwrap();
    gxtb_shell_hadamard_add(
        &mut expected,
        cluster2_exchange_source.view(),
        &basis,
        shell_scale.view(),
        0.17,
    )
    .unwrap();
    gxtb_shell_hadamard_add(
        &mut expected,
        cluster3_density_source.view(),
        &basis,
        shell_scale.view(),
        0.17,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        cluster3_density_source.view(),
        &basis,
        fx_tensor.view(),
        0.23,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        cluster3_density_source.view(),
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_alias_closure_from_density_overlap_feeds_bo_onsite_sources() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        0.03 + 0.017 * row as Real - 0.011 * col as Real
    });
    let overlap = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        if row == col {
            1.0
        } else {
            0.04 + 0.003 * (row + col) as Real
        }
    });
    let closure =
        gxtb_get_kfock_hadamard_alias_closure_from_density_overlap(density.view(), overlap.view())
            .expect("build density/overlap-owned Hadamard alias closure");
    let callsite_sources =
        gxtb_kfock_hadamard_sources_from_density_overlap(density.view(), overlap.view())
            .expect("build expected callsite source matrices");

    let alias_inputs = closure.as_alias_inputs();
    assert_matrix_close(
        alias_inputs
            .density_overlap_source_matrix
            .expect("cluster1 alias source"),
        callsite_sources.overlap_density_source.view(),
        0.0,
        "cluster1 BO/onsite alias closure source",
    );
    assert_matrix_close(
        alias_inputs
            .cluster2_current_exchange_source
            .expect("cluster2 alias source"),
        callsite_sources.half_overlap_density_overlap_source.view(),
        0.0,
        "cluster2 onsite alias closure source",
    );
    assert_matrix_close(
        alias_inputs
            .cluster3_current_density_source
            .expect("cluster3 alias source"),
        callsite_sources.untransformed_density_source.view(),
        0.0,
        "cluster3 onsite alias closure source",
    );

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

    let mut actual = Array2::zeros((basis.nao, basis.nao));
    gxtb_kfock_hadamard_add_aliases(&mut actual, &basis, alias_inputs, &scales)
        .expect("apply density/overlap-owned alias closure");

    let mut expected = Array2::zeros((basis.nao, basis.nao));
    gxtb_shell_hadamard_add(
        &mut expected,
        callsite_sources.overlap_density_source.view(),
        &basis,
        shell_scale.view(),
        0.17,
    )
    .unwrap();
    gxtb_atom_hadamard_add(
        &mut expected,
        callsite_sources.overlap_density_source.view(),
        &basis,
        atom_scale.view(),
        -0.19,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        callsite_sources.overlap_density_source.view(),
        &basis,
        fx_tensor.view(),
        0.23,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        callsite_sources.overlap_density_source.view(),
        &basis,
        ri_tensor.view(),
        -0.29,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        callsite_sources.half_overlap_density_overlap_source.view(),
        &basis,
        fx_tensor.view(),
        0.23,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        callsite_sources.half_overlap_density_overlap_source.view(),
        &basis,
        ri_tensor.view(),
        -0.29,
    )
    .unwrap();
    gxtb_shell_hadamard_add(
        &mut expected,
        callsite_sources.half_overlap_density_overlap_source.view(),
        &basis,
        shell_scale.view(),
        0.17,
    )
    .unwrap();
    gxtb_shell_hadamard_add(
        &mut expected,
        callsite_sources.untransformed_density_source.view(),
        &basis,
        shell_scale.view(),
        0.17,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        callsite_sources.untransformed_density_source.view(),
        &basis,
        fx_tensor.view(),
        0.23,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        callsite_sources.untransformed_density_source.view(),
        &basis,
        ri_tensor.view(),
        -0.29,
    )
    .unwrap();

    assert_matrix_close(
        actual.view(),
        expected.view(),
        1.0e-10,
        "density/overlap-owned Hadamard alias closure",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_alias_sequence_accepts_cluster_specific_scale_sources() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density_overlap_source_matrix =
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            0.19 + (row * 3 + col) as Real
        });
    let cluster2_exchange_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        -0.31 + (row * 5 + col) as Real
    });
    let cluster3_density_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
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
        overlap_density_terms: GxtbKfockHadamardScaleInputs {
            shell_scale: shell_scale_1.view(),
            atom_scale: atom_scale_1.view(),
            onsite_fx_tensor: fx_tensor_1.view(),
            onsite_ri_tensor: ri_tensor_1.view(),
            shell_prefactor: 0.13,
            atom_prefactor: -0.17,
            onsite_fx_prefactor: 0.19,
            onsite_ri_prefactor: -0.23,
        },
        sandwiched_density_terms: GxtbKfockHadamardScaleInputs {
            shell_scale: shell_scale_2.view(),
            atom_scale: atom_scale_2.view(),
            onsite_fx_tensor: fx_tensor_2.view(),
            onsite_ri_tensor: ri_tensor_2.view(),
            shell_prefactor: -0.31,
            atom_prefactor: 0.0,
            onsite_fx_prefactor: 0.37,
            onsite_ri_prefactor: -0.41,
        },
        density_terms: GxtbKfockHadamardScaleInputs {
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
        density_overlap_source_matrix: Some(density_overlap_source_matrix.view()),
        cluster2_current_exchange_source: Some(cluster2_exchange_source.view()),
        cluster3_current_density_source: Some(cluster3_density_source.view()),
    };

    let mut actual = Array2::zeros((basis.nao, basis.nao));
    gxtb_kfock_hadamard_add_aliases_scaled(&mut actual, &basis, alias_inputs, &scales).unwrap();

    let mut expected = Array2::zeros((basis.nao, basis.nao));
    gxtb_shell_hadamard_add(
        &mut expected,
        density_overlap_source_matrix.view(),
        &basis,
        shell_scale_1.view(),
        0.13,
    )
    .unwrap();
    gxtb_atom_hadamard_add(
        &mut expected,
        density_overlap_source_matrix.view(),
        &basis,
        atom_scale_1.view(),
        -0.17,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        density_overlap_source_matrix.view(),
        &basis,
        fx_tensor_1.view(),
        0.19,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        density_overlap_source_matrix.view(),
        &basis,
        ri_tensor_1.view(),
        -0.23,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        cluster2_exchange_source.view(),
        &basis,
        fx_tensor_2.view(),
        0.37,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        cluster2_exchange_source.view(),
        &basis,
        ri_tensor_2.view(),
        -0.41,
    )
    .unwrap();
    gxtb_shell_hadamard_add(
        &mut expected,
        cluster2_exchange_source.view(),
        &basis,
        shell_scale_2.view(),
        -0.31,
    )
    .unwrap();
    gxtb_shell_hadamard_add(
        &mut expected,
        cluster3_density_source.view(),
        &basis,
        shell_scale_3.view(),
        0.43,
    )
    .unwrap();
    gxtb_onsite_fx_tensor_hadamard_add(
        &mut expected,
        cluster3_density_source.view(),
        &basis,
        fx_tensor_3.view(),
        -0.47,
    )
    .unwrap();
    gxtb_onsite_ri_tensor_hadamard_add(
        &mut expected,
        cluster3_density_source.view(),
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_alias_validates_scale_labels() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density_overlap_source_matrix = Array2::from_elem((basis.nao, basis.nao), 0.2);
    let cluster2_exchange_source = Array2::from_elem((basis.nao, basis.nao), -0.4);
    let cluster3_density_source = Array2::from_elem((basis.nao, basis.nao), 0.7);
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
        overlap_density_terms: GxtbKfockHadamardScaleInputs {
            shell_scale: shell_scale.view(),
            atom_scale: atom_scale.view(),
            onsite_fx_tensor: fx_tensor.view(),
            onsite_ri_tensor: ri_tensor.view(),
            shell_prefactor: 0.17,
            atom_prefactor: -0.19,
            onsite_fx_prefactor: 0.23,
            onsite_ri_prefactor: -0.29,
        },
        sandwiched_density_terms: GxtbKfockHadamardScaleInputs {
            shell_scale: shell_scale.view(),
            atom_scale: atom_scale.view(),
            onsite_fx_tensor: fx_tensor.view(),
            onsite_ri_tensor: ri_tensor.view(),
            shell_prefactor: 0.31,
            atom_prefactor: 0.0,
            onsite_fx_prefactor: -0.37,
            onsite_ri_prefactor: 0.41,
        },
        density_terms: GxtbKfockHadamardScaleInputs {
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
        density_overlap_source_matrix: Some(density_overlap_source_matrix.view()),
        cluster2_current_exchange_source: Some(cluster2_exchange_source.view()),
        cluster3_current_density_source: Some(cluster3_density_source.view()),
    };
    let recovered_labels = gxtb_get_kfock_hadamard_released_scale_source_labels();
    assert_eq!(
        recovered_labels.density_terms.onsite_ri_tensor,
        Some("iVar28"),
        "x64 cluster-3 onsite-RI helper uses a bare iVar28 object expression, not slot 0x290"
    );

    let mut accepted = Array2::zeros((basis.nao, basis.nao));
    gxtb_kfock_hadamard_add_aliases_labeled_scales(
        &mut accepted,
        &basis,
        alias_inputs,
        &scales,
        &recovered_labels,
    )
    .unwrap();

    let mut wrong_labels = recovered_labels;
    wrong_labels.density_terms.onsite_ri_tensor = Some("iStack_3c0 + 0x290");
    let mut rejected = Array2::from_elem((basis.nao, basis.nao), 7.0);
    let before = rejected.clone();
    let err = gxtb_kfock_hadamard_add_aliases_labeled_scales(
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_hadamard_alias_sequence_rejects_missing_sources_before_writeback() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let density_overlap_source_matrix =
        Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
            0.5 + (row + col) as Real
        });
    let cluster2_exchange_source = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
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

    let err = gxtb_kfock_hadamard_add_aliases(
        &mut target,
        &basis,
        GxtbKfockHadamardAliasInputs {
            density_overlap_source_matrix: Some(density_overlap_source_matrix.view()),
            cluster2_current_exchange_source: Some(cluster2_exchange_source.view()),
            cluster3_current_density_source: None,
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_post3_ao_cache_update_contract_records_x64_target_arithmetic() {
    let contract = gxtb_get_kfock_post_cluster3_ao_cache_update_contract();

    assert_eq!(contract.daxpy_line, 3283);
    assert_eq!(contract.scatter_line, 3297);
    assert_eq!(
        contract.target_owner_descriptor,
        GxtbKfockDescriptor::IStackD0
    );
    assert_eq!(
        contract.daxpy_target_descriptor,
        GxtbKfockDescriptor::IStack628
    );
    assert_eq!(
        contract.daxpy_source_descriptor,
        GxtbKfockDescriptor::IStack670
    );
    assert_eq!(
        contract.source_matrix_descriptor,
        GxtbKfockDescriptor::Var4A0
    );
    assert_eq!(contract.loop_extent_descriptor, GxtbKfockDescriptor::Var4B8);
    assert_eq!(
        contract.daxpy_scale_descriptor,
        GxtbKfockDescriptor::IStack580
    );
    assert_eq!(
        contract.scatter_scale_descriptor,
        GxtbKfockDescriptor::IStack5e0
    );
    assert_eq!(contract.target_base_field_offset, 0x3b0);
    assert_eq!(contract.element_length_field_offset, 0x3e0);
    assert_eq!(contract.column_stride_field_offset, 0x400);
    assert_eq!(contract.column_lower_bound_field_offset, 0x408);
    assert_eq!(contract.fixed_stride_field_offset, 0x418);
    assert_eq!(contract.fixed_lower_bound_field_offset, 0x420);
    assert_eq!(contract.daxpy_literal_hex, "0x3fe0000000000000");
    assert_eq!(contract.scatter_literal_hex, "0x3fd0000000000000");
    assert_close(
        contract.daxpy_prefactor,
        0.5,
        0.0,
        "line-3283 post-cluster3 DAXPY prefactor",
    );
    assert_close(
        contract.scatter_prefactor,
        0.25,
        0.0,
        "line-3297 post-cluster3 scatter prefactor",
    );
    assert!(
        contract
            .target_pointer_expression
            .contains("iStack_d0 + 0x3b0"),
        "contract should preserve the x64 AO-cache descriptor-base expression"
    );
    assert!(
        contract.si_context.contains("below SI Eq. 153/159"),
        "post-cluster3 AO-cache mutation should stay below the dense MFX/OFX equation boundary"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_post3_worker_math_matches_released_body_slice() {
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_post3_worker_applies_symmetric_matrix_update_to_current_slice() {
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_post3_worker_current_slice_view_uses_fixed_index_descriptor_offset() {
    let mut data = (0..80).map(|index| 1.0 + index as Real).collect::<Vec<_>>();
    let descriptor = GxtbKfockPostCluster3WorkerSliceDescriptorInput {
        fixed_index: 5,
        fixed_lower_bound: 3,
        fixed_stride: 16,
        base_offset_adjustment: 0,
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
            base_offset_adjustment: 0,
            dimension: 4,
            row_stride: 1,
            col_stride: 4,
        },
    )
    .is_err());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_post3_worker_x64_descriptor_fields_select_and_update_slice() {
    let fields = GxtbKfockPostCluster3WorkerX64DescriptorFields {
        extent: 4,
        second_dim_stride_bytes: 32,
        fixed_dim_lower_bound: 3,
        fixed_dim_stride_bytes: 128,
    };

    let descriptor = gxtb_kfock_post3_slice_desc_x64(5, fields).unwrap();
    assert_eq!(
        descriptor,
        GxtbKfockPostCluster3WorkerSliceDescriptorInput {
            fixed_index: 5,
            fixed_lower_bound: 3,
            fixed_stride: 16,
            base_offset_adjustment: 0,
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

    assert!(gxtb_kfock_post3_slice_desc_x64(
        5,
        GxtbKfockPostCluster3WorkerX64DescriptorFields {
            extent: 4,
            second_dim_stride_bytes: 30,
            fixed_dim_lower_bound: 3,
            fixed_dim_stride_bytes: 128,
        },
    )
    .is_err());
    assert!(gxtb_kfock_post3_slice_desc_x64(
        5,
        GxtbKfockPostCluster3WorkerX64DescriptorFields {
            extent: 0,
            second_dim_stride_bytes: 32,
            fixed_dim_lower_bound: 3,
            fixed_dim_stride_bytes: 128,
        },
    )
    .is_err());
    assert!(gxtb_kfock_post3_slice_desc_x64(
        5,
        GxtbKfockPostCluster3WorkerX64DescriptorFields {
            extent: 4,
            second_dim_stride_bytes: 32,
            fixed_dim_lower_bound: 3,
            fixed_dim_stride_bytes: -8,
        },
    )
    .is_err());
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_post3_worker_full_x64_descriptor_fields_apply_lower_bounds() {
    let fields = GxtbKfockPostCluster3WorkerX64FullDescriptorFields {
        extent: 3,
        second_dim_stride_bytes: 48,
        second_dim_lower_bound: 4,
        fixed_dim_lower_bound: 7,
        fixed_dim_stride_bytes: 240,
        diagonal_lower_bound: 2,
    };

    let descriptor = gxtb_kfock_post3_slice_desc_x64_full(8, fields).unwrap();
    assert_eq!(
        descriptor,
        GxtbKfockPostCluster3WorkerSliceDescriptorInput {
            fixed_index: 8,
            fixed_lower_bound: 7,
            fixed_stride: 30,
            base_offset_adjustment: -19,
            dimension: 3,
            row_stride: 1,
            col_stride: 6,
        },
        "x64 fcn.0801667b offsets 0x408 and 0x3f0 shift the selected descriptor slice base"
    );

    let mut data = (0..96).map(|index| 1.0 + index as Real).collect::<Vec<_>>();
    gxtb_kfock_post3_update_x64_full(&mut data, 8, fields, 2.0).unwrap();

    let selected_base = 11usize;
    assert_close(
        data[selected_base],
        -12.0,
        1.0e-15,
        "fcn.0801667b full x64-field lower-bound diagonal writeback",
    );
    assert_close(
        data[selected_base + 1],
        -15.5,
        1.0e-15,
        "fcn.0801667b full x64-field lower-bound lower writeback",
    );
    assert_close(
        data[selected_base + 6],
        -15.5,
        1.0e-15,
        "fcn.0801667b full x64-field lower-bound upper writeback",
    );
    assert_close(
        data[30],
        31.0,
        0.0,
        "lower-bound-aware selector must not update the old unit-lower slice base",
    );

    assert!(
        gxtb_kfock_post3_slice_desc_x64_full(
            8,
            GxtbKfockPostCluster3WorkerX64FullDescriptorFields {
                extent: 3,
                second_dim_stride_bytes: 48,
                second_dim_lower_bound: 7,
                fixed_dim_lower_bound: 7,
                fixed_dim_stride_bytes: 240,
                diagonal_lower_bound: 7,
            },
        )
        .is_err(),
        "descriptor lower-bound adjustment that points before the data base must be rejected",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_worker_tail_weight_views_apply_released_store_offsets() {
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_worker_accumulators_match_released_x64_fma_order() {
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_worker_source_terms_match_released_scalar_loop_formulas() {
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_worker_fan_in_view_cache_uses_pre_worker_vectors() {
    let stage = GxtbKfockPreWorkerStage {
        source_stage: GxtbKfockSourceStage {
            source_column_count: 1,
            one_based_column: 1,
            density_overlap_workspace: Array2::zeros((2, 2)),
            density_overlap_product: Array2::zeros((2, 2)),
            onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
                density_column_source: array![10.0, 11.0, 12.0, 13.0, 14.0],
                density_overlap_diagonal_source: array![20.0, 21.0, 22.0, 23.0, 24.0],
                product_row_sum_source: array![30.0, 31.0, 32.0, 33.0, 34.0],
            },
            onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
                onsite_fx_density_column: array![0.0, 0.0],
                onsite_fx_density_overlap_diagonal: array![0.0, 0.0],
                onsite_fx_product_row_sum: array![0.0, 0.0],
            },
        },
        zero_dgemm_workspace_after_line2524: Array2::zeros((2, 2)),
    };

    let cache = gxtb_kfock_worker_fanin_cache_from_pre_stage(&stage, 1, 3, 2).unwrap();

    assert_eq!(cache.row_offset_index, 1);
    assert_eq!(cache.outer_source_index, 3);
    assert_eq!(cache.source_count, 2);
    assert_eq!(cache.left_product_row_sum_source.to_vec(), vec![31.0, 32.0]);
    assert_eq!(cache.right_density_column_source.to_vec(), vec![11.0, 12.0]);
    assert_eq!(
        cache.quadratic_density_overlap_diagonal_source.to_vec(),
        vec![21.0, 22.0]
    );
    assert_close(
        cache.left_density_column_scale,
        6.5,
        0.0,
        "left column scale uses -0x910 iStack_800 outer source times recovered var_878",
    );
    assert_close(
        cache.right_product_row_sum_scale,
        16.5,
        0.0,
        "right column scale uses -0x968 iStack_8c0 outer source times recovered var_878",
    );
    assert_close(
        cache.quadratic_density_overlap_diagonal_scale,
        23.0,
        0.0,
        "quadratic column scale uses -0x908 iStack_860 outer source without var_878",
    );

    let row_err = gxtb_kfock_worker_fanin_cache_from_pre_stage(&stage, 4, 1, 2).unwrap_err();
    assert!(
        row_err.to_string().contains("-0x9c8") && row_err.to_string().contains("row-offset"),
        "row-offset bounds errors should name the recovered fan-in slot: {row_err}",
    );

    let outer_err = gxtb_kfock_worker_fanin_cache_from_pre_stage(&stage, 0, 9, 1).unwrap_err();
    assert!(
        outer_err.to_string().contains("-0x910") && outer_err.to_string().contains("outer-source"),
        "outer-source bounds errors should name the recovered fan-in slot: {outer_err}",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_worker_current_source_cache_selects_released_matrix_windows() {
    let current_density_source =
        Array2::from_shape_fn((4, 4), |(row, col)| 10.0 * row as Real + col as Real);
    let current_exchange_source = Array2::from_shape_fn((4, 4), |(row, col)| {
        100.0 + 10.0 * row as Real + col as Real
    });
    let current_density_overlap_source = Array2::from_shape_fn((4, 4), |(row, col)| {
        1000.0 + 100.0 * row as Real + col as Real
    });

    let cache = gxtb_kfock_worker_current_cache_from_matrices(
        GxtbKfockOutlinedWorkerCurrentSourceMatrixInput {
            current_density_source: current_density_source.view(),
            current_exchange_source: current_exchange_source.view(),
            current_density_overlap_source: current_density_overlap_source.view(),
            row_offset_index: 1,
            outer_source_index: 2,
            source_count: 2,
            curvature_scale: -0.37,
        },
    )
    .unwrap();

    assert_eq!(cache.source_count, 2);
    assert_eq!(cache.primary_density_source.to_vec(), vec![12.0, 22.0]);
    assert_eq!(cache.mixed_density_weight.to_vec(), vec![12.0, 22.0]);
    assert_eq!(
        cache.primary_exchange_weight.to_vec(),
        vec![112.0, 122.0, 132.0],
        "same-index primary weight keeps the recovered +1 operand headroom",
    );
    assert_eq!(
        cache.mixed_exchange_source.to_vec(),
        vec![112.0, 122.0, 132.0]
    );
    assert_eq!(
        cache.secondary_density_overlap_source.to_vec(),
        vec![1102.0, 1202.0, 1302.0],
        "secondary source uses the -0x928 var_760 outer-source column window",
    );
    assert_eq!(
        cache.diagonal_density_overlap_source.to_vec(),
        vec![1201.0, 1202.0, 1203.0],
        "diagonal source uses the -0x900 var_760 outer-source row window",
    );
    assert_close(
        cache.curvature_scale,
        -0.37,
        0.0,
        "current-source cache preserves recovered curvature scale",
    );

    let fan_left_product_row_sum = array![20.0, 21.0];
    let fan_right_density_column = array![30.0, 31.0];
    let fan_quadratic_density_overlap_diagonal = array![40.0, 41.0];
    let fan_cache = GxtbKfockOutlinedWorkerFanInSourceViewCache {
        row_offset_index: 1,
        outer_source_index: 2,
        source_count: 2,
        left_product_row_sum_source: fan_left_product_row_sum.view(),
        right_density_column_source: fan_right_density_column.view(),
        quadratic_density_overlap_diagonal_source: fan_quadratic_density_overlap_diagonal.view(),
        left_density_column_scale: 0.8,
        right_product_row_sum_scale: -0.6,
        quadratic_density_overlap_diagonal_scale: 0.7,
    };

    let same_views = gxtb_kfock_worker_same_views_from_caches(&fan_cache, &cache).unwrap();
    let same =
        gxtb_get_kfock_outlined_worker_same_index_source_inputs_from_views(same_views).unwrap();
    assert_eq!(
        same[1],
        GxtbKfockOutlinedWorkerSameIndexSourceInput {
            primary_source: 22.0,
            primary_weight: 132.0,
            left_column_scale: 0.8,
            left_source: 21.0,
            right_column_scale: -0.6,
            right_source: 31.0,
            quadratic_column_scale: 0.7,
            quadratic_source: 41.0,
            diagonal_source: 1203.0,
            secondary_source: 1302.0,
            curvature_scale: -0.37,
        },
        "same-index current matrix windows must preserve recovered row/column orientation",
    );

    let offdiag_views = gxtb_kfock_worker_offdiag_views_from_caches(&fan_cache, &cache).unwrap();
    let offdiag =
        gxtb_get_kfock_outlined_worker_offdiagonal_source_inputs_from_views(offdiag_views).unwrap();
    assert_eq!(
        offdiag[1],
        GxtbKfockOutlinedWorkerOffdiagonalSourceInput {
            left_column_scale: 0.8,
            left_source: 21.0,
            right_column_scale: -0.6,
            right_source: 31.0,
            mixed_source: 132.0,
            mixed_weight: 22.0,
            quadratic_column_scale: 0.7,
            quadratic_source: 41.0,
            diagonal_source: 1203.0,
            curvature_scale: -0.37,
        },
        "off-diagonal current matrix windows must feed mixed iStack_d0/var_4a8 operands",
    );

    let row_err = gxtb_kfock_worker_current_cache_from_matrices(
        GxtbKfockOutlinedWorkerCurrentSourceMatrixInput {
            current_density_source: current_density_source.view(),
            current_exchange_source: current_exchange_source.view(),
            current_density_overlap_source: current_density_overlap_source.view(),
            row_offset_index: 3,
            outer_source_index: 2,
            source_count: 2,
            curvature_scale: -0.37,
        },
    )
    .unwrap_err();
    assert!(
        row_err.to_string().contains("-0x930") && row_err.to_string().contains("row window"),
        "row-window errors should name the recovered current var_4a8 slot: {row_err}",
    );

    let outer_err = gxtb_kfock_worker_current_cache_from_matrices(
        GxtbKfockOutlinedWorkerCurrentSourceMatrixInput {
            current_density_source: current_density_source.view(),
            current_exchange_source: current_exchange_source.view(),
            current_density_overlap_source: current_density_overlap_source.view(),
            row_offset_index: 1,
            outer_source_index: 4,
            source_count: 1,
            curvature_scale: -0.37,
        },
    )
    .unwrap_err();
    assert!(
        outer_err.to_string().contains("outer-source"),
        "outer-source errors should identify recovered current source selection: {outer_err}",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_worker_view_slots_from_matrices_match_explicit_caches() {
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 2,
        mirror_cursor_start: 4,
    };
    let stage = GxtbKfockPreWorkerStage {
        source_stage: GxtbKfockSourceStage {
            source_column_count: 2,
            one_based_column: 1,
            density_overlap_workspace: Array2::zeros((2, 2)),
            density_overlap_product: Array2::zeros((2, 2)),
            onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
                density_column_source: array![10.0, 11.0, 12.0, 13.0],
                density_overlap_diagonal_source: array![20.0, 21.0, 22.0, 23.0],
                product_row_sum_source: array![30.0, 31.0, 32.0, 33.0],
            },
            onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
                onsite_fx_density_column: array![0.0, 0.0],
                onsite_fx_density_overlap_diagonal: array![0.0, 0.0],
                onsite_fx_product_row_sum: array![0.0, 0.0],
            },
        },
        zero_dgemm_workspace_after_line2524: Array2::zeros((2, 2)),
    };
    let current_density_source =
        Array2::from_shape_fn((4, 4), |(row, col)| 10.0 * row as Real + col as Real);
    let current_exchange_source = Array2::from_shape_fn((4, 4), |(row, col)| {
        100.0 + 10.0 * row as Real + col as Real
    });
    let current_density_overlap_source = Array2::from_shape_fn((4, 4), |(row, col)| {
        1000.0 + 100.0 * row as Real + col as Real
    });

    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.5,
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
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::OffDiagonal {
            row_offset_index: 0,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.2,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 1,
                primary_register_index: 0,
                mirror_weight_index: 0,
            },
            main_accumulator: 0.1,
            main_weight: 0.75,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::OffDiagonal {
            row_offset_index: 1,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.3,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 2,
                primary_register_index: 1,
                mirror_weight_index: 1,
            },
            main_accumulator: -0.2,
            main_weight: 0.25,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 1,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.8,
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
    ];

    let actual_slots = gxtb_kfock_worker_slots_from_matrices(
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        &slot_inputs,
    )
    .unwrap();

    let fan_same00 = gxtb_kfock_worker_fanin_cache_from_pre_stage(&stage, 0, 0, 1).unwrap();
    let current_same00 = gxtb_kfock_worker_current_cache_from_matrices(
        GxtbKfockOutlinedWorkerCurrentSourceMatrixInput {
            current_density_source: current_density_source.view(),
            current_exchange_source: current_exchange_source.view(),
            current_density_overlap_source: current_density_overlap_source.view(),
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.5,
        },
    )
    .unwrap();
    let fan_off01 = gxtb_kfock_worker_fanin_cache_from_pre_stage(&stage, 0, 1, 1).unwrap();
    let current_off01 = gxtb_kfock_worker_current_cache_from_matrices(
        GxtbKfockOutlinedWorkerCurrentSourceMatrixInput {
            current_density_source: current_density_source.view(),
            current_exchange_source: current_exchange_source.view(),
            current_density_overlap_source: current_density_overlap_source.view(),
            row_offset_index: 0,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.2,
        },
    )
    .unwrap();
    let fan_off10 = gxtb_kfock_worker_fanin_cache_from_pre_stage(&stage, 1, 0, 1).unwrap();
    let current_off10 = gxtb_kfock_worker_current_cache_from_matrices(
        GxtbKfockOutlinedWorkerCurrentSourceMatrixInput {
            current_density_source: current_density_source.view(),
            current_exchange_source: current_exchange_source.view(),
            current_density_overlap_source: current_density_overlap_source.view(),
            row_offset_index: 1,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.3,
        },
    )
    .unwrap();
    let fan_same11 = gxtb_kfock_worker_fanin_cache_from_pre_stage(&stage, 1, 1, 1).unwrap();
    let current_same11 = gxtb_kfock_worker_current_cache_from_matrices(
        GxtbKfockOutlinedWorkerCurrentSourceMatrixInput {
            current_density_source: current_density_source.view(),
            current_exchange_source: current_exchange_source.view(),
            current_density_overlap_source: current_density_overlap_source.view(),
            row_offset_index: 1,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.8,
        },
    )
    .unwrap();
    let explicit_cache_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::SameIndex {
            fan_in: fan_same00,
            current: current_same00,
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
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::OffDiagonal {
            fan_in: fan_off01,
            current: current_off01,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 1,
                primary_register_index: 0,
                mirror_weight_index: 0,
            },
            main_accumulator: 0.1,
            main_weight: 0.75,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::OffDiagonal {
            fan_in: fan_off10,
            current: current_off10,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 2,
                primary_register_index: 1,
                mirror_weight_index: 1,
            },
            main_accumulator: -0.2,
            main_weight: 0.25,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::SameIndex {
            fan_in: fan_same11,
            current: current_same11,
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
    ];
    let expected_slots =
        gxtb_kfock_worker_slots_from_caches(loop_input, &explicit_cache_inputs).unwrap();

    let primary_weight = array![-0.4, -0.2, 0.3, 0.6];
    let diagonal_secondary_weight = array![99.0, 0.75, -0.5];
    let mirror_weight = array![99.0, 1.5, -0.8];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: primary_weight.view(),
        diagonal_secondary_weight: diagonal_secondary_weight.view(),
        mirror_weight: mirror_weight.view(),
    };
    let mut actual_primary = array![10.0, 1.25, -4.0, 0.5, -0.5, 2.5, 4.0, -3.0, 8.0];
    let mut actual_mirror = actual_primary.clone();
    let actual_results = gxtb_get_kfock_outlined_worker_apply_source_view_slots(
        actual_primary.view_mut(),
        actual_mirror.view_mut(),
        loop_input,
        tail_weight_views.clone(),
        &actual_slots,
    )
    .unwrap();
    let mut expected_primary = array![10.0, 1.25, -4.0, 0.5, -0.5, 2.5, 4.0, -3.0, 8.0];
    let mut expected_mirror = expected_primary.clone();
    let expected_results = gxtb_get_kfock_outlined_worker_apply_source_view_slots(
        expected_primary.view_mut(),
        expected_mirror.view_mut(),
        loop_input,
        tail_weight_views,
        &expected_slots,
    )
    .unwrap();

    assert_eq!(actual_results, expected_results);
    assert_eq!(actual_primary, expected_primary);
    assert_eq!(actual_mirror, expected_mirror);

    let mismatched = [
        slot_inputs[1],
        slot_inputs[0],
        slot_inputs[2],
        slot_inputs[3],
    ];
    let err = gxtb_kfock_worker_slots_from_matrices(
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        &mismatched,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("branch"),
        "matrix-backed source-slot composer should reject recovered branch-order mismatches: {err}",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_line2541_work_fock_rewrite_from_matrices_matches_slots() {
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 2,
        mirror_cursor_start: 4,
    };
    let stage = GxtbKfockPreWorkerStage {
        source_stage: GxtbKfockSourceStage {
            source_column_count: 2,
            one_based_column: 1,
            density_overlap_workspace: Array2::zeros((2, 2)),
            density_overlap_product: Array2::zeros((2, 2)),
            onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
                density_column_source: array![10.0, 11.0, 12.0, 13.0],
                density_overlap_diagonal_source: array![20.0, 21.0, 22.0, 23.0],
                product_row_sum_source: array![30.0, 31.0, 32.0, 33.0],
            },
            onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
                onsite_fx_density_column: array![0.0, 0.0],
                onsite_fx_density_overlap_diagonal: array![0.0, 0.0],
                onsite_fx_product_row_sum: array![0.0, 0.0],
            },
        },
        zero_dgemm_workspace_after_line2524: Array2::zeros((2, 2)),
    };
    let current_density_source =
        Array2::from_shape_fn((4, 4), |(row, col)| 10.0 * row as Real + col as Real);
    let current_exchange_source = Array2::from_shape_fn((4, 4), |(row, col)| {
        100.0 + 10.0 * row as Real + col as Real
    });
    let current_density_overlap_source = Array2::from_shape_fn((4, 4), |(row, col)| {
        1000.0 + 100.0 * row as Real + col as Real
    });
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.5,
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
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::OffDiagonal {
            row_offset_index: 0,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.2,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 1,
                primary_register_index: 0,
                mirror_weight_index: 0,
            },
            main_accumulator: 0.1,
            main_weight: 0.75,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::OffDiagonal {
            row_offset_index: 1,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.3,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 2,
                primary_register_index: 1,
                mirror_weight_index: 1,
            },
            main_accumulator: -0.2,
            main_weight: 0.25,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 1,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.8,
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
    ];
    let working_ao_fock_before = array![[10.0, 1.25, -4.0], [0.5, -0.5, 2.5], [4.0, -3.0, 8.0]];
    let primary_weight = array![-0.4, -0.2, 0.3, 0.6];
    let diagonal_secondary_weight = array![99.0, 0.75, -0.5];
    let mirror_weight = array![99.0, 1.5, -0.8];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: primary_weight.view(),
        diagonal_secondary_weight: diagonal_secondary_weight.view(),
        mirror_weight: mirror_weight.view(),
    };

    let slots = gxtb_kfock_worker_slots_from_matrices(
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        &slot_inputs,
    )
    .unwrap();
    let expected = gxtb_kfock_rewrite_ao_fock(
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views.clone(),
        &slots,
    )
    .unwrap();
    let actual = gxtb_kfock_rewrite_ao_fock_matrices(
        working_ao_fock_before.view(),
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
    )
    .unwrap();

    assert!(
        (expected[[0, 1]] - working_ao_fock_before[[0, 1]]).abs() > 1.0e-15,
        "matrix-backed line-2541 wrapper should rewrite the primary tail",
    );
    assert!(
        (expected[[1, 2]] - working_ao_fock_before[[1, 2]]).abs() > 1.0e-15,
        "matrix-backed line-2541 wrapper should merge off-diagonal mirror output",
    );
    for ((row, col), &expected_value) in expected.indexed_iter() {
        assert_close(
            actual[[row, col]],
            expected_value,
            1.0e-14,
            &format!("matrix-backed line-2541 var_710 rewrite ({row}, {col})"),
        );
    }

    let mismatched = [
        slot_inputs[1],
        slot_inputs[0],
        slot_inputs[2],
        slot_inputs[3],
    ];
    let err = gxtb_kfock_rewrite_ao_fock_matrices(
        working_ao_fock_before.view(),
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        GxtbKfockOutlinedWorkerTailWeightViews {
            primary_weight: primary_weight.view(),
            diagonal_secondary_weight: diagonal_secondary_weight.view(),
            mirror_weight: mirror_weight.view(),
        },
        &mismatched,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("branch"),
        "matrix-backed line-2541 wrapper should reject branch-order mismatches before rewrite: {err}",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_from_matrices_matches_slots() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let nao = basis.nao;
    let nat = structure.natoms;
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 2,
        mirror_cursor_start: 4,
    };
    let stage = GxtbKfockPreWorkerStage {
        source_stage: GxtbKfockSourceStage {
            source_column_count: 2,
            one_based_column: 1,
            density_overlap_workspace: Array2::zeros((2, 2)),
            density_overlap_product: Array2::zeros((2, 2)),
            onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
                density_column_source: array![10.0, 11.0, 12.0, 13.0],
                density_overlap_diagonal_source: array![20.0, 21.0, 22.0, 23.0],
                product_row_sum_source: array![30.0, 31.0, 32.0, 33.0],
            },
            onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
                onsite_fx_density_column: array![0.0, 0.0],
                onsite_fx_density_overlap_diagonal: array![0.0, 0.0],
                onsite_fx_product_row_sum: array![0.0, 0.0],
            },
        },
        zero_dgemm_workspace_after_line2524: Array2::zeros((2, 2)),
    };
    let current_density_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.25 + 0.013 * row as Real - 0.007 * col as Real
    });
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.35 + 0.019 * row as Real + 0.011 * col as Real
    });
    let current_density_overlap_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.8 - 0.017 * row as Real + 0.023 * col as Real
    });
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.5,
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
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::OffDiagonal {
            row_offset_index: 0,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.2,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 1,
                primary_register_index: 0,
                mirror_weight_index: 0,
            },
            main_accumulator: 0.1,
            main_weight: 0.75,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::OffDiagonal {
            row_offset_index: 1,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.3,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 2,
                primary_register_index: 1,
                mirror_weight_index: 1,
            },
            main_accumulator: -0.2,
            main_weight: 0.25,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 1,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.8,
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
    ];
    let tail_primary_weight = array![-0.4, -0.2, 0.3, 0.6];
    let tail_diagonal_secondary_weight = array![99.0, 0.75, -0.5];
    let tail_mirror_weight = array![99.0, 1.5, -0.8];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.05 + 0.009 * (row * nao + col + 1) as Real
    });
    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.23 + 0.006 * (row_shell + 3 * col_shell) as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.12 - 0.008 * (row_atom + 2 * col_atom) as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for atom_a in 0..nat {
        for local_a in 0..basis.nsh_at[atom_a] {
            for atom_b in 0..nat {
                for local_b in 0..basis.nsh_at[atom_b] {
                    fx_tensor[[local_b, local_a, atom_b, atom_a]] = 0.021 + 0.005 * local_b as Real
                        - 0.004 * local_a as Real
                        + 0.013 * atom_b as Real
                        + 0.007 * atom_a as Real;
                    ri_tensor[[local_b, local_a, atom_b, atom_a]] =
                        -0.018 + 0.006 * local_b as Real + 0.002 * local_a as Real
                            - 0.011 * atom_b as Real
                            + 0.009 * atom_a as Real;
                }
            }
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.31,
        atom_prefactor: 0.17,
        onsite_fx_prefactor: -0.43,
        onsite_ri_prefactor: 0.29,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_initial = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_initial.push(0.2 + 0.017 * (row + 7 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 1,
        outer_lower_bound: 1,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let symmetric_source_matrix = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.07 + 0.015 * (row + 3 * col) as Real
        } else {
            0.07 + 0.015 * (col + 3 * row) as Real
        }
    });
    let onsite_fx_density_column = Array1::from_shape_fn(nao, |index| -0.11 + 0.02 * index as Real);
    let onsite_fx_density_overlap_diagonal =
        Array1::from_shape_fn(nao, |index| 0.06 - 0.03 * index as Real);
    let onsite_fx_product_row_sum = Array1::from_shape_fn(nao, |index| 0.8 + 0.1 * index as Real);
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -1.25);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 1.75);
    let scatter_target = Array1::from_shape_fn(nao + 4, |index| -4.0 + index as Real);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();

    let explicit_slots = gxtb_kfock_worker_slots_from_matrices(
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        &slot_inputs,
    )
    .unwrap();
    let expected = gxtb_kfock_fold3(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views.clone(),
        &explicit_slots,
        &scales,
        exchange_source_initial.clone(),
        cluster2_descriptor,
        current_density_source.view(),
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_matrices(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_initial,
        cluster2_descriptor,
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();

    assert_ne!(
        expected.working_ao_fock_after_line2541_worker, working_ao_fock_before,
        "matrix-backed three-cluster fold fixture must exercise line-2541 input rewriting"
    );
    assert_eq!(actual, expected);

    let mismatched = [
        slot_inputs[1],
        slot_inputs[0],
        slot_inputs[2],
        slot_inputs[3],
    ];
    let err = gxtb_kfock_fold3_matrices(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        GxtbKfockOutlinedWorkerTailWeightViews {
            primary_weight: tail_primary_weight.view(),
            diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
            mirror_weight: tail_mirror_weight.view(),
        },
        &mismatched,
        &scales,
        Vec::new(),
        cluster2_descriptor,
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("branch"),
        "matrix-backed three-cluster fold should reject line-2541 branch mismatches before cluster writes: {err}",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_from_caches_matches_slots() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 2,
        mirror_cursor_start: 4,
    };

    let same_primary_source = array![1.4];
    let same_primary_weight = array![99.0, -0.25];
    let same_left_source = array![-1.5];
    let same_right_source = array![2.25];
    let same_quadratic_source = array![-0.4];
    let same_diagonal_source = array![99.0, 1.2];
    let same_secondary_source = array![99.0, -0.9];
    let fan_same = GxtbKfockOutlinedWorkerFanInSourceViewCache {
        row_offset_index: 0,
        outer_source_index: 0,
        source_count: 1,
        left_product_row_sum_source: same_left_source.view(),
        right_density_column_source: same_right_source.view(),
        quadratic_density_overlap_diagonal_source: same_quadratic_source.view(),
        left_density_column_scale: 0.8,
        right_product_row_sum_scale: -0.6,
        quadratic_density_overlap_diagonal_scale: 0.7,
    };
    let current_same = GxtbKfockOutlinedWorkerCurrentSourceViewCache {
        source_count: 1,
        primary_density_source: same_primary_source.view(),
        primary_exchange_weight: same_primary_weight.view(),
        mixed_exchange_source: same_diagonal_source.view(),
        mixed_density_weight: same_primary_source.view(),
        diagonal_density_overlap_source: same_diagonal_source.view(),
        secondary_density_overlap_source: same_secondary_source.view(),
        curvature_scale: 0.5,
    };

    let off_left_source = array![0.75];
    let off_right_source = array![-2.0];
    let off_mixed_source = array![99.0, 1.25];
    let off_mixed_weight = array![-0.8];
    let off_quadratic_source = array![-0.5];
    let off_diagonal_source = array![99.0, 1.75];
    let fan_off = GxtbKfockOutlinedWorkerFanInSourceViewCache {
        row_offset_index: 0,
        outer_source_index: 0,
        source_count: 1,
        left_product_row_sum_source: off_left_source.view(),
        right_density_column_source: off_right_source.view(),
        quadratic_density_overlap_diagonal_source: off_quadratic_source.view(),
        left_density_column_scale: -1.1,
        right_product_row_sum_scale: 0.3,
        quadratic_density_overlap_diagonal_scale: 0.6,
    };
    let current_off = GxtbKfockOutlinedWorkerCurrentSourceViewCache {
        source_count: 1,
        primary_density_source: same_primary_source.view(),
        primary_exchange_weight: same_primary_weight.view(),
        mixed_exchange_source: off_mixed_source.view(),
        mixed_density_weight: off_mixed_weight.view(),
        diagonal_density_overlap_source: off_diagonal_source.view(),
        secondary_density_overlap_source: same_secondary_source.view(),
        curvature_scale: -0.2,
    };

    let cache_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::SameIndex {
            fan_in: fan_same.clone(),
            current: current_same.clone(),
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
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::OffDiagonal {
            fan_in: fan_off.clone(),
            current: current_off.clone(),
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 1,
                primary_register_index: 0,
                mirror_weight_index: 0,
            },
            main_accumulator: 0.1,
            main_weight: 0.75,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::OffDiagonal {
            fan_in: fan_off.clone(),
            current: current_off.clone(),
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 2,
                primary_register_index: 1,
                mirror_weight_index: 1,
            },
            main_accumulator: -0.2,
            main_weight: 0.25,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::SameIndex {
            fan_in: fan_same.clone(),
            current: current_same.clone(),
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
    ];
    let primary_weight = array![-0.4, -0.2, 0.3, 0.6];
    let diagonal_secondary_weight = array![99.0, 0.75, -0.5];
    let mirror_weight = array![99.0, 1.5, -0.8];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: primary_weight.view(),
        diagonal_secondary_weight: diagonal_secondary_weight.view(),
        mirror_weight: mirror_weight.view(),
    };

    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.12 + 0.011 * (row + 5 * col) as Real
    });
    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.27 + 0.02 * row_shell as Real - 0.01 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.18 + 0.01 * (row_atom + col_atom) as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                0.04 + 0.01 * local_b as Real - 0.005 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                -0.03 + 0.008 * local_b as Real + 0.006 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.27,
        atom_prefactor: 0.19,
        onsite_fx_prefactor: -0.33,
        onsite_ri_prefactor: 0.21,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_initial = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_initial.push(-0.1 + 0.012 * (row + 5 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 2,
        outer_lower_bound: 2,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let cluster3_current_density_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.2 + 0.04 * row as Real + 0.01 * col as Real
    });
    let symmetric_source_matrix = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.09 + 0.02 * row as Real + 0.01 * col as Real
        } else {
            0.09 + 0.02 * col as Real + 0.01 * row as Real
        }
    });
    let onsite_fx_density_column = Array1::from_shape_fn(nao, |index| 0.05 + 0.01 * index as Real);
    let onsite_fx_density_overlap_diagonal =
        Array1::from_shape_fn(nao, |index| -0.06 + 0.02 * index as Real);
    let onsite_fx_product_row_sum = Array1::from_shape_fn(nao, |index| 0.7 + 0.03 * index as Real);
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.75);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 0.95);
    let scatter_target = Array1::from_shape_fn(nao + 2, |index| 2.0 + index as Real);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();

    let explicit_slots = gxtb_kfock_worker_slots_from_caches(loop_input, &cache_inputs).unwrap();
    let expected = gxtb_kfock_fold3(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views.clone(),
        &explicit_slots,
        &scales,
        exchange_source_initial.clone(),
        cluster2_descriptor,
        cluster3_current_density_source.view(),
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_caches(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views,
        &cache_inputs,
        &scales,
        exchange_source_initial,
        cluster2_descriptor,
        cluster3_current_density_source.view(),
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap();

    assert_ne!(
        expected.working_ao_fock_after_line2541_worker, working_ao_fock_before,
        "cache-backed three-cluster fold fixture must exercise line-2541 input rewriting"
    );
    assert_eq!(actual, expected);

    let mismatched = [
        cache_inputs[1].clone(),
        cache_inputs[0].clone(),
        cache_inputs[2].clone(),
        cache_inputs[3].clone(),
    ];
    let err = gxtb_kfock_fold3_caches(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        GxtbKfockOutlinedWorkerTailWeightViews {
            primary_weight: primary_weight.view(),
            diagonal_secondary_weight: diagonal_secondary_weight.view(),
            mirror_weight: mirror_weight.view(),
        },
        &mismatched,
        &scales,
        Vec::new(),
        cluster2_descriptor,
        cluster3_current_density_source.view(),
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("branch"),
        "cache-backed three-cluster fold should reject line-2541 branch mismatches before cluster writes: {err}",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_post_from_matrices_matches_slots() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 2,
        mirror_cursor_start: 4,
    };
    let stage = GxtbKfockPreWorkerStage {
        source_stage: GxtbKfockSourceStage {
            source_column_count: 2,
            one_based_column: 1,
            density_overlap_workspace: Array2::zeros((2, 2)),
            density_overlap_product: Array2::zeros((2, 2)),
            onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
                density_column_source: array![0.8, 0.9, 1.0, 1.1],
                density_overlap_diagonal_source: array![1.2, 1.3, 1.4, 1.5],
                product_row_sum_source: array![1.6, 1.7, 1.8, 1.9],
            },
            onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
                onsite_fx_density_column: array![0.0, 0.0],
                onsite_fx_density_overlap_diagonal: array![0.0, 0.0],
                onsite_fx_product_row_sum: array![0.0, 0.0],
            },
        },
        zero_dgemm_workspace_after_line2524: Array2::zeros((2, 2)),
    };
    let current_density_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.2 + 0.04 * row as Real + 0.01 * col as Real
    });
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.3 - 0.02 * row as Real + 0.03 * col as Real
    });
    let current_density_overlap_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.7 + 0.05 * row as Real - 0.015 * col as Real
    });
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.12,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: 0.04,
            secondary_accumulator: -0.03,
            main_weight: 0.6,
            secondary_weight: -0.5,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::OffDiagonal {
            row_offset_index: 0,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.08,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 1,
                primary_register_index: 0,
                mirror_weight_index: 0,
            },
            main_accumulator: -0.02,
            main_weight: 0.7,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::OffDiagonal {
            row_offset_index: 1,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.16,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 2,
                primary_register_index: 1,
                mirror_weight_index: 1,
            },
            main_accumulator: 0.03,
            main_weight: -0.4,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 1,
            outer_source_index: 1,
            source_count: 1,
            curvature_scale: -0.22,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 3,
                primary_register_index: 1,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: -0.01,
            secondary_accumulator: 0.06,
            main_weight: 0.35,
            secondary_weight: 0.45,
        },
    ];
    let tail_primary_weight = array![0.25, -0.15, 0.45, -0.35];
    let tail_diagonal_secondary_weight = array![99.0, 0.55, -0.65];
    let tail_mirror_weight = array![99.0, -0.75, 0.85];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.15 + 0.01 * (row * nao + col) as Real
    });
    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.31 + 0.02 * row_shell as Real - 0.01 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.18 + 0.01 * (row_atom + col_atom) as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                0.04 + 0.01 * local_b as Real - 0.005 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                -0.03 + 0.008 * local_b as Real + 0.006 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.27,
        atom_prefactor: 0.19,
        onsite_fx_prefactor: -0.33,
        onsite_ri_prefactor: 0.21,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_initial = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_initial.push(-0.1 + 0.012 * (row + 5 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 2,
        outer_lower_bound: 2,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let symmetric_source_matrix = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.09 + 0.02 * row as Real + 0.01 * col as Real
        } else {
            0.09 + 0.02 * col as Real + 0.01 * row as Real
        }
    });
    let onsite_fx_density_column = Array1::from_shape_fn(nao, |index| 0.05 + 0.01 * index as Real);
    let onsite_fx_density_overlap_diagonal =
        Array1::from_shape_fn(nao, |index| -0.06 + 0.02 * index as Real);
    let onsite_fx_product_row_sum = Array1::from_shape_fn(nao, |index| 0.7 + 0.03 * index as Real);
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.75);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 0.95);
    let scatter_target = Array1::from_shape_fn(nao + 2, |index| 2.0 + index as Real);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();
    let post_worker_fields = GxtbKfockPostCluster3WorkerX64DescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        fixed_dim_lower_bound: 4,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
    };
    let post_worker_fixed_index = 5;
    let post_worker_scale = -1.7;
    let mut post_worker_data = Vec::with_capacity(2 * nao * nao);
    for fixed in 0..2 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(0.4 + 0.02 * (row + 10 * col + 100 * fixed) as Real);
            }
        }
    }

    let explicit_slots = gxtb_kfock_worker_slots_from_matrices(
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        &slot_inputs,
    )
    .unwrap();
    let expected = gxtb_kfock_fold3_post(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views.clone(),
        &explicit_slots,
        &scales,
        exchange_source_initial.clone(),
        cluster2_descriptor,
        current_density_source.view(),
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_post_matrices(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_initial,
        cluster2_descriptor,
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_ne!(
        expected.post_cluster3_worker_data_after_update, post_worker_data,
        "matrix-backed post-worker fold fixture must exercise fcn.0801667b selected-slice update",
    );
    assert_eq!(actual, expected);

    let mismatched = [
        slot_inputs[1],
        slot_inputs[0],
        slot_inputs[2],
        slot_inputs[3],
    ];
    let err = gxtb_kfock_fold3_post_matrices(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        GxtbKfockOutlinedWorkerTailWeightViews {
            primary_weight: tail_primary_weight.view(),
            diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
            mirror_weight: tail_mirror_weight.view(),
        },
        &mismatched,
        &scales,
        Vec::new(),
        cluster2_descriptor,
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data,
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("branch"),
        "matrix-backed post-worker fold should reject line-2541 branch mismatches before selected-slice writes: {err}",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_post_from_matrices_x64_matches_slots() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 1,
        mirror_cursor_start: 0,
    };
    let stage = GxtbKfockPreWorkerStage {
        source_stage: GxtbKfockSourceStage {
            source_column_count: 1,
            one_based_column: 1,
            density_overlap_workspace: Array2::zeros((1, 1)),
            density_overlap_product: Array2::zeros((1, 1)),
            onsite_fx_inputs: GxtbKfockOnsiteFxInputVectors {
                density_column_source: array![0.8],
                density_overlap_diagonal_source: array![1.2],
                product_row_sum_source: array![1.6],
            },
            onsite_fx_vectors: GxtbKfockOnsiteFxSourceVectors {
                onsite_fx_density_column: array![0.0],
                onsite_fx_density_overlap_diagonal: array![0.0],
                onsite_fx_product_row_sum: array![0.0],
            },
        },
        zero_dgemm_workspace_after_line2524: Array2::zeros((1, 1)),
    };
    let current_density_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.2 + 0.04 * row as Real + 0.01 * col as Real
    });
    let current_exchange_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.3 - 0.02 * row as Real + 0.03 * col as Real
    });
    let current_density_overlap_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.7 + 0.05 * row as Real - 0.015 * col as Real
    });
    let slot_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotMatrixInput::SameIndex {
            row_offset_index: 0,
            outer_source_index: 0,
            source_count: 1,
            curvature_scale: 0.12,
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 0,
                primary_register_index: 0,
                mirror_weight_index: usize::MAX,
            },
            main_accumulator: 0.04,
            secondary_accumulator: -0.03,
            main_weight: 0.6,
            secondary_weight: -0.5,
        },
    ];
    let tail_primary_weight = array![0.25];
    let tail_diagonal_secondary_weight = array![99.0, 0.55];
    let tail_mirror_weight = array![99.0];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: tail_primary_weight.view(),
        diagonal_secondary_weight: tail_diagonal_secondary_weight.view(),
        mirror_weight: tail_mirror_weight.view(),
    };
    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.15 + 0.01 * (row * nao + col) as Real
    });
    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.31 + 0.02 * row_shell as Real - 0.01 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.18 + 0.01 * (row_atom + col_atom) as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                0.04 + 0.01 * local_b as Real - 0.005 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                -0.03 + 0.008 * local_b as Real + 0.006 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.27,
        atom_prefactor: 0.19,
        onsite_fx_prefactor: -0.33,
        onsite_ri_prefactor: 0.21,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_initial = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_initial.push(-0.1 + 0.012 * (row + 5 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 2,
        outer_lower_bound: 2,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let symmetric_source_matrix = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.09 + 0.02 * row as Real + 0.01 * col as Real
        } else {
            0.09 + 0.02 * col as Real + 0.01 * row as Real
        }
    });
    let onsite_fx_density_column = Array1::from_shape_fn(nao, |index| 0.05 + 0.01 * index as Real);
    let onsite_fx_density_overlap_diagonal =
        Array1::from_shape_fn(nao, |index| -0.06 + 0.02 * index as Real);
    let onsite_fx_product_row_sum = Array1::from_shape_fn(nao, |index| 0.7 + 0.03 * index as Real);
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.75);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 0.95);
    let scatter_target = Array1::from_shape_fn(nao + 2, |index| 2.0 + index as Real);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();
    let post_worker_fields = GxtbKfockPostCluster3WorkerX64FullDescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        second_dim_lower_bound: 10,
        fixed_dim_lower_bound: 4,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
        diagonal_lower_bound: 5,
    };
    let post_worker_fixed_index = 7;
    let post_worker_scale = -1.7;
    let mut post_worker_data = Vec::with_capacity(4 * nao * nao);
    for fixed in 0..4 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(0.4 + 0.02 * (row + 10 * col + 100 * fixed) as Real);
            }
        }
    }

    let explicit_slots = gxtb_kfock_worker_slots_from_matrices(
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        &slot_inputs,
    )
    .unwrap();
    let expected = gxtb_kfock_fold3_post_x64(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views.clone(),
        &explicit_slots,
        &scales,
        exchange_source_initial.clone(),
        cluster2_descriptor,
        current_density_source.view(),
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_post_matrices_x64(
        &basis,
        working_ao_fock_before.view(),
        &stage,
        current_density_source.view(),
        current_exchange_source.view(),
        current_density_overlap_source.view(),
        loop_input,
        tail_weight_views,
        &slot_inputs,
        &scales,
        exchange_source_initial,
        cluster2_descriptor,
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_eq!(actual, expected);
    assert_ne!(
        actual.post_cluster3_worker_data_after_update, post_worker_data,
        "matrix full-field wrapper must exercise the shifted fcn.0801667b slice update",
    );
    assert_eq!(
        actual
            .post_cluster3_worker_descriptor
            .base_offset_adjustment,
        -40,
        "matrix full-field wrapper must preserve recovered 0x408/0x3f0 adjustment"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_line2541_work_fock_rewrite_from_caches_matches_slots() {
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 2,
        mirror_cursor_start: 4,
    };
    let working_ao_fock_before = array![[10.0, 1.25, -4.0], [0.5, -0.5, 2.5], [4.0, -3.0, 8.0]];

    let same_primary_source = array![1.4];
    let same_primary_weight = array![99.0, -0.25];
    let same_left_source = array![-1.5];
    let same_right_source = array![2.25];
    let same_quadratic_source = array![-0.4];
    let same_diagonal_source = array![99.0, 1.2];
    let same_secondary_source = array![99.0, -0.9];
    let fan_same = GxtbKfockOutlinedWorkerFanInSourceViewCache {
        row_offset_index: 0,
        outer_source_index: 0,
        source_count: 1,
        left_product_row_sum_source: same_left_source.view(),
        right_density_column_source: same_right_source.view(),
        quadratic_density_overlap_diagonal_source: same_quadratic_source.view(),
        left_density_column_scale: 0.8,
        right_product_row_sum_scale: -0.6,
        quadratic_density_overlap_diagonal_scale: 0.7,
    };
    let current_same = GxtbKfockOutlinedWorkerCurrentSourceViewCache {
        source_count: 1,
        primary_density_source: same_primary_source.view(),
        primary_exchange_weight: same_primary_weight.view(),
        mixed_exchange_source: same_diagonal_source.view(),
        mixed_density_weight: same_primary_source.view(),
        diagonal_density_overlap_source: same_diagonal_source.view(),
        secondary_density_overlap_source: same_secondary_source.view(),
        curvature_scale: 0.5,
    };

    let off_left_source = array![0.75];
    let off_right_source = array![-2.0];
    let off_mixed_source = array![99.0, 1.25];
    let off_mixed_weight = array![-0.8];
    let off_quadratic_source = array![-0.5];
    let off_diagonal_source = array![99.0, 1.75];
    let fan_off = GxtbKfockOutlinedWorkerFanInSourceViewCache {
        row_offset_index: 0,
        outer_source_index: 0,
        source_count: 1,
        left_product_row_sum_source: off_left_source.view(),
        right_density_column_source: off_right_source.view(),
        quadratic_density_overlap_diagonal_source: off_quadratic_source.view(),
        left_density_column_scale: -1.1,
        right_product_row_sum_scale: 0.3,
        quadratic_density_overlap_diagonal_scale: 0.6,
    };
    let current_off = GxtbKfockOutlinedWorkerCurrentSourceViewCache {
        source_count: 1,
        primary_density_source: same_primary_source.view(),
        primary_exchange_weight: same_primary_weight.view(),
        mixed_exchange_source: off_mixed_source.view(),
        mixed_density_weight: off_mixed_weight.view(),
        diagonal_density_overlap_source: off_diagonal_source.view(),
        secondary_density_overlap_source: same_secondary_source.view(),
        curvature_scale: -0.2,
    };

    let cache_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::SameIndex {
            fan_in: fan_same.clone(),
            current: current_same.clone(),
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
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::OffDiagonal {
            fan_in: fan_off.clone(),
            current: current_off.clone(),
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 1,
                primary_register_index: 0,
                mirror_weight_index: 0,
            },
            main_accumulator: 0.1,
            main_weight: 0.75,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::OffDiagonal {
            fan_in: fan_off.clone(),
            current: current_off.clone(),
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 2,
                primary_register_index: 1,
                mirror_weight_index: 1,
            },
            main_accumulator: -0.2,
            main_weight: 0.25,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::SameIndex {
            fan_in: fan_same.clone(),
            current: current_same.clone(),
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
    ];
    let primary_weight = array![-0.4, -0.2, 0.3, 0.6];
    let diagonal_secondary_weight = array![99.0, 0.75, -0.5];
    let mirror_weight = array![99.0, 1.5, -0.8];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: primary_weight.view(),
        diagonal_secondary_weight: diagonal_secondary_weight.view(),
        mirror_weight: mirror_weight.view(),
    };

    let slots = gxtb_kfock_worker_slots_from_caches(loop_input, &cache_inputs).unwrap();
    let expected = gxtb_kfock_rewrite_ao_fock(
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views.clone(),
        &slots,
    )
    .unwrap();
    let actual = gxtb_kfock_rewrite_ao_fock_caches(
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views,
        &cache_inputs,
    )
    .unwrap();

    assert_eq!(actual.dim(), working_ao_fock_before.dim());
    assert!(
        (expected[[0, 1]] - working_ao_fock_before[[0, 1]]).abs() > 1.0e-15,
        "primary var_710 line-2541 slot should be rewritten",
    );
    assert!(
        (expected[[1, 2]] - working_ao_fock_before[[1, 2]]).abs() > 1.0e-15,
        "mirror var_710 line-2541 slot should be merged back",
    );
    for ((row, col), &expected_value) in expected.indexed_iter() {
        assert_close(
            actual[[row, col]],
            expected_value,
            1.0e-14,
            &format!("cache-backed line-2541 var_710 rewrite ({row}, {col})"),
        );
    }

    let mismatched = [
        cache_inputs[1].clone(),
        cache_inputs[0].clone(),
        cache_inputs[2].clone(),
        cache_inputs[3].clone(),
    ];
    let err = gxtb_kfock_rewrite_ao_fock_caches(
        working_ao_fock_before.view(),
        loop_input,
        GxtbKfockOutlinedWorkerTailWeightViews {
            primary_weight: primary_weight.view(),
            diagonal_secondary_weight: diagonal_secondary_weight.view(),
            mirror_weight: mirror_weight.view(),
        },
        &mismatched,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("branch"),
        "cache-backed line-2541 wrapper should reject branch-order mismatches before rewrite: {err}",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_post_from_caches_matches_slots() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 2,
        mirror_cursor_start: 4,
    };

    let same_primary_source = array![1.4];
    let same_primary_weight = array![99.0, -0.25];
    let same_left_source = array![-1.5];
    let same_right_source = array![2.25];
    let same_quadratic_source = array![-0.4];
    let same_diagonal_source = array![99.0, 1.2];
    let same_secondary_source = array![99.0, -0.9];
    let fan_same = GxtbKfockOutlinedWorkerFanInSourceViewCache {
        row_offset_index: 0,
        outer_source_index: 0,
        source_count: 1,
        left_product_row_sum_source: same_left_source.view(),
        right_density_column_source: same_right_source.view(),
        quadratic_density_overlap_diagonal_source: same_quadratic_source.view(),
        left_density_column_scale: 0.8,
        right_product_row_sum_scale: -0.6,
        quadratic_density_overlap_diagonal_scale: 0.7,
    };
    let current_same = GxtbKfockOutlinedWorkerCurrentSourceViewCache {
        source_count: 1,
        primary_density_source: same_primary_source.view(),
        primary_exchange_weight: same_primary_weight.view(),
        mixed_exchange_source: same_diagonal_source.view(),
        mixed_density_weight: same_primary_source.view(),
        diagonal_density_overlap_source: same_diagonal_source.view(),
        secondary_density_overlap_source: same_secondary_source.view(),
        curvature_scale: 0.5,
    };

    let off_left_source = array![0.75];
    let off_right_source = array![-2.0];
    let off_mixed_source = array![99.0, 1.25];
    let off_mixed_weight = array![-0.8];
    let off_quadratic_source = array![-0.5];
    let off_diagonal_source = array![99.0, 1.75];
    let fan_off = GxtbKfockOutlinedWorkerFanInSourceViewCache {
        row_offset_index: 0,
        outer_source_index: 0,
        source_count: 1,
        left_product_row_sum_source: off_left_source.view(),
        right_density_column_source: off_right_source.view(),
        quadratic_density_overlap_diagonal_source: off_quadratic_source.view(),
        left_density_column_scale: -1.1,
        right_product_row_sum_scale: 0.3,
        quadratic_density_overlap_diagonal_scale: 0.6,
    };
    let current_off = GxtbKfockOutlinedWorkerCurrentSourceViewCache {
        source_count: 1,
        primary_density_source: same_primary_source.view(),
        primary_exchange_weight: same_primary_weight.view(),
        mixed_exchange_source: off_mixed_source.view(),
        mixed_density_weight: off_mixed_weight.view(),
        diagonal_density_overlap_source: off_diagonal_source.view(),
        secondary_density_overlap_source: same_secondary_source.view(),
        curvature_scale: -0.2,
    };

    let cache_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::SameIndex {
            fan_in: fan_same.clone(),
            current: current_same.clone(),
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
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::OffDiagonal {
            fan_in: fan_off.clone(),
            current: current_off.clone(),
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 1,
                primary_register_index: 0,
                mirror_weight_index: 0,
            },
            main_accumulator: 0.1,
            main_weight: 0.75,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::OffDiagonal {
            fan_in: fan_off.clone(),
            current: current_off.clone(),
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 2,
                primary_register_index: 1,
                mirror_weight_index: 1,
            },
            main_accumulator: -0.2,
            main_weight: 0.25,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::SameIndex {
            fan_in: fan_same.clone(),
            current: current_same.clone(),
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
    ];
    let primary_weight = array![-0.4, -0.2, 0.3, 0.6];
    let diagonal_secondary_weight = array![99.0, 0.75, -0.5];
    let mirror_weight = array![99.0, 1.5, -0.8];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: primary_weight.view(),
        diagonal_secondary_weight: diagonal_secondary_weight.view(),
        mirror_weight: mirror_weight.view(),
    };

    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.12 + 0.011 * (row + 5 * col) as Real
    });
    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.27 + 0.02 * row_shell as Real - 0.01 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.18 + 0.01 * (row_atom + col_atom) as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                0.04 + 0.01 * local_b as Real - 0.005 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                -0.03 + 0.008 * local_b as Real + 0.006 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.27,
        atom_prefactor: 0.19,
        onsite_fx_prefactor: -0.33,
        onsite_ri_prefactor: 0.21,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_initial = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_initial.push(-0.1 + 0.012 * (row + 5 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 2,
        outer_lower_bound: 2,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let cluster3_current_density_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.2 + 0.04 * row as Real + 0.01 * col as Real
    });
    let symmetric_source_matrix = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.09 + 0.02 * row as Real + 0.01 * col as Real
        } else {
            0.09 + 0.02 * col as Real + 0.01 * row as Real
        }
    });
    let onsite_fx_density_column = Array1::from_shape_fn(nao, |index| 0.05 + 0.01 * index as Real);
    let onsite_fx_density_overlap_diagonal =
        Array1::from_shape_fn(nao, |index| -0.06 + 0.02 * index as Real);
    let onsite_fx_product_row_sum = Array1::from_shape_fn(nao, |index| 0.7 + 0.03 * index as Real);
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.75);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 0.95);
    let scatter_target = Array1::from_shape_fn(nao + 2, |index| 2.0 + index as Real);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();
    let post_worker_fields = GxtbKfockPostCluster3WorkerX64DescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        fixed_dim_lower_bound: 4,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
    };
    let post_worker_fixed_index = 5;
    let post_worker_scale = -1.7;
    let mut post_worker_data = Vec::with_capacity(2 * nao * nao);
    for fixed in 0..2 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(0.4 + 0.02 * (row + 10 * col + 100 * fixed) as Real);
            }
        }
    }

    let explicit_slots = gxtb_kfock_worker_slots_from_caches(loop_input, &cache_inputs).unwrap();
    let expected = gxtb_kfock_fold3_post(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views.clone(),
        &explicit_slots,
        &scales,
        exchange_source_initial.clone(),
        cluster2_descriptor,
        cluster3_current_density_source.view(),
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_post_caches(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views,
        &cache_inputs,
        &scales,
        exchange_source_initial,
        cluster2_descriptor,
        cluster3_current_density_source.view(),
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_ne!(
        expected.post_cluster3_worker_data_after_update, post_worker_data,
        "cache-backed post-worker fold fixture must exercise fcn.0801667b selected-slice update",
    );
    assert_eq!(actual, expected);

    let mismatched = [
        cache_inputs[1].clone(),
        cache_inputs[0].clone(),
        cache_inputs[2].clone(),
        cache_inputs[3].clone(),
    ];
    let err = gxtb_kfock_fold3_post_caches(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        GxtbKfockOutlinedWorkerTailWeightViews {
            primary_weight: primary_weight.view(),
            diagonal_secondary_weight: diagonal_secondary_weight.view(),
            mirror_weight: mirror_weight.view(),
        },
        &mismatched,
        &scales,
        Vec::new(),
        cluster2_descriptor,
        cluster3_current_density_source.view(),
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data,
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("branch"),
        "cache-backed post-worker fold should reject line-2541 branch mismatches before selected-slice writes: {err}",
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_fold3_post_from_caches_x64_matches_slots() {
    let basis = single_atom_sp_basis();
    let nao = basis.nao;
    let nat = basis.nsh_at.len();
    let loop_input = GxtbKfockOutlinedWorkerTailLoopInput {
        slot_count: 2,
        mirror_cursor_start: 4,
    };

    let same_primary_source = array![1.4];
    let same_primary_weight = array![99.0, -0.25];
    let same_left_source = array![-1.5];
    let same_right_source = array![2.25];
    let same_quadratic_source = array![-0.4];
    let same_diagonal_source = array![99.0, 1.2];
    let same_secondary_source = array![99.0, -0.9];
    let fan_same = GxtbKfockOutlinedWorkerFanInSourceViewCache {
        row_offset_index: 0,
        outer_source_index: 0,
        source_count: 1,
        left_product_row_sum_source: same_left_source.view(),
        right_density_column_source: same_right_source.view(),
        quadratic_density_overlap_diagonal_source: same_quadratic_source.view(),
        left_density_column_scale: 0.8,
        right_product_row_sum_scale: -0.6,
        quadratic_density_overlap_diagonal_scale: 0.7,
    };
    let current_same = GxtbKfockOutlinedWorkerCurrentSourceViewCache {
        source_count: 1,
        primary_density_source: same_primary_source.view(),
        primary_exchange_weight: same_primary_weight.view(),
        mixed_exchange_source: same_diagonal_source.view(),
        mixed_density_weight: same_primary_source.view(),
        diagonal_density_overlap_source: same_diagonal_source.view(),
        secondary_density_overlap_source: same_secondary_source.view(),
        curvature_scale: 0.5,
    };

    let off_left_source = array![0.75];
    let off_right_source = array![-2.0];
    let off_mixed_source = array![99.0, 1.25];
    let off_mixed_weight = array![-0.8];
    let off_quadratic_source = array![-0.5];
    let off_diagonal_source = array![99.0, 1.75];
    let fan_off = GxtbKfockOutlinedWorkerFanInSourceViewCache {
        row_offset_index: 0,
        outer_source_index: 0,
        source_count: 1,
        left_product_row_sum_source: off_left_source.view(),
        right_density_column_source: off_right_source.view(),
        quadratic_density_overlap_diagonal_source: off_quadratic_source.view(),
        left_density_column_scale: -1.1,
        right_product_row_sum_scale: 0.3,
        quadratic_density_overlap_diagonal_scale: 0.6,
    };
    let current_off = GxtbKfockOutlinedWorkerCurrentSourceViewCache {
        source_count: 1,
        primary_density_source: same_primary_source.view(),
        primary_exchange_weight: same_primary_weight.view(),
        mixed_exchange_source: off_mixed_source.view(),
        mixed_density_weight: off_mixed_weight.view(),
        diagonal_density_overlap_source: off_diagonal_source.view(),
        secondary_density_overlap_source: same_secondary_source.view(),
        curvature_scale: -0.2,
    };

    let cache_inputs = [
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::SameIndex {
            fan_in: fan_same.clone(),
            current: current_same.clone(),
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
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::OffDiagonal {
            fan_in: fan_off.clone(),
            current: current_off.clone(),
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 1,
                primary_register_index: 0,
                mirror_weight_index: 0,
            },
            main_accumulator: 0.1,
            main_weight: 0.75,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::OffDiagonal {
            fan_in: fan_off.clone(),
            current: current_off.clone(),
            tail_weight_indices: GxtbKfockOutlinedWorkerTailWeightIndexInput {
                primary_weight_cursor_index: 2,
                primary_register_index: 1,
                mirror_weight_index: 1,
            },
            main_accumulator: -0.2,
            main_weight: 0.25,
        },
        GxtbKfockOutlinedWorkerSourceViewSlotCacheInput::SameIndex {
            fan_in: fan_same.clone(),
            current: current_same.clone(),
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
    ];
    let primary_weight = array![-0.4, -0.2, 0.3, 0.6];
    let diagonal_secondary_weight = array![99.0, 0.75, -0.5];
    let mirror_weight = array![99.0, 1.5, -0.8];
    let tail_weight_views = GxtbKfockOutlinedWorkerTailWeightViews {
        primary_weight: primary_weight.view(),
        diagonal_secondary_weight: diagonal_secondary_weight.view(),
        mirror_weight: mirror_weight.view(),
    };

    let working_ao_fock_before = Array2::from_shape_fn((nao, nao), |(row, col)| {
        0.12 + 0.011 * (row + 5 * col) as Real
    });
    let shell_scale = Array2::from_shape_fn((basis.nsh, basis.nsh), |(row_shell, col_shell)| {
        0.27 + 0.02 * row_shell as Real - 0.01 * col_shell as Real
    });
    let atom_scale = Array2::from_shape_fn((nat, nat), |(row_atom, col_atom)| {
        0.18 + 0.01 * (row_atom + col_atom) as Real
    });
    let max_local_shells = basis.nsh_at.iter().copied().max().unwrap_or(1);
    let mut fx_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    let mut ri_tensor = Array4::zeros((max_local_shells, max_local_shells, nat, nat));
    for local_a in 0..basis.nsh_at[0] {
        for local_b in 0..basis.nsh_at[0] {
            fx_tensor[[local_b, local_a, 0, 0]] =
                0.04 + 0.01 * local_b as Real - 0.005 * local_a as Real;
            ri_tensor[[local_b, local_a, 0, 0]] =
                -0.03 + 0.008 * local_b as Real + 0.006 * local_a as Real;
        }
    }
    let shared_scales = GxtbKfockHadamardScaleInputs {
        shell_scale: shell_scale.view(),
        atom_scale: atom_scale.view(),
        onsite_fx_tensor: fx_tensor.view(),
        onsite_ri_tensor: ri_tensor.view(),
        shell_prefactor: -0.27,
        atom_prefactor: 0.19,
        onsite_fx_prefactor: -0.33,
        onsite_ri_prefactor: 0.21,
    };
    let scales = GxtbKfockHadamardClusterScaleSet::from_shared(&shared_scales);
    let mut exchange_source_initial = Vec::with_capacity(nao * nao);
    for col in 0..nao {
        for row in 0..nao {
            exchange_source_initial.push(-0.1 + 0.012 * (row + 5 * col) as Real);
        }
    }
    let cluster2_descriptor = GxtbKfockHadamardCluster2SourceDescriptorInput {
        outer_index: 2,
        outer_lower_bound: 2,
        outer_stride: (nao * nao) as isize,
        rows: nao,
        cols: nao,
        row_stride: 1,
        col_stride: nao as isize,
    };
    let cluster3_current_density_source = Array2::from_shape_fn((nao, nao), |(row, col)| {
        -0.2 + 0.04 * row as Real + 0.01 * col as Real
    });
    let symmetric_source_matrix = Array2::from_shape_fn((nao, nao), |(row, col)| {
        if row <= col {
            0.09 + 0.02 * row as Real + 0.01 * col as Real
        } else {
            0.09 + 0.02 * col as Real + 0.01 * row as Real
        }
    });
    let onsite_fx_density_column = Array1::from_shape_fn(nao, |index| 0.05 + 0.01 * index as Real);
    let onsite_fx_density_overlap_diagonal =
        Array1::from_shape_fn(nao, |index| -0.06 + 0.02 * index as Real);
    let onsite_fx_product_row_sum = Array1::from_shape_fn(nao, |index| 0.7 + 0.03 * index as Real);
    let dense_exchange_product_scratch = Array2::from_elem((nao, nao), -0.75);
    let half_daxpy_workspace_scratch = Array2::from_elem((nao, nao), 0.95);
    let scatter_target = Array1::from_shape_fn(nao + 2, |index| 2.0 + index as Real);
    let scatter_indices: Vec<usize> = (0..nao).map(|index| index + 1).collect();
    let post_worker_fields = GxtbKfockPostCluster3WorkerX64FullDescriptorFields {
        extent: nao,
        second_dim_stride_bytes: (nao as isize) * std::mem::size_of::<Real>() as isize,
        second_dim_lower_bound: 10,
        fixed_dim_lower_bound: 4,
        fixed_dim_stride_bytes: ((nao * nao) as isize) * std::mem::size_of::<Real>() as isize,
        diagonal_lower_bound: 5,
    };
    let post_worker_fixed_index = 7;
    let post_worker_scale = -1.7;
    let mut post_worker_data = Vec::with_capacity(4 * nao * nao);
    for fixed in 0..4 {
        for col in 0..nao {
            for row in 0..nao {
                post_worker_data.push(0.4 + 0.02 * (row + 10 * col + 100 * fixed) as Real);
            }
        }
    }

    let explicit_slots = gxtb_kfock_worker_slots_from_caches(loop_input, &cache_inputs).unwrap();
    let expected = gxtb_kfock_fold3_post_x64(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views.clone(),
        &explicit_slots,
        &scales,
        exchange_source_initial.clone(),
        cluster2_descriptor,
        cluster3_current_density_source.view(),
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();
    let actual = gxtb_kfock_fold3_post_caches_x64(
        &basis,
        working_ao_fock_before.view(),
        loop_input,
        tail_weight_views,
        &cache_inputs,
        &scales,
        exchange_source_initial,
        cluster2_descriptor,
        cluster3_current_density_source.view(),
        symmetric_source_matrix.view(),
        onsite_fx_density_column.view(),
        onsite_fx_density_overlap_diagonal.view(),
        onsite_fx_product_row_sum.view(),
        dense_exchange_product_scratch.view(),
        half_daxpy_workspace_scratch.view(),
        scatter_target.view(),
        &scatter_indices,
        post_worker_data.clone(),
        post_worker_fixed_index,
        post_worker_fields,
        post_worker_scale,
    )
    .unwrap();

    assert_eq!(actual, expected);
    assert_ne!(
        actual.post_cluster3_worker_data_after_update, post_worker_data,
        "cache full-field wrapper must exercise the shifted fcn.0801667b slice update",
    );
    assert_eq!(
        actual
            .post_cluster3_worker_descriptor
            .base_offset_adjustment,
        -40,
        "cache full-field wrapper must preserve recovered 0x408/0x3f0 adjustment"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
fn kfock_worker_store_pair_matches_released_x64_tail_formula() {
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_worker_store_tail_updates_explicit_output_slices() {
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_worker_tail_indices_apply_released_output_offsets() {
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
    let applied_same = gxtb_get_kfock_outlined_worker_store_tail_from_released_indices(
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
    let applied_offdiag = gxtb_get_kfock_outlined_worker_store_tail_from_released_indices(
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
        gxtb_get_kfock_outlined_worker_store_tail_from_released_indices(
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_worker_slot_helpers_compose_accumulators_and_tail_writeback() {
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_worker_source_slot_helpers_compose_source_terms_and_writeback() {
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
#[cfg(feature = "diagnostic-tests")]
fn kfock_worker_source_slices_accumulate_before_released_tail_writeback() {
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
    let expected_tail = gxtb_get_kfock_outlined_worker_store_tail_from_released_indices(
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
    let actual_same = gxtb_kfock_worker_store_same_source_slice(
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
    let expected_tail = gxtb_get_kfock_outlined_worker_store_tail_from_released_indices(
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
    let actual_offdiag = gxtb_kfock_worker_store_offdiag_source_slice(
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
fn exchange_source_generator_produces_zero_vsh_and_dense_kao_from_mfx_ofx_tables() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let overlap = synthetic_symmetric_matrix(basis.nao(), 1.0, 0.025);
    let density = synthetic_symmetric_matrix(basis.nao(), 0.43, -0.018);
    let contribution =
        gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();

    let sources = gxtb_exchange_source_generator_from_gxtb_tables(
        &structure,
        &basis,
        &overlap,
        &[density.clone()],
        1,
    )
    .unwrap();

    assert_eq!(
        sources.vsh_exchange.dim(),
        (basis.nsh, 1),
        "exchange source generator must expose shell-potential channel"
    );
    for (idx, &value) in sources.vsh_exchange.iter().enumerate() {
        assert_close(
            value,
            0.0,
            0.0,
            &format!("MFX/OFX table branch vsh_exchange[{idx}]"),
        );
    }

    let expected_mfx =
        mfx_fock_matrix_assembly(overlap.view(), density.view(), contribution.mfx().gamma())
            .unwrap();
    let expected_dual_density = ofx_dual_density(overlap.view(), density.view()).unwrap();
    let expected_ofx = ofx_fock_matrix_assembly(
        &basis,
        overlap.view(),
        expected_dual_density.view(),
        contribution.ofx().lambda(),
    )
    .unwrap();
    let expected_kao = &expected_mfx.fock + &expected_ofx.fock;

    assert_matrix_close(
        sources.mfx_assemblies[0].fock.view(),
        expected_mfx.fock.view(),
        1.0e-13,
        "source generator preserves SI Eq. 153 MFX K_AO source",
    );
    assert_matrix_close(
        sources.ofx_dual_density[0].view(),
        expected_dual_density.view(),
        1.0e-13,
        "source generator preserves SI Eq. 156 OFX dual-density source",
    );
    assert_matrix_close(
        sources.ofx_assemblies[0].fock.view(),
        expected_ofx.fock.view(),
        1.0e-13,
        "source generator preserves SI Eq. 159 OFX K_AO source",
    );
    assert_matrix_close(
        sources.kao_exchange[0].view(),
        expected_kao.view(),
        1.0e-13,
        "source generator dense K_AO exchange equals MFX plus OFX",
    );
    assert!(
        sources.combined_exchange[0]
            .iter()
            .all(|value| *value == 0.0),
        "MFX/OFX table source helper should not synthesize recovered get_kfock source without live shell charges",
    );
}

#[test]
fn exchange_source_application_reassembles_vsh_and_kao_boundary() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let overlap = synthetic_symmetric_matrix(basis.nao(), 1.0, 0.03);
    let density = synthetic_symmetric_matrix(basis.nao(), 0.37, 0.02);

    let mut sources = gxtb_exchange_source_generator_from_gxtb_tables(
        &structure,
        &basis,
        &overlap,
        &[density],
        1,
    )
    .unwrap();

    for ish in 0..basis.nsh {
        sources.vsh_exchange[[ish, 0]] = 0.05 * (ish as Real - 1.5);
    }

    let mut expected = sources.kao_exchange[0].clone();
    for mu in 0..basis.nao() {
        let sh_mu = basis.ao2sh[mu];
        for nu in 0..basis.nao() {
            let sh_nu = basis.ao2sh[nu];
            expected[[mu, nu]] -= 0.5
                * overlap[[mu, nu]]
                * (sources.vsh_exchange[[sh_mu, 0]] + sources.vsh_exchange[[sh_nu, 0]]);
        }
    }

    let mut fock = vec![Array2::<Real>::zeros((basis.nao(), basis.nao()))];
    gxtb_apply_exchange_sources_to_fock(&basis, &overlap, &sources, &mut fock, 1).unwrap();

    assert_matrix_close(
        fock[0].view(),
        expected.view(),
        1.0e-13,
        "exchange output boundary applies K_AO directly and vsh through -1/2*S*(v_mu+v_nu)",
    );
}

#[test]
fn mfx_ofx_dense_fock_default_constructor_uses_released_exchange_tables() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let expected_gamma =
        gxtb::exchange::mulliken::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
            .unwrap();
    let expected_lambda =
        gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis)
            .unwrap();

    let direct =
        gxtb::exchange::Fock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();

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
        0.0,
        0.0,
        "released get_kfock owner excludes the paper MFX runtime path",
    );
    assert_close(
        direct.term_weights().ofx,
        0.0,
        0.0,
        "released get_kfock owner excludes the paper OFX runtime path",
    );
    assert_close(
        direct.term_weights().combined_exchange,
        GXTB_COMBINED_EXCHANGE_SCALE_DEFAULT,
        1.0,
        "recovered get_kfock exchange follows the released-owner default in the table-backed constructor",
    );

    let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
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
fn bocorr_damping_from_tables_uses_released_constructor_defaults() {
    let structure = water_structure();

    let damping = gxtb_bocorr_damping_matrix_from_tables(&structure).unwrap();

    assert_close(damping[[0, 0]], 0.0, 0.0, "BO table damping diagonal");
    assert_close(
        damping[[1, 0]],
        -0.013_810_633_887_288_338,
        1.0e-17,
        "BO table damping O-H from x64 cscale/crad/R0/erf-scalar defaults",
    );
    assert_close(
        damping[[2, 0]],
        -0.013_810_633_887_288_338,
        1.0e-17,
        "BO table damping symmetric O-H geometry",
    );
    assert_close(
        damping[[2, 1]],
        -0.009_863_249_199_999_702,
        1.0e-18,
        "BO table damping H-H from x64 cscale/crad/R0/erf-scalar defaults",
    );
    assert_close(
        damping[[0, 1]],
        damping[[1, 0]],
        0.0,
        "BO table damping symmetric writeback",
    );
}

#[test]
fn periodic_bond_order_correction_kmatrix_uses_x64_zero_stub_not_image_kernel() {
    let structure = water_structure();
    let translations = array![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]];

    let binary_periodic = gxtb_bocorr_periodic_kmatrix(&structure).unwrap();
    assert_eq!(binary_periodic.dim(), (structure.natoms, structure.natoms));
    assert!(
        binary_periodic.iter().all(|value| *value == 0.0),
        "current x64 get_gbocorr_3d branch zeroes the BO correction descriptor"
    );

    let explicit_image =
        gxtb_bocorr_damping_matrix_periodic_images_from_tables(&structure, translations.view())
            .unwrap();
    assert!(
        explicit_image.iter().any(|value| value.abs() > 1.0e-12),
        "the explicit-image pair kernel remains a candidate helper, not the current x64 PBC BO parity path"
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
    let reference_radii = array![[0.0, 1.2, 1.3], [1.2, 0.0, 1.0], [1.3, 1.0, 0.0]];
    let pair_strength = array![[0.0, 2.0, 1.5], [2.0, 0.0, 0.9], [1.5, 0.9, 0.0]];
    let damping_widths = array![[1.0, 0.5, 0.4], [0.5, 1.0, 0.7], [0.4, 0.7, 1.0]];

    let damping = gxtb_bocorr_damping_matrix(
        positions.view(),
        reference_radii.view(),
        pair_strength.view(),
        damping_widths.view(),
        0.8,
    )
    .unwrap();

    assert_close(damping[[0, 0]], 0.0, 0.0, "BO correction diagonal");
    assert_close(
        damping[[1, 0]],
        0.650_874_005_204_417_3,
        1.0e-15,
        "BO correction 0D pair 1-0 follows explicit radius/divisor damping",
    );
    assert_close(
        damping[[2, 0]],
        1.202_892_068_135_944_5,
        1.0e-15,
        "BO correction 0D pair 2-0 with distance below radius",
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
    let reference_radii = array![[0.0, 1.2, 1.3], [1.2, 0.0, 1.0], [1.3, 1.0, 0.0]];
    let pair_strength = array![[0.4, 2.0, 1.5], [2.0, 0.6, 0.9], [1.5, 0.9, 0.8]];
    let damping_widths = array![[0.9, 0.5, 0.4], [0.5, 1.1, 0.7], [0.4, 0.7, 1.2]];
    let translations = array![[0.0, 0.0, 0.0]];

    let periodic = gxtb_bocorr_damping_matrix_periodic_images(
        positions.view(),
        translations.view(),
        reference_radii.view(),
        pair_strength.view(),
        damping_widths.view(),
        0.8,
    )
    .unwrap();
    let finite = gxtb_bocorr_damping_matrix(
        positions.view(),
        reference_radii.view(),
        pair_strength.view(),
        damping_widths.view(),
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
    let reference_radii = array![[0.0, 1.2], [1.2, 0.0]];
    let pair_strength = array![[0.4, 2.0], [2.0, 0.6]];
    let damping_widths = array![[0.9, 0.5], [0.5, 1.1]];
    let translations = array![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]];
    let kq = 0.8;
    let damp = |distance: Real, reference: Real, strength: Real, width: Real| {
        0.5 * strength * (1.0 + libm::erf(-kq * (distance - reference) / width))
    };

    let periodic = gxtb_bocorr_damping_matrix_periodic_images(
        positions.view(),
        translations.view(),
        reference_radii.view(),
        pair_strength.view(),
        damping_widths.view(),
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

#[derive(Debug, serde::Deserialize)]
struct GxtbPostThirdOnsiteRiFixture {
    scalars: GxtbPostThirdOnsiteRiScalars,
    matrices: GxtbPostThirdOnsiteRiMatrices,
    vectors: GxtbPostThirdOnsiteRiVectors,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbPostThirdOnsiteRiScalars {
    third_onsite_ri_prefactor: Real,
    pre_dsymm_daxpy_prefactor: Real,
    dsymm_alpha: Real,
    dsymm_beta: Real,
    dgemm_alpha: Real,
    dgemm_beta: Real,
    post_dgemm_daxpy_prefactor: Real,
    scatter_prefactor: Real,
    final_worker_scale: Real,
    final_symmetric_pair_prefactor: Real,
    onsite_ri_pp_tensor_coefficient: Real,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbPostThirdOnsiteRiMatrices {
    overlap: Vec<Vec<Real>>,
    density_source_cluster3: Vec<Vec<Real>>,
    cluster3_target_before_onsite_ri: Vec<Vec<Real>>,
    cluster3_target_after_onsite_ri: Vec<Vec<Real>>,
    pre_dsymm_accumulator_base: Vec<Vec<Real>>,
    pre_dsymm_accumulator_after_daxpy: Vec<Vec<Real>>,
    post_dsymm_accumulator: Vec<Vec<Real>>,
    ao_cache_entry_before_dgemm: Vec<Vec<Real>>,
    ao_cache_after_dgemm: Vec<Vec<Real>>,
    ao_cache_before_final_worker: Vec<Vec<Real>>,
    ao_fock_after_final_worker: Vec<Vec<Real>>,
}

#[derive(Debug, serde::Deserialize)]
struct GxtbPostThirdOnsiteRiVectors {
    source_setup_density_column: Vec<Real>,
    late_density_overlap_diagonal: Vec<Real>,
    late_product_row_sum: Vec<Real>,
}

fn replay_released_post_third_fixture(
    fixture: &GxtbPostThirdOnsiteRiFixture,
    cluster3_target: ndarray::ArrayView2<'_, Real>,
) -> tb::Result<tb::audit::binary::exchange::GxtbKfockPostThirdOnsiteRiSequence> {
    let overlap = matrix_from_rows(&fixture.matrices.overlap, "post-third overlap");
    let cbase = matrix_from_rows(
        &fixture.matrices.pre_dsymm_accumulator_base,
        "post-third Cbase",
    );
    let dbase = matrix_from_rows(
        &fixture.matrices.ao_cache_entry_before_dgemm,
        "post-third Dbase",
    );
    gxtb_get_kfock_replay_post_third_onsite_ri_sequence(GxtbKfockPostThirdOnsiteRiSequenceInput {
        overlap: overlap.view(),
        cluster3_target_after_onsite_ri: cluster3_target,
        pre_dsymm_accumulator_base: cbase.view(),
        ao_cache_entry_before_dgemm: dbase.view(),
        source_setup_density_column: ArrayView1::from(&fixture.vectors.source_setup_density_column),
        late_density_overlap_diagonal: ArrayView1::from(
            &fixture.vectors.late_density_overlap_diagonal,
        ),
        late_product_row_sum: ArrayView1::from(&fixture.vectors.late_product_row_sum),
        final_worker_scale: fixture.scalars.final_worker_scale,
    })
}

#[test]
fn get_gons_released_cache_fields_match_live_water_capture() {
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let shell_charges = array![
        -0.119_224_094_802_420_13,
        -0.538_534_789_824_053_6,
        0.0,
        0.0
    ];

    let fields =
        gxtb_onsite_exchange_cache_from_shell_charges(&structure, &basis, shell_charges.view())
            .unwrap();

    assert_eq!(fields.charge_scaled_lambda.dim(), (2, 2, 3));
    assert_eq!(fields.rotational_same_shell_scale.dim(), (2, 3));
    assert_eq!(fields.lambda_charge_derivative.dim(), (2, 2, 4));
    assert_eq!(fields.rotational_same_shell_charge_derivative.dim(), (2, 4));

    for (actual, expected, label) in [
        (
            fields.charge_scaled_lambda[[0, 1, 0]],
            0.029_692_426_157_670_378,
            "cache+0x1a0 O(s,p)",
        ),
        (
            fields.charge_scaled_lambda[[1, 0, 0]],
            0.029_692_426_157_670_378,
            "cache+0x1a0 O(p,s)",
        ),
        (
            fields.charge_scaled_lambda[[1, 1, 0]],
            0.007_775_434_387_249_949_5,
            "cache+0x1a0 O(p,p)",
        ),
        (
            fields.rotational_same_shell_scale[[1, 0]],
            0.001_295_905_731_208_324_8,
            "cache+0x290 O(p)",
        ),
        (
            fields.lambda_charge_derivative[[0, 1, 0]],
            -0.013_455_741_75,
            "cache+0x218 d O(s,p)/d q_s",
        ),
        (
            fields.lambda_charge_derivative[[0, 1, 1]],
            -0.006_727_870_875,
            "cache+0x218 d O(s,p)/d q_p",
        ),
        (
            fields.lambda_charge_derivative[[1, 1, 1]],
            -0.003_299_265_750_000_000_5,
            "cache+0x218 d O(p,p)/d q_p",
        ),
        (
            fields.rotational_same_shell_charge_derivative[[1, 1]],
            -0.000_549_877_625,
            "cache+0x2f0 d G_p/d q_p",
        ),
    ] {
        assert_close(actual, expected, 3.0e-16, label);
    }

    assert_close(
        fields.rotational_same_shell_scale[[0, 0]],
        0.0,
        0.0,
        "cache+0x290 keeps s-shell slot wrapper-zeroed",
    );
    assert_close(
        fields.rotational_same_shell_charge_derivative[[0, 0]],
        0.0,
        0.0,
        "cache+0x2f0 keeps s-shell slot wrapper-zeroed",
    );
}

#[test]
fn cache290_third_onsite_ri_expands_only_same_shell_blocks_and_propagates() {
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let overlap = compute_overlap(&basis, &structure, None).unwrap();
    let shell_charges = array![-0.12, -0.54, 0.01, -0.02];
    let mut density = Array2::<Real>::zeros((basis.nao, basis.nao));
    for mu in 0..basis.nao {
        for nu in 0..basis.nao {
            density[[mu, nu]] = 0.01 * ((mu + 1) * (nu + 1)) as Real;
        }
    }

    let fields =
        gxtb_onsite_exchange_cache_from_shell_charges(&structure, &basis, shell_charges.view())
            .unwrap();
    let propagated = gxtb_get_kfock_third_onsite_ri_propagation_from_cache290(
        &basis,
        overlap.view(),
        density.view(),
        fields.rotational_same_shell_scale.view(),
    )
    .unwrap();

    let mut expected_delta = Array2::<Real>::zeros((basis.nao, basis.nao));
    let g_p = fields.rotational_same_shell_scale[[1, 0]];
    for mu in 1..4 {
        for nu in 1..4 {
            expected_delta[[mu, nu]] = -2.0 * g_p * density[[mu, nu]];
        }
    }
    assert_matrix_close(
        propagated.cluster3_target_delta.view(),
        expected_delta.view(),
        2.0e-16,
        "cache+0x290 same-shell AO expansion",
    );

    let transformed = overlap.dot(&expected_delta).dot(&overlap);
    let expected_fock = -0.0625 * (&transformed + &transformed.t());
    assert_matrix_close(
        propagated.ao_fock_delta.view(),
        expected_fock.view(),
        2.0e-15,
        "cache+0x290 post-third propagation",
    );

    let direct = gxtb_get_kfock_third_onsite_ri_propagation_from_shell_charges(
        &structure,
        &basis,
        overlap.view(),
        density.view(),
        shell_charges.view(),
    )
    .unwrap();
    assert_matrix_close(
        direct.cluster3_target_delta.view(),
        propagated.cluster3_target_delta.view(),
        0.0,
        "released get_gons producer to third onsite-RI helper",
    );
    assert_matrix_close(
        direct.ao_fock_delta.view(),
        propagated.ao_fock_delta.view(),
        0.0,
        "released get_gons producer to post-third handoff",
    );
}

#[test]
fn post_third_onsite_ri_sequence_matches_released_binary_capture() {
    let fixture: GxtbPostThirdOnsiteRiFixture =
        load_json(gxtb_fixture_root("water").join("post_third_onsite_ri_x64.json"));

    for (actual, expected, label) in [
        (
            fixture.scalars.third_onsite_ri_prefactor,
            -2.0,
            "third onsite-RI prefactor",
        ),
        (
            fixture.scalars.pre_dsymm_daxpy_prefactor,
            0.25,
            "pre-DSYMM DAXPY prefactor",
        ),
        (fixture.scalars.dsymm_alpha, 0.5, "DSYMM alpha"),
        (fixture.scalars.dsymm_beta, 1.0, "DSYMM beta"),
        (fixture.scalars.dgemm_alpha, 1.0, "DGEMM alpha"),
        (fixture.scalars.dgemm_beta, 1.0, "DGEMM beta"),
        (
            fixture.scalars.post_dgemm_daxpy_prefactor,
            0.5,
            "late DAXPY prefactor",
        ),
        (
            fixture.scalars.scatter_prefactor,
            0.25,
            "diagonal scatter prefactor",
        ),
        (
            fixture.scalars.final_worker_scale,
            0.5,
            "final worker scale",
        ),
        (
            fixture.scalars.final_symmetric_pair_prefactor,
            -0.125,
            "final symmetric-pair prefactor",
        ),
    ] {
        assert_close(actual, expected, 0.0, label);
    }

    let b_before = matrix_from_rows(
        &fixture.matrices.cluster3_target_before_onsite_ri,
        "cluster-3 target before onsite-RI",
    );
    let b_after = matrix_from_rows(
        &fixture.matrices.cluster3_target_after_onsite_ri,
        "cluster-3 target after onsite-RI",
    );
    let replay = replay_released_post_third_fixture(&fixture, b_after.view()).unwrap();

    for (actual, expected_rows, label) in [
        (
            replay.pre_dsymm_accumulator_after_daxpy.view(),
            &fixture.matrices.pre_dsymm_accumulator_after_daxpy,
            "released pre-DSYMM DAXPY",
        ),
        (
            replay.post_dsymm_accumulator.view(),
            &fixture.matrices.post_dsymm_accumulator,
            "released accumulated DSYMM",
        ),
        (
            replay.ao_cache_after_dgemm.view(),
            &fixture.matrices.ao_cache_after_dgemm,
            "released accumulated DGEMM",
        ),
        (
            replay.ao_cache_before_final_worker.view(),
            &fixture.matrices.ao_cache_before_final_worker,
            "released late DAXPY and scatter",
        ),
        (
            replay.ao_fock_after_final_worker.view(),
            &fixture.matrices.ao_fock_after_final_worker,
            "released final symmetric worker",
        ),
    ] {
        let expected = matrix_from_rows(expected_rows, label);
        assert_matrix_close(actual, expected.view(), 2.0e-14, label);
    }

    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let overlap = matrix_from_rows(&fixture.matrices.overlap, "captured overlap");
    let density = matrix_from_rows(
        &fixture.matrices.density_source_cluster3,
        "captured cluster-3 density",
    );
    let mut rotational_cache = Array2::<Real>::zeros((2, 3));
    rotational_cache[[1, 0]] = fixture.scalars.onsite_ri_pp_tensor_coefficient;
    let isolated = gxtb_get_kfock_third_onsite_ri_propagation_from_cache290(
        &basis,
        overlap.view(),
        density.view(),
        rotational_cache.view(),
    )
    .unwrap();
    let observed_delta_b = &b_after - &b_before;
    assert_matrix_close(
        isolated.cluster3_target_delta.view(),
        observed_delta_b.view(),
        2.0e-15,
        "captured cache+0x290 third onsite-RI helper delta",
    );

    let replay_before = replay_released_post_third_fixture(&fixture, b_before.view()).unwrap();
    let observed_final_delta =
        &replay.ao_fock_after_final_worker - &replay_before.ao_fock_after_final_worker;
    assert_matrix_close(
        isolated.ao_fock_delta.view(),
        observed_final_delta.view(),
        2.0e-14,
        "captured cache+0x290 through post-third dense sequence",
    );
}

#[test]
fn get_kfock_spin_scale_placement_matches_released_x64_branch_and_workers() {
    #[derive(Debug, serde::Deserialize)]
    struct CapturedOutput {
        ao_fock: Vec<Real>,
        shell_potential: Vec<Real>,
    }

    #[derive(Debug, serde::Deserialize)]
    struct RestrictedCapture {
        nspin: usize,
        selected_spin_scale: Real,
        original: CapturedOutput,
        forced_unit_scale: CapturedOutput,
    }

    #[derive(Debug, serde::Deserialize)]
    struct OpenShellCapture {
        nspin: usize,
        selected_spin_scale: Real,
        original: CapturedOutput,
        forced_half_scale: CapturedOutput,
    }

    #[derive(Debug, serde::Deserialize)]
    struct Fixture {
        restricted_water: RestrictedCapture,
        open_shell_water_cation: OpenShellCapture,
    }

    let fixture: Fixture =
        load_json(gxtb_fixture_root("water").join("get_kfock_spin_scale_x64.json"));

    assert!(
        gxtb_get_kfock_spin_scale(0).is_err(),
        "a zero-slice density descriptor is invalid"
    );

    let restricted = gxtb_get_kfock_spin_scale_placement(fixture.restricted_water.nspin).unwrap();
    assert_close(
        restricted.spin_scale,
        fixture.restricted_water.selected_spin_scale,
        0.0,
        "released restricted spin scale",
    );
    assert_close(
        restricted.shell_worker_direct_scale,
        0.5,
        0.0,
        "restricted shell direct scale",
    );
    assert_close(
        restricted.shell_worker_quarter_scale,
        0.125,
        0.0,
        "restricted shell quarter scale",
    );
    assert_close(
        restricted.ao_worker_positive_quarter_scale,
        0.125,
        0.0,
        "restricted AO positive-quarter scale",
    );
    assert_close(
        restricted.ao_worker_negative_half_scale,
        -0.25,
        0.0,
        "restricted AO negative-half scale",
    );
    assert_close(
        restricted.ao_worker_negative_quarter_scale,
        -0.125,
        0.0,
        "restricted AO negative-quarter scale",
    );

    let open = gxtb_get_kfock_spin_scale_placement(fixture.open_shell_water_cation.nspin).unwrap();
    assert_close(
        open.spin_scale,
        fixture.open_shell_water_cation.selected_spin_scale,
        0.0,
        "released open-shell spin scale",
    );
    assert_close(
        open.shell_worker_direct_scale,
        1.0,
        0.0,
        "open-shell shell direct scale",
    );
    assert_close(
        open.shell_worker_quarter_scale,
        0.25,
        0.0,
        "open-shell shell quarter scale",
    );
    assert_close(
        open.ao_worker_positive_quarter_scale,
        0.25,
        0.0,
        "open-shell AO positive-quarter scale",
    );
    assert_close(
        open.ao_worker_negative_half_scale,
        -0.5,
        0.0,
        "open-shell AO negative-half scale",
    );
    assert_close(
        open.ao_worker_negative_quarter_scale,
        -0.25,
        0.0,
        "open-shell AO negative-quarter scale",
    );

    for (index, (&actual, &reference)) in fixture
        .restricted_water
        .forced_unit_scale
        .ao_fock
        .iter()
        .zip(&fixture.restricted_water.original.ao_fock)
        .enumerate()
    {
        assert_close(
            actual,
            2.0 * reference,
            2.0e-15,
            &format!("released restricted AO scale mutation {index}"),
        );
    }
    for (index, (&actual, &reference)) in fixture
        .restricted_water
        .forced_unit_scale
        .shell_potential
        .iter()
        .zip(&fixture.restricted_water.original.shell_potential)
        .enumerate()
    {
        assert_close(
            actual,
            2.0 * reference,
            2.0e-15,
            &format!("released restricted shell scale mutation {index}"),
        );
    }
    for (index, (&actual, &reference)) in fixture
        .open_shell_water_cation
        .forced_half_scale
        .ao_fock
        .iter()
        .zip(&fixture.open_shell_water_cation.original.ao_fock)
        .enumerate()
    {
        assert_close(
            actual,
            0.5 * reference,
            2.0e-15,
            &format!("released open-shell AO scale mutation {index}"),
        );
    }
    for (index, (&actual, &reference)) in fixture
        .open_shell_water_cation
        .forced_half_scale
        .shell_potential
        .iter()
        .zip(&fixture.open_shell_water_cation.original.shell_potential)
        .enumerate()
    {
        assert_close(
            actual,
            0.5 * reference,
            2.0e-15,
            &format!("released open-shell shell scale mutation {index}"),
        );
    }
}

#[test]
fn get_kfock_spin_scale_preserves_restricted_open_shell_density_representation() {
    let structure = binary_water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let overlap = compute_overlap(&basis, &structure, None).unwrap();
    let shell_charges = array![-0.12, -0.54, 0.01, -0.02];
    let fields =
        gxtb_onsite_exchange_cache_from_shell_charges(&structure, &basis, shell_charges.view())
            .unwrap();

    let mut restricted_total_density = Array2::<Real>::zeros((basis.nao, basis.nao));
    for mu in 0..basis.nao {
        for nu in 0..basis.nao {
            restricted_total_density[[mu, nu]] =
                0.01 * ((mu + 1) * (nu + 2) + (nu + 1) * (mu + 2)) as Real;
        }
    }
    let same_spin_density = 0.5 * &restricted_total_density;

    let restricted = gxtb_get_kfock_third_onsite_ri_propagation_from_cache290_for_nspin(
        &basis,
        overlap.view(),
        restricted_total_density.view(),
        fields.rotational_same_shell_scale.view(),
        1,
    )
    .unwrap();
    let open = gxtb_get_kfock_third_onsite_ri_propagation_from_cache290_for_nspin(
        &basis,
        overlap.view(),
        same_spin_density.view(),
        fields.rotational_same_shell_scale.view(),
        2,
    )
    .unwrap();

    assert_matrix_close(
        restricted.cluster3_target_delta.view(),
        (2.0 * &open.cluster3_target_delta).view(),
        2.0e-16,
        "restricted total-density helper delta versus same-spin helper delta",
    );
    assert_matrix_close(
        restricted.ao_fock_delta.view(),
        open.ao_fock_delta.view(),
        2.0e-15,
        "restricted/open-shell representation-invariant post-third Fock",
    );

    let open_same_density = gxtb_get_kfock_third_onsite_ri_propagation_from_cache290_for_nspin(
        &basis,
        overlap.view(),
        restricted_total_density.view(),
        fields.rotational_same_shell_scale.view(),
        2,
    )
    .unwrap();
    assert_matrix_close(
        open_same_density.ao_fock_delta.view(),
        (2.0 * &restricted.ao_fock_delta).view(),
        2.0e-15,
        "unit finalizer doubles the one-half finalizer for equal source density",
    );
}
