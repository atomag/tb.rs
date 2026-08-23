//! Runtime exchange primitives exposed only for recovery integration tests.
//!
//! This module is feature-gated and keeps binary-recovery contracts separate
//! from the production exchange façade.

pub use crate::xtb::gxtb::exchange::{
    GxtbMfxDenseFock, GxtbMfxOfxDenseFock, GXTB_KFOCK_HADAMARD_GATE,
};

pub use crate::xtb::gxtb::exchange::dense_fock::{
    gxtb_apply_exchange_sources_to_fock, gxtb_apply_exchange_sources_to_spin_fock,
    gxtb_exchange_source_generator_from_gxtb_tables, GxtbExchangeOwner, GxtbExchangeTermWeights,
};

pub use crate::xtb::gxtb::exchange::get_gons::{
    gxtb_get_gons_angular_normalization, gxtb_get_gons_cache290_shell_scales,
    gxtb_get_gons_completed_source_fields, gxtb_get_gons_released_cache_fields_from_shell_charges,
    gxtb_get_gons_source_products, gxtb_ofx_eq155_charge_scaled_lambda_fields,
    gxtb_ofx_eq155_get_gons_onecenter_tensor_derivative_from_charge_source_window_derivative,
    gxtb_ofx_eq155_get_gons_onecenter_tensors_from_charge_source_window,
};

pub use crate::xtb::gxtb::exchange::kernel::dense_fock::{
    gxtb_kfock_ao_cache_from_eq156_dual_density_charge_source,
    gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table,
    gxtb_kfock_charge_scaled_onecenter_tensor_from_eq156_dual_density,
    gxtb_kfock_charge_scaled_onecenter_tensor_from_shell_charges,
    gxtb_kfock_eq156_get_gons_source_window_and_onecenter_tensor,
    gxtb_kfock_invariant_product_source_from_shell_charges,
    gxtb_kfock_onsite_ri_bo_replay_sources_from_density_overlap,
    gxtb_kfock_spin_resolved_ao_cache_from_eq156_dual_density_charge_source_and_parameter_table,
    gxtb_kfock_spin_resolved_ao_cache_from_onecenter_tensor_and_parameter_table,
    GxtbKfockDenseFock,
};

pub use crate::xtb::gxtb::exchange::kernel::hadamard::{
    gxtb_atom_hadamard_add, gxtb_get_kfock_hadamard_recovered_literal_prefactors,
    gxtb_onsite_fx_onecenter_tensor_hadamard_add, gxtb_onsite_ri_hadamard_add,
    gxtb_shell_hadamard_add, GxtbKfockCluster1ScaleFields, GxtbKfockHadamardScaleInputs,
    GxtbKfockHadamardScaleViews,
};

pub use crate::xtb::gxtb::exchange::kernel::handoff::{
    gxtb_get_kfock_apply_recovered_dsymm_dgemm_segment,
    gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment,
    gxtb_get_kfock_scalar_response_replay, gxtb_get_kfock_spin_scale,
    gxtb_kfock_default_parameter_table, gxtb_kfock_eq153_eq159_source_producer_source_family,
    gxtb_kfock_general_source_producer_source_family, gxtb_kfock_parameter_table_from_ao_gamma,
    gxtb_kfock_post3_cache_update_from_late_scales_sym,
    gxtb_kfock_post3_cache_update_from_stage_sym, gxtb_kfock_post3_cache_update_sym,
    gxtb_kfock_post3_late_scales, gxtb_kfock_product_source_from_parameter_table,
    GxtbKfockPostCluster3AoCacheMutation,
};

pub use crate::xtb::gxtb::exchange::kernel::source_stage::{
    gxtb_get_kfock_hadamard_callsite_source_matrices_from_density_overlap,
    gxtb_get_kfock_onsite_fx_input_vectors_from_recovered_producers,
    gxtb_kfock_shell_sources_from_density_overlap, gxtb_kfock_stage_density_overlap_s_onecenter,
    GxtbKfockOnsiteFxInputVectors, GxtbKfockOnsiteFxSourceVectors, GxtbKfockRecoveredSourceStage,
};

pub use crate::xtb::gxtb::exchange::mulliken::{
    gxtb_bocorr_damping_matrix, gxtb_bocorr_damping_matrix_from_tables,
    gxtb_bocorr_damping_matrix_periodic_images,
    gxtb_bocorr_damping_matrix_periodic_images_from_tables,
    gxtb_bocorr_pair_radius_from_atom_parameters, gxtb_bocorr_pair_strength_from_atom_parameters,
    gxtb_bocorr_periodic_kmatrix_binary, gxtb_fock_charge_exchange_scaling_by_atom_shell,
    gxtb_fock_offdiagonal_scaling_by_atom_shell, gxtb_fock_onsite_fx_scaling_tensor_from_tables,
    gxtb_fock_onsite_ri_scaling_tensor_from_tables, gxtb_mfx_ao_gamma_from_tables,
    gxtb_mfx_ao_gamma_from_tables_periodic_images, gxtb_mfx_atom_parameters_from_tables,
    gxtb_mfx_average_exponent, gxtb_mfx_coefficient_radius, gxtb_mfx_coefficient_scale,
    gxtb_mfx_effective_pair_hardness, gxtb_mfx_reference_distances_from_tables,
    gxtb_mfx_shell_hardness, mfx_average, mfx_energy_from_fock, mfx_fock_matrix_compact,
    mfx_fock_matrix_eq153_assembly, mfx_fock_matrix_eq153_coordinate_derivative,
    mfx_fock_matrix_eq153_gamma_derivative, mfx_fock_matrix_eq153_overlap_derivative,
    mfx_screened_gamma, mfx_screened_gamma_from_effective_hardness,
    mfx_screened_gamma_radial_derivative, GxtbMfxKernelParameters,
};

pub use crate::xtb::gxtb::exchange::onsite::{
    gxtb_fock_onecenter_exchange_tensor_from_tables, gxtb_ofx_lambda_from_onecenter_table,
    gxtb_onecenter_exchange_integral, ofx_dual_density, ofx_energy_eq155_directional_derivative,
    ofx_energy_from_dual_density, ofx_fock_from_dual_density, ofx_fock_matrix_eq159_assembly,
    GxtbOfxDenseFock,
};

pub use crate::xtb::gxtb::exchange::source_field::{
    gxtb_get_kfock_apply_density_overlap_dsymm_update,
    gxtb_get_kfock_apply_line2524_zero_dgemm_update, gxtb_get_kfock_apply_recovered_daxpy_updates,
    gxtb_get_kfock_apply_recovered_quarter_scatter_add,
    gxtb_get_kfock_apply_symmetric_source_line3211_daxpy_update,
    gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_and_scatter,
    gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_update,
    gxtb_get_kfock_density_current_column_source, gxtb_get_kfock_density_overlap_diagonal_source,
    gxtb_get_kfock_density_overlap_product_factor_view,
    gxtb_get_kfock_density_overlap_product_source,
    gxtb_get_kfock_density_overlap_product_source_from_factor_descriptor,
    gxtb_get_kfock_line_3297_scatter_indices, gxtb_get_kfock_product_row_sum_source,
    gxtb_ofx_eq155_eq159_onecenter_tensor_from_direct_s_row_and_symv_samples,
    gxtb_ofx_eq156_dual_density_charge_source_window,
    gxtb_ofx_eq156_dual_density_charge_source_window_overlap_derivative,
    gxtb_ofx_eq156_eq155_complete_molecular_onecenter_tensor_from_onsite_fx_symv_sample_sets,
    gxtb_ofx_eq156_eq155_molecular_onecenter_tensor_from_onsite_fx_symv_sample_sets,
    gxtb_ofx_eq156_eq155_onecenter_tensor_from_onsite_fx_symv_samples,
    gxtb_ofx_eq156_spin_resolved_dual_density_charge_source_windows,
    gxtb_qvszp_overlap_derivative_from_effective_charge_direction, gxtb_source_field_daxpy,
    gxtb_source_field_dgemm, gxtb_source_field_dsymm, gxtb_source_field_elementwise_product,
    gxtb_source_field_onsite_fx_symv_columns, gxtb_source_field_scaled_column_daxpy,
    GxtbKfockLine3297ScatterIndexInput, GxtbKfockSourceFactorDescriptorInput,
    GxtbOfxEq156Eq155SymvAtomSampleSet, GxtbSourceFieldSymmSide, GxtbSourceFieldTranspose,
    GxtbSourceFieldTriangle,
};
