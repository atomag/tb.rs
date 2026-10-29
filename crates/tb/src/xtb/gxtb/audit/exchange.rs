//! Runtime exchange primitives exposed only for recovery integration tests.
//!
//! This module is feature-gated and keeps binary-recovery contracts separate
//! from the production exchange façade.

pub use crate::xtb::gxtb::exchange::GXTB_COMBINED_EXCHANGE_SCALE_DEFAULT;
pub use crate::xtb::gxtb::exchange::wigner_seitz::mfx as gxtb_mfx_wigner_seitz;
pub use crate::xtb::gxtb::exchange::wigner_seitz::bocorr as gxtb_bocorr_wigner_seitz;
pub use crate::xtb::gxtb::exchange::periodic::mfx_lattice_sum as gxtb_mfx_untruncated_lattice_sum;
pub use crate::xtb::gxtb::exchange::periodic::bocorr_lattice_sum as gxtb_bocorr_untruncated_lattice_sum;
pub use crate::xtb::gxtb::exchange::periodic::truncated::diagnostics::{response_bounds as gxtb_gamma_truncation_response_bounds, ResponseBounds as GxtbGammaTruncationResponseBounds};

pub use crate::xtb::gxtb::exchange::dense_fock::{
    gxtb_apply_exchange_sources_to_fock, gxtb_apply_exchange_sources_to_spin_fock,
    gxtb_exchange_source_generator_from_gxtb_tables, GxtbExchangeOwner, GxtbExchangeTermWeights,
    GxtbKfockRuntimeStatus,
};

pub use crate::xtb::gxtb::exchange::onsite_cache::{
    gxtb_onsite_exchange_angular_normalization, gxtb_onsite_exchange_cache_from_shell_charges,
    gxtb_onsite_exchange_column_fields, gxtb_onsite_exchange_normalized_fields,
    gxtb_onsite_exchange_source_products, gxtb_onsite_rotational_shell_scales,
    gxtb_onsite_source_tensor_derivative_from_charge_window_derivative,
    gxtb_onsite_source_tensors_from_charge_window,
};

pub use crate::xtb::gxtb::exchange::kernel::dense_fock::{
    gxtb_kfock_ao_cache_from_eq156_dual_density_charge_source,
    gxtb_kfock_ao_cache_from_onecenter_tensor_and_parameter_table,
    gxtb_kfock_charge_scaled_onecenter_tensor_from_dual_density,
    gxtb_kfock_charge_scaled_onecenter_tensor_from_shell_charges,
    gxtb_kfock_eq156_get_gons_source_window_and_onecenter_tensor,
    gxtb_kfock_invariant_product_source_from_shell_charges,
    gxtb_kfock_onsite_ri_bo_replay_sources_from_density_overlap,
    gxtb_kfock_spin_resolved_ao_cache_from_eq156_dual_density_charge_source_and_parameter_table,
    gxtb_kfock_spin_resolved_ao_cache_from_onecenter_tensor_and_parameter_table,
    GxtbKfockDenseFock, GxtbKfockOnecenterSource,
};

pub use crate::xtb::gxtb::exchange::kernel::hadamard::{
    gxtb_atom_hadamard_add, gxtb_kfock_hadamard_prefactors,
    gxtb_onsite_fx_onecenter_tensor_hadamard_add, gxtb_onsite_ri_hadamard_add,
    gxtb_shell_hadamard_add, GxtbKfockHadamardScaleInputs, GxtbKfockHadamardScaleViews,
    GxtbKfockLocalCorrectionScales,
};

pub use crate::xtb::gxtb::exchange::kernel::handoff::{
    gxtb_get_kfock_apply_symmetric_source_dsymm_dgemm_segment, gxtb_get_kfock_spin_scale,
    gxtb_kfock_apply_two_sided_overlap_transform, gxtb_kfock_assemble_cache_from_scale_vectors_sym,
    gxtb_kfock_assemble_cache_from_source_stage_sym, gxtb_kfock_assemble_cache_sym,
    gxtb_kfock_cache_scale_vectors, gxtb_kfock_default_parameter_table,
    gxtb_kfock_density_products, gxtb_kfock_parameter_table_from_ao_gamma,
    gxtb_kfock_product_source_from_parameter_table, gxtb_kfock_product_sources,
    gxtb_kfock_shell_charge_response, GxtbKfockCacheAssembly,
};

pub use crate::xtb::gxtb::exchange::kernel::source_stage::{
    gxtb_kfock_hadamard_sources_from_density_overlap, gxtb_kfock_onsite_fx_input_vectors,
    gxtb_kfock_shell_sources_from_density_overlap, gxtb_kfock_stage_density_overlap_s_onecenter,
    GxtbKfockOnsiteFxInputVectors, GxtbKfockOnsiteFxSourceVectors, GxtbKfockSourceStage,
};

pub use crate::xtb::gxtb::exchange::mulliken::{
    gxtb_bocorr_damping_matrix, gxtb_bocorr_damping_matrix_from_tables,
    gxtb_bocorr_damping_matrix_periodic_images,
    gxtb_bocorr_damping_matrix_periodic_images_from_tables,
    gxtb_bocorr_pair_radius_from_atom_parameters, gxtb_bocorr_pair_strength_from_atom_parameters,
    gxtb_bocorr_periodic_kmatrix, gxtb_fock_charge_exchange_scaling_by_atom_shell,
    gxtb_fock_offdiagonal_scaling_by_atom_shell, gxtb_fock_onsite_fx_scaling_tensor_from_tables,
    gxtb_fock_onsite_ri_scaling_tensor_from_tables, gxtb_mfx_ao_gamma_from_tables,
    gxtb_mfx_ao_gamma_from_tables_periodic_images, gxtb_mfx_atom_parameters_from_tables,
    gxtb_mfx_average_exponent, gxtb_mfx_coefficient_radius, gxtb_mfx_coefficient_scale,
    gxtb_mfx_effective_pair_hardness, gxtb_mfx_reference_distances_from_tables,
    gxtb_mfx_shell_hardness, mfx_average, mfx_energy_from_fock, mfx_fock_matrix_assembly,
    mfx_fock_matrix_compact, mfx_fock_matrix_coordinate_derivative,
    mfx_fock_matrix_gamma_derivative, mfx_fock_matrix_overlap_derivative, mfx_screened_gamma,
    mfx_screened_gamma_from_effective_hardness, mfx_screened_gamma_radial_derivative,
};

pub use crate::xtb::gxtb::exchange::onsite::{
    gxtb_fock_onecenter_exchange_tensor_from_tables, gxtb_ofx_lambda_from_onecenter_table,
    gxtb_onecenter_exchange_integral, ofx_dual_density, ofx_energy_directional_derivative,
    ofx_energy_from_dual_density, ofx_fock_from_dual_density, ofx_fock_matrix_assembly,
};

pub use crate::xtb::gxtb::exchange::source_field::{
    gxtb_get_kfock_apply_density_overlap_dsymm_update,
    gxtb_get_kfock_apply_line2524_zero_dgemm_update, gxtb_get_kfock_apply_released_daxpy_updates,
    gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_and_scatter,
    gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_update,
    gxtb_get_kfock_density_current_column_source, gxtb_get_kfock_density_overlap_diagonal_source,
    gxtb_get_kfock_density_overlap_product_factor_view,
    gxtb_get_kfock_density_overlap_product_source,
    gxtb_get_kfock_density_overlap_product_source_from_factor_descriptor,
    gxtb_get_kfock_line_3297_scatter_indices, gxtb_get_kfock_product_row_sum_source,
    gxtb_kfock_add_diagonal_scatter, gxtb_kfock_add_symmetric_onsite_source,
    gxtb_ofx_dual_density_charge_source_window,
    gxtb_ofx_dual_density_charge_source_window_overlap_derivative,
    gxtb_ofx_eq155_eq159_onecenter_tensor_from_direct_s_row_and_symv_samples,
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
