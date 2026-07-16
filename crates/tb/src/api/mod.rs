//! API compatibility layer for the translated `tblite` crate.
//!
//! The upstream Fortran sources expose C-style API handles.  The Rust
//! translation keeps this as a lightweight safe facade over the public Rust
//! types.  Only the pieces needed by the current Rust crate are implemented
//! here.

pub mod calculator;
pub mod container;
pub mod context;
pub mod double_dictionary;
pub mod error;
pub mod param;
pub mod result;
pub mod solvation;
pub mod structure;

pub use calculator::{
    check_calculator_context_api, get_singlepoint_api, new_gfn1_calculator_api,
    new_gfn2_calculator_api, new_ipea1_calculator_api, new_xtb_calculator_api,
    push_back_post_processing_param_api, push_back_post_processing_str_api,
    set_calculator_accuracy_api, set_calculator_max_iter_api, set_calculator_mixer_damping_api,
    set_calculator_save_integrals_api, set_calculator_temperature_api, VpCalculator,
};
pub use container::{delete_container_api, new_electric_field_api, push_back_api, VpContainer};
pub use context::{
    check_context_api, delete_context_api, get_context_error_api, new_context_api,
    set_context_color_api, set_context_logger_api, set_context_verbosity_api, VpContext,
};
pub use error::{
    check_error_api, clear_error_api, delete_error_api, get_error_api, new_error_api,
    set_error_api, VpError,
};
pub use param::{
    dump_param_api, export_gfn1_param_api, export_gfn2_param_api, export_ipea1_param_api,
    load_param_api, new_param_api, VpParam,
};
pub use result::{
    copy_result_api, delete_result_api, get_post_processing_dict_api, new_result_api, VpResult,
};
pub use solvation::{
    new_alpb_solvation_solvent_api, new_cpcm_solvation_epsilon_api, new_gb_solvation_epsilon_api,
    BORN_KERNEL_P16, BORN_KERNEL_STILL, SOLUTION_STATE_BAR1MOL, SOLUTION_STATE_G_SOLV,
    SOLUTION_STATE_REFERENCE, SOLVATION_ALPB_GFN1, SOLVATION_ALPB_GFN2, SOLVATION_GB,
    SOLVATION_GBE, SOLVATION_GBSA_GFN1, SOLVATION_GBSA_GFN2,
};
pub use structure::{
    new_structure_api, update_structure_charge_api, update_structure_geometry_api,
    update_structure_uhf_api, verify_structure, VpStructure,
};
