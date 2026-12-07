//! All `tb` integration tests in one binary. Each file is a module; feature
//! gates that used to be `required-features` sit on the module declarations.

#[path = "calculation_geometry_transaction.rs"]
mod calculation_geometry_transaction;
#[path = "calculation_state_ownership.rs"]
mod calculation_state_ownership;
#[path = "ceh_integration_test.rs"]
mod ceh_integration_test;
#[path = "d3_parity.rs"]
mod d3_parity;
#[path = "d3_xtb_integration.rs"]
mod d3_xtb_integration;
#[path = "d4_cache_test.rs"]
mod d4_cache_test;
#[path = "eeqbc2025_boundary.rs"]
mod eeqbc2025_boundary;
#[path = "eeqbc_fragment.rs"]
mod eeqbc_fragment;
#[path = "gxtb_classical.rs"]
mod gxtb_classical;
#[path = "gxtb_cpu_density.rs"]
mod gxtb_cpu_density;
#[path = "gxtb_dispersion_cutoff.rs"]
mod gxtb_dispersion_cutoff;
#[path = "gxtb_eeqbc_fragment.rs"]
mod gxtb_eeqbc_fragment;
#[path = "gxtb_fsolve.rs"]
mod gxtb_fsolve;
#[path = "gxtb_h0_tables.rs"]
mod gxtb_h0_tables;
#[path = "gxtb_local_response.rs"]
mod gxtb_local_response;
#[path = "gxtb_model_limit.rs"]
mod gxtb_model_limit;
#[path = "gxtb_p0_roots.rs"]
mod gxtb_p0_roots;
#[path = "gxtb_periodic_higher.rs"]
mod gxtb_periodic_higher;
#[path = "gxtb_periodic_replication.rs"]
mod gxtb_periodic_replication;
#[path = "gxtb_population_density_consistency.rs"]
mod gxtb_population_density_consistency;
#[path = "gxtb_public_api.rs"]
mod gxtb_public_api;
#[path = "nuclear_hessian.rs"]
mod nuclear_hessian;
#[path = "session_regressions.rs"]
mod session_regressions;
#[path = "shell_localization_u.rs"]
mod shell_localization_u;
#[path = "test_dispersion.rs"]
mod test_dispersion;
#[cfg(feature = "wgxtb")]
#[path = "wgxtb_geometry_matching.rs"]
mod wgxtb_geometry_matching;
#[cfg(feature = "wgxtb")]
#[path = "wgxtb_response.rs"]
mod wgxtb_response;
#[cfg(feature = "wgxtb")]
#[path = "wgxtb_wb97mv.rs"]
mod wgxtb_wb97mv;
#[cfg(all(feature = "wgxtb", feature = "webgpu"))]
#[path = "wgxtb_webgpu.rs"]
mod wgxtb_webgpu;
