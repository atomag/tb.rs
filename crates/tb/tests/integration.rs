//! All `tb` integration tests in one binary. Each file is a module; feature
//! gates that used to be `required-features` sit on the module declarations.

#[path = "calculation_geometry_transaction.rs"]
mod calculation_geometry_transaction;
#[cfg(feature = "slow-tests")]
#[path = "calculation_solvation.rs"]
mod calculation_solvation;
#[path = "calculation_state_ownership.rs"]
mod calculation_state_ownership;
#[path = "ceh_integration_test.rs"]
mod ceh_integration_test;
#[path = "d3_owner_integration.rs"]
mod d3_owner_integration;
#[path = "d3_parity.rs"]
mod d3_parity;
#[path = "d3_periodic_parity.rs"]
mod d3_periodic_parity;
#[path = "d3_xtb_integration.rs"]
mod d3_xtb_integration;
#[path = "d4_cache_test.rs"]
mod d4_cache_test;
#[path = "d4_comparison_test.rs"]
mod d4_comparison_test;
#[cfg(feature = "periodic-tests")]
#[path = "d4_periodic_test.rs"]
mod d4_periodic_test;
#[path = "eeqbc2025_boundary.rs"]
mod eeqbc2025_boundary;
#[cfg(feature = "periodic-tests")]
#[path = "eeqbc2025_pbc.rs"]
mod eeqbc2025_pbc;
#[path = "eeqbc_fragment.rs"]
mod eeqbc_fragment;
#[path = "gxtb_acp.rs"]
mod gxtb_acp;
#[path = "gxtb_aes.rs"]
mod gxtb_aes;
#[cfg(feature = "finite-difference-tests")]
#[path = "gxtb_aes_per_term_gradient_parity.rs"]
mod gxtb_aes_per_term_gradient_parity;
#[path = "gxtb_atomic_density_export.rs"]
mod gxtb_atomic_density_export;
#[path = "gxtb_bloch_exchange.rs"]
mod gxtb_bloch_exchange;
#[path = "gxtb_classical.rs"]
mod gxtb_classical;
#[path = "gxtb_component_boundary.rs"]
mod gxtb_component_boundary;
#[path = "gxtb_cpu_density.rs"]
mod gxtb_cpu_density;
#[path = "gxtb_dispersion_cutoff.rs"]
mod gxtb_dispersion_cutoff;
#[path = "gxtb_dual_exchange_ledger.rs"]
mod gxtb_dual_exchange_ledger;
#[path = "gxtb_eeqbc_fragment.rs"]
mod gxtb_eeqbc_fragment;
#[path = "gxtb_endmember_qualification.rs"]
mod gxtb_endmember_qualification;
#[path = "gxtb_exchange.rs"]
mod gxtb_exchange;
#[cfg(feature = "diagnostic-tests")]
#[path = "gxtb_exchange_audit.rs"]
mod gxtb_exchange_audit;
#[path = "gxtb_exchange_metal_limit.rs"]
mod gxtb_exchange_metal_limit;
#[path = "gxtb_exchange_theory.rs"]
mod gxtb_exchange_theory;
#[path = "gxtb_fragment_transferability.rs"]
mod gxtb_fragment_transferability;
#[path = "gxtb_fsolve.rs"]
mod gxtb_fsolve;
#[cfg(feature = "parity-tests")]
#[path = "gxtb_g1_s_parity.rs"]
mod gxtb_g1_s_parity;
#[path = "gxtb_gamma_exchange_sampling.rs"]
mod gxtb_gamma_exchange_sampling;
#[path = "gxtb_gap_minimal.rs"]
mod gxtb_gap_minimal;
#[cfg(feature = "slow-tests")]
#[path = "gxtb_gradient.rs"]
mod gxtb_gradient;
#[path = "gxtb_graphite_gamma_density.rs"]
mod gxtb_graphite_gamma_density;
#[path = "gxtb_graphite_gamma_geometry.rs"]
mod gxtb_graphite_gamma_geometry;
#[path = "gxtb_h0_tables.rs"]
mod gxtb_h0_tables;
#[cfg(feature = "slow-tests")]
#[path = "gxtb_heavy_final_products.rs"]
mod gxtb_heavy_final_products;
#[path = "gxtb_inplane_recovery.rs"]
mod gxtb_inplane_recovery;
#[path = "gxtb_internal_ncoord.rs"]
mod gxtb_internal_ncoord;
#[path = "gxtb_li_rootcause_probe.rs"]
mod gxtb_li_rootcause_probe;
#[path = "gxtb_lic12_scf_probe.rs"]
mod gxtb_lic12_scf_probe;
#[path = "gxtb_lic6_gamma_density.rs"]
mod gxtb_lic6_gamma_density;
#[path = "gxtb_local_response.rs"]
mod gxtb_local_response;
#[path = "gxtb_lowdin_population.rs"]
mod gxtb_lowdin_population;
#[path = "gxtb_model_limit.rs"]
mod gxtb_model_limit;
#[cfg(feature = "parity-tests")]
#[path = "gxtb_molecule_charge_parity.rs"]
mod gxtb_molecule_charge_parity;
#[cfg(feature = "parity-tests")]
#[path = "gxtb_one_center_parity.rs"]
mod gxtb_one_center_parity;
#[path = "gxtb_one_electron.rs"]
mod gxtb_one_electron;
#[path = "gxtb_orbital_escape.rs"]
mod gxtb_orbital_escape;
#[path = "gxtb_p0_roots.rs"]
mod gxtb_p0_roots;
#[cfg(feature = "periodic-tests")]
#[path = "gxtb_pbc.rs"]
mod gxtb_pbc;
#[cfg(feature = "diagnostic-tests")]
#[path = "gxtb_pbc_stability_analysis.rs"]
mod gxtb_pbc_stability_analysis;
#[path = "gxtb_periodic_higher.rs"]
mod gxtb_periodic_higher;
#[cfg(feature = "gxtb-audit")]
#[path = "gxtb_periodic_pulay.rs"]
mod gxtb_periodic_pulay;
#[path = "gxtb_periodic_replication.rs"]
mod gxtb_periodic_replication;
#[cfg(feature = "periodic-tests")]
#[path = "gxtb_periodic_workflows.rs"]
mod gxtb_periodic_workflows;
#[path = "gxtb_phase_repair.rs"]
mod gxtb_phase_repair;
#[path = "gxtb_population_density_consistency.rs"]
mod gxtb_population_density_consistency;
#[cfg(feature = "parity-tests")]
#[path = "gxtb_properties.rs"]
mod gxtb_properties;
#[path = "gxtb_public_api.rs"]
mod gxtb_public_api;
#[path = "gxtb_qvszp.rs"]
mod gxtb_qvszp;
#[path = "gxtb_reference_fixtures.rs"]
mod gxtb_reference_fixtures;
#[cfg(feature = "periodic-tests")]
#[path = "gxtb_root_protection.rs"]
mod gxtb_root_protection;
#[cfg(feature = "periodic-tests")]
#[path = "gxtb_root_protection_bench.rs"]
mod gxtb_root_protection_bench;
#[path = "gxtb_shell_tb.rs"]
mod gxtb_shell_tb;
#[path = "gxtb_thermal_controlled.rs"]
mod gxtb_thermal_controlled;
#[path = "gxtb_variational_diagnostic.rs"]
mod gxtb_variational_diagnostic;
#[path = "gxtb_variational_theory_gate.rs"]
mod gxtb_variational_theory_gate;
#[path = "gxtb_voltage_cause_probe.rs"]
mod gxtb_voltage_cause_probe;
#[path = "gxtb_voltage_diagnostic.rs"]
mod gxtb_voltage_diagnostic;
#[path = "gxtb_ws_bocorr.rs"]
mod gxtb_ws_bocorr;
#[path = "gxtb_ws_exchange.rs"]
mod gxtb_ws_exchange;
#[path = "gxtb_ws_matched_phase.rs"]
mod gxtb_ws_matched_phase;
#[path = "ix_test.rs"]
mod ix_test;
#[path = "nuclear_hessian.rs"]
mod nuclear_hessian;
#[path = "session_regressions.rs"]
mod session_regressions;
#[cfg(feature = "parity-tests")]
#[path = "shell_coulomb_bilinear_parity.rs"]
mod shell_coulomb_bilinear_parity;
#[path = "shell_localization_u.rs"]
mod shell_localization_u;
#[cfg(feature = "slow-tests")]
#[path = "solvation_integration.rs"]
mod solvation_integration;
#[cfg(feature = "slow-tests")]
#[path = "solvation_parity.rs"]
mod solvation_parity;
#[cfg(feature = "slow-tests")]
#[path = "solvation_wave1.rs"]
mod solvation_wave1;
#[path = "test_dispersion.rs"]
mod test_dispersion;
#[cfg(feature = "slow-tests")]
#[path = "test_solvation_born.rs"]
mod test_solvation_born;
#[cfg(feature = "slow-tests")]
#[path = "test_solvation_cds.rs"]
mod test_solvation_cds;
#[cfg(feature = "slow-tests")]
#[path = "test_solvation_cpcm.rs"]
mod test_solvation_cpcm;
#[cfg(feature = "slow-tests")]
#[path = "test_solvation_shift.rs"]
mod test_solvation_shift;
#[cfg(feature = "slow-tests")]
#[path = "test_solvation_surface.rs"]
mod test_solvation_surface;
#[path = "theory_workspace.rs"]
mod theory_workspace;
#[cfg(feature = "wgxtb")]
#[path = "wgxtb_geometry_matching.rs"]
mod wgxtb_geometry_matching;
#[cfg(all(feature = "wgxtb", feature = "webgpu"))]
#[path = "wgxtb_perf.rs"]
mod wgxtb_perf;
#[cfg(feature = "wgxtb")]
#[path = "wgxtb_response.rs"]
mod wgxtb_response;
#[cfg(feature = "wgxtb")]
#[path = "wgxtb_wb97mv.rs"]
mod wgxtb_wb97mv;
#[cfg(all(feature = "wgxtb", feature = "webgpu"))]
#[path = "wgxtb_webgpu.rs"]
mod wgxtb_webgpu;
