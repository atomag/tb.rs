//! All `integral` integration tests in one binary; each file is a module.

#[path = "analytic_md_cross_check.rs"]
mod analytic_md_cross_check;
#[path = "arena.rs"]
mod arena;
#[path = "c2s_independent_reference.rs"]
mod c2s_independent_reference;
#[path = "c2s_normalization_factors.rs"]
mod c2s_normalization_factors;
#[path = "c2s_reference.rs"]
mod c2s_reference;
#[path = "cholesky_eri.rs"]
mod cholesky_eri;
#[path = "cross_engine.rs"]
mod cross_engine;
#[path = "df.rs"]
mod df;
#[path = "df_gradients.rs"]
mod df_gradients;
#[path = "dispatch.rs"]
mod dispatch;
#[path = "ecp.rs"]
mod ecp;
#[path = "ecp_gradients.rs"]
mod ecp_gradients;
#[path = "erf_gradients.rs"]
mod erf_gradients;
#[path = "erf_kernel.rs"]
mod erf_kernel;
#[path = "eri_builder.rs"]
mod eri_builder;
#[path = "eri_cross_algorithm.rs"]
mod eri_cross_algorithm;
#[path = "eri_maxima.rs"]
mod eri_maxima;
#[path = "eri_md_cross_check.rs"]
mod eri_md_cross_check;
#[path = "eri_md_extra.rs"]
mod eri_md_extra;
#[path = "gradients.rs"]
mod gradients;
#[path = "gradients_full_l.rs"]
mod gradients_full_l;
#[path = "grid_coulomb.rs"]
mod grid_coulomb;
#[path = "grid_coulomb_kernel.rs"]
mod grid_coulomb_kernel;
#[path = "gth_gradients.rs"]
mod gth_gradients;
#[path = "gth_hessians.rs"]
mod gth_hessians;
#[path = "max_l_boundary.rs"]
mod max_l_boundary;
#[path = "multipole.rs"]
mod multipole;
#[path = "one_electron.rs"]
mod one_electron;
#[path = "operator_dsl.rs"]
mod operator_dsl;
#[path = "operator_extensibility.rs"]
mod operator_extensibility;
#[path = "operator_new_types.rs"]
mod operator_new_types;
#[path = "os_eri_ip.rs"]
mod os_eri_ip;
#[path = "pvp.rs"]
mod pvp;
#[path = "rys_discretization_convergence.rs"]
mod rys_discretization_convergence;
#[path = "rys_interp_vs_reference_eri.rs"]
mod rys_interp_vs_reference_eri;
#[path = "screening.rs"]
mod screening;
#[path = "screening_independent.rs"]
mod screening_independent;
#[path = "spherical.rs"]
mod spherical;
#[path = "spherical_mixed_kind.rs"]
mod spherical_mixed_kind;
#[path = "two_electron.rs"]
mod two_electron;
