//! All `integral` integration tests in one binary; each file is a module.

#[path = "c2s_independent_reference.rs"]
mod c2s_independent_reference;
#[path = "cholesky_eri.rs"]
mod cholesky_eri;
#[path = "df.rs"]
mod df;
#[path = "ecp.rs"]
mod ecp;
#[path = "erf_kernel.rs"]
mod erf_kernel;
#[path = "eri_builder.rs"]
mod eri_builder;
#[path = "eri_maxima.rs"]
mod eri_maxima;
#[path = "gradients.rs"]
mod gradients;
#[path = "grid_coulomb.rs"]
mod grid_coulomb;
#[path = "gth_hessians.rs"]
mod gth_hessians;
#[path = "multipole.rs"]
mod multipole;
#[path = "one_electron.rs"]
mod one_electron;
#[path = "operator_dsl.rs"]
mod operator_dsl;
#[path = "pvp.rs"]
mod pvp;
