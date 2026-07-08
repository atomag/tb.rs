//! SCF (Self-Consistent Field) procedures
//!
//! Reference: tblite/src/tblite/scf/*.f90

pub(crate) mod auto_trah;
pub(crate) mod block_solver;
pub mod convergence;
pub(crate) mod coulomb_boundary;
pub(crate) mod debug;
pub(crate) mod dense_fock;
pub(crate) mod diis;
pub(crate) mod driver;
pub(crate) mod energy;
pub(crate) mod fock;
pub(crate) mod fock_diis;
pub mod geometry;
pub(crate) mod guess;
pub mod info;
pub mod iterator;
pub(crate) mod kdiis;
pub(crate) mod mixed_state;
pub mod mixer;
pub(crate) mod orbital_gradient;
pub(crate) mod orbital_rotation;
pub mod potential;
pub mod runtime;
pub(crate) mod scc_potential;
pub mod shell_coulomb;
pub mod solver;
pub mod spin;
pub(crate) mod subspace_solver;
pub(crate) mod trah;
pub mod types;

#[cfg(test)]
pub(crate) mod test_env {
    use std::ffi::OsString;
    use std::sync::{Mutex, MutexGuard};

    static GXTB_ENV_LOCK: Mutex<()> = Mutex::new(());

    pub(crate) fn gxtb_env_guard() -> MutexGuard<'static, ()> {
        GXTB_ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(crate) struct EnvVarGuard {
        key: &'static str,
        old_value: Option<OsString>,
    }

    impl EnvVarGuard {
        pub(crate) fn set(key: &'static str, value: &str) -> Self {
            let old_value = std::env::var_os(key);
            std::env::set_var(key, value);
            Self { key, old_value }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            match self.old_value.take() {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

pub use convergence::{check_convergence, ConvergenceCriteria, ConvergenceStatus};
pub use driver::scf_iterate;
pub use energy::{
    gxtb_printed_component_layers, scf_dynamic_slot_source_fingerprints,
    scf_next_scf_dynamic_scalar_content_ownership, scf_next_scf_dynamic_scalar_slots,
    GxtbPrintedComponentLayer, GxtbPrintedComponentLayerSpec, ScfDynamicScalarContent,
    ScfDynamicScalarContentOwnership, ScfDynamicSlotSourceFingerprint, ScfNextScfDynamicScalarSlot,
    ScfPostTracePotentialHook, ScfPostTraceScalarHook, ScfPostTraceScalarObject,
    ScfPostTraceSourceArray, ScfTheoryStateClass,
};
pub use geometry::build_integral_bundle_for_structure;
pub use info::{ScfInfo, ScfMacrocycleTrace};
pub use mixer::{AdaptiveBroydenMixer, BroydenMixer, LinearMixer, Mixer, PulayMixer};
pub use potential::Potential;
pub use scc_potential::build_scc_potential;
pub use solver::{check_orthonormality, solve_generalized_eigenvalue, ScfEigensolver};
pub use types::{
    InitialGuess, MixerSettings, ScfAutoTrahSettings, ScfKdiisSettings, ScfProgress,
    ScfProgressCallback, ScfResult, ScfSettings, ScfTrahSettings,
};
