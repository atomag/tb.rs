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
pub(crate) mod execution;
#[cfg(feature = "webgpu")]
pub(crate) mod f32_native;
pub(crate) mod fock;
pub(crate) mod fock_diis;
pub mod geometry;
pub(crate) mod guess;
pub mod info;
pub mod iterator;
pub(crate) mod kdiis;
pub(crate) mod mixed_state;
pub mod mixer;
pub(crate) mod model;
pub(crate) mod orbital_gradient;
pub(crate) mod orbital_rotation;
pub mod performance_expectation;
pub(crate) mod periodic_translation_blocks;
pub mod potential;
pub mod runtime;
pub(crate) mod scc_potential;
#[doc(hidden)]
#[deprecated(since = "0.1.0", note = "use tb::xtb::gfn2::shell_coulomb")]
pub mod shell_coulomb;
pub mod solver;
pub mod spin;
pub(crate) mod subspace_solver;
pub(crate) mod trah;
pub mod types;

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
    InitialGuess, MixerSettings, ScfAutoTrahSettings, ScfExecutionPolicy, ScfGxtbOneElectronPolicy,
    ScfGxtbScfPolicy, ScfKdiisSettings, ScfProgress, ScfProgressCallback, ScfResult, ScfSettings,
    ScfSubspaceAlgorithm, ScfSubspaceSettings, ScfTrahSettings, ScfTranslationBlockPolicy,
    GXTB_WEBGPU_CROSSOVER_NAO,
};

#[cfg(test)]
pub(crate) mod test_env {
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;
    use std::sync::{Mutex, MutexGuard};

    static GXTB_ENV_LOCK: Mutex<()> = Mutex::new(());

    pub(crate) fn gxtb_env_guard() -> MutexGuard<'static, ()> {
        GXTB_ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(crate) fn benchmark_water_structure() -> Structure {
        const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_620_440_4;
        Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.96 * BOHR_PER_ANGSTROM, 0.0, 0.0),
                Point3::new(-0.24 * BOHR_PER_ANGSTROM, 0.93 * BOHR_PER_ANGSTROM, 0.0),
            ],
        )
        .expect("benchmark water structure")
    }
}
