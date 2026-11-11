//! Numerical nuclear curvature using the shared independent SCF seed lifecycle.
//! The central-gradient stencil and its provenance remain in xtb::hessian.

use super::{Array2, GxtbCalculation, Real, Result, ScfOptions, StateReuse};

impl GxtbCalculation {
    pub(super) fn gamma_nuclear_hessian(
        &mut self,
        options: &ScfOptions,
        step: Real,
    ) -> Result<Array2<Real>> {
        let structure = self.system.structure.clone();
        // Prepare every trial with the configured method, retaining fixed Gamma
        // exchange radii, fragment descriptors and local response tables.
        let method = self
            .method
            .clone()
            .with_response_level(crate::xtb::gxtb::ResponseLevel::Gradient);
        #[cfg(feature = "webgpu")]
        let context = self
            .work
            .gxtb_preparation_context()
            .map(|context| context.fork_session());
        let system = method.prepare_system(
            structure.clone(),
            #[cfg(feature = "webgpu")]
            context.as_ref(),
        )?;
        let mut trial = Self::from_system(
            method,
            system,
            #[cfg(feature = "webgpu")]
            context,
        );
        if let Some(seed) = self.capture_independent_state()? {
            seed.install_initial_state(&mut trial);
        }

        // Interactions need not be cloneable. Their owners return to the caller
        // before any reference, preparation, SCF or derivative error propagates.
        std::mem::swap(
            &mut self.system.interactions,
            &mut trial.system.interactions,
        );
        let result = (|| {
            let reference = trial.energy(options)?;
            crate::xtb::hessian::require_converged(&reference, "reference")?;
            trial.begin_independent_evaluations()?;
            crate::xtb::hessian::differentiate_gradients(&structure, step, |displaced| {
                trial.replace_structure(displaced.clone(), StateReuse::Preserve)?;
                trial.restore_independent_evaluation_state()?;
                trial.gradient(options)
            })
        })();
        std::mem::swap(
            &mut self.system.interactions,
            &mut trial.system.interactions,
        );
        result
    }
}
