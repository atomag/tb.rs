//! g-xTB SCF backend execution ownership.
//!
//! Physical g-xTB state remains in `GxtbSinglepointScfRuntime`. This capsule
//! owns only backend selection and the optional WebGPU context so CPU/GPU
//! lifecycle code cannot leak into the theory-data layout.

use crate::error::{Error, Result};
use crate::scf::types::ScfGxtbScfPolicy;

pub(crate) struct GxtbScfExecutionRuntime {
    policy: ScfGxtbScfPolicy,
    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    context: Option<crate::scf::f32_native::WebGpuContext>,
}

impl Default for GxtbScfExecutionRuntime {
    fn default() -> Self {
        Self {
            policy: ScfGxtbScfPolicy::CpuF64,
            #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
            context: None,
        }
    }
}

impl GxtbScfExecutionRuntime {
    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub(crate) fn with_retained_context(
        context: Option<crate::scf::f32_native::WebGpuContext>,
    ) -> Self {
        Self {
            policy: ScfGxtbScfPolicy::CpuF64,
            context,
        }
    }

    pub(crate) const fn policy(&self) -> ScfGxtbScfPolicy {
        self.policy
    }

    pub(crate) fn configure(&mut self, policy: ScfGxtbScfPolicy) -> Result<()> {
        if policy.requires_dimension_resolution() {
            return Err(Error::InvalidInput(
                "g-xTB SCF crossover policy must be resolved from the AO dimension".to_string(),
            ));
        }
        self.policy = policy;

        #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
        {
            if !policy.uses_webgpu() {
                self.context = None;
                return Ok(());
            }
            if self.context.is_some() {
                return Ok(());
            }
            match crate::scf::f32_native::WebGpuContext::request_blocking() {
                Ok(context) => {
                    self.context = Some(context);
                    Ok(())
                }
                Err(_error) if policy.allows_cpu_fallback() => {
                    self.policy = ScfGxtbScfPolicy::CpuF64;
                    self.context = None;
                    Ok(())
                }
                Err(error) => Err(error),
            }
        }

        #[cfg(any(not(feature = "webgpu"), target_arch = "wasm32"))]
        {
            if policy.allows_cpu_fallback() {
                self.policy = ScfGxtbScfPolicy::CpuF64;
                Ok(())
            } else if !policy.uses_webgpu() {
                Ok(())
            } else {
                Err(Error::InvalidInput(
                    "required g-xTB WebGPU SCF is unavailable in this build or target".to_string(),
                ))
            }
        }
    }

    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub(crate) fn install_context(
        &mut self,
        context: Option<crate::scf::f32_native::WebGpuContext>,
    ) {
        if let Some(context) = context {
            self.context = Some(context);
        }
    }

    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub(crate) fn context(&self) -> Option<&crate::scf::f32_native::WebGpuContext> {
        self.context.as_ref()
    }

    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub(crate) fn context_mut(&mut self) -> Option<&mut crate::scf::f32_native::WebGpuContext> {
        self.context.as_mut()
    }

    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub(crate) fn take_context(&mut self) -> Option<crate::scf::f32_native::WebGpuContext> {
        self.context.take()
    }

    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub(crate) fn ensure_geometry_signature(&self, signature: u64) {
        if let Some(context) = self.context() {
            context.ensure_gxtb_geometry_signature(signature);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_execution_is_the_backend_capsule_default() {
        let execution = GxtbScfExecutionRuntime::default();
        assert_eq!(execution.policy(), ScfGxtbScfPolicy::CpuF64);
        #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
        assert!(execution.context().is_none());
    }

    #[test]
    fn unresolved_crossover_is_rejected_before_backend_acquisition() {
        let mut execution = GxtbScfExecutionRuntime::default();
        let error = execution
            .configure(ScfGxtbScfPolicy::MeasuredCrossover)
            .expect_err("unresolved crossover must fail");
        assert!(error
            .to_string()
            .contains("must be resolved from the AO dimension"));
        assert_eq!(execution.policy(), ScfGxtbScfPolicy::CpuF64);
    }
}
