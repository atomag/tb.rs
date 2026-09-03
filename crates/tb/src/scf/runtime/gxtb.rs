//! g-xTB SCF backend execution ownership.
//!
//! Physical g-xTB state remains in `GxtbSinglepointScfRuntime`. This capsule
//! owns only backend selection and the optional WebGPU context so CPU/GPU
//! lifecycle code cannot leak into the theory-data layout.

use crate::basis::BasisSet;
use crate::container::ContainerCache;
use crate::disp::d4::D4Dispersion;
use crate::error::{Error, Result};
use crate::scf::dense_fock::DenseFockContribution;
use crate::scf::types::ScfGxtbScfPolicy;
use crate::xtb::gxtb::charge::Expansion;
use crate::xtb::gxtb::exchange::Fock as ExchangeFock;
use crate::xtb::gxtb::multipole::Electrostatics;
use crate::xtb::gxtb::scf::RuntimeCache;
use crate::xtb::gxtb::spin::Polarization as GxtbPolarization;
use crate::xtb::gxtb::{Model, PreparedSystem};
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use std::sync::Arc;

pub(crate) struct GxtbSinglepointScfRuntime {
    pub(crate) aes: Electrostatics,
    pub(crate) shell_tb_runtime: Expansion,
    pub(crate) spin_polarization: GxtbPolarization,
    pub(crate) dispersion: Option<D4Dispersion>,
    pub(crate) dispersion_cache: Option<ContainerCache>,
    pub(crate) pre_scf_components: Option<Arc<PreparedSystem>>,
    pub(crate) model: Model,
    pub(crate) model_cache: RuntimeCache,
    pub(crate) dense_fock: Option<Box<dyn DenseFockContribution>>,
    pub(crate) dense_fock_auto: bool,
    pub(crate) execution: GxtbScfExecutionRuntime,
}

impl GxtbSinglepointScfRuntime {
    pub(crate) fn prepare(
        mut previous: Option<Self>,
        structure: &Structure,
        basis: &BasisSet,
        coordination_numbers: &[Real],
        pre_scf_components: Option<Arc<PreparedSystem>>,
        pending_dense_fock_override: Option<Box<dyn DenseFockContribution>>,
    ) -> Result<Self> {
        #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
        let retained_webgpu = previous
            .as_mut()
            .and_then(|runtime| runtime.execution.take_context());

        let retained_override = previous.as_mut().and_then(|runtime| {
            (!runtime.dense_fock_auto)
                .then(|| runtime.dense_fock.take())
                .flatten()
        });
        let dense_override = pending_dense_fock_override.or(retained_override);
        let (dense_fock, dense_fock_auto) = match dense_override {
            Some(contribution) => (Some(contribution), false),
            None => (
                Some(Box::new(
                    ExchangeFock::from_gxtb_tables_with_gxtb_production_defaults(structure, basis)?,
                ) as Box<dyn DenseFockContribution>),
                true,
            ),
        };

        let shell_tb_runtime = match pre_scf_components.as_ref() {
            Some(components) => Expansion::from_gxtb_tables_with_translations(
                structure,
                basis,
                coordination_numbers,
                components.state.translations(),
            )?,
            None if structure.periodic == PeriodicBoundary::None => {
                Expansion::from_gxtb_tables(structure, basis, coordination_numbers)?
            }
            None => {
                return Err(Error::InvalidInput(
                    "periodic g-xTB SCF requires shared pre-SCF lattice translations".to_string(),
                ));
            }
        };
        let model = Model::from_gxtb_tables(structure)?;
        let model_cache = model.new_cache();

        Ok(Self {
            aes: Electrostatics::from_gxtb_tables_with_coordination_numbers(
                structure,
                coordination_numbers,
            )?,
            shell_tb_runtime,
            spin_polarization: GxtbPolarization::from_gxtb_tables(structure, basis)?,
            dispersion: Some(D4Dispersion::from_gxtb_binary_wired(structure)),
            dispersion_cache: None,
            pre_scf_components,
            model,
            model_cache,
            dense_fock,
            dense_fock_auto,
            execution: {
                #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
                {
                    GxtbScfExecutionRuntime::with_retained_context(retained_webgpu)
                }
                #[cfg(any(not(feature = "webgpu"), target_arch = "wasm32"))]
                {
                    GxtbScfExecutionRuntime::default()
                }
            },
        })
    }
}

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
