//! Backend-owned state for the g-xTB SCF hooks.
//!
//! The physical g-xTB terms remain in `hooks`; this module owns only execution
//! policy, WebGPU context lifetime, backend scratch, and backend telemetry.

use crate::scf::types::ScfGxtbScfPolicy;
use std::marker::PhantomData;

/// Cross-cycle Fock prefetch amortizes a blocking readback once the AO matrix
/// reaches one 64-thread scheduling quantum.
pub(super) const GENERATION_FOCK_PIPELINE_MIN_NAO: usize = 64;
/// The retained direct KFOCK graph is specialized for the compact resident
/// Fock path.
pub(super) const GENERATION_DENSE_KFOCK_MAX_NAO: usize = 256;

#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
#[derive(Debug, Default)]
struct GxtbResidentScfSession {
    /// Number of resident-owned generations encoded through the maintained
    /// potential/Fock graph. Later stages replace this backend in place while
    /// driver-visible policy and session ownership remain unchanged.
    compatibility_generations: usize,
}

pub(super) struct GxtbScfBackend<'a> {
    pub(super) policy: ScfGxtbScfPolicy,
    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub(super) context: Option<&'a mut crate::scf::f32_native::WebGpuContext>,
    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub(super) fused_dynamic: super::webgpu::GxtbFusedDynamicInputs,
    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub(super) fused_dynamic_ready: bool,
    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub(super) fused_fock_scratch: super::webgpu::GxtbFockDynamicScratch,
    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub(super) fused_kfock_scratch: super::webgpu::GxtbKfockDynamicScratch,
    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    resident_session: Option<GxtbResidentScfSession>,
    _lifetime: PhantomData<&'a mut ()>,
}

impl<'a> GxtbScfBackend<'a> {
    pub(super) fn new(
        policy: ScfGxtbScfPolicy,
        #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))] mut context: Option<
            &'a mut crate::scf::f32_native::WebGpuContext,
        >,
    ) -> Self {
        #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
        if let Some(context) = context.as_deref_mut() {
            context.reset_telemetry();
        }

        Self {
            policy,
            #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
            context,
            #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
            fused_dynamic: super::webgpu::GxtbFusedDynamicInputs::default(),
            #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
            fused_dynamic_ready: false,
            #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
            fused_fock_scratch: super::webgpu::GxtbFockDynamicScratch::default(),
            #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
            fused_kfock_scratch: super::webgpu::GxtbKfockDynamicScratch::default(),
            #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
            resident_session: policy
                .uses_resident_scf()
                .then(GxtbResidentScfSession::default),
            _lifetime: PhantomData,
        }
    }

    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    #[inline]
    pub(super) fn uses_resident_graph(&self) -> bool {
        self.resident_session.is_some()
    }

    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    #[inline]
    pub(super) fn uses_generation_graph(&self) -> bool {
        self.policy.uses_generation_pipeline() || self.uses_resident_graph()
    }

    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    #[inline]
    pub(super) fn uses_fused_graph(&self) -> bool {
        self.policy.uses_fused_hybrid() || self.uses_resident_graph()
    }

    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    #[inline]
    pub(super) fn fall_back_to_cpu(&mut self) {
        self.policy = ScfGxtbScfPolicy::CpuF64;
    }

    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub(super) fn record_compatibility_generation(&mut self) {
        if let Some(session) = self.resident_session.as_mut() {
            session.compatibility_generations += 1;
        }
    }
}

impl Drop for GxtbScfBackend<'_> {
    fn drop(&mut self) {
        #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
        if let Some(context) = self.context.as_deref() {
            context.emit_telemetry("gxtb_scf");
        }
    }
}
