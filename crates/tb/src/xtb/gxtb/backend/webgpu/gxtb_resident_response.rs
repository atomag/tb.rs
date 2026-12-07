//! Device-owned direct analytical response and integer final-output reduction.
use super::*;
#[path = "gxtb_response_kernels.rs"]
mod kernels;
#[path = "gxtb_direct_response.rs"]
mod physical;
pub(super) use physical::PeriodicDescriptors;
pub(crate) use physical::{PeriodicD4,PeriodicGamma};
pub(super) use kernels::{ResidentExchangeResponse, ResidentSourceInputs, ResidentSources, Step};

/// A geometry-bound graph; accepted electronic inputs are read only at dispatch.
/// The host retains raw model inputs and integer topology, never response coefficients.
pub(super) struct ResidentNuclearResponse {
    pub(super) cutoff: f64,
    pub(super) output: wgpu::Buffer,
    pub(super) exchange: ResidentExchangeResponse,
    pub(super) sources: ResidentSources,
    pub(super) storage_bytes: u64,
    pub(super) status: wgpu::Buffer,
    physical: physical::PhysicalResponse,
    _intermediate: wgpu::Buffer,
}

impl ResidentNuclearResponse {
    pub(super) fn new(
        context: &WebGpuContext,
        geometry: &crate::xtb::gxtb::response::geometry::GeometryResponse,
        cutoff: f64,
        exchange: ResidentExchangeResponse,
        sources: ResidentSources,
        model: &crate::xtb::gxtb::Model,
        prepared: &crate::xtb::gxtb::PreparedSystem,
        structure: &mctc::io::Structure,
        d4: &PeriodicD4,
    ) -> Result<Self> {
        let intermediate = context.create_output::<[f32; 2]>(
            "periodic response intermediate adjoints", geometry.rows.len,
        )?;
        let output = context.create_output::<[f32; 2]>(
            "periodic response final gradient and sigma", geometry.rows.final_len(),
        )?;
        let physical = physical::PhysicalResponse::new(context, model, prepared, structure, d4,
            geometry.sources, &sources.output, geometry.rows, &intermediate, &output, Some(&exchange.gamma_adjoint), cutoff)?;
        let status = physical.status.clone();
        let storage_bytes = exchange.storage_bytes + sources.storage_bytes
            + intermediate.size() + output.size()
            + physical.storage_bytes;
        Ok(Self { cutoff, output, exchange, sources, storage_bytes, status, physical,
            _intermediate: intermediate })
    }

    pub(super) fn encode(&self, context: &WebGpuContext, mut encoder: wgpu::CommandEncoder) -> wgpu::CommandEncoder {
        self.exchange.encode(context, &mut encoder);
        self.sources.encode(context, &mut encoder);
        encoder.clear_buffer(&self._intermediate,0,None);
        encoder.copy_buffer_to_buffer(&self.sources.output,0,&self._intermediate,0,8);
        self.physical.encode(context, encoder)
    }
}
