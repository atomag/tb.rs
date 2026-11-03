//! Device-owned direct analytical response and integer final-output reduction.
use super::*;
#[cfg(test)]
use crate::xtb::gxtb::response::resident::{Program, Term};
#[path = "gxtb_response_kernels.rs"]
mod kernels;
#[path = "gxtb_direct_response.rs"]
mod physical;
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
        d4: &crate::disp::d4::GxtbD4SRevResidentF32,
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

    pub(super) fn mark_accepted(&mut self) {
        self.physical.mark_accepted();
    }

    pub(super) fn encode(&self, context: &WebGpuContext, mut encoder: wgpu::CommandEncoder) -> wgpu::CommandEncoder {
        self.exchange.encode(context, &mut encoder);
        self.sources.encode(context, &mut encoder);
        encoder.clear_buffer(&self._intermediate,0,None);
        encoder.copy_buffer_to_buffer(&self.sources.output,0,&self._intermediate,0,8);
        self.physical.encode(context, encoder)
    }
}

#[cfg(test)]
struct ProgramChunk {
    _params: wgpu::Buffer,
    _offsets: wgpu::Buffer,
    _terms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

#[cfg(test)]
pub(super) struct ResidentProgram {
    rows: u32,
    pipeline: wgpu::ComputePipeline,
    chunks: Vec<ProgramChunk>,
    pub(super) storage_bytes: u64,
}

#[cfg(test)]
impl ResidentProgram {
    pub(super) fn new(
        context: &WebGpuContext,
        program: &Program,
        sources: &wgpu::Buffer,
        output: &wgpu::Buffer,
    ) -> Result<Self> {
        // Bound individual coefficient buffers, not supported physics or AO size.
        // Large programs are split into ordered chunks with a device-side sum.
        let term_limit = (context.device.limits().max_storage_buffer_binding_size as usize)
            .min(8 * 1024 * 1024) / size_of::<Term>();
        Self::with_term_limit(context, program, sources, output, term_limit)
    }

    fn with_term_limit(
        context: &WebGpuContext,
        program: &Program,
        sources: &wgpu::Buffer,
        output: &wgpu::Buffer,
        term_limit: usize,
    ) -> Result<Self> {
        program.validate()?;
        let row_count = program.row_count();
        let source_bytes = program.source_count.checked_mul(size_of::<[f32; 2]>())
            .ok_or_else(|| Error::InvalidInput("resident response source bytes overflow".into()))? as u64;
        let output_bytes = row_count.checked_mul(size_of::<[f32; 2]>())
            .ok_or_else(|| Error::InvalidInput("resident response output bytes overflow".into()))? as u64;
        let limit = context.device.limits().max_storage_buffer_binding_size as u64;
        if term_limit == 0 || sources.size() < source_bytes || output.size() < output_bytes
            || sources.size() > limit || output.size() > limit
            || program.offsets.len() as u64 * size_of::<u32>() as u64 > limit
            || row_count > context.device.limits().max_compute_workgroups_per_dimension as usize
        {
            return Err(Error::InvalidInput("resident response program exceeds buffer or dispatch limits".into()));
        }
        let pipeline = context.pipeline(find_kernel("gxtb_resident_response_contract_main")?);
        let layout = pipeline.get_bind_group_layout(0);
        let count = program.terms.len().max(1).div_ceil(term_limit);
        let mut chunks = Vec::with_capacity(count);
        let mut storage_bytes = 0u64;
        for chunk in 0..count {
            let begin = chunk * term_limit;
            let end = (begin + term_limit).min(program.terms.len());
            let offsets = program.offsets.iter().map(|&offset| {
                (offset as usize).clamp(begin, end).saturating_sub(begin) as u32
            }).collect::<Vec<_>>();
            let dummy = [Term::zeroed()];
            let terms = if program.terms.is_empty() { &dummy[..] } else { &program.terms[begin..end] };
            let params = context.create_uniform("periodic response contraction parameters", &[
                to_u32(row_count, "resident response row count")?,
                u32::from(chunk != 0),
                to_u32(program.source_count, "resident response source count")?,
                0u32,
            ]);
            let offsets = context.create_storage("periodic response row offsets", &offsets)?;
            let terms = context.create_storage("periodic response coefficients", terms)?;
            storage_bytes += params.size() + offsets.size() + terms.size();
            let bind_group = context.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("periodic resident response contraction"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: offsets.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: terms.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: sources.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: output.as_entire_binding() },
                ],
            });
            chunks.push(ProgramChunk { _params: params, _offsets: offsets, _terms: terms, bind_group });
        }
        Ok(Self { rows: row_count as u32, pipeline, chunks, storage_bytes })
    }

    pub(super) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        for chunk in &self.chunks {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("periodic resident analytical response"),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &chunk.bind_group, &[]);
            pass.dispatch_workgroups(self.rows, 1, 1);
            context.telemetry.record_dispatch();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtb::gxtb::response::resident::Builder;

    #[test]
    fn resident_response_contraction_covers_chunks_tails_and_low_words() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        let mut builder = Builder::new(131, 7).unwrap();
        builder.linear(0, 0, 1.0).unwrap();
        builder.linear(1, 0, 60.0).unwrap();
        builder.linear(1, 0, 2.0_f64.powi(-30)).unwrap();
        for index in 1..131 {
            builder.add(2 + index % 5, index, 131 - index, (index as f64).sin() * 0.13).unwrap();
        }
        let program = builder.finish().unwrap();
        let source_values = (0..131).map(|i| if i == 0 { 1.0 } else { (i as f64 * 0.3).cos() }).collect::<Vec<_>>();
        let packed_sources = source_values.iter().map(|&v| {
            let high = v as f32;
            [high, (v - f64::from(high)) as f32]
        }).collect::<Vec<_>>();
        let source = context.create_storage("response test sources", &packed_sources).unwrap();
        let output = context.create_output::<[f32; 2]>("response test result", 7).unwrap();
        let graph = ResidentProgram::with_term_limit(&context, &program, &source, &output, 31).unwrap();
        assert!(graph.chunks.len() > 1);
        assert!(graph.storage_bytes > 0);
        let expected = program.evaluate(&source_values);
        let run = || {
            let mut encoder = context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            graph.encode(&context, &mut encoder);
            context.begin_readback_many(encoder, &[(&output, 7 * size_of::<[f32; 2]>())], "response test result")
                .unwrap().wait_decode(|slices| {
                    Ok(pod_slice_from_bytes::<[f32; 2]>(slices[0], 7, "response test values")?.to_vec())
                }).unwrap()
        };
        let first = run();
        for (index, (actual, expected)) in first.iter().zip(expected).enumerate() {
            let value = f64::from(actual[0]) + f64::from(actual[1]);
            assert!((value - expected).abs() < 2.0e-12, "row={index} actual={value:e} expected={expected:e}");
        }
        assert_ne!(first[1][1], 0.0);
        let before = context.telemetry.snapshot();
        assert_eq!(first, run());
        let io = context.telemetry.snapshot().delta_since(before);
        assert_eq!(io.buffer_allocations, 0);
        assert_eq!(io.pipeline_compilations, 0);
        assert_eq!(io.upload_bytes, 0);
        assert_eq!(io.readback_bytes, 7 * size_of::<[f32; 2]>() as u64);
    }
}
