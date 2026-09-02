use super::{pod_slice_from_bytes, WebGpuContext};
use crate::error::{Error, Result};

const TIMESTAMP_BYTES: usize = std::mem::size_of::<u64>();

/// Benchmark-only timestamp queries for coarse GPU stage attribution.
///
/// This path is enabled exclusively by `TB_DEBUG_WEBGPU_STAGE_TIMESTAMPS`.
/// Production command streams and device feature requests are unchanged when
/// the variable is absent.
pub(super) struct GpuStageTimestampQueries {
    graph: &'static str,
    stages: &'static [&'static str],
    query_set: wgpu::QuerySet,
    resolve_buffer: wgpu::Buffer,
    timestamp_period_ns: f32,
}

impl GpuStageTimestampQueries {
    pub(super) fn new(
        context: &WebGpuContext,
        graph: &'static str,
        stages: &'static [&'static str],
    ) -> Result<Option<Self>> {
        if std::env::var_os("TB_DEBUG_WEBGPU_STAGE_TIMESTAMPS").is_none() {
            return Ok(None);
        }
        let required_features =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        if !context.device.features().contains(required_features) {
            eprintln!(
                "DBG_WEBGPU_STAGE_TIMESTAMP graph={graph} available=false reason=encoder_timestamp_query_unsupported"
            );
            return Ok(None);
        }
        let query_count = u32::try_from(stages.len().checked_mul(2).ok_or_else(|| {
            Error::InvalidInput("WebGPU stage timestamp query count overflows usize".to_string())
        })?)
        .map_err(|_| {
            Error::InvalidInput("WebGPU stage timestamp query count exceeds u32".to_string())
        })?;
        if query_count == 0 {
            return Err(Error::InvalidInput(
                "WebGPU stage timestamp graph requires at least one stage".to_string(),
            ));
        }
        let query_set = context.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some(graph),
            ty: wgpu::QueryType::Timestamp,
            count: query_count,
        });
        let resolve_buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("WebGPU stage timestamp resolve buffer"),
            size: u64::from(query_count) * TIMESTAMP_BYTES as u64,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Ok(Some(Self {
            graph,
            stages,
            query_set,
            resolve_buffer,
            timestamp_period_ns: context.queue.get_timestamp_period(),
        }))
    }

    fn query_index(&self, stage_index: usize, end: bool) -> Result<u32> {
        if stage_index >= self.stages.len() {
            return Err(Error::InvalidInput(format!(
                "WebGPU stage timestamp index {stage_index} exceeds {} stages",
                self.stages.len()
            )));
        }
        let index = stage_index
            .checked_mul(2)
            .and_then(|value| value.checked_add(usize::from(end)))
            .ok_or_else(|| {
                Error::InvalidInput("WebGPU stage timestamp index overflows usize".to_string())
            })?;
        u32::try_from(index).map_err(|_| {
            Error::InvalidInput("WebGPU stage timestamp index exceeds u32".to_string())
        })
    }

    pub(super) fn write_start(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        stage_index: usize,
    ) -> Result<()> {
        encoder.write_timestamp(&self.query_set, self.query_index(stage_index, false)?);
        Ok(())
    }

    pub(super) fn write_end(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        stage_index: usize,
    ) -> Result<()> {
        encoder.write_timestamp(&self.query_set, self.query_index(stage_index, true)?);
        Ok(())
    }

    pub(super) fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.resolve_query_set(
            &self.query_set,
            0..u32::try_from(self.stages.len() * 2).expect("validated timestamp query count"),
            &self.resolve_buffer,
            0,
        );
    }

    pub(super) fn resolve_buffer(&self) -> &wgpu::Buffer {
        &self.resolve_buffer
    }

    pub(super) fn result_bytes(&self) -> usize {
        self.stages.len() * 2 * TIMESTAMP_BYTES
    }

    pub(super) fn emit_bytes(&self, bytes: &[u8]) -> Result<()> {
        let values = pod_slice_from_bytes::<u64>(
            bytes,
            self.stages.len() * 2,
            "WebGPU stage timestamp results",
        )?;
        for (stage, pair) in self.stages.iter().zip(values.chunks_exact(2)) {
            let ticks = pair[1].wrapping_sub(pair[0]);
            let gpu_ms = ticks as f64 * f64::from(self.timestamp_period_ns) * 1.0e-6;
            eprintln!(
                "DBG_WEBGPU_STAGE_TIMESTAMP graph={} stage={} gpu_ms={gpu_ms:.6}",
                self.graph, stage
            );
        }
        Ok(())
    }
}
