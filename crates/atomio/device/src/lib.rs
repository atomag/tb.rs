//! Raw producer buffers shared between electronic producers and field consumers.

/// The snapshot retains the accepted producer generation on its owning device.
#[derive(Debug, Clone)]
pub struct RawDensity {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter: wgpu::AdapterInfo,
    pub device_local_bytes: Option<u64>,
    pub matrices: Vec<wgpu::Buffer>,
    pub nao: usize,
    /// Interleaved high/low words; false denotes native f32 words.
    pub interleaved: bool,
}
