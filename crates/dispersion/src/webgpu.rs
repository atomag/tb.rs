// SPDX-License-Identifier: LGPL-3.0-or-later
//! Unified WebGPU dispersion context sharing one `(wgpu::Device, wgpu::Queue)`
//! across DFT-D3 and DFT-D4 / D4S / revD4 / EEQ2019 compute pipelines.

use std::sync::{Arc, OnceLock};

pub use crate::d3::webgpu::{
    GpuD3, GpuD3Context, GpuD3Result, GpuPeriodicD3, PeriodicGradientConvention,
};
pub use crate::d4::webgpu::{
    AtmCharges, Damping, GpuD4, GpuD4Context, GpuD4Result, Options as GpuD4Options,
    Precision as GpuD4Precision,
};
#[cfg(not(target_arch = "wasm32"))]
pub use crate::d4::webgpu::{EeqEvaluationTiming, EeqGpuD4, GpuEeq2019};

/// Shared device/queue that lazily initializes D3 and D4 compute pipelines on
/// the same physical GPU device so callers can compose D3/D4/EEQ/SCF without
/// opening duplicate devices.
pub struct GpuDispersionContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    d3: OnceLock<Arc<GpuD3Context>>,
    d4: OnceLock<Arc<GpuD4Context>>,
}

impl GpuDispersionContext {
    /// Wrap an existing `(wgpu::Device, wgpu::Queue)` owned by a host engine
    /// (such as MLIP, g-xTB, or QC).
    #[must_use]
    pub fn from_device(device: wgpu::Device, queue: wgpu::Queue) -> Arc<Self> {
        Arc::new(Self {
            device,
            queue,
            d3: OnceLock::new(),
            d4: OnceLock::new(),
        })
    }

    /// Borrow the underlying WGPU device.
    #[must_use]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Borrow the underlying WGPU queue.
    #[must_use]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Lazily build or reuse the D3 pipeline context on this shared device.
    pub fn d3_context(&self) -> Result<Arc<GpuD3Context>, crate::d3::webgpu::GpuError> {
        if let Some(existing) = self.d3.get() {
            return Ok(Arc::clone(existing));
        }
        let created = pollster::block_on(GpuD3Context::from_device(
            self.device.clone(),
            self.queue.clone(),
        ))?;
        Ok(Arc::clone(self.d3.get_or_init(|| created)))
    }

    /// Lazily build or reuse the D4/D4S/revD4/EEQ pipeline context on this shared device.
    pub fn d4_context(&self) -> Result<Arc<GpuD4Context>, crate::d4::webgpu::GpuError> {
        if let Some(existing) = self.d4.get() {
            return Ok(Arc::clone(existing));
        }
        let created = pollster::block_on(GpuD4Context::from_device(
            self.device.clone(),
            self.queue.clone(),
        ))?;
        Ok(Arc::clone(self.d4.get_or_init(|| created)))
    }
}
