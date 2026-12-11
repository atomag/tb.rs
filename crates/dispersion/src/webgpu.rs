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

/// Resolve precompiled SPIR-V bytes either from embedded `OUT_DIR` files or from
/// the external `ATOMLI_DISPERSION_SHADER_DIR/dispersion-shaders.spvpack` pack.
#[cfg(feature = "precompiled-shaders")]
pub(crate) fn precompiled_spv(name: &str) -> &'static [u8] {
    #[cfg(not(feature = "external-shader-pack"))]
    {
        match name {
            "d3_molecular" => include_bytes!(concat!(env!("OUT_DIR"), "/d3_molecular.spv")),
            "d3_periodic" => include_bytes!(concat!(env!("OUT_DIR"), "/d3_periodic.spv")),
            "d4_standalone" => include_bytes!(concat!(env!("OUT_DIR"), "/d4_standalone.spv")),
            "d4_reference" => include_bytes!(concat!(env!("OUT_DIR"), "/d4_reference.spv")),
            "d4_geometry" => include_bytes!(concat!(env!("OUT_DIR"), "/d4_geometry.spv")),
            "d4_periodic_fast" => include_bytes!(concat!(env!("OUT_DIR"), "/d4_periodic_fast.spv")),
            "d4_eeq2019" => include_bytes!(concat!(env!("OUT_DIR"), "/d4_eeq2019.spv")),
            "d4_eeq_bulk" => include_bytes!(concat!(env!("OUT_DIR"), "/d4_eeq_bulk.spv")),
            other => panic!("unknown dispersion shader: {other}"),
        }
    }
    #[cfg(feature = "external-shader-pack")]
    {
        use std::collections::HashMap;
        struct ParsedPack {
            data: &'static [u8],
            entries: HashMap<String, (usize, usize)>,
        }
        static PACK: OnceLock<Result<ParsedPack, String>> = OnceLock::new();
        let parsed = PACK.get_or_init(|| {
            let dir = std::env::var_os("ATOMLI_DISPERSION_SHADER_DIR")
                .or_else(|| std::env::var_os("DISPERSION_SHADER_PACK_DIR"))
                .map(std::path::PathBuf::from)
                .ok_or_else(|| {
                    "Dispersion GPU shader pack not configured; install `atomli-dispersion-gpu-vulkan` or `atomli-dispersion-gpu-metal` (or `pip install 'atomli-dispersion[vulkan]'` / `'atomli-dispersion[metal]'`), or set ATOMLI_DISPERSION_SHADER_DIR".to_owned()
                })?;
            let path = dir.join("dispersion-shaders.spvpack");
            let bytes = std::fs::read(&path).map_err(|err| {
                format!(
                    "Failed to read dispersion GPU shader pack '{}': {err}. Install `atomli-dispersion-gpu-vulkan` or `atomli-dispersion-gpu-metal`.",
                    path.display()
                )
            })?;
            let delim = bytes
                .windows(2)
                .position(|w| w == b"\n\n")
                .ok_or_else(|| format!("Malformed dispersion shader pack header in '{}'", path.display()))?;
            let data_offset = delim + 2;
            let header = std::str::from_utf8(&bytes[..delim])
                .map_err(|err| format!("Non-UTF-8 dispersion shader pack header: {err}"))?;
            let mut lines = header.lines();
            if lines.next() != Some("DSPVPK01") {
                return Err(format!("Invalid dispersion shader pack magic in '{}'", path.display()));
            }
            let _count: usize = lines
                .next()
                .and_then(|l| l.strip_prefix("count="))
                .ok_or_else(|| "Missing count in dispersion shader pack".to_owned())?
                .parse()
                .map_err(|err| format!("Invalid count in dispersion shader pack: {err}"))?;
            let mut entries = HashMap::new();
            for line in lines {
                let mut parts = line.split('\t');
                let key = parts
                    .next()
                    .ok_or_else(|| "Missing name in dispersion shader pack".to_owned())?;
                let rel: usize = parts
                    .next()
                    .ok_or_else(|| "Missing offset in dispersion shader pack".to_owned())?
                    .parse()
                    .map_err(|err| format!("Invalid offset in dispersion shader pack: {err}"))?;
                let len: usize = parts
                    .next()
                    .ok_or_else(|| "Missing length in dispersion shader pack".to_owned())?
                    .parse()
                    .map_err(|err| format!("Invalid length in dispersion shader pack: {err}"))?;
                let start = data_offset + rel;
                let end = start + len;
                if end > bytes.len() {
                    return Err("Truncated dispersion shader pack payload".to_owned());
                }
                entries.insert(key.to_owned(), (start, end));
            }
            let leaked: &'static [u8] = Box::leak(bytes.into_boxed_slice());
            Ok(ParsedPack { data: leaked, entries })
        });
        let pack = parsed.as_ref().unwrap_or_else(|err| panic!("{err}"));
        let &(start, end) = pack
            .entries
            .get(name)
            .unwrap_or_else(|| panic!("dispersion shader pack missing entry `{name}`"));
        &pack.data[start..end]
    }
}
