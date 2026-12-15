// SPDX-License-Identifier: LGPL-3.0-or-later
//! Unified WebGPU dispersion context sharing one `(wgpu::Device, wgpu::Queue)`
//! across DFT-D3 and DFT-D4 / D4S / revD4 / EEQ2019 compute pipelines.
//!
//! Native builds compile Slang directly to SPIR-V. WebAssembly and builds with
//! `TB_SHADER_TARGET=wgsl` use the checked-in WGSL. With `precompiled-shaders`,
//! both routes produce SPIR-V for the same dispersion pack.

use std::sync::{Arc, OnceLock};

pub(crate) use wgpu::driver_cache;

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

#[cfg(any(tb_native_shaders, feature = "precompiled-shaders"))]
#[path = "../../tb-shaders/spirv.rs"]
pub(crate) mod spirv;

// The pack key is also the file stem. The embedded path must be a compile-time literal.
macro_rules! shader_module {
    ($device:expr, $name:literal, $wgsl:expr $(,)?) => {{
        let device: &wgpu::Device = &$device;
        #[cfg(any(tb_native_shaders, feature = "precompiled-shaders"))]
        let source = {
            #[cfg(feature = "external-shader-pack")]
            let bytes = $crate::webgpu::pack_entry($name).unwrap_or_else(|err| panic!("{err}"));
            #[cfg(not(feature = "external-shader-pack"))]
            let bytes = include_bytes!(concat!(env!("ATOMLI_SHADER_DIR"), "/", $name, ".spv"));
            $crate::webgpu::spirv::source(device, $name, bytes)
        };
        #[cfg(not(any(tb_native_shaders, feature = "precompiled-shaders")))]
        let source = wgpu::ShaderSource::Wgsl($wgsl.into());
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some($name),
            source,
        })
    }};
}
pub(crate) use shader_module;

#[cfg(any(feature = "external-shader-pack", all(test, feature = "precompiled-shaders")))]
mod pack;

static SHADER_DIR_OVERRIDE: std::sync::RwLock<Option<std::path::PathBuf>> =
    std::sync::RwLock::new(None);

/// Override the external dispersion shader pack directory (takes precedence over env vars).
pub fn set_shader_dir_override(path: std::path::PathBuf) {
    if let Ok(mut guard) = SHADER_DIR_OVERRIDE.write() {
        *guard = Some(path);
    }
}

#[cfg(feature = "external-shader-pack")]
fn external_shader_dir() -> Option<std::path::PathBuf> {
    if let Ok(guard) = SHADER_DIR_OVERRIDE.read() {
        if let Some(path) = guard.as_ref() {
            return Some(path.clone());
        }
    }
    std::env::var_os("ATOMLI_DISPERSION_SHADER_DIR")
        .or_else(|| std::env::var_os("DISPERSION_SHADER_PACK_DIR"))
        .map(std::path::PathBuf::from)
}

/// Load the complete validated inventory before constructing any device contexts.
#[cfg(feature = "external-shader-pack")]
pub fn prepare_shader_pack() -> Result<(), String> {
    pack_entry("d3_molecular").map(|_| ())
}

#[cfg(feature = "external-shader-pack")]
pub(crate) fn pack_entry(name: &str) -> Result<&'static [u8], String> {
    struct ParsedPack {
        data: Vec<u8>,
        entries: pack::Ranges,
    }
    impl ParsedPack {
        fn load() -> Result<Self, String> {
            let dir = external_shader_dir().ok_or_else(|| {
                "Dispersion GPU shader pack not configured; run `python -m atomli.shaders download` or set ATOMLI_DISPERSION_SHADER_DIR".to_owned()
            })?;
            let path = dir.join("dispersion-shaders.spvpack");
            let bytes = std::fs::read(&path).map_err(|err| {
                format!(
                    "Failed to read dispersion GPU shader pack '{}': {err}. Install `atomli-dispersion-gpu-vulkan` or `atomli-dispersion-gpu-metal`.",
                    path.display()
                )
            })?;
            let entries = pack::ranges(&bytes)
                .map_err(|err| format!("Invalid dispersion shader pack '{}': {err}", path.display()))?;
            Ok(Self { data: bytes, entries })
        }
    }
    static PACK: OnceLock<&'static ParsedPack> = OnceLock::new();
    static LOAD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let pack = if let Some(pack) = PACK.get() {
        *pack
    } else {
        let _guard = LOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pack) = PACK.get() {
            *pack
        } else {
            let leaked: &'static ParsedPack = Box::leak(Box::new(ParsedPack::load()?));
            let _ = PACK.set(leaked);
            leaked
        }
    };
    let range = pack
        .entries
        .get(name)
        .ok_or_else(|| format!("dispersion shader pack missing entry `{name}`"))?;
    Ok(&pack.data[range.clone()])
}
