//! Independently compiled shader catalog, with no device or theory dependencies.
//!
//! Canonical source files keep their established paths under `tb/shaders` and
//! `dftd4/src/shaders`. This crate exclusively owns their validation and registry.

/// One compute entry and its canonical source identity.
#[derive(Debug, Clone, Copy)]
pub struct WgslKernelSource {
    /// Name used by the runtime module cache.
    pub source_name: &'static str,
    /// Canonical authored source name.
    pub canonical_source_name: &'static str,
    /// Compute entry point name.
    pub entry_point: &'static str,
    /// Expanded WGSL for direct-source builds.
    #[cfg(not(feature = "precompiled-shaders"))]
    pub source: &'static str,
    /// Entry-specific SPIR-V for source-free builds.
    #[cfg(feature = "precompiled-shaders")]
    pub spirv: &'static [u8],
    /// Validated workgroup dimensions.
    pub workgroup_size: [u32; 3],
}

include!(concat!(env!("OUT_DIR"), "/shader_catalog.rs"));

/// Iterate over the validated build-mode-specific kernel inventory.
pub fn wgsl_kernels() -> impl Iterator<Item = WgslKernelSource> {
    KERNELS.iter().copied()
}

