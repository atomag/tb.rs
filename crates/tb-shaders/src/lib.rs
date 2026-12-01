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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn registry_has_unique_identities_and_expected_inventory() {
        let kernels: Vec<_> = wgsl_kernels().collect();
        assert_eq!(kernels.len(), 239 + 4 * usize::from(cfg!(feature = "precompiled-shaders")) + 67 * usize::from(cfg!(feature = "wgxtb")));
        let mut identities = std::collections::BTreeSet::new();
        for kernel in kernels {
            assert!(identities.insert((kernel.source_name, kernel.entry_point)));
            assert!(kernel.workgroup_size.into_iter().all(|size| size > 0));
            #[cfg(feature = "precompiled-shaders")]
            assert_eq!(&kernel.spirv[..4], &0x0723_0203u32.to_le_bytes());
        }
    }
}
