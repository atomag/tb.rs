//! Native-f32 SCF primitives and their Slang-authored WebGPU kernels.
//!
//! Canonical shader source lives under `shaders/native_f32/slang`. Cargo embeds
//! checked-in, single-entry WGSL generated from those Slang modules.

#![allow(dead_code, unused_imports)]

mod electronic;
mod geometry_basis;
mod gxtb_charge;
mod gxtb_pair;
mod gxtb_theory;
mod linalg;
mod optimizer;
mod special;
mod webgpu;

pub(crate) use electronic::*;
pub(crate) use geometry_basis::*;
pub(crate) use gxtb_charge::*;
pub(crate) use gxtb_pair::*;
pub(crate) use gxtb_theory::*;
pub(crate) use linalg::*;
pub(crate) use optimizer::*;
pub(crate) use special::*;
pub(crate) use webgpu::*;

/// One checked-in WGSL compute module generated from a canonical Slang entry.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WgslKernelSource {
    pub source_name: &'static str,
    pub canonical_source_name: &'static str,
    pub entry_point: &'static str,
    pub source: &'static str,
    pub workgroup_size: [u32; 3],
}

include!(concat!(env!("OUT_DIR"), "/native_f32_shader_manifest.rs"));

#[cfg(test)]
mod tests;
