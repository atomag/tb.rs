//! Native-f32 SCF primitives and their WebGPU kernels.
//!
//! Existing kernels retain canonical Slang sources with checked-in generated
//! WGSL. New kernels may use canonical direct WGSL under `shaders/native_f32/wgsl`.

#![allow(dead_code, unused_imports)]

mod electronic;
mod geometry_basis;
mod gxtb_acp;
mod gxtb_acp_pipeline;
mod gxtb_charge;
mod gxtb_diatomic;
mod gxtb_eht;
mod gxtb_h0;
mod gxtb_h0_pipeline;
mod gxtb_h1;
mod gxtb_h1_field;
mod gxtb_multipole;
mod gxtb_one_electron;
mod gxtb_pair;
mod gxtb_prepared;
mod gxtb_qvszp;
mod gxtb_scf;
mod gxtb_theory;
mod linalg;
mod optimizer;
mod special;
mod webgpu;

pub(crate) use electronic::*;
pub(crate) use geometry_basis::*;
pub(crate) use gxtb_acp::*;
pub(crate) use gxtb_acp_pipeline::*;
pub(crate) use gxtb_charge::*;
pub(crate) use gxtb_diatomic::*;
pub(crate) use gxtb_eht::*;
pub(crate) use gxtb_h0::*;
pub(crate) use gxtb_h0_pipeline::*;
pub(crate) use gxtb_h1::*;
pub(crate) use gxtb_h1_field::*;
pub(crate) use gxtb_multipole::*;
pub(crate) use gxtb_one_electron::*;
pub(crate) use gxtb_pair::*;
pub(crate) use gxtb_prepared::*;
pub(crate) use gxtb_qvszp::*;
pub(crate) use gxtb_scf::*;
pub(crate) use gxtb_theory::*;
pub(crate) use linalg::*;
pub(crate) use optimizer::*;
pub(crate) use special::*;
pub(crate) use webgpu::*;

/// One checked-in WGSL compute module and its canonical source identity.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WgslKernelSource {
    pub source_name: &'static str,
    pub canonical_source_name: &'static str,
    pub entry_point: &'static str,
    pub source: &'static str,
    pub workgroup_size: [u32; 3],
}

include!(concat!(env!("OUT_DIR"), "/native_f32_shader_manifest.rs"));

const DIRECT_WGSL_KERNELS: &[WgslKernelSource] = &[
    WgslKernelSource {
        source_name: "gxtb_acp_hamiltonian_main.wgsl",
        canonical_source_name: "gxtb_acp_hamiltonian_main.wgsl",
        entry_point: "gxtb_acp_hamiltonian_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_acp_hamiltonian_main.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_acp_hamiltonian_from_weight_output_main.wgsl",
        canonical_source_name: "gxtb_acp_hamiltonian_from_weight_output_main.wgsl",
        entry_point: "gxtb_acp_hamiltonian_from_weight_output_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_acp_hamiltonian_from_weight_output_main.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_acp_weights_main.wgsl",
        canonical_source_name: "gxtb_acp_weights_main.wgsl",
        entry_point: "gxtb_acp_weights_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_acp_weights_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_diatomic_scaled_overlap_main.wgsl",
        canonical_source_name: "gxtb_diatomic_scaled_overlap_main.wgsl",
        entry_point: "gxtb_diatomic_scaled_overlap_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_diatomic_scaled_overlap_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_eht_ao_block_main.wgsl",
        canonical_source_name: "gxtb_eht_ao_block_main.wgsl",
        entry_point: "gxtb_eht_ao_block_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_eht_ao_block_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_eht_ao_from_pair_output_main.wgsl",
        canonical_source_name: "gxtb_eht_ao_from_pair_output_main.wgsl",
        entry_point: "gxtb_eht_ao_from_pair_output_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_eht_ao_from_pair_output_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_h0_packed_scatter_main.wgsl",
        canonical_source_name: "gxtb_h0_packed_scatter_main.wgsl",
        entry_point: "gxtb_h0_packed_scatter_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_h0_packed_scatter_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_h1_binary_field_main.wgsl",
        canonical_source_name: "gxtb_h1_binary_field_main.wgsl",
        entry_point: "gxtb_h1_binary_field_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_h1_binary_field_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_h1_local_centered_from_field_output_main.wgsl",
        canonical_source_name: "gxtb_h1_local_centered_from_field_output_main.wgsl",
        entry_point: "gxtb_h1_local_centered_from_field_output_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_h1_local_centered_from_field_output_main.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_h1_local_centered_raw_main.wgsl",
        canonical_source_name: "gxtb_h1_local_centered_raw_main.wgsl",
        entry_point: "gxtb_h1_local_centered_raw_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_h1_local_centered_raw_main.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_h1_local_centered_symmetrize_main.wgsl",
        canonical_source_name: "gxtb_h1_local_centered_symmetrize_main.wgsl",
        entry_point: "gxtb_h1_local_centered_symmetrize_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_h1_local_centered_symmetrize_main.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_multipole_shell_pair_main.wgsl",
        canonical_source_name: "gxtb_multipole_shell_pair_main.wgsl",
        entry_point: "gxtb_multipole_shell_pair_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_multipole_shell_pair_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_overlap_dipole_dense_shell_pair_main.wgsl",
        canonical_source_name: "gxtb_overlap_dipole_dense_shell_pair_main.wgsl",
        entry_point: "gxtb_overlap_dipole_dense_shell_pair_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_overlap_dipole_dense_shell_pair_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_overlap_shell_pair_main.wgsl",
        canonical_source_name: "gxtb_overlap_shell_pair_main.wgsl",
        entry_point: "gxtb_overlap_shell_pair_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_overlap_shell_pair_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_qvszp_shell_prepare_main.wgsl",
        canonical_source_name: "gxtb_qvszp_shell_prepare_main.wgsl",
        entry_point: "gxtb_qvszp_shell_prepare_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_qvszp_shell_prepare_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_aes_atom_potential_main.wgsl",
        canonical_source_name: "gxtb_aes_atom_potential_main.wgsl",
        entry_point: "gxtb_aes_atom_potential_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_aes_atom_potential_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_scf_fock_main.wgsl",
        canonical_source_name: "gxtb_scf_fock_main.wgsl",
        entry_point: "gxtb_scf_fock_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_scf_fock_main.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_one_electron_sum_main.wgsl",
        canonical_source_name: "gxtb_one_electron_sum_main.wgsl",
        entry_point: "gxtb_one_electron_sum_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_one_electron_sum_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_eht_shell_pair_main.wgsl",
        canonical_source_name: "gxtb_eht_shell_pair_main.wgsl",
        entry_point: "gxtb_eht_shell_pair_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_eht_shell_pair_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
];

pub(crate) fn wgsl_kernels() -> impl Iterator<Item = WgslKernelSource> {
    WGSL_KERNELS
        .iter()
        .chain(DIRECT_WGSL_KERNELS.iter())
        .copied()
}

#[cfg(test)]
mod tests;
