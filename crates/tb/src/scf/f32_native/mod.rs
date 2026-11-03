//! Native-f32 SCF primitives and their WebGPU kernels.
//!
//! Existing kernels retain canonical Slang sources with checked-in generated
//! WGSL. New kernels may use canonical direct WGSL under `shaders/native_f32/wgsl`.

#![allow(dead_code, unused_imports)]

#[cfg(test)]
mod electronic;
mod geometry_basis;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_acp.rs"]
mod gxtb_acp;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_acp_pipeline.rs"]
mod gxtb_acp_pipeline;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_charge.rs"]
mod gxtb_charge;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_diatomic.rs"]
mod gxtb_diatomic;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_eht.rs"]
mod gxtb_eht;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_h0.rs"]
mod gxtb_h0;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_h0_pipeline.rs"]
mod gxtb_h0_pipeline;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_h1.rs"]
mod gxtb_h1;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_h1_field.rs"]
mod gxtb_h1_field;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_multipole.rs"]
mod gxtb_multipole;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_one_electron.rs"]
mod gxtb_one_electron;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_pair.rs"]
mod gxtb_pair;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_prepared.rs"]
mod gxtb_prepared;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_qvszp.rs"]
mod gxtb_qvszp;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_scf.rs"]
mod gxtb_scf;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_theory.rs"]
mod gxtb_theory;
mod linalg;
#[cfg(test)]
mod optimizer;
mod special;
mod webgpu;

#[cfg(test)]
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
#[cfg(test)]
pub(crate) use optimizer::*;
pub(crate) use special::*;
pub(crate) use webgpu::*;

/// One native-f32 compute module and its canonical source identity.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WgslKernelSource {
    pub source_name: &'static str,
    pub canonical_source_name: &'static str,
    pub entry_point: &'static str,
    #[cfg(not(feature = "precompiled-shaders"))]
    pub source: &'static str,
    #[cfg(feature = "precompiled-shaders")]
    pub spirv: &'static [u8],
    pub workgroup_size: [u32; 3],
}

#[cfg(not(feature = "precompiled-shaders"))]
include!(concat!(env!("OUT_DIR"), "/native_f32_shader_manifest.rs"));
#[cfg(not(feature = "precompiled-shaders"))]
include!(concat!(env!("OUT_DIR"), "/revgxtb_shader_manifest.rs"));
#[cfg(feature = "precompiled-shaders")]
include!(concat!(env!("OUT_DIR"), "/native_f32_spirv_manifest.rs"));

#[cfg(not(feature = "precompiled-shaders"))]
const DIRECT_WGSL_KERNELS: &[WgslKernelSource] = &[
    WgslKernelSource { source_name: "gxtb_response_matmul_main.wgsl", canonical_source_name: "gxtb_response_matmul_main.wgsl", entry_point: "revgxtb_grid_reduce_main", source: include_str!("../../../shaders/native_f32/wgsl/gxtb_response_matmul_main.wgsl"), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_matmul_main.wgsl", canonical_source_name: "gxtb_response_matmul_main.wgsl", entry_point: "revgxtb_vv10_sum_main", source: include_str!("../../../shaders/native_f32/wgsl/gxtb_response_matmul_main.wgsl"), workgroup_size: [32,1,1] },
    WgslKernelSource { source_name: "gxtb_response_matmul_main.wgsl", canonical_source_name: "gxtb_response_matmul_main.wgsl", entry_point: "revgxtb_matmul_main", source: include_str!("../../../shaders/native_f32/wgsl/gxtb_response_matmul_main.wgsl"), workgroup_size: [8,8,1] },
    WgslKernelSource { source_name: "gxtb_response_matmul_main.wgsl", canonical_source_name: "gxtb_response_matmul_main.wgsl", entry_point: "revgxtb_grid_density_main", source: include_str!("../../../shaders/native_f32/wgsl/gxtb_response_matmul_main.wgsl"), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_matmul_main.wgsl", canonical_source_name: "gxtb_response_matmul_main.wgsl", entry_point: "revgxtb_grid_weight_main", source: include_str!("../../../shaders/native_f32/wgsl/gxtb_response_matmul_main.wgsl"), workgroup_size: [8,8,1] },
    WgslKernelSource { source_name: "gxtb_bloch_exchange.wgsl", canonical_source_name: "gxtb_bloch_exchange.wgsl", entry_point: "gxtb_bloch_algebra_main", source: include_str!("../../../shaders/native_f32/wgsl/gxtb_bloch_exchange.wgsl"), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_bloch_exchange.wgsl", canonical_source_name: "gxtb_bloch_exchange.wgsl", entry_point: "gxtb_bloch_transform_main", source: include_str!("../../../shaders/native_f32/wgsl/gxtb_bloch_exchange.wgsl"), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_acp.wgsl", canonical_source_name: "gxtb_response_acp.wgsl", entry_point: "gxtb_response_acp_project_main", source: include_str!("../../../shaders/native_f32/wgsl/gxtb_response_acp.wgsl"), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_acp.wgsl", canonical_source_name: "gxtb_response_acp.wgsl", entry_point: "gxtb_response_acp_contract_main", source: include_str!("../../../shaders/native_f32/wgsl/gxtb_response_acp.wgsl"), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_aes_higher.wgsl", canonical_source_name: "gxtb_response_aes_higher.wgsl", entry_point: "gxtb_response_aes_higher_main", source: include_str!("../../../shaders/native_f32/wgsl/gxtb_response_aes_higher.wgsl"), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "occupied_stationarity.wgsl", canonical_source_name: "occupied_stationarity.wgsl", entry_point: "occupied_products_main", source: include_str!("../../../shaders/native_f32/wgsl/occupied_stationarity.wgsl"), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "occupied_stationarity.wgsl", canonical_source_name: "occupied_stationarity.wgsl", entry_point: "occupied_projection_main", source: include_str!("../../../shaders/native_f32/wgsl/occupied_stationarity.wgsl"), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "occupied_stationarity.wgsl", canonical_source_name: "occupied_stationarity.wgsl", entry_point: "occupied_residual_main", source: include_str!("../../../shaders/native_f32/wgsl/occupied_stationarity.wgsl"), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "occupied_stationarity.wgsl", canonical_source_name: "occupied_stationarity.wgsl", entry_point: "occupied_residual_reduce_main", source: include_str!("../../../shaders/native_f32/wgsl/occupied_stationarity.wgsl"), workgroup_size: [256,1,1] },
    WgslKernelSource { source_name: "occupied_stationarity.wgsl", canonical_source_name: "occupied_stationarity.wgsl", entry_point: "occupied_weighted_factor_main", source: include_str!("../../../shaders/native_f32/wgsl/occupied_stationarity.wgsl"), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "occupied_stationarity.wgsl", canonical_source_name: "occupied_stationarity.wgsl", entry_point: "occupied_weighted_density_main", source: include_str!("../../../shaders/native_f32/wgsl/occupied_stationarity.wgsl"), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_h0_topology.wgsl", canonical_source_name: "gxtb_response_h0_topology.wgsl", entry_point: "gxtb_response_h0_topology_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_h0_topology.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_adjoint_pack.wgsl", canonical_source_name: "gxtb_response_adjoint_pack.wgsl", entry_point: "gxtb_response_basis_cn_pack_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_adjoint_pack.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_adjoint_pack.wgsl", canonical_source_name: "gxtb_response_adjoint_pack.wgsl", entry_point: "gxtb_response_anisotropy_pack_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_adjoint_pack.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_d4_topology.wgsl", canonical_source_name: "gxtb_response_d4_topology.wgsl", entry_point: "gxtb_response_d4_topology_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_d4_topology.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_d4_gather.wgsl", canonical_source_name: "gxtb_response_d4_gather.wgsl", entry_point: "gxtb_response_d4_gather_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_d4_gather.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_d4_group_gather.wgsl", canonical_source_name: "gxtb_response_d4_group_gather.wgsl", entry_point: "gxtb_response_d4_group_gather_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_d4_group_gather.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_cn_topology.wgsl", canonical_source_name: "gxtb_response_cn_topology.wgsl", entry_point: "gxtb_response_cn_topology_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_cn_topology.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_cn_sigma.wgsl", canonical_source_name: "gxtb_response_cn_sigma.wgsl", entry_point: "gxtb_response_cn_sigma_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_cn_sigma.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_adjoint_pack.wgsl", canonical_source_name: "gxtb_response_adjoint_pack.wgsl", entry_point: "gxtb_response_adjoint_pack_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_adjoint_pack.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_state_pack.wgsl", canonical_source_name: "gxtb_response_state_pack.wgsl", entry_point: "gxtb_response_shell_pack_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_state_pack.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_state_pack.wgsl", canonical_source_name: "gxtb_response_state_pack.wgsl", entry_point: "gxtb_response_state_pack_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_state_pack.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_qvszp.wgsl", canonical_source_name: "gxtb_response_qvszp.wgsl", entry_point: "gxtb_response_qvszp_prepare_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_qvszp.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_qvszp.wgsl", canonical_source_name: "gxtb_response_qvszp.wgsl", entry_point: "gxtb_response_qvszp_reverse_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_qvszp.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_incidence.wgsl", canonical_source_name: "gxtb_response_incidence.wgsl", entry_point: "gxtb_response_incidence_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_incidence.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_h0_contract.wgsl", canonical_source_name: "gxtb_response_h0_contract.wgsl", entry_point: "gxtb_response_h0_contract_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_h0_contract.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_h0_contract.wgsl", canonical_source_name: "gxtb_response_h0_contract.wgsl", entry_point: "gxtb_response_h0_onsite_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_h0_contract.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_h0_gather.wgsl", canonical_source_name: "gxtb_response_h0_gather.wgsl", entry_point: "gxtb_response_h0_gather_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_h0_gather.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_diatomic.wgsl", canonical_source_name: "gxtb_response_diatomic.wgsl", entry_point: "gxtb_response_diatomic_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_diatomic.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_integrals.wgsl", canonical_source_name: "gxtb_response_integrals.wgsl", entry_point: "gxtb_response_integral_cartesian_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_integrals.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_integrals.wgsl", canonical_source_name: "gxtb_response_integrals.wgsl", entry_point: "gxtb_response_integral_spherical_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_integrals.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_eeqbc.wgsl", canonical_source_name: "gxtb_response_eeqbc.wgsl", entry_point: "gxtb_eeqbc_descriptors_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_eeqbc.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_eeqbc.wgsl", canonical_source_name: "gxtb_response_eeqbc.wgsl", entry_point: "gxtb_eeqbc_couplings_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_eeqbc.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_eeqbc.wgsl", canonical_source_name: "gxtb_response_eeqbc.wgsl", entry_point: "gxtb_eeqbc_system_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_eeqbc.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_eeqbc.wgsl", canonical_source_name: "gxtb_response_eeqbc.wgsl", entry_point: "gxtb_response_eeqbc_reverse_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_eeqbc.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_eeqbc.wgsl", canonical_source_name: "gxtb_response_eeqbc.wgsl", entry_point: "gxtb_response_eeqbc_cn_reverse_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_eeqbc.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_dense_lu.wgsl", canonical_source_name: "gxtb_response_dense_lu.wgsl", entry_point: "gxtb_response_lu_copy_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_dense_lu.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_dense_lu.wgsl", canonical_source_name: "gxtb_response_dense_lu.wgsl", entry_point: "gxtb_response_lu_pivot_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_dense_lu.wgsl")), workgroup_size: [64,1,1] },
    WgslKernelSource { source_name: "gxtb_response_dense_lu.wgsl", canonical_source_name: "gxtb_response_dense_lu.wgsl", entry_point: "gxtb_response_lu_update_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_dense_lu.wgsl")), workgroup_size: [8,8,1] },
    WgslKernelSource { source_name: "gxtb_response_dense_lu.wgsl", canonical_source_name: "gxtb_response_dense_lu.wgsl", entry_point: "gxtb_response_lu_solve_main", source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_dense_lu.wgsl")), workgroup_size: [64,1,1] },

    WgslKernelSource {
        source_name: "gxtb_response_aes.wgsl", canonical_source_name: "gxtb_response_aes.wgsl",
        entry_point: "gxtb_response_aes_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_aes.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_tb.wgsl", canonical_source_name: "gxtb_response_tb.wgsl",
        entry_point: "gxtb_response_tb12_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_tb.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_tb.wgsl", canonical_source_name: "gxtb_response_tb.wgsl",
        entry_point: "gxtb_response_tb3_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_tb.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_tb.wgsl", canonical_source_name: "gxtb_response_tb.wgsl",
        entry_point: "gxtb_response_tb1_onsite_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_tb.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_d4_factors.wgsl",
        canonical_source_name: "gxtb_response_d4_factors.wgsl",
        entry_point: "gxtb_response_d4_weights_main",
        source: dftd4::shaders::REFERENCE,
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_d4_factors.wgsl",
        canonical_source_name: "gxtb_response_d4_factors.wgsl",
        entry_point: "gxtb_response_d4_c6_main",
        source: dftd4::shaders::REFERENCE,
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_d4_geometry.wgsl",
        canonical_source_name: "gxtb_response_d4_geometry.wgsl",
        entry_point: "gxtb_response_d4_pair_main",
        source: dftd4::shaders::GEOMETRY,
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_d4_geometry.wgsl",
        canonical_source_name: "gxtb_response_d4_geometry.wgsl",
        entry_point: "gxtb_response_d4_atm_main",
        source: dftd4::shaders::GEOMETRY,
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_geometry_pairs.wgsl",
        canonical_source_name: "gxtb_response_geometry_pairs.wgsl",
        entry_point: "gxtb_response_repulsion_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_geometry_pairs.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_geometry_pairs.wgsl",
        canonical_source_name: "gxtb_response_geometry_pairs.wgsl",
        entry_point: "gxtb_response_cn_reverse_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_geometry_pairs.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_geometry_pairs.wgsl",
        canonical_source_name: "gxtb_response_geometry_pairs.wgsl",
        entry_point: "gxtb_response_h0_anisotropy_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_geometry_pairs.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_matrix_sources_main.wgsl",
        canonical_source_name: "gxtb_response_matrix_sources_main.wgsl",
        entry_point: "gxtb_response_matrix_sources_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_matrix_sources_main.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_state_sources_main.wgsl",
        canonical_source_name: "gxtb_response_state_sources_main.wgsl",
        entry_point: "gxtb_response_state_sources_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_state_sources_main.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_matmul_main.wgsl",
        canonical_source_name: "gxtb_response_matmul_main.wgsl",
        entry_point: "gxtb_response_matmul_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_matmul_main.wgsl")),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_exchange_copy_main.wgsl",
        canonical_source_name: "gxtb_response_exchange_copy_main.wgsl",
        entry_point: "gxtb_response_exchange_copy_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_exchange_copy_main.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_exchange_sources_main.wgsl",
        canonical_source_name: "gxtb_response_exchange_sources_main.wgsl",
        entry_point: "gxtb_response_exchange_sources_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_exchange_sources_main.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_exchange_combine_main.wgsl",
        canonical_source_name: "gxtb_response_exchange_combine_main.wgsl",
        entry_point: "gxtb_response_exchange_combine_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_exchange_combine_main.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_exchange_finish_main.wgsl",
        canonical_source_name: "gxtb_response_exchange_finish_main.wgsl",
        entry_point: "gxtb_response_exchange_finish_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_exchange_finish_main.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_response_exchange_finish_main.wgsl",
        canonical_source_name: "gxtb_response_exchange_finish_main.wgsl",
        entry_point: "gxtb_exchange_gamma_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_response_exchange_finish_main.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_resident_response_contract_main.wgsl",
        canonical_source_name: "gxtb_resident_response_contract_main.wgsl",
        entry_point: "gxtb_resident_response_contract_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/gxtb_resident_response_contract_main.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_overlap_dipole_dense_shell_pair_main.wgsl",
        canonical_source_name: "gxtb_overlap_dipole_dense_shell_pair_main.wgsl",
        entry_point: "gxtb_periodic_multipole_h1_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_overlap_dipole_dense_shell_pair_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_overlap_dipole_dense_shell_pair_main.wgsl",
        canonical_source_name: "gxtb_overlap_dipole_dense_shell_pair_main.wgsl",
        entry_point: "gxtb_periodic_h0_h1_sum_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_overlap_dipole_dense_shell_pair_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_periodic_h0_accumulate_main.wgsl",
        canonical_source_name: "gxtb_periodic_h0_accumulate_main.wgsl",
        entry_point: "gxtb_periodic_h0_accumulate_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_periodic_h0_accumulate_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_periodic_aes_static_main.wgsl",
        canonical_source_name: "gxtb_periodic_aes_static_main.wgsl",
        entry_point: "gxtb_periodic_aes_static_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_periodic_aes_static_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_periodic_tb_static_main.wgsl",
        canonical_source_name: "gxtb_periodic_tb_static_main.wgsl",
        entry_point: "gxtb_periodic_tb2_static_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_periodic_tb_static_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_periodic_tb_static_main.wgsl",
        canonical_source_name: "gxtb_periodic_tb_static_main.wgsl",
        entry_point: "gxtb_periodic_tb1_static_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_periodic_tb_static_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_periodic_tb3_static_main.wgsl",
        canonical_source_name: "gxtb_periodic_tb3_static_main.wgsl",
        entry_point: "gxtb_periodic_tb3_static_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_periodic_tb3_static_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_ov_certificate.wgsl",
        canonical_source_name: "spectral_terminal_ov_certificate.wgsl",
        entry_point: "spectral_terminal_fc_virtual_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_terminal_ov_certificate.wgsl"
        )),
        workgroup_size: [16, 16, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_ov_certificate.wgsl",
        canonical_source_name: "spectral_terminal_ov_certificate.wgsl",
        entry_point: "spectral_terminal_ov_max_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_terminal_ov_certificate.wgsl"
        )),
        workgroup_size: [16, 16, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_stationarity.wgsl",
        canonical_source_name: "spectral_terminal_stationarity.wgsl",
        entry_point: "spectral_terminal_stationarity_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_terminal_stationarity.wgsl"
        )),
        workgroup_size: [16, 16, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_multisecant.wgsl",
        canonical_source_name: "spectral_terminal_multisecant.wgsl",
        entry_point: "spectral_terminal_multisecant_tangent_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/spectral_terminal_multisecant.wgsl")),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_multisecant.wgsl",
        canonical_source_name: "spectral_terminal_multisecant.wgsl",
        entry_point: "spectral_terminal_multisecant_reduce_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/spectral_terminal_multisecant.wgsl")),
        workgroup_size: [128, 1, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_multisecant.wgsl",
        canonical_source_name: "spectral_terminal_multisecant.wgsl",
        entry_point: "spectral_terminal_multisecant_scale_main",
        source: include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/native_f32/wgsl/spectral_terminal_multisecant.wgsl")),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_secant.wgsl",
        canonical_source_name: "spectral_terminal_secant.wgsl",
        entry_point: "spectral_terminal_secant_tangent_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_terminal_secant.wgsl"
        )),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_secant.wgsl",
        canonical_source_name: "spectral_terminal_secant.wgsl",
        entry_point: "spectral_terminal_secant_reduce_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_terminal_secant.wgsl"
        )),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_secant.wgsl",
        canonical_source_name: "spectral_terminal_secant.wgsl",
        entry_point: "spectral_terminal_secant_scale_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_terminal_secant.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_invariants.wgsl",
        canonical_source_name: "spectral_terminal_invariants.wgsl",
        entry_point: "spectral_terminal_invariants_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_terminal_invariants.wgsl"
        )),
        workgroup_size: [16, 16, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_certificate.wgsl",
        canonical_source_name: "spectral_terminal_certificate.wgsl",
        entry_point: "spectral_terminal_residual_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_terminal_certificate.wgsl"
        )),
        workgroup_size: [16, 16, 1],
    },
    WgslKernelSource {
        source_name: "spectral_ao_stationarity.wgsl",
        canonical_source_name: "spectral_ao_stationarity.wgsl",
        entry_point: "spectral_ao_stationarity_product_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_ao_stationarity.wgsl"
        )),
        workgroup_size: [16, 16, 1],
    },
    WgslKernelSource {
        source_name: "spectral_ao_stationarity.wgsl",
        canonical_source_name: "spectral_ao_stationarity.wgsl",
        entry_point: "spectral_ao_stationarity_reduce_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_ao_stationarity.wgsl"
        )),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "spectral_canonical_check.wgsl",
        canonical_source_name: "spectral_canonical_check.wgsl",
        entry_point: "spectral_canonical_check_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_canonical_check.wgsl"
        )),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "spectral_block_canonical.wgsl",
        canonical_source_name: "spectral_block_canonical.wgsl",
        entry_point: "spectral_block_fc_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_block_canonical.wgsl"
        )),
        workgroup_size: [16, 16, 1],
    },
    WgslKernelSource {
        source_name: "spectral_block_canonical.wgsl",
        canonical_source_name: "spectral_block_canonical.wgsl",
        entry_point: "spectral_block_project_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_block_canonical.wgsl"
        )),
        workgroup_size: [16, 16, 1],
    },
    WgslKernelSource {
        source_name: "spectral_block_canonical.wgsl",
        canonical_source_name: "spectral_block_canonical.wgsl",
        entry_point: "spectral_block_rotate_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_block_canonical.wgsl"
        )),
        workgroup_size: [16, 16, 1],
    },
    WgslKernelSource {
        source_name: "spectral_block_canonical.wgsl",
        canonical_source_name: "spectral_block_canonical.wgsl",
        entry_point: "spectral_block_guard_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_block_canonical.wgsl"
        )),
        workgroup_size: [1, 1, 1],
    },
    WgslKernelSource {
        source_name: "spectral_block_canonical.wgsl",
        canonical_source_name: "spectral_block_canonical.wgsl",
        entry_point: "spectral_block_copy_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_block_canonical.wgsl"
        )),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_control.wgsl",
        canonical_source_name: "spectral_terminal_control.wgsl",
        entry_point: "spectral_terminal_start_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_terminal_control.wgsl"
        )),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_control.wgsl",
        canonical_source_name: "spectral_terminal_control.wgsl",
        entry_point: "spectral_terminal_check_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_terminal_control.wgsl"
        )),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_control.wgsl",
        canonical_source_name: "spectral_terminal_control.wgsl",
        entry_point: "spectral_terminal_accept_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_terminal_control.wgsl"
        )),
        workgroup_size: [1, 1, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_diagonal.wgsl",
        canonical_source_name: "spectral_terminal_diagonal.wgsl",
        entry_point: "spectral_terminal_diagonal_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_terminal_diagonal.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "density_compensated_main.wgsl",
        canonical_source_name: "density_compensated_main.wgsl",
        entry_point: "density_compensated_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/density_compensated_main.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "density_compensated_rollover_main.wgsl",
        canonical_source_name: "density_compensated_rollover_main.wgsl",
        entry_point: "density_compensated_rollover_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/density_compensated_rollover_main.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "spectral_metric_repair.wgsl",
        canonical_source_name: "spectral_metric_repair.wgsl",
        entry_point: "spectral_rayleigh_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_metric_repair.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "spectral_metric_repair.wgsl",
        canonical_source_name: "spectral_metric_repair.wgsl",
        entry_point: "spectral_metric_product_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_metric_repair.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "spectral_metric_repair.wgsl",
        canonical_source_name: "spectral_metric_repair.wgsl",
        entry_point: "spectral_metric_error_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_metric_repair.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "spectral_metric_repair.wgsl",
        canonical_source_name: "spectral_metric_repair.wgsl",
        entry_point: "spectral_metric_correct_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_metric_repair.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_frame.wgsl",
        canonical_source_name: "spectral_terminal_frame.wgsl",
        entry_point: "spectral_terminal_frame_metric_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_terminal_frame.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_frame.wgsl",
        canonical_source_name: "spectral_terminal_frame.wgsl",
        entry_point: "spectral_terminal_frame_materialize_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_terminal_frame.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "spectral_terminal_frame.wgsl",
        canonical_source_name: "spectral_terminal_frame.wgsl",
        entry_point: "spectral_terminal_frame_copy_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/spectral_terminal_frame.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "block_jacobi_init_main.wgsl",
        canonical_source_name: "block_jacobi_init_main.wgsl",
        entry_point: "block_jacobi_init_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/block_jacobi_init_main.wgsl"
        )),
        workgroup_size: [128, 1, 1],
    },
    WgslKernelSource {
        source_name: "block_jacobi_rotation_main.wgsl",
        canonical_source_name: "block_jacobi_rotation_main.wgsl",
        entry_point: "block_jacobi_rotation_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/block_jacobi_rotation_main.wgsl"
        )),
        workgroup_size: [128, 1, 1],
    },
    WgslKernelSource {
        source_name: "block_jacobi_right_main.wgsl",
        canonical_source_name: "block_jacobi_right_main.wgsl",
        entry_point: "block_jacobi_right_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/block_jacobi_right_main.wgsl"
        )),
        workgroup_size: [128, 1, 1],
    },
    WgslKernelSource {
        source_name: "block_jacobi_left_main.wgsl",
        canonical_source_name: "block_jacobi_left_main.wgsl",
        entry_point: "block_jacobi_left_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/block_jacobi_left_main.wgsl"
        )),
        workgroup_size: [128, 1, 1],
    },
    WgslKernelSource {
        source_name: "block_jacobi_norm_main.wgsl",
        canonical_source_name: "block_jacobi_norm_main.wgsl",
        entry_point: "block_jacobi_norm_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/block_jacobi_norm_main.wgsl"
        )),
        workgroup_size: [128, 1, 1],
    },
    WgslKernelSource {
        source_name: "block_jacobi_control_main.wgsl",
        canonical_source_name: "block_jacobi_control_main.wgsl",
        entry_point: "block_jacobi_control_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/block_jacobi_control_main.wgsl"
        )),
        workgroup_size: [128, 1, 1],
    },
    WgslKernelSource {
        source_name: "block_jacobi_sort_main.wgsl",
        canonical_source_name: "block_jacobi_sort_main.wgsl",
        entry_point: "block_jacobi_sort_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/block_jacobi_sort_main.wgsl"
        )),
        workgroup_size: [128, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_kfock_energy_pair_main.wgsl",
        canonical_source_name: "gxtb_kfock_energy_pair_main.wgsl",
        entry_point: "gxtb_kfock_energy_pair_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_energy_pair_main.wgsl"
        )),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_kfock_scalar_response_local_main.wgsl",
        canonical_source_name: "gxtb_kfock_scalar_response_local_main.wgsl",
        entry_point: "gxtb_kfock_scalar_response_local_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_scalar_response_local_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "transpose_left_matmul_tiled_main.wgsl",
        canonical_source_name: "transpose_left_matmul_tiled_main.wgsl",
        entry_point: "transpose_left_matmul_tiled_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/transpose_left_matmul_tiled_main.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_resident_classical_main.wgsl",
        canonical_source_name: "gxtb_resident_classical_main.wgsl",
        entry_point: "gxtb_resident_classical_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_resident_classical_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_resident_classical_main.wgsl",
        canonical_source_name: "gxtb_resident_classical_main.wgsl",
        entry_point: "gxtb_resident_final_energy_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_resident_classical_main.wgsl"
        )),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_resident_d4_main.wgsl",
        canonical_source_name: "gxtb_resident_d4_main.wgsl",
        entry_point: "gxtb_resident_d4_main",
        source: dftd4::shaders::RESIDENT,
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_repulsion_matrix_main.wgsl",
        canonical_source_name: "gxtb_repulsion_matrix_main.wgsl",
        entry_point: "gxtb_repulsion_matrix_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_repulsion_matrix_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_resident_repulsion_main.wgsl",
        canonical_source_name: "gxtb_resident_repulsion_main.wgsl",
        entry_point: "gxtb_resident_repulsion_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_resident_repulsion_main.wgsl"
        )),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_resident_potential_energy_reduce_main.wgsl",
        canonical_source_name: "gxtb_resident_potential_energy_reduce_main.wgsl",
        entry_point: "gxtb_resident_potential_energy_reduce_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_resident_potential_energy_reduce_main.wgsl"
        )),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_resident_total_energy_reduce_main.wgsl",
        canonical_source_name: "gxtb_resident_total_energy_reduce_main.wgsl",
        entry_point: "gxtb_resident_total_energy_reduce_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_resident_total_energy_reduce_main.wgsl"
        )),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "lowdin_metric_main.wgsl",
        canonical_source_name: "lowdin_metric_main.wgsl",
        entry_point: "lowdin_metric_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/lowdin_metric_main.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "lowdin_refine_main.wgsl",
        canonical_source_name: "lowdin_refine_main.wgsl",
        entry_point: "lowdin_refine_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/lowdin_refine_main.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "lowdin_main.wgsl",
        canonical_source_name: "lowdin_main.wgsl",
        entry_point: "lowdin_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/lowdin_main.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_resident_scf_handoff_main.wgsl",
        canonical_source_name: "gxtb_resident_scf_handoff_main.wgsl",
        entry_point: "gxtb_resident_scf_handoff_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_resident_scf_handoff_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_resident_scf_control_main.wgsl",
        canonical_source_name: "gxtb_resident_scf_control_main.wgsl",
        entry_point: "gxtb_resident_scf_control_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_resident_scf_control_main.wgsl"
        )),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_kfock_coefficients_resident_main.wgsl",
        canonical_source_name: "gxtb_kfock_coefficients_resident_main.wgsl",
        entry_point: "gxtb_kfock_coefficients_resident_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_coefficients_resident_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "resident_fock_diis_main.wgsl",
        canonical_source_name: "resident_fock_diis_main.wgsl",
        entry_point: "resident_fock_diis_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/resident_fock_diis_main.wgsl"
        )),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_h0_onsite_main.wgsl",
        canonical_source_name: "gxtb_h0_onsite_main.wgsl",
        entry_point: "gxtb_h0_onsite_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_h0_onsite_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_resident_final_atom_scalar_main.wgsl",
        canonical_source_name: "gxtb_resident_final_atom_scalar_main.wgsl",
        entry_point: "gxtb_resident_final_atom_scalar_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_resident_final_atom_scalar_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_scf_shell_potential_resident_main.wgsl",
        canonical_source_name: "gxtb_scf_shell_potential_resident_main.wgsl",
        entry_point: "gxtb_scf_shell_potential_resident_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_scf_shell_potential_resident_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_scf_periodic_atom_potential_main.wgsl",
        canonical_source_name: "gxtb_scf_periodic_atom_potential_main.wgsl",
        entry_point: "gxtb_scf_periodic_atom_potential_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_scf_periodic_atom_potential_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_scf_atom_potential_resident_main.wgsl",
        canonical_source_name: "gxtb_scf_atom_potential_resident_main.wgsl",
        entry_point: "gxtb_scf_atom_potential_resident_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_scf_atom_potential_resident_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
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
        source_name: "gxtb_h1_anisotropy_field_main.wgsl",
        canonical_source_name: "gxtb_h1_anisotropy_field_main.wgsl",
        entry_point: "gxtb_h1_anisotropy_field_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_h1_anisotropy_field_main.wgsl"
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
        source_name: "gxtb_overlap_shell_pair_positions_main.wgsl",
        canonical_source_name: "gxtb_overlap_shell_pair_positions_main.wgsl",
        entry_point: "gxtb_overlap_shell_pair_positions_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_overlap_shell_pair_positions_main.wgsl"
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
        source_name: "gxtb_scf_fock_small_main.wgsl",
        canonical_source_name: "gxtb_scf_fock_small_main.wgsl",
        entry_point: "gxtb_scf_fock_small_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_scf_fock_small_main.wgsl"
        )),
        workgroup_size: [16, 8, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_scf_atom_potential_fused_main.wgsl",
        canonical_source_name: "gxtb_scf_atom_potential_fused_main.wgsl",
        entry_point: "gxtb_scf_atom_potential_fused_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_scf_atom_potential_fused_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_scf_shell_potential_fused_main.wgsl",
        canonical_source_name: "gxtb_scf_shell_potential_fused_main.wgsl",
        entry_point: "gxtb_scf_shell_potential_fused_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_scf_shell_potential_fused_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_scf_method_shell_pack_main.wgsl",
        canonical_source_name: "gxtb_scf_method_shell_pack_main.wgsl",
        entry_point: "gxtb_scf_method_shell_pack_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_scf_method_shell_pack_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_scf_shell_combine_main.wgsl",
        canonical_source_name: "gxtb_scf_shell_combine_main.wgsl",
        entry_point: "gxtb_scf_shell_combine_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_scf_shell_combine_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_scf_atom_combine_main.wgsl",
        canonical_source_name: "gxtb_scf_atom_combine_main.wgsl",
        entry_point: "gxtb_scf_atom_combine_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_scf_atom_combine_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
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
        source_name: "gxtb_kfock_source_matmul_main.wgsl",
        canonical_source_name: "gxtb_kfock_source_matmul_main.wgsl",
        entry_point: "gxtb_kfock_source_matmul_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_source_matmul_main.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "square_matmul_tiled_main.wgsl",
        canonical_source_name: "square_matmul_tiled_main.wgsl",
        entry_point: "square_matmul_tiled_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/square_matmul_tiled_main.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "square_matmul_tiled_16x8_main.wgsl",
        canonical_source_name: "square_matmul_tiled_16x8_main.wgsl",
        entry_point: "square_matmul_tiled_16x8_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/square_matmul_tiled_16x8_main.wgsl"
        )),
        workgroup_size: [16, 8, 1],
    },
    WgslKernelSource {
        source_name: "square_matmul_tiled_16x16_main.wgsl",
        canonical_source_name: "square_matmul_tiled_16x16_main.wgsl",
        entry_point: "square_matmul_tiled_16x16_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/square_matmul_tiled_16x16_main.wgsl"
        )),
        workgroup_size: [16, 16, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_scf_kfock_combine_main.wgsl",
        canonical_source_name: "gxtb_scf_kfock_combine_main.wgsl",
        entry_point: "gxtb_scf_kfock_combine_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_scf_kfock_combine_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_kfock_hadamard_direct_main.wgsl",
        canonical_source_name: "gxtb_kfock_hadamard_direct_main.wgsl",
        entry_point: "gxtb_kfock_hadamard_direct_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_hadamard_direct_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_kfock_source_vectors_direct_main.wgsl",
        canonical_source_name: "gxtb_kfock_source_vectors_direct_main.wgsl",
        entry_point: "gxtb_kfock_source_vectors_direct_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_source_vectors_direct_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_kfock_onsite_vectors_direct_main.wgsl",
        canonical_source_name: "gxtb_kfock_onsite_vectors_direct_main.wgsl",
        entry_point: "gxtb_kfock_onsite_vectors_direct_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_onsite_vectors_direct_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_kfock_scalar_response_direct_main.wgsl",
        canonical_source_name: "gxtb_kfock_scalar_response_direct_main.wgsl",
        entry_point: "gxtb_kfock_scalar_response_direct_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_scalar_response_direct_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_kfock_energy_reduce_main.wgsl",
        canonical_source_name: "gxtb_kfock_energy_reduce_main.wgsl",
        entry_point: "gxtb_kfock_energy_reduce_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_energy_reduce_main.wgsl"
        )),
        workgroup_size: [256, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_kfock_vector_sources_main.wgsl",
        canonical_source_name: "gxtb_kfock_vector_sources_main.wgsl",
        entry_point: "gxtb_kfock_vector_sources_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_vector_sources_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_kfock_onecenter_vectors_main.wgsl",
        canonical_source_name: "gxtb_kfock_onecenter_vectors_main.wgsl",
        entry_point: "gxtb_kfock_onecenter_vectors_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_onecenter_vectors_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_kfock_invariant_main.wgsl",
        canonical_source_name: "gxtb_kfock_invariant_main.wgsl",
        entry_point: "gxtb_kfock_invariant_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_invariant_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_kfock_overlap_density_main.wgsl",
        canonical_source_name: "gxtb_kfock_overlap_density_main.wgsl",
        entry_point: "gxtb_kfock_overlap_density_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_overlap_density_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_kfock_source_combine_main.wgsl",
        canonical_source_name: "gxtb_kfock_source_combine_main.wgsl",
        entry_point: "gxtb_kfock_source_combine_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_source_combine_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_kfock_finalize_main.wgsl",
        canonical_source_name: "gxtb_kfock_finalize_main.wgsl",
        entry_point: "gxtb_kfock_finalize_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_finalize_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_kfock_scalar_response_main.wgsl",
        canonical_source_name: "gxtb_kfock_scalar_response_main.wgsl",
        entry_point: "gxtb_kfock_scalar_response_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_kfock_scalar_response_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "gxtb_resident_mulliken_main.wgsl",
        canonical_source_name: "gxtb_resident_mulliken_main.wgsl",
        entry_point: "gxtb_resident_mulliken_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/gxtb_resident_mulliken_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "aufbau_occupation_main.wgsl",
        canonical_source_name: "aufbau_occupation_main.wgsl",
        entry_point: "aufbau_occupation_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/aufbau_occupation_main.wgsl"
        )),
        workgroup_size: [64, 1, 1],
    },
    WgslKernelSource {
        source_name: "transpose_left_matmul_main.wgsl",
        canonical_source_name: "transpose_left_matmul_main.wgsl",
        entry_point: "transpose_left_matmul_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/transpose_left_matmul_main.wgsl"
        )),
        workgroup_size: [8, 8, 1],
    },
    WgslKernelSource {
        source_name: "jacobi_eigensolve_main.wgsl",
        canonical_source_name: "jacobi_eigensolve_main.wgsl",
        entry_point: "jacobi_eigensolve_main",
        source: include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/native_f32/wgsl/jacobi_eigensolve_main.wgsl"
        )),
        workgroup_size: [256, 1, 1],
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

#[cfg(not(feature = "precompiled-shaders"))]
pub(crate) fn wgsl_kernels() -> impl Iterator<Item = WgslKernelSource> {
    WGSL_KERNELS
        .iter()
        .chain(DIRECT_WGSL_KERNELS.iter())
        .chain(REVGXTB_WGSL_KERNELS.iter())
        .copied()
}

#[cfg(feature = "precompiled-shaders")]
pub(crate) fn wgsl_kernels() -> impl Iterator<Item = WgslKernelSource> {
    COMPILED_KERNELS.iter().copied()
}

#[cfg(test)]
mod tests;
