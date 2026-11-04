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

pub(crate) use tb_shaders::{wgsl_kernels, WgslKernelSource};

#[cfg(test)]
mod tests;
