//! Native-f32 SCF primitives and their WebGPU kernels.
//!
//! Edit Slang sources under `shaders/native_f32/slang`. The shader catalog uses
//! generated WGSL and the remaining hand-written infrastructure and FloatFloat modules.

#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_acp.rs"]
mod gxtb_acp;
#[cfg(test)]
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_acp_pipeline.rs"]
mod gxtb_acp_pipeline;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_charge.rs"]
mod gxtb_charge;
#[cfg(test)]
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_diatomic.rs"]
mod gxtb_diatomic;
#[cfg(test)]
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_eht.rs"]
mod gxtb_eht;
#[cfg(test)]
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_h0.rs"]
mod gxtb_h0;
#[cfg(test)]
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_h0_pipeline.rs"]
mod gxtb_h0_pipeline;
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_h1_field.rs"]
mod gxtb_h1_field;
#[cfg(test)]
#[path = "../../xtb/gxtb/backend/cpu_f32/gxtb_multipole.rs"]
mod gxtb_multipole;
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
mod special;
mod webgpu;

pub(crate) use gxtb_acp::*;
#[cfg(test)]
pub(crate) use gxtb_acp_pipeline::*;
pub(crate) use gxtb_charge::*;
#[cfg(test)]
pub(crate) use gxtb_diatomic::*;
#[cfg(test)]
pub(crate) use gxtb_eht::*;
#[cfg(test)]
pub(crate) use gxtb_h0::*;
#[cfg(test)]
pub(crate) use gxtb_h0_pipeline::*;
pub(crate) use gxtb_h1_field::*;
#[cfg(test)]
pub(crate) use gxtb_multipole::*;
pub(crate) use gxtb_pair::*;
pub(crate) use gxtb_prepared::*;
#[cfg(test)]
pub(crate) use gxtb_qvszp::*;
pub(crate) use gxtb_scf::*;
pub(crate) use gxtb_theory::*;
use linalg::CompensatedSumF32;
#[cfg(test)]
use linalg::{GeneralizedEigenOutputF32, ScfSpectralOutputF32};
pub(crate) use special::*;
pub(crate) use webgpu::*;

#[cfg(test)]
pub(crate) use tb_shaders::wgsl_kernels;
pub(crate) use tb_shaders::WgslKernelSource;

#[cfg(test)]
mod tests;
