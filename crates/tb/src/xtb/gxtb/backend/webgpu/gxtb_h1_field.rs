use super::super::GxtbH1FieldPairF32;
use super::*;
use crate::error::Result;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbH1FieldParamsGpu {
    atom_count: u32,
    term_count: u32,
    pair_count: u32,
    reserved0: u32,
    steepness: f32,
    reserved1: f32,
    reserved2: f32,
    reserved3: f32,
}

impl WebGpuContext {
    pub(super) fn periodic_h1_anisotropy_field(
        &self,
        structure: &mctc::io::Structure,
        shifts: &wgpu::Buffer,
        image_count: u32,
        geometry: &wgpu::Buffer,
    ) -> Result<(super::gxtb_resident_response::Step,[wgpu::Buffer;4])> {
        use crate::xtb::h0::{gxtb_h0_anisotropy_pair_scale, gxtb_h0_anisotropy_reference_distance,
            GXTB_H0_ANISOTROPY_CUTOFF, GXTB_H0_ANISOTROPY_STEEPNESS};
        let mut elements = Vec::new();
        let mut species = Vec::with_capacity(structure.natoms);
        for element in &structure.elements {
            let number = usize::from(element.atomic_number());
            let index = elements.iter().position(|&candidate| candidate == number).unwrap_or_else(|| {
                elements.push(number);
                elements.len() - 1
            });
            species.push(index as u32);
        }
        let mut pairs = Vec::with_capacity(elements.len() * elements.len());
        for &first in &elements {
            for &second in &elements {
                pairs.push(GxtbH1FieldPairF32 {
                    atoms: [0; 2],
                    scale_reference: [
                        gxtb_h0_anisotropy_pair_scale(first, second)? as f32,
                        gxtb_h0_anisotropy_reference_distance(first, second)? as f32,
                    ],
                });
            }
        }
        let atoms = to_u32(structure.natoms, "periodic H1 atom count")?;
        let params = self.create_uniform("periodic H1 parameters", &GxtbH1FieldParamsGpu {
            atom_count: atoms, term_count: image_count,
            pair_count: elements.len() as u32, reserved0: 0, steepness: GXTB_H0_ANISOTROPY_STEEPNESS as f32,
            reserved1: GXTB_H0_ANISOTROPY_CUTOFF.powi(2) as f32,
            reserved2: f64::EPSILON as f32, reserved3: 0.0,
        });
        let species = self.create_storage("periodic H1 species", &species)?;
        let pairs = self.create_storage("periodic H1 pair parameters", &pairs)?;
        let forward=super::gxtb_resident_response::Step::new(self,"gxtb_periodic_h1_anisotropy_field_main",
            &[(0, &params), (1, &species), (3, &pairs), (4, shifts), (5, geometry)],
            linear_workgroups_2d(div_ceil(atoms, 64)))?;
        Ok((forward,[params,species,pairs,shifts.clone()]))
    }
}
