#[cfg(test)]
use super::super::validate_gxtb_h1_field_input_f32;
use super::super::{GxtbH1FieldInputF32, GxtbH1FieldPairF32};
use super::*;
use crate::error::{Error, Result};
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

    fn dispatch_gxtb_h1_anisotropy_field(
        &self,
        params: GxtbH1FieldParamsGpu,
        offsets: &wgpu::Buffer,
        term_pairs: &wgpu::Buffer,
        pairs: &wgpu::Buffer,
        pair_geometry: &wgpu::Buffer,
    ) -> Result<wgpu::Buffer> {
        let params_buffer = self.create_uniform("g-xTB static H1 field params", &params);
        let output_buffer = self.create_output::<[f32; 4]>(
            "g-xTB static H1 field output",
            params.atom_count as usize,
        )?;
        self.dispatch(
            find_kernel("gxtb_h1_anisotropy_field_main")?,
            &[
                (0, &params_buffer),
                (1, offsets),
                (2, term_pairs),
                (3, pairs),
                (4, pair_geometry),
                (5, &output_buffer),
            ],
            [div_ceil(params.atom_count, 64), 1, 1],
        );
        Ok(output_buffer)
    }

    /// Evaluate the released static-H1 atom field and retain its vec4 buffer.
    #[cfg(test)]
    pub(super) fn gxtb_h1_anisotropy_field_buffer_f32(
        &self,
        input: &GxtbH1FieldInputF32,
    ) -> Result<wgpu::Buffer> {
        validate_gxtb_h1_field_input_f32(input)?;
        if input.terms.is_empty() {
            return self.create_storage(
                "g-xTB static H1 zero field",
                &vec![[0.0_f32; 4]; input.atom_count as usize],
            );
        }

        let mut term_pairs = Vec::with_capacity(input.terms.len());
        let mut pairs = Vec::with_capacity(input.terms.len());
        let mut pair_geometry = Vec::with_capacity(input.terms.len());
        for atom in 0..input.atom_count as usize {
            let start = input.offsets[atom] as usize;
            let end = input.offsets[atom + 1] as usize;
            for term in &input.terms[start..end] {
                let pair_index = to_u32(pairs.len(), "g-xTB static H1 direct pair index")?;
                term_pairs.push(pair_index);
                pairs.push(GxtbH1FieldPairF32 {
                    atoms: [
                        if term.sign < 0.0 {
                            atom as u32
                        } else {
                            u32::MAX
                        },
                        u32::MAX,
                    ],
                    scale_reference: [term.pair_scale, term.reference_distance],
                });
                pair_geometry.push([
                    term.displacement[0],
                    term.displacement[1],
                    term.displacement[2],
                    0.0,
                ]);
            }
        }
        let params = GxtbH1FieldParamsGpu {
            atom_count: input.atom_count,
            term_count: to_u32(input.terms.len(), "g-xTB static H1 field term count")?,
            pair_count: to_u32(pairs.len(), "g-xTB static H1 direct pair count")?,
            reserved0: 0,
            steepness: input.steepness,
            reserved1: 0.0,
            reserved2: 0.0,
            reserved3: 0.0,
        };
        let offsets_buffer =
            self.create_storage("g-xTB static H1 field offsets", &input.offsets)?;
        let term_pairs_buffer =
            self.create_storage("g-xTB static H1 field term pairs", &term_pairs)?;
        let pairs_buffer = self.create_storage("g-xTB static H1 field pairs", &pairs)?;
        let pair_geometry_buffer =
            self.create_storage("g-xTB static H1 field pair geometry", &pair_geometry)?;
        self.dispatch_gxtb_h1_anisotropy_field(
            params,
            &offsets_buffer,
            &term_pairs_buffer,
            &pairs_buffer,
            &pair_geometry_buffer,
        )
    }

    pub(super) fn gxtb_h1_anisotropy_field_indexed_buffer_f32(
        &self,
        input: &GxtbH1FieldInputF32,
        pair_indices: &[u32],
        pairs: &[GxtbH1FieldPairF32],
        pair_displacements: &[[f32; 4]],
    ) -> Result<wgpu::Buffer> {
        let atom_count = input.atom_count as usize;
        if input.atom_count == 0
            || input.offsets.len() != atom_count + 1
            || input.offsets.first().copied() != Some(0)
            || input.offsets.last().copied().map(|value| value as usize) != Some(pair_indices.len())
            || input.offsets.windows(2).any(|window| window[0] > window[1])
            || pairs.len() != pair_displacements.len()
            || !input.steepness.is_finite()
            || input.steepness <= 0.0
        {
            return Err(Error::InvalidInput(
                "prepared WebGPU H1 indexed adjacency is inconsistent".to_string(),
            ));
        }
        if pair_indices.is_empty() {
            return self.create_storage(
                "g-xTB static H1 zero field",
                &vec![[0.0_f32; 4]; atom_count],
            );
        }
        if pair_indices
            .iter()
            .any(|&pair| pair as usize >= pairs.len())
            || pairs.iter().any(|pair| {
                pair.atoms[0] as usize >= atom_count
                    || pair.atoms[1] as usize >= atom_count
                    || pair.atoms[0] == pair.atoms[1]
                    || !pair.scale_reference.iter().all(|value| value.is_finite())
                    || pair.scale_reference[1] <= 0.0
            })
            || pair_displacements.iter().any(|displacement| {
                !displacement[..3].iter().all(|value| value.is_finite())
                    || displacement[..3]
                        .iter()
                        .map(|value| value * value)
                        .sum::<f32>()
                        <= f32::MIN_POSITIVE
            })
        {
            return Err(Error::InvalidInput(
                "prepared WebGPU H1 indexed pair data is invalid".to_string(),
            ));
        }

        let params = GxtbH1FieldParamsGpu {
            atom_count: input.atom_count,
            term_count: to_u32(pair_indices.len(), "prepared WebGPU H1 term count")?,
            pair_count: to_u32(pairs.len(), "prepared WebGPU H1 pair count")?,
            reserved0: 0,
            steepness: input.steepness,
            reserved1: 0.0,
            reserved2: 0.0,
            reserved3: 0.0,
        };
        let offsets_buffer = self.create_geometry_static_storage_with(
            "g-xTB static H1 indexed offsets",
            bytemuck::cast_slice(&input.offsets),
            input.offsets.len(),
            || Ok(input.offsets.clone()),
        )?;
        let term_pairs_buffer = self.create_geometry_static_storage_with(
            "g-xTB static H1 indexed term pairs",
            bytemuck::cast_slice(pair_indices),
            pair_indices.len(),
            || Ok(pair_indices.to_vec()),
        )?;
        let pairs_buffer = self.create_geometry_static_storage_with(
            "g-xTB static H1 indexed pairs",
            bytemuck::cast_slice(pairs),
            pairs.len(),
            || Ok(pairs.to_vec()),
        )?;
        let pair_geometry_buffer =
            self.create_storage("g-xTB static H1 indexed pair geometry", pair_displacements)?;
        self.dispatch_gxtb_h1_anisotropy_field(
            params,
            &offsets_buffer,
            &term_pairs_buffer,
            &pairs_buffer,
            &pair_geometry_buffer,
        )
    }

    /// Evaluate the separately named released static-H1 atom field on WebGPU.
    #[cfg(test)]
    pub(crate) fn gxtb_h1_anisotropy_field_f32(
        &self,
        input: &GxtbH1FieldInputF32,
    ) -> Result<Vec<[f32; 3]>> {
        let output_buffer = self.gxtb_h1_anisotropy_field_buffer_f32(input)?;
        Ok(self
            .readback::<[f32; 4]>(
                &output_buffer,
                input.atom_count as usize,
                "g-xTB static H1 field output",
            )?
            .into_iter()
            .map(|value| [value[0], value[1], value[2]])
            .collect())
    }
}
