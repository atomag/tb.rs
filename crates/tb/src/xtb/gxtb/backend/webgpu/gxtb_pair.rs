use super::super::{GxtbRepulsionAtomF32, GxtbRepulsionPairParametersF32};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbRepulsionParamsGpu {
    atom_count: u32,
    pair_count: u32,
    reserved0: u32,
    reserved1: u32,
    distance_floor: f32,
    reserved2: f32,
    reserved3: f32,
    reserved4: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct RepulsionAtomGpu {
    charge_law: [f32; 4],
    alpha_law: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct RepulsionPairParametersGpu {
    inverse0: [f32; 4],
    inverse1: [f32; 4],
    damping: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct RepulsionPairOutputGpu {
    energy_charge: [f32; 4],
    kernel_data: [f32; 4],
}

pub(super) struct GxtbRepulsionResident {
    _params: wgpu::Buffer,
    _positions: wgpu::Buffer,
    _pairs: wgpu::Buffer,
    _atoms: wgpu::Buffer,
    _pair_parameters: wgpu::Buffer,
    pair_output: wgpu::Buffer,
    pair_pipeline: wgpu::ComputePipeline,
    pair_bind_group: wgpu::BindGroup,
    pair_workgroups: [u32; 3],
}

fn finite(mut values: impl Iterator<Item = f32>) -> bool {
    values.all(f32::is_finite)
}

fn validate_positions(positions: &[[f32; 3]], label: &str) -> Result<Vec<[f32; 4]>> {
    if positions.is_empty() || !finite(positions.iter().flatten().copied()) {
        return Err(Error::InvalidInput(format!(
            "WebGPU {label} requires nonempty finite positions"
        )));
    }
    Ok(positions
        .iter()
        .map(|position| [position[0], position[1], position[2], 0.0])
        .collect())
}

fn validate_pairs(pairs: &[[u32; 2]], atom_count: usize, label: &str) -> Result<()> {
    if pairs.is_empty() {
        return Err(Error::InvalidInput(format!(
            "WebGPU {label} requires a nonempty pair list"
        )));
    }
    for (pair_index, pair) in pairs.iter().enumerate() {
        if pair[0] as usize >= atom_count || pair[1] as usize >= atom_count || pair[0] == pair[1] {
            return Err(Error::InvalidInput(format!(
                "WebGPU {label} pair {pair_index} is invalid: {pair:?}"
            )));
        }
    }
    Ok(())
}

impl GxtbRepulsionResident {
    pub(super) fn new(
        context: &WebGpuContext,
        positions: &[[f32; 3]],
        pairs: &[[u32; 2]],
        atoms: &[GxtbRepulsionAtomF32],
        pair_parameters: &[GxtbRepulsionPairParametersF32],
        distance_floor: f32,
    ) -> Result<Self> {
        let packed_positions = validate_positions(positions, "g-xTB repulsion")?;
        let atom_count = positions.len();
        validate_pairs(pairs, atom_count, "g-xTB repulsion")?;
        if atoms.len() != atom_count
            || pair_parameters.len() != pairs.len()
            || !distance_floor.is_finite()
            || distance_floor <= 0.0
        {
            return Err(Error::InvalidInput(
                "WebGPU g-xTB repulsion shapes or distance floor are invalid".to_string(),
            ));
        }

        let mut packed_atoms = Vec::with_capacity(atom_count);
        for (index, atom) in atoms.iter().copied().enumerate() {
            if !finite(
                [
                    atom.zeff0,
                    atom.charge_scale,
                    atom.charge_quadratic,
                    atom.charge,
                    atom.alpha0,
                    atom.coordination_scale,
                    atom.coordination_number,
                ]
                .into_iter(),
            ) || atom.alpha0 <= 0.0
                || atom.coordination_number + 1.0e-12 < 0.0
            {
                return Err(Error::InvalidInput(format!(
                    "WebGPU g-xTB repulsion atom {index} is invalid"
                )));
            }
            let alpha = atom.alpha0
                * (1.0
                    + atom.coordination_scale
                        * ((atom.coordination_number + 1.0e-12).sqrt() - 1.0e-6));
            if !alpha.is_finite() || alpha <= 0.0 {
                return Err(Error::InvalidInput(format!(
                    "WebGPU g-xTB repulsion atom {index} yields invalid alpha {alpha}"
                )));
            }
            packed_atoms.push(RepulsionAtomGpu {
                charge_law: [
                    atom.zeff0,
                    atom.charge_scale,
                    atom.charge_quadratic,
                    atom.charge,
                ],
                alpha_law: [
                    atom.alpha0,
                    atom.coordination_scale,
                    atom.coordination_number,
                    0.0,
                ],
            });
        }

        let mut packed_pairs = Vec::with_capacity(pair_parameters.len());
        for (index, parameters) in pair_parameters.iter().copied().enumerate() {
            if !finite(
                [
                    parameters.first_order,
                    parameters.inverse_scale,
                    parameters.second_order,
                    parameters.third_order,
                    parameters.fourth_order,
                    parameters.distance_offset,
                    parameters.primary_exponent,
                    parameters.secondary_exponent,
                    parameters.secondary_alpha_scale,
                    parameters.secondary_weight,
                ]
                .into_iter(),
            ) || parameters.primary_exponent <= 0.0
                || parameters.secondary_exponent <= 0.0
                || parameters.secondary_alpha_scale <= 0.0
            {
                return Err(Error::InvalidInput(format!(
                    "WebGPU g-xTB repulsion pair parameter {index} is invalid"
                )));
            }
            let pair = pairs[index];
            let atom_a = pair[0] as usize;
            let atom_b = pair[1] as usize;
            let displacement = [
                positions[atom_b][0] - positions[atom_a][0],
                positions[atom_b][1] - positions[atom_a][1],
                positions[atom_b][2] - positions[atom_a][2],
            ];
            let distance = displacement
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .max(distance_floor * distance_floor)
                .sqrt();
            if distance + parameters.distance_offset <= 0.0 {
                return Err(Error::InvalidInput(format!(
                    "WebGPU g-xTB repulsion pair parameter {index} gives nonpositive shifted distance"
                )));
            }
            packed_pairs.push(RepulsionPairParametersGpu {
                inverse0: [
                    parameters.first_order,
                    parameters.inverse_scale,
                    parameters.second_order,
                    parameters.third_order,
                ],
                inverse1: [
                    parameters.fourth_order,
                    parameters.distance_offset,
                    parameters.primary_exponent,
                    parameters.secondary_exponent,
                ],
                damping: [
                    parameters.secondary_alpha_scale,
                    parameters.secondary_weight,
                    0.0,
                    0.0,
                ],
            });
        }

        let params = GxtbRepulsionParamsGpu {
            atom_count: to_u32(atom_count, "g-xTB repulsion atom count")?,
            pair_count: to_u32(pairs.len(), "g-xTB repulsion pair count")?,
            reserved0: 0,
            reserved1: 0,
            distance_floor,
            reserved2: 0.0,
            reserved3: 0.0,
            reserved4: 0.0,
        };
        let params_buffer = context.create_uniform("g-xTB repulsion params", &params);
        let positions_buffer =
            context.create_storage("g-xTB repulsion positions", &packed_positions)?;
        let pairs_buffer = context.create_geometry_static_storage_with(
            "g-xTB repulsion pairs",
            bytemuck::cast_slice(pairs),
            pairs.len(),
            || Ok(pairs.to_vec()),
        )?;
        let atoms_buffer = context.create_storage("g-xTB repulsion atoms", &packed_atoms)?;
        let pair_parameters_buffer = context.create_geometry_static_storage_with(
            "g-xTB repulsion pair parameters",
            bytemuck::cast_slice(&packed_pairs),
            packed_pairs.len(),
            || Ok(packed_pairs.clone()),
        )?;
        let pair_output = context
            .create_output::<RepulsionPairOutputGpu>("g-xTB repulsion pair output", pairs.len())?;

        let pair_pipeline = context.pipeline(find_kernel("gxtb_repulsion_pair_main")?);
        let pair_layout = pair_pipeline.get_bind_group_layout(0);
        let pair_bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("g-xTB resident repulsion pair"),
                layout: &pair_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: positions_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: pairs_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: atoms_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: pair_parameters_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: pair_output.as_entire_binding(),
                    },
                ],
            });

        Ok(Self {
            _params: params_buffer,
            _positions: positions_buffer,
            _pairs: pairs_buffer,
            _atoms: atoms_buffer,
            _pair_parameters: pair_parameters_buffer,
            pair_output,
            pair_pipeline,
            pair_bind_group,
            pair_workgroups: [div_ceil(params.pair_count, 64), 1, 1],
        })
    }
}

impl WebGpuContext {
    pub(crate) fn gxtb_prepared_repulsion_kernel_f32(
        &self,
        model: &crate::xtb::gxtb::Model,
        prepared: &crate::xtb::gxtb::PreparedSystem,
    ) -> Result<wgpu::Buffer> {
        if let Some(geometry) = prepared.device_one_electron.as_ref().and_then(|owner| owner.periodic_geometry.as_ref()) {
            return Ok(geometry.repulsion.clone());
        }
        let input = prepared.state.repulsion_input();
        let nat = model.atomic_numbers().len();
        if nat == 0
            || nat > 1024
            || input.positions.dim() != (nat, 3)
            || input.translations.ncols() != 3
            || input.translations.nrows() == 0
            || input
                .positions
                .iter()
                .chain(input.translations.iter())
                .any(|value| !value.is_finite())
        {
            return Err(Error::InvalidInput(
                "resident repulsion requires valid geometry with 1..=1024 atoms".into(),
            ));
        }
        if input.translations.nrows() != 1 || input.translations.iter().any(|&value| value != 0.0) {
            return Err(Error::InvalidInput("periodic repulsion requires device geometry preparation".into()));
        }
        let matrix = self.create_output::<f32>("resident repulsion geometry kernel", nat * nat)?;
        if nat == 1 {
            return Ok(matrix);
        }
        let tables = &model.repulsion().element;
        let parameters = &model.repulsion().parameters;
        let positions = (0..nat)
            .map(|atom| std::array::from_fn(|axis| input.positions[[atom, axis]] as f32))
            .collect::<Vec<_>>();
        let atoms = model
            .atomic_numbers()
            .iter()
            .enumerate()
            .map(|(atom, &z)| {
                let element = z - 1;
                GxtbRepulsionAtomF32 {
                    zeff0: 1.0,
                    charge_scale: 0.0,
                    charge_quadratic: 0.0,
                    charge: 0.0,
                    alpha0: tables.rep_alpha[element] as f32,
                    coordination_scale: tables.rep_cn[element] as f32,
                    coordination_number: input.coordination_numbers[atom] as f32,
                }
            })
            .collect::<Vec<_>>();
        let pair_count = nat * (nat - 1) / 2;
        let mut pairs = Vec::with_capacity(pair_count);
        let mut pair_parameters = Vec::with_capacity(pair_count);
        for row in 1..nat {
            for col in 0..row {
                let pair = parameters.pairs[[model.element_ids()[col], model.element_ids()[row]]];
                pairs.push([row as u32, col as u32]);
                pair_parameters.push(GxtbRepulsionPairParametersF32 {
                    first_order: pair.inverse.first_order as f32,
                    inverse_scale: pair.inverse.scale as f32,
                    second_order: pair.inverse.second_order as f32,
                    third_order: pair.inverse.third_order as f32,
                    fourth_order: pair.inverse.fourth_order as f32,
                    distance_offset: pair.r_offset as f32,
                    primary_exponent: pair.damping.primary_exponent as f32,
                    secondary_exponent: pair.damping.secondary_exponent as f32,
                    secondary_alpha_scale: pair.damping.secondary_alpha_scale as f32,
                    secondary_weight: pair.damping.secondary_weight as f32,
                });
            }
        }
        let pairs =
            GxtbRepulsionResident::new(self, &positions, &pairs, &atoms, &pair_parameters, 1.0e-6)?;
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct MatrixParams {
            atom_count: u32,
            pair_count: u32,
            cutoff_squared: f32,
            minimum_squared: f32,
        }
        let cutoff = parameters.cutoff as f32;
        if !cutoff.is_finite() || cutoff <= 0.0 {
            return Err(Error::InvalidInput(
                "resident repulsion cutoff must be finite and positive".into(),
            ));
        }
        let params = self.create_uniform(
            "repulsion geometry scatter params",
            &MatrixParams {
                atom_count: nat as u32,
                pair_count: pair_count as u32,
                cutoff_squared: cutoff * cutoff,
                minimum_squared: 1.0e-12,
            },
        );
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resident repulsion geometry"),
                ..Default::default()
            });
            pass.set_pipeline(&pairs.pair_pipeline);
            pass.set_bind_group(0, &pairs.pair_bind_group, &[]);
            pass.dispatch_workgroups(pairs.pair_workgroups[0], 1, 1);
            self.telemetry.record_dispatch();
            let mut cursor = ResidentDispatchCursor::direct();
            self.encode_dispatch_in_pass_with_cursor(
                &mut pass,
                find_kernel("gxtb_repulsion_matrix_main")?,
                &[
                    (0, &params),
                    (1, &pairs._positions),
                    (2, &pairs._pairs),
                    (3, &pairs.pair_output),
                    (4, &matrix),
                ],
                [div_ceil(pair_count as u32, 64), 1, 1],
                &mut cursor,
            );
        }
        self.submit(encoder.finish());
        Ok(matrix)
    }
}
