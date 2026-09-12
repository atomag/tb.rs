use super::super::{
    CompensatedSumF32, GxtbAesAtomF32, GxtbAesDampingF32, GxtbAesEvaluationF32,
    GxtbAesPairTermsF32, GxtbAesWeightsF32, GxtbCoordinationParametersF32, GxtbRepulsionAtomF32,
    GxtbRepulsionEvaluationF32, GxtbRepulsionPairOutputF32, GxtbRepulsionPairParametersF32,
};
use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbCnParamsGpu {
    atom_count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
    steepness: f32,
    distance_floor: f32,
    cutoff: f32,
    reserved4: f32,
}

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
struct GxtbAesParamsGpu {
    pair_count: u32,
    reserved0: u32,
    reserved1: u32,
    reserved2: u32,
    amplitudes: [f32; 4],
    slopes: [f32; 4],
    weights0: [f32; 4],
    weights1: [f32; 4],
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

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AesAtomGpu {
    charge_dipole: [f32; 4],
    quadrupole0: [f32; 4],
    quadrupole1: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AesPairOutputGpu {
    terms0: [f32; 4],
    terms1: [f32; 4],
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct GxtbRepulsionResident {
    atom_count: usize,
    pair_count: usize,
    _params: wgpu::Buffer,
    _positions: wgpu::Buffer,
    _pairs: wgpu::Buffer,
    _atoms: wgpu::Buffer,
    _pair_parameters: wgpu::Buffer,
    pair_output: wgpu::Buffer,
    atom_output: wgpu::Buffer,
    pair_pipeline: wgpu::ComputePipeline,
    pair_bind_group: wgpu::BindGroup,
    atom_pipeline: wgpu::ComputePipeline,
    atom_bind_group: wgpu::BindGroup,
    pair_workgroups: [u32; 3],
    atom_workgroups: [u32; 3],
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

#[cfg(not(target_arch = "wasm32"))]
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
        let atom_output =
            context.create_output::<[f32; 2]>("g-xTB repulsion atom output", atom_count)?;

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
        let atom_pipeline = context.pipeline(find_kernel("gxtb_repulsion_atom_reduce_main")?);
        let atom_layout = atom_pipeline.get_bind_group_layout(0);
        let atom_bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("g-xTB resident repulsion atom reduction"),
                layout: &atom_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: pairs_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: pair_output.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: atom_output.as_entire_binding(),
                    },
                ],
            });

        Ok(Self {
            atom_count,
            pair_count: pairs.len(),
            _params: params_buffer,
            _positions: positions_buffer,
            _pairs: pairs_buffer,
            _atoms: atoms_buffer,
            _pair_parameters: pair_parameters_buffer,
            pair_output,
            atom_output,
            pair_pipeline,
            pair_bind_group,
            atom_pipeline,
            atom_bind_group,
            pair_workgroups: [div_ceil(params.pair_count, 64), 1, 1],
            atom_workgroups: [div_ceil(params.atom_count, 64), 1, 1],
        })
    }

    pub(super) fn encode_in_pass(&self, context: &WebGpuContext, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.pair_pipeline);
        pass.set_bind_group(0, &self.pair_bind_group, &[]);
        pass.dispatch_workgroups(
            self.pair_workgroups[0],
            self.pair_workgroups[1],
            self.pair_workgroups[2],
        );
        context.telemetry.record_dispatch();
        pass.set_pipeline(&self.atom_pipeline);
        pass.set_bind_group(0, &self.atom_bind_group, &[]);
        pass.dispatch_workgroups(
            self.atom_workgroups[0],
            self.atom_workgroups[1],
            self.atom_workgroups[2],
        );
        context.telemetry.record_dispatch();
    }

    pub(super) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("g-xTB resident repulsion"),
            ..Default::default()
        });
        self.encode_in_pass(context, &mut pass);
    }

    pub(super) fn pair_output(&self) -> &wgpu::Buffer {
        &self.pair_output
    }

    pub(super) fn atom_output(&self) -> &wgpu::Buffer {
        &self.atom_output
    }

    pub(super) fn pair_count(&self) -> usize {
        self.pair_count
    }

    pub(super) fn atom_count(&self) -> usize {
        self.atom_count
    }
}

fn decode_repulsion_outputs(
    pair_bytes: &[u8],
    atom_bytes: &[u8],
    pair_count: usize,
    atom_count: usize,
) -> Result<GxtbRepulsionEvaluationF32> {
    let packed_pair_output = pod_vec_from_bytes::<RepulsionPairOutputGpu>(
        pair_bytes,
        pair_count,
        "g-xTB repulsion pair output",
    )?;
    let packed_atom_output =
        pod_vec_from_bytes::<[f32; 2]>(atom_bytes, atom_count, "g-xTB repulsion atom output")?;
    let pair_outputs = packed_pair_output
        .into_iter()
        .enumerate()
        .map(|(index, output)| {
            let result = GxtbRepulsionPairOutputF32 {
                energy: output.energy_charge[0],
                charge_derivative_a: output.energy_charge[1],
                charge_derivative_b: output.energy_charge[2],
                radial_derivative_fixed_cn: output.energy_charge[3],
                kernel: output.kernel_data[0],
                kernel_alpha_derivative: output.kernel_data[1],
                reduced_alpha: output.kernel_data[2],
                distance: output.kernel_data[3],
            };
            if !finite(
                [
                    result.energy,
                    result.charge_derivative_a,
                    result.charge_derivative_b,
                    result.radial_derivative_fixed_cn,
                    result.kernel,
                    result.kernel_alpha_derivative,
                    result.reduced_alpha,
                    result.distance,
                ]
                .into_iter(),
            ) {
                return Err(Error::Numerical(format!(
                    "WebGPU g-xTB repulsion pair {index} produced a non-finite result"
                )));
            }
            Ok(result)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut energy = CompensatedSumF32::default();
    for pair in &pair_outputs {
        energy.add(pair.energy);
    }
    Ok(GxtbRepulsionEvaluationF32 {
        energy: energy.total(),
        pair_outputs,
        atom_energy_partials: packed_atom_output.iter().map(|value| value[0]).collect(),
        charge_potential: packed_atom_output.iter().map(|value| value[1]).collect(),
    })
}

impl WebGpuContext {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_prepared_repulsion_kernel_f32(
        &self,
        model: &crate::xtb::gxtb::Model,
        prepared: &crate::xtb::gxtb::PreparedSystem,
    ) -> Result<wgpu::Buffer> {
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
            return self.upload_gxtb_periodic_repulsion(model, prepared);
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

    /// Execute the g-xTB error-function coordination number on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_coordination_numbers_f32(
        &self,
        positions: &[[f32; 3]],
        covalent_radii: &[f32],
        parameters: GxtbCoordinationParametersF32,
    ) -> Result<Vec<f32>> {
        let packed_positions = validate_positions(positions, "g-xTB coordination")?;
        let atom_count = positions.len();
        if covalent_radii.len() != atom_count
            || !finite(covalent_radii.iter().copied())
            || covalent_radii.iter().any(|&radius| radius <= 0.0)
            || !parameters.steepness.is_finite()
            || parameters.steepness <= 0.0
            || !parameters.cutoff.is_finite()
            || parameters.cutoff <= 0.0
            || !parameters.distance_floor.is_finite()
            || parameters.distance_floor <= 0.0
            || parameters.cutoff < parameters.distance_floor
        {
            return Err(Error::InvalidInput(
                "WebGPU g-xTB coordination radii or parameters are invalid".to_string(),
            ));
        }
        let params = GxtbCnParamsGpu {
            atom_count: to_u32(atom_count, "g-xTB coordination atom count")?,
            reserved0: 0,
            reserved1: 0,
            reserved2: 0,
            steepness: parameters.steepness,
            distance_floor: parameters.distance_floor,
            cutoff: parameters.cutoff,
            reserved4: 0.0,
        };
        let params_buffer = self.create_uniform("g-xTB coordination params", &params);
        let positions_buffer =
            self.create_storage("g-xTB coordination positions", &packed_positions)?;
        let radii_buffer = self.create_storage("g-xTB coordination radii", covalent_radii)?;
        let output = self.create_output::<f32>("g-xTB coordination output", atom_count)?;
        self.dispatch(
            find_kernel("gxtb_coordination_number_main")?,
            &[
                (0, &params_buffer),
                (3, &positions_buffer),
                (4, &radii_buffer),
                (5, &output),
            ],
            [div_ceil(params.atom_count, 64), 1, 1],
        );
        self.readback(&output, atom_count, "g-xTB coordination output")
    }

    /// Execute the finite pair-list g-xTB semi-classical repulsion on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_repulsion_f32(
        &self,
        positions: &[[f32; 3]],
        pairs: &[[u32; 2]],
        atoms: &[GxtbRepulsionAtomF32],
        pair_parameters: &[GxtbRepulsionPairParametersF32],
        distance_floor: f32,
    ) -> Result<GxtbRepulsionEvaluationF32> {
        let resident = GxtbRepulsionResident::new(
            self,
            positions,
            pairs,
            atoms,
            pair_parameters,
            distance_floor,
        )?;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("g-xTB resident repulsion wrapper"),
            });
        resident.encode(self, &mut encoder);
        let pair_count = resident.pair_count();
        let atom_count = resident.atom_count();
        self.begin_readback_many(
            encoder,
            &[
                (
                    resident.pair_output(),
                    pair_count * size_of::<RepulsionPairOutputGpu>(),
                ),
                (resident.atom_output(), atom_count * size_of::<[f32; 2]>()),
            ],
            "g-xTB resident repulsion outputs",
        )?
        .wait_decode(|slices| {
            decode_repulsion_outputs(slices[0], slices[1], pair_count, atom_count)
        })
    }
    /// Execute all five finite-system g-xTB AES pair ranks on WebGPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn gxtb_aes_pair_energy_f32(
        &self,
        positions: &[[f32; 3]],
        pairs: &[[u32; 2]],
        atoms: &[GxtbAesAtomF32],
        reference_distances: &[f32],
        damping: GxtbAesDampingF32,
        weights: GxtbAesWeightsF32,
    ) -> Result<GxtbAesEvaluationF32> {
        let packed_positions = validate_positions(positions, "g-xTB AES")?;
        let atom_count = positions.len();
        validate_pairs(pairs, atom_count, "g-xTB AES")?;
        if atoms.len() != atom_count
            || reference_distances.len() != pairs.len()
            || !finite(reference_distances.iter().copied())
            || reference_distances.iter().any(|&value| value <= 0.0)
            || !finite(damping.amplitudes.into_iter())
            || !finite(damping.slopes.into_iter())
            || damping.slopes.into_iter().any(|value| value < 0.0)
            || !finite(
                [
                    weights.charge_dipole,
                    weights.dipole_dipole,
                    weights.charge_quadrupole,
                    weights.dipole_quadrupole,
                    weights.quadrupole_quadrupole,
                ]
                .into_iter(),
            )
        {
            return Err(Error::InvalidInput(
                "WebGPU g-xTB AES inputs or parameters are invalid".to_string(),
            ));
        }
        for (pair_index, pair) in pairs.iter().copied().enumerate() {
            let atom_a = pair[0] as usize;
            let atom_b = pair[1] as usize;
            let displacement = [
                positions[atom_b][0] - positions[atom_a][0],
                positions[atom_b][1] - positions[atom_a][1],
                positions[atom_b][2] - positions[atom_a][2],
            ];
            let r2 = displacement.iter().map(|value| value * value).sum::<f32>();
            if !r2.is_finite() || r2 <= f32::MIN_POSITIVE {
                return Err(Error::InvalidInput(format!(
                    "WebGPU g-xTB AES pair {pair_index} has zero or invalid distance"
                )));
            }
        }
        let mut packed_atoms = Vec::with_capacity(atom_count);
        for (index, atom) in atoms.iter().copied().enumerate() {
            if !finite(
                std::iter::once(atom.charge)
                    .chain(atom.dipole)
                    .chain(atom.quadrupole)
                    .chain(std::iter::once(atom.dipole_response)),
            ) {
                return Err(Error::InvalidInput(format!(
                    "WebGPU g-xTB AES atom {index} is non-finite"
                )));
            }
            packed_atoms.push(AesAtomGpu {
                charge_dipole: [atom.charge, atom.dipole[0], atom.dipole[1], atom.dipole[2]],
                quadrupole0: [
                    atom.quadrupole[0],
                    atom.quadrupole[1],
                    atom.quadrupole[2],
                    atom.quadrupole[3],
                ],
                quadrupole1: [
                    atom.quadrupole[4],
                    atom.quadrupole[5],
                    atom.dipole_response,
                    0.0,
                ],
            });
        }
        let params = GxtbAesParamsGpu {
            pair_count: to_u32(pairs.len(), "g-xTB AES pair count")?,
            reserved0: 0,
            reserved1: 0,
            reserved2: 0,
            amplitudes: damping.amplitudes,
            slopes: damping.slopes,
            weights0: [
                weights.charge_dipole,
                weights.dipole_dipole,
                weights.charge_quadrupole,
                weights.dipole_quadrupole,
            ],
            weights1: [weights.quadrupole_quadrupole, 0.0, 0.0, 0.0],
        };
        let params_buffer = self.create_uniform("g-xTB AES params", &params);
        let positions_buffer = self.create_storage("g-xTB AES positions", &packed_positions)?;
        let pairs_buffer = self.create_storage("g-xTB AES pairs", pairs)?;
        let atoms_buffer = self.create_storage("g-xTB AES atoms", &packed_atoms)?;
        let reference_buffer =
            self.create_storage("g-xTB AES reference distances", reference_distances)?;
        let output =
            self.create_output::<AesPairOutputGpu>("g-xTB AES pair output", pairs.len())?;
        self.dispatch(
            find_kernel("gxtb_aes_pair_energy_main")?,
            &[
                (2, &params_buffer),
                (3, &positions_buffer),
                (6, &pairs_buffer),
                (11, &atoms_buffer),
                (12, &reference_buffer),
                (13, &output),
            ],
            [div_ceil(params.pair_count, 64), 1, 1],
        );
        let packed =
            self.readback::<AesPairOutputGpu>(&output, pairs.len(), "g-xTB AES pair output")?;
        let pair_terms = packed
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                let terms = GxtbAesPairTermsF32 {
                    charge_dipole: value.terms0[0],
                    dipole_dipole: value.terms0[1],
                    charge_quadrupole: value.terms0[2],
                    dipole_quadrupole: value.terms0[3],
                    quadrupole_quadrupole: value.terms1[0],
                    total: value.terms1[1],
                    distance: value.terms1[2],
                };
                if !finite(
                    [
                        terms.charge_dipole,
                        terms.dipole_dipole,
                        terms.charge_quadrupole,
                        terms.dipole_quadrupole,
                        terms.quadrupole_quadrupole,
                        terms.total,
                        terms.distance,
                    ]
                    .into_iter(),
                ) {
                    return Err(Error::Numerical(format!(
                        "WebGPU g-xTB AES pair {index} produced a non-finite result"
                    )));
                }
                Ok(terms)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut energy = CompensatedSumF32::default();
        for terms in &pair_terms {
            energy.add(terms.total);
        }
        Ok(GxtbAesEvaluationF32 {
            energy: energy.total(),
            pair_terms,
        })
    }
}
