use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbResidentD4ParamsGpu {
    atom_count: u32,
    energy_slot: u32,
    accumulate_output: u32,
    reserved1: u32,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct GxtbResidentD4InputF32<'a> {
    pub(super) kernel_matrix: &'a [f32],
    pub(super) charge_parameters: &'a [[f32; 4]],
    pub(super) atom_count: usize,
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct GxtbResidentD4Graph {
    atom_count: usize,
    _params: wgpu::Buffer,
    _kernel_matrix: wgpu::Buffer,
    _charge_parameters: wgpu::Buffer,
    atom_output: wgpu::Buffer,
    _extra_energy: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

#[cfg(not(target_arch = "wasm32"))]
impl GxtbResidentD4Graph {
    pub(super) fn new(
        context: &WebGpuContext,
        atom_state: &wgpu::Buffer,
        atom_output: &wgpu::Buffer,
        extra_energy: &wgpu::Buffer,
        energy_slot: usize,
        accumulate_output: bool,
        input: GxtbResidentD4InputF32<'_>,
    ) -> Result<Self> {
        let matrix_len = input
            .atom_count
            .checked_mul(input.atom_count)
            .ok_or_else(|| {
                Error::InvalidInput("resident D4 matrix extent overflows usize".to_string())
            })?;
        let atom_state_bytes = input
            .atom_count
            .checked_mul(7 * size_of::<[f32; 4]>())
            .ok_or_else(|| {
                Error::InvalidInput("resident D4 atom-state bytes overflow usize".to_string())
            })? as u64;
        let atom_output_bytes = input
            .atom_count
            .checked_mul(size_of::<[f32; 2]>())
            .ok_or_else(|| {
                Error::InvalidInput("resident D4 output bytes overflow usize".to_string())
            })? as u64;
        let energy_bytes = energy_slot
            .checked_add(1)
            .and_then(|slots| slots.checked_mul(size_of::<[f32; 2]>()))
            .ok_or_else(|| {
                Error::InvalidInput("resident D4 energy-slot bytes overflow usize".to_string())
            })? as u64;
        if input.atom_count == 0
            || input.atom_count > 256
            || input.kernel_matrix.len() != matrix_len
            || input.charge_parameters.len() != input.atom_count
            || !input
                .kernel_matrix
                .iter()
                .chain(input.charge_parameters.iter().flatten())
                .all(|value| value.is_finite())
            || atom_state.size() < atom_state_bytes
            || atom_output.size() < atom_output_bytes
            || extra_energy.size() < energy_bytes
        {
            return Err(Error::InvalidInput(
                "resident g-xTB D4 inputs are inconsistent or non-finite".to_string(),
            ));
        }

        let params = context.create_uniform(
            "resident g-xTB D4 params",
            &GxtbResidentD4ParamsGpu {
                atom_count: to_u32(input.atom_count, "resident D4 atom count")?,
                energy_slot: to_u32(energy_slot, "resident D4 energy slot")?,
                accumulate_output: u32::from(accumulate_output),
                reserved1: 0,
            },
        );
        let kernel_matrix =
            context.create_storage("resident g-xTB D4 atom-pair matrix", input.kernel_matrix)?;
        let charge_parameters = context.create_storage(
            "resident g-xTB D4 charge parameters",
            input.charge_parameters,
        )?;
        let pipeline = context.pipeline(find_kernel("gxtb_resident_d4_main")?);
        let layout = pipeline.get_bind_group_layout(0);
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resident g-xTB D4"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: atom_state.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: kernel_matrix.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: charge_parameters.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: atom_output.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: extra_energy.as_entire_binding(),
                    },
                ],
            });
        Ok(Self {
            atom_count: input.atom_count,
            _params: params,
            _kernel_matrix: kernel_matrix,
            _charge_parameters: charge_parameters,
            atom_output: atom_output.clone(),
            _extra_energy: extra_energy.clone(),
            pipeline,
            bind_group,
        })
    }

    pub(super) fn append_dispatches(&self, target: &mut Vec<ResidentDispatchIndirectArgs>) {
        target.push([1, 1, 1].into());
    }

    pub(super) fn encode_in_pass_with_cursor(
        &self,
        context: &WebGpuContext,
        pass: &mut wgpu::ComputePass<'_>,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        cursor.dispatch(pass, [1, 1, 1]);
        context.telemetry.record_dispatch();
    }

    pub(super) fn encode_with_cursor(
        &self,
        context: &WebGpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cursor: &mut ResidentDispatchCursor<'_>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("resident g-xTB D4"),
            ..Default::default()
        });
        self.encode_in_pass_with_cursor(context, &mut pass, cursor);
    }

    pub(super) fn atom_output(&self) -> &wgpu::Buffer {
        &self.atom_output
    }

    pub(super) fn atom_count(&self) -> usize {
        self.atom_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    struct TestAtomMullikenStateGpu {
        charge_magnet: [f32; 4],
        dipole_charge: [f32; 4],
        dipole_magnet: [f32; 4],
        quadrupole_charge0: [f32; 4],
        quadrupole_charge1: [f32; 4],
        quadrupole_magnet0: [f32; 4],
        quadrupole_magnet1: [f32; 4],
    }

    #[test]
    fn resident_d4_matches_cpu_factorization_and_uses_one_join() {
        let context = match WebGpuContext::request_blocking() {
            Ok(context) => context,
            Err(error) => {
                eprintln!("skipping resident D4 test: {error}");
                return;
            }
        };
        let charges = [0.35_f32, -0.22, 0.08];
        let atom_state = charges
            .iter()
            .map(|&charge| TestAtomMullikenStateGpu {
                charge_magnet: [charge, 0.0, 0.0, 0.0],
                dipole_charge: [0.0; 4],
                dipole_magnet: [0.0; 4],
                quadrupole_charge0: [0.0; 4],
                quadrupole_charge1: [0.0; 4],
                quadrupole_magnet0: [0.0; 4],
                quadrupole_magnet1: [0.0; 4],
            })
            .collect::<Vec<_>>();
        let matrix = [0.0_f32, -0.11, -0.03, -0.11, 0.0, -0.07, -0.03, -0.07, 0.0];
        let parameters = [
            [1.05_f32, 0.21, 0.8, -0.1],
            [0.92_f32, -0.14, 1.1, 0.2],
            [1.12_f32, 0.08, 0.7, -0.3],
        ];
        let scale = std::array::from_fn::<_, 3, _>(|atom| {
            let p = parameters[atom];
            p[0] + p[1] * (p[2] * charges[atom] + p[3]).tanh()
        });
        let derivative = std::array::from_fn::<_, 3, _>(|atom| {
            let p = parameters[atom];
            let tangent = (p[2] * charges[atom] + p[3]).tanh();
            p[1] * p[2] * (1.0 - tangent * tangent)
        });
        let mut expected_atom = [[0.0_f32; 2]; 3];
        let mut expected_energy = 0.0_f32;
        for atom in 0..3 {
            let matvec = (0..3)
                .map(|source| matrix[atom * 3 + source] * scale[source])
                .sum::<f32>();
            expected_atom[atom] = [0.5 * scale[atom] * matvec, derivative[atom] * matvec];
            expected_energy += expected_atom[atom][0];
        }

        let atom_state_buffer = context
            .create_storage("resident D4 test atom state", &atom_state)
            .expect("create resident D4 atom state");
        let atom_output = context
            .create_output::<[f32; 2]>("resident D4 test atom output", 3)
            .expect("create resident D4 atom output");
        let extra_energy = context
            .create_output::<[f32; 2]>("resident D4 test extra energy", 4)
            .expect("create resident D4 extra energy");
        let graph = GxtbResidentD4Graph::new(
            &context,
            &atom_state_buffer,
            &atom_output,
            &extra_energy,
            1,
            false,
            GxtbResidentD4InputF32 {
                kernel_matrix: &matrix,
                charge_parameters: &parameters,
                atom_count: 3,
            },
        )
        .expect("prepare resident D4 graph");

        context.reset_telemetry();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident D4 test"),
            });
        let mut cursor = ResidentDispatchCursor::direct();
        graph.encode_with_cursor(&context, &mut encoder, &mut cursor);
        let (actual_atom, actual_energy) = context
            .begin_readback_many(
                encoder,
                &[
                    (&atom_output, 3 * size_of::<[f32; 2]>()),
                    (&extra_energy, 4 * size_of::<[f32; 2]>()),
                ],
                "resident D4 test outputs",
            )
            .expect("begin resident D4 readback")
            .wait_decode(|slices| {
                Ok((
                    pod_vec_from_bytes::<[f32; 2]>(slices[0], 3, "resident D4 atom output")?,
                    pod_vec_from_bytes::<[f32; 2]>(slices[1], 4, "resident D4 energy output")?,
                ))
            })
            .expect("finish resident D4 readback");
        for (atom, (actual, expected)) in actual_atom.iter().zip(expected_atom).enumerate() {
            for component in 0..2 {
                assert!(
                    (actual[component] - expected[component]).abs() <= 2.0e-5,
                    "resident D4 atom {atom} component {component}: actual={} expected={}",
                    actual[component],
                    expected[component]
                );
            }
        }
        let reduced = actual_energy[1][0] + actual_energy[1][1];
        assert!((reduced - expected_energy).abs() <= 2.0e-5);
        assert_eq!(cursor.count(), 1);
        let telemetry = context.telemetry_snapshot();
        assert_eq!(telemetry.submissions, 1);
        assert_eq!(telemetry.dispatches, 1);
        assert_eq!(telemetry.hard_waits, 1);
        assert_eq!(telemetry.readback_calls, 1);
        assert_eq!(telemetry.upload_calls, 0);
    }
}
