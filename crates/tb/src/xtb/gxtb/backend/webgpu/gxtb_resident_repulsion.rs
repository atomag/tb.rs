use super::*;
use crate::error::{Error, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GxtbResidentRepulsionParamsGpu {
    atom_count: u32,
    energy_slot: u32,
    reserved0: u32,
    reserved1: u32,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct GxtbResidentRepulsionInputF32<'a> {
    pub(super) kernel_matrix: &'a wgpu::Buffer,
    pub(super) charge_parameters: &'a [[f32; 4]],
    pub(super) atom_count: usize,
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct GxtbResidentRepulsionGraph {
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
impl GxtbResidentRepulsionGraph {
    pub(super) fn new(
        context: &WebGpuContext,
        atom_state: &wgpu::Buffer,
        atom_output: &wgpu::Buffer,
        extra_energy: &wgpu::Buffer,
        energy_slot: usize,
        input: GxtbResidentRepulsionInputF32<'_>,
    ) -> Result<Self> {
        let matrix_len = input
            .atom_count
            .checked_mul(input.atom_count)
            .ok_or_else(|| {
                Error::InvalidInput("resident repulsion matrix extent overflows usize".to_string())
            })?;
        let atom_state_bytes = input
            .atom_count
            .checked_mul(7 * size_of::<[f32; 4]>())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "resident repulsion atom-state bytes overflow usize".to_string(),
                )
            })? as u64;
        let atom_output_bytes = input
            .atom_count
            .checked_mul(size_of::<[f32; 2]>())
            .ok_or_else(|| {
                Error::InvalidInput("resident repulsion output bytes overflow usize".to_string())
            })? as u64;
        let energy_bytes = energy_slot
            .checked_add(1)
            .and_then(|slots| slots.checked_mul(size_of::<[f32; 2]>()))
            .ok_or_else(|| {
                Error::InvalidInput(
                    "resident repulsion energy-slot bytes overflow usize".to_string(),
                )
            })? as u64;
        if input.atom_count == 0
            || input.atom_count > 1024
            || input.kernel_matrix.size() != (matrix_len * size_of::<f32>()) as u64
            || input.charge_parameters.len() != input.atom_count
            || !input
                .charge_parameters
                .iter()
                .flatten()
                .all(|value| value.is_finite())
            || atom_state.size() < atom_state_bytes
            || atom_output.size() < atom_output_bytes
            || extra_energy.size() < energy_bytes
        {
            return Err(Error::InvalidInput(
                "resident g-xTB repulsion inputs are inconsistent or non-finite".to_string(),
            ));
        }

        let params = context.create_uniform(
            "resident g-xTB repulsion params",
            &GxtbResidentRepulsionParamsGpu {
                atom_count: to_u32(input.atom_count, "resident repulsion atom count")?,
                energy_slot: to_u32(energy_slot, "resident repulsion energy slot")?,
                reserved0: 0,
                reserved1: 0,
            },
        );
        let kernel_matrix = input.kernel_matrix.clone();
        let charge_parameters = context.create_storage(
            "resident g-xTB repulsion charge parameters",
            input.charge_parameters,
        )?;
        let pipeline = context.pipeline(find_kernel("gxtb_resident_repulsion_main")?);
        let layout = pipeline.get_bind_group_layout(0);
        let bind_group = context
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resident g-xTB repulsion"),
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
            label: Some("resident g-xTB repulsion"),
            ..Default::default()
        });
        self.encode_in_pass_with_cursor(context, &mut pass, cursor);
    }

    pub(super) fn encode(&self, context: &WebGpuContext, encoder: &mut wgpu::CommandEncoder) {
        let mut cursor = ResidentDispatchCursor::direct();
        self.encode_with_cursor(context, encoder, &mut cursor);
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
    fn resident_repulsion_preserves_small_pair_energy() {
        let context = WebGpuContext::request_blocking().expect("native WebGPU required");
        for n in [4usize, 260] {
            let atoms = context
                .create_storage(
                    "repulsion low-part atoms",
                    &vec![TestAtomMullikenStateGpu::zeroed(); n],
                )
                .unwrap();
            let mut matrix = vec![0.0_f32; n * n];
            matrix[1] = 60.0;
            matrix[n] = 60.0;
            matrix[(n - 2) * n + n - 1] = 2.0_f32.powi(-20);
            matrix[(n - 1) * n + n - 2] = 2.0_f32.powi(-20);
            let kernel = context
                .create_storage("repulsion low-part kernel", &matrix)
                .unwrap();
            let output = context
                .create_output::<[f32; 2]>("repulsion low-part atoms output", n)
                .unwrap();
            let energy = context
                .create_output::<[f32; 2]>("repulsion low-part energy", 1)
                .unwrap();
            let graph = GxtbResidentRepulsionGraph::new(
                &context,
                &atoms,
                &output,
                &energy,
                0,
                GxtbResidentRepulsionInputF32 {
                    kernel_matrix: &kernel,
                    charge_parameters: &vec![[1.0, 0.0, 0.0, 0.0]; n],
                    atom_count: n,
                },
            )
            .unwrap();
            let mut encoder = context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            graph.encode(&context, &mut encoder);
            let actual = context
                .begin_readback_many(
                    encoder,
                    &[(&energy, size_of::<[f32; 2]>())],
                    "repulsion low-part result",
                )
                .unwrap()
                .wait_decode(|slices| {
                    Ok(pod_slice_from_bytes::<[f32; 2]>(slices[0], 1, "repulsion low part")?[0])
                })
                .unwrap();
            // E = 1/2 z^T K z, with z=1 and two exactly representable distinct pairs.
            assert_eq!(
                f64::from(actual[0]) + f64::from(actual[1]),
                60.0 + 2.0_f64.powi(-20),
                "n={n}, energy={actual:?}"
            );
            assert_ne!(actual[1], 0.0);
        }
    }

    #[test]
    fn resident_repulsion_matches_cpu_matrix_formula_and_uses_one_join() {
        let context = match WebGpuContext::request_blocking() {
            Ok(context) => context,
            Err(error) => {
                eprintln!("skipping resident repulsion test: {error}");
                return;
            }
        };
        let charges = [0.3_f32, -0.2, 0.1];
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
        let matrix = [0.0_f32, 0.7, 0.2, 0.7, 0.0, 0.4, 0.2, 0.4, 0.0];
        let charge_parameters = [
            [1.5_f32, 0.2, 0.0, 0.0],
            [6.0_f32, -0.1, 0.03, 0.0],
            [8.0_f32, 0.4, -0.02, 0.0],
        ];
        let scaled = std::array::from_fn::<_, 3, _>(|atom| {
            let q = f64::from(charges[atom]);
            let p = charge_parameters[atom].map(f64::from);
            p[0] * (1.0 - p[1] * q + p[2] * q * q)
        });
        let derivative = std::array::from_fn::<_, 3, _>(|atom| {
            let q = f64::from(charges[atom]);
            let p = charge_parameters[atom].map(f64::from);
            p[0] * (-p[1] + 2.0 * p[2] * q)
        });
        let mut expected_atom = [[0.0_f64; 2]; 3];
        let mut expected_energy = 0.0_f64;
        for atom in 0..3 {
            let matvec = (0..3)
                .map(|source| f64::from(matrix[atom * 3 + source]) * scaled[source])
                .sum::<f64>();
            expected_atom[atom] = [0.5 * scaled[atom] * matvec, derivative[atom] * matvec];
            expected_energy += expected_atom[atom][0];
        }

        let atom_state_buffer = context
            .create_storage("resident repulsion test atom state", &atom_state)
            .expect("create resident repulsion atom state");
        let atom_output = context
            .create_output::<[f32; 2]>("resident repulsion test atom output", 3)
            .expect("create resident repulsion atom output");
        let extra_energy = context
            .create_output::<[f32; 2]>("resident repulsion test extra energy", 4)
            .expect("create resident repulsion extra energy");
        let matrix_buffer = context
            .create_storage("repulsion test kernel", &matrix)
            .unwrap();
        let graph = GxtbResidentRepulsionGraph::new(
            &context,
            &atom_state_buffer,
            &atom_output,
            &extra_energy,
            1,
            GxtbResidentRepulsionInputF32 {
                kernel_matrix: &matrix_buffer,
                charge_parameters: &charge_parameters,
                atom_count: 3,
            },
        )
        .expect("prepare resident repulsion graph");

        context.reset_telemetry();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident repulsion test"),
            });
        graph.encode(&context, &mut encoder);
        let (actual_atom, actual_energy) = context
            .begin_readback_many(
                encoder,
                &[
                    (&atom_output, 3 * size_of::<[f32; 2]>()),
                    (&extra_energy, 4 * size_of::<[f32; 2]>()),
                ],
                "resident repulsion test outputs",
            )
            .expect("begin resident repulsion readback")
            .wait_decode(|slices| {
                Ok((
                    pod_vec_from_bytes::<[f32; 2]>(slices[0], 3, "resident repulsion atom output")?,
                    pod_vec_from_bytes::<[f32; 2]>(
                        slices[1],
                        4,
                        "resident repulsion energy output",
                    )?,
                ))
            })
            .expect("finish resident repulsion readback");

        for (atom, (actual, expected)) in actual_atom.iter().zip(expected_atom).enumerate() {
            for component in 0..2 {
                assert!(
                    (f64::from(actual[component]) - expected[component]).abs() <= 2.0e-5,
                    "resident repulsion atom {atom} component {component}: actual={} expected={}",
                    actual[component],
                    expected[component]
                );
            }
        }
        let reduced = f64::from(actual_energy[1][0]) + f64::from(actual_energy[1][1]);
        assert!(
            (reduced - expected_energy).abs() <= 2.0e-10,
            "resident repulsion energy: actual={reduced} expected={expected_energy}"
        );
        assert!(actual_energy[0] == [0.0; 2]);
        assert!(actual_energy[2] == [0.0; 2]);
        assert!(actual_energy[3] == [0.0; 2]);

        let telemetry = context.telemetry_snapshot();
        assert_eq!(telemetry.submissions, 1);
        assert_eq!(telemetry.dispatches, 1);
        assert_eq!(telemetry.hard_waits, 1);
        assert_eq!(telemetry.readback_calls, 1);
        assert_eq!(telemetry.upload_calls, 0);
    }
}
