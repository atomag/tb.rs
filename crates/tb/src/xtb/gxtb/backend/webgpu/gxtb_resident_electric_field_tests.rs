//! Independent formula gate for the resident electric-field kernel.
use super::*;

#[test]
fn resident_electric_field_kernel_preserves_sign_origin_and_multipole_channels() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    for n in [3usize, 260] {
        let field = [0.125_f32, -0.0625, 0.25, 0.0];
        let positions: Vec<[f32; 4]> = (0..n)
            .map(|a| {
                [
                    (a % 7) as f32 * 0.5 - 1.0,
                    (a % 3) as f32 * 0.25 + 2.0,
                    (a % 5) as f32 * 0.125 - 0.5,
                    0.0,
                ]
            })
            .collect();
        let atoms: Vec<[[f32; 4]; 7]> = (0..n)
            .map(|a| {
                let mut v = [[0.0; 4]; 7];
                v[0][0] = if a % 2 == 0 { 0.5 } else { -0.25 };
                v[1] = [0.125, -0.25, 0.0625, 0.0];
                v
            })
            .collect();
        let params = context.create_uniform(
            "field formula params",
            &ResidentElectricFieldParamsGpu {
                field,
                counts: [n as u32, 2, 0, 0],
            },
        );
        let positions_buffer = context
            .create_storage("field formula positions", &positions)
            .unwrap();
        let atoms_buffer = context
            .create_storage("field formula atoms", &atoms)
            .unwrap();
        let initial_scalar = vec![0.375_f32; n];
        let initial_atom = vec![[[0.5_f32; 4]; 6]; n];
        let scalar = context
            .create_mutable_readback_storage("field formula scalar", &initial_scalar)
            .unwrap();
        let atom = context
            .create_mutable_readback_storage("field formula potential", &initial_atom)
            .unwrap();
        let energy = context
            .create_mutable_readback_storage("field formula energy", &[[7.0_f32, 0.0]; 4])
            .unwrap();
        let dispatch = resident_dispatch(
            &context,
            "field formula",
            "gxtb_resident_electric_field_main",
            &[
                (0, &params),
                (1, &positions_buffer),
                (2, &atoms_buffer),
                (3, &scalar),
                (4, &atom),
                (5, &energy),
            ],
            [1, 1, 1],
        )
        .unwrap();
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&dispatch.pipeline);
            pass.set_bind_group(0, &dispatch.bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let (actual_scalar, actual_atom, actual_energy) = context
            .begin_readback_many(
                encoder,
                &[
                    (&scalar, n * size_of::<f32>()),
                    (&atom, n * size_of::<[[f32; 4]; 6]>()),
                    (&energy, 4 * size_of::<[f32; 2]>()),
                ],
                "field formula result",
            )
            .unwrap()
            .wait_decode(|slices| {
                Ok((
                    pod_vec_from_bytes::<f32>(slices[0], n, "field scalar")?,
                    pod_vec_from_bytes::<[[f32; 4]; 6]>(slices[1], n, "field potential")?,
                    pod_vec_from_bytes::<[f32; 2]>(slices[2], 4, "field energy")?,
                ))
            })
            .unwrap();
        let mut expected_half = 0.0_f64;
        for a in 0..n {
            let scalar_field = -(0..3).map(|k| field[k] * positions[a][k]).sum::<f32>();
            assert_eq!(actual_scalar[a], initial_scalar[a] + scalar_field);
            for k in 0..3 {
                assert_eq!(actual_atom[a][0][k], initial_atom[a][0][k] - field[k]);
                expected_half -= 0.5
                    * f64::from(field[k])
                    * (f64::from(positions[a][k]) * f64::from(atoms[a][0][0])
                        + f64::from(atoms[a][1][k]));
            }
            assert_eq!(actual_atom[a][0][3], initial_atom[a][0][3]);
            assert_eq!(&actual_atom[a][1..], &initial_atom[a][1..]);
        }
        assert_ne!(expected_half, 0.0);
        assert_eq!(
            f64::from(actual_energy[2][0]) + f64::from(actual_energy[2][1]),
            expected_half
        );
        for slot in [0, 1, 3] {
            assert_eq!(actual_energy[slot], [7.0, 0.0]);
        }
    }
}
