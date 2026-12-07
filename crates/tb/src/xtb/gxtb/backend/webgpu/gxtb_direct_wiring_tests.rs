//! Production topology and accepted-source handoff regression.
use super::*;

#[test]
fn direct_wiring_final_routes_preserve_short_tail_and_twofold_values() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    for nat in [1, 2, 4] {
        let rows = Rows::new(nat).unwrap();
        let mut values = (0..rows.len)
            .map(|i| [0.125 * (i as f32 - 5.0), 1.0e-9 * (i + 1) as f32])
            .collect::<Vec<_>>();
        values[0] = [1.0, 0.0];
        let input = context
            .create_storage("final route input", &values)
            .unwrap();
        let output = context
            .create_output::<[f32; 2]>("final route output and guard", rows.final_len() + 1)
            .unwrap();
        let guard = [123.25, -57.5];
        let mut poison = vec![[f32::NAN; 2]; rows.final_len() + 1];
        poison[rows.final_len()] = guard;
        context.write_buffer(&output, 0, bytemuck::cast_slice(&poison));
        let mut build = Recorder::new(&context).unwrap();
        build
            .gather(
                &final_routes(rows).unwrap(),
                rows.len * 2,
                &input,
                &output,
                false,
            )
            .unwrap();
        let graph = build.finish();
        let value = |i: usize| f64::from(values[i][0]) + f64::from(values[i][1]);
        let mut expected = vec![0.0; rows.final_len()];
        expected[0] = 1.0;
        for atom in 0..nat {
            for axis in 0..3 {
                expected[1 + 3 * atom + axis] = value(rows.pre_gradient + 3 * atom + axis)
                    + value(rows.post_gradient + 3 * atom + axis);
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                // Stress is the accumulated physical strain derivative. Atomic
                // gradient rows are unrelated even for a one- or two-atom cell.
                expected[1 + 3 * nat + 3 * a + b] = value(rows.post_sigma + 3 * a + b);
            }
        }
        for replay in 0..2 {
            let before = context.telemetry.snapshot();
            let encoder = context.device.create_command_encoder(&Default::default());
            let encoder = graph.encode(&context, encoder);
            let actual = context
                .begin_readback_many(
                    encoder,
                    &[(&output, (rows.final_len() + 1) * 8), (&graph.status, 4)],
                    "final route acceptance",
                )
                .unwrap()
                .wait_decode(|s| {
                    assert_eq!(pod_slice_from_bytes::<u32>(s[1], 1, "status")?[0], 0);
                    Ok(pod_slice_from_bytes::<[f32; 2]>(
                        s[0],
                        rows.final_len() + 1,
                        "final values",
                    )?
                    .to_vec())
                })
                .unwrap();
            assert_eq!(actual[rows.final_len()], guard);
            for (a, e) in actual.iter().zip(&expected) {
                assert!((f64::from(a[0]) + f64::from(a[1]) - e).abs() < 1e-12);
            }
            let io = context.telemetry.snapshot().delta_since(before);
            if replay > 0 {
                assert_eq!(io.buffer_allocations, 0);
            }
            assert_eq!(io.pipeline_compilations, 0);
        }
    }
}
