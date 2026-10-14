use super::*;
use crate::{D4Model, D4QMod, Element, Point3};

#[test]
fn compensated_gpu_reduction_preserves_cancellation_remainder() {
    let context = pollster::block_on(GpuD4Context::request()).expect("hardware GPU");
    let structure = Structure::new(
        vec![Element::Hydrogen; 3],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(2.0, 0.0, 0.0),
            Point3::new(4.0, 0.0, 0.0),
        ],
    )
    .unwrap();
    let model = Model::from(D4Model::new(&structure, D4QMod::Gfn2));
    for precision in [Precision::F32, Precision::Compensated] {
        let mut options = Options::gfn2();
        options.precision = precision;
        let mut gpu = GpuD4::new(context.clone(), &structure, &model, options, &[0.0; 3]).unwrap();
        let mut values = vec![0.0_f32; 8 * 32];
        for (i, value) in [16_777_216.0, 1.0, -16_777_216.0].into_iter().enumerate() {
            values[(2 + i) * 32 + 3] = value;
        }
        context
            .queue
            .write_buffer(&gpu.result, 0, bytemuck::cast_slice(&values));
        let mut encoder = context.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&gpu.status, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&context.pipelines[5]);
            pass.set_bind_group(0, &gpu.groups[0], &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        context.queue.submit([encoder.finish()]);
        let actual = gpu.readback().unwrap().energy;
        let expected = if precision == Precision::Compensated {
            1.0
        } else {
            0.0
        };
        assert_eq!(actual, expected, "precision={precision:?}");
        eprintln!("D4_CANCELLATION mode={precision:?} actual={actual} expected={expected}");
    }
}
