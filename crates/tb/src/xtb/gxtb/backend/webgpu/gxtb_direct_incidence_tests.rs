//! Deterministic row ownership and direct-physics -> observable device chain.
use super::*;
struct Gather<'a> {
    context: &'a WebGpuContext,
    output: wgpu::Buffer,
    status: wgpu::Buffer,
    offsets: wgpu::Buffer,
    indices: wgpu::Buffer,
    _params: Vec<wgpu::Buffer>,
    steps: [Step; 2],
    rows: usize,
}
impl<'a> Gather<'a> {
    fn new(
        context: &'a WebGpuContext,
        values: &wgpu::Buffer,
        count: usize,
        rows: &[Vec<u32>],
    ) -> Self {
        let mut offsets = vec![0u32];
        let mut indices = Vec::new();
        for row in rows {
            indices.extend_from_slice(row);
            offsets.push(indices.len() as u32);
        }
        let off = context
            .create_output::<u32>("incidence integer row offsets", offsets.len())
            .unwrap();
        context.write_buffer(&off, 0, bytemuck::cast_slice(&offsets));
        let ind = context
            .create_output::<u32>("incidence integer endpoint indices", indices.len().max(1))
            .unwrap();
        if !indices.is_empty() {
            context.write_buffer(&ind, 0, bytemuck::cast_slice(&indices));
        }
        let output = context
            .create_output::<[f32; 2]>("resident final observables", rows.len() + 1)
            .unwrap();
        context.write_buffer(
            &output,
            (rows.len() * 8) as u64,
            bytemuck::cast_slice(&[123.25f32; 2]),
        );
        let status = context.create_output::<u32>("incidence status", 1).unwrap();
        let params = (0..2)
            .map(|mode| {
                context.create_uniform(
                    "incidence accumulation mode",
                    &[rows.len() as u32, count as u32, mode, 0],
                )
            })
            .collect::<Vec<_>>();
        let steps = std::array::from_fn(|i| {
            shader_step(
                context,
                "gxtb_response_incidence_main",
                &[
                    (0, &params[i]),
                    (1, &off),
                    (2, &ind),
                    (3, values),
                    (4, &output),
                    (5, &status),
                ],
                [2, rows.len().div_ceil(2) as u32, 1],
            )
        });
        Self {
            context,
            output,
            status,
            offsets: off,
            indices: ind,
            _params: params,
            steps,
            rows: rows.len(),
        }
    }
    fn run(&self, add: bool) -> (Vec<[f32; 2]>, u32) {
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.clear_buffer(&self.status, 0, None);
        self.steps[usize::from(add)].encode(self.context, &mut encoder);
        self.context
            .begin_readback_many(
                encoder,
                &[(&self.output, (self.rows + 1) * 8), (&self.status, 4)],
                "incidence test readback",
            )
            .unwrap()
            .wait_decode(|s| {
                Ok((
                    pod_slice_from_bytes::<[f32; 2]>(s[0], self.rows + 1, "incidence sums")?
                        .to_vec(),
                    pod_slice_from_bytes::<u32>(s[1], 1, "incidence flags")?[0],
                ))
            })
            .unwrap()
    }
}
#[test]
fn direct_wgsl_incidence_low_words_tails_empty_rows_and_accumulation() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let mut values = vec![16_777_216.0f32, 1.0, -16_777_216.0, 60.0, 2.0f32.powi(-30)];
    values.extend((0..127).map(|i| 0.13 * (i as f32 * 0.17).sin()));
    let mut rows = (0..131)
        .map(|i| {
            if i % 7 == 0 {
                Vec::new()
            } else {
                (0..131 + i)
                    .map(|j| (5 + (j * 3 + i) % 127) as u32)
                    .collect()
            }
        })
        .collect::<Vec<_>>();
    rows[0] = vec![0, 1, 2];
    rows[1] = vec![3, 4];
    let source = context
        .create_storage("incidence scalar test values", &values)
        .unwrap();
    let graph = Gather::new(&context, &source, values.len(), &rows);
    let expected = rows
        .iter()
        .map(|r| {
            r.iter()
                .map(|&i| f64::from(values[i as usize]))
                .sum::<f64>()
        })
        .collect::<Vec<_>>();
    let (actual, status) = graph.run(false);
    assert_eq!(status, 0);
    let mut maximum = 0.0_f64;
    for (a, &e) in actual.iter().zip(&expected) {
        let error = (f64::from(a[0]) + f64::from(a[1]) - e).abs();
        maximum = maximum.max(error);
        assert!(error < 5e-10);
    }
    assert_ne!(actual[1][1], 0.0);
    assert_eq!(actual[0], [1.0, 0.0]);
    assert_eq!(actual[131], [123.25; 2]);
    let (added, status) = graph.run(true);
    assert_eq!(status, 0);
    for (a, &e) in added.iter().zip(&expected) {
        assert!((f64::from(a[0]) + f64::from(a[1]) - 2.0 * e).abs() < 1e-9);
    }
    let before = context.telemetry.snapshot();
    assert_eq!(graph.run(false), (actual, 0));
    let io = context.telemetry.snapshot().delta_since(before);
    assert_eq!(io.upload_bytes, 0);
    assert_eq!(io.buffer_allocations, 0);
    eprintln!("DIRECT_WGSL incidence rows=131 max_abs_error={maximum:e}");
}
#[test]
fn direct_wgsl_repulsion_to_final_incidence_stays_on_device() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let (params, atoms, tasks) = geometry_fixture(131);
    let pair = PairHarness::new(
        &context,
        "gxtb_response_repulsion_main",
        params,
        &atoms,
        &tasks,
    );
    let nat = atoms.len();
    let mut rows = vec![Vec::new(); 3 * nat + 9 + 2 * nat + 1];
    for (record, t) in tasks.iter().enumerate() {
        for endpoint in 0..2 {
            let atom = t.atoms[endpoint] as usize;
            for c in 0..3 {
                rows[3 * atom + c].push((32 * record + 4 * endpoint + c) as u32);
            }
            rows[3 * nat + 9 + atom].push((32 * record + 24 + endpoint) as u32);
            rows[4 * nat + 9 + atom].push((32 * record + 28 + endpoint) as u32);
        }
        for r in 0..3 {
            for c in 0..3 {
                rows[3 * nat + 3 * r + c].push((32 * record + 12 + 4 * r + c) as u32);
            }
        }
        rows[5 * nat + 9].push((32 * record + 3) as u32);
    }
    let gather = Gather::new(&context, &pair.output, 32 * tasks.len(), &rows);
    let run = || {
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.clear_buffer(&pair.status, 0, None);
        encoder.clear_buffer(&gather.status, 0, None);
        pair.step.encode(&context, &mut encoder);
        gather.steps[0].encode(&context, &mut encoder);
        context
            .begin_readback_many(
                encoder,
                &[
                    (&gather.output, (gather.rows + 1) * 8),
                    (&gather.status, 4),
                    (&pair.status, 4),
                ],
                "final force/stress observables only",
            )
            .unwrap()
            .wait_decode(|s| {
                Ok((
                    pod_slice_from_bytes::<[f32; 2]>(s[0], gather.rows + 1, "summed response")?
                        .to_vec(),
                    pod_slice_from_bytes::<u32>(s[1], 1, "gather flags")?[0]
                        | pod_slice_from_bytes::<u32>(s[2], 1, "pair flags")?[0],
                ))
            })
            .unwrap()
    };
    let expected = tasks
        .iter()
        .flat_map(|&t| repulsion_expected(params, &atoms, t))
        .collect::<Vec<_>>();
    let (actual, status) = run();
    assert_eq!(status, 0);
    let mut maximum = 0.0_f64;
    for (a, row) in actual.iter().zip(&rows) {
        let e = row.iter().map(|&i| expected[i as usize]).sum::<f64>();
        let error = (f64::from(a[0]) + f64::from(a[1]) - e).abs();
        maximum = maximum.max(error);
        assert!(error < 2e-6 + 8e-6 * e.abs());
    }
    let before = context.telemetry.snapshot();
    assert_eq!(run(), (actual, 0));
    let io = context.telemetry.snapshot().delta_since(before);
    assert_eq!(io.upload_bytes, 0);
    assert_eq!(io.buffer_allocations, 0);
    assert_eq!(io.readback_bytes, ((gather.rows + 1) * 8 + 8) as u64);
    eprintln!(
        "DIRECT_WGSL repulsion_incidence max_abs_error={maximum:e} terminal_readback_bytes={}",
        io.readback_bytes
    );
}
#[test]
fn direct_wgsl_incidence_rejects_bad_indices_nonfinite_and_recovers() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let source = context
        .create_output::<f32>("incidence error source", 3)
        .unwrap();
    context.write_buffer(&source, 0, bytemuck::cast_slice(&[1.0f32, 2.0, 3.0]));
    let graph = Gather::new(&context, &source, 3, &[vec![0, 1], vec![2], vec![]]);
    let first = graph.run(false);
    assert_eq!(first.1, 0);
    context.write_buffer(&graph.indices, 0, bytemuck::cast_slice(&[u32::MAX, 1, 2]));
    let failed = graph.run(false);
    assert_eq!(failed.1, 1);
    assert_eq!(failed.0[0], [0.0; 2]);
    context.write_buffer(&graph.indices, 0, bytemuck::cast_slice(&[0u32, 1, 2]));
    context.write_buffer(&source, 0, bytemuck::cast_slice(&[f32::NAN, 2.0, 3.0]));
    assert_ne!(graph.run(false).1 & 4, 0);
    context.write_buffer(&source, 0, bytemuck::cast_slice(&[1.0f32, 2.0, 3.0]));
    assert_eq!(graph.run(false), first);
    context.write_buffer(&graph.offsets, 0, bytemuck::cast_slice(&[0u32, 4, 3, 3]));
    assert_ne!(graph.run(false).1 & 1, 0);
}
