//! Direct integral -> diatomic derivative chain, including the polar-axis cases.
use super::*;
#[path = "gxtb_direct_h0_tests.rs"]
mod h0_tests;
use ndarray::{Array2, Array3};
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DiatomicShell {
    indices: [u32; 4],
    scales: [f32; 4],
}
struct DiatomicGraph<'a> {
    integrals: IntegralGraph<'a>,
    output: wgpu::Buffer,
    step: Step,
    _keep: Vec<wgpu::Buffer>,
    count: usize,
}
fn scale_values(atom: u32) -> [f32; 4] {
    if atom == 0 {
        [0.87, 1.13, 1.37, 0.0]
    } else {
        [1.21, 0.91, 1.51, 0.0]
    }
}
impl<'a> DiatomicGraph<'a> {
    fn new(context: &'a WebGpuContext, f: &IntegralFixture) -> Self {
        let integrals = IntegralGraph::new(context, f);
        let params = context.create_uniform(
            "diatomic derivative params",
            &GeometryParams {
                meta: [
                    f.pairs.len() as u32,
                    f.shells.len() as u32,
                    f.positions.len() as u32,
                    (SPH_STRIDE / 19) as u32,
                ],
                cell: f.params.cell,
            },
        );
        let shells = f
            .shells
            .iter()
            .map(|s| DiatomicShell {
                indices: [s[0], s[3], 0, 0],
                scales: scale_values(s[0]),
            })
            .collect::<Vec<_>>();
        let pairs = f
            .pairs
            .iter()
            .map(|p| ResponsePair {
                info: [p.indices[0], p.indices[1], 0, 0],
                image_scale: p.image,
            })
            .collect::<Vec<_>>();
        let shells = context
            .create_storage("diatomic immutable shell parameters", &shells)
            .unwrap();
        let pairs = context
            .create_storage("diatomic pair topology", &pairs)
            .unwrap();
        let count = f.sph_count / 19;
        let output = context
            .create_output::<Jet>("scaled overlap jets", count + 1)
            .unwrap();
        let mut poison = vec![
            Jet {
                g: [123.25; 4],
                q: [123.25; 4]
            };
            count + 1
        ];
        for pair in &f.pairs {
            let count = (2 * f.shells[pair.indices[0] as usize][3] as usize + 1)
                * (2 * f.shells[pair.indices[1] as usize][3] as usize + 1);
            let first = pair.indices[3] as usize / 19;
            poison[first..first + count].fill(Jet {
                g: [f32::NAN; 4],
                q: [f32::NAN; 4],
            });
        }
        context.write_buffer(&output, 0, bytemuck::cast_slice(&poison));
        let step = shader_step(
            context,
            "gxtb_response_diatomic_main",
            &[
                (0, &params),
                (1, &integrals.positions),
                (2, &shells),
                (3, &pairs),
                (4, &integrals.spherical),
                (5, &output),
                (6, &integrals.status),
            ],
            [2, f.pairs.len().div_ceil(2) as u32, 1],
        );
        Self {
            integrals,
            output,
            step,
            _keep: vec![params, shells, pairs],
            count,
        }
    }
    fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.integrals.encode(encoder);
        self.step.encode(self.integrals.context, encoder);
    }
    fn run(&self) -> (Vec<Jet>, u32) {
        let context = self.integrals.context;
        let mut encoder = context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.clear_buffer(&self.integrals.status, 0, None);
        self.encode(&mut encoder);
        context
            .begin_readback_many(
                encoder,
                &[
                    (&self.output, (self.count + 1) * 32),
                    (&self.integrals.status, 4),
                ],
                "diatomic derivative test",
            )
            .unwrap()
            .wait_decode(|s| {
                Ok((
                    pod_slice_from_bytes::<Jet>(s[0], self.count + 1, "scaled jets")?.to_vec(),
                    pod_slice_from_bytes::<u32>(s[1], 1, "scaled status")?[0],
                ))
            })
            .unwrap()
    }
}
fn scaled_reference(
    f: &IntegralFixture,
    p: IntegralPair,
    r: [f64; 3],
    derivative: Option<bool>,
) -> Vec<[f64; 4]> {
    let row = f.cgto(p.indices[0] as usize, derivative == Some(false));
    let col = f.cgto(p.indices[1] as usize, derivative == Some(true));
    let radius2 = r.iter().map(|v| v * v).sum();
    let (s, ds) = crate::integral::overlap::overlap_grad_cgto_gxtb_ordered(
        &row,
        &col,
        radius2,
        &r,
        f64::from(f.params.values[0]),
    );
    if row.angular == 3 || col.angular == 3 || radius2 < 1e-24 {
        return s
            .indexed_iter()
            .map(|(index, &value)| [value, ds[0][index], ds[1][index], ds[2][index]])
            .collect();
    }
    let mut block = Array2::<f64>::zeros(((row.angular + 1).pow(2), (col.angular + 1).pow(2)));
    let mut gradient = Array3::<f64>::zeros((3, block.nrows(), block.ncols()));
    for a in 0..s.nrows() {
        for b in 0..s.ncols() {
            let i = row.angular.pow(2) + a;
            let j = col.angular.pow(2) + b;
            block[[i, j]] = s[[a, b]];
            for c in 0..3 {
                gradient[[c, i, j]] = ds[c][[a, b]];
            }
        }
    }
    let ri = scale_values(f.shells[p.indices[0] as usize][0]).map(f64::from);
    let ci = scale_values(f.shells[p.indices[1] as usize][0]).map(f64::from);
    let scale = std::array::from_fn::<_, 3, _>(|a| 2.0 * ri[a] * ci[a] / (ri[a] + ci[a]));
    crate::ceh::diat_trafo::diat_trafo_grad_tblite_source(
        &mut block,
        &mut gradient,
        &r,
        scale[0],
        scale[1],
        scale[2],
        row.angular + 1,
        col.angular + 1,
    );
    let mut out = Vec::new();
    for a in 0..s.nrows() {
        for b in 0..s.ncols() {
            let i = row.angular.pow(2) + a;
            let j = col.angular.pow(2) + b;
            out.push([block[[i, j]], gradient[[0, i, j]], gradient[[1, i, j]], gradient[[2, i, j]]]);
        }
    }
    out
}
fn check(f: &IntegralFixture, actual: &[Jet], gradients: bool) {
    for &p in &f.pairs {
        let r = f.displacement(p);
        let expected = scaled_reference(f, p, r, None);
        let qi = scaled_reference(f, p, r, Some(true));
        let qj = scaled_reference(f, p, r, Some(false));
        for (i, &[value, dx, dy, dz]) in expected.iter().enumerate() {
            let jet = actual[p.indices[3] as usize / 19 + i];
            let e = (f64::from(jet.g[0]) - value).abs();
            assert!(
                e < 2e-6 + 1e-5 * value.abs(),
                "scaled value pair={:?} element={i} gpu={} expected={value}",
                p.indices,
                jet.g[0]
            );
            for (c, v) in [qi[i][0], qj[i][0]].into_iter().enumerate() {
                let e = (f64::from(jet.q[c]) - v).abs();
                assert!(e < 2e-6 + 1e-5 * v.abs());
            }
            if gradients && r.iter().map(|v| v * v).sum::<f64>() > 1e-24 {
                for (c, derivative) in [dx, dy, dz].into_iter().enumerate() {
                    let e = (f64::from(jet.g[c + 1]) - derivative).abs();
                    assert!(
                        e < 3e-6 + 3e-5 * derivative.abs(),
                        "scaled gradient pair={:?} component={c} gpu={} expected={derivative}",
                        p.indices,
                        jet.g[c + 1],
                    );
                }
            }
        }
    }
    assert_eq!(
        actual[f.sph_count / 19],
        Jet {
            g: [123.25; 4],
            q: [123.25; 4]
        }
    );
}
#[test]
fn direct_wgsl_diatomic_jets_match_the_analytical_cpu_reference() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let f = IntegralFixture::new();
    let graph = DiatomicGraph::new(&context, &f);
    let (actual, status) = graph.run();
    assert_eq!(status, 0);
    check(&f, &actual, true);
    let before = context.telemetry.snapshot();
    assert_eq!(graph.run(), (actual, 0));
    let io = context.telemetry.snapshot().delta_since(before);
    assert_eq!(io.upload_bytes, 0);
    assert_eq!(io.buffer_allocations, 0);
    assert_eq!(io.dispatches, 3);
}
#[test]
fn direct_wgsl_diatomic_polar_axes_and_frame_switch_are_finite_and_invariant() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let mut f = IntegralFixture::new();
    let graph = DiatomicGraph::new(&context, &f);
    for direction in [
        [0.0, 0.0, 1.3],
        [0.0, 0.0, -1.3],
        [1.3, 0.0, 0.0],
        [-1.3, 0.0, 0.0],
        [0.8, 0.6, 1e-5],
        [0.8, 0.6, -1e-5],
    ] {
        for c in 0..3 {
            f.positions[1][c] = f.positions[0][c] + direction[c];
        }
        context.write_buffer(
            &graph.integrals.positions,
            0,
            bytemuck::cast_slice(&f.positions),
        );
        let (actual, status) = graph.run();
        assert_eq!(status, 0);
        check(&f, &actual, true);
    }
}
