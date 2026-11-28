//! Full device normal/H0 integrals -> diatomic -> Lagrangian response chain.
use super::*;
use crate::xtb::gxtb::response::resident::Sources;
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct H0Params {
    counts: [u32; 4],
    offsets: [u32; 4],
    more: [u32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct H0Atom {
    position_cn: [f32; 4],
    field: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct H0Shell {
    indices: [u32; 4],
    parameters: [f32; 4],
    polynomial: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct H0Pair {
    indices: [u32; 4],
    image: [i32; 4],
    weights: [f32; 4],
    flags: [u32; 4],
}
struct Fixture {
    normal: IntegralFixture,
    h0: IntegralFixture,
    params: H0Params,
    atoms: Vec<H0Atom>,
    shells: Vec<H0Shell>,
    pairs: Vec<H0Pair>,
    sources: Vec<[f32; 2]>,
    layout: Sources,
}
impl Fixture {
    fn new() -> Self {
        let normal = IntegralFixture::new();
        let mut h0 = IntegralFixture::new();
        for p in &mut h0.primitives {
            p[0] *= 0.83;
            p[1] *= 1.07;
            p[2] *= 0.91;
        }
        let n = 32;
        let layout = Sources::new(n, 8, 2, 2).unwrap();
        let mut sources = vec![[0.0; 2]; layout.len];
        sources[0] = [1.0, 0.0];
        for row in 0..n {
            for col in 0..n {
                sources[layout.p(row, col)] = [0.21 * ((row + col * 3) as f32 * 0.13).cos(), 0.0];
                sources[layout.w(row, col)] =
                    [-0.17 * ((row * 3 + col) as f32 * 0.11).sin(), 3.0e-10];
            }
        }
        for s in 0..8 {
            sources[layout.scalar_potential + s] = [0.07 * (s as f32 - 2.0), 2e-10];
        }
        for c in 0..6 {
            sources[layout.dipole_potential + c] = [0.031 * (c as f32 - 1.0), 0.0];
        }
        for c in 0..12 {
            sources[layout.quadrupole_potential + c] = [0.013 * (c as f32 - 4.0), 0.0];
        }
        let atoms = normal
            .positions
            .iter()
            .enumerate()
            .map(|(i, &p)| H0Atom {
                position_cn: [p[0], p[1], p[2], 0.17 + 0.51 * i as f32],
                field: [0.019, -0.041 + 0.01 * i as f32, 0.031, 0.0],
            })
            .collect();
        let shells = normal
            .shells
            .iter()
            .enumerate()
            .map(|(i, s)| H0Shell {
                indices: [s[0], s[0] * 16 + s[3] * s[3], s[3], i as u32],
                parameters: [
                    -0.53 + 0.01 * i as f32,
                    -0.07 - 0.013 * i as f32,
                    1.2 + 0.07 * i as f32,
                    0.0,
                ],
                polynomial: [0.11, -0.021, 0.007, 0.0],
            })
            .collect::<Vec<_>>();
        let pairs = normal
            .pairs
            .iter()
            .map(|p| {
                let same = shells[p.indices[0] as usize].indices[0]
                    == shells[p.indices[1] as usize].indices[0];
                let central = same && p.image == [0; 4];
                let m = if same && !central { 1.0 } else { 2.0 };
                H0Pair {
                    indices: [p.indices[0], p.indices[1], p.indices[3], p.indices[3] / 19],
                    image: p.image,
                    weights: [m, 1.71, m, m],
                    flags: [if central { 2 | 8 | 16 } else { 1 | 2 | 4 | 16 }, 0, 0, 0],
                }
            })
            .collect();
        let params = H0Params {
            counts: [normal.pairs.len() as u32, 8, 2, n as u32],
            offsets: [
                layout.density as u32,
                layout.weighted_density as u32,
                layout.scalar_potential as u32,
                layout.dipole_potential as u32,
            ],
            more: [
                layout.quadrupole_potential as u32,
                0,
                0,
                (SPH_STRIDE / 19) as u32,
            ],
            cell: normal.params.cell,
        };
        Self {
            normal,
            h0,
            params,
            atoms,
            shells,
            pairs,
            sources,
            layout,
        }
    }
    fn source(&self, i: usize) -> f64 {
        f64::from(self.sources[i][0]) + f64::from(self.sources[i][1])
    }
    fn field(&self, atom: usize, c: usize, quad: bool) -> f64 {
        if quad {
            self.source(
                self.layout.quadrupole_potential
                    + 6 * atom
                    + if self.params.more[1] == 0 {
                        [0, 1, 3, 2, 4, 5][c]
                    } else {
                        c
                    },
            )
        } else {
            self.source(self.layout.dipole_potential + 3 * atom + c)
                + f64::from(self.atoms[atom].field[c])
        }
    }
}
struct Graph<'a> {
    normal: IntegralGraph<'a>,
    h0: DiatomicGraph<'a>,
    output: wgpu::Buffer,
    onsite: wgpu::Buffer,
    sources: wgpu::Buffer,
    step: Step,
    onsite_step: Step,
    _keep: Vec<wgpu::Buffer>,
    count: usize,
}
impl<'a> Graph<'a> {
    fn new(context: &'a WebGpuContext, f: &Fixture) -> Self {
        let normal = IntegralGraph::new(context, &f.normal);
        let h0 = DiatomicGraph::new(context, &f.h0);
        assert_eq!(size_of::<H0Params>(), 96);
        assert_eq!(size_of::<H0Shell>(), 48);
        assert_eq!(size_of::<H0Pair>(), 64);
        let params = context.create_uniform("H0 response parameters", &f.params);
        let mut geometry = vec![[f.atoms.len() as f32, 0.0, 0.0, 0.0]];
        geometry.extend(f.atoms.iter().map(|atom| atom.field));
        geometry.extend(f.atoms.iter().flat_map(|atom| [atom.position_cn, [0.0; 4]]));
        let atoms = context
            .create_storage("H0 geometric state", &geometry)
            .unwrap();
        let shells = context
            .create_storage("H0 shell tables", &f.shells)
            .unwrap();
        // Keep the scalar oracle's explicit weights separate from the device ABI.
        let packed_pairs = f
            .pairs
            .iter()
            .map(|p| ResponsePair {
                info: [
                    p.indices[0],
                    p.indices[1],
                    p.flags[0],
                    p.weights[0].to_bits(),
                ],
                image_scale: [
                    p.image[0],
                    p.image[1],
                    p.image[2],
                    p.weights[1].to_bits() as i32,
                ],
            })
            .collect::<Vec<_>>();
        assert_eq!(size_of::<ResponsePair>(), 32);
        let pairs = context
            .create_storage("H0 pair topology", &packed_pairs)
            .unwrap();
        let sources = context
            .create_output::<[f32; 2]>("H0 accepted sources", f.sources.len())
            .unwrap();
        context.write_buffer(&sources, 0, bytemuck::cast_slice(&f.sources));
        let output = context
            .create_output::<[f32; 40]>("H0 response and anisotropy adjoints", f.pairs.len())
            .unwrap();
        let onsite = context
            .create_output::<[f32; 40]>("H0 onsite response", f.shells.len())
            .unwrap();
        let step = shader_step(
            context,
            "gxtb_response_h0_contract_main",
            &[
                (0, &params),
                (1, &atoms),
                (2, &shells),
                (3, &pairs),
                (4, &sources),
                (5, &normal.spherical),
                (6, &h0.output),
                (7, &output),
                (8, &normal.status),
            ],
            [2, f.pairs.len().div_ceil(2) as u32, 1],
        );
        let onsite_step = shader_step(
            context,
            "gxtb_response_h0_onsite_main",
            &[
                (0, &params),
                (1, &atoms),
                (2, &shells),
                (4, &sources),
                (7, &onsite),
                (8, &normal.status),
            ],
            [1, 1, 1],
        );
        Self {
            normal,
            h0,
            output,
            onsite,
            sources,
            step,
            onsite_step,
            _keep: vec![params, atoms, shells, pairs],
            count: f.pairs.len(),
        }
    }
    fn run(&self) -> (Vec<[f32; 40]>, Vec<[f32; 40]>, u32) {
        let c = self.normal.context;
        let mut encoder = c
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.clear_buffer(&self.normal.status, 0, None);
        encoder.clear_buffer(&self.h0.integrals.status, 0, None);
        self.normal.encode(&mut encoder);
        self.h0.encode(&mut encoder);
        self.step.encode(c, &mut encoder);
        self.onsite_step.encode(c, &mut encoder);
        c.begin_readback_many(
            encoder,
            &[
                (&self.output, self.count * 160),
                (&self.onsite, 8 * 160),
                (&self.normal.status, 4),
                (&self.h0.integrals.status, 4),
            ],
            "H0 full chain terminal outputs",
        )
        .unwrap()
        .wait_decode(|s| {
            Ok((
                pod_slice_from_bytes::<[f32; 40]>(s[0], self.count, "H0 pair output")?.to_vec(),
                pod_slice_from_bytes::<[f32; 40]>(s[1], 8, "H0 onsite")?.to_vec(),
                pod_slice_from_bytes::<u32>(s[2], 1, "H0 status")?[0]
                    | pod_slice_from_bytes::<u32>(s[3], 1, "H0 integral status")?[0],
            ))
        })
        .unwrap()
    }
}
fn reference(
    f: &Fixture,
    pair: usize,
    r: [f64; 3],
    cn: [f64; 2],
    basis: Option<(bool, bool)>,
) -> [f64; 6] {
    let p = f.pairs[pair];
    let original = f.normal.pairs[pair];
    let si = f.shells[p.indices[1] as usize];
    let sj = f.shells[p.indices[0] as usize];
    let i = si.indices[0] as usize;
    let j = sj.indices[0] as usize;
    let normal = reference_values(
        &f.normal,
        original,
        r,
        match basis {
            Some((false, col)) => Some(col),
            _ => None,
        },
    );
    let normal_gradients = basis
        .is_none()
        .then(|| reference_gradients(&f.normal, original, r));
    let scaled = scaled_reference(
        &f.h0,
        original,
        r,
        match basis {
            Some((true, col)) => Some(col),
            _ => None,
        },
    );
    let distance = r.iter().map(|v| v * v).sum::<f64>().sqrt();
    let rad = f64::from(si.parameters[2]) + f64::from(sj.parameters[2]);
    let poly = |s: H0Shell| {
        let c = s.polynomial.map(f64::from);
        let root = (distance / rad).sqrt();
        let value = 1.0 + c[0] * root + c[1] * distance / rad + c[2] * distance * distance / rad;
        let derivative = if distance >= 1e-12 {
            (0.5 * c[0] / root + c[1] + 2.0 * c[2] * distance) / rad
        } else {
            0.0
        };
        (value, derivative)
    };
    let (pi, dpi) = poly(si);
    let (pj, dpj) = poly(sj);
    let scale = 0.5 * f64::from(p.weights[1]);
    let level = f64::from(si.parameters[0])
        + f64::from(si.parameters[1]) * cn[0]
        + f64::from(sj.parameters[0])
        + f64::from(sj.parameters[1]) * cn[1];
    let h = scale * level * pi * pj;
    let radial = scale * level * (dpi * pj + pi * dpj);
    let h_cn = [si, sj].map(|shell| scale * f64::from(shell.parameters[1]) * pi * pj);
    let ni = 2 * si.indices[2] as usize + 1;
    let nj = 2 * sj.indices[2] as usize + 1;
    let mut out = [0.0; 6];
    for row in 0..nj {
        for col in 0..ni {
            let aoj = sj.indices[1] as usize + row;
            let aoi = si.indices[1] as usize + col;
            let density = f.source(f.layout.p(aoj, aoi));
            let w = f.source(f.layout.w(aoj, aoi));
            let e = row * ni + col;
            if p.flags[0] & 1 != 0 && distance >= 1e-12 && basis.is_none_or(|(h0, _)| h0) {
                let weight = f64::from(if basis.is_some() {
                    p.weights[2]
                } else {
                    p.weights[0]
                }) * density;
                let [overlap, dx, dy, dz] = scaled[e];
                out[0] += weight * h * overlap;
                if basis.is_none() {
                    for (axis, derivative) in [dx, dy, dz].into_iter().enumerate() {
                        out[1 + axis] +=
                            weight * (h * derivative + overlap * radial * r[axis] / distance);
                    }
                    for (endpoint, derivative) in h_cn.into_iter().enumerate() {
                        out[4 + endpoint] += weight * overlap * derivative;
                    }
                }
            }
            if p.flags[0] & 2 != 0 && basis.is_none_or(|(h0, _)| !h0) {
                let vs = f.source(f.layout.scalar_potential + si.indices[3] as usize)
                    + f.source(f.layout.scalar_potential + sj.indices[3] as usize);
                let weight = f64::from(if basis.is_some() {
                    p.weights[3]
                } else {
                    p.weights[0]
                });
                let density = -0.5 * density * weight;
                let mut weights = [0.0; 19];
                weights[0] = density * vs - weight * w;
                for c in 0..3 {
                    weights[1 + c] = density * f.field(i, c, false);
                    if p.flags[0] & 8 == 0 {
                        weights[10 + c] = density * f.field(j, c, false);
                    }
                }
                for c in 0..6 {
                    weights[4 + c] = density * f.field(i, c, true);
                    if p.flags[0] & 8 == 0 {
                        weights[13 + c] = density * f.field(j, c, true);
                    }
                }
                for (channel, weight) in weights.into_iter().enumerate() {
                    let index = e * 19 + channel;
                    out[0] += weight * normal[index];
                    if let Some(gradients) = &normal_gradients {
                        for axis in 0..3 {
                            out[1 + axis] += weight * gradients[index][axis];
                        }
                    }
                }
            }
        }
    }
    out
}
fn check(f: &Fixture, actual: &[[f32; 40]], onsite: &[[f32; 40]]) {
    for pair in 0..f.pairs.len() {
        let p = f.pairs[pair];
        let r = f.normal.displacement(f.normal.pairs[pair]);
        let si = f.shells[p.indices[1] as usize];
        let sj = f.shells[p.indices[0] as usize];
        let i = si.indices[0] as usize;
        let j = sj.indices[0] as usize;
        let cn = [
            f64::from(f.atoms[i].position_cn[3]),
            f64::from(f.atoms[j].position_cn[3]),
        ];
        let mut expected = [0.0; 40];
        let [energy, dx, dy, dz, dcni, dcnj] = reference(f, pair, r, cn, None);
        expected[3] = energy;
        if p.flags[0] & 4 != 0 {
            for (c, gradient) in [dx, dy, dz].into_iter().enumerate() {
                if i != j {
                    expected[c] = gradient;
                    expected[4 + c] = -gradient;
                }
                for d in 0..3 {
                    expected[12 + 4 * c + d] = gradient * r[d];
                }
            }
            if f.params.more[2] == 1 {
                for c in 0..3 {
                    for d in 0..c {
                        let v = 0.5 * (expected[12 + 4 * c + d] + expected[12 + 4 * d + c]);
                        expected[12 + 4 * c + d] = v;
                        expected[12 + 4 * d + c] = v;
                    }
                }
            }
        }
        expected[24] = dcni;
        expected[25] = dcnj;
        for (slot, basis) in [
            (28, (false, true)),
            (29, (false, false)),
            (30, (true, true)),
            (31, (true, false)),
        ] {
            expected[slot] = reference(f, pair, r, cn, Some(basis))[0];
        }
        let normal = reference_values(&f.normal, f.normal.pairs[pair], r, None);
        let ni = 2 * si.indices[2] as usize + 1;
        let nj = 2 * sj.indices[2] as usize + 1;
        if p.flags[0] & 16 != 0 {
            for row in 0..nj {
                for col in 0..ni {
                    let ai = si.indices[1] as usize + col;
                    let aj = sj.indices[1] as usize + row;
                    let base = 19 * (row * ni + col);
                    let density = f.source(f.layout.p(aj, ai));
                    if i != j || r.iter().map(|v| v * v).sum::<f64>() >= 1e-24 {
                        let factor = -0.5
                            * (density
                                + if i != j {
                                    f.source(f.layout.p(ai, aj))
                                } else {
                                    0.0
                                });
                        for c in 0..3 {
                            expected[32 + c] += factor * normal[base + 1 + c];
                            expected[36 + c] += factor * normal[base + 10 + c];
                        }
                    } else if r.iter().map(|v| v * v).sum::<f64>() < 1e-24 {
                        for c in 0..3 {
                            expected[32 + c] -= density
                                * (if p.indices[0] == p.indices[1] {
                                    1.0
                                } else {
                                    2.0
                                })
                                * normal[base + 1 + c];
                        }
                    }
                }
            }
        }
        for c in 0..40 {
            let error = (f64::from(actual[pair][c]) - expected[c]).abs();
            assert!(
                actual[pair][c].is_finite() && error < 2e-6 + 2e-5 * expected[c].abs(),
                "H0 pair={pair} component={c} gpu={} expected={} error={error:e}",
                actual[pair][c],
                expected[c]
            );
        }
    }
    for (s, actual) in f.shells.iter().zip(onsite) {
        let p = (0..2 * s.indices[2] as usize + 1)
            .map(|c| {
                f.source(
                    f.layout
                        .p(s.indices[1] as usize + c, s.indices[1] as usize + c),
                )
            })
            .sum::<f64>();
        let cn = f64::from(f.atoms[s.indices[0] as usize].position_cn[3]);
        assert!(
            (f64::from(actual[3])
                - p * (f64::from(s.parameters[0]) + f64::from(s.parameters[1]) * cn))
                .abs()
                < 1e-6
        );
        assert!((f64::from(actual[24]) - p * f64::from(s.parameters[1])).abs() < 1e-6);
    }
}
#[test]
fn direct_wgsl_h0_pulay_dual_basis_and_anisotropy_match_analytical_f64() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let f = Fixture::new();
    let graph = Graph::new(&context, &f);
    let (actual, onsite, status) = graph.run();
    assert_eq!(status, 0);
    check(&f, &actual, &onsite);
    let before = context.telemetry.snapshot();
    assert_eq!(graph.run(), (actual, onsite, 0));
    let io = context.telemetry.snapshot().delta_since(before);
    assert_eq!(io.upload_bytes, 0);
    assert_eq!(io.buffer_allocations, 0);
    assert_eq!(io.pipeline_compilations, 0);
    assert_eq!(io.dispatches, 7);
}
#[test]
fn direct_wgsl_h0_explicit_potential_order_strain_and_invalid_sources() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let mut f = Fixture::new();
    f.params.more[1] = 1;
    f.params.more[2] = 1;
    let graph = Graph::new(&context, &f);
    let (actual, onsite, status) = graph.run();
    assert_eq!(status, 0);
    check(&f, &actual, &onsite);
    let index = f.layout.p(0, 16);
    f.sources[index][0] = f32::NAN;
    context.write_buffer(&graph.sources, 0, bytemuck::cast_slice(&f.sources));
    assert_ne!(graph.run().2, 0);
}
