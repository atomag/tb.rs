//! Independent f64 reference and GPU-chain acceptance for direct D4 response.
#[test]
fn direct_wgsl_d4_switch_boundaries_keep_energy_and_all_responses_consistent() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    for arity in [2, 3] {
        let (mut params, mut atoms, template, fixture) = d4_fixture(arity, 1);
        atoms[0].position = [0.0, 0.0, 0.0, 0.0];
        atoms[1].position = [6.0, 0.0, 0.0, 0.0];
        atoms[2].position = [3.0, 4.0, 0.0, 0.0];
        let mut tasks = Vec::new();
        for cutoff in [5.999_f32, 6.0, 6.002, 6.01, 6.5, 6.999, 7.0, 7.001] {
            let mut task = template[0];
            task.atoms = [0, 1, 2, arity];
            task.image_j = [0; 4];
            task.image_k = [0; 4];
            task.p[2] = [1.0, 1.0, 0.0, 0.0];
            task.p[3] = [cutoff, 0.0, 0.0, 0.0];
            tasks.push(task);
        }
        params.meta[0] = tasks.len() as u32;
        let factors = Factors::new(&context, &atoms, &fixture);
        let graph = PairHarness::with_extra(
            &context,
            if arity == 2 { "gxtb_response_d4_pair_main" } else { "gxtb_response_d4_atm_main" },
            params, &atoms, &tasks, &[(5, &factors.factors)],
        );
        let expected = tasks.iter().map(|&t| d4_expected(&fixture, params, &atoms, t)).collect::<Vec<_>>();
        let (actual, status) = run_chain(&factors, &graph);
        assert_eq!(status, 0);
        assert!(expected[6][3].abs() > 1e-7, "nonzero unswitched scalar");
        assert!(expected[4][12].abs() > 1e-6, "active switch strain response");
        assert!(expected[4][24].abs() > 1e-9, "active switch CN response");
        if arity == 2 { assert!(expected[4][28].abs() > 1e-9, "active switch charge response"); }
        for (index, (observed, reference)) in actual.iter().zip(&expected).enumerate() {
            let error = (f64::from(observed[3]) - reference[3]).abs();
            assert!(error < 1e-17 + 2e-5 * reference[3].abs(), "cutoff switch scalar arity={arity} index={index}");
        }
        check_records("d4_switch_boundary", &actual, &expected, 2e-9, 2e-5);
        assert!(actual[..2].iter().all(|record| record.iter().all(|&x| x == 0.0)));
    }
}

use super::*;
use mctc::hyperdual::HyperDual as Jet;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FactorSpecies {
    refs: [u32; 4],
    charge: [f32; 4],
}
struct FactorFixture {
    species: Vec<FactorSpecies>,
    refs: Vec<[f32; 4]>,
    wf: Vec<f32>,
    c6: Vec<f32>,
    owners: Vec<u32>,
}
impl FactorFixture {
    fn new(n: usize) -> Self {
        let species = vec![
            FactorSpecies {
                refs: [0, 2, 0, 0],
                charge: [1.2, 0.31, -0.71, 0.13],
            },
            FactorSpecies {
                refs: [2, 3, 0, 0],
                charge: [1.07, 0.19, -0.91, -0.07],
            },
        ];
        let refs = vec![
            [0.0, -0.2, 2.0, 0.0],
            [2.3, 0.4, 1.0, 0.0],
            [0.1, -0.4, 3.0, 0.0],
            [1.7, 0.1, 1.0, 0.0],
            [3.1, 0.7, 2.0, 0.0],
        ];
        let c6 = (0..25)
            .map(|k| {
                let i = k / 5;
                let j = k % 5;
                8.0 + 0.7 * (i + j) as f32 + 0.13 * (i * j) as f32
            })
            .collect();
        Self {
            species,
            refs,
            wf: vec![1.7, 2.1, 3.2, 2.5],
            c6,
            owners: (0..n).map(|i| (i % 2) as u32).collect(),
        }
    }
    fn normalized(&self, z: usize, partner: usize, cn: f64) -> Vec<[f64; 2]> {
        let s = self.species[z];
        let p = s.charge.map(f64::from);
        let refs = &self.refs[s.refs[0] as usize..(s.refs[0] + s.refs[1]) as usize];
        let wf = f64::from(self.wf[z * self.species.len() + partner]);
        let values = refs
            .iter()
            .map(|r| {
                let d = f64::from(r[0]) - cn;
                let mut value = [0.0; 2];
                for k in 1..=r[2] as usize {
                    let f = k as f64 * wf;
                    let w = (-f * d * d).exp();
                    value[0] += w;
                    value[1] += 2.0 * f * d * w;
                }
                value
            })
            .collect::<Vec<_>>();
        let norm = values.iter().map(|v| v[0]).sum::<f64>();
        let dnorm = values.iter().map(|v| v[1]).sum::<f64>();
        let max_cn = refs.iter().map(|r| f64::from(r[0])).fold(0.0, f64::max);
        values
            .iter()
            .zip(refs)
            .map(|(v, r)| {
                let mut w = if refs.len() == 1 { 1.0 } else { v[0] / norm };
                let mut dw = if refs.len() == 1 {
                    0.0
                } else {
                    (v[1] - w * dnorm) / norm
                };
                if !w.is_finite() {
                    w = if (f64::from(r[0]) - max_cn).abs() < 1e-12 {
                        1.0
                    } else {
                        0.0
                    };
                }
                if !dw.is_finite() {
                    dw = 0.0;
                }
                let denominator = p[0] + p[1] * (p[2] * f64::from(r[1]) + p[3]).tanh();
                [w / denominator, dw / denominator]
            })
            .collect()
    }
    fn coefficient(&self, zi: usize, zj: usize, cni: f64, cnj: f64) -> [f64; 3] {
        let wi = self.normalized(zi, zj, cni);
        let wj = self.normalized(zj, zi, cnj);
        let mut out = [0.0; 3];
        for (r, a) in wi.iter().enumerate() {
            for (s, b) in wj.iter().enumerate() {
                let reference = f64::from(
                    self.c6[(self.species[zi].refs[0] as usize + r) * self.refs.len()
                        + self.species[zj].refs[0] as usize
                        + s],
                );
                out[0] += reference * a[0] * b[0];
                out[1] += reference * a[1] * b[0];
                out[2] += reference * a[0] * b[1];
            }
        }
        out
    }
}
struct Factors<'a> {
    context: &'a WebGpuContext,
    atoms: wgpu::Buffer,
    factors: wgpu::Buffer,
    weights: wgpu::Buffer,
    status: wgpu::Buffer,
    steps: [Step; 2],
    _keep: Vec<wgpu::Buffer>,
    n: usize,
    weight_count: usize,
}
impl<'a> Factors<'a> {
    fn new(context: &'a WebGpuContext, atoms: &[GeometryAtom], fixture: &FactorFixture) -> Self {
        let n = atoms.len();
        let u = fixture.species.len();
        let m = fixture.species.iter().map(|s| s.refs[1]).max().unwrap() as usize;
        let mut table = fixture.refs.iter().flatten().copied().collect::<Vec<_>>();
        let wf_base = table.len();
        table.extend_from_slice(&fixture.wf);
        let c6_base = table.len();
        table.extend_from_slice(&fixture.c6);
        let params = context.create_uniform(
            "D4 factor params",
            &[
                [n as u32, u as u32, m as u32, fixture.refs.len() as u32],
                [0, wf_base as u32, c6_base as u32, 0],
            ],
        );
        let input = context
            .create_output::<GeometryAtom>("D4 factor atoms", n)
            .unwrap();
        context.write_buffer(&input, 0, bytemuck::cast_slice(atoms));
        let owners = context
            .create_storage("D4 factor species IDs", &fixture.owners)
            .unwrap();
        let species = context
            .create_storage("D4 immutable species", &fixture.species)
            .unwrap();
        let tables = context
            .create_storage("D4 immutable references", &table)
            .unwrap();
        let weight_count = n * u * m;
        let weights = context
            .create_output::<[f32; 2]>("D4 device weights", weight_count)
            .unwrap();
        let factors = context
            .create_output::<[f32; 4]>("D4 device C6 and CN response", n * n)
            .unwrap();
        let status = context.create_output::<u32>("D4 factor status", 1).unwrap();
        let bindings = [
            (0, &params),
            (1, &input),
            (2, &owners),
            (3, &species),
            (4, &tables),
            (5, &weights),
            (6, &factors),
            (7, &status),
        ];
        let steps = [
            shader_step(
                context,
                "gxtb_response_d4_weights_main",
                &bindings,
                [2, (n * u).div_ceil(128) as u32, 1],
            ),
            shader_step(
                context,
                "gxtb_response_d4_c6_main",
                &bindings,
                [2, (n * n).div_ceil(128) as u32, 1],
            ),
        ];
        Self {
            context,
            atoms: input,
            factors,
            weights,
            status,
            steps,
            _keep: vec![params, owners, species, tables],
            n,
            weight_count,
        }
    }
    fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.status, 0, None);
        for step in &self.steps {
            step.encode(self.context, encoder);
        }
    }
    fn run(&self) -> (Vec<[f32; 4]>, Vec<[f32; 2]>, u32) {
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        self.encode(&mut encoder);
        self.context
            .begin_readback_many(
                encoder,
                &[
                    (&self.factors, self.n * self.n * 16),
                    (&self.weights, self.weight_count * 8),
                    (&self.status, 4),
                ],
                "D4 factor test",
            )
            .unwrap()
            .wait_decode(|s| {
                Ok((
                    pod_slice_from_bytes::<[f32; 4]>(s[0], self.n * self.n, "D4 C6")?.to_vec(),
                    pod_slice_from_bytes::<[f32; 2]>(s[1], self.weight_count, "D4 W")?.to_vec(),
                    pod_slice_from_bytes::<u32>(s[2], 1, "D4 status")?[0],
                ))
            })
            .unwrap()
    }
}
#[test]
fn direct_wgsl_d4_factors_match_f64_partner_species_underflow_and_reset() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let (_, seed, _) = geometry_fixture(1);
    let fixture = FactorFixture::new(67);
    let mut atoms = (0..67)
        .map(|i| {
            let mut a = seed[i % 4];
            a.descriptor[0] = (i % 13) as f32 * 0.23;
            a
        })
        .collect::<Vec<_>>();
    atoms[65].descriptor[0] = 30.0;
    let graph = Factors::new(&context, &atoms, &fixture);
    let (actual, weights, status) = graph.run();
    assert_eq!(status, 0);
    let mut maximum = 0.0_f64;
    for i in 0..67 {
        for j in 0..67 {
            let expected = fixture.coefficient(
                i % 2,
                j % 2,
                f64::from(atoms[i].descriptor[0]),
                f64::from(atoms[j].descriptor[0]),
            );
            for c in 0..3 {
                let e = (f64::from(actual[i * 67 + j][c]) - expected[c]).abs();
                maximum = maximum.max(e);
                assert!(
                    e < 8e-6 + 6e-6 * expected[c].abs(),
                    "C6 ({i},{j},{c}) error={e:e}"
                );
            }
        }
    }
    assert!(weights.iter().all(|w| w.iter().all(|v| v.is_finite())));
    assert!(actual.iter().any(|v| v[1].abs() > 1e-3));
    let before = context.telemetry.snapshot();
    assert_eq!(graph.run(), (actual.clone(), weights.clone(), 0));
    let io = context.telemetry.snapshot().delta_since(before);
    assert_eq!(io.upload_bytes, 0);
    assert_eq!(io.buffer_allocations, 0);
    atoms[0].descriptor[0] = f32::INFINITY;
    context.write_buffer(&graph.atoms, 0, bytemuck::cast_slice(&atoms));
    assert_ne!(graph.run().2, 0);
    atoms[0].descriptor[0] = 0.0;
    context.write_buffer(&graph.atoms, 0, bytemuck::cast_slice(&atoms));
    assert_eq!(graph.run(), (actual, weights, 0));
    eprintln!(
        "DIRECT_WGSL d4_reference_factors pairs={} max_abs_error={maximum:e}",
        67 * 67
    );
}
fn d4_fixture(
    arity: u32,
    count: usize,
) -> (
    GeometryParams,
    Vec<GeometryAtom>,
    Vec<GeometryTask>,
    FactorFixture,
) {
    let (params, mut atoms, mut tasks) = geometry_fixture(count);
    let fixture = FactorFixture::new(atoms.len());
    for (i, a) in atoms.iter_mut().enumerate() {
        a.coefficients = fixture.species[i % 2].charge;
        a.descriptor[2] = 0.91 + 0.17 * i as f32;
        a.position[1] += 0.27 * (i * i) as f32;
    }
    for (r, t) in tasks.iter_mut().enumerate() {
        t.atoms[2] = ((r / 16) % 4) as u32;
        t.atoms[3] = arity;
        t.image_k = [
            0,
            ((r / 8) % 3) as i32 - 1,
            if r % 3 == 0 { 1 } else { 0 },
            0,
        ];
        t.p = [
            [1.0, 2.1, 0.37, 1.3],
            [0.71, 1.4, 1.8, 16.0],
            [(r % 2) as f32, if r % 3 == 0 { 2.0 } else { 0.0 }, 0.0, 0.0],
            [7.0, 0.0, 0.0, 0.0],
        ];
    }
    (params, atoms, tasks, fixture)
}
fn switch64(r: Jet, t: GeometryTask) -> Jet {
    let cutoff = f64::from(t.p[3][0]);
    let width = f64::from(t.p[2][1]);
    let one = Jet::constant(1.0);
    if r.value > cutoff {
        Jet::default()
    } else if width == 0.0 || r.value <= cutoff - width {
        one
    } else {
        let x = (r + Jet::constant(width - cutoff)) * width.recip();
        one + x * x * x * (Jet::constant(-10.0) + x * (Jet::constant(15.0) - x * 6.0))
    }
}
fn d4_energy(
    f: &FactorFixture,
    atoms: &[GeometryAtom],
    t: GeometryTask,
    positions: [[Jet; 3]; 3],
    cn: [Jet; 3],
    charge: [Jet; 3],
) -> Jet {
    let arity = t.atoms[3] as usize;
    let ids = t.atoms.map(|v| v as usize);
    let p = t.p.map(|v| v.map(f64::from));
    let one = Jet::constant(1.0);
    let edge = |i: usize, j: usize| {
        let [x, y, z] = std::array::from_fn(|c| positions[i][c] - positions[j][c]);
        let radius2 = x * x + y * y + z * z;
        if radius2.value < f64::EPSILON || radius2.value > p[3][0] * p[3][0] {
            return None;
        }
        let d = radius2.sqrt();
        let ri = f64::from(atoms[ids[i]].descriptor[2]);
        let rj = f64::from(atoms[ids[j]].descriptor[2]);
        let ref_distance = (3.0 * ri * rj).sqrt();
        let [value, di, dj] = f.coefficient(ids[i] % 2, ids[j] % 2, cn[i].value, cn[j].value);
        let mut c6 = Jet {
            x: di * cn[i].x + dj * cn[j].x,
            ..Jet::constant(value)
        };
        for endpoint in [i, j] {
            let coeff = atoms[ids[endpoint]].coefficients.map(f64::from);
            let q = if arity == 2 {
                charge[endpoint]
            } else {
                Jet::default()
            };
            let input = q * coeff[2] + Jet::constant(coeff[3]);
            let value = input.value.tanh();
            let first = 1.0 - value * value;
            let gate = input.compose(value, first, -2.0 * value * first);
            c6 = c6 * (Jet::constant(coeff[0]) + gate * coeff[1]);
        }
        let denom = d
            + (one + ((d - Jet::constant(p[1][1] * ref_distance)) * -p[1][0]).erf())
                * (0.5 * (p[0][2] * ref_distance + p[0][3]));
        Some((d, ref_distance, c6, denom))
    };
    let Some((a, ra, ca, sa)) = edge(0, 1) else {
        return Jet::default();
    };
    let s8 = p[0][1] * ra * ra;
    if arity == 2 {
        let kernel = if p[2][0] == 1.0 {
            sa.powf(-6.0) * p[0][0] + sa.powf(-8.0) * s8
        } else {
            let r0 = p[0][2] * ra + p[0][3];
            (a.powf(6.0) + Jet::constant(r0.powi(6))).recip() * p[0][0]
                + (a.powf(8.0) + Jet::constant(r0.powi(8))).recip() * s8
        };
        let weight = if ids[0] == ids[1] { 0.5 } else { 1.0 };
        return ca * kernel * switch64(a, t) * -weight;
    }
    let (Some((b, rb, cb, sb)), Some((c, rc, cc, sc))) = (edge(0, 2), edge(1, 2)) else {
        return Jet::default();
    };
    let [a2, b2, c2] = [a * a, b * b, c * c];
    let product = a * b * c;
    let angle =
        one + (a2 + b2 - c2) * (a2 + c2 - b2) * (b2 + c2 - a2) / (product * product) * (3.0 / 8.0);
    let damping = if p[2][0] == 1.0 {
        (product / (sa * sb * sc)).powf(3.0) * p[1][2]
    } else {
        let r0 = (p[0][2] * ra + p[0][3]) * (p[0][2] * rb + p[0][3]) * (p[0][2] * rc + p[0][3]);
        (one + (product.recip() * r0).powf(p[1][3] / 3.0) * 6.0).recip() * p[1][2]
    };
    let weight = if ids[0] == ids[1] && ids[1] == ids[2] {
        1.0 / 6.0
    } else if ids[0] == ids[1] || ids[0] == ids[2] || ids[1] == ids[2] {
        0.5
    } else {
        1.0
    };
    (ca * cb * cc).sqrt() * angle * product.powf(-3.0)
        * damping
        * switch64(a, t)
        * switch64(b, t)
        * switch64(c, t)
        * weight
}
fn d4_expected(
    f: &FactorFixture,
    params: GeometryParams,
    atoms: &[GeometryAtom],
    t: GeometryTask,
) -> [f64; 32] {
    let arity = t.atoms[3] as usize;
    let mut out = [0.0; 32];
    let positions = std::array::from_fn::<_, 3, _>(|e| {
        std::array::from_fn::<_, 3, _>(|c| {
            let image = if e == 0 {
                [0; 4]
            } else if e == 1 {
                t.image_j
            } else {
                t.image_k
            };
            let value = f64::from(atoms[t.atoms[e] as usize].position[c])
                + (0..3)
                    .map(|a| f64::from(params.cell[a][c]) * f64::from(image[a]))
                    .sum::<f64>();
            Jet::constant(value)
        })
    });
    let cn =
        std::array::from_fn(|e| Jet::constant(f64::from(atoms[t.atoms[e] as usize].descriptor[0])));
    let charge =
        std::array::from_fn(|e| Jet::constant(f64::from(atoms[t.atoms[e] as usize].descriptor[1])));
    out[3] = d4_energy(f, atoms, t, positions, cn, charge).value;
    let ids = t.atoms;
    let weight = if ids[0] == ids[1] && ids[1] == ids[2] {
        1.0 / 6.0
    } else if ids[0] == ids[1] || ids[0] == ids[2] || ids[1] == ids[2] {
        0.5
    } else {
        1.0
    };
    for endpoint in 0..arity {
        for axis in 0..3 {
            if arity == 2 && ids[0] == ids[1] {
                continue;
            }
            let mut coordinates = positions;
            coordinates[endpoint][axis].x = 1.0;
            let mut derivative = d4_energy(f, atoms, t, coordinates, cn, charge).x;
            if arity == 3 && params.meta[3] == 1 {
                derivative /= weight;
            }
            out[4 * endpoint + axis] = derivative;
        }
        let mut coordination = cn;
        coordination[endpoint].x = 1.0;
        out[24 + endpoint] = d4_energy(f, atoms, t, positions, coordination, charge).x;
        let mut charges = charge;
        charges[endpoint].x = 1.0;
        out[28 + endpoint] = d4_energy(f, atoms, t, positions, cn, charges).x;
    }
    for row in 0..3 {
        for col in 0..3 {
            let mut strained = positions;
            for position in &mut strained[..arity] {
                position[row].x = position[col].value;
            }
            out[12 + 4 * row + col] = d4_energy(f, atoms, t, strained, cn, charge).x;
        }
    }
    out
}
fn run_chain(factors: &Factors<'_>, pairs: &PairHarness<'_>) -> (Vec<[f32; 32]>, u32) {
    let context = factors.context;
    let mut encoder = context
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    factors.encode(&mut encoder);
    encoder.clear_buffer(&pairs.status, 0, None);
    pairs.step.encode(context, &mut encoder);
    context
        .begin_readback_many(
            encoder,
            &[
                (&pairs.output, (pairs.count + 1) * 128),
                (&pairs.status, 4),
                (&factors.status, 4),
            ],
            "D4 device chain observables",
        )
        .unwrap()
        .wait_decode(|s| {
            Ok((
                pod_slice_from_bytes::<[f32; 32]>(s[0], pairs.count + 1, "D4 records")?.to_vec(),
                pod_slice_from_bytes::<u32>(s[1], 1, "D4 geometry status")?[0]
                    | pod_slice_from_bytes::<u32>(s[2], 1, "D4 factor status")?[0],
            ))
        })
        .unwrap()
}
#[test]
fn direct_wgsl_d4_pair_matches_analytical_scalar_response() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let (params, atoms, tasks, fixture) = d4_fixture(2, 131);
    let factors = Factors::new(&context, &atoms, &fixture);
    let graph = PairHarness::with_extra(
        &context,
        "gxtb_response_d4_pair_main",
        params,
        &atoms,
        &tasks,
        &[(5, &factors.factors)],
    );
    let expected = tasks
        .iter()
        .map(|&t| d4_expected(&fixture, params, &atoms, t))
        .collect::<Vec<_>>();
    let (actual, status) = run_chain(&factors, &graph);
    assert_eq!(status, 0);
    check_records("d4_pair_energy", &actual, &expected, 5.0e-8, 8.0e-6);
    let before = context.telemetry.snapshot();
    assert_eq!(run_chain(&factors, &graph), (actual, 0));
    let io = context.telemetry.snapshot().delta_since(before);
    assert_eq!(io.upload_bytes, 0);
    assert_eq!(io.buffer_allocations, 0);
    assert_eq!(io.dispatches, 3);
    assert_eq!(io.readback_bytes, 132 * 128 + 8);
}
#[test]
fn direct_wgsl_d4_atm_matches_analytical_scalar_response() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let (mut params, mut atoms, tasks, fixture) = d4_fixture(3, 131);
    let factors = Factors::new(&context, &atoms, &fixture);
    for mode in [0, 1] {
        params.meta[3] = mode;
        let graph = PairHarness::with_extra(
            &context,
            "gxtb_response_d4_atm_main",
            params,
            &atoms,
            &tasks,
            &[(5, &factors.factors)],
        );
        let expected = tasks
            .iter()
            .map(|&t| d4_expected(&fixture, params, &atoms, t))
            .collect::<Vec<_>>();
        let (actual, status) = run_chain(&factors, &graph);
        assert_eq!(status, 0);
        check_records("d4_atm_energy", &actual, &expected, 5.0e-8, 1.2e-5);
        for a in &mut atoms {
            a.descriptor[1] += 0.47;
        }
        context.write_buffer(&graph.atom_buffer, 0, bytemuck::cast_slice(&atoms));
        assert_eq!(
            run_chain(&factors, &graph),
            (actual, 0),
            "ATM must be independent of live charge"
        );
    }
}
