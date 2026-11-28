//! Direct AES shader checks against analytical energy derivatives.
use super::*;
use mctc::hyperdual::HyperDual as Jet;
use crate::xtb::gxtb::multipole::electrostatics::{DampingParameters, Electrostatics, TermWeights};
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3, Vector3};
use ndarray::Array2;

#[test]
fn direct_wgsl_aes_physical_ranks_are_invariant_to_ewald_alpha() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let mut f = AesFixture::synthetic(1);
    f.atoms.truncate(2);
    f.moments.truncate(2);
    f.params.cell = [[9.0,0.0,0.0,0.0],[1.3,9.5,0.0,0.0],[0.2,-0.7,10.0,0.0]];
    f.images.clear();
    for i in -8..=8 { for j in -8..=8 { for k in -8..=8 { f.images.push([i,j,k,0]); }}}
    let count = f.images.len() as u32;
    f.images.push([0;4]);
    f.tasks = vec![
        AesTask { atom_ws: [0,0,count,1], parameters: [1.9,0.0,0.0,0.0] },
        AesTask { atom_ws: [1,0,count,1], parameters: [1.9,0.0,0.0,0.0] },
        AesTask { atom_ws: [1,1,count,1], parameters: [1.9,0.0,0.0,0.0] },
    ];
    f.params.counts = [3,2,count+1,0];
    f.params.ewald = [0,count,0,count];
    for rank in 0..3 {
        f.params.weights[..3].fill(0.0);
        f.params.weights[rank] = 1.0;
        for mode in [0,1] {
            f.params.counts[3] = mode;
            let mut reference: Option<Vec<[f32;32]>> = None;
            let mut maximum = 0.0_f64;
            for alpha in [0.22_f32,0.31,0.43] {
                f.params.weights[3] = alpha;
                let graph = AesHarness::new(&context, &f);
                let (actual,status) = graph.run();
                assert_eq!(status,0);
                let magnitude = actual[..3].iter().map(|v| v[3].abs()).sum::<f32>();
                assert!(magnitude > 1e-7, "nonvacuous rank={rank}");
                if let Some(first) = &reference {
                    for (a,b) in actual[..3].iter().zip(first) {
                        for component in 0..28 {
                            maximum = maximum.max((f64::from(a[component])-f64::from(b[component])).abs());
                        }
                    }
                } else { reference = Some(actual); }
            }
            eprintln!("AES_ALPHA_INVARIANCE rank={rank} mode={mode} max_response_span={maximum:e}");
            assert!(maximum < 2e-7, "alpha-dependent physical AES rank={rank} mode={mode}: {maximum:e}");
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AesParams {
    counts: [u32; 4],
    ewald: [u32; 4],
    damping: [f32; 4],
    weights: [f32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AesMoment {
    dipole: [f32; 4],
    q0: [f32; 4],
    q1: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AesTask {
    atom_ws: [u32; 4],
    parameters: [f32; 4],
}
struct AesFixture {
    params: AesParams,
    atoms: Vec<GeometryAtom>,
    moments: Vec<AesMoment>,
    images: Vec<[i32; 4]>,
    tasks: Vec<AesTask>,
}
impl AesFixture {
    fn synthetic(count: usize) -> Self {
        let (p, mut atoms, _) = geometry_fixture(count);
        for (i, a) in atoms.iter_mut().enumerate() {
            a.coefficients[0] = 0.31 - 0.47 * i as f32;
            a.position[1] += 0.21 * (i * i) as f32;
        }
        let moments = (0..atoms.len())
            .map(|i| AesMoment {
                dipole: [0.13 - 0.07 * i as f32, 0.09 + 0.011 * i as f32, -0.05, 0.0],
                q0: [
                    0.17 - 0.021 * i as f32,
                    0.037,
                    0.14,
                    -0.051 + 0.013 * i as f32,
                ],
                q1: [0.071, -0.11, 0.0, 0.0],
            })
            .collect();
        let mut images = Vec::new();
        for i in -1..=1 {
            for j in -1..=1 {
                for k in -1..=1 {
                    images.push([i, j, k, 0]);
                }
            }
        }
        images.extend_from_slice(&[[0, 0, 0, 0], [1, 0, 0, 0]]);
        let tasks = (0..count)
            .map(|k| {
                let i = k % 4;
                let j = (k / 4) % 4;
                AesTask {
                    atom_ws: [
                        i.max(j) as u32,
                        i.min(j) as u32,
                        27,
                        if i == j { 1 } else { 1 + (k % 2) as u32 },
                    ],
                    parameters: [1.9, 0.0, 0.0, 0.0],
                }
            })
            .collect();
        Self {
            params: AesParams {
                counts: [count as u32, 4, 29, 0],
                ewald: [0, 27, 0, 27],
                damping: [0.3405910191, 0.055, 0.79, 0.43],
                weights: [0.73, 1.1, 0.81, 0.41],
                cell: p.cell,
            },
            atoms,
            moments,
            images,
            tasks,
        }
    }
}
#[test]
fn direct_wgsl_aes_higher_matches_analytical_cpu_response() {
    use mctc::io::{Element,Lattice,PeriodicBoundary,Structure};
    use nalgebra::{Matrix3,Point3};
    use ndarray::Array2;
    let context=WebGpuContext::request_blocking().unwrap();
    let mut f=AesFixture::synthetic(1);
    f.atoms.truncate(2);f.moments.truncate(2);
    let cell=Matrix3::new(7.0,0.3,0.1,0.0,8.0,0.2,0.0,0.0,9.0);
    f.params.cell=std::array::from_fn(|a|[cell[(0,a)] as f32,cell[(1,a)] as f32,cell[(2,a)] as f32,0.0]);
    let structure=Structure::new(vec![Element::Hydrogen;2],f.atoms.iter().map(|a|Point3::new(a.position[0] as f64,a.position[1] as f64,a.position[2] as f64)).collect()).unwrap()
        .with_lattice(Lattice::new(Matrix3::from_fn(|i,j|f.params.cell[j][i] as f64)),PeriodicBoundary::Bulk);
    f.images=(-3..=3).flat_map(|x|(-3..=3).flat_map(move |y|(-3..=3).map(move |z|[x,y,z,0]))).collect();
    f.tasks=(0..2).flat_map(|i|(0..=i).map(move |j|AesTask{atom_ws:[i,j,0,343],parameters:[1.9,0.0,0.0,0.0]})).collect();
    f.params.counts=[3,2,343,0];f.params.damping=[0.17,0.11,0.71,0.53];f.params.weights=[1.0,1.0,13.0,3.0];
    let scales=f.atoms.iter().map(|a|1.0+a.coefficients[0] as f64*((a.descriptor[0] as f64+1e-12).sqrt()-1e-6)).collect::<Vec<_>>();
    let damping=DampingParameters{k7:f.params.damping[0] as f64,k9:f.params.damping[1] as f64,k7s:f.params.damping[2] as f64,k9s:f.params.damping[3] as f64,..DampingParameters::gxtb_2025_defaults()};
    let model=Electrostatics::from_reference_distances_with_dipole_response_scales(Array2::from_elem((2,2),1.9_f32 as f64),damping,TermWeights::all_multipole_terms(),scales.clone()).unwrap().with_periodic_higher_rank_cutoff(13.0,3.0).unwrap();
    let mu=Array2::from_shape_fn((3,2),|(c,a)|f.moments[a].dipole[c] as f64);
    let q=Array2::from_shape_fn((6,2),|(c,a)|if c<4 {f.moments[a].q0[c] as f64}else{f.moments[a].q1[c-4] as f64});
    let energy=|s:&Structure,m:&Electrostatics|{let e=m.variational_energy_terms(s,&[0.0;2],&mu,&q).unwrap();e.dipole_quadrupole+e.quadrupole_quadrupole};
    let (actual,status)=AesHarness::with_entry(&context,&f,"gxtb_response_aes_higher_main").run();assert_eq!(status,0);
    assert_eq!(actual[f.tasks.len()],[123.25;32]);
    let scalar=actual[..f.tasks.len()].iter().map(|r|r[3] as f64).sum::<f64>();
    assert!((scalar-energy(&structure,&model)).abs()<2e-8,"higher AES energy {scalar:e} != {:e}",energy(&structure,&model));
    let reference=model.periodic_rank_gradient_sigma_and_scale_adjoints(&structure,&[0.0;2],&mu,&q).unwrap();
    let mut gradient=Array2::<f64>::zeros((2,3));let mut sigma=Array2::<f64>::zeros((3,3));let mut cn=[0.0;2];
    for (t,r) in f.tasks.iter().zip(&actual){for a in 0..3{gradient[[t.atom_ws[0] as usize,a]]+=r[a] as f64;gradient[[t.atom_ws[1] as usize,a]]+=r[4+a] as f64;for b in 0..3{sigma[[a,b]]+=r[12+4*a+b] as f64;}}cn[t.atom_ws[0] as usize]+=r[24] as f64;cn[t.atom_ws[1] as usize]+=r[25] as f64;}
    for atom in 0..2 {
        for axis in 0..3 {
            let expected = reference.gradient[3][[atom, axis]] + reference.gradient[4][[atom, axis]];
            assert!((gradient[[atom, axis]] - expected).abs() < 2e-8);
        }
    }
    for a in 0..3{for b in 0..3{let expected=reference.sigma[3][[a,b]]+reference.sigma[4][[a,b]];assert!((sigma[[a,b]]-expected).abs()<3e-8,"higher AES strain {} {}: {:e} != {expected:e}",a,b,sigma[[a,b]]);}}
    for a in 0..2{let ds=0.5*f.atoms[a].coefficients[0] as f64/(f.atoms[a].descriptor[0] as f64+1e-12).sqrt();assert!((cn[a]-ds*reference.scale_adjoint[3][a]).abs()<2e-8,"higher AES CN");}
    let mut invalid=f;
    invalid.params.weights[3]=0.0;
    let (records,status)=AesHarness::with_entry(&context,&invalid,"gxtb_response_aes_higher_main").run();
    assert_ne!(status,0);
    assert!(records[..invalid.tasks.len()].iter().flatten().all(|&v|v==0.0));
}

struct AesHarness<'a> {
    context: &'a WebGpuContext,
    output: wgpu::Buffer,
    status: wgpu::Buffer,
    step: Step,
    params: wgpu::Buffer,
    atoms: wgpu::Buffer,
    tasks: wgpu::Buffer,
    _keep: Vec<wgpu::Buffer>,
    count: usize,
}
impl<'a> AesHarness<'a> {
    fn new(context: &'a WebGpuContext, f: &AesFixture) -> Self {
        Self::with_entry(context, f, "gxtb_response_aes_main")
    }
    fn with_entry(context: &'a WebGpuContext, f: &AesFixture, entry: &'static str) -> Self {
        assert_eq!(size_of::<AesParams>(), 112);
        assert_eq!(size_of::<AesMoment>(), 48);
        assert_eq!(size_of::<AesTask>(), 32);
        let params = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("AES mutable params"),
            size: 112,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        context.write_buffer(&params, 0, bytemuck::bytes_of(&f.params));
        let atoms = context
            .create_output::<GeometryAtom>("AES device geometry", f.atoms.len())
            .unwrap();
        context.write_buffer(&atoms, 0, bytemuck::cast_slice(&f.atoms));
        let moments = context
            .create_storage("AES accepted multipoles", &f.moments)
            .unwrap();
        let tasks = context
            .create_output::<AesTask>("AES topology", f.tasks.len())
            .unwrap();
        context.write_buffer(&tasks, 0, bytemuck::cast_slice(&f.tasks));
        let images = context
            .create_storage("AES integer images", &f.images)
            .unwrap();
        let output = context
            .create_output::<[f32; 32]>("AES response records", f.tasks.len() + 1)
            .unwrap();
        let mut poison = vec![[f32::NAN; 32]; f.tasks.len() + 1];
        poison[f.tasks.len()] = [123.25; 32];
        context.write_buffer(&output, 0, bytemuck::cast_slice(&poison));
        let status = context.create_output::<u32>("AES status", 1).unwrap();
        let step = shader_step(
            context,
            entry,
            &[
                (0, &params),
                (1, &atoms),
                (2, &moments),
                (3, &tasks),
                (4, &images),
                (5, &output),
                (6, &status),
            ],
            [2, f.tasks.len().div_ceil(128) as u32, 1],
        );
        Self {
            context,
            output,
            status,
            step,
            params,
            atoms,
            tasks,
            _keep: vec![moments, images],
            count: f.tasks.len(),
        }
    }
    fn run(&self) -> (Vec<[f32; 32]>, u32) {
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.clear_buffer(&self.status, 0, None);
        self.step.encode(self.context, &mut encoder);
        self.context
            .begin_readback_many(
                encoder,
                &[(&self.output, (self.count + 1) * 128), (&self.status, 4)],
                "AES shader test",
            )
            .unwrap()
            .wait_decode(|s| {
                Ok((
                    pod_slice_from_bytes::<[f32; 32]>(s[0], self.count + 1, "AES response")?
                        .to_vec(),
                    pod_slice_from_bytes::<u32>(s[1], 1, "AES status")?[0],
                ))
            })
            .unwrap()
    }
}
fn dot(a: [Jet; 3], b: [Jet; 3]) -> Jet {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [Jet; 3], b: [Jet; 3]) -> [Jet; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn translate(cell: [[Jet; 3]; 3], image: [i32; 4]) -> [Jet; 3] {
    std::array::from_fn(|c| {
        cell[0][c] * f64::from(image[0])
            + cell[1][c] * f64::from(image[1])
            + cell[2][c] * f64::from(image[2])
    })
}
fn qmul(m: AesMoment, v: [Jet; 3]) -> [Jet; 3] {
    let q = m.q0.map(f64::from);
    let t = m.q1.map(f64::from);
    [
        v[0] * q[0] + v[1] * q[1] + v[2] * q[3],
        v[0] * q[1] + v[1] * q[2] + v[2] * t[0],
        v[0] * q[3] + v[1] * t[0] + v[2] * t[1],
    ]
}
fn qtrace(m: AesMoment) -> f64 {
    f64::from(m.q0[0]) + f64::from(m.q0[2]) + f64::from(m.q1[1])
}
fn energy(f: &AesFixture, t: AesTask, cell: [[Jet; 3]; 3], r: [Jet; 3], cn: [Jet; 2]) -> Jet {
    let [i, j, ws, nws] = t.atom_ws;
    let i = i as usize;
    let j = j as usize;
    let qi = f64::from(f.atoms[i].descriptor[1]);
    let qj = f64::from(f.atoms[j].descriptor[1]);
    let one = Jet::constant(1.0);
    let scale = |coordination: Jet, atom: usize| {
        one + ((coordination + Jet::constant(1e-12)).sqrt() - Jet::constant(1e-6))
            * f64::from(f.atoms[atom].coefficients[0])
    };
    let si = scale(cn[0], i);
    let sj = scale(cn[1], j);
    let ti = f.moments[i];
    let tj = f.moments[j];
    let mi = std::array::from_fn(|a| si * f64::from(ti.dipole[a]));
    let mj = std::array::from_fn(|a| sj * f64::from(tj.dipole[a]));
    let qa = std::array::from_fn(|a| mi[a] * qj - mj[a] * qi);
    let trace = qj * qtrace(ti) + qi * qtrace(tj);
    let mm = dot(mi, mj);
    let qv = |v: [Jet; 3]| {
        let ti = qmul(ti, v);
        let tj = qmul(tj, v);
        std::array::from_fn(|a| ti[a] * qj + tj[a] * qi)
    };
    let d = f.params.damping.map(f64::from);
    let w = f.params.weights.map(f64::from);
    let alpha = w[3];
    let determinant = dot(cell[0], cross(cell[1], cell[2]));
    let inverse_volume = determinant.recip();
    let fac = inverse_volume * (4.0 * std::f64::consts::PI * determinant.value.signum());
    let recip = [
        cross(cell[1], cell[2]),
        cross(cell[2], cell[0]),
        cross(cell[0], cell[1]),
    ]
    .map(|v| v.map(|x| x * inverse_volume * std::f64::consts::TAU));
    let mut sum = Jet::default();
    let image_weight = f64::from(nws).recip();
    let asym = if f.params.counts[3] == 2 {
        [1.0; 2]
    } else {
        [d[0], d[1]]
    };
    for ws in &f.images[ws as usize..(ws + nws) as usize] {
        let shift = translate(cell, *ws);
        let rij = std::array::from_fn::<_, 3, _>(|a| r[a] + shift[a]);
        for img in
            &f.images[f.params.ewald[0] as usize..(f.params.ewald[0] + f.params.ewald[1]) as usize]
        {
            let shift = translate(cell, *img);
            let v = std::array::from_fn(|a| rij[a] + shift[a]);
            let r2 = dot(v, v);
            if r2.value < 1.4901161193847656e-8_f64.powi(2) {
                continue;
            }
            let r = r2.sqrt();
            let expt = (r2 * (-alpha * alpha)).exp() * std::f64::consts::PI.sqrt().recip();
            let e1 = (-(r * alpha).erf() / r + expt * (2.0 * alpha)) / r2;
            let e2 = (e1 + expt * (4.0 * alpha.powi(3) / 3.0)) / r2;
            let distance = r - Jet::constant(f64::from(t.parameters[0]));
            let f3 = (one + (distance * d[2]).erf()) * (0.5 * d[0]);
            let f5 = (one + (distance * d[3]).erf()) * (0.5 * d[1]);
            let sd = f3 / (r * r2) + e1 * asym[0];
            let diag = f5 / (r * r2) + e1 * asym[1];
            let rank = f5 / (r * r2 * r2) + e2 * asym[1];
            sum = sum
                + (dot(qa, v) * sd * w[0]
                    + (mm * diag - dot(mi, v) * dot(mj, v) * rank * 3.0) * w[1]
                    + (dot(v, qv(v)) * rank - diag * (trace / 3.0)) * w[2])
                    * image_weight;
        }
        for img in
            &f.images[f.params.ewald[2] as usize..(f.params.ewald[2] + f.params.ewald[3]) as usize]
        {
            let g = translate(recip, *img);
            let g2 = dot(g, g);
            if g2.value < 1.4901161193847656e-8 {
                continue;
            }
            let pref = fac * (g2 * (-0.25 / (alpha * alpha))).exp() / g2;
            let phase = dot(rij, g);
            let (sin, cos) = phase.value.sin_cos();
            let sine = phase.compose(sin, cos, -sin);
            let cosine = phase.compose(cos, -sin, -cos);
            let (sd_factor, sq_factor) = if f.params.counts[3] == 2 {
                (2.0, 1.0)
            } else {
                (1.0, -1.0 / 3.0)
            };
            sum = sum
                + pref
                    * (sine * dot(qa, g) * (sd_factor * w[0] * asym[0])
                        + cosine
                            * (dot(mi, g) * dot(mj, g) * w[1]
                                + dot(g, qv(g)) * (sq_factor * w[2]))
                            * asym[1])
                    * image_weight;
        }
    }
    sum = sum + fac * (mm * (0.5 * w[1]) - Jet::constant(w[2] * trace / 9.0)) * asym[1];
    if i == j {
        let self_term = mm * (-4.0 / 3.0 * w[1]) + Jet::constant(4.0 / 9.0 * w[2] * trace);
        sum =
            (sum + self_term * (asym[1] * alpha.powi(3) / std::f64::consts::PI.sqrt())) * 0.5;
    }
    sum
}
fn expected(f: &AesFixture, t: AesTask) -> [f64; 32] {
    let i = t.atom_ws[0] as usize;
    let j = t.atom_ws[1] as usize;
    let r = std::array::from_fn(|c| {
        if i == j {
            Jet::default()
        } else {
            Jet::constant(f64::from(f.atoms[j].position[c]) - f64::from(f.atoms[i].position[c]))
        }
    });
    let cell = f
        .params
        .cell
        .map(|c| std::array::from_fn(|axis| Jet::constant(f64::from(c[axis]))));
    let cn = [
        Jet::constant(f64::from(f.atoms[i].descriptor[0])),
        Jet::constant(f64::from(f.atoms[j].descriptor[0])),
    ];
    let mut out = [0.0; 32];
    out[3] = energy(f, t, cell, r, cn).value;
    for a in 0..3 {
        if i != j {
            let mut coordinate = r;
            coordinate[a].x = 1.0;
            out[a] = -energy(f, t, cell, coordinate, cn).x;
            out[4 + a] = -out[a];
        }
        for b in 0..3 {
            let mut deformed = cell;
            for c in 0..3 {
                deformed[c][a].x = cell[c][b].value;
            }
            let mut coordinate = r;
            coordinate[a].x = r[b].value;
            out[12 + 4 * a + b] = energy(f, t, deformed, coordinate, cn).x;
        }
    }
    for e in 0..2 {
        let mut coordination = cn;
        coordination[e].x = 1.0;
        out[24 + e] = energy(f, t, cell, r, coordination).x;
    }
    if f.params.counts[3] == 1 {
        // The variational tensor represents symmetric strain. Independently
        // differentiate both affine components before forming that response.
        for a in 0..3 {
            for b in 0..a {
                let value = 0.5 * (out[12 + 4 * a + b] + out[12 + 4 * b + a]);
                out[12 + 4 * a + b] = value;
                out[12 + 4 * b + a] = value;
            }
        }
    }
    out
}
#[test]
fn direct_wgsl_aes_all_ranks_match_analytical_scalar_derivatives() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let mut f = AesFixture::synthetic(67);
    for weights in [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.73, 1.1, 0.81],
    ] {
        f.params.weights[..3].copy_from_slice(&weights);
        for mode in [0, 1] {
            f.params.counts[3] = mode;
            let graph = AesHarness::new(&context, &f);
            let expected = f.tasks.iter().map(|&t| expected(&f, t)).collect::<Vec<_>>();
            let (actual, status) = graph.run();
            assert_eq!(status, 0);
            check_records("aes_rank_response", &actual, &expected, 1.5e-7, 9e-6);
            let before = context.telemetry.snapshot();
            assert_eq!(graph.run(), (actual, 0));
            let io = context.telemetry.snapshot().delta_since(before);
            assert_eq!(io.upload_bytes, 0);
            assert_eq!(io.buffer_allocations, 0);
        }
    }
}
#[test]
fn direct_wgsl_aes_matches_maintained_cpu_gradient_sigma_and_scale_owners() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let mut f = AesFixture::synthetic(1);
    f.atoms.truncate(3);
    f.moments.truncate(3);
    f.params.cell = [
        [9.0, 0.0, 0.0, 0.0],
        [1.3, 9.5, 0.0, 0.0],
        [0.2, -0.7, 10.0, 0.0],
    ];
    let columns = f
        .params
        .cell
        .map(|c| Vector3::new(f64::from(c[0]), f64::from(c[1]), f64::from(c[2])));
    let cell = Matrix3::from_columns(&columns);
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        f.atoms
            .iter()
            .map(|a| {
                Point3::new(
                    f64::from(a.position[0]),
                    f64::from(a.position[1]),
                    f64::from(a.position[2]),
                )
            })
            .collect(),
    )
    .unwrap()
    .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk);
    for mode in [1, 2] {
        use crate::coulomb::multipole::GxtbPeriodicMultipoleDerivativeConvention;
        let convention = if mode == 2 {
            GxtbPeriodicMultipoleDerivativeConvention::UnscaledFirstDipoleNoTrace
        } else {
            GxtbPeriodicMultipoleDerivativeConvention::Variational
        };
        let geometry = crate::coulomb::multipole::periodic_multipole_geometry_f32_with_convention(
            &structure, convention,
        ).unwrap();
        let to_int = |matrix: Matrix3<f64>, v: [f32; 4]| {
            let p = matrix * Vector3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
            assert!(p.iter().all(|x| (x - x.round()).abs() < 1e-4));
            [
                p[0].round() as i32,
                p[1].round() as i32,
                p[2].round() as i32,
                0,
            ]
        };
        let inverse = cell.try_inverse().unwrap();
        f.images = geometry
            .direct_translations
            .iter()
            .map(|&v| to_int(inverse, v))
            .collect();
        let nd = f.images.len();
        f.images.extend(
            geometry
                .reciprocal_translations
                .iter()
                .map(|&v| to_int(cell.transpose() / (2.0 * std::f64::consts::PI), v)),
        );
        let nr = f.images.len() - nd;
        f.tasks.clear();
        for i in 0..3 {
            for j in 0..=i {
                let begin = f.images.len();
                let pair = i * 3 + j;
                for slot in geometry.pair_offsets[pair]..geometry.pair_offsets[pair + 1] {
                    f.images.push(to_int(
                        inverse,
                        geometry.ws_translations[geometry.image_indices[slot as usize] as usize],
                    ));
                }
                f.tasks.push(AesTask {
                    atom_ws: [
                        i as u32,
                        j as u32,
                        begin as u32,
                        (f.images.len() - begin) as u32,
                    ],
                    parameters: [1.9, 0.0, 0.0, 0.0],
                });
            }
        }
        f.params.counts = [f.tasks.len() as u32, 3, f.images.len() as u32, 1];
        f.params.ewald = [0, nd as u32, nd as u32, nr as u32];
        f.params.weights = [1.0, 1.0, 1.0, geometry.alpha];
        let damping = DampingParameters {
            k3: f64::from(f.params.damping[0]),
            k5: f64::from(f.params.damping[1]),
            k3s: f64::from(f.params.damping[2]),
            k5s: f64::from(f.params.damping[3]),
            ..DampingParameters::gxtb_2025_defaults()
        };
        let scales = f
            .atoms
            .iter()
            .map(|a| {
                1.0 + f64::from(a.coefficients[0])
                    * ((f64::from(a.descriptor[0]) + 1e-12).sqrt() - 1e-6)
            })
            .collect::<Vec<_>>();
        let ds = f
            .atoms
            .iter()
            .map(|a| 0.5 * f64::from(a.coefficients[0]) / (f64::from(a.descriptor[0]) + 1e-12).sqrt())
            .collect::<Vec<_>>();
        let charges = f
            .atoms
            .iter()
            .map(|a| f64::from(a.descriptor[1]))
            .collect::<Vec<_>>();
        let dipoles = Array2::from_shape_fn((3, 3), |(c, a)| f64::from(f.moments[a].dipole[c]));
        let quads = Array2::from_shape_fn((6, 3), |(c, a)| {
            if c < 4 {
                f64::from(f.moments[a].q0[c])
            } else {
                f64::from(f.moments[a].q1[c - 4])
            }
        });
        let model = Electrostatics::from_reference_distances_with_dipole_response_scales(
            Array2::from_elem((3, 3), f64::from(1.9_f32)),
            damping,
            TermWeights::all_multipole_terms(),
            scales,
        )
        .unwrap();
        f.params.counts[3] = mode;
        let owner = if mode == 2 {
            model
                .clone()
                .with_unscaled_dipole_no_trace_periodic_derivatives()
        } else {
            model.clone()
        };
        let expected = owner
            .periodic_rank_gradient_sigma_and_scale_adjoints(&structure, &charges, &dipoles, &quads)
            .unwrap();
        let graph = AesHarness::new(&context, &f);
        let (actual, status) = graph.run();
        assert_eq!(status, 0);
        let mut gradient = Array2::<f64>::zeros((3, 3));
        let mut sigma = Array2::<f64>::zeros((3, 3));
        let mut cn = [0.0; 3];
        for (t, r) in f.tasks.iter().zip(&actual) {
            let i = t.atom_ws[0] as usize;
            let j = t.atom_ws[1] as usize;
            for c in 0..3 {
                gradient[[i, c]] += f64::from(r[c]);
                gradient[[j, c]] += f64::from(r[4 + c]);
                for d in 0..3 {
                    sigma[[c, d]] += f64::from(r[12 + 4 * c + d]);
                }
            }
            cn[i] += f64::from(r[24]);
            cn[j] += f64::from(r[25]);
        }
        let mut maxg = 0.0_f64;
        let mut maxs = 0.0_f64;
        let mut maxcn = 0.0_f64;
        for a in 0..3 {
            for c in 0..3 {
                maxg = maxg.max(
                    (gradient[[a, c]] - expected.gradient[..3].iter().map(|v| v[[a, c]]).sum::<f64>())
                        .abs(),
                );
                maxs = maxs.max(
                    (sigma[[a, c]] - expected.sigma[..3].iter().map(|v| v[[a, c]]).sum::<f64>()).abs(),
                );
            }
            maxcn = maxcn.max(
                (cn[a] - ds[a] * expected.scale_adjoint[..3].iter().map(|v| v[a]).sum::<f64>()).abs(),
            );
        }
        eprintln!(
            "DIRECT_WGSL aes_cpu_owner mode={mode} gradient={maxg:e} sigma={maxs:e} cn={maxcn:e}"
        );
        assert!(maxg < 3e-7 && maxs < 4e-7 && maxcn < 2e-7);
    }
}
#[test]
fn direct_wgsl_aes_invalid_records_and_cell_update_do_not_reuse_stale_outputs() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let mut f = AesFixture::synthetic(67);
    let graph = AesHarness::new(&context, &f);
    let first = graph.run();
    assert_eq!(first.1, 0);
    let mut bad = f.tasks.clone();
    bad[0].atom_ws[2] = u32::MAX;
    context.write_buffer(&graph.tasks, 0, bytemuck::cast_slice(&bad));
    let failure = graph.run();
    assert_eq!(failure.1, 1);
    assert_eq!(failure.0[0], [0.0; 32]);
    context.write_buffer(&graph.tasks, 0, bytemuck::cast_slice(&f.tasks));
    assert_eq!(graph.run(), first);
    f.params.cell[1][0] += 0.37;
    context.write_buffer(&graph.params, 0, bytemuck::bytes_of(&f.params));
    let expected = f.tasks.iter().map(|&t| expected(&f, t)).collect::<Vec<_>>();
    let (actual, status) = graph.run();
    assert_eq!(status, 0);
    check_records("aes_new_cell_response", &actual, &expected, 1.5e-7, 9e-6);
    f.atoms[0].descriptor[0] = f32::NAN;
    context.write_buffer(&graph.atoms, 0, bytemuck::cast_slice(&f.atoms));
    assert_eq!(graph.run().1, 4);
}
