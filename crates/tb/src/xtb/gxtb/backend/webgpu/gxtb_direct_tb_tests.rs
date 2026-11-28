//! Analytical scalar energy references for the direct TB shaders.
use super::*;
use mctc::hyperdual::HyperDual as Jet;
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TbParams {
    counts: [u32; 4],
    ewald: [u32; 4],
    tb3: [u32; 4],
    values: [f32; 4],
    switches: [f32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TbShell {
    owner: [u32; 4],
    charge: [f32; 4],
    hardness: [f32; 4],
}
struct TbFixture {
    params: TbParams,
    atoms: Vec<GeometryAtom>,
    shells: Vec<TbShell>,
    images: Vec<[i32; 4]>,
    tasks: Vec<[u32; 4]>,
}
impl TbFixture {
    fn new(count: usize, kind: u32) -> Self {
        let (geometry, atoms, _) = geometry_fixture(count);
        let mut images = Vec::new();
        for i in -1..=1 {
            for j in -1..=1 {
                for k in -1..=1 {
                    images.push([i, j, k, 0]);
                }
            }
        }
        let reciprocal_base = images.len();
        for i in -2..=2 {
            for j in -2..=2 {
                for k in -2..=2 {
                    images.push([i, j, k, 0]);
                }
            }
        }
        let ws = images.len();
        images.extend_from_slice(&[[0, 0, 0, 0], [1, 0, 0, 0]]);
        let owners = [0, 1, 1, 2, 3, 3];
        let shells = owners
            .into_iter()
            .enumerate()
            .map(|(i, a)| TbShell {
                owner: [a, 0, 0, 0],
                charge: [
                    -0.29 + 0.097 * i as f32,
                    0.071 - 0.029 * i as f32,
                    -0.31 + 0.012 * i as f32,
                    0.11 + 0.015 * i as f32,
                ],
                hardness: [
                    0.47 + 0.051 * i as f32,
                    0.17 - 0.013 * i as f32,
                    0.23 + 0.019 * i as f32,
                    0.0,
                ],
            })
            .collect::<Vec<_>>();
        let tasks = (0..count)
            .map(|i| {
                let a = i % 6;
                let b = (i / 6) % 6;
                if kind == 2 {
                    [a as u32, a as u32, ws as u32, 1]
                } else {
                    [
                        a as u32,
                        b as u32,
                        ws as u32,
                        if owners[a] == owners[b] {
                            1
                        } else {
                            1 + (i % 2) as u32
                        },
                    ]
                }
            })
            .collect();
        Self {
            params: TbParams {
                counts: [count as u32, 4, 6, images.len() as u32],
                ewald: [0, 27, reciprocal_base as u32, 125],
                tb3: [0, 27, 0, 0],
                values: [0.41, 5.2, 0.294621155, 1.0e-12],
                switches: [0.025, 0.666666666, 1.0, 1.0e-6],
                cell: geometry.cell,
            },
            atoms,
            shells,
            images,
            tasks,
        }
    }
}
struct TbHarness<'a> {
    context: &'a WebGpuContext,
    params: wgpu::Buffer,
    tasks: wgpu::Buffer,
    atoms: wgpu::Buffer,
    output: wgpu::Buffer,
    status: wgpu::Buffer,
    step: Step,
    _keep: Vec<wgpu::Buffer>,
    count: usize,
}
impl<'a> TbHarness<'a> {
    fn new(context: &'a WebGpuContext, f: &TbFixture, kind: u32) -> Self {
        assert_eq!(size_of::<TbParams>(), 128);
        assert_eq!(size_of::<TbShell>(), 48);
        let params = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("TB response mutable geometry params"),
            size: size_of::<TbParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        context.write_buffer(&params, 0, bytemuck::bytes_of(&f.params));
        let atoms = context
            .create_output::<GeometryAtom>("TB response atoms", f.atoms.len())
            .unwrap();
        context.write_buffer(&atoms, 0, bytemuck::cast_slice(&f.atoms));
        let tasks = context
            .create_output::<[u32; 4]>("TB response WS tasks", f.tasks.len())
            .unwrap();
        context.write_buffer(&tasks, 0, bytemuck::cast_slice(&f.tasks));
        let shells = context
            .create_storage("TB response shells", &f.shells)
            .unwrap();
        let images = context
            .create_storage("TB response integer images", &f.images)
            .unwrap();
        let output = context
            .create_output::<[f32; 32]>("TB response records", f.tasks.len() + 1)
            .unwrap();
        let mut poison = vec![[f32::NAN; 32]; f.tasks.len() + 1];
        poison[f.tasks.len()] = [123.25; 32];
        context.write_buffer(&output, 0, bytemuck::cast_slice(&poison));
        let status = context
            .create_output::<u32>("TB response status", 1)
            .unwrap();
        let entries = [
            "gxtb_response_tb12_main",
            "gxtb_response_tb3_main",
            "gxtb_response_tb1_onsite_main",
        ];
        let step = shader_step(
            context,
            entries[kind as usize],
            &[
                (0, &params),
                (1, &atoms),
                (2, &shells),
                (3, &tasks),
                (4, &images),
                (5, &output),
                (6, &status),
            ],
            [2, f.tasks.len().div_ceil(128) as u32, 1],
        );
        Self {
            context,
            params,
            tasks,
            atoms,
            output,
            status,
            step,
            _keep: vec![shells, images],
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
                "TB direct test",
            )
            .unwrap()
            .wait_decode(|s| {
                Ok((
                    pod_slice_from_bytes::<[f32; 32]>(s[0], self.count + 1, "TB records")?.to_vec(),
                    pod_slice_from_bytes::<u32>(s[1], 1, "TB status")?[0],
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
fn tb_energy(
    f: &TbFixture,
    t: [u32; 4],
    kind: u32,
    cell: [[Jet; 3]; 3],
    displacement: [Jet; 3],
    cn: [Jet; 2],
) -> Jet {
    let si = f.shells[t[0] as usize];
    let sj = f.shells[t[1] as usize];
    let i = si.owner[0] as usize;
    let j = sj.owner[0] as usize;
    let qi = f64::from(si.charge[0]);
    let qj = f64::from(sj.charge[0]);
    let p = f.params.values.map(f64::from);
    let switches = f.params.switches.map(f64::from);
    let one = Jet::constant(1.0);
    let shell_scaling = |cn: Jet, scale: f32| {
        one + ((cn + Jet::constant(p[3])).sqrt() - Jet::constant(switches[3])) * f64::from(scale)
    };
    if kind == 2 {
        let q = f64::from(f.atoms[i].descriptor[1]);
        let gate = 1.0
            + 0.5
                * switches[0]
                * (libm::erf((q - switches[1]) * switches[2])
                    + libm::erf((q + switches[1]) * switches[2]));
        return shell_scaling(cn[0], si.charge[3]) * (qi * gate * f64::from(si.charge[2]));
    }
    let ui = shell_scaling(cn[0], si.hardness[1]) * f64::from(si.hardness[0]);
    let uj = shell_scaling(cn[1], sj.hardness[1]) * f64::from(sj.hardness[0]);
    let h = (ui.recip() + uj.recip()) * 0.5;
    let gamma = h.recip();
    if kind == 1 {
        let k = f64::from(1.3_f32);
        let c = f64::from(2.3_f32);
        let self_k = f64::from(0.2093327496_f32);
        let mut tau = Jet::default();
        for image in
            &f.images[f.params.tb3[0] as usize..(f.params.tb3[0] + f.params.tb3[1]) as usize]
        {
            let translation = translate(cell, *image);
            let v = std::array::from_fn(|c| displacement[c] - translation[c]);
            let r2 = dot(v, v);
            if r2.value <= 1e-24 {
                if i == j {
                    tau = tau - gamma * gamma * self_k;
                }
            } else {
                let hr = h * r2.sqrt();
                tau = tau + (hr - hr * hr * (0.5 * k)) * (hr * -k).exp() * c;
            }
        }
        return tau * (f64::from(si.hardness[2]) * qi * qi * qj / 3.0);
    }
    let volume = dot(cell[0], cross(cell[1], cell[2]));
    let inverse_volume = volume.recip();
    let recip = [
        cross(cell[1], cell[2]),
        cross(cell[2], cell[0]),
        cross(cell[0], cell[1]),
    ]
    .map(|v| v.map(|x| x * inverse_volume * std::f64::consts::TAU));
    let mut kernel = Jet::default();
    let image_weight = f64::from(t[3]).recip();
    for ws in &f.images[t[2] as usize..(t[2] + t[3]) as usize] {
        let shift = translate(cell, *ws);
        let rij = std::array::from_fn::<_, 3, _>(|c| displacement[c] - shift[c]);
        for image in
            &f.images[f.params.ewald[0] as usize..(f.params.ewald[0] + f.params.ewald[1]) as usize]
        {
            let shift = translate(cell, *image);
            let v = std::array::from_fn(|c| rij[c] + shift[c]);
            let r2 = dot(v, v);
            if r2.value < 1.4901161193847656e-8_f64.powi(2) {
                continue;
            }
            let r = r2.sqrt();
            let x = r + Jet::constant(1.0 - p[1]);
            let cutoff = if x.value <= 0.0 {
                one
            } else if x.value >= 1.0 {
                Jet::default()
            } else {
                one + x * x * x * (Jet::constant(-10.0) + x * (Jet::constant(15.0) - x * 6.0))
            };
            kernel = kernel
                + (cutoff / (r + (r * -p[2]).exp() * h) + (one - cutoff - (r * p[0]).erf()) / r)
                    * image_weight;
        }
        for image in
            &f.images[f.params.ewald[2] as usize..(f.params.ewald[2] + f.params.ewald[3]) as usize]
        {
            let g = translate(recip, *image);
            let g2 = dot(g, g);
            if g2.value < 1.4901161193847656e-8 {
                continue;
            }
            let phase = dot(rij, g);
            let (sine, cosine) = phase.value.sin_cos();
            kernel = kernel
                + phase.compose(cosine, -sine, -cosine)
                    * (g2 * (-0.25 / (p[0] * p[0]))).exp()
                    * inverse_volume
                    / g2
                    * (4.0 * std::f64::consts::PI * volume.value.signum() * image_weight);
        }
        if i == j {
            kernel = kernel
                + (gamma - Jet::constant(std::f64::consts::FRAC_2_SQRT_PI * p[0])) * image_weight;
        }
    }
    // SI Eq. 86 excludes the central onsite pair. The complete image
    // sum remains present even when both shell labels belong to one atom.
    let pair_weight = if t[0] == t[1] { 0.5 } else { 1.0 };
    let reference = pair_weight
        * (qi * f64::from(sj.charge[1]) + qj * f64::from(si.charge[1]));
    let onsite = if i == j { gamma } else { Jet::default() };
    kernel * (pair_weight * qi * qj) + (kernel - onsite) * reference
}
fn expected(f: &TbFixture, t: [u32; 4], kind: u32) -> [f64; 32] {
    let i = f.shells[t[0] as usize].owner[0] as usize;
    let j = f.shells[t[1] as usize].owner[0] as usize;
    let r = std::array::from_fn::<_, 3, _>(|c| {
        if i == j {
            0.0
        } else {
            f64::from(f.atoms[i].position[c]) - f64::from(f.atoms[j].position[c])
        }
    })
    .map(Jet::constant);
    let cell = f
        .params
        .cell
        .map(|v| std::array::from_fn(|c| Jet::constant(f64::from(v[c]))));
    let cn = [
        f64::from(f.atoms[i].descriptor[0]),
        f64::from(f.atoms[j].descriptor[0]),
    ]
    .map(Jet::constant);
    let mut out = [0.0; 32];
    out[3] = tb_energy(f, t, kind, cell, r, cn).value;
    for axis in 0..3 {
        if i != j {
            let mut position = r;
            position[axis].x = 1.0;
            out[axis] = tb_energy(f, t, kind, cell, position, cn).x;
            out[4 + axis] = -out[axis];
        }
        for other in 0..3 {
            let mut strain_cell = cell;
            let mut strain_r = r;
            strain_r[axis].x = r[other].value;
            for vector in &mut strain_cell {
                vector[axis].x = vector[other].value;
            }
            out[12 + 4 * axis + other] = tb_energy(f, t, kind, strain_cell, strain_r, cn).x;
        }
    }
    for endpoint in 0..2 {
        let mut coordination = cn;
        coordination[endpoint].x = 1.0;
        out[24 + endpoint] = tb_energy(f, t, kind, cell, r, coordination).x;
    }
    out
}
fn check_tb(kind: u32) {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let f = TbFixture::new(131, kind);
    let graph = TbHarness::new(&context, &f, kind);
    let reference = f
        .tasks
        .iter()
        .map(|&t| expected(&f, t, kind))
        .collect::<Vec<_>>();
    let (actual, status) = graph.run();
    assert_eq!(status, 0);
    check_records(
        if kind == 0 {
            "tb12_ewald"
        } else {
            "tb3"
        },
        &actual,
        &reference,
        2e-7,
        8e-6,
    );
    assert!(f
        .tasks
        .iter()
        .zip(&reference)
        .any(
            |(t, v)| f.shells[t[0] as usize].owner[0] == f.shells[t[1] as usize].owner[0]
                && v[12].abs() > 1e-8
        ));
    let before = context.telemetry.snapshot();
    assert_eq!(graph.run(), (actual, 0));
    let io = context.telemetry.snapshot().delta_since(before);
    assert_eq!(io.upload_bytes, 0);
    assert_eq!(io.buffer_allocations, 0);
}
#[test]
fn direct_wgsl_tb12_ewald_matches_energy_gradient_cn_and_all_strain_components() {
    check_tb(0);
}
#[test]
fn direct_wgsl_tb3_matches_directed_cubic_energy_self_images_and_cn() {
    check_tb(1);
}
#[test]
fn direct_wgsl_tb1_onsite_matches_sqrt_cn_and_half_weighted_gate() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let f = TbFixture::new(67, 2);
    let graph = TbHarness::new(&context, &f, 2);
    let (actual, status) = graph.run();
    assert_eq!(status, 0);
    for (record, &t) in actual.iter().zip(&f.tasks) {
        let reference = expected(&f, t, 2);
        for c in 0..32 {
            let error = (f64::from(record[c]) - reference[c]).abs();
            assert!(error < 3e-8 + 4e-6 * reference[c].abs());
        }
    }
    assert!(actual.iter().take(67).any(|v| v[24].abs() > 1e-4));
    assert_eq!(actual[67], [123.25; 32]);
}
#[test]
fn direct_wgsl_tb_rejects_invalid_geometry_ws_and_recovers_without_reallocation() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let mut f = TbFixture::new(67, 0);
    let graph = TbHarness::new(&context, &f, 0);
    let first = graph.run();
    assert_eq!(first.1, 0);
    let mut tasks = f.tasks.clone();
    tasks[0][2] = u32::MAX;
    context.write_buffer(&graph.tasks, 0, bytemuck::cast_slice(&tasks));
    let failed = graph.run();
    assert_eq!(failed.1, 1);
    assert_eq!(failed.0[0], [0.0; 32]);
    context.write_buffer(&graph.tasks, 0, bytemuck::cast_slice(&f.tasks));
    f.atoms[0].descriptor[0] = -1.0;
    context.write_buffer(&graph.atoms, 0, bytemuck::cast_slice(&f.atoms));
    assert_eq!(graph.run().1, 2);
    f.atoms[0].descriptor[0] = 0.1;
    context.write_buffer(&graph.atoms, 0, bytemuck::cast_slice(&f.atoms));
    assert_eq!(graph.run(), first);
    f.params.cell[0][1] += 0.17;
    context.write_buffer(&graph.params, 0, bytemuck::bytes_of(&f.params));
    let expected = f
        .tasks
        .iter()
        .map(|&t| expected(&f, t, 0))
        .collect::<Vec<_>>();
    let (actual, status) = graph.run();
    assert_eq!(status, 0);
    check_records("tb12_new_skew_cell", &actual, &expected, 2e-7, 8e-6);
}
