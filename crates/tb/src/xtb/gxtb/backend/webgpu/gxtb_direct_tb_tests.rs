//! Independent energy finite differences for the direct TB shader owners.
use super::*;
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
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn translate(cell: [[f64; 3]; 3], image: [i32; 4]) -> [f64; 3] {
    std::array::from_fn(|c| (0..3).map(|a| cell[a][c] * f64::from(image[a])).sum())
}
fn tb_energy(
    f: &TbFixture,
    t: [u32; 4],
    kind: u32,
    cell: [[f64; 3]; 3],
    displacement: [f64; 3],
    cn: [f64; 2],
) -> f64 {
    let si = f.shells[t[0] as usize];
    let sj = f.shells[t[1] as usize];
    let i = si.owner[0] as usize;
    let j = sj.owner[0] as usize;
    let qi = f64::from(si.charge[0]);
    let qj = f64::from(sj.charge[0]);
    let p = f.params.values.map(f64::from);
    let switches = f.params.switches.map(f64::from);
    if kind == 2 {
        let q = f64::from(f.atoms[i].descriptor[1]);
        let gate = 1.0
            + 0.5
                * switches[0]
                * (libm::erf((q - switches[1]) * switches[2])
                    + libm::erf((q + switches[1]) * switches[2]));
        return qi
            * gate
            * f64::from(si.charge[2])
            * (1.0 + f64::from(si.charge[3]) * ((cn[0] + p[3]).sqrt() - switches[3]));
    }
    let ui = f64::from(si.hardness[0])
        * (1.0 + f64::from(si.hardness[1]) * ((cn[0] + p[3]).sqrt() - switches[3]));
    let uj = f64::from(sj.hardness[0])
        * (1.0 + f64::from(sj.hardness[1]) * ((cn[1] + p[3]).sqrt() - switches[3]));
    let h = 0.5 * (1.0 / ui + 1.0 / uj);
    let gamma = 1.0 / h;
    if kind == 1 {
        let k = f64::from(1.3_f32);
        let c = f64::from(2.3_f32);
        let self_k = f64::from(0.2093327496_f32);
        let mut tau = 0.0;
        for image in
            &f.images[f.params.tb3[0] as usize..(f.params.tb3[0] + f.params.tb3[1]) as usize]
        {
            let translation = translate(cell, *image);
            let v = std::array::from_fn(|c| displacement[c] - translation[c]);
            let r2 = dot(v, v);
            if r2 <= 1e-24 {
                if i == j {
                    tau -= self_k / (h * h);
                }
            } else {
                let hr = h * r2.sqrt();
                tau += (c * hr - 0.5 * k * c * hr * hr) * (-k * hr).exp();
            }
        }
        return f64::from(si.hardness[2]) * qi * qi * qj / 3.0 * tau;
    }
    let volume = dot(cell[0], cross(cell[1], cell[2]));
    let recip = [
        cross(cell[1], cell[2]),
        cross(cell[2], cell[0]),
        cross(cell[0], cell[1]),
    ]
    .map(|v| v.map(|x| 2.0 * std::f64::consts::PI / volume * x));
    let mut kernel = 0.0;
    for ws in &f.images[t[2] as usize..(t[2] + t[3]) as usize] {
        let shift = translate(cell, *ws);
        let rij = std::array::from_fn::<_, 3, _>(|c| displacement[c] - shift[c]);
        for image in
            &f.images[f.params.ewald[0] as usize..(f.params.ewald[0] + f.params.ewald[1]) as usize]
        {
            let shift = translate(cell, *image);
            let v = std::array::from_fn(|c| rij[c] + shift[c]);
            let r2 = dot(v, v);
            if r2 < 1.4901161193847656e-8_f64.powi(2) {
                continue;
            }
            let r = r2.sqrt();
            let x = r - p[1] + 1.0;
            let cutoff = if x <= 0.0 {
                1.0
            } else if x >= 1.0 {
                0.0
            } else {
                1.0 - 10.0 * x.powi(3) + 15.0 * x.powi(4) - 6.0 * x.powi(5)
            };
            kernel += (cutoff / (r + (-p[2] * r).exp() / gamma) + (1.0 - cutoff) / r
                - libm::erf(p[0] * r) / r)
                / f64::from(t[3]);
        }
        for image in
            &f.images[f.params.ewald[2] as usize..(f.params.ewald[2] + f.params.ewald[3]) as usize]
        {
            let g = translate(recip, *image);
            let g2 = dot(g, g);
            if g2 < 1.4901161193847656e-8 {
                continue;
            }
            kernel += dot(rij, g).cos() * 4.0 * std::f64::consts::PI / volume.abs()
                * (-0.25 * g2 / (p[0] * p[0])).exp()
                / g2
                / f64::from(t[3]);
        }
        if i == j {
            kernel += (gamma - 2.0 * p[0] / std::f64::consts::PI.sqrt()) / f64::from(t[3]);
        }
    }
    // SI Eq. 86 excludes the central onsite pair. The complete image
    // sum remains present even when both shell labels belong to one atom.
    let pair_weight = if t[0] == t[1] { 0.5 } else { 1.0 };
    let reference = pair_weight
        * (qi * f64::from(sj.charge[1]) + qj * f64::from(si.charge[1]));
    let onsite = if i == j { gamma } else { 0.0 };
    pair_weight * qi * qj * kernel + reference * (kernel - onsite)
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
    });
    let cell = f
        .params
        .cell
        .map(|v| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])]);
    let cn = [
        f64::from(f.atoms[i].descriptor[0]),
        f64::from(f.atoms[j].descriptor[0]),
    ];
    let mut out = [0.0; 32];
    let h = 2e-5;
    out[3] = tb_energy(f, t, kind, cell, r, cn);
    for axis in 0..3 {
        if i != j {
            let mut plus = r;
            let mut minus = r;
            plus[axis] += h;
            minus[axis] -= h;
            out[axis] = (tb_energy(f, t, kind, cell, plus, cn)
                - tb_energy(f, t, kind, cell, minus, cn))
                / (2.0 * h);
            out[4 + axis] = -out[axis];
        }
        for other in 0..3 {
            let mut plus_cell = cell;
            let mut minus_cell = cell;
            let mut plus_r = r;
            let mut minus_r = r;
            plus_r[axis] += h * r[other];
            minus_r[axis] -= h * r[other];
            for column in 0..3 {
                plus_cell[column][axis] += h * cell[column][other];
                minus_cell[column][axis] -= h * cell[column][other];
            }
            out[12 + 4 * axis + other] = (tb_energy(f, t, kind, plus_cell, plus_r, cn)
                - tb_energy(f, t, kind, minus_cell, minus_r, cn))
                / (2.0 * h);
        }
    }
    for endpoint in 0..2 {
        let mut plus = cn;
        let mut minus = cn;
        plus[endpoint] += h;
        minus[endpoint] -= h;
        out[24 + endpoint] = (tb_energy(f, t, kind, cell, r, plus)
            - tb_energy(f, t, kind, cell, r, minus))
            / (2.0 * h);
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
            "tb12_ewald_energy_fd"
        } else {
            "tb3_energy_fd"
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
    let mut maximum = 0.0_f64;
    for (record, &t) in actual.iter().zip(&f.tasks) {
        let reference = expected(&f, t, 2);
        for c in 0..32 {
            let error = (f64::from(record[c]) - reference[c]).abs();
            maximum = maximum.max(error);
            assert!(error < 3e-8 + 4e-6 * reference[c].abs());
        }
    }
    assert!(actual.iter().take(67).any(|v| v[24].abs() > 1e-4));
    assert_eq!(actual[67], [123.25; 32]);
    eprintln!("DIRECT_WGSL tb1_onsite records=67 max_abs_error={maximum:e}");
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
