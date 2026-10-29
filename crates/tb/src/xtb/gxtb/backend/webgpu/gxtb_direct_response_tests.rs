//! Shader-side acceptance. Every test requires a real native WebGPU device.
//! The f64 reference sees raw geometry/model inputs, never GPU output.
use super::*;
#[path = "gxtb_direct_aes_tests.rs"]
mod aes_tests;
#[path = "gxtb_direct_d4_tests.rs"]
mod d4_tests;
#[path = "gxtb_direct_eeqbc_tests.rs"]
mod eeqbc_tests;
#[path = "gxtb_direct_incidence_tests.rs"]
mod incidence_tests;
#[path = "gxtb_direct_integral_tests.rs"]
mod integral_tests;
#[path = "gxtb_direct_qvszp_tests.rs"]
mod qvszp_tests;
#[path = "gxtb_direct_tb_tests.rs"]
mod tb_tests;
use crate::repulsion::gxtb::{
    coordination_dependent_alpha, coordination_dependent_alpha_derivative, reduced_pair_alpha,
    reduced_pair_alpha_derivatives, repulsion_pair_kernel_derivatives, GxtbRepulsionDamping,
    GxtbRepulsionInverseKernel, GxtbRepulsionPair,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GeometryParams {
    meta: [u32; 4],
    cell: [[f32; 4]; 3],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GeometryAtom {
    position: [f32; 4],
    descriptor: [f32; 4],
    coefficients: [f32; 4],
    adjoint: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GeometryTask {
    atoms: [u32; 4],
    image_j: [i32; 4],
    image_k: [i32; 4],
    p: [[f32; 4]; 4],
}

fn shader_step(
    context: &WebGpuContext,
    entry: &'static str,
    buffers: &[(u32, &wgpu::Buffer)],
    groups: [u32; 3],
) -> Step {
    #[allow(unused_mut)]
    let mut kernel = find_kernel(entry).unwrap();
    #[cfg(not(feature = "precompiled-shaders"))]
    if std::env::var_os("CTB_WGSL_TEST_FROM_DISK").is_some() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("shaders/native_f32/wgsl")
            .join(kernel.source_name);
        kernel.source = Box::leak(std::fs::read_to_string(path).unwrap().into_boxed_str());
    }
    let pipeline = context.pipeline(kernel);
    let entries = buffers
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect::<Vec<_>>();
    let bind_group = context
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
    Step {
        pipeline,
        bind_group,
        groups,
    }
}

struct PairHarness<'a> {
    context: &'a WebGpuContext,
    _params: wgpu::Buffer,
    atom_buffer: wgpu::Buffer,
    task_buffer: wgpu::Buffer,
    output: wgpu::Buffer,
    status: wgpu::Buffer,
    step: Step,
    count: usize,
}
impl<'a> PairHarness<'a> {
    fn new(
        context: &'a WebGpuContext,
        entry: &'static str,
        params: GeometryParams,
        atoms: &[GeometryAtom],
        tasks: &[GeometryTask],
    ) -> Self {
        Self::with_extra(context, entry, params, atoms, tasks, &[])
    }
    fn with_extra(
        context: &'a WebGpuContext,
        entry: &'static str,
        params: GeometryParams,
        atoms: &[GeometryAtom],
        tasks: &[GeometryTask],
        extra: &[(u32, &wgpu::Buffer)],
    ) -> Self {
        assert_eq!(size_of::<GeometryParams>(), 64);
        assert_eq!(size_of::<GeometryAtom>(), 64);
        assert_eq!(size_of::<GeometryTask>(), 112);
        assert_eq!(params.meta[0] as usize, tasks.len());
        assert_eq!(params.meta[1] as usize, atoms.len());
        let upload = |label, bytes: &[u8]| {
            let buffer = context.create_output::<u8>(label, bytes.len()).unwrap();
            context.write_buffer(&buffer, 0, bytes);
            buffer
        };
        let params = context.create_uniform("direct response geometry params", &params);
        let atom_buffer = upload("direct response atoms", bytemuck::cast_slice(atoms));
        let task_buffer = upload("direct response tasks", bytemuck::cast_slice(tasks));
        let output = context
            .create_output::<[f32; 32]>("direct response records", tasks.len() + 1)
            .unwrap();
        let mut poison = vec![[f32::NAN; 32]; tasks.len() + 1];
        poison[tasks.len()] = [123.25; 32];
        context.write_buffer(&output, 0, bytemuck::cast_slice(&poison));
        let status = context
            .create_output::<u32>("direct response status", 1)
            .unwrap();
        let mut bindings = vec![
            (0, &params),
            (1, &atom_buffer),
            (2, &task_buffer),
            (3, &output),
            (4, &status),
        ];
        bindings.extend_from_slice(extra);
        if matches!(entry, "gxtb_response_d4_pair_main" | "gxtb_response_d4_atm_main")
            && !extra.iter().any(|(binding, _)| *binding == 6)
        {
            // This harness uses dense factors, so binding 6 is statically
            // required by the shared shader but never read in these tests.
            bindings.push((6, extra.iter().find(|(binding, _)| *binding == 5).expect("D4 factors").1));
        }
        let step = shader_step(
            context,
            entry,
            &bindings,
            [2, tasks.len().div_ceil(128) as u32, 1],
        );
        Self {
            context,
            _params: params,
            atom_buffer,
            task_buffer,
            output,
            status,
            step,
            count: tasks.len(),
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
                "direct geometry response test",
            )
            .unwrap()
            .wait_decode(|slices| {
                Ok((
                    pod_slice_from_bytes::<[f32; 32]>(slices[0], self.count + 1, "direct records")?
                        .to_vec(),
                    pod_slice_from_bytes::<u32>(slices[1], 1, "direct status")?[0],
                ))
            })
            .unwrap()
    }
}
fn geometry_fixture(count: usize) -> (GeometryParams, Vec<GeometryAtom>, Vec<GeometryTask>) {
    let atoms = (0..4)
        .map(|i| GeometryAtom {
            position: [
                0.1 + i as f32 * 1.1,
                -0.2 + i as f32 * 0.17,
                0.3 - i as f32 * 0.31,
                0.0,
            ],
            descriptor: [
                0.1 + i as f32 * 0.43,
                -0.21 + 0.13 * i as f32,
                0.91 + i as f32 * 0.11,
                0.17,
            ],
            coefficients: [1.1 + i as f32 * 0.41, 0.13, 0.027, 0.0],
            adjoint: [
                0.21 + i as f32 * 0.18,
                -0.31 + i as f32 * 0.07,
                0.41 - i as f32 * 0.15,
                -0.7,
            ],
        })
        .collect::<Vec<_>>();
    let tasks = (0..count)
        .map(|i| GeometryTask {
            atoms: [(i % 4) as u32, ((i / 4) % 4) as u32, 0, 2],
            image_j: [((i / 16) % 3) as i32 - 1, ((i / 48) % 3) as i32 - 1, 0, 0],
            image_k: [0; 4],
            p: [
                [0.31, 0.27, 0.83, 0.17],
                [0.051, 0.019, 1.5, 2.0],
                [0.61, 0.23, 0.0, 0.0],
                [12.0, 0.0, 0.0, 0.0],
            ],
        })
        .collect::<Vec<_>>();
    (
        GeometryParams {
            meta: [count as u32, atoms.len() as u32, 0, 0],
            cell: [
                [4.1, 0.2, -0.1, 0.0],
                [0.3, 4.7, 0.15, 0.0],
                [-0.2, 0.11, 5.2, 0.0],
            ],
        },
        atoms,
        tasks,
    )
}
fn displacement(params: GeometryParams, atoms: &[GeometryAtom], task: GeometryTask) -> [f64; 3] {
    std::array::from_fn(|c| {
        f64::from(atoms[task.atoms[0] as usize].position[c])
            - f64::from(atoms[task.atoms[1] as usize].position[c])
            - (0..3)
                .map(|a| f64::from(params.cell[a][c]) * f64::from(task.image_j[a]))
                .sum::<f64>()
    })
}
fn response_pair(g: [f64; 3], r: [f64; 3], same: bool, energy: f64, strain: bool) -> [f64; 32] {
    let mut out = [0.0; 32];
    out[3] = energy;
    for c in 0..3 {
        if !same {
            out[c] = g[c];
            out[4 + c] = -g[c];
        }
        if strain {
            for d in 0..3 {
                out[12 + 4 * c + d] = g[c] * r[d];
            }
        }
    }
    out
}
fn check_records(name: &str, actual: &[[f32; 32]], expected: &[[f64; 32]], abs: f64, rel: f64) {
    assert_eq!(actual.len(), expected.len() + 1);
    assert_eq!(actual[expected.len()], [123.25; 32], "tail was overwritten");
    let mut maximum = 0.0_f64;
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        for c in 0..32 {
            let error = (f64::from(a[c]) - e[c]).abs();
            maximum = maximum.max(error);
            assert!(
                a[c].is_finite() && error <= abs + rel * e[c].abs(),
                "{name} record={i} component={c} actual={} expected={} error={error:e}",
                a[c],
                e[c]
            );
        }
    }
    assert!(
        expected
            .iter()
            .any(|r| r[..3].iter().any(|v| v.abs() > 1.0e-5)),
        "vacuous forces"
    );
    eprintln!(
        "DIRECT_WGSL {name} records={} max_abs_error={maximum:e}",
        expected.len()
    );
}
fn repulsion_expected(
    params: GeometryParams,
    atoms: &[GeometryAtom],
    task: GeometryTask,
) -> [f64; 32] {
    let r = displacement(params, atoms, task);
    let r2 = r.iter().map(|v| v * v).sum::<f64>();
    if r2 < 1.0e-12 || r2 > f64::from(task.p[3][0]).powi(2) {
        return [0.0; 32];
    }
    let ai = atoms[task.atoms[0] as usize];
    let aj = atoms[task.atoms[1] as usize];
    let di = ai.descriptor.map(f64::from);
    let dj = aj.descriptor.map(f64::from);
    let ci = ai.coefficients.map(f64::from);
    let cj = aj.coefficients.map(f64::from);
    let p = task.p.map(|v| v.map(f64::from));
    let alphai = coordination_dependent_alpha(di[2], di[3], di[0]);
    let alphaj = coordination_dependent_alpha(dj[2], dj[3], dj[0]);
    let pair = GxtbRepulsionPair {
        alpha: reduced_pair_alpha(alphai, alphaj),
        r_offset: p[0][0],
        inverse: GxtbRepulsionInverseKernel {
            first_order: p[0][1],
            scale: p[0][2],
            second_order: p[0][3],
            third_order: p[1][0],
            fourth_order: p[1][1],
        },
        damping: GxtbRepulsionDamping {
            primary_exponent: p[1][2],
            secondary_exponent: p[1][3],
            secondary_alpha_scale: p[2][0],
            secondary_weight: p[2][1],
        },
    };
    let (v, dr, da) = repulsion_pair_kernel_derivatives(r2.sqrt(), pair);
    let zi = ci[0] * (1.0 - ci[1] * di[1] + ci[2] * di[1] * di[1]);
    let zj = cj[0] * (1.0 - cj[1] * dj[1] + cj[2] * dj[1] * dj[1]);
    let same = task.atoms[0] == task.atoms[1];
    let weight = if same && params.meta[3] == 1 { 0.5 } else { 1.0 };
    let factor = weight * zi * zj;
    let mut result = response_pair(
        r.map(|r| factor * dr / r2.sqrt() * r),
        r,
        same,
        factor * v,
        true,
    );
    let (da_i, da_j) = reduced_pair_alpha_derivatives(alphai, alphaj);
    result[24] = factor * da * da_i * coordination_dependent_alpha_derivative(di[2], di[3], di[0]);
    result[25] = factor * da * da_j * coordination_dependent_alpha_derivative(dj[2], dj[3], dj[0]);
    result[28] = weight * zj * v * ci[0] * (-ci[1] + 2.0 * ci[2] * di[1]);
    result[29] = weight * zi * v * cj[0] * (-cj[1] + 2.0 * cj[2] * dj[1]);
    result
}
#[test]
fn direct_wgsl_repulsion_matches_f64_images_cn_charge_and_strain() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let (mut params, atoms, tasks) = geometry_fixture(131);
    for mode in [0, 1] {
    params.meta[3] = mode;
    let graph = PairHarness::new(
        &context,
        "gxtb_response_repulsion_main",
        params,
        &atoms,
        &tasks,
    );
    let expected = tasks
        .iter()
        .map(|&t| repulsion_expected(params, &atoms, t))
        .collect::<Vec<_>>();
    let (first, status) = graph.run();
    assert_eq!(status, 0);
    check_records("repulsion", &first, &expected, 2.0e-7, 4.0e-6);
    let before = context.telemetry.snapshot();
    assert_eq!(graph.run(), (first, 0));
    let io = context.telemetry.snapshot().delta_since(before);
    assert_eq!(io.buffer_allocations, 0);
    assert_eq!(io.pipeline_compilations, 0);
    assert_eq!(io.upload_bytes, 0);
    assert_eq!(io.readback_bytes, (132 * 128 + 4) as u64);
    }
}
#[test]
fn direct_wgsl_cn_reverse_matches_f64_and_self_image_strain() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let (mut params, atoms, mut tasks) = geometry_fixture(131);
    params.meta[2] = 2;
    for (i, t) in tasks.iter_mut().enumerate() {
        t.p[0] = [3.7, if i % 2 == 0 { 2.3 } else { -1.7 }, 0.7, 0.4];
    }
    let graph = PairHarness::new(
        &context,
        "gxtb_response_cn_reverse_main",
        params,
        &atoms,
        &tasks,
    );
    let expected = tasks
        .iter()
        .map(|&t| {
            let r = displacement(params, &atoms, t);
            let d = r.iter().map(|x| x * x).sum::<f64>().sqrt();
            if d < 1.0e-12 || d > f64::from(t.p[3][0]) {
                return [0.0; 32];
            }
            let p = t.p[0].map(f64::from);
            let arg = -p[1] * (d / p[0] - 1.0);
            let adj = p[2] * f64::from(atoms[t.atoms[0] as usize].adjoint[2])
                + p[3] * f64::from(atoms[t.atoms[1] as usize].adjoint[2]);
            let dr = -p[1] / (p[0] * std::f64::consts::PI.sqrt()) * (-arg * arg).exp();
            response_pair(
                r.map(|x| adj * dr / d * x),
                r,
                t.atoms[0] == t.atoms[1],
                adj * 0.5 * (1.0 + libm::erf(arg)),
                true,
            )
        })
        .collect::<Vec<_>>();
    let (actual, status) = graph.run();
    assert_eq!(status, 0);
    check_records("cn_reverse", &actual, &expected, 2.0e-7, 4.0e-6);
    assert!(tasks
        .iter()
        .zip(&expected)
        .any(|(t, r)| t.atoms[0] == t.atoms[1] && r[12].abs() > 1.0e-5));
}
#[test]
fn direct_wgsl_anisotropy_matches_energy_fd_and_explicit_strain_conventions() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let (mut params, atoms, mut tasks) = geometry_fixture(67);
    for t in &mut tasks {
        t.p[0] = [0.17, 3.1, 0.61, 0.0];
    }
    for mode in [0, 1] {
        params.meta[3] = mode;
        let graph = PairHarness::new(
            &context,
            "gxtb_response_h0_anisotropy_main",
            params,
            &atoms,
            &tasks,
        );
        let expected = tasks
            .iter()
            .map(|&t| {
                let r = displacement(params, &atoms, t);
                let d = r.iter().map(|v| v * v).sum::<f64>().sqrt();
                if t.atoms[0] == t.atoms[1] || d < 1.0e-12 || d > f64::from(t.p[3][0]) {
                    return [0.0; 32];
                }
                let adj = std::array::from_fn::<_, 3, _>(|c| {
                    f64::from(atoms[t.atoms[1] as usize].adjoint[c])
                        - f64::from(atoms[t.atoms[0] as usize].adjoint[c])
                });
                let p = t.p[0].map(f64::from);
                let energy = |v: [f64; 3]| {
                    let d = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                    p[0] * v.iter().zip(adj).map(|(r, a)| r * a).sum::<f64>()
                        * 0.5
                        * (1.0 + libm::erf(-p[2] * (d - p[1])))
                };
                let h = 1.0e-5;
                let g = std::array::from_fn(|c| {
                    let mut plus = r;
                    let mut minus = r;
                    plus[c] += h;
                    minus[c] -= h;
                    (energy(plus) - energy(minus)) / (2.0 * h)
                });
                response_pair(g, r, false, energy(r), mode == 1)
            })
            .collect::<Vec<_>>();
        let (actual, status) = graph.run();
        assert_eq!(status, 0);
        check_records("h0_anisotropy_fd", &actual, &expected, 3.0e-7, 4.0e-6);
    }
}
#[test]
fn direct_wgsl_geometry_error_status_tail_reset_and_new_coordinates() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let (params, mut atoms, tasks) = geometry_fixture(67);
    let graph = PairHarness::new(
        &context,
        "gxtb_response_repulsion_main",
        params,
        &atoms,
        &tasks,
    );
    let (first, status) = graph.run();
    assert_eq!(status, 0);
    let mut bad = tasks.clone();
    bad[0].atoms[0] = u32::MAX;
    context.write_buffer(&graph.task_buffer, 0, bytemuck::cast_slice(&bad));
    let (failed, status) = graph.run();
    assert_eq!(status, 1);
    assert_eq!(failed[0], [0.0; 32]);
    context.write_buffer(&graph.task_buffer, 0, bytemuck::cast_slice(&tasks));
    let saved = atoms[0];
    atoms[0].descriptor[0] = f32::NAN;
    context.write_buffer(&graph.atom_buffer, 0, bytemuck::cast_slice(&atoms));
    let (failed, status) = graph.run();
    assert_eq!(status, 4);
    assert_eq!(failed[0], [0.0; 32]);
    atoms[0] = saved;
    context.write_buffer(&graph.atom_buffer, 0, bytemuck::cast_slice(&atoms));
    assert_eq!(graph.run(), (first.clone(), 0));
    atoms[1].position[0] += 0.31;
    context.write_buffer(&graph.atom_buffer, 0, bytemuck::cast_slice(&atoms));
    let expected = tasks
        .iter()
        .map(|&t| repulsion_expected(params, &atoms, t))
        .collect::<Vec<_>>();
    let (changed, status) = graph.run();
    assert_eq!(status, 0);
    assert_ne!(first, changed);
    check_records(
        "repulsion_new_geometry",
        &changed,
        &expected,
        2.0e-7,
        4.0e-6,
    );
}
