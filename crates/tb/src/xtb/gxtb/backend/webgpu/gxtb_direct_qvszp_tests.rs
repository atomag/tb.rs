//! Reuse the maintained normalization shader after a device EEQBC descriptor adapter.
use super::*;
use crate::xtb::qvszp::{
    qvszp_effective_charge, qvszp_effective_charge_derivatives, QvszpEffectiveChargeParameters,
};
struct Fixture {
    states: Vec<[[f32; 4]; 4]>,
    cn: Vec<[f32; 2]>,
    constants: Vec<[[f32; 4]; 2]>,
    adjoints: Vec<[f32; 2]>,
    shells: Vec<[u32; 4]>,
    primitives: Vec<[f32; 4]>,
}
impl Fixture {
    fn new(n: usize) -> Self {
        let mut f = Self {
            states: vec![[[0.0; 4]; 4]; n],
            cn: Vec::new(),
            constants: Vec::new(),
            adjoints: Vec::new(),
            shells: Vec::new(),
            primitives: Vec::new(),
        };
        for i in 0..n {
            f.states[i][2] = [0.0, 0.071, -0.31 + 0.013 * i as f32, 0.0];
            f.cn.push([
                if i == 0 {
                    0.0
                } else if i == 1 {
                    1.0e-14
                } else {
                    0.03 + 0.031 * i as f32
                },
                0.0,
            ]);
            f.constants
                .push([[1.07, 0.19, 0.21, -0.07], [0.83, 0.19, 0.37, 0.031]]);
            f.shells
                .push([f.primitives.len() as u32, 3, (i % 4) as u32, i as u32]);
            for k in 0..3 {
                f.primitives.push([
                    0.61 + 0.41 * k as f32 + 0.07 * (i % 4) as f32,
                    0.31 - 0.19 * k as f32,
                    0.023 + 0.011 * k as f32,
                    0.0,
                ]);
            }
        }
        f.adjoints = (0..2 * n)
            .map(|i| [0.19 * (i as f32 * 0.31).cos(), 3e-10])
            .collect();
        f
    }
    fn parameters(&self, i: usize, role: usize) -> QvszpEffectiveChargeParameters {
        let p = self.constants[i][role].map(f64::from);
        QvszpEffectiveChargeParameters {
            k0: p[0],
            k1: p[1],
            k2: p[2],
            k3: p[3],
        }
    }
}
struct Graph<'a> {
    context: &'a WebGpuContext,
    params: wgpu::Buffer,
    states: wgpu::Buffer,
    cn: wgpu::Buffer,
    basis_atoms: wgpu::Buffer,
    response: wgpu::Buffer,
    shell_output: wgpu::Buffer,
    primitive_output: wgpu::Buffer,
    status: wgpu::Buffer,
    steps: [Step; 3],
    _keep: Vec<wgpu::Buffer>,
    n: usize,
}
impl<'a> Graph<'a> {
    fn new(context: &'a WebGpuContext, f: &Fixture, role: u32, add: u32) -> Self {
        let n = f.states.len();
        let params = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("q-vSZP response mode"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        context.write_buffer(
            &params,
            0,
            bytemuck::cast_slice(&[[n as u32, role, add, 0], [0, n as u32, 0, 0]]),
        );
        let states = context
            .create_output::<[[f32; 4]; 4]>("q-vSZP resident EEQBC state", n)
            .unwrap();
        context.write_buffer(&states, 0, bytemuck::cast_slice(&f.states));
        let cn = context
            .create_output::<[f32; 2]>("q-vSZP resident CN", n)
            .unwrap();
        context.write_buffer(&cn, 0, bytemuck::cast_slice(&f.cn));
        let constants = context
            .create_storage("q-vSZP static normal H0 parameters", &f.constants)
            .unwrap();
        let adjoints = context
            .create_storage("q-vSZP basis adjoints", &f.adjoints)
            .unwrap();
        let basis_atoms = context
            .create_output::<[[f32; 4]; 2]>("q-vSZP prepared atoms", n + 1)
            .unwrap();
        let response = context
            .create_output::<[f32; 4]>("q-vSZP reverse channels", n + 1)
            .unwrap();
        context.write_buffer(
            &response,
            (n * 16) as u64,
            bytemuck::cast_slice(&[123.25f32; 4]),
        );
        let status = context.create_output::<u32>("q-vSZP status", 1).unwrap();
        let old_params = context.create_uniform(
            "q-vSZP normalization params",
            &[n as u32, n as u32, f.primitives.len() as u32, 0],
        );
        let shells = context
            .create_storage("q-vSZP normalization shells", &f.shells)
            .unwrap();
        let primitives = context
            .create_storage("q-vSZP static primitives", &f.primitives)
            .unwrap();
        let shell_output = context
            .create_output::<[f32; 4]>("q-vSZP normalization state", n)
            .unwrap();
        let primitive_output = context
            .create_output::<[f32; 4]>(
                "q-vSZP normalized coefficients and derivatives",
                f.primitives.len(),
            )
            .unwrap();
        let steps = [
            shader_step(
                context,
                "gxtb_response_qvszp_prepare_main",
                &[
                    (0, &params),
                    (1, &states),
                    (2, &cn),
                    (3, &constants),
                    (5, &basis_atoms),
                    (7, &status),
                ],
                [2, n.div_ceil(128) as u32, 1],
            ),
            shader_step(
                context,
                "gxtb_qvszp_shell_prepare_main",
                &[
                    (0, &old_params),
                    (1, &basis_atoms),
                    (2, &shells),
                    (3, &primitives),
                    (4, &shell_output),
                    (5, &primitive_output),
                ],
                [n.div_ceil(64) as u32, 1, 1],
            ),
            shader_step(
                context,
                "gxtb_response_qvszp_reverse_main",
                &[
                    (0, &params),
                    (1, &states),
                    (2, &cn),
                    (3, &constants),
                    (4, &adjoints),
                    (6, &response),
                    (7, &status),
                ],
                [2, n.div_ceil(128) as u32, 1],
            ),
        ];
        Self {
            context,
            params,
            states,
            cn,
            basis_atoms,
            response,
            shell_output,
            primitive_output,
            status,
            steps,
            _keep: vec![constants, adjoints, old_params, shells, primitives],
            n,
        }
    }
    fn run(
        &self,
    ) -> (
        Vec<[f32; 4]>,
        Vec<[f32; 4]>,
        Vec<[f32; 4]>,
        Vec<[[f32; 4]; 4]>,
        u32,
    ) {
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.clear_buffer(&self.status, 0, None);
        for s in &self.steps {
            s.encode(self.context, &mut encoder);
        }
        self.context
            .begin_readback_many(
                encoder,
                &[
                    (&self.response, (self.n + 1) * 16),
                    (&self.shell_output, self.n * 16),
                    (&self.primitive_output, self.n * 3 * 16),
                    (&self.states, self.n * 64),
                    (&self.status, 4),
                ],
                "q-vSZP terminal test",
            )
            .unwrap()
            .wait_decode(|s| {
                Ok((
                    pod_slice_from_bytes::<[f32; 4]>(s[0], self.n + 1, "q-vSZP reverse")?.to_vec(),
                    pod_slice_from_bytes::<[f32; 4]>(s[1], self.n, "q-vSZP shell")?.to_vec(),
                    pod_slice_from_bytes::<[f32; 4]>(s[2], self.n * 3, "q-vSZP coefficients")?
                        .to_vec(),
                    pod_slice_from_bytes::<[[f32; 4]; 4]>(s[3], self.n, "q-vSZP EEQ state")?
                        .to_vec(),
                    pod_slice_from_bytes::<u32>(s[4], 1, "q-vSZP status")?[0],
                ))
            })
            .unwrap()
    }
}
#[test]
fn direct_wgsl_qvszp_prepare_normalization_and_reverse_match_cpu_both_bases() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let f = Fixture::new(67);
    let mut maxnorm = 0.0_f64;
    let mut maxrelative = 0.0_f64;
    for role in 0..2 {
        let graph = Graph::new(&context, &f, role as u32, 0);
        let (response, shell, primitives, states, status) = graph.run();
        assert_eq!(status, 0);
        for i in 0..f.states.len() {
            let q = f64::from(f.states[i][2][2]);
            let cn = f64::from(f.cn[i][0]);
            let mut reverse = [0.0; 2];
            let mut qeffs = [0.0; 2];
            for r in 0..2 {
                let p = f.parameters(i, r);
                let d = qvszp_effective_charge_derivatives(q, cn, q, p).unwrap();
                let adj = f.adjoints[r * f.states.len() + i];
                let bar = f64::from(adj[0]) + f64::from(adj[1]);
                reverse[0] += bar * (d.charge + d.eeqbc_charge);
                reverse[1] += bar * d.coordination_number;
                qeffs[r] = qvszp_effective_charge(q, cn, q, p);
            }
            for (c, e) in [reverse[0], reverse[1], qeffs[0], qeffs[1]]
                .into_iter()
                .enumerate()
            {
                let error = (f64::from(response[i][c]) - e).abs();
                maxrelative = maxrelative.max(error / (1.0 + e.abs()));
                assert!(error < 1e-6 + 1e-6 * e.abs());
            }
            assert_eq!(states[i][2][1], response[i][0]);
            assert_eq!(states[i][2][2], f.states[i][2][2]);
            let qeff = qeffs[role];
            let l = i % 4;
            let values = &f.primitives[3 * i..3 * i + 3];
            let mut norm = 0.0;
            let mut dnorm = 0.0;
            for a in values {
                for b in values {
                    let av = a.map(f64::from);
                    let bv = b.map(f64::from);
                    let ca = av[1] + av[2] * qeff;
                    let cb = bv[1] + bv[2] * qeff;
                    let integral = [1.0, 1.0, 3.0, 15.0][l] * std::f64::consts::PI.powf(1.5)
                        / (2.0_f64.powi(l as i32) * (av[0] + bv[0]).powf(l as f64 + 1.5));
                    norm += ca * cb * integral;
                    dnorm += (av[2] * cb + ca * bv[2]) * integral;
                }
            }
            let normalization = 1.0 / norm.sqrt();
            let derivative = -0.5 * dnorm * normalization / norm;
            for (c, e) in [qeff, norm, normalization, derivative]
                .into_iter()
                .enumerate()
            {
                assert!((f64::from(shell[i][c]) - e).abs() < 3e-6 + 5e-6 * e.abs());
            }
            for (k, p) in values.iter().enumerate() {
                let p = p.map(f64::from);
                let coeff = p[1] + p[2] * qeff;
                for (c, e) in [
                    p[0],
                    normalization * coeff,
                    normalization * p[2] + derivative * coeff,
                ]
                .into_iter()
                .enumerate()
                {
                    let error = (f64::from(primitives[3 * i + k][c]) - e).abs();
                    maxnorm = maxnorm.max(error);
                    assert!(error < 3e-6 + 5e-6 * e.abs());
                }
            }
        }
        assert_eq!(response[67], [123.25; 4]);
        let before = context.telemetry.snapshot();
        assert_eq!(graph.run(), (response, shell, primitives, states, 0));
        let io = context.telemetry.snapshot().delta_since(before);
        assert_eq!(io.upload_bytes, 0);
        assert_eq!(io.buffer_allocations, 0);
        assert_eq!(io.pipeline_compilations, 0);
    }
    eprintln!("DIRECT_WGSL qvszp_normal_h0 normalized_coefficient_error={maxnorm:e} reverse_scaled_error={maxrelative:e}");
}
#[test]
fn direct_wgsl_qvszp_reverse_accumulation_and_invalid_cn_recovery() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let f = Fixture::new(67);
    let graph = Graph::new(&context, &f, 0, 0);
    let first = graph.run();
    assert_eq!(first.4, 0);
    context.write_buffer(
        &graph.params,
        0,
        bytemuck::cast_slice(&[[67u32, 0, 1, 0], [0, 67, 0, 0]]),
    );
    let second = graph.run();
    assert_eq!(second.4, 0);
    for i in 0..67 {
        assert!((second.3[i][2][1] - 2.0 * first.3[i][2][1]).abs() < 1e-6);
    }
    let mut cn = f.cn.clone();
    cn[0][0] = -1.0;
    context.write_buffer(&graph.cn, 0, bytemuck::cast_slice(&cn));
    let failed = graph.run();
    assert_ne!(failed.4, 0);
    assert_eq!(failed.0[0], [0.0; 4]);
    context.write_buffer(&graph.cn, 0, bytemuck::cast_slice(&f.cn));
    context.write_buffer(
        &graph.params,
        0,
        bytemuck::cast_slice(&[[67u32, 0, 0, 0], [0, 67, 0, 0]]),
    );
    assert_eq!(graph.run(), first);
}
