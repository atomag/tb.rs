use super::*;
use crate::{D3CsoParameters, D3Dispersion, D3ZParameters};
use mctc::io::Element;

#[test]
fn cso_and_z_pack_for_gpu_with_explicit_domains() {
    let cso = pack_damping(D3DampingParameters::Cso(D3CsoParameters::new(
        1.0, 0.24, 2.5, 0.0, 6.25,
    )))
    .unwrap();
    assert_eq!(cso.scheme, 4);
    assert_eq!(cso.scales, [1.0, 0.0, 1.0, 16.0]);
    assert_eq!(cso.parameters, [0.24, 2.5, 0.0, 6.25]);

    let z = pack_damping(D3DampingParameters::Z(D3ZParameters::new(
        1.0, 1.0, 1.0, 200770.0,
    )))
    .unwrap();
    assert_eq!(z.scheme, 5);
    assert_eq!(z.scales, [1.0, 1.0, 1.0, 16.0]);
    assert_eq!(z.parameters, [200770.0, 0.0, 0.0, 0.0]);

    let out_of_domain = D3DampingParameters::Z(D3ZParameters::new(1.0, 1.0, 1.0, 1.0e10));
    assert!(pack_damping(out_of_domain).is_err());
}

#[test]
fn wgsl_graph_validates_without_optional_capabilities() {
    let module =
        naga::front::wgsl::parse_str(WGSL).unwrap_or_else(|e| panic!("{}", e.emit_to_string(WGSL)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
    assert_eq!(module.entry_points.len(), 5);
    assert_eq!(std::mem::size_of::<Config>(), 80);
    assert_eq!(std::mem::size_of::<Atom>(), 64);
}

fn molecule() -> Structure {
    Structure::new(
        vec![
            Element::Carbon,
            Element::Oxygen,
            Element::Nitrogen,
            Element::Hydrogen,
        ],
        vec![
            [0.0, 0.0, 0.0].into(),
            [3.2, 0.1, 0.0].into(),
            [-1.1, 3.0, 0.4].into(),
            [0.7, -2.5, 1.3].into(),
        ],
    )
    .unwrap()
}

fn relative(a: impl IntoIterator<Item = f32>, b: impl IntoIterator<Item = f64>) -> f64 {
    let mut err = 0.0;
    let mut norm = 0.0;
    for (a, b) in a.into_iter().zip(b) {
        assert!(a.is_finite() && b.is_finite());
        err += (f64::from(a) - b).powi(2);
        norm += b * b;
    }
    err.sqrt() / norm.sqrt().max(1e-30)
}

#[cfg(not(target_arch = "wasm32"))]
fn check(gpu: &GpuD3, mol: &Structure, params: D3Parameters, cut: D3Cutoff) -> GpuD3Result {
    check_damping(gpu, mol, D3DampingParameters::Bj(params), cut)
}

#[cfg(not(target_arch = "wasm32"))]
fn check_damping(
    gpu: &GpuD3,
    mol: &Structure,
    damping: D3DampingParameters,
    cut: D3Cutoff,
) -> GpuD3Result {
    let cpu = D3Dispersion::new_with_damping(damping, mol)
        .unwrap()
        .with_cutoff(cut)
        .unwrap()
        .with_num_threads(1)
        .unwrap();
    let expected = cpu.energy_atomwise_gradient_sigma(mol).unwrap();
    gpu.submit();
    let actual = gpu.readback().unwrap();
    assert!(relative([actual.energy], [expected.0]) < 1e-3);
    assert!(
        relative(
            actual.atom_energies.iter().copied(),
            expected.1.iter().copied()
        ) < 1e-3
    );
    assert!(
        relative(
            actual.gradient.as_flattened().iter().copied(),
            expected.2.iter().copied()
        ) < 1e-3
    );
    assert!(
        relative(
            actual.sigma.as_flattened().iter().copied(),
            expected.3.iter().copied()
        ) < 1e-3
    );
    let cn = cpu.coordination_numbers(mol).unwrap();
    assert!(
        relative(
            actual.coordination_numbers.iter().copied(),
            cn.iter().copied()
        ) < 1e-3
    );
    let pair = cpu.pairwise_energies(mol).unwrap();
    assert!(relative([actual.two_body_energy], [pair.0.sum()]) < 1e-3);
    assert!(relative([actual.three_body_energy], [pair.1.sum()]) < 1e-3);
    let bytes = read_buffer(&gpu.context, &gpu.pairs).unwrap();
    let records: &[f32] = bytemuck::cast_slice(&bytes);
    let cpu_c6 = cpu.c6_coefficients(mol).unwrap();
    assert!(
        relative(
            records.as_chunks::<8>().0.iter().map(|p| p[0]),
            cpu_c6.iter().copied()
        ) < 1e-3
    );
    actual
}

#[test]
#[ignore = "requires hardware GPU; explicitly run with --ignored"]
#[cfg(not(target_arch = "wasm32"))]
fn hardware_small_numerics_and_lifecycle() {
    let context = pollster::block_on(GpuD3Context::request()).expect("hardware GPU is required");
    println!("D3 adapter {:?}", context.adapter_info());
    let mol = molecule();
    let p = D3Parameters::PBE_BJ;
    let cut = D3Cutoff::default();
    let gpu = GpuD3::new(Arc::clone(&context), &mol, p, cut).unwrap();
    assert!(gpu.readback().is_err());
    let original = check(&gpu, &mol, p, cut);
    let repeated = check(&gpu, &mol, p, cut);
    assert_eq!(original.energy, repeated.energy);
    assert_eq!(original.gradient, repeated.gradient);
    let mut moved = mol.clone();
    moved.positions[1].x += 0.2;
    gpu.update_geometry(&moved).unwrap();
    assert!(gpu.readback().is_err());
    let changed = check(&gpu, &moved, p, cut);
    assert!((changed.energy - original.energy).abs() > 1e-8);
    gpu.update_geometry(&mol).unwrap();
    assert_eq!(check(&gpu, &mol, p, cut).energy, original.energy);
    let mut invalid = mol.clone();
    invalid.positions[1].x = f64::NAN;
    assert!(gpu.update_geometry(&invalid).is_err());
    assert!(GpuD3::new(Arc::clone(&context), &invalid, p, cut).is_err());
    invalid = mol.clone();
    invalid.periodic = PeriodicBoundary::Bulk;
    assert!(GpuD3::new(Arc::clone(&context), &invalid, p, cut).is_err());
    invalid = mol.clone();
    invalid.elements[0] = Element::Titanium;
    assert!(gpu.update_geometry(&invalid).is_err());
    let mut close = mol.clone();
    close.positions[1] = close.positions[0];
    gpu.update_geometry(&close).unwrap();
    gpu.submit();
    assert!(gpu.readback().is_err());
    gpu.update_geometry(&mol).unwrap();
    assert_eq!(check(&gpu, &mol, p, cut).energy, original.energy);
    // Each term must remain correct on its own; cancellation cannot hide an ATM error.
    for params in [
        D3Parameters::new(1.0, 0.7875, 0.0, 0.4289, 4.4407),
        D3Parameters::new(0.0, 0.0, 1.0, 0.4289, 4.4407),
        D3Parameters::PBE_BJ.with_alp(9.5),
    ] {
        let separate = GpuD3::new(Arc::clone(&context), &mol, params, cut).unwrap();
        check(&separate, &mol, params, cut);
    }
}

#[test]
#[ignore = "requires hardware GPU; explicitly run with --ignored"]
#[cfg(not(target_arch = "wasm32"))]
fn hardware_all_pinned_pair_damping_families() {
    let context = pollster::block_on(GpuD3Context::request()).expect("hardware GPU is required");
    let mol = molecule();
    let cut = D3Cutoff::default();
    let mut dampings = [
        D3DampingScheme::Zero,
        D3DampingScheme::ModifiedZero,
        D3DampingScheme::OptimizedPower,
    ]
    .into_iter()
    .map(|scheme| D3DampingParameters::from_method("PBE", scheme).unwrap())
    .collect::<Vec<_>>();
    for method in [
        "BP", "BLYP", "PBE", "B3LYP", "TPSS", "PBE0", "PW6B95", "B2PLYP",
    ] {
        dampings.push(D3DampingParameters::from_method(method, D3DampingScheme::Cso).unwrap());
    }
    dampings.push(D3DampingParameters::Z(D3ZParameters::new(
        1.0, 1.0, 1.0, 200770.0,
    )));
    for damping in dampings {
        let gpu = GpuD3::new_with_damping(Arc::clone(&context), &mol, damping, cut).unwrap();
        let actual = check_damping(&gpu, &mol, damping, cut);
        println!(
            "GPU_DAMPING {} E={:.12e}",
            damping.scheme().name(),
            actual.energy
        );
    }
}

#[test]
#[ignore = "requires hardware GPU; explicitly run with --ignored"]
#[cfg(not(target_arch = "wasm32"))]
fn hardware_gpu_producer_d3_consumer_single_submission() {
    let context = pollster::block_on(GpuD3Context::request()).expect("hardware GPU is required");
    let mol = molecule();
    let p = D3Parameters::PBE_BJ;
    let cut = D3Cutoff::default();
    let gpu = GpuD3::new(Arc::clone(&context), &mol, p, cut).unwrap();
    let device = &context.device;
    let produced = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("GPU-generated geometry"),
        size: gpu.positions.size(),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let consumed = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("GPU consumer proof"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let producer = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            "@group(0) @binding(0) var<storage,read> src:array<vec4<f32>>;
         @group(0) @binding(1) var<storage,read_write> dst:array<vec4<f32>>;
         @compute @workgroup_size(4) fn main(@builtin(local_invocation_index) i:u32) {
             var p=src[i]; if(i==1u) {p.x+=0.2;} dst[i]=p;
         }"
            .into(),
        ),
    });
    let consumer=device.create_shader_module(wgpu::ShaderModuleDescriptor { label:None,source:wgpu::ShaderSource::Wgsl(
        "@group(0) @binding(0) var<storage,read> src:array<vec4<f32>>;
         @group(0) @binding(1) var<storage,read_write> dst:array<vec4<f32>>;
         @compute @workgroup_size(1) fn main() {dst[0]=vec4<f32>(src[0].x,src[8].x,src[1].x,src[0].w);}".into()) });
    let make_pipeline = |module: &wgpu::ShaderModule| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let pp = make_pipeline(&producer);
    let cp = make_pipeline(&consumer);
    let bg = |pipeline: &wgpu::ComputePipeline, src: &wgpu::Buffer, dst: &wgpu::Buffer| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dst.as_entire_binding(),
                },
            ],
        })
    };
    let pb = bg(&pp, gpu.positions_buffer(), &produced);
    let cb = bg(&cp, gpu.result_buffer(), &consumed);
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pp);
        pass.set_bind_group(0, &pb, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    gpu.encode_from_positions(&mut encoder, &produced).unwrap();
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&cp);
        pass.set_bind_group(0, &cb, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    context.queue.submit([encoder.finish()]);
    let bytes = read_buffer(&context, &consumed).unwrap();
    let proof: &[f32] = bytemuck::cast_slice(&bytes);
    let mut changed = mol.clone();
    changed.positions[1].x += 0.2;
    let expected = D3Dispersion::pbe_bj(&changed)
        .unwrap()
        .energy_gradient_sigma(&changed)
        .unwrap();
    assert!(relative([proof[0]], [expected.0]) < 1e-3);
    assert!((f64::from(proof[1]) - expected.1[[1, 0]]).abs() < 1e-7);
    assert!((f64::from(proof[2]) - expected.2[[0, 0]]).abs() < 1e-7);
    assert_eq!(proof[3], 0.0);
    let actual = gpu.readback().unwrap();
    assert_eq!(proof[0], actual.energy);
    assert_eq!(proof[1], actual.gradient[1][0]);
}

#[test]
#[ignore = "requires hardware GPU; explicitly run with --ignored"]
#[cfg(not(target_arch = "wasm32"))]
fn hardware_finite_differences_and_device_domain_errors() {
    let context = pollster::block_on(GpuD3Context::request()).expect("hardware GPU is required");
    let mol = molecule();
    let p = D3Parameters::PBE_BJ;
    let cut = D3Cutoff::default();
    let gpu = GpuD3::new(Arc::clone(&context), &mol, p, cut).unwrap();
    gpu.submit();
    let analytic = gpu.readback().unwrap();
    let h = 0.005;
    let mut numerical = Vec::new();
    for i in 0..mol.natoms {
        for c in 0..3 {
            let mut plus = mol.clone();
            let mut minus = mol.clone();
            plus.positions[i][c] += h;
            minus.positions[i][c] -= h;
            gpu.update_geometry(&plus).unwrap();
            gpu.submit();
            let ep = gpu.readback().unwrap().energy;
            gpu.update_geometry(&minus).unwrap();
            gpu.submit();
            let em = gpu.readback().unwrap().energy;
            numerical.push((f64::from(ep) - f64::from(em)) / (2.0 * h));
        }
    }
    let grad_error = relative(analytic.gradient.as_flattened().iter().copied(), numerical);
    assert!(
        grad_error < 1e-3,
        "GPU energy finite-difference gradient: {grad_error:e}"
    );
    // A deformation step moves each atom in proportion to its coordinates.
    // Check h and h/2 on both devices to expose O(h^2) stencil error, then
    // remove that leading truncation term without relaxing the tolerance.
    let cpu = D3Dispersion::pbe_bj(&mol)
        .unwrap()
        .with_num_threads(1)
        .unwrap();
    let mut stencils = Vec::new();
    for step in [h, h / 2.0] {
        let mut numerical = Vec::new();
        let mut cpu_numerical = Vec::new();
        for r in 0..3 {
            for c in 0..3 {
                let mut plus = mol.clone();
                let mut minus = mol.clone();
                for i in 0..mol.natoms {
                    plus.positions[i][r] += step * mol.positions[i][c];
                    minus.positions[i][r] -= step * mol.positions[i][c];
                }
                gpu.update_geometry(&plus).unwrap();
                gpu.submit();
                let ep = gpu.readback().unwrap().energy;
                gpu.update_geometry(&minus).unwrap();
                gpu.submit();
                let em = gpu.readback().unwrap().energy;
                numerical.push((f64::from(ep) - f64::from(em)) / (2.0 * step));
                cpu_numerical.push(
                    (cpu.energy(&plus).unwrap() - cpu.energy(&minus).unwrap()) / (2.0 * step),
                );
            }
        }
        let gpu_error = relative(
            analytic.sigma.as_flattened().iter().copied(),
            numerical.iter().copied(),
        );
        let cpu_error = relative(analytic.sigma.as_flattened().iter().copied(), cpu_numerical);
        println!("DEFORMATION_STEP h={step:e} gpu_rel={gpu_error:e} cpu_rel={cpu_error:e}");
        stencils.push(numerical);
    }
    let extrapolated = stencils[1]
        .iter()
        .zip(&stencils[0])
        .map(|(&fine, &coarse)| (4.0 * fine - coarse) / 3.0);
    let sigma_error = relative(analytic.sigma.as_flattened().iter().copied(), extrapolated);
    assert!(
        sigma_error < 1e-3,
        "GPU deformation finite differences: {sigma_error:e}"
    );
    println!("GPU_FINITE_DIFFERENCE gradient_rel={grad_error:e} sigma_rel={sigma_error:e}");
    for bad in [f32::NAN, f32::INFINITY, 5000.0] {
        context
            .queue
            .write_buffer(gpu.positions_buffer(), 0, bytemuck::bytes_of(&bad));
        gpu.submit();
        assert!(gpu.readback().is_err());
        gpu.update_geometry(&mol).unwrap();
        gpu.submit();
        assert_eq!(gpu.readback().unwrap().energy, analytic.energy);
    }
    // Large absolute translations are removed in f64 before packing f32 positions.
    let mut translated = mol.clone();
    for pos in &mut translated.positions {
        pos.x += 1e8;
        pos.y -= 1e8;
    }
    gpu.update_geometry(&translated).unwrap();
    check(&gpu, &translated, p, cut);
    for n in [1, 2] {
        let simple = Structure::new(
            vec![Element::Oxygen; n],
            (0..n).map(|i| [i as f64 * 3.0, 0.0, 0.0].into()).collect(),
        )
        .unwrap();
        let small = GpuD3::new(Arc::clone(&context), &simple, p, cut).unwrap();
        check(&small, &simple, p, cut);
    }
    // Exact zero physical scales and sub-epsilon ATM agree with the scalar API.
    let params = D3Parameters::new(0.0, 0.0, 1e-20, 0.4289, 4.4407);
    let zero = GpuD3::new(Arc::clone(&context), &mol, params, cut).unwrap();
    let result = check(&zero, &mol, params, cut);
    assert_eq!(result.energy, 0.0);
    assert!(result.gradient.as_flattened().iter().all(|&x| x == 0.0));
}
