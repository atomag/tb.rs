use super::*;

#[test]
#[ignore = "explicit hardware periodic lifecycle and failure-path validation"]
fn hardware_periodic_geometry_lattice_and_domains() {
    let context = pollster::block_on(GpuD3Context::request()).expect("GPU required");
    let (mol, par, cut, reference) = fixture("perturbed6");
    let gpu = pollster::block_on(GpuPeriodicD3::new(Arc::clone(&context), &mol, par, cut)).unwrap();
    let first = check_reference(&gpu, &mol, par, cut, &reference);
    let (sheared, _, _, sr) = fixture("sheared6");
    gpu.update_geometry(&sheared).unwrap();
    assert!(gpu.readback().is_err());
    check_reference(&gpu, &sheared, par, cut, &sr);
    gpu.update_geometry(&mol).unwrap();
    assert_eq!(
        check_reference(&gpu, &mol, par, cut, &reference).energy,
        first.energy
    );
    let mut wrapped = mol.clone();
    wrapped.positions[2] += mol.lattice.as_ref().unwrap().vectors.column(0) * 2.0
        - mol.lattice.as_ref().unwrap().vectors.column(2) * 3.0;
    gpu.update_geometry(&wrapped).unwrap();
    check_reference(&gpu, &wrapped, par, cut, &reference);
    gpu.update_geometry(&mol).unwrap();
    gpu.submit();
    let restored = gpu.readback().unwrap();
    assert_eq!(first.gradient, restored.gradient);
    for bad in [f32::NAN, f32::INFINITY, 5000.0] {
        context
            .queue
            .write_buffer(gpu.cell_buffer(), 0, bytemuck::bytes_of(&bad));
        gpu.submit();
        assert!(gpu.readback().is_err());
        gpu.update_geometry(&mol).unwrap();
        gpu.submit();
        assert_eq!(gpu.readback().unwrap().energy, first.energy);
    }
    context.queue.write_buffer(
        gpu.cell_buffer(),
        0,
        bytemuck::cast_slice(&[[0.0_f32; 4]; 3]),
    );
    gpu.submit();
    assert!(gpu.readback().is_err());
    gpu.update_geometry(&mol).unwrap();
    let mut invalid = mol.clone();
    invalid.lattice = None;
    assert!(gpu.update_geometry(&invalid).is_err());
    invalid = mol.clone();
    invalid.periodic = PeriodicBoundary::Slab;
    assert!(gpu.update_geometry(&invalid).is_err());
    invalid = mol.clone();
    invalid.elements[0] = Element::Oxygen;
    assert!(gpu.update_geometry(&invalid).is_err());
    invalid = mol.clone();
    invalid.positions[1].x = f64::NAN;
    assert!(gpu.update_geometry(&invalid).is_err());
    gpu.submit();
    assert_eq!(gpu.readback().unwrap().energy, first.energy);
    let overflow = pollster::block_on(GpuPeriodicD3::with_capacity(
        Arc::clone(&context),
        &mol,
        par,
        cut,
        PeriodicGradientConvention::ReferenceV121,
        1,
    ))
    .unwrap();
    overflow.submit();
    assert!(overflow.readback().is_err());
    let mut tiny = mol.clone();
    tiny.lattice = Some(Lattice::new(Matrix3::identity() * 0.1));
    gpu.update_geometry(&tiny).unwrap();
    gpu.submit();
    assert!(gpu.readback().is_err());
    gpu.update_geometry(&mol).unwrap();
    let mut enc = context.device.create_command_encoder(&Default::default());
    gpu.encode_from_buffers(&mut enc, gpu.positions_buffer(), gpu.cell_buffer())
        .unwrap();
    context.queue.submit([enc.finish()]);
    assert_eq!(gpu.readback().unwrap().energy, first.energy);
    // Partial periodic directions and a one-atom cell exercise self-images and sigma.
    for flags in [PeriodicBoundary::Chain, PeriodicBoundary::Slab] {
        let mut m = mol.clone();
        m.periodic = flags;
        let cpu = D3Dispersion::new(par, &m)
            .unwrap()
            .with_cutoff(cut)
            .unwrap();
        let (e, g, s) = cpu.energy_gradient_sigma(&m).unwrap();
        let mut r = vec![e];
        r.extend(g.iter());
        r.extend(s.iter());
        let p = pollster::block_on(GpuPeriodicD3::new(Arc::clone(&context), &m, par, cut)).unwrap();
        check_reference(&p, &m, par, cut, &r);
    }
    let one = Structure::new(vec![Element::Oxygen], vec![[0.0, 0.0, 0.0].into()])
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(11.0, 2.0, 1.0, 0.0, 12.0, 1.0, 0.0, 0.0, 13.0)),
            PeriodicBoundary::Bulk,
        );
    let small =
        pollster::block_on(GpuPeriodicD3::new(Arc::clone(&context), &one, par, cut)).unwrap();
    small.submit();
    let a = small.readback().unwrap();
    let (e, _, s) = D3Dispersion::new(par, &one)
        .unwrap()
        .with_cutoff(cut)
        .unwrap()
        .energy_gradient_sigma(&one)
        .unwrap();
    assert!((f64::from(a.energy) - e).abs() / e.abs() < 1e-3);
    assert!(a.gradient[0].iter().all(|x| x.abs() < 1e-8));
    assert!(
        metric(
            &a.sigma
                .as_flattened()
                .iter()
                .map(|&v| f64::from(v))
                .collect::<Vec<_>>(),
            s.as_slice().unwrap()
        )[0] < 1e-3
    );
    assert!(a.sigma[0][0].abs() > 1e-8);
}
#[test]
#[ignore = "explicit energy-consistent periodic derivative validation"]
fn hardware_periodic_energy_derivative_convention() {
    let context = pollster::block_on(GpuD3Context::request()).expect("GPU required");
    let (mol, par, cut, reference) = fixture("perturbed6");
    let gpu = pollster::block_on(GpuPeriodicD3::new_with_convention(
        Arc::clone(&context),
        &mol,
        par,
        cut,
        PeriodicGradientConvention::EnergyDerivative,
    ))
    .unwrap();
    gpu.submit();
    let actual = gpu.readback().unwrap();
    let cpu = D3Dispersion::new(par, &mol)
        .unwrap()
        .with_cutoff(cut)
        .unwrap()
        .with_num_threads(1)
        .unwrap();
    let h = 1e-4;
    let mut fd = Vec::new();
    for atom in 0..mol.natoms {
        for axis in 0..3 {
            let mut plus = mol.clone();
            let mut minus = mol.clone();
            plus.positions[atom][axis] += h;
            minus.positions[atom][axis] -= h;
            fd.push((cpu.energy(&plus).unwrap() - cpu.energy(&minus).unwrap()) / (2.0 * h));
        }
    }
    let g: Vec<_> = actual
        .gradient
        .as_flattened()
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let m = metric(&g, &fd);
    println!(
        "ENERGY_DERIVATIVE gradient L2={:.9e} Linf={:.9e} abs={:.9e}",
        m[0], m[1], m[2]
    );
    assert!(m[0] < 1e-3 && m[1] < 1e-3);
    let legacy = metric(&reference[1..1 + 3 * mol.natoms], &fd);
    assert!(legacy[0] > 1e-3, "legacy discrepancy must be non-vacuous");
    println!(
        "REFERENCE_V121 finite_difference_discrepancy={:.9e}",
        legacy[0]
    );
    let mut sf = Vec::new();
    let h = 1e-5;
    for row in 0..3 {
        for col in 0..3 {
            let mut vals = Vec::new();
            for sign in [-1.0, 1.0] {
                let mut f = Matrix3::identity();
                f[(row, col)] += sign * h;
                let mut changed = mol.clone();
                changed.lattice = Some(Lattice::new(f * mol.lattice.as_ref().unwrap().vectors));
                for pos in &mut changed.positions {
                    *pos = (f * pos.coords).into();
                }
                vals.push(cpu.energy(&changed).unwrap());
            }
            sf.push((vals[1] - vals[0]) / (2.0 * h));
        }
    }
    let s: Vec<_> = actual
        .sigma
        .as_flattened()
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let sm = metric(&s, &sf);
    println!("ENERGY_DERIVATIVE sigma L2={:.9e} abs={:.9e}", sm[0], sm[2]);
    assert!(sm[0] < 1e-3 && sm[1] < 1e-3);
    let pinned =
        pollster::block_on(GpuPeriodicD3::new(Arc::clone(&context), &mol, par, cut)).unwrap();
    pinned.submit();
    let p = pinned.readback().unwrap();
    assert_eq!(actual.energy, p.energy);
    assert_eq!(actual.sigma, p.sigma);
}
#[test]
#[ignore = "explicit periodic GPU producer -> D3 -> consumer validation"]
fn hardware_periodic_gpu_producer_consumer() {
    let context = pollster::block_on(GpuD3Context::request()).expect("GPU required");
    let (mol, par, cut, _) = fixture("perturbed6");
    let (_, _, _, reference) = fixture("sheared6");
    let gpu = pollster::block_on(GpuPeriodicD3::new(Arc::clone(&context), &mol, par, cut)).unwrap();
    let device = &context.device;
    let make = |size| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    };
    let pp = make(6 * 16);
    let pc = make(48);
    let result = make(16);
    let producer=device.create_shader_module(wgpu::ShaderModuleDescriptor {label:Some("periodic geometry/cell producer"),source:wgpu::ShaderSource::Wgsl(
        "@group(0) @binding(0) var<storage,read> p:array<vec4<f32>>;
         @group(0) @binding(1) var<storage,read> c:array<vec4<f32>>;
         @group(0) @binding(2) var<storage,read_write> op:array<vec4<f32>>;
         @group(0) @binding(3) var<storage,read_write> oc:array<vec4<f32>>;
         fn deform(v:vec3<f32>)->vec3<f32> {return vec3<f32>(dot(vec3<f32>(1.02,0.07,0.035),v),dot(vec3<f32>(0.015,0.98,0.055),v),dot(vec3<f32>(0.0,0.025,1.03),v));}
         @compute @workgroup_size(8) fn main(@builtin(local_invocation_index) i:u32) {
             if(i<6u) {op[i]=vec4<f32>(deform(p[i].xyz),0.0);} if(i<3u) {oc[i]=vec4<f32>(deform(c[i].xyz),0.0);}
         }".into())});
    let consumer = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("periodic result consumer"),
        source: wgpu::ShaderSource::Wgsl(
            "@group(0) @binding(0) var<storage,read> p:array<vec4<f32>>;
         @group(0) @binding(1) var<storage,read_write> r:array<vec4<f32>>;
         @compute @workgroup_size(1) fn main(){r[0]=vec4<f32>(p[0].x,p[10].y,p[1].y,p[0].w);}"
                .into(),
        ),
    });
    let pipeline = |m: &wgpu::ShaderModule| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: m,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let a = pipeline(&producer);
    let b = pipeline(&consumer);
    let bg = |pipe: &wgpu::ComputePipeline, bufs: &[&wgpu::Buffer]| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &bufs
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        })
    };
    let ab = bg(&a, &[gpu.positions_buffer(), gpu.cell_buffer(), &pp, &pc]);
    let bb = bg(&b, &[gpu.result_buffer(), &result]);
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&a);
        pass.set_bind_group(0, &ab, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    gpu.encode_from_buffers(&mut enc, &pp, &pc).unwrap();
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&b);
        pass.set_bind_group(0, &bb, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    context.queue.submit([enc.finish()]);
    let bytes = read_buffer(&context, &result).unwrap();
    let proof: &[f32] = bytemuck::cast_slice(&bytes);
    assert_eq!(proof[3], 0.0);
    for (&v, idx) in proof[..3].iter().zip([0, 8, 20]) {
        assert!((f64::from(v) - reference[idx]).abs() / reference[idx].abs() < 1e-3);
    }
    let full = gpu.readback().unwrap();
    assert_eq!(proof[0], full.energy);
    assert_eq!(proof[1], full.gradient[2][1]);
    assert_eq!(proof[2], full.sigma[0][1]);
    println!(
        "PERIODIC_GPU_CHAIN energy={:.12e} g2y={:.12e} sigma01={:.12e}",
        proof[0], proof[1], proof[2]
    );
}
