#![cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use dispersion::d4::{
    charges::Eeq2019State,
    webgpu::{AtmCharges, EeqGpuD4, GpuD4, GpuD4Context, Options},
    D4Model, D4QMod, Element, Lattice, Model, PeriodicBoundary, Point3, Structure,
};
use nalgebra::Matrix3;
fn test_case(ctx: &std::sync::Arc<GpuD4Context>, n: usize, low_memory: bool) {
    let species = [
        Element::Carbon,
        Element::Oxygen,
        Element::Hydrogen,
        Element::Nitrogen,
    ];
    let mut s = Structure::new(
        (0..n).map(|i| species[i % 4]).collect(),
        (0..n)
            .map(|i| {
                Point3::new(
                    3.1 * (i % 8) as f64,
                    3.3 * ((i / 8) % 8) as f64,
                    3.7 * (i / 64) as f64,
                )
            })
            .collect(),
    )
    .unwrap();
    s.total_charge = 0.2;
    let model = Model::from(D4Model::new(&s, D4QMod::Eeq));
    let mut options = Options::gfn2();
    options.cutoff.disp2 = 12.0;
    options.cutoff.disp3 = 6.0;
    options.cutoff.cn = 12.0;
    options.atm_charges = AtmCharges::Provided;
    let mut reference = EeqGpuD4::new_cpu(ctx.clone(), &s, &model, options).unwrap();
    let mut accelerated = if low_memory {
        EeqGpuD4::new_gpu_low_memory(ctx.clone(), &s, &model, options).unwrap()
    } else {
        EeqGpuD4::new_gpu(ctx.clone(), &s, &model, options).unwrap()
    };
    assert!(accelerated.gpu_charge_solver());
    assert!(!reference.gpu_charge_solver());
    let expected = reference.evaluate().unwrap();
    let actual = accelerated.evaluate().unwrap();
    let energy = (actual.energy - expected.energy).abs();
    let force = actual
        .gradient
        .iter()
        .zip(&expected.gradient)
        .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
        .fold(0.0_f64, f64::max);
    let strain = actual
        .sigma
        .iter()
        .zip(&expected.sigma)
        .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
        .fold(0.0_f64, f64::max);
    eprintln!(
        "EEQ_GPU_D4 n={n} energy={energy:e} gradient={force:e} strain={strain:e} gpu_bytes={}",
        accelerated.allocated_bytes()
    );
    assert!(energy < 2e-5 && force < 3e-4 && strain < 3e-3);
    let resident = accelerated.allocated_bytes();
    s.positions[0].x += 0.025;
    accelerated.update_geometry(&s).unwrap();
    reference.update_geometry(&s).unwrap();
    let next = accelerated.evaluate().unwrap();
    assert!(next.energy.is_finite());
    assert_eq!(resident, accelerated.allocated_bytes());
    assert!((next.energy - reference.evaluate().unwrap().energy).abs() < 2e-5);
}

#[test]
fn independent_gpu_charge_d4_energy_force_and_strain_match_f64_eeq_policy() {
    let ctx = pollster::block_on(GpuD4Context::request()).unwrap();
    // At 129 atoms the separate Krylov step has one atom in its last lane group.
    for n in [3, 65, 129, 256] {
        test_case(&ctx, n, false);
    }
    test_case(&ctx, 256, true);
}

/// Device split-Ewald charges, energy, gradient and strain against the f64
/// Ewald LU charges and analytic adjoint response on the same dispersion pass.
fn periodic_case(
    ctx: &std::sync::Arc<GpuD4Context>,
    n: usize,
    stretch: f64,
    boundary: PeriodicBoundary,
) {
    let species = [
        Element::Carbon,
        Element::Oxygen,
        Element::Nitrogen,
        Element::Hydrogen,
    ];
    let width = (n as f64).cbrt().ceil() as usize;
    let height = n.div_ceil(width * width);
    let mut s = Structure::new(
        (0..n).map(|i| species[i % 4]).collect(),
        (0..n)
            .map(|i| {
                Point3::new(
                    0.31 + 3.1 * (i % width) as f64 + 0.07 * (i % 5) as f64,
                    0.43 + 3.3 * ((i / width) % width) as f64 - 0.05 * (i % 3) as f64,
                    0.57 + 3.7 * (i / (width * width)) as f64 + 0.04 * (i % 7) as f64,
                )
            })
            .collect(),
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(
            3.1 * width as f64,
            0.4,
            0.0,
            0.0,
            3.3 * width as f64,
            0.3,
            0.0,
            0.0,
            3.7 * height as f64 * stretch,
        )),
        boundary,
    );
    s.total_charge = 0.0;
    let model = Model::from(D4Model::new(&s, D4QMod::Eeq));
    let mut options = Options::gfn2();
    options.cutoff.disp2 = 12.0;
    options.cutoff.disp3 = 6.0;
    options.cutoff.cn = 12.0;
    options.widths = [2.0, 1.0];

    let mut device = EeqGpuD4::new(ctx.clone(), &s, &model, options).unwrap();
    assert!(device.gpu_charge_solver());
    let reference = |s: &Structure| {
        let state = Eeq2019State::new(s, s.total_charge).unwrap();
        let mut pass = GpuD4::new(ctx.clone(), s, &model, options, state.charges()).unwrap();
        let mut fixed = pass.evaluate().unwrap();
        let response = state.contract_response(&fixed.charge_potential).unwrap();
        for (g, r) in fixed.gradient.iter_mut().zip(&response.gradient) {
            for k in 0..3 {
                g[k] += r[k];
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                fixed.sigma[a][b] += response.virial[(a, b)];
            }
        }
        (state.charges().to_vec(), fixed)
    };
    let compare = |device: &mut EeqGpuD4, s: &Structure, label: &str| {
        let actual = device.evaluate().unwrap();
        let (charges, expected) = reference(s);
        assert_eq!(device.charges().len(), n);
        let charge = device
            .charges()
            .iter()
            .zip(&charges)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let energy = (actual.energy - expected.energy).abs();
        let force = actual
            .gradient
            .iter()
            .zip(&expected.gradient)
            .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
            .fold(0.0_f64, f64::max);
        let strain = actual
            .sigma
            .iter()
            .zip(&expected.sigma)
            .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
            .fold(0.0_f64, f64::max);
        let (reciprocal, iterations) = device.periodic_charge_work().unwrap();
        eprintln!(
            "EEQ {boundary:?} n={n} stretch={stretch} {label} charge={charge:e} energy={energy:e} \
             gradient={force:e} strain={strain:e} K={reciprocal} iterations={iterations:?} \
             gpu_bytes={}",
            device.allocated_bytes()
        );
        (charge, energy, force, strain)
    };
    let (charge, energy, force, strain) = compare(&mut device, &s, "cold");
    assert!(charge < 5e-6 && energy < 1e-7 && force < 5e-8 && strain < 5e-6);
    let resident = device.allocated_bytes();
    for position in s.positions.iter_mut().step_by(3) {
        position.x += 0.011;
        position.z -= 0.007;
    }
    device.update_geometry(&s).unwrap();
    let (charge, energy, force, strain) = compare(&mut device, &s, "warm");
    assert!(charge < 5e-6 && energy < 1e-7 && force < 5e-8 && strain < 5e-6);
    assert_eq!(resident, device.allocated_bytes());
    if boundary != PeriodicBoundary::Bulk {
        use wgpu::util::DeviceExt;
        let mut positions: Vec<_> = s
            .positions
            .iter()
            .map(|r| [r.x as f32, r.y as f32, r.z as f32, 0.])
            .collect();
        positions[1][0] += s.lattice.as_ref().unwrap().vectors[(0, 0)] as f32;
        let input = ctx
            .device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("resident chain or slab positions"),
                contents: bytemuck::cast_slice(&positions),
                usage: wgpu::BufferUsages::COPY_SRC,
            });
        let mut encoder = ctx.device().create_command_encoder(&Default::default());
        device
            .encode_from_positions(&mut encoder, &input, false)
            .unwrap();
        device
            .encode_from_positions(&mut encoder, &input, true)
            .unwrap();
        ctx.queue().submit([encoder.finish()]);
        let actual = device.readback().unwrap();
        let (_, expected) = reference(&s);
        assert!((actual.energy - expected.energy).abs() < 1e-6);
        for (a, b) in actual
            .gradient
            .iter()
            .flatten()
            .zip(expected.gradient.iter().flatten())
        {
            assert!((a - b).abs() < 2e-7, "resident gradient {a} vs {b}");
        }
        for (a, b) in actual
            .sigma
            .iter()
            .flatten()
            .zip(expected.sigma.iter().flatten())
        {
            assert!((a - b).abs() < 1e-5, "resident strain {a} vs {b}");
        }
    }
}

#[test]
fn periodic_eeq_matches_ewald() {
    use wgpu::util::DeviceExt;

    let ctx = pollster::block_on(GpuD4Context::request()).unwrap();
    for boundary in [
        PeriodicBoundary::Chain,
        PeriodicBoundary::Slab,
        PeriodicBoundary::Bulk,
    ] {
        periodic_case(&ctx, 24, 1.0, boundary);
        periodic_case(&ctx, 160, 1.0, boundary);
    }
    periodic_case(&ctx, 160, 4.0, PeriodicBoundary::Bulk);

    // The cutoff excludes self images. Moving O along the open axis
    // removes the only C-O pair and makes the adjoint RHS exactly zero.
    let mut chain = Structure::new(
        vec![Element::Carbon, Element::Oxygen],
        vec![Point3::origin(), Point3::new(1., 2., 0.)],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(3., 0., 0., 0., 0., 0., 0., 0., 0.)),
        PeriodicBoundary::Chain,
    );
    let mut options = Options::gfn2();
    options.cutoff.cn = 6.;
    options.cutoff.disp2 = 2.75;
    options.cutoff.disp3 = 2.75;
    let mut plan = EeqGpuD4::d4(ctx.clone(), &chain, options).unwrap();
    plan.evaluate_energy().unwrap();
    let (_, [charge_steps, adjoint_steps]) = plan.periodic_charge_work().unwrap();
    assert!(charge_steps > 0 && adjoint_steps == 0);
    let baseline = plan.evaluate().unwrap();
    assert!(plan.periodic_charge_work().unwrap().1[1] > 0);
    let charges = plan.charges().to_vec();
    assert_eq!(charges.len(), 2);

    // The translated position is exact in f32. Subtracting the image
    // index from the unwrapped fractional coordinate loses precision.
    chain.positions[1].x += 1024. * 3.;
    plan.update_geometry(&chain).unwrap();
    let host = plan.evaluate().unwrap();
    let same_charges = |q: &[f64]| {
        assert_eq!(q.len(), charges.len());
        assert!(q.iter().zip(&charges).all(|(x, y)| (x - y).abs() < 1e-7));
    };
    same_charges(plan.charges());
    let from_device = |plan: &mut EeqGpuD4, x: f32| {
        let positions = [[0_f32; 4], [x, 2., 0., 0.]];
        let input = ctx
            .device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&positions),
                usage: wgpu::BufferUsages::COPY_SRC,
            });
        let mut encoder = ctx.device().create_command_encoder(&Default::default());
        plan.encode_from_positions(&mut encoder, &input, true)
            .unwrap();
        ctx.queue().submit([encoder.finish()]);
        plan.readback()
    };
    let resident = from_device(&mut plan, chain.positions[1].x as f32).unwrap();
    same_charges(plan.charges());
    for result in [host, resident] {
        assert!((result.energy - baseline.energy).abs() < 1e-9);
        for (a, b) in result
            .gradient
            .iter()
            .flatten()
            .zip(baseline.gradient.iter().flatten())
        {
            assert!((a - b).abs() < 1e-8);
        }
    }

    chain.positions[1] = Point3::new(1., 7., 0.);
    plan.update_geometry(&chain).unwrap();
    let isolated = plan.evaluate().unwrap();
    assert!(isolated.charge_potential.iter().all(|&x| x == 0.));
    assert!(isolated.gradient.iter().flatten().all(|&x| x == 0.));
    assert!(isolated.sigma.iter().flatten().all(|&x| x == 0.));
    assert_eq!(plan.periodic_charge_work().unwrap().1[1], 0);
    let state = Eeq2019State::new(&chain, 0.).unwrap();
    assert_eq!(plan.charges().len(), state.charges().len());
    assert!(plan
        .charges()
        .iter()
        .zip(state.charges())
        .all(|(x, y)| (x - y).abs() < 5e-6));

    chain.positions[1] = Point3::new(1e6, 2., 0.);
    assert!(plan.update_geometry(&chain).is_err());
    assert!(from_device(&mut plan, 1e6).is_err());
}
