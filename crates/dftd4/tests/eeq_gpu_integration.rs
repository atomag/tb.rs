#![cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use dftd4::{
    webgpu::{AtmCharges, EeqGpuD4, GpuD4Context, Options},
    D4Model, D4QMod, Element, Model, Point3, Structure,
};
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
    for n in [3, 65, 256] {
        test_case(&ctx, n, false);
    }
}

#[test]
#[ignore = "large CPU/GPU D4 oracle: run in release mode"]
fn large_gpu_charge_d4_energy_force_and_strain_match_f64() {
    let ctx = pollster::block_on(GpuD4Context::request()).unwrap();
    for n in [512, 1025] {
        test_case(&ctx, n, false);
    }
}


#[test]
#[ignore = "large low-memory GPU C6 parity: run in release mode"]
fn large_low_memory_gpu_charge_d4_matches_f64() {
    let ctx = pollster::block_on(GpuD4Context::request()).unwrap();
    for n in [512, 1025] {
        test_case(&ctx, n, true);
    }
}


#[test]
#[ignore = "2048-atom f32 accuracy boundary diagnostic; run in release mode"]
fn compact_2048_precision_vs_dense_diagnostic() {
    let ctx = pollster::block_on(GpuD4Context::request()).unwrap();
    let n = 2048;
    let species = [Element::Carbon, Element::Oxygen, Element::Hydrogen, Element::Nitrogen];
    let mut s = Structure::new(
        (0..n).map(|i| species[i % 4]).collect(),
        (0..n).map(|i| Point3::new(
            3.1 * (i % 8) as f64,
            3.3 * ((i / 8) % 8) as f64,
            3.7 * (i / 64) as f64,
        )).collect(),
    ).unwrap();
    s.total_charge = 0.2;
    let model: Model = D4Model::new(&s, D4QMod::Eeq).into();
    let mut options = Options::gfn2();
    options.cutoff.disp2 = 12.0;
    options.cutoff.disp3 = 6.0;
    options.cutoff.cn = 12.0;
    options.atm_charges = AtmCharges::Provided;
    let mut reference = EeqGpuD4::new_cpu(ctx.clone(), &s, &model, options).unwrap();
    let mut dense = EeqGpuD4::new_gpu_dense(ctx.clone(), &s, &model, options).unwrap();
    let mut compact = EeqGpuD4::new_gpu_low_memory(ctx, &s, &model, options).unwrap();
    let f64_ref = reference.evaluate().unwrap();
    let dense_result = dense.evaluate().unwrap();
    let compact_result = compact.evaluate().unwrap();
    let dense_error = (dense_result.energy - f64_ref.energy).abs();
    let compact_error = (compact_result.energy - f64_ref.energy).abs();
    let c6_error = (dense_result.energy - compact_result.energy).abs();
    let gradient_delta = dense_result.gradient.iter().zip(&compact_result.gradient)
        .flat_map(|(a,b)| (0..3).map(move |k| (a[k]-b[k]).abs()))
        .fold(0.0f64,f64::max);
    eprintln!("GPU_2048_BOUNDARY dense_vs_cpu={dense_error:e} compact_vs_cpu={compact_error:e} compact_vs_dense={c6_error:e} gradient_delta={gradient_delta:e} dense_bytes={} compact_bytes={}",
        dense.allocated_bytes(),compact.allocated_bytes());
    assert!(c6_error < 5e-6 && gradient_delta < 3e-5);
    assert!(compact.allocated_bytes()*2 < dense.allocated_bytes());
}

#[test]
fn compact_c6_matches_dense_for_both_atm_charge_policies() {
    let ctx = pollster::block_on(GpuD4Context::request()).unwrap();
    let n = 256;
    let species = [Element::Carbon, Element::Oxygen, Element::Nitrogen, Element::Hydrogen];
    let mut structure = Structure::new(
        (0..n).map(|i| species[i % 4]).collect(),
        (0..n).map(|i| Point3::new(
            3.1 * (i % 8) as f64,
            3.3 * ((i / 8) % 8) as f64,
            3.7 * (i / 64) as f64,
        )).collect(),
    ).unwrap();
    structure.total_charge = 0.2;
    let model: Model = D4Model::new(&structure, D4QMod::Eeq).into();
    for policy in [AtmCharges::Provided, AtmCharges::Neutral] {
        let mut options = Options::gfn2();
        options.cutoff.disp2 = 12.0;
        options.cutoff.disp3 = 6.0;
        options.cutoff.cn = 12.0;
        options.atm_charges = policy;
        let mut dense = EeqGpuD4::new_gpu(ctx.clone(), &structure, &model, options).unwrap();
        let mut compact = EeqGpuD4::new_gpu_low_memory(
            ctx.clone(), &structure, &model, options
        ).unwrap();
        let compact_bytes = compact.allocated_bytes();
        assert!(compact_bytes * 2 < dense.allocated_bytes(),
            "compact D4 features must reduce retained GPU memory");
        let a = dense.evaluate().unwrap();
        let b = compact.evaluate().unwrap();
        let energy_error = (a.energy - b.energy).abs();
        let force_error = a.gradient.iter().zip(b.gradient.iter())
            .flat_map(|(x, y)| (0..3).map(move |k| (x[k]-y[k]).abs()))
            .fold(0.0_f64, f64::max);
        let strain_error = (0..3).flat_map(|i| (0..3)
            .map(move |j| (a.sigma[i][j]-b.sigma[i][j]).abs()))
            .fold(0.0_f64, f64::max);
        eprintln!("D4_COMPACT policy={policy:?} energy={energy_error:e} grad={force_error:e} strain={strain_error:e} dense={} compact={}",
            dense.allocated_bytes(), compact_bytes);
        assert!(energy_error < 5e-6 && force_error < 3e-5 && strain_error < 1e-3);
        structure.positions[0].x += 0.021;
        dense.update_geometry(&structure).unwrap();
        compact.update_geometry(&structure).unwrap();
        assert_eq!(compact.allocated_bytes(), compact_bytes);
        assert!((dense.evaluate().unwrap().energy-compact.evaluate().unwrap().energy).abs()<5e-6);
        structure.positions[0].x -= 0.021;
    }
}

#[test]
fn gpu_topology_replacement_keeps_explicit_charge_solver() {
    let ctx = pollster::block_on(GpuD4Context::request()).unwrap();
    let initial = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![Point3::origin(), Point3::new(1.5, 0.0, 1.0), Point3::new(-1.5, 0.0, 1.0)],
    ).unwrap();
    let options = Options::gfn2();
    let model: Model = D4Model::new(&initial, D4QMod::Eeq).into();
    let mut gpu = EeqGpuD4::new_gpu(ctx, &initial, &model, options).unwrap();
    assert!(gpu.gpu_charge_solver());
    let mut extended = initial.clone();
    extended.positions.push(Point3::new(0.0, 0.0, 4.0));
    extended.elements.push(Element::Hydrogen);
    extended.natoms += 1;
    let updated_model: Model = D4Model::new(&extended, D4QMod::Eeq).into();
    gpu.replace_geometry(&extended, &updated_model, options).unwrap();
    assert!(gpu.gpu_charge_solver());
    assert_eq!(gpu.charges().len(), 4);
    assert!(gpu.evaluate().unwrap().energy.is_finite());
    extended.total_charge = f64::NAN;
    assert!(gpu.replace_geometry(&extended, &updated_model, options).is_err());
    assert!(gpu.gpu_charge_solver());
    assert_eq!(gpu.charges().len(), 4);
    assert!(gpu.evaluate().unwrap().energy.is_finite());
}
