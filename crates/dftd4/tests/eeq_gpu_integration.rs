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
