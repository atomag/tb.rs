#![cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]

use dispersion::d4::{
    webgpu::{GpuD4, GpuD4Context, Options},
    D4Dispersion, D4Model, D4QMod, D4SModel, DispersionCache, Element, Model, Point3,
    RationalDampingParameters, RevD4Model, Structure,
};

#[test]
fn molecular_d4_family_matches_cpu_at_fixed_charges() {
    let ctx = pollster::block_on(GpuD4Context::request()).unwrap();
    let structure = Structure::new(
        vec![
            Element::Carbon,
            Element::Oxygen,
            Element::Nitrogen,
            Element::Hydrogen,
        ],
        vec![
            Point3::origin(),
            Point3::new(3.2, 0.1, 0.0),
            Point3::new(-1.1, 3.0, 0.4),
            Point3::new(0.7, -2.5, 1.3),
        ],
    )
    .unwrap();
    let charges = [0.15, -0.3, 0.05, 0.1];
    for (model, options, cpu) in [
        (
            Model::from(D4Model::new(&structure, D4QMod::Gfn2)),
            Options::gfn2(),
            D4Dispersion::from_gfn2(&structure),
        ),
        (
            Model::from(D4SModel::new(&structure, D4QMod::Gfn2)),
            Options::gfn2(),
            D4Dispersion::smooth(
                &structure,
                RationalDampingParameters::GFN2_XTB,
                D4QMod::Gfn2,
            ),
        ),
        (
            Model::from(RevD4Model::new(&structure)),
            Options::gxtb(),
            D4Dispersion::from_gxtb(&structure),
        ),
    ] {
        let mut cache = DispersionCache::new(0);
        let (atm, mut gradient, mut sigma) = cpu.non_scf_full(&structure, &mut cache).unwrap();
        let pair = cpu.scf_energy(&structure, &mut cache, &charges).unwrap();
        let potential = cpu.scf_potential(&structure, &mut cache, &charges).unwrap();
        cpu.accumulate_scf_gradient_sigma(
            &structure,
            &mut cache,
            &charges,
            &mut gradient,
            &mut sigma,
        )
        .unwrap();

        let mut gpu = GpuD4::new(ctx.clone(), &structure, &model, options, &charges).unwrap();
        let result = gpu.evaluate().unwrap();
        let check = |actual: f64, expected: f64| {
            assert!(
                (actual - expected).abs() < 1e-7,
                "{:?}: {actual} differs from {expected}",
                options.damping
            );
        };
        check(result.two_body_energy, pair);
        check(result.three_body_energy, atm);
        for (i, &value) in potential.iter().enumerate() {
            check(result.charge_potential[i], value);
        }
        for ((i, j), &value) in gradient.indexed_iter() {
            check(result.gradient[i][j], value);
        }
        for ((i, j), &value) in sigma.indexed_iter() {
            check(result.sigma[i][j], value);
        }
    }
}
