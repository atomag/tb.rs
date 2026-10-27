use super::*;
use crate::{D4Model, D4QMod, Element, Point3};
#[test]
fn two_dimensional_dispatch_preserves_all_outputs_and_checks_capacity() {
    let ctx = pollster::block_on(GpuD4Context::request()).expect("hardware GPU required");
    let n = 129;
    let s = Structure::new(
        vec![Element::Carbon; n],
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
    let model = Model::from(D4Model::new(&s, D4QMod::Eeq));
    let q = vec![0.1; n];
    let mut gpu = GpuD4::new(ctx, &s, &model, Options::gfn2(), &q).unwrap();
    let original = gpu.evaluate().unwrap();
    for plan in &mut gpu.dispatches {
        let count = u64::from(plan[0]) * u64::from(plan[1]);
        *plan = super::super::geometry::dispatch(count, 16).unwrap();
    }
    assert!(gpu.dispatches.iter().any(|d| d[1] > 1));
    let tiled = gpu.evaluate().unwrap();
    assert_eq!(original.energy, tiled.energy);
    assert_eq!(original.gradient, tiled.gradient);
    assert_eq!(original.sigma, tiled.sigma);
    assert_eq!(original.charge_potential, tiled.charge_potential);
    assert_eq!(original.cn_potential, tiled.cn_potential);
    assert!(super::super::geometry::dispatch(257, 16).is_err());
    assert!(super::super::geometry::dispatch(0, 16).is_err());
    assert!(super::super::geometry::dispatch(1, 0).is_err());
}
