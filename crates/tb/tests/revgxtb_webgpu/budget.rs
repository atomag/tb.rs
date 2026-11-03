use super::*;
#[test]
fn revgxtb_resident_budget_policy() {
    let opts = options();
    let mut native = Gxtb::default()
        .prepare(super::resident::molecule("H2O"))
        .unwrap();
    assert!(native.energy(&opts).unwrap().convergence.converged);
    let state = native.state().unwrap().unwrap();
    let cpu_space = RevGxtbSpace::from_native(&native, &[1.0], 0).unwrap();
    let gpu_space = cpu_space
        .clone()
        .with_webgpu()
        .expect("hardware WebGPU required");
    for tolerance in [1e-5, 1e-4] {
        for limit in [0, 1, 2] {
            let cpu = RevGxtb::prepare_from_space(&native, &opts, state, &cpu_space).unwrap();
            let gpu = RevGxtb::prepare_from_space(&native, &opts, state, &gpu_space).unwrap();
            let x = vec![0.0; cpu.dimension()];
            let expected = cpu.minimize(&x, None, tolerance, limit);
            let actual = gpu.minimize_resident_webgpu(&x, tolerance, limit);
            assert_eq!(
                expected.is_ok(),
                actual.is_ok(),
                "tol={tolerance} budget={limit}"
            );
            if let (Ok((xc, ec, ic)), Ok((xg, eg, ig, _))) = (expected, actual) {
                assert_eq!(ic, ig);
                assert!((ec.energy_hartree - eg.energy_hartree).abs() < 1e-8);
                assert!(max_error(&xc, &xg) < 1e-8);
                assert!(
                    max_error(
                        ec.density.as_slice().unwrap(),
                        eg.density.as_slice().unwrap()
                    ) < 1e-7
                );
            }
        }
    }
    let gpu = RevGxtb::prepare_from_space(&native, &opts, state, &gpu_space).unwrap();
    assert!(gpu
        .minimize_resident_webgpu(&vec![f64::NAN; gpu.dimension()], 1e-5, 80)
        .is_err());
    assert!(gpu.minimize_resident_webgpu(&[], 1e-5, 80).is_err());
}
