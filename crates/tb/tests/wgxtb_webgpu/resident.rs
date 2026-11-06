use super::*;

pub(super) fn molecule(name: &str) -> Structure {
    match name {
        "H2" => Structure::new(
            vec![Element::H, Element::H],
            vec![Point3::origin(), Point3::new(0.0, 0.0, 1.4)],
        ),
        "H2O" => Structure::new(
            vec![Element::Oxygen, Element::H, Element::H],
            vec![
                Point3::origin(),
                Point3::new(0.0, 1.43, 1.107),
                Point3::new(0.0, -1.43, 1.107),
            ],
        ),
        "H2-dimer" => Structure::new(
            vec![Element::H; 4],
            vec![
                Point3::origin(),
                Point3::new(0.0, 0.0, 1.4),
                Point3::new(0.0, 0.0, 6.0),
                Point3::new(0.0, 0.0, 7.4),
            ],
        ),
        "CH4" => Structure::new(
            vec![
                Element::Carbon,
                Element::H,
                Element::H,
                Element::H,
                Element::H,
            ],
            vec![
                Point3::origin(),
                Point3::new(1.19, 1.19, 1.19),
                Point3::new(-1.19, -1.19, 1.19),
                Point3::new(-1.19, 1.19, -1.19),
                Point3::new(1.19, -1.19, -1.19),
            ],
        ),
        "H2O-dimer" => Structure::new(
            vec![
                Element::Oxygen,
                Element::H,
                Element::H,
                Element::Oxygen,
                Element::H,
                Element::H,
            ],
            vec![
                Point3::origin(),
                Point3::new(0.0, 1.43, 1.107),
                Point3::new(0.0, -1.43, 1.107),
                Point3::new(0.0, 0.0, 5.5),
                Point3::new(0.0, 1.43, 6.607),
                Point3::new(0.0, -1.43, 6.607),
            ],
        ),
        "CH4-dimer" => {
            let first = molecule("CH4");
            let mut elements = first.elements.clone();
            elements.extend(first.elements.iter().copied());
            let mut positions = first.positions.clone();
            positions.extend(
                first
                    .positions
                    .iter()
                    .map(|r| r + nalgebra::Vector3::new(0.0, 0.0, 7.0)),
            );
            Structure::new(elements, positions)
        }
        "H2O-hbond" => {
            let first = molecule("H2O");
            let mut elements = first.elements.clone();
            elements.extend(first.elements.iter().copied());
            let shift = nalgebra::Vector3::new(0.0, 4.35, 3.37);
            let mut positions = first.positions.clone();
            positions.extend(first.positions.iter().map(|r| r + shift));
            Structure::new(elements, positions)
        }
        "C3H8" => {
            let c = [
                Point3::new(-2.9, 0.0, 0.0),
                Point3::origin(),
                Point3::new(1.086, 2.689, 0.0),
            ];
            let mut positions = c.to_vec();
            for (terminal, phase) in [(0, 0.0), (2, std::f64::consts::FRAC_PI_3)] {
                let outward = (c[terminal] - c[1]).normalize();
                let axis = nalgebra::Vector3::z();
                let other = outward.cross(&axis);
                for k in 0..3 {
                    let angle = phase + 2.0 * std::f64::consts::PI * k as f64 / 3.0;
                    positions.push(
                        c[terminal]
                            + 2.05
                                * (outward / 3.0
                                    + (8.0_f64 / 9.0).sqrt()
                                        * (angle.cos() * axis + angle.sin() * other)),
                    );
                }
            }
            let bisector = -((c[0] - c[1]).normalize() + (c[2] - c[1]).normalize()).normalize();
            for sign in [-1.0, 1.0] {
                positions.push(
                    c[1] + 2.05
                        * (bisector / 3.0_f64.sqrt()
                            + sign * (2.0_f64 / 3.0).sqrt() * nalgebra::Vector3::z()),
                );
            }
            let mut elements = vec![Element::Carbon; 3];
            elements.extend([Element::H; 8]);
            Structure::new(elements, positions)
        }
        _ => panic!("unknown fixture"),
    }
    .unwrap()
}

#[test]
fn wgxtb_resident_full_minimum() {
    check_minima(&["H2", "H2O", "H2-dimer"]);
}

#[test]
fn wgxtb_stateful_gpu_space_rebuilds_after_geometry_changes() {
    use tb::xtb::wgxtb::WgxtbModel;
    let options = options();
    let structure = molecule("H2");
    let mut cpu = WgxtbModel::new().prepare(structure.clone()).unwrap();
    let mut gpu = WgxtbModel::new().with_webgpu(true).prepare(structure.clone()).unwrap();
    let reference = cpu.energy(&options).unwrap().total;
    let actual = gpu.energy(&options).unwrap().total;
    assert!((actual-reference).abs() < 1e-9);
    assert_eq!(gpu.energy(&options).unwrap().total, actual);
    let cpu_gradient = cpu.gradient(&options).unwrap().gradient;
    let gpu_gradient = gpu.gradient(&options).unwrap().gradient;
    assert!(max_error(cpu_gradient.as_slice().unwrap(), gpu_gradient.as_slice().unwrap()) < 3e-6);
    let mut displaced = structure;
    displaced.positions[1].z += 0.03;
    cpu.replace_structure(displaced.clone(), tb::xtb::StateReuse::Preserve).unwrap();
    gpu.replace_structure(displaced, tb::xtb::StateReuse::Preserve).unwrap();
    let reference = cpu.energy(&options).unwrap().total;
    let changed = gpu.energy(&options).unwrap().total;
    assert!((changed-reference).abs() < 1e-9);
    assert!((changed-actual).abs() > 1e-6);
}

#[test]
#[ignore = "release acceptance: active-space caps and complete multi-fragment corrections"]
fn wgxtb_resident_fragment_caps() {
    check_minima(&["C3H8", "CH4-dimer", "H2O-hbond"]);
}

fn check_minima(names: &[&str]) {
    for &name in names {
        let opts = options();
        let mut native = Gxtb::default().prepare(molecule(name)).unwrap();
        assert!(native.energy(&opts).unwrap().convergence.converged);
        let state = native.state().unwrap().unwrap();
        let cpu_space = WgxtbSpace::from_native(&native, &[1.0], 0).unwrap();
        let stages = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = stages.clone();
        let progress = tb::xtb::wgxtb::WgxtbProgressCallback::new(move |p| {
            recorded.lock().unwrap().push((p.stage, p.iteration, p.total));
        });
        let gpu_space = WgxtbSpace::from_native_for_webgpu(&native, &[1.0], 0, Some(&progress))
            .unwrap()
            .with_webgpu_progress(Some(&progress))
            .expect("hardware WebGPU required");
        assert_eq!(*stages.lock().unwrap(),
            ["integrals", "grid", "vv10-plan", "upload-grid", "upload-kernel"]
                .into_iter().flat_map(|stage| [(stage,0,1), (stage,1,1)]).collect::<Vec<_>>());
        for retained_shift in [0.0, 0.012] {
            let cpu = Wgxtb::prepare_from_space(&native, &opts, state, &cpu_space).unwrap();
            let gpu = Wgxtb::prepare_from_space(&native, &opts, state, &gpu_space).unwrap();
            let mut initial = vec![0.0; cpu.dimension()];
            if cpu.retained_dimension() > 0 {
                initial[0] = retained_shift;
            }
            let (xc, ec, ic) = cpu.minimize(&initial, None, 1e-5, 80).unwrap();
            let (xg, eg, ig, report) = gpu.minimize_resident_webgpu(&initial, 1e-5, 80).unwrap();
            let de = (ec.energy_hartree - eg.energy_hartree).abs();
            let dp = max_error(
                ec.density.as_slice().unwrap(),
                eg.density.as_slice().unwrap(),
            );
            let dx = max_error(&xc, &xg);
            let dg = max_error(&ec.gradient, &eg.gradient);
            eprintln!("FULL_RESIDENT {name} retained={retained_shift}: dE={de:.3e} dP={dp:.3e} dx={dx:.3e} dg={dg:.3e} iters={ic}/{ig} report={report:?}");
            if dp >= 1e-7 {
                let same_cpu = cpu.evaluate_corrected(&xg).unwrap();
                let same_gpu = gpu.evaluate_corrected(&xg).unwrap();
                let original_vs_same_cpu = max_error(
                    ec.density.as_slice().unwrap(), same_cpu.density.as_slice().unwrap());
                let same_cpu_vs_gpu = max_error(
                    same_cpu.density.as_slice().unwrap(), same_gpu.density.as_slice().unwrap());
                let resident_vs_same_gpu = max_error(
                    eg.density.as_slice().unwrap(), same_gpu.density.as_slice().unwrap());
                eprintln!("RESIDENT_DENSITY_LOCALIZE {name} retained={retained_shift}: original_cpu_vs_same_cpu={original_vs_same_cpu:.14e} same_cpu_vs_gpu={same_cpu_vs_gpu:.14e} resident_vs_same_gpu={resident_vs_same_gpu:.14e} cpu_energy={:.14e} fresh_cpu_energy={:.14e} fresh_gpu_energy={:.14e}",
                    ec.energy_hartree, same_cpu.energy_hartree, same_gpu.energy_hartree);
            }
            assert!(de < 1e-8, "{name} energy {de}");
            assert!(dp < 1e-7, "{name} density {dp}");
            assert!(dx < 1e-7, "{name} coordinates {dx}");
            assert!(dg < 1e-7, "{name} gradient {dg}");
            assert_eq!(ic, ig);
            if name == "CH4-dimer" && retained_shift != 0.0 {
                for sign in [-1.0, 1.0] {
                    let mut perturbed = xc.clone();
                    for (i, value) in perturbed[cpu.retained_dimension()..].iter_mut().enumerate() {
                        *value += sign * if i % 2 == 0 { 64.0 } else { -64.0 } * f64::EPSILON;
                    }
                    let displacement = max_error(&xc, &perturbed);
                    assert!(displacement > 0.0 && displacement < 2e-14);
                    let changed = cpu.evaluate_corrected(&perturbed).unwrap();
                    let delta = max_error(
                        ec.density.as_slice().unwrap(), changed.density.as_slice().unwrap());
                    eprintln!("CC_CUTOFF_ROUNDOFF {name} sign={sign} dx={displacement:.14e} dP={delta:.14e}");
                    assert!(delta < 1e-7, "{name} roundoff-scale density change {delta}");
                }
            }
            assert_eq!(report.terminal_materializations, 1);
            assert_eq!(
                report.control_readback_bytes,
                16 * report.status_checkpoints
            );
            assert!(report.coupled_cluster_fragments > 0);
            assert!(gpu.minimize_resident_webgpu(&initial, 1e-8, 80).is_err());
        }
    }
}
