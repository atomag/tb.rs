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
fn revgxtb_resident_full_minimum() {
    check_minima(&["H2", "H2O", "H2-dimer"]);
}

#[test]
#[ignore = "release acceptance: active-space caps and complete multi-fragment corrections"]
fn revgxtb_resident_fragment_caps() {
    check_minima(&["C3H8", "CH4-dimer", "H2O-hbond"]);
}

fn check_minima(names: &[&str]) {
    for &name in names {
        let opts = options();
        let mut native = Gxtb::default().prepare(molecule(name)).unwrap();
        assert!(native.energy(&opts).unwrap().convergence.converged);
        let state = native.state().unwrap().unwrap();
        let cpu_space = RevGxtbSpace::from_native(&native, &[1.0], 0).unwrap();
        let gpu_space = cpu_space
            .clone()
            .with_webgpu()
            .expect("hardware WebGPU required");
        for retained_shift in [0.0, 0.012] {
            let cpu = RevGxtb::prepare_from_space(&native, &opts, state, &cpu_space).unwrap();
            let gpu = RevGxtb::prepare_from_space(&native, &opts, state, &gpu_space).unwrap();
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
            assert!(de < 1e-8, "{name} energy {de}");
            assert!(dp < 1e-7, "{name} density {dp}");
            assert!(dx < 1e-7, "{name} coordinates {dx}");
            assert!(dg < 1e-7, "{name} gradient {dg}");
            assert_eq!(ic, ig);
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
