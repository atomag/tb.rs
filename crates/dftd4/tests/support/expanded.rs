use super::*;
use dftd4::webgpu::EeqGpuD4;
use nalgebra::Matrix3;
#[path = "periodic_oracle.rs"]
mod oracle;
fn periodic_fixture(p: PeriodicBoundary) -> Structure {
    Structure::new(
        vec![Element::Carbon, Element::Oxygen, Element::Hydrogen],
        vec![
            Point3::new(0.3, 0.4, 0.5),
            Point3::new(2.4, 1.1, 0.8),
            Point3::new(1.2, 2.6, 1.3),
        ],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(4.7, 1.0, 0.7, 0.0, 5.3, 0.4, 0.0, 0.0, 6.1)),
        p,
    )
}
fn options(rev: bool) -> Options {
    let mut o = if rev {
        Options::gxtb()
    } else {
        Options::gfn2()
    };
    o.cutoff = RealspaceCutoff {
        cn: 7.2,
        disp2: 7.0,
        disp3: 5.5,
    };
    o.widths = [1.0, 1.0];
    o
}
fn model(s: &Structure, kind: usize) -> Model {
    match kind {
        0 => D4Model::new(s, D4QMod::Eeq).into(),
        1 => D4SModel::new(s, D4QMod::Eeq).into(),
        _ => RevD4Model::new(s).into(),
    }
}
fn total_periodic(s: &Structure, m: &Model, q: &[f64], o: Options) -> f64 {
    oracle::scalar_periodic(s, m, q, o).iter().sum()
}
fn strained(s: &Structure, a: usize, b: usize, h: f64) -> Structure {
    let mut f = Matrix3::identity();
    f[(a, b)] += h;
    let mut t = s.clone();
    for p in &mut t.positions {
        *p = Point3::from(f * p.coords);
    }
    if let Some(l) = s.lattice.as_ref() {
        t.lattice = Some(Lattice::new(f * l.vectors));
    }
    t
}
#[test]
fn periodic_models_match_scalar_and_image_relabeling() {
    let ctx = context();
    let q = [0.2, -0.3, 0.1];
    for p in [
        PeriodicBoundary::Chain,
        PeriodicBoundary::Slab,
        PeriodicBoundary::Bulk,
    ] {
        let s = periodic_fixture(p);
        for kind in 0..3 {
            let m = model(&s, kind);
            for policy in [AtmCharges::Neutral, AtmCharges::Provided] {
                let mut o = options(kind == 2);
                o.atm_charges = policy;
                let mut gpu = GpuD4::new(ctx.clone(), &s, &m, o, &q).unwrap();
                let out = gpu.evaluate().unwrap();
                let expected = oracle::scalar_periodic(&s, &m, &q, o);
                close(
                    out.two_body_energy,
                    expected[0],
                    3e-7,
                    "periodic pair per cell",
                );
                close(
                    out.three_body_energy,
                    expected[1],
                    3e-8,
                    "periodic ATM per cell",
                );
                assert!(expected[0].abs() > 1e-5 && expected[1].abs() > 1e-10);
                let expected_cn = cn(&s, &m, o.cutoff.cn);
                for (a, b) in out.coordination_numbers.iter().zip(expected_cn) {
                    close(*a, b, 2e-6, "periodic CN");
                }
                let bytes = gpu.allocated_bytes();
                let buffer = gpu.result_buffer().clone();
                let mut shifted = s.clone();
                shifted.positions[1] += s.lattice.as_ref().unwrap().vectors.column(0) * 3.0;
                gpu.update_inputs(&shifted, &q).unwrap();
                let replay = gpu.evaluate().unwrap();
                close(replay.energy, out.energy, 1e-9, "image relabeling");
                assert_eq!(bytes, gpu.allocated_bytes());
                assert_eq!(&buffer, gpu.result_buffer());
                eprintln!("D4_PBC kind={kind} p={p:?} atm={policy:?} images={} pair_error={:e} atm_error={:e}",gpu.image_count(),(out.two_body_energy-expected[0]).abs(),(out.three_body_energy-expected[1]).abs());
            }
        }
    }
}
#[test]
fn periodic_fixed_charge_gradient_strain_and_single_atom_images() {
    let ctx = context();
    let h = 1e-4;
    for kind in [0, 2] {
        for single in [false, true] {
            let s = if single {
                Structure::new(vec![Element::Carbon], vec![Point3::origin()])
                    .unwrap()
                    .with_lattice(
                        Lattice::new(Matrix3::new(3.4, 0.4, 0.2, 0.0, 3.9, 0.3, 0.0, 0.0, 4.5)),
                        PeriodicBoundary::Bulk,
                    )
            } else {
                periodic_fixture(PeriodicBoundary::Bulk)
            };
            let q = if single {
                vec![0.0]
            } else {
                vec![0.2, -0.3, 0.1]
            };
            let m = model(&s, kind);
            let o = options(kind == 2);
            let mut gpu = GpuD4::new(ctx.clone(), &s, &m, o, &q).unwrap();
            let out = gpu.evaluate().unwrap();
            let e = oracle::scalar_periodic(&s, &m, &q, o);
            close(out.energy, e.iter().sum(), 3e-7, "self-image energy");
            assert!(out.three_body_energy.abs() > 1e-10);
            for i in 0..s.natoms {
                for a in 0..3 {
                    let mut plus = s.clone();
                    let mut minus = s.clone();
                    plus.positions[i][a] += h;
                    minus.positions[i][a] -= h;
                    let fd = (total_periodic(&plus, &m, &q, o) - total_periodic(&minus, &m, &q, o))
                        / (2.0 * h);
                    close(
                        out.gradient[i][a],
                        fd,
                        3e-6,
                        "periodic fixed-charge gradient",
                    );
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    let fd = (total_periodic(&strained(&s, a, b, h), &m, &q, o)
                        - total_periodic(&strained(&s, a, b, -h), &m, &q, o))
                        / (2.0 * h);
                    close(out.sigma[a][b], fd, 3e-6, "periodic strain derivative");
                }
            }
        }
    }
}
#[test]
fn automatic_eeq_charges_and_total_response() {
    let ctx = context();
    let h = 1e-4;
    for periodic in [false, true] {
        let mut s = periodic_fixture(if periodic {
            PeriodicBoundary::Bulk
        } else {
            PeriodicBoundary::None
        });
        if !periodic {
            s.lattice = None;
        }
        s.total_charge = 0.25;
        let m = model(&s, 0);
        let mut o = options(false);
        o.atm_charges = AtmCharges::Provided;
        let mut calc = EeqGpuD4::new(ctx.clone(), &s, &m, o).unwrap();
        let out = calc.evaluate().unwrap();
        close(calc.charges().iter().sum(), 0.25, 1e-10, "EEQ total charge");
        let evaluate = |t: &Structure| {
            let state = charges::Eeq2019State::new(t, t.total_charge).unwrap();
            total_periodic(t, &m, state.charges(), o)
        };
        let mut fixed = GpuD4::new(ctx.clone(), &s, &m, o, calc.charges()).unwrap();
        let fixed = fixed.evaluate().unwrap();
        let chain = out
            .gradient
            .iter()
            .flatten()
            .zip(fixed.gradient.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(chain > 1e-7, "charge-response test must be nonvacuous");
        for i in 0..s.natoms {
            for a in 0..3 {
                let mut plus = s.clone();
                let mut minus = s.clone();
                plus.positions[i][a] += h;
                minus.positions[i][a] -= h;
                let fd = (evaluate(&plus) - evaluate(&minus)) / (2.0 * h);
                close(out.gradient[i][a], fd, 4e-6, "EEQ total gradient");
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                let fd = (evaluate(&strained(&s, a, b, h)) - evaluate(&strained(&s, a, b, -h)))
                    / (2.0 * h);
                close(out.sigma[a][b], fd, 4e-6, "EEQ total strain");
            }
        }
        let q = calc.charges().to_vec();
        let mut bad = s.clone();
        bad.positions[0][0] = f64::NAN;
        assert!(calc.update_geometry(&bad).is_err());
        assert_eq!(q, calc.charges());
        s.positions[0][0] += 0.12;
        let bytes = calc.allocated_bytes();
        calc.update_geometry(&s).unwrap();
        assert_eq!(bytes, calc.allocated_bytes());
        assert_ne!(q, calc.charges());
        let changed = calc.evaluate().unwrap();
        assert!((changed.energy - out.energy).abs() > 1e-8);
        eprintln!(
            "D4_AUTO_EEQ periodic={periodic} charge_chain={chain:e} charges={:?}",
            calc.charges()
        );
    }
}
#[test]
fn more_than_1024_atoms_have_nonzero_tail_and_retained_replay() {
    let ctx = context();
    let n = 1025;
    let s = Structure::new(
        vec![Element::Cerium; n],
        (0..n)
            .map(|i| {
                Point3::new(
                    4.1 * (i % 16) as f64,
                    4.3 * ((i / 16) % 16) as f64,
                    4.7 * (i / 256) as f64,
                )
            })
            .collect(),
    )
    .unwrap();
    let q = vec![0.0; n];
    let m = model(&s, 2);
    let mut o = options(true);
    if let Damping::Screened(p) = &mut o.damping {
        p.s9 = 0.0;
    }
    let mut gpu = GpuD4::new(ctx.clone(), &s, &m, o, &q).unwrap();
    let out = gpu.evaluate().unwrap();
    assert!(
        out.energy.is_finite() && out.energy.abs() > 1e-3 && out.atom_energies[n - 1].abs() > 1e-6
    );
    // Ce has one reference: CN interpolation is constant. A singleton supplies
    // the f64 C6 oracle without allocating an N*N*references CPU weight tensor.
    let one = Structure::new(vec![Element::Cerium], vec![Point3::origin()]).unwrap();
    let om = model(&one, 2);
    let coeff = c6(&one, &om, &[0.0], &[0.0])[[0, 0]];
    let rd = (3.0 * om.r4r2()[0].powi(2)).sqrt();
    let Damping::Screened(p) = o.damping else {
        unreachable!()
    };
    let mut expected = 0.0;
    for i in 0..n {
        for j in 0..i {
            let r = (s.positions[i] - s.positions[j]).norm();
            if r > o.cutoff.disp2 {
                continue;
            }
            let d = r + (p.a1 * rd + p.a2) * 0.5 * (1.0 + libm::erf(-p.beta * (r - p.rs * rd)));
            expected -= coeff
                * (p.s6 / d.powi(6) + p.s8 * rd * rd / d.powi(8))
                * switch(r, o.cutoff.disp2, o.widths[0]);
        }
    }
    close(
        out.energy,
        expected,
        2e-5,
        "large single-reference scalar energy",
    );
    let bytes = gpu.allocated_bytes();
    let replay = gpu.evaluate().unwrap();
    assert_eq!(out.energy, replay.energy);
    assert_eq!(bytes, gpu.allocated_bytes());
    eprintln!(
        "D4_LARGE n={n} energy={} expected={expected} bytes={bytes}",
        out.energy
    );
}
