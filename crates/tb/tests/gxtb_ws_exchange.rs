//! WS point-kernel acceptance: analytic limits, independent ERI contraction,
//! finite differences, lattice covariance. No reference executable is used.
#![cfg(feature = "gxtb-audit")]
use mctc::io::{read_poscar, CoordinateUnit, Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::Array2;
use std::{fs::File, path::PathBuf};
use tb::audit::exchange::{
    gxtb_kfock_default_parameter_table, gxtb_mfx_wigner_seitz, mfx_energy_from_fock,
    mfx_fock_matrix_compact,
};
use tb::basis::BasisSet;

fn phase(name: &str) -> Structure {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(p).unwrap(), CoordinateUnit::Angstrom).unwrap()
}
fn expand(g: &Array2<f64>, b: &BasisSet) -> Array2<f64> {
    Array2::from_shape_fn((b.nao, b.nao), |(i, j)| g[[b.ao2sh[i], b.ao2sh[j]]])
}
fn maxerr(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}
fn dot(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn skew() -> Structure {
    Structure::new(
        vec![Element::Lithium, Element::C],
        vec![Point3::new(0.3, 0.5, 0.9), Point3::new(8.7, 1.3, 4.2)],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(10., 2.1, 0.4, 0., 11., 0.7, 0., 0., 13.)),
        PeriodicBoundary::Bulk,
    )
}

#[test]
fn ws_exact_localized_band_and_shell_promotion_limits() {
    for name in ["graphite", "liBcc", "lic6", "lic12"] {
        let s = phase(name);
        let b = BasisSet::new_gfn2(&s).unwrap();
        let g = gxtb_mfx_wigner_seitz(&s, &b, None).unwrap().0;
        let mut finite = s.clone();
        finite.periodic = PeriodicBoundary::None;
        finite.lattice = None;
        let central = gxtb_kfock_default_parameter_table(&finite, &b)
            .unwrap()
            .density;
        for i in 0..b.nsh {
            assert_eq!(g[[i, i]], central[[i, i]]);
        }
        let ga = expand(&g, &b);
        let gc = expand(&central, &b);
        let overlap = Array2::eye(b.nao);
        for promoted in [false, true] {
            let mut p = Array2::<f64>::zeros((b.nao, b.nao));
            for a in 0..s.natoms {
                let sh = b.ish_at[a];
                let s_ao = b.iao_sh[sh];
                let p_ao = b.iao_sh[sh + 1];
                if s.elements[a] == Element::C {
                    p[[p_ao, p_ao]] = 2.0;
                    let other = if promoted { p_ao + 1 } else { s_ao };
                    p[[other, other]] = 2.0;
                } else {
                    let i = if promoted { p_ao } else { s_ao };
                    p[[i, i]] = 1.0;
                }
            }
            let fp = mfx_fock_matrix_compact(overlap.view(), p.view(), ga.view()).unwrap();
            let fc = mfx_fock_matrix_compact(overlap.view(), p.view(), gc.view()).unwrap();
            let e = mfx_energy_from_fock(fp.view(), p.view()).unwrap();
            let reference = mfx_energy_from_fock(fc.view(), p.view()).unwrap();
            assert!((e - reference).abs() < 1e-12);
            assert!(maxerr(&fp, &fc) < 1e-12);
            println!(
                "WS_LIMIT {}",
                serde_json::json!({"phase":name,"promoted":promoted,"energy_error_Ha":e-reference,"fock_error":maxerr(&fp,&fc)})
            );
        }
    }
}

#[test]
fn ws_nonorthogonal_four_index_exchange_and_variational_response() {
    let mol = skew();
    let b = BasisSet::new_gfn2(&mol).unwrap();
    let n = b.nao;
    let gamma = expand(&gxtb_mfx_wigner_seitz(&mol, &b, None).unwrap().0, &b);
    let s = Array2::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            1.0
        } else {
            0.02 * ((i + j + 1) as f64).sin()
        }
    });
    let p = Array2::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            0.6
        } else {
            0.03 * ((i + j + 3) as f64).cos()
        }
    });
    let q = Array2::from_shape_fn((n, n), |(i, j)| 0.07 * ((i + j + 2) as f64).sin());
    let f = mfx_fock_matrix_compact(s.view(), p.view(), gamma.view()).unwrap();
    let mut direct = Array2::<f64>::zeros((n, n));
    // SI148 ERI endpoints and the closed-shell exchange factor, with every
    // index summed independently of the four-term matrix implementation.
    for mu in 0..n {
        for nu in 0..n {
            for la in 0..n {
                for ka in 0..n {
                    let eri = 0.25
                        * s[[mu, la]]
                        * s[[ka, nu]]
                        * (gamma[[mu, ka]] + gamma[[mu, nu]] + gamma[[la, ka]] + gamma[[la, nu]]);
                    direct[[mu, nu]] -= 0.5 * p[[la, ka]] * eri;
                }
            }
        }
    }
    let error = maxerr(&f, &direct);
    assert!(error < 1e-13);
    let fq = mfx_fock_matrix_compact(s.view(), q.view(), gamma.view()).unwrap();
    assert!((dot(&p, &fq) - dot(&q, &f)).abs() < 1e-13);
    let h = 1e-5;
    let energy = |d: &Array2<f64>| {
        let f = mfx_fock_matrix_compact(s.view(), d.view(), gamma.view()).unwrap();
        mfx_energy_from_fock(f.view(), d.view()).unwrap()
    };
    assert!(
        ((energy(&(&p + &(&q * h))) - energy(&(&p - &(&q * h)))) / (2. * h) - dot(&q, &f)).abs()
            < 1e-10
    );
    println!(
        "WS_FOUR_INDEX {}",
        serde_json::json!({"fock_error":error,"bilinear_error":(dot(&p,&fq)-dot(&q,&f)).abs()})
    );
}

#[test]
fn ws_kernel_geometry_and_lattice_derivatives_match_finite_differences() {
    let s = skew();
    let b = BasisSet::new_gfn2(&s).unwrap();
    let adj = Array2::from_shape_fn((b.nao, b.nao), |(i, j)| {
        0.2 + 0.01 * ((2 * i + j) as f64).sin()
    });
    let (_, gradient, sigma) = gxtb_mfx_wigner_seitz(&s, &b, Some(adj.view())).unwrap();
    let scalar = |s: &Structure| {
        dot(
            &expand(&gxtb_mfx_wigner_seitz(s, &b, None).unwrap().0, &b),
            &adj,
        )
    };
    let mut worst = 0.0_f64;
    for h in [1e-4, 5e-5] {
        for atom in 0..s.natoms {
            for axis in 0..3 {
                let mut plus = s.clone();
                let mut minus = s.clone();
                plus.positions[atom][axis] += h;
                minus.positions[atom][axis] -= h;
                worst = worst.max(
                    ((scalar(&plus) - scalar(&minus)) / (2. * h) - gradient[[atom, axis]]).abs(),
                );
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                let deform = |sign: f64| {
                    let mut f = Matrix3::identity();
                    f[(a, b)] += sign * h;
                    let mut t = s.clone();
                    for r in &mut t.positions {
                        r.coords = f * r.coords;
                    }
                    t.lattice = Some(Lattice::new(f * s.lattice.as_ref().unwrap().vectors));
                    t
                };
                worst = worst.max(
                    ((scalar(&deform(1.)) - scalar(&deform(-1.))) / (2. * h) - sigma[[a, b]]).abs(),
                );
            }
        }
    }
    assert!(worst < 2e-8, "WS geometry error {worst:e}");
    let mut shifted = s.clone();
    shifted.positions[1].coords += s.lattice.as_ref().unwrap().vectors.column(0);
    assert!((scalar(&shifted) - scalar(&s)).abs() < 1e-12);
    let mut relabeled = s.clone();
    let unimodular = Matrix3::new(1., 2., 0., 0., 1., 1., 0., 0., 1.);
    relabeled.lattice = Some(Lattice::new(
        s.lattice.as_ref().unwrap().vectors * unimodular,
    ));
    assert!((scalar(&relabeled) - scalar(&s)).abs() < 1e-12);
    let mut large = s.clone();
    large.lattice = Some(Lattice::new(Matrix3::identity() * 100.));
    let ws = gxtb_mfx_wigner_seitz(&large, &b, None).unwrap().0;
    large.periodic = PeriodicBoundary::None;
    large.lattice = None;
    assert!(
        maxerr(
            &ws,
            &gxtb_kfock_default_parameter_table(&large, &b)
                .unwrap()
                .density
        ) < 1e-12
    );
    println!(
        "WS_GEOMETRY {}",
        serde_json::json!({"max_error":worst,"atom_translation":true,"unimodular_lattice":true,"finite_limit":true})
    );
}
