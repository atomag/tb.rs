use super::*;
use crate::d3::reference_data as table;
use mctc::io::{Element, Lattice, PeriodicBoundary};
use nalgebra::{Matrix3, Point3};

type H = HyperDual;

fn molecule() -> Structure {
    let z = [6, 8, 1, 1, 1, 1, 7, 1];
    let coords = [
        [0., 0., 0.],
        [2.5, 0.4, 0.3],
        [-1.1, 1.5, 0.3],
        [-0.45, -1.15, 1.47],
        [-0.75, -0.98, -1.57],
        [2.93, 1.19, 1.74],
        [5.33, 2.68, 0.59],
        [5.9, 4.23, 1.29],
    ];
    Structure::new(
        z.map(|v| Element::from_atomic_number(v).unwrap()).to_vec(),
        coords.map(Point3::from).to_vec(),
    )
    .unwrap()
}

fn crystal(copies: usize) -> Structure {
    let mut z = Vec::new();
    let mut xyz = Vec::new();
    for t in 0..copies {
        z.extend([Element::Carbon, Element::Oxygen]);
        xyz.push(Point3::new(5.3 * t as f64 + 0.2, 0.4, 0.5));
        xyz.push(Point3::new(5.3 * t as f64 + 2.4, 1.3, 1.5));
    }
    let cell = Matrix3::from_diagonal(&Vector3::new(5.3 * copies as f64, 8.8, 9.2));
    Structure::new(z, xyz)
        .unwrap()
        .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk)
}

fn norm(v: [H; 3]) -> H {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
fn dot(a: [H; 3], b: [H; 3]) -> H {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

// Independent ordered sums use angle cosines and normalized Gaussian weights.
// The two seeded Cartesian coordinates can belong to different supercell images.
fn reference(s: &Structure, x: usize, y: usize, cut: D3Cutoff) -> f64 {
    let n = s.natoms;
    let z: Vec<_> = s
        .elements
        .iter()
        .map(|e| usize::from(e.atomic_number()))
        .collect();
    let mut images = vec![[0.; 3]];
    if let Some(l) = &s.lattice {
        images.clear();
        let radii = cut.two_body.max(cut.coordination).max(cut.three_body);
        let rep = std::array::from_fn::<_, 3, _>(|a| (radii / l.vectors[(a, a)]).ceil() as i32);
        for a in -rep[0]..=rep[0] {
            for b in -rep[1]..=rep[1] {
                for c in -rep[2]..=rep[2] {
                    images.push((l.vectors * Vector3::new(a as f64, b as f64, c as f64)).into());
                }
            }
        }
    }
    let mut rows = Vec::new();
    let mut weights = Vec::new();
    for i in 0..n {
        let mut row = Vec::new();
        let mut cn = H::constant(0.);
        for j in 0..n {
            for tr in &images {
                let v = std::array::from_fn(|a| H {
                    value: s.positions[j][a] + tr[a] - s.positions[i][a],
                    x: f64::from(3 * j + a == x) - f64::from(3 * i + a == x),
                    y: f64::from(3 * j + a == y) - f64::from(3 * i + a == y),
                    xy: 0.,
                });
                if dot(v, v).value < f64::EPSILON {
                    continue;
                }
                let r = norm(v);
                if r.value <= cut.coordination && dot(v, v).value >= 1e-12 {
                    let rc = table::covalent_radius(z[i]) + table::covalent_radius(z[j]);
                    cn = cn
                        + (H::constant(1.) + ((H::constant(1.) - r.recip() * rc) * 16.).exp())
                            .recip();
                }
                if r.value <= cut.two_body.max(cut.three_body) {
                    row.push((j, v, r));
                }
            }
        }
        let mut w: Vec<_> = (0..table::reference_count(z[i]))
            .map(|a| {
                let delta = cn - H::constant(table::reference_cn(z[i], a));
                (delta * delta * (-4.)).exp()
            })
            .collect();
        let sum = w.iter().fold(H::constant(0.), |v, &w| v + w);
        for value in &mut w {
            *value = *value / sum;
        }
        weights.push(w);
        rows.push(row);
    }
    let c6 = Array2::from_shape_fn((n, n), |(i, j)| {
        let mut c = H::constant(0.);
        for (a, wi) in weights[i].iter().enumerate() {
            for (b, wj) in weights[j].iter().enumerate() {
                c = c + *wi * *wj * table::reference_c6(z[i], z[j], a, b);
            }
        }
        c
    });
    let p = D3Parameters::PBE_BJ;
    let mut energy = H::constant(0.);
    for (i, row) in rows.iter().enumerate() {
        for &(j, v, r) in row {
            if r.value <= cut.two_body {
                let ratio = 3. * table::r4r2(z[i]) * table::r4r2(z[j]);
                let r0 = p.a1 * ratio.sqrt() + p.a2;
                energy = energy
                    - c6[(i, j)]
                        * ((r.powf(6.) + H::constant(r0.powi(6))).recip() * p.s6
                            + (r.powf(8.) + H::constant(r0.powi(8))).recip() * (p.s8 * ratio))
                        * 0.5;
            }
            if r.value > cut.three_body {
                continue;
            }
            for &(k, w, t) in row {
                let u = std::array::from_fn(|a| w[a] - v[a]);
                if t.value > cut.three_body || dot(u, u).value < f64::EPSILON {
                    continue;
                }
                let b = norm(u);
                if b.value > cut.three_body {
                    continue;
                }
                let prod = r * t * b;
                let cosines = dot(v, w) * (-dot(v, u)) * dot(w, u) / (prod * prod);
                let r0 = (4.0_f64 / 3.).powi(3)
                    * table::vdw_radius(z[i], z[j])
                    * table::vdw_radius(z[i], z[k])
                    * table::vdw_radius(z[j], z[k]);
                let damp = (H::constant(1.)
                    + (H::constant(r0) / prod).powf((p.alp + 2.) / 3.) * 6.)
                    .recip();
                energy = energy
                    + (c6[(i, j)] * c6[(i, k)] * c6[(j, k)]).sqrt()
                        * (H::constant(1.) + cosines * 3.)
                        * damp
                        / prod.powf(3.)
                        * (p.s9 / 6.);
            }
        }
    }
    energy.xy
}

fn relative(m: &Array2<Complex<f64>>, r: &Array2<Complex<f64>>) -> f64 {
    m.iter()
        .zip(r)
        .map(|(a, b)| (a - b).norm_sqr())
        .sum::<f64>()
        .sqrt()
        / r.iter().map(|b| b.norm_sqr()).sum::<f64>().sqrt()
}

#[test]
fn exact_curvature() {
    let cut = D3Cutoff::new(7., 8., 7.);
    for (mut s, copies) in [(molecule(), 1), (crystal(1), 3)] {
        if copies > 1 {
            s.positions[1].x += 5.3;
        }
        let h = D3AnalyticalHessian::new(&s, D3Parameters::PBE_BJ, cut).unwrap();
        let n = 3 * s.natoms;
        let mut sup = if copies == 1 {
            s.clone()
        } else {
            crystal(copies)
        };
        if copies > 1 {
            for pos in sup.positions.iter_mut().skip(1).step_by(2) {
                pos.x += 5.3;
            }
        }
        let blocks: Vec<_> = (0..copies)
            .map(|t| Array2::from_shape_fn((n, n), |(i, j)| reference(&sup, i, t * n + j, cut)))
            .collect();
        for idx in 0..=usize::from(copies > 1) {
            let q = idx as f64 / copies as f64;
            let expected = Array2::from_shape_fn((n, n), |(i, j)| {
                blocks
                    .iter()
                    .enumerate()
                    .map(|(t, b)| Complex::from_polar(1., -TAU * q * t as f64) * b[(i, j)])
                    .sum()
            });
            let m = h.force_matrix_at_q([q, 0., 0.]).unwrap();
            let err = relative(&m, &expected);
            eprintln!("atoms={} q={q} relative={err:e}", s.natoms);
            assert!(err < 1e-10);
            if idx == 0 {
                let v = Array2::from_shape_fn((s.natoms, 3), |(i, a)| {
                    (i as f64 + 0.3 * a as f64).cos()
                });
                let hv = h.hessian_vector(&v).unwrap();
                for i in 0..n {
                    let value: f64 = (0..n)
                        .map(|j| expected[(i, j)].re * v[(j / 3, j % 3)])
                        .sum();
                    assert!((hv[(i / 3, i % 3)] - value).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn bloch_folding() {
    let cut = D3Cutoff::new(7., 8., 7.);
    let prim = D3AnalyticalHessian::new(&crystal(1), D3Parameters::PBE_BJ, cut).unwrap();
    let sup = D3AnalyticalHessian::new(&crystal(2), D3Parameters::PBE_BJ, cut)
        .unwrap()
        .hessian()
        .unwrap();
    for (q, sign) in [(0., 1.), (0.5, -1.)] {
        let m = prim.force_matrix_at_q([q, 0., 0.]).unwrap();
        for origin in 0..2 {
            let expected = Array2::from_shape_fn((6, 6), |(i, j)| {
                Complex::new(
                    sup[(2 * origin + i / 3, 2 * origin + j / 3, i % 3, j % 3)]
                        + sign * sup[(2 * origin + i / 3, 2 * (1 - origin) + j / 3, i % 3, j % 3)],
                    0.,
                )
            });
            let err = relative(&m, &expected);
            eprintln!("fold q={q} origin={origin} relative={err:e}");
            assert!(err < 1e-12);
        }
    }
}
