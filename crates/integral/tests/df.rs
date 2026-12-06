//! Density-fitting integrals: 2-center metric `(P|Q)`, 3-center blocks
//! `(ij|P)`, aux Schwarz bounds, and the parallel `Eri3cBuilder`.
//!
//! Oracles used here:
//! - **Closed forms** for concentric `s`-only integrals (every Gaussian-product
//!   prefactor `K = 1` and the Boys factor `F₀(0) = 1`), evaluated directly in
//!   the test — independent of both engines.
//! - **Zero-exponent limit**: the unit `s` dummy is the `α → 0` limit of a
//!   normalized-away `s` shell, so `(ij|P)` must match a 4-center `eri_block`
//!   against an explicit tiny-exponent `s` shell with effective coefficient 1.
//! - **Cross-engine**: OS/HGP and Rys must agree on the same blocks.

use integral::{
    Basis, DensityFitCertificate, Engine, Eri3cBuilder, IntegralError, MetricFactor,
    MetricRegularization, RijStoragePrecision, Shell,
};

const PI: f64 = std::f64::consts::PI;

#[test]
fn screened_image_sum() {
    use integral::engine::md_eri::{HermiteCoulomb, ImageSum};
    let sources: Vec<[f64; 3]> = (0..9)
        .map(|i| [i as f64 * 0.38, 0.12 - i as f64 * 0.07, -0.3])
        .collect();
    let mut batch = ImageSum::default();
    for l in [0, 4, 1, 7] {
        let plan = HermiteCoulomb::new(l);
        for omega in [0., 0.45, 10.] {
            for n in [0, 1, 3, 4, 5, 9] {
                let actual =
                    plan.sum_short_images(0.7, [0.; 3], &sources[..n], 1.3, omega, &mut batch);
                let mut expected = vec![0.; actual.len()];
                let (mut buf, mut scratch, mut boys) = (Vec::new(), Vec::new(), Vec::new());
                for &p in &sources[..n] {
                    plan.short_range_into(
                        0.7,
                        p.map(|x| -x),
                        1.3,
                        omega,
                        &mut buf,
                        &mut scratch,
                        &mut boys,
                    );
                    for (v, c) in expected.iter_mut().zip(&buf) {
                        *v += c;
                    }
                }
                for (&a, b) in actual.iter().zip(expected) {
                    assert!((a - b).abs() < 2e-12 * (1. + b.abs()));
                }
            }
        }
    }
}

#[test]
fn hermite_j_contractions() {
    let main = Basis::new(vec![
        Shell::new_spherical(2, [0.4, -0.7, 0.2], vec![1.8, 0.42], vec![0.7, -0.35]).unwrap(),
        Shell::new(1, [-0.6, 0.2, 0.3], vec![0.8], vec![0.9]).unwrap(),
    ]);
    let aux = Basis::new(vec![
        Shell::new(0, [0.3, 0.2, -0.2], vec![0.7], vec![1.]).unwrap(),
        Shell::new_spherical(2, [-0.1, 0.4, 0.6], vec![1.3, 0.6], vec![0.6, 0.9]).unwrap(),
        Shell::new(2, [0.4, 0.1, -0.2], vec![0.8], vec![0.7]).unwrap(),
    ]);
    let bounds = main.schwarz_pair_bounds();
    let aux_bounds = aux.schwarz_aux_bounds();
    let plan = integral::HermiteJ::new(&main, &aux, &bounds, &aux_bounds, 0.0);
    let mut d_widths: Vec<_> = plan
        .work_counts()
        .iter()
        .filter(|row| row.pair_order == 2 && row.aux_order == 2)
        .map(|row| row.component_products / 10)
        .collect();
    d_widths.sort_unstable();
    assert_eq!(d_widths, [6, 7]);
    // The three coalesced d-d products occupy one pair word per auxiliary primitive.
    for class in plan.work_counts().into_iter().filter(|r| r.pair_order == 4) {
        assert_eq!(class.retained, 3 * class.packet_walks);
        assert_eq!(class.auxiliary_walk_floor, 3);
    }
    let tensor = Eri3cBuilder::with_engine(&main, &aux, Engine::OsHgp).build_packed();
    let naux = aux.nao();
    let density: Vec<_> = (0..tensor.len() / naux)
        .map(|i| (i as f64 + 0.2).sin())
        .collect();
    let coeff: Vec<_> = (0..naux).map(|p| (p as f64 * 0.7).cos()).collect();
    let expected_q: Vec<_> = (0..naux)
        .map(|p| {
            tensor
                .chunks_exact(naux)
                .zip(&density)
                .map(|(row, &d)| row[p] * d)
                .sum::<f64>()
        })
        .collect();
    let expected_j: Vec<_> = tensor
        .chunks_exact(naux)
        .map(|row| row.iter().zip(&coeff).map(|(v, c)| v * c).sum::<f64>())
        .collect();
    for workers in [1, 2] {
        let q = plan.rhs(&density, workers);
        let j = plan.project(&coeff, workers);
        for (actual, expected) in q.iter().chain(&j).zip(expected_q.iter().chain(&expected_j)) {
            assert!((actual - expected).abs() < 2e-12, "{actual} != {expected}");
        }
        let lhs = q.iter().zip(&coeff).map(|(x, y)| x * y).sum::<f64>();
        let rhs = j.iter().zip(&density).map(|(x, y)| x * y).sum::<f64>();
        assert!((lhs - rhs).abs() < 2e-12);
    }
    let scales = [-1.0, 0.0, 0.5];
    let interleave = |v: &[f64]| {
        v.iter()
            .flat_map(|&x| scales.map(|s| s * x))
            .collect::<Vec<_>>()
    };
    for tile in [1, 2, 3] {
        let q = plan.rhs_batch(&interleave(&density), 3, tile, 2);
        let j = plan.project_batch(&interleave(&coeff), 3, tile, 2);
        for (actual, expected) in q
            .iter()
            .zip(interleave(&expected_q))
            .chain(j.iter().zip(interleave(&expected_j)))
        {
            assert!((actual - expected).abs() < 2e-12, "{actual} != {expected}");
        }
    }
}

#[test]
fn point_shell_adjoint() {
    let main = Basis::new(vec![Shell::new(1, [0.; 3], vec![0.8], vec![1.]).unwrap()]);
    let aux = Basis::new(
        [[0.1, 0.2, -0.3], [23., -9., 11.], [23., -9., 11.]]
            .into_iter()
            .enumerate()
            .map(|(i, center)| {
                let order = if i == 2 { 0 } else { 2 };
                Shell::new_spherical(order, center, vec![0.7, 1.1 + i as f64], vec![0.6, -0.3])
                    .unwrap()
            })
            .collect(),
    );
    let plan = integral::HermiteJ::new(
        &main,
        &aux,
        &main.schwarz_pair_bounds(),
        &aux.schwarz_aux_bounds(),
        1e-12,
    );
    let counts = plan.work_counts();
    assert!(counts
        .iter()
        .any(|r| r.point_walks > 0 && r.shell_screened == 0));
    assert!(counts.iter().any(|r| r.retained > 0));
    let tensor = Eri3cBuilder::with_engine(&main, &aux, Engine::OsHgp).build_packed();
    let columns = 2;
    let pairs = tensor.len() / aux.nao();
    let density: Vec<_> = (0..pairs * columns)
        .map(|i| (0.3 * i as f64).cos())
        .collect();
    let coeff: Vec<_> = (0..aux.nao() * columns)
        .map(|i| (0.2 * i as f64).sin())
        .collect();
    let forward = plan.rhs_batch(&density, columns, columns, 2);
    let reverse = plan.project_batch(&coeff, columns, columns, 2);
    for k in 0..columns {
        for q in 0..aux.nao() {
            let exact = (0..pairs)
                .map(|p| tensor[p * aux.nao() + q] * density[p * columns + k])
                .sum::<f64>();
            assert!((forward[q * columns + k] - exact).abs() < 2e-12);
        }
        for p in 0..pairs {
            let exact = (0..aux.nao())
                .map(|q| tensor[p * aux.nao() + q] * coeff[q * columns + k])
                .sum::<f64>();
            assert!((reverse[p * columns + k] - exact).abs() < 2e-12);
        }
    }
}

#[test]
fn point_penetration_boundary() {
    let distance = 32.0_f64.sqrt();
    let orbital = Shell::new(0, [0.; 3], vec![0.5], vec![1.]).unwrap();
    let shell = Shell::new(0, [distance, 0., 0.], vec![1.], vec![1.]).unwrap();
    let point =
        orbital.primitive_coeff(0).powi(2) * shell.primitive_coeff(0) * PI.powi(3) / distance;
    let main = Basis::new(vec![orbital]);
    let aux = Basis::new(vec![shell.clone(), shell]);
    let exact = Eri3cBuilder::with_engine(&main, &aux, Engine::OsHgp).build_packed()[0];
    let tail = point - exact;
    assert!(tail > 1e-10 && tail < 1e-6);
    for (tau, expected_point) in [(0.5 * tail, false), (2. * tail, true)] {
        let plan = integral::HermiteJ::new(
            &main,
            &aux,
            &main.schwarz_pair_bounds(),
            &aux.schwarz_aux_bounds(),
            tau,
        );
        assert_eq!(
            plan.work_counts().iter().any(|row| row.point_walks > 0),
            expected_point
        );
        let expected = if expected_point { point } else { exact };
        for v in plan
            .rhs(&[1.], 1)
            .into_iter()
            .chain(plan.project(&[1., 0.], 1))
        {
            assert!((v - expected).abs() < 2e-13 && (v - exact).abs() < tau);
        }
    }
}

#[test]
fn pair_class_gaps() {
    let main = Basis::new(vec![
        Shell::new(0, [0.; 3], vec![0.8], vec![1.]).unwrap(),
        Shell::new(2, [1., 0., 0.], vec![1.1], vec![1.]).unwrap(),
    ]);
    let aux = Basis::new(vec![Shell::new(0, [0.; 3], vec![1.], vec![1.]).unwrap()]);
    let plan = integral::HermiteJ::new(
        &main,
        &aux,
        &main.schwarz_pair_bounds(),
        &aux.schwarz_aux_bounds(),
        0.,
    );
    let rows = plan.work_counts();
    assert_eq!(
        rows.iter().map(|r| r.pair_order).collect::<Vec<_>>(),
        [0, 2, 4]
    );
    assert!(rows.iter().all(|r| r.packet_walks == 1 && r.retained == 1));
}

#[test]
fn hermite_suffix_bound() {
    let origin = [0.; 3];
    let main = Basis::new(vec![
        Shell::new(0, origin, vec![1., 2.], vec![1., 1e-7]).unwrap()
    ]);
    let aux = Basis::new(
        [1., 0.4, 0.15, 0.02, 0.7, 0.2]
            .into_iter()
            .enumerate()
            .map(|(i, c)| Shell::new(0, [0.2 * i as f64, 0., 0.], vec![1.], vec![c]).unwrap())
            .collect(),
    );
    let mut norms = Vec::new();
    let (bounds, _) = main.ri_pair_bounds_with(|v| norms.push(v)).unwrap();
    let aux_bounds = aux.schwarz_aux_bounds();
    let exact = Eri3cBuilder::with_engine(&main, &aux, Engine::OsHgp).build_packed();
    for tau in [0., 2.1 * norms[1] * aux_bounds[2]] {
        let plan = integral::HermiteJ::with_primitive_bounds(
            &main,
            &aux,
            &bounds,
            &aux_bounds,
            tau,
            &norms,
        );
        let counts = plan.work_counts()[0];
        if tau > 0. {
            assert!(counts.retained < counts.shell_screened && counts.retained > aux.nao() as u64);
        } else {
            assert_eq!(counts.shell_screened, 24);
            assert_eq!(counts.retained, 18);
            assert_eq!(counts.packet_walks, 6);
        }
        let q = plan.rhs(&[1.], 2);
        for (i, (&actual, &reference)) in q.iter().zip(&exact).enumerate() {
            let mut coeff = vec![0.; aux.nao()];
            coeff[i] = 1.;
            let j = plan.project(&coeff, 2)[0];
            assert!((actual - reference).abs() <= tau + 2e-13);
            assert!((j - actual).abs() < 2e-13);
        }
    }
}

#[test]
fn tree_adjoint_parity() {
    // Close centers exercise the shifts inside each cluster. Distant clusters
    // exercise the Gaussian tail bound in a non-axis-aligned direction.
    let center = |i: usize| {
        let d = 8. * (i / 12) as f64;
        [
            0.01 * (i % 12) as f64 + 31. * d,
            0.02 * (i % 3) as f64 - 17. * d,
            0.015 * (i % 5) as f64 + 23. * d,
        ]
    };
    let main = Basis::new(
        (0..24)
            .map(|i| Shell::new(i % 2, center(i), vec![0.9, 1.3], vec![0.8, 0.2]).unwrap())
            .collect(),
    );
    let aux = Basis::new(
        (0..48)
            .map(|i| {
                Shell::new_spherical(
                    i % 3,
                    center(i % 24),
                    vec![0.8, 1.1, 1.4, 1.7],
                    vec![0.6, -0.2, 0.3, 0.1],
                )
                .unwrap()
            })
            .collect(),
    );
    let bounds = main.schwarz_pair_bounds();
    let ab = aux.schwarz_aux_bounds();
    let plan = integral::HermiteJ::new(&main, &aux, &bounds, &ab, 1e-12);
    let exact = integral::HermiteJ::new(&main, &aux, &bounds, &ab, 0.);
    assert!(plan.far_work()[0] > 0);
    assert!(
        plan.far_work()[3] > 0,
        "the cluster test requires a tree shift"
    );
    assert_eq!(exact.far_work(), [0; 4]);
    let d: Vec<_> = (0..main.nao() * (main.nao() + 1) / 2)
        .map(|i| (0.07 * i as f64).cos())
        .collect();
    let c: Vec<_> = (0..aux.nao()).map(|i| (0.19 * i as f64).sin()).collect();
    let q = plan.rhs(&d, 2);
    let j = plan.project(&c, 2);
    let columns = |v: &[f64]| {
        v.iter()
            .flat_map(|&x| [x, -0.5 * x, x * 0.25])
            .collect::<Vec<_>>()
    };
    let packed = Eri3cBuilder::with_engine(&main, &aux, Engine::OsHgp).build_packed();
    let mut reference = vec![0.; c.len()];
    for ((row, &density), &output) in packed.chunks_exact(c.len()).zip(&d).zip(&j) {
        let mut v = 0.;
        for ((r, &integral), &weight) in reference.iter_mut().zip(row).zip(&c) {
            *r += density * integral;
            v += weight * integral;
        }
        assert!((v - output).abs() < 5e-11);
    }
    for (&a, b) in q.iter().zip(reference) {
        assert!((a - b).abs() < 5e-11);
    }
    for (actual, expected) in plan
        .rhs_batch(&columns(&d), 3, 2, 2)
        .into_iter()
        .zip(columns(&q))
        .chain(
            plan.project_batch(&columns(&c), 3, 2, 2)
                .into_iter()
                .zip(columns(&j)),
        )
    {
        assert!((actual - expected).abs() < 5e-11);
    }
    for (a, b) in q
        .iter()
        .zip(exact.rhs(&d, 1))
        .chain(j.iter().zip(exact.project(&c, 1)))
    {
        assert!((a - b).abs() < 5e-11, "{a} != {b}");
    }
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    assert!((dot(&q, &c) - dot(&j, &d)).abs() < 5e-11);
}

#[test]
fn pair_shard_parity() {
    let main = main_basis();
    let aux = aux_basis();
    let builder = Eri3cBuilder::new(&main, &aux);
    let expected = builder.build_packed();
    let npair = main.nao() * (main.nao() + 1) / 2;
    for width in [1, 5, 13] {
        for start in (0..npair).step_by(width) {
            let end = (start + width).min(npair);
            let mut values = vec![f64::NAN; (end - start) * aux.nao()];
            builder.fill_pair_range(start..end, &mut values).unwrap();
            assert_eq!(values, expected[start * aux.nao()..end * aux.nao()]);
        }
    }
    assert!(builder.fill_pair_range(0..npair + 1, &mut []).is_err());
    assert!(builder.fill_pair_range(0..1, &mut []).is_err());
    builder.fill_pair_range(npair..npair, &mut []).unwrap();
}

/// `N(α; 0,0,0) = (2α/π)^{3/4}` — the s-shell normalization constant.
fn s_norm(alpha: f64) -> f64 {
    (2.0 * alpha / PI).powf(0.75)
}

fn close(a: f64, b: f64, tol: f64, what: &str) {
    let denom = b.abs().max(1.0);
    assert!(
        (a - b).abs() / denom < tol,
        "{what}: got {a:.15e}, want {b:.15e} (rel {:.2e})",
        (a - b).abs() / denom
    );
}

fn ao_offsets(basis: &Basis) -> Vec<usize> {
    let mut offsets = vec![0usize];
    for shell in basis.shells() {
        offsets.push(offsets.last().unwrap() + shell.n_func());
    }
    offsets
}

fn shell_of(ao: usize, offsets: &[usize]) -> usize {
    offsets
        .iter()
        .rposition(|&offset| offset <= ao)
        .expect("AO belongs to a shell")
}

fn nontrivial_3c_screening_threshold(main: &Basis, aux: &Basis) -> (Vec<f64>, Vec<f64>, f64) {
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let nsh = main.shells().len();
    let mut lo = f64::INFINITY;
    let mut hi = 0.0_f64;
    for i in 0..nsh {
        for j in 0..=i {
            for &qpp in &qp {
                let bound = q[i * nsh + j] * qpp;
                lo = lo.min(bound);
                hi = hi.max(bound);
            }
        }
    }
    assert!(lo < hi, "degenerate bounds, cannot screen");
    (q, qp, (lo * hi).sqrt())
}

/// Mixed main basis: contracted s, two p's sharing a center, spherical d.
fn main_basis() -> Basis {
    Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.4, 0.5], vec![0.6, 0.5]).unwrap(),
        Shell::new(1, [0.6, -0.3, 0.2], vec![0.9], vec![1.0]).unwrap(),
        Shell::new(1, [0.6, -0.3, 0.2], vec![0.4], vec![1.0]).unwrap(),
        Shell::new_spherical(2, [-0.4, 0.7, -0.1], vec![1.1], vec![1.0]).unwrap(),
    ])
}

/// Mixed aux basis on/near the same centers: s, p, spherical d, contracted s.
fn aux_basis() -> Basis {
    Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![2.1], vec![1.0]).unwrap(),
        Shell::new(1, [0.6, -0.3, 0.2], vec![1.3], vec![1.0]).unwrap(),
        Shell::new_spherical(2, [-0.4, 0.7, -0.1], vec![0.8], vec![1.0]).unwrap(),
        Shell::new(0, [0.3, 0.1, -0.2], vec![1.9, 0.7], vec![0.4, 0.8]).unwrap(),
    ])
}

#[test]
fn cross_metric_matches_dense() {
    use integral::EriKernel;

    let pairs = [
        (
            Shell::new(0, [0.2, -0.3, 0.1], vec![1.3, 0.4], vec![0.6, -0.2]).unwrap(),
            Shell::new_spherical(1, [1.1, 0.5, -0.4], vec![0.8], vec![0.9]).unwrap(),
        ),
        (
            Shell::new(2, [0.2, -0.3, 0.1], vec![1.1], vec![0.7]).unwrap(),
            Shell::new_spherical(3, [1.1, 0.5, -0.4], vec![0.7], vec![1.0]).unwrap(),
        ),
        (
            Shell::new_spherical(4, [0.2, -0.3, 0.1], vec![0.9], vec![1.0]).unwrap(),
            Shell::new_spherical(4, [1.1, 0.5, -0.4], vec![0.6], vec![0.8]).unwrap(),
        ),
    ];
    for (p, q) in pairs {
        let np = p.n_func();
        let nq = q.n_func();
        let left = Basis::new(vec![p.clone()]);
        let right = Basis::new(vec![q.clone()]);
        let dense_basis = Basis::new(vec![p, q]);
        for kernel in [
            EriKernel::Coulomb,
            EriKernel::Erf { omega: 0.4 },
            EriKernel::Erf { omega: 1.1 },
        ] {
            let dense = dense_basis.eri_2c_kernel(kernel);
            // Match the lower-shell orientation used by the dense metric;
            // the periodic caller transposes this q/p block into its p/q rows.
            let cross = right.eri_2c_block_kernel(&left, 0, 0, kernel);
            assert_eq!(cross.len(), np * nq);
            for ip in 0..np {
                for iq in 0..nq {
                    assert_eq!(
                        cross[iq * np + ip].to_bits(),
                        dense[ip * (np + nq) + np + iq].to_bits(),
                        "cross metric differs at ({ip},{iq}) for {kernel:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn rij_near_far_plan_assigns_pairs_deterministically() {
    let separated_main = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
        Shell::new(0, [20.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
    ]);
    let separated_auxiliary = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
        Shell::new(0, [20.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
    ]);
    let builder = separated_main.eri_3c_builder(&separated_auxiliary);
    let first = builder.ri_near_far_plan(2, 1.0e-6, 0.125);
    let second = builder.ri_near_far_plan(2, 1.0e-6, 0.125);

    assert_eq!(first, second);
    assert_eq!(first.main_leaf_centers().len(), 2);
    assert_eq!(first.auxiliary_leaf_centers().len(), 2);
    assert_eq!(first.pair_leaf(0), 0);
    assert_eq!(first.pair_leaf(1), 0);
    assert_eq!(first.pair_leaf(2), 1);
    assert!(first.is_far(0, 1));
    assert!(!first.is_far(0, 0));
    assert!(first.is_far(2, 0));
    assert_eq!(first.far_shell_triples(), 2);
    assert_eq!(first.cached_pair_moment_value_count(), 20);
    let q = separated_main.schwarz_bounds();
    let qp = separated_auxiliary.schwarz_aux_bounds();
    let topology = builder.streaming_topology(&q, &qp, 0.0).unwrap();
    let near_cache = builder
        .build_near_replay_cache(&topology, &first, 1 << 20)
        .unwrap();
    assert!(near_cache.selected_shell_triples() > 0);
    for pair_task in 0..3 {
        for auxiliary_shell in 0..2 {
            assert!(
                !near_cache.contains(pair_task, auxiliary_shell)
                    || !first.is_far(pair_task, auxiliary_shell)
            );
        }
    }
    assert_eq!(first.multipole_remainder_limit(), 0.125);

    let fixed_q = vec![1.0; 4];
    let fixed_qp = vec![1.0, 1.0e-20];
    let fixed_topology = builder
        .streaming_topology(&fixed_q, &fixed_qp, 1.0e-12)
        .unwrap();
    let screened = builder
        .ri_near_far_plan_with_topology(2, 1.0e-6, 0.125, &fixed_topology)
        .unwrap();
    assert_eq!(screened.far_shell_triples(), 1);
    assert!(screened.is_far(2, 0));
    assert!(!screened.is_far(0, 1));

    let partial_auxiliary = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
        Shell::new(0, [20.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
        Shell::new(1, [20.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap(),
    ]);
    let partial_builder = separated_main.eri_3c_builder(&partial_auxiliary);
    let partial_topology = partial_builder
        .streaming_topology(&fixed_q, &[1.0, 1.0, 1.0e-20], 1.0e-12)
        .unwrap();
    let partial = partial_builder
        .ri_near_far_plan_with_topology(2, 1.0e-6, 0.125, &partial_topology)
        .unwrap();
    assert!(!partial.is_far(0, 1));
    assert!(!partial.is_far(0, 2));

    let looser_topology = partial_builder
        .streaming_topology(&fixed_q, &[1.0, 1.0, 1.0e-20], 1.0e-11)
        .unwrap();
    let density = vec![1.0, 0.0, 0.8];
    let error = partial_builder
        .contract_packed_density_near_far_with_topology(
            &partial,
            &looser_topology,
            &density,
            1,
            &fixed_q,
            &[1.0, 1.0, 1.0e-20],
            1.0e-11,
        )
        .unwrap_err();
    assert!(matches!(
        error,
        integral::IntegralError::RijReplayIdentityMismatch {
            what: "RI near-far fixed screening topology"
        }
    ));

    let strict = builder.ri_near_far_plan(2, 1.0e-6, 1.0e-6);
    assert_eq!(strict.far_shell_triples(), 0);

    let compact_main = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
        Shell::new(0, [4.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
    ]);
    let compact_auxiliary = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
        Shell::new(0, [4.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
    ]);
    let compact = compact_main
        .eri_3c_builder(&compact_auxiliary)
        .ri_near_far_plan(2, 1.0e-6, 0.125);
    assert_eq!(compact.far_shell_triples(), 0);
}

#[test]
fn rij_near_far_plan_stores_each_far_pair_moment_once() {
    let main = Basis::new(vec![
        Shell::new_spherical(7, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
        Shell::new_spherical(7, [100.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
    ]);
    let auxiliary = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
        Shell::new(0, [100.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
    ]);
    let plan = main
        .eri_3c_builder(&auxiliary)
        .ri_near_far_plan(3, 1.0e-6, 0.125);
    let one_pair_values = 15 * 15 * 20;

    assert_eq!(plan.far_shell_triples(), 2);
    assert_eq!(plan.far_leaf_pair_count(), 2);
    assert_eq!(plan.far_ao_pair_count(), 2);
    assert_eq!(plan.cached_pair_moment_value_count(), 2 * one_pair_values);
}

#[test]
fn rij_near_far_pass_one_preserves_compact_exact_work() {
    let main = main_basis();
    let auxiliary = aux_basis();
    let builder = main.eri_3c_builder(&auxiliary);
    let plan = builder.ri_near_far_plan(3, 1.0e-6, 0.125);
    assert_eq!(plan.far_shell_triples(), 0);
    let density = pack_density_s2ij(&rij_test_density(main.nao(), true), main.nao(), 1);
    let q = main.schwarz_bounds();
    let qp = auxiliary.schwarz_aux_bounds();
    let (exact, _) = builder
        .contract_packed_density_streaming(&density, 1, &q, &qp, 0.0, 0)
        .unwrap();

    let (near_far, diagnostics) = builder
        .contract_packed_density_near_far(&plan, &density, 1, &q, &qp, 0.0)
        .unwrap();

    assert_eq!(near_far, exact);
    assert_eq!(diagnostics.far_pair_leaf_interactions, 0);
}

#[test]
fn rij_near_far_admission_checks_peak_before_allocating() {
    let main = main_basis();
    let auxiliary = aux_basis();
    let builder = main.eri_3c_builder(&auxiliary);
    let topology = builder
        .streaming_topology(
            &main.schwarz_bounds(),
            &auxiliary.schwarz_aux_bounds(),
            1e-12,
        )
        .unwrap();
    let bound = builder.ri_near_far_plan_memory_bound(3);
    assert!(bound > 0);
    assert!(builder
        .ri_near_far_plan_with_topology_bounded(3, 1e-6, 0.125, &topology, bound - 1)
        .unwrap()
        .is_none());
    let plan = builder
        .ri_near_far_plan_with_topology_bounded(3, 1e-6, 0.125, &topology, bound)
        .unwrap()
        .unwrap();
    assert!(plan.resident_bytes() <= bound);
}

#[test]
fn rij_near_far_pass_one_replaces_separated_recurrence_work() {
    let main = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
        Shell::new(0, [20.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
    ]);
    let auxiliary = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap(),
        Shell::new(0, [20.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap(),
    ]);
    let builder = main.eri_3c_builder(&auxiliary);
    let plan = builder.ri_near_far_plan(3, 1.0e-6, 0.125);
    let density = vec![1.0, 0.0, 0.8];
    let q = main.schwarz_bounds();
    let qp = auxiliary.schwarz_aux_bounds();
    let (exact, _) = builder
        .contract_packed_density_streaming(&density, 1, &q, &qp, 0.0, 0)
        .unwrap();

    let (near_far, diagnostics) = builder
        .contract_packed_density_near_far(&plan, &density, 1, &q, &qp, 0.0)
        .unwrap();

    let maximum_error = exact
        .iter()
        .zip(&near_far)
        .map(|(&left, &right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(maximum_error < 1.0e-10, "maximum error={maximum_error:.3e}");
    assert!(diagnostics.exact_shell_triples < 6);
    assert!(diagnostics.far_pair_leaf_interactions > 0);
}

#[test]
fn rij_near_far_pass_two_preserves_compact_exact_work() {
    let main = main_basis();
    let auxiliary = aux_basis();
    let builder = main.eri_3c_builder(&auxiliary);
    let plan = builder.ri_near_far_plan(3, 1.0e-6, 0.125);
    assert_eq!(plan.far_shell_triples(), 0);
    let coefficients = (0..auxiliary.nao())
        .map(|index| 0.2 + 0.1 * index as f64)
        .collect::<Vec<_>>();
    let q = main.schwarz_bounds();
    let qp = auxiliary.schwarz_aux_bounds();
    let (exact, _) = builder
        .project_coefficients_packed_streaming(&coefficients, 1, &q, &qp, 0.0, 0)
        .unwrap();

    let (near_far, diagnostics) = builder
        .project_coefficients_near_far(&plan, &coefficients, 1, &q, &qp, 0.0)
        .unwrap();

    assert_eq!(near_far, exact);
    assert_eq!(diagnostics.far_pair_leaf_interactions, 0);
}

#[test]
fn rij_near_far_operator_preserves_adjoint_relation() {
    let main = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
        Shell::new(1, [0.0, 0.0, 0.0], vec![0.9], vec![1.0]).unwrap(),
        Shell::new(1, [20.0, 0.0, 0.0], vec![0.7], vec![1.0]).unwrap(),
        Shell::new(0, [20.0, 0.0, 0.0], vec![0.5], vec![1.0]).unwrap(),
    ]);
    let auxiliary = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap(),
        Shell::new(1, [0.0, 0.0, 0.0], vec![0.7], vec![1.0]).unwrap(),
        Shell::new(1, [20.0, 0.0, 0.0], vec![0.6], vec![1.0]).unwrap(),
        Shell::new(0, [20.0, 0.0, 0.0], vec![0.5], vec![1.0]).unwrap(),
    ]);
    let builder = main.eri_3c_builder(&auxiliary);
    let density = (0..main.nao() * (main.nao() + 1) / 2)
        .map(|index| 0.1 + 0.03 * index as f64)
        .collect::<Vec<_>>();
    let coefficients = (0..auxiliary.nao())
        .map(|index| -0.2 + 0.07 * index as f64)
        .collect::<Vec<_>>();
    let q = main.schwarz_bounds();
    let qp = auxiliary.schwarz_aux_bounds();
    let topology = builder.streaming_topology(&q, &qp, 1.0e-12).unwrap();
    let plan = builder
        .ri_near_far_plan_with_topology(3, 1.0e-6, 0.125, &topology)
        .unwrap();
    assert!(plan.far_shell_triples() > 0);

    let (rhs, _) = builder
        .contract_packed_density_near_far_with_topology(
            &plan, &topology, &density, 1, &q, &qp, 1.0e-12,
        )
        .unwrap();
    let (packed_j, _) = builder
        .project_coefficients_near_far_with_topology(
            &plan,
            &topology,
            &coefficients,
            1,
            &q,
            &qp,
            1.0e-12,
        )
        .unwrap();

    let left = rhs
        .iter()
        .zip(&coefficients)
        .map(|(&rho, &coefficient)| rho * coefficient)
        .sum::<f64>();
    let right = density
        .iter()
        .zip(&packed_j)
        .map(|(&density, &j)| density * j)
        .sum::<f64>();
    assert!(
        (left - right).abs() < 1.0e-12,
        "adjoint mismatch: left={left:.16e}, right={right:.16e}"
    );
}

#[test]
fn rij_near_far_mixed_spherical_sets_match_streaming_reference() {
    let main = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
        Shell::new_spherical(2, [0.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap(),
        Shell::new(1, [20.0, 0.0, 0.0], vec![0.7], vec![1.0]).unwrap(),
        Shell::new_spherical(2, [20.0, 0.0, 0.0], vec![1.1], vec![1.0]).unwrap(),
    ]);
    let auxiliary = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![0.9], vec![1.0]).unwrap(),
        Shell::new_spherical(2, [0.0, 0.0, 0.0], vec![0.6], vec![1.0]).unwrap(),
        Shell::new(1, [20.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap(),
        Shell::new_spherical(2, [20.0, 0.0, 0.0], vec![0.7], vec![1.0]).unwrap(),
    ]);
    let builder = main.eri_3c_builder(&auxiliary);
    let plan = builder.ri_near_far_plan(3, 1.0e-6, 0.125);
    assert!(plan.far_ao_pair_count() > plan.main_leaf_centers().len());
    assert!(plan.far_shell_triples() > 0);
    let nset = 2;
    let density = (0..main.nao() * (main.nao() + 1) / 2 * nset)
        .map(|index| -0.2 + 0.013 * index as f64)
        .collect::<Vec<_>>();
    let coefficients = (0..auxiliary.nao() * nset)
        .map(|index| 0.1 - 0.007 * index as f64)
        .collect::<Vec<_>>();
    let q = main.schwarz_bounds();
    let qp = auxiliary.schwarz_aux_bounds();
    let (reference_rhs, _) = builder
        .contract_packed_density_streaming(&density, nset, &q, &qp, 0.0, 0)
        .unwrap();
    let (actual_rhs, _) = builder
        .contract_packed_density_near_far(&plan, &density, nset, &q, &qp, 0.0)
        .unwrap();
    let (reference_j, _) = builder
        .project_coefficients_packed_streaming(&coefficients, nset, &q, &qp, 0.0, 0)
        .unwrap();
    let (actual_j, _) = builder
        .project_coefficients_near_far(&plan, &coefficients, nset, &q, &qp, 0.0)
        .unwrap();

    for (name, actual, reference) in [
        ("RHS", actual_rhs.as_slice(), reference_rhs.as_slice()),
        ("packed J", actual_j.as_slice(), reference_j.as_slice()),
    ] {
        let scale = reference
            .iter()
            .fold(1.0_f64, |maximum, value| maximum.max(value.abs()));
        let maximum_error = actual
            .iter()
            .zip(reference)
            .map(|(&left, &right)| (left - right).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            maximum_error <= 1.0e-6 * scale,
            "mixed spherical {name} mismatch: {maximum_error:.3e}"
        );
    }
}

#[test]
fn rij_near_far_operator_is_worker_invariant() {
    let main = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
        Shell::new(1, [0.0, 0.0, 0.0], vec![0.9], vec![1.0]).unwrap(),
        Shell::new(1, [20.0, 0.0, 0.0], vec![0.7], vec![1.0]).unwrap(),
        Shell::new(0, [20.0, 0.0, 0.0], vec![0.5], vec![1.0]).unwrap(),
        Shell::new(0, [40.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap(),
        Shell::new(1, [40.0, 0.0, 0.0], vec![0.6], vec![1.0]).unwrap(),
    ]);
    let auxiliary = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap(),
        Shell::new(1, [0.0, 0.0, 0.0], vec![0.7], vec![1.0]).unwrap(),
        Shell::new(1, [20.0, 0.0, 0.0], vec![0.6], vec![1.0]).unwrap(),
        Shell::new(0, [20.0, 0.0, 0.0], vec![0.5], vec![1.0]).unwrap(),
        Shell::new(0, [40.0, 0.0, 0.0], vec![0.7], vec![1.0]).unwrap(),
        Shell::new(1, [40.0, 0.0, 0.0], vec![0.5], vec![1.0]).unwrap(),
    ]);
    let builder = main.eri_3c_builder(&auxiliary);
    let plan = builder.ri_near_far_plan(3, 1.0e-6, 0.125);
    assert!(plan.far_ao_pair_count() > plan.main_leaf_centers().len());
    assert!(plan.far_leaf_pair_count() > plan.auxiliary_leaf_centers().len());
    let density = (0..main.nao() * (main.nao() + 1) / 2)
        .map(|index| 0.1 + 0.03 * index as f64)
        .collect::<Vec<_>>();
    let coefficients = (0..auxiliary.nao())
        .map(|index| -0.2 + 0.07 * index as f64)
        .collect::<Vec<_>>();
    let q = main.schwarz_bounds();
    let qp = auxiliary.schwarz_aux_bounds();
    let run = || {
        (
            builder
                .contract_packed_density_near_far(&plan, &density, 1, &q, &qp, 0.0)
                .unwrap(),
            builder
                .project_coefficients_near_far(&plan, &coefficients, 1, &q, &qp, 0.0)
                .unwrap(),
        )
    };
    let serial = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(run);
    let parallel = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap()
        .install(run);

    assert_eq!(serial, parallel);
}

#[test]
fn rij_near_far_incremental_state_matches_full_state() {
    let main = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
        Shell::new(1, [20.0, 0.0, 0.0], vec![0.7], vec![1.0]).unwrap(),
    ]);
    let auxiliary = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap(),
        Shell::new(1, [20.0, 0.0, 0.0], vec![0.6], vec![1.0]).unwrap(),
    ]);
    let builder = main.eri_3c_builder(&auxiliary);
    let plan = builder.ri_near_far_plan(3, 1.0e-6, 0.125);
    let metric = auxiliary
        .factor_coulomb_metric_with_regularization(Default::default())
        .unwrap();
    let q = main.schwarz_bounds();
    let qp = auxiliary.schwarz_aux_bounds();
    let previous_density = (0..main.nao() * (main.nao() + 1) / 2)
        .map(|index| 0.1 + 0.03 * index as f64)
        .collect::<Vec<_>>();
    let delta_density = (0..previous_density.len())
        .map(|index| -0.01 + 0.002 * index as f64)
        .collect::<Vec<_>>();
    let current_density = previous_density
        .iter()
        .zip(&delta_density)
        .map(|(&previous, &delta)| previous + delta)
        .collect::<Vec<_>>();
    let previous = builder
        .density_fitted_coulomb_packed_near_far_state(
            &plan,
            &previous_density,
            1,
            &metric,
            &q,
            &qp,
            0.0,
        )
        .unwrap();

    let incremental = builder
        .density_fitted_coulomb_packed_near_far_incremental_state(
            &plan,
            &previous.rhs,
            &previous.coefficients,
            &previous.packed_j,
            &delta_density,
            1,
            &metric,
            &q,
            &qp,
            0.0,
        )
        .unwrap();
    let full = builder
        .density_fitted_coulomb_packed_near_far_state(
            &plan,
            &current_density,
            1,
            &metric,
            &q,
            &qp,
            0.0,
        )
        .unwrap();

    for (actual, expected) in incremental.rhs.iter().zip(&full.rhs) {
        assert!((actual - expected).abs() < 1.0e-12);
    }
    for (actual, expected) in incremental.coefficients.iter().zip(&full.coefficients) {
        assert!((actual - expected).abs() < 1.0e-11);
    }
    for (actual, expected) in incremental.packed_j.iter().zip(&full.packed_j) {
        assert!((actual - expected).abs() < 1.0e-11);
    }
}

#[test]
fn rij_near_far_replay_caches_only_exact_near_work() {
    let main = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.0], vec![1.0]).unwrap(),
        Shell::new(1, [20.0, 0.0, 0.0], vec![0.7], vec![1.0]).unwrap(),
    ]);
    let auxiliary = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap(),
        Shell::new(1, [20.0, 0.0, 0.0], vec![0.6], vec![1.0]).unwrap(),
    ]);
    let builder = main.eri_3c_builder(&auxiliary);
    let plan = builder.ri_near_far_plan(3, 1.0e-6, 0.125);
    let q = main.schwarz_bounds();
    let qp = auxiliary.schwarz_aux_bounds();
    let topology = builder.streaming_topology(&q, &qp, 0.0).unwrap();
    let metric = auxiliary
        .factor_coulomb_metric_with_regularization(Default::default())
        .unwrap();
    let density = (0..main.nao() * (main.nao() + 1) / 2)
        .map(|index| 0.1 + 0.03 * index as f64)
        .collect::<Vec<_>>();
    let reference = builder
        .density_fitted_coulomb_packed_near_far_state_with_topology(
            &plan, &topology, &density, 1, &metric, &q, &qp, 0.0,
        )
        .unwrap();
    let mut cache = builder
        .build_near_replay_cache(&topology, &plan, 1 << 20)
        .unwrap();
    let cached = builder
        .density_fitted_coulomb_packed_near_far_cached_state_with_topology(
            &plan, &topology, &mut cache, &density, 1, &metric, &q, &qp, 0.0, 0, 4,
        )
        .unwrap();

    assert!(cache.is_near_only());
    assert!(cache.ready_shell_triples() > 0);
    assert!(cached.diagnostics.pass2.cache_hits > 0);
    for pair_task in 0..3 {
        for auxiliary_shell in 0..2 {
            assert!(
                !cache.contains(pair_task, auxiliary_shell)
                    || !plan.is_far(pair_task, auxiliary_shell)
            );
        }
    }
    let scale = reference
        .packed_j
        .iter()
        .fold(1.0_f64, |maximum, value| maximum.max(value.abs()));
    let error = cached
        .packed_j
        .iter()
        .zip(&reference.packed_j)
        .map(|(&actual, &expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    assert!(error <= 1.0e-6 * scale, "near replay error {error:.3e}");
}

/// PySCF's published STO-3G hydrogen orbital basis and Weigend Coulomb-fitting
/// basis, repeated on a short linear H chain.  This is the same real
/// orbital/auxiliary basis pairing selected by `pyscf.df.addons` for
/// `basis='sto-3g'`, rather than a synthetic one-function RI model.
fn hydrogen_chain_sto3g_weigend(natom: usize) -> (Basis, Basis) {
    let mut main = Vec::with_capacity(natom);
    let mut aux = Vec::with_capacity(natom * 5);
    for atom in 0..natom {
        let center = [0.0, 0.0, atom as f64 * 1.4];
        main.push(
            Shell::new(
                0,
                center,
                vec![3.42525091, 0.62391373, 0.16885540],
                vec![0.15432897, 0.53532814, 0.44463454],
            )
            .unwrap(),
        );
        aux.extend([
            Shell::new(
                0,
                center,
                vec![15.6752927, 3.6063578, 1.2080016],
                vec![0.0186886, 0.0631670, 0.1204609],
            )
            .unwrap(),
            Shell::new(0, center, vec![0.4726794], vec![0.0592485]).unwrap(),
            Shell::new(0, center, vec![0.2018100], vec![0.0051272]).unwrap(),
            Shell::new_spherical(1, center, vec![2.0281365, 0.5358730], vec![1.0, 1.0]).unwrap(),
            Shell::new_spherical(2, center, vec![2.2165124], vec![0.0033116]).unwrap(),
        ]);
    }
    (Basis::new(main), Basis::new(aux))
}

#[test]
fn primitive_norm_reuse() {
    // A shared left class reappears after a unique shell. The last shell only shares right classes.
    let basis = Basis::new(
        [(0., 1., 0.5), (0., 2., 1.), (0., 1., -0.7), (3., 1., 0.9)]
            .into_iter()
            .map(|(x, e, c)| Shell::new(0, [x, 0., 0.], vec![e], vec![c]).unwrap())
            .collect(),
    );
    let (bounds, stats) = basis.ri_pair_bounds_with(|_| {}).unwrap();
    assert_eq!(stats.primitive_estimates, 10);
    assert_eq!(stats.four_center_blocks, 7);
    for (bound, exact) in bounds.into_iter().zip(basis.schwarz_pair_bounds()) {
        assert!((bound - exact).abs() < 2e-14 * exact.max(1.));
    }
}

#[test]
fn primitive_triangle_ri_schwarz_bounds_dominate_pyscf_shell_norms() {
    // Source pair: `pyscf/gto/test/test_moleintor.py::test_int2e_sph` and
    // `pyscf/df/test/test_incore.py::test_aux_e2`.
    let main = main_basis();
    let exact = main.schwarz_pair_bounds();
    let (bounded, stats) = main
        .ri_primitive_triangle_schwarz_pair_bounds_with_stats()
        .expect("finite conservative RI pair factors");

    assert_eq!(bounded.len(), exact.len());
    for (pair, (&bound, &reference)) in bounded.iter().zip(&exact).enumerate() {
        assert!(bound.is_finite());
        assert!(
            bound >= reference,
            "pair {pair}: {bound:.15e} < {reference:.15e}"
        );
    }

    let nsh = main.shells().len();
    assert_eq!(stats.refined_pairs, nsh * (nsh + 1) / 2);
    assert!(stats.primitive_estimates >= stats.refined_pairs);
    assert!(stats.four_center_blocks >= 1);
    assert!(
        stats.four_center_blocks <= stats.primitive_estimates,
        "shared primitive classes must not evaluate more blocks than estimates"
    );
}

#[test]
fn primitive_triangle_ri_schwarz_bounds_cover_periodic_image_pairs() {
    // Source pair: `pyscf/pbc/df/test/test_df_jk.py::test_j_kpts`.
    // The image translation follows the shipped periodic shell-copy rule.
    let source = main_basis();
    let translation = [5.25, -1.75, 3.5];
    let translated = Basis::new(
        source
            .shells()
            .iter()
            .enumerate()
            .map(|(index, shell)| {
                let image = if index % 2 == 0 {
                    [0.0; 3]
                } else {
                    translation
                };
                Shell::with_kind(
                    shell.l(),
                    std::array::from_fn(|axis| shell.center()[axis] + image[axis]),
                    shell.exponents().to_vec(),
                    shell.coefficients().to_vec(),
                    shell.kind(),
                )
                .expect("periodic image shell")
            })
            .collect(),
    );
    let exact = translated.schwarz_pair_bounds();
    let bounded = translated
        .ri_primitive_triangle_schwarz_pair_bounds()
        .expect("finite conservative periodic-image RI pair factors");

    for (pair, (&bound, &reference)) in bounded.iter().zip(&exact).enumerate() {
        assert!(
            bound >= reference,
            "image pair {pair}: {bound:.15e} < {reference:.15e}"
        );
    }
}

#[test]
fn primitive_triangle_ri_schwarz_bounds_dominate_diffuse_augmented_shells() {
    // Source pair: `pyscf/df/test/test_incore.py::test_aux_e2` with
    // `pyscf/gto/basis` aug-style diffuse augmentation: each center gains
    // uncontracted diffuse `s` and `p` primitives an even-tempered step below
    // the softest valence exponent, the construction PySCF's `aug-` sets use.
    let (main, _) = hydrogen_chain_sto3g_weigend(3);
    let mut shells = main.shells().to_vec();
    for shell in main.shells() {
        if shell.l() != 0 {
            continue;
        }
        let softest = shell
            .exponents()
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let diffuse = softest / 3.0;
        shells.push(Shell::new(0, shell.center(), vec![diffuse], vec![1.0]).unwrap());
        shells.push(Shell::new_spherical(1, shell.center(), vec![diffuse], vec![1.0]).unwrap());
    }
    let diffuse = Basis::new(shells);

    let exact = diffuse.schwarz_pair_bounds();
    let (bounded, stats) = diffuse
        .ri_primitive_triangle_schwarz_pair_bounds_with_stats()
        .expect("finite conservative diffuse RI pair factors");

    assert_eq!(bounded.len(), exact.len());
    for (pair, (&bound, &reference)) in bounded.iter().zip(&exact).enumerate() {
        assert!(bound.is_finite());
        assert!(
            bound >= reference,
            "diffuse pair {pair}: {bound:.15e} < {reference:.15e}"
        );
    }
    let nsh = diffuse.shells().len();
    assert_eq!(stats.refined_pairs, nsh * (nsh + 1) / 2);
}

#[test]
fn density_fit_certificate_bounds_direct_ao_pair_residuals() {
    let main = main_basis();
    let aux = aux_basis();
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("positive auxiliary metric");
    let (stored, certificate) = main
        .build_rij_with_fit_certificate(&aux, &factor, 7)
        .expect("certified packed RI tensor");
    let streaming_certificate = main
        .certify_rij_fit_streaming(&aux, &factor, 7)
        .expect("streamed RI fit certificate");
    assert_eq!(streaming_certificate, certificate);
    let diagonal = main.eri_pair_diagonal_packed();
    let naux = aux.nao();
    let mut whitened_rows = vec![0.0_f64; diagonal.len() * naux];
    let mut actual_max_absolute = 0.0_f64;
    let mut actual_max_relative = 0.0_f64;
    for (pair, &self_coulomb) in diagonal.iter().enumerate() {
        let mut whitened = (0..naux)
            .map(|auxiliary| stored.value(pair, auxiliary))
            .collect::<Vec<_>>();
        factor
            .forward_solve_batch_in_place(&mut whitened, 1)
            .expect("whitened AO product");
        whitened_rows[pair * naux..(pair + 1) * naux].copy_from_slice(&whitened);
        let projection = whitened.iter().map(|value| value * value).sum::<f64>();
        let residual = (self_coulomb - projection).max(0.0);
        actual_max_absolute = actual_max_absolute.max(residual);
        actual_max_relative =
            actual_max_relative.max(residual / self_coulomb.abs().max(f64::MIN_POSITIVE));
    }
    assert!(
        actual_max_absolute <= certificate.max_absolute_residual_upper_bound(),
        "actual absolute residual {actual_max_absolute:.6e} exceeds certificate {:.6e}",
        certificate.max_absolute_residual_upper_bound()
    );
    assert!(
        actual_max_relative <= certificate.max_relative_residual_upper_bound(),
        "actual relative residual {actual_max_relative:.6e} exceeds certificate {:.6e}",
        certificate.max_relative_residual_upper_bound()
    );

    let residual_bounds = certificate.residual_diagonal_upper_bounds();
    assert_eq!(residual_bounds.len(), diagonal.len());
    let actual_trace = diagonal
        .iter()
        .zip(residual_bounds)
        .enumerate()
        .map(|(pair, (&self_coulomb, &upper))| {
            let whitened = &whitened_rows[pair * naux..(pair + 1) * naux];
            let projection = whitened.iter().map(|value| value * value).sum::<f64>();
            let residual = (self_coulomb - projection).max(0.0);
            assert!(residual <= upper);
            residual
        })
        .sum::<f64>();
    assert!(actual_trace <= certificate.residual_diagonal_sum_upper_bound());

    let packed_density = (0..diagonal.len())
        .map(|pair| (pair as f64 + 1.0).sin() / (pair as f64 + 2.0))
        .collect::<Vec<_>>();
    let nao = main.nao();
    let pairs = (0..nao)
        .flat_map(|row| (0..=row).map(move |column| (row, column)))
        .collect::<Vec<_>>();
    let eri = main.eri();
    let mut actual_j_error = vec![0.0_f64; pairs.len()];
    for (left, &(i, j)) in pairs.iter().enumerate() {
        for (right, &(k, l)) in pairs.iter().enumerate() {
            let exact = eri[((i * nao + j) * nao + k) * nao + l];
            let fitted = whitened_rows[left * naux..(left + 1) * naux]
                .iter()
                .zip(&whitened_rows[right * naux..(right + 1) * naux])
                .map(|(a, b)| a * b)
                .sum::<f64>();
            actual_j_error[left] += (exact - fitted) * packed_density[right];
        }
    }
    let actual_energy_error = 0.5
        * packed_density
            .iter()
            .zip(&actual_j_error)
            .map(|(density, error)| density * error)
            .sum::<f64>()
            .abs();
    let actual_j_max = actual_j_error
        .iter()
        .fold(0.0_f64, |maximum, value| maximum.max(value.abs()));
    assert!(
        actual_energy_error
            <= certificate
                .density_coulomb_energy_psd_estimate(&packed_density)
                .expect("matching packed density")
    );
    assert!(
        actual_j_max
            <= certificate
                .density_coulomb_matrix_max_error_psd_estimate(&packed_density)
                .expect("matching packed density")
    );
}

#[test]
fn bounded_streaming_certificate_with_infinite_threshold_matches_unbounded() {
    let main = main_basis();
    let aux = aux_basis();
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("positive auxiliary metric");
    let unbounded = main
        .certify_rij_fit_streaming(&aux, &factor, 7)
        .expect("streamed RI fit certificate");
    let bounded = main
        .certify_rij_fit_streaming_bounded(&aux, &factor, 7, f64::INFINITY)
        .expect("bounded streamed RI fit certificate")
        .expect("infinite threshold never aborts");
    assert_eq!(
        bounded.max_relative_residual_upper_bound(),
        unbounded.max_relative_residual_upper_bound()
    );
    assert_eq!(bounded.pair_count(), unbounded.pair_count());
    assert_eq!(bounded.auxiliary_count(), unbounded.auxiliary_count());
    assert_eq!(bounded, unbounded);
}

#[test]
fn bounded_streaming_certificate_aborts_on_hopeless_auxiliary() {
    let main = main_basis();
    // A single tight s function cannot fit the p/d products of the mixed main
    // basis; its relative residual bound is near 1.
    let aux = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![50.0], vec![1.0]).unwrap()
    ]);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("positive auxiliary metric");
    let full = main
        .certify_rij_fit_streaming(&aux, &factor, 7)
        .expect("streamed RI fit certificate");
    assert!(
        full.max_relative_residual_upper_bound() > 1.0e-3,
        "test premise: the auxiliary must actually be bad, bound {:.3e}",
        full.max_relative_residual_upper_bound()
    );
    let bounded = main
        .certify_rij_fit_streaming_bounded(&aux, &factor, 7, 1.0e-3)
        .expect("bounded streamed RI fit certificate");
    assert_eq!(bounded, None);
}

#[test]
fn bounded_streaming_certificate_never_aborts_a_passing_auxiliary() {
    let main = main_basis();
    let aux = aux_basis();
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("positive auxiliary metric");
    let unbounded = main
        .certify_rij_fit_streaming(&aux, &factor, 7)
        .expect("streamed RI fit certificate");
    // Any threshold at or above the true final bound must complete the pass:
    // the running maximum never exceeds the final value, so a certificate the
    // full pass would accept is never rejected early.
    let threshold = unbounded.max_relative_residual_upper_bound();
    let bounded = main
        .certify_rij_fit_streaming_bounded(&aux, &factor, 7, threshold)
        .expect("bounded streamed RI fit certificate")
        .expect("threshold at the final bound never aborts");
    assert_eq!(bounded, unbounded);
}

#[test]
fn absolute_residual_bound_is_positive_and_dominated_by_relative_times_diagonal() {
    let main = main_basis();
    let aux = aux_basis();
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("positive auxiliary metric");
    let certificate = main
        .certify_rij_fit_streaming(&aux, &factor, 7)
        .expect("streamed RI fit certificate");
    let max_absolute = certificate.max_absolute_residual_upper_bound();
    let max_diagonal_absolute = certificate.max_diagonal_absolute_residual_upper_bound();
    let max_relative = certificate.max_relative_residual_upper_bound();
    let max_diagonal = main
        .eri_pair_diagonal_packed()
        .iter()
        .fold(0.0_f64, |maximum, &value| maximum.max(value));
    eprintln!(
        "mixed basis certificate: relative {max_relative:.6e}, absolute {max_absolute:.6e} Ha, \
         diagonal absolute {max_diagonal_absolute:.6e} Ha, max diagonal {max_diagonal:.6e} Ha"
    );
    // The diagonal-restricted maximum runs over a subset of the pairs the
    // overall absolute maximum covers.
    assert!(max_diagonal_absolute > 0.0);
    assert!(max_diagonal_absolute <= max_absolute);
    // The finite aux basis cannot fit the mixed main products exactly, so the
    // outward-rounded absolute residual bound is strictly positive.
    assert!(max_absolute > 0.0);
    // For the pair attaining the absolute maximum, `upper = (upper/d) * d`
    // and the published relative bound outward-rounds `upper/d`, so
    // `max_abs <= max_rel * d <= max_rel * max_d`.
    assert!(
        max_absolute <= max_relative * max_diagonal,
        "absolute {max_absolute:.15e} exceeds relative {max_relative:.15e} times \
         max diagonal {max_diagonal:.15e}"
    );
}

#[test]
fn one_pair_absolute_residual_bound_is_relative_times_diagonal() {
    // A single s shell has one AO and one canonical packed pair, so the
    // certificate maxima both describe pair (0,0) and are linked exactly:
    // absolute = relative * (00|00) up to the outward rounding of the
    // published relative ratio.
    let main = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![0.8], vec![1.0]).unwrap()
    ]);
    let aux = Basis::new(vec![
        Shell::new(0, [0.1, 0.0, 0.0], vec![1.5], vec![1.0]).unwrap()
    ]);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("positive auxiliary metric");
    let certificate = main
        .certify_rij_fit_streaming(&aux, &factor, 3)
        .expect("streamed RI fit certificate");
    assert_eq!(certificate.pair_count(), 1);
    let diagonal = main.eri_pair_diagonal_packed();
    assert_eq!(diagonal.len(), 1);
    let max_absolute = certificate.max_absolute_residual_upper_bound();
    let max_relative = certificate.max_relative_residual_upper_bound();
    eprintln!(
        "one-pair certificate: relative {max_relative:.6e}, absolute {max_absolute:.6e} Ha, \
         (00|00) {:.6e} Ha",
        diagonal[0]
    );
    assert!(max_absolute > 0.0);
    // The absolute maximum is the single diagonal residual bound itself, and
    // the one packed pair (0,0) is diagonal, so the diagonal-restricted
    // maximum coincides with it bitwise.
    assert_eq!(
        max_absolute,
        certificate.residual_diagonal_upper_bounds()[0]
    );
    assert_eq!(
        certificate.max_diagonal_absolute_residual_upper_bound(),
        max_absolute
    );
    // relative = next_up(absolute / (00|00)): outward rounding never shrinks
    // the ratio and moves it by at most one ulp.
    assert!(max_relative >= max_absolute / diagonal[0]);
    close(
        max_relative * diagonal[0],
        max_absolute,
        1.0e-12,
        "one-pair absolute vs relative * (00|00)",
    );
}

#[test]
fn streamed_and_stored_certificates_report_identical_absolute_maximum() {
    let main = main_basis();
    let aux = aux_basis();
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("positive auxiliary metric");
    let (_stored, stored_certificate) = main
        .build_rij_with_fit_certificate(&aux, &factor, 7)
        .expect("certified packed RI tensor");
    let streamed_certificate = main
        .certify_rij_fit_streaming(&aux, &factor, 7)
        .expect("streamed RI fit certificate");
    assert!(stored_certificate.max_absolute_residual_upper_bound() > 0.0);
    assert_eq!(
        streamed_certificate.max_absolute_residual_upper_bound(),
        stored_certificate.max_absolute_residual_upper_bound()
    );
    assert!(stored_certificate.max_diagonal_absolute_residual_upper_bound() > 0.0);
    assert_eq!(
        streamed_certificate.max_diagonal_absolute_residual_upper_bound(),
        stored_certificate.max_diagonal_absolute_residual_upper_bound()
    );
    assert_eq!(streamed_certificate, stored_certificate);
}

#[test]
fn diagonal_packed_pair_predicate_matches_brute_force_enumeration() {
    // Canonical packing: packed = row*(row+1)/2 + col with row >= col, the
    // layout `eri_pair_diagonal_packed` writes. Enumerate the first 32 rows
    // (528 packed indices) and compare against row == col.
    let mut packed = 0usize;
    for row in 0..32usize {
        for col in 0..=row {
            assert_eq!(packed, row * (row + 1) / 2 + col);
            assert_eq!(
                DensityFitCertificate::is_diagonal_packed_pair(packed),
                row == col,
                "packed {packed} = ({row},{col})"
            );
            packed += 1;
        }
    }
    assert_eq!(packed, 32 * 33 / 2);
}

#[test]
fn diag_bounded_streaming_certificate_aborts_and_completes_correctly() {
    let main = main_basis();
    let aux = aux_basis();
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("positive auxiliary metric");
    let full = main
        .certify_rij_fit_streaming(&aux, &factor, 7)
        .expect("streamed RI fit certificate");
    let final_diagonal_absolute = full.max_diagonal_absolute_residual_upper_bound();
    assert!(
        final_diagonal_absolute > 0.0,
        "test premise: the fit must have a nonzero diagonal absolute residual bound"
    );
    // Infinite thresholds complete bit-identically to the unbounded pass.
    let completed = main
        .certify_rij_fit_streaming_bounded_diag(&aux, &factor, 7, f64::INFINITY, f64::INFINITY)
        .expect("diag-bounded streamed RI fit certificate")
        .expect("infinite thresholds never abort");
    assert_eq!(completed, full);
    // The running diagonal maximum reaches its final value by the last batch,
    // so any strictly smaller threshold must abort even with the relative
    // threshold disabled.
    let aborted = main
        .certify_rij_fit_streaming_bounded_diag(
            &aux,
            &factor,
            7,
            f64::INFINITY,
            0.5 * final_diagonal_absolute,
        )
        .expect("diag-bounded streamed RI fit certificate");
    assert_eq!(aborted, None);
    // A threshold at the final bound never aborts: the running maximum never
    // exceeds the final value.
    let at_bound = main
        .certify_rij_fit_streaming_bounded_diag(
            &aux,
            &factor,
            7,
            f64::INFINITY,
            final_diagonal_absolute,
        )
        .expect("diag-bounded streamed RI fit certificate")
        .expect("threshold at the final diagonal bound never aborts");
    assert_eq!(at_bound, full);
}

#[test]
fn abs_bounded_streaming_certificate_with_infinite_thresholds_matches_unbounded() {
    let main = main_basis();
    let aux = aux_basis();
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("positive auxiliary metric");
    let unbounded = main
        .certify_rij_fit_streaming(&aux, &factor, 7)
        .expect("streamed RI fit certificate");
    let bounded = main
        .certify_rij_fit_streaming_bounded_abs(&aux, &factor, 7, f64::INFINITY, f64::INFINITY)
        .expect("abs-bounded streamed RI fit certificate")
        .expect("infinite thresholds never abort");
    assert_eq!(bounded, unbounded);
}

#[test]
fn abs_bounded_streaming_certificate_aborts_on_tight_absolute_threshold() {
    let main = main_basis();
    let aux = aux_basis();
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("positive auxiliary metric");
    let full = main
        .certify_rij_fit_streaming(&aux, &factor, 7)
        .expect("streamed RI fit certificate");
    let final_absolute = full.max_absolute_residual_upper_bound();
    assert!(
        final_absolute > 0.0,
        "test premise: the fit must have a nonzero absolute residual bound"
    );
    // The running absolute maximum reaches `final_absolute` by the last
    // batch, so any threshold strictly below it must abort even with the
    // relative threshold disabled.
    let aborted = main
        .certify_rij_fit_streaming_bounded_abs(
            &aux,
            &factor,
            7,
            f64::INFINITY,
            0.5 * final_absolute,
        )
        .expect("abs-bounded streamed RI fit certificate");
    assert_eq!(aborted, None);
    // A threshold at the final bound never aborts: the running maximum never
    // exceeds the final value.
    let completed = main
        .certify_rij_fit_streaming_bounded_abs(&aux, &factor, 7, f64::INFINITY, final_absolute)
        .expect("abs-bounded streamed RI fit certificate")
        .expect("threshold at the final absolute bound never aborts");
    assert_eq!(completed, full);
}

#[test]
fn abs_bounded_streaming_certificate_relative_threshold_matches_relative_only_variant() {
    let main = main_basis();
    // The single-tight-s auxiliary is hopeless in relative terms (see
    // `bounded_streaming_certificate_aborts_on_hopeless_auxiliary`).
    let aux = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![50.0], vec![1.0]).unwrap()
    ]);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("positive auxiliary metric");
    let relative_only = main
        .certify_rij_fit_streaming_bounded(&aux, &factor, 7, 1.0e-3)
        .expect("bounded streamed RI fit certificate");
    let abs_variant = main
        .certify_rij_fit_streaming_bounded_abs(&aux, &factor, 7, 1.0e-3, f64::INFINITY)
        .expect("abs-bounded streamed RI fit certificate");
    assert_eq!(relative_only, None);
    assert_eq!(abs_variant, None);
}

/// PySCF `aosym='s2ij'` density packing: diagonal entries are retained and
/// off-diagonal lower/upper entries are summed.  The set axis is contiguous,
/// matching the RI-J backend's pair-major batch layout.
fn pack_density_s2ij(density: &[f64], nao: usize, nset: usize) -> Vec<f64> {
    let mut packed = vec![0.0; nao * (nao + 1) / 2 * nset];
    for row in 0..nao {
        for col in 0..=row {
            let pair = row * (row + 1) / 2 + col;
            for set in 0..nset {
                let lower = density[(row * nao + col) * nset + set];
                packed[pair * nset + set] = if row == col {
                    lower
                } else {
                    lower + density[(col * nao + row) * nset + set]
                };
            }
        }
    }
    packed
}

/// Existing full-tensor RI-J reference: materialize `[npair,naux]`, apply the
/// two PySCF `get_j` products, and solve the same cached metric factor between
/// them.
fn full_tensor_packed_j(
    builder: &Eri3cBuilder<'_>,
    factor: &MetricFactor,
    packed_density: &[f64],
    nset: usize,
) -> Vec<f64> {
    let tensor = builder.build_packed();
    let naux = factor.naux();
    let npair = tensor.len() / naux;
    let mut rhs = vec![0.0; naux * nset];
    for pair in 0..npair {
        for p in 0..naux {
            let value = tensor[pair * naux + p];
            for set in 0..nset {
                rhs[p * nset + set] += value * packed_density[pair * nset + set];
            }
        }
    }
    let coefficients = factor.solve_batch(&rhs, nset).expect("metric solve");
    let mut packed_j = vec![0.0; npair * nset];
    for pair in 0..npair {
        for p in 0..naux {
            let value = tensor[pair * naux + p];
            for set in 0..nset {
                packed_j[pair * nset + set] += value * coefficients[p * nset + set];
            }
        }
    }
    packed_j
}

fn mixed_g_streaming_bases() -> (Basis, Basis) {
    let main = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.4, 0.5], vec![0.6, 0.5]).unwrap(),
        Shell::new(1, [0.6, -0.3, 0.2], vec![0.9], vec![1.0]).unwrap(),
        Shell::new_spherical(2, [-0.4, 0.7, -0.1], vec![1.1], vec![1.0]).unwrap(),
    ]);
    let aux = Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![2.1], vec![1.0]).unwrap(),
        Shell::new_spherical(1, [0.6, -0.3, 0.2], vec![1.3], vec![1.0]).unwrap(),
        Shell::new_spherical(2, [-0.4, 0.7, -0.1], vec![0.8], vec![1.0]).unwrap(),
        Shell::new_spherical(3, [0.3, 0.1, -0.2], vec![0.7], vec![1.0]).unwrap(),
        Shell::new_spherical(4, [-0.2, -0.5, 0.4], vec![0.6], vec![1.0]).unwrap(),
    ]);
    (main, aux)
}

fn assert_peak_close(got: &[f64], want: &[f64], relative: f64, label: &str) {
    assert_eq!(got.len(), want.len());
    let peak = want.iter().fold(0.0_f64, |m, &value| m.max(value.abs()));
    for (index, (&got, &want)) in got.iter().zip(want).enumerate() {
        assert!(
            (got - want).abs() <= relative * peak.max(f64::MIN_POSITIVE),
            "{label} element {index}: got {got:.16e}, want {want:.16e}, \
             abs error {:.3e}, peak {peak:.3e}",
            (got - want).abs(),
        );
    }
}

// ---------------------------------------------------------------- closed form

#[test]
fn eri_2c_concentric_s_closed_form() {
    // Two single-primitive s aux functions at the origin: every product center
    // coincides, so (P|Q) = N_a N_b · 2π^{5/2} / (a·b·√(a+b)) exactly.
    let (a, b) = (0.9_f64, 1.7_f64);
    let aux = Basis::new(vec![
        Shell::new(0, [0.0; 3], vec![a], vec![1.0]).unwrap(),
        Shell::new(0, [0.0; 3], vec![b], vec![1.0]).unwrap(),
    ]);
    let m = aux.eri_2c();
    let pref = |x: f64, y: f64| 2.0 * PI.powf(2.5) / (x * y * (x + y).sqrt());
    close(m[1], s_norm(a) * s_norm(b) * pref(a, b), 1e-12, "(P|Q)");
    close(m[0], s_norm(a) * s_norm(a) * pref(a, a), 1e-12, "(P|P)");
    close(m[3], s_norm(b) * s_norm(b) * pref(b, b), 1e-12, "(Q|Q)");
    assert_eq!(m[1], m[2], "metric must be exactly symmetric");
}

#[test]
fn eri_3c_concentric_s_closed_form() {
    // (ss|P) with all three s functions at the origin: the bra pair contracts
    // to exponent p = a + b at the origin, so
    // (ss|P) = N_a N_b N_c · 2π^{5/2} / (p·c·√(p+c)).
    let (a, b, c) = (0.8_f64, 1.1_f64, 0.6_f64);
    let main = Basis::new(vec![
        Shell::new(0, [0.0; 3], vec![a], vec![1.0]).unwrap(),
        Shell::new(0, [0.0; 3], vec![b], vec![1.0]).unwrap(),
    ]);
    let aux = Basis::new(vec![Shell::new(0, [0.0; 3], vec![c], vec![1.0]).unwrap()]);
    let block = main.eri_3c_block(&aux, 0, 1, 0);
    assert_eq!(block.len(), 1);
    let p = a + b;
    let want = s_norm(a) * s_norm(b) * s_norm(c) * 2.0 * PI.powf(2.5) / (p * c * (p + c).sqrt());
    close(block[0], want, 1e-12, "(ss|P)");
}

#[test]
fn overlap_3c_with_constant_matches_shipped_overlap_driver() {
    // CP2K source pair: `generic_os_integrals.F::int_overlap_aba_os`, called
    // from `lri_integrals.F`. Setting the fitting function to one reduces the
    // three-center overlap to the shipped two-center overlap driver for the
    // same mixed Cartesian/spherical basis.
    let main = main_basis();
    let constant = Basis::new(vec![Shell::new(0, [0.0; 3], vec![0.0], vec![1.0]).unwrap()]);
    let overlap = main.overlap();
    let offsets = ao_offsets(&main);
    for ish in 0..main.shells().len() {
        for jsh in 0..main.shells().len() {
            let block = main.overlap_3c_block(&constant, ish, jsh, 0);
            let ni = main.shells()[ish].n_func();
            let nj = main.shells()[jsh].n_func();
            assert_eq!(block.len(), ni * nj);
            for i in 0..ni {
                for j in 0..nj {
                    close(
                        block[i * nj + j],
                        overlap[(offsets[ish] + i) * main.nao() + offsets[jsh] + j],
                        2.0e-12,
                        "three-center overlap constant identity",
                    );
                }
            }
        }
    }
}

#[test]
fn overlap_3c_concentric_s_matches_cp2k_closed_form() {
    // CP2K source pair: `generic_os_integrals.F::int_overlap_aba_os`, called
    // from `lri_integrals.F`. For three normalized s primitives at one center,
    // the product is one Gaussian with exponent a+b+c.
    let (a, b, c) = (0.8_f64, 1.1_f64, 0.6_f64);
    let main = Basis::new(vec![
        Shell::new(0, [0.0; 3], vec![a], vec![1.0]).unwrap(),
        Shell::new(0, [0.0; 3], vec![b], vec![1.0]).unwrap(),
    ]);
    let auxiliary = Basis::new(vec![Shell::new(0, [0.0; 3], vec![c], vec![1.0]).unwrap()]);
    let actual = main.overlap_3c_block(&auxiliary, 0, 1, 0)[0];
    let expected = s_norm(a) * s_norm(b) * s_norm(c) * (PI / (a + b + c)).powf(1.5);
    close(actual, expected, 2.0e-12, "three-center overlap");
}

#[test]
fn overlap_3c_spherical_p_auxiliary_is_p_fast_and_translation_stable() {
    // CP2K source pair: `generic_os_integrals.F::int_overlap_aba_os`, called
    // from `lri_integrals.F`. A p-s-p primitive triple gives an independent
    // closed form for all nine output components. It also checks the spherical
    // auxiliary transform, the `[i,j,p]` layout, and invariance under a large
    // rigid translation.
    let exponents = [0.8_f64, 1.1_f64, 0.6_f64];
    let centers = [
        [0.25_f64, -0.5_f64, 0.75_f64],
        [-0.25_f64, 0.0_f64, -0.5_f64],
        [0.5_f64, 0.25_f64, -0.25_f64],
    ];
    let overlap_block = |shift: [f64; 3]| {
        let translated =
            centers.map(|center| std::array::from_fn(|axis| center[axis] + shift[axis]));
        let main = Basis::new(vec![
            Shell::new_spherical(1, translated[0], vec![exponents[0]], vec![1.0]).unwrap(),
            Shell::new(0, translated[1], vec![exponents[1]], vec![1.0]).unwrap(),
        ]);
        let auxiliary = Basis::new(vec![Shell::new_spherical(
            1,
            translated[2],
            vec![exponents[2]],
            vec![1.0],
        )
        .unwrap()]);
        main.overlap_3c_block(&auxiliary, 0, 1, 0)
    };

    let actual = overlap_block([0.0; 3]);
    assert_eq!(actual.len(), 3 * 1 * 3);
    let exponent_sum = exponents.iter().sum::<f64>();
    let separation_exponent = (0..3)
        .map(|axis| {
            exponents[0] * exponents[1] * (centers[0][axis] - centers[1][axis]).powi(2)
                + exponents[0] * exponents[2] * (centers[0][axis] - centers[2][axis]).powi(2)
                + exponents[1] * exponents[2] * (centers[1][axis] - centers[2][axis]).powi(2)
        })
        .sum::<f64>()
        / exponent_sum;
    let product_minus_a: [f64; 3] = std::array::from_fn(|axis| {
        (exponents[1] * (centers[1][axis] - centers[0][axis])
            + exponents[2] * (centers[2][axis] - centers[0][axis]))
            / exponent_sum
    });
    let product_minus_c: [f64; 3] = std::array::from_fn(|axis| {
        (exponents[0] * (centers[0][axis] - centers[2][axis])
            + exponents[1] * (centers[1][axis] - centers[2][axis]))
            / exponent_sum
    });
    let p_norm = |alpha: f64| s_norm(alpha) * (4.0 * alpha).sqrt();
    let common = p_norm(exponents[0])
        * s_norm(exponents[1])
        * p_norm(exponents[2])
        * (PI / exponent_sum).powf(1.5)
        * (-separation_exponent).exp();
    for i in 0..3 {
        for p in 0..3 {
            let expected = common
                * (product_minus_a[i] * product_minus_c[p]
                    + if i == p {
                        1.0 / (2.0 * exponent_sum)
                    } else {
                        0.0
                    });
            close(actual[i * 3 + p], expected, 2.0e-12, "p-s-p overlap");
        }
    }

    let translated = overlap_block([100_000_000.0, -200_000_000.0, 300_000_000.0]);
    for (index, (&shifted, &reference)) in translated.iter().zip(&actual).enumerate() {
        close(
            shifted,
            reference,
            2.0e-12,
            &format!("translated p-s-p overlap element {index}"),
        );
    }
}

// ------------------------------------------------------- zero-exponent limit

/// `(ij|P)` must equal the 4-center `(ij|P,sε)` with an explicit `s` shell of
/// exponent `ε → 0` whose *effective* coefficient is 1 (raw coefficient
/// `1/N(ε)`). With `ε = 1e-12` the truncation error is far below 1e-8.
#[test]
fn eri_3c_matches_tiny_exponent_4c_limit() {
    let main = main_basis();
    let aux = aux_basis();
    let eps = 1e-12;
    for (psh, sp) in aux.shells().iter().enumerate() {
        // 4c basis: the main shells, this aux shell, and the tiny-s dummy.
        let mut shells: Vec<Shell> = main.shells().to_vec();
        let p_idx = shells.len();
        shells.push(sp.clone());
        let tiny_idx = shells.len();
        shells.push(Shell::new(0, sp.center(), vec![eps], vec![1.0 / s_norm(eps)]).unwrap());
        let four = Basis::new(shells);
        for ish in 0..main.shells().len() {
            for jsh in 0..main.shells().len() {
                let got = main.eri_3c_block(&aux, ish, jsh, psh);
                let want = four.eri_block(ish, jsh, p_idx, tiny_idx);
                assert_eq!(got.len(), want.len());
                let peak = want.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
                for (g, w) in got.iter().zip(&want) {
                    assert!(
                        (g - w).abs() <= 1e-8 * peak + 1e-12,
                        "(i{ish} j{jsh} | P{psh}): {g:e} vs tiny-exponent {w:e}"
                    );
                }
            }
        }
    }
}

// --------------------------------------------------------------- cross-engine

#[test]
fn eri_2c_cross_engine_and_symmetry() {
    let aux = aux_basis();
    let os = aux.eri_2c_with(Engine::OsHgp);
    let rys = aux.eri_2c_with(Engine::Rys);
    let auto = aux.eri_2c();
    let n = aux.nao();
    assert_eq!(os.len(), n * n);
    let peak = os.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    for (idx, (a, b)) in os.iter().zip(&rys).enumerate() {
        assert!(
            (a - b).abs() <= 1e-11 * peak.max(1.0),
            "(P|Q) engines disagree at {idx}: {a:e} vs {b:e}"
        );
    }
    for i in 0..n {
        for j in 0..n {
            assert_eq!(auto[i * n + j], auto[j * n + i], "exact symmetry");
        }
        assert!(auto[i * n + i] > 0.0, "(P|P) diagonal must be positive");
    }
}

#[test]
fn eri_3c_cross_engine() {
    let main = main_basis();
    let aux = aux_basis();
    for ish in 0..main.shells().len() {
        for jsh in 0..main.shells().len() {
            for psh in 0..aux.shells().len() {
                let os = main.eri_3c_block_with(Engine::OsHgp, &aux, ish, jsh, psh);
                let rys = main.eri_3c_block_with(Engine::Rys, &aux, ish, jsh, psh);
                let peak = os.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
                for (a, b) in os.iter().zip(&rys) {
                    assert!(
                        (a - b).abs() <= 1e-11 * peak.max(1.0),
                        "(i{ish} j{jsh}|P{psh}) engines disagree: {a:e} vs {b:e}"
                    );
                }
            }
        }
    }
}

// ------------------------------------------------------------ metric quality

/// The metric must be symmetric positive-definite (a plain Cholesky succeeds)
/// — what chemx relies on to form (P|Q)^{-1/2}.
#[test]
fn eri_2c_is_positive_definite() {
    let aux = aux_basis();
    let n = aux.nao();
    let mut m = aux.eri_2c();
    // In-place lower Cholesky; panics on a non-positive pivot.
    for k in 0..n {
        for j in 0..k {
            let l = m[k * n + j];
            for i in k..n {
                m[i * n + k] -= m[i * n + j] * l;
            }
        }
        let d = m[k * n + k];
        assert!(d > 0.0, "non-positive Cholesky pivot {d:e} at {k}");
        let inv = 1.0 / d.sqrt();
        for i in k..n {
            m[i * n + k] *= inv;
        }
    }
}

// ----------------------------------------------------------- DF Coulomb build

#[test]
fn density_fitted_coulomb_is_exact_for_single_s_product_space() {
    let exponent = 0.7;
    let main = Basis::new(vec![Shell::new(
        0,
        [0.0, 0.0, 0.0],
        vec![exponent],
        vec![1.0],
    )
    .unwrap()]);
    let aux = Basis::new(vec![Shell::new(
        0,
        [0.0, 0.0, 0.0],
        vec![2.0 * exponent],
        vec![1.0],
    )
    .unwrap()]);
    let density = vec![1.8];

    let fitted = main
        .density_fitted_coulomb_matrix(&aux, &density)
        .expect("density-fitted Coulomb");
    let direct = main.coulomb_matrix(&density).expect("direct Coulomb");

    assert_eq!(fitted.len(), 1);
    close(fitted[0], direct[0], 1.0e-12, "single-s RI-J");
}

#[test]
fn density_fitted_coulomb_regularizes_duplicate_aux_functions() {
    let exponent = 0.7;
    let main = Basis::new(vec![Shell::new(
        0,
        [0.0, 0.0, 0.0],
        vec![exponent],
        vec![1.0],
    )
    .unwrap()]);
    let aux_shell = Shell::new(0, [0.0, 0.0, 0.0], vec![2.0 * exponent], vec![1.0]).unwrap();
    let aux = Basis::new(vec![aux_shell.clone(), aux_shell]);
    let density = vec![1.8];

    let fitted = main
        .density_fitted_coulomb_matrix(&aux, &density)
        .expect("density-fitted Coulomb with linearly dependent aux functions");
    let direct = main.coulomb_matrix(&density).expect("direct Coulomb");

    assert_eq!(fitted.len(), 1);
    close(
        fitted[0],
        direct[0],
        1.0e-10,
        "regularized duplicate-aux RI-J",
    );
}

#[test]
fn density_fitted_coulomb_rejects_wrong_density_shape() {
    let main = main_basis();
    let aux = aux_basis();
    let expected = main.nao() * main.nao();
    let got = expected + 1;

    let error = main
        .density_fitted_coulomb_matrix(&aux, &vec![0.0; got])
        .expect_err("wrong density shape should fail");

    assert_eq!(
        error,
        integral::IntegralError::GammaLengthMismatch { expected, got }
    );
}

#[test]
fn solve_coulomb_metric_reconstructs_rhs() {
    let aux = aux_basis();
    let naux = aux.nao();
    let rhs = (0..naux)
        .map(|idx| {
            let sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
            sign * 0.01 * (idx as f64 + 1.0)
        })
        .collect::<Vec<_>>();

    let coeff = aux.solve_coulomb_metric(&rhs).expect("metric solve");
    let metric = aux.eri_2c();
    let reconstructed = (0..naux)
        .map(|row| {
            (0..naux)
                .map(|col| metric[row * naux + col] * coeff[col])
                .sum::<f64>()
        })
        .collect::<Vec<_>>();

    for (idx, (got, want)) in reconstructed.iter().zip(&rhs).enumerate() {
        assert!(
            (got - want).abs() <= 1.0e-11 * want.abs().max(1.0),
            "metric solve row {idx}: reconstructed {got:e} want {want:e}"
        );
    }
}

#[test]
fn solve_coulomb_metric_rejects_wrong_rhs_shape() {
    let aux = aux_basis();
    let expected = aux.nao();
    let got = expected + 1;

    let error = aux
        .solve_coulomb_metric(&vec![0.0; got])
        .expect_err("wrong RHS shape should fail");

    assert_eq!(
        error,
        integral::IntegralError::GammaLengthMismatch { expected, got }
    );
}

#[test]
fn solve_coulomb_metric_report_marks_unshifted_well_conditioned_metric() {
    let aux = aux_basis();
    let rhs = (0..aux.nao())
        .map(|idx| 0.01 * (idx as f64 + 1.0))
        .collect::<Vec<_>>();

    let solve = aux
        .solve_coulomb_metric_with_report(&rhs)
        .expect("metric solve report");

    assert!(!solve.regularized);
    assert_eq!(solve.diagonal_shift, 0.0);
    assert_eq!(solve.coefficients.len(), aux.nao());
}

#[test]
fn solve_coulomb_metric_regularization_can_be_disabled() {
    let exponent = 0.7;
    let aux_shell = Shell::new(0, [0.0, 0.0, 0.0], vec![2.0 * exponent], vec![1.0]).unwrap();
    let aux = Basis::new(vec![aux_shell.clone(), aux_shell]);
    let rhs = vec![0.3, 0.3];

    let error = aux
        .solve_coulomb_metric_with_regularization(&rhs, MetricRegularization::none())
        .expect_err("singular metric should fail when regularization is disabled");

    assert!(matches!(
        error,
        integral::IntegralError::MetricNotPositiveDefinite { .. }
    ));
}

#[test]
fn solve_coulomb_metric_regularization_reports_custom_shift() {
    let exponent = 0.7;
    let aux_shell = Shell::new(0, [0.0, 0.0, 0.0], vec![2.0 * exponent], vec![1.0]).unwrap();
    let aux = Basis::new(vec![aux_shell.clone(), aux_shell]);
    let rhs = vec![0.3, 0.3];
    let regularization = MetricRegularization {
        relative: 0.0,
        absolute: 1.0e-8,
    };

    let solve = aux
        .solve_coulomb_metric_with_regularization(&rhs, regularization)
        .expect("regularized metric solve");

    assert!(solve.regularized);
    assert_eq!(solve.diagonal_shift, 1.0e-8);
    assert_eq!(solve.coefficients.len(), 2);
}

#[test]
fn metric_factor_uses_a_solve_oriented_layout_and_solves_batches_in_place() {
    let aux = aux_basis();
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("metric factor");
    let naux = aux.nao();
    assert_eq!(factor.packed_len(), naux * (naux + 1) / 2);
    assert_eq!(
        factor.storage_bytes(),
        naux * naux * std::mem::size_of::<f64>()
    );

    let nset = 3;
    let rhs = (0..naux * nset)
        .map(|index| 0.003 * (index as f64 + 1.0) * if index % 2 == 0 { 1.0 } else { -1.0 })
        .collect::<Vec<_>>();
    let expected = factor.solve_batch(&rhs, nset).expect("allocating solve");
    let mut in_place = rhs;
    factor
        .solve_batch_in_place(&mut in_place, nset)
        .expect("in-place solve");
    assert_eq!(in_place, expected);

    let inverse = factor.inverse_predictor_snapshot();
    assert_eq!(inverse.naux(), naux);
    assert_eq!(
        inverse.resident_bytes(),
        2 * naux * naux * std::mem::size_of::<f32>()
    );
    let rhs = (0..naux)
        .map(|index| 0.017 * (index as f64 + 1.0))
        .collect::<Vec<_>>();
    let expected = factor.solve(&rhs).expect("reference metric solve");
    let actual = inverse.apply(&rhs).expect("predictor inverse application");
    for (actual, expected) in actual.iter().zip(expected) {
        close(*actual, expected, 2.0e-13, "predictor metric inverse");
    }
}

#[test]
fn packed_metric_regularized_retry_regenerates_duplicate_aux_metric() {
    let exponent = 0.7;
    let aux_shell = Shell::new(0, [0.0, 0.0, 0.0], vec![2.0 * exponent], vec![1.0]).unwrap();
    let aux = Basis::new(vec![aux_shell.clone(), aux_shell]);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization {
            relative: 0.0,
            absolute: 1.0e-8,
        })
        .expect("regenerated regularized metric factor");

    assert!(factor.regularized);
    assert_eq!(factor.diagonal_shift, 1.0e-8);
    assert_eq!(factor.packed_len(), 3);
    let rhs = [0.3, 0.3];
    let coefficients = factor.solve(&rhs).expect("regularized metric solve");
    let metric = aux.eri_2c();
    for row in 0..2 {
        let reconstructed = (0..2)
            .map(|column| {
                let shifted = metric[row * 2 + column]
                    + if row == column {
                        factor.diagonal_shift
                    } else {
                        0.0
                    };
                shifted * coefficients[column]
            })
            .sum::<f64>();
        close(reconstructed, rhs[row], 1.0e-10, "regularized packed row");
    }
}

#[test]
fn packed_metric_propagates_absolute_rhs_bounds_through_solve() {
    let aux = aux_basis();
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("packed metric factor");
    let nset = 2;
    let rhs = (0..aux.nao() * nset)
        .map(|index| 0.02 * (index as f64 + 1.0))
        .collect::<Vec<_>>();
    let perturbation = (0..rhs.len())
        .map(|index| 1.0e-9 * (index as f64 + 1.0))
        .collect::<Vec<_>>();
    let baseline = factor.solve_batch(&rhs, nset).expect("baseline solve");
    let perturbed_rhs = rhs
        .iter()
        .zip(&perturbation)
        .map(|(&value, &delta)| {
            value
                + if value.to_bits() & 1 == 0 {
                    delta
                } else {
                    -delta
                }
        })
        .collect::<Vec<_>>();
    let perturbed = factor
        .solve_batch(&perturbed_rhs, nset)
        .expect("perturbed solve");
    let mut propagated = perturbation;
    factor
        .propagate_absolute_bounds_batch_in_place(&mut propagated, nset)
        .expect("propagated absolute bounds");
    for (index, ((actual, baseline), bound)) in
        perturbed.iter().zip(&baseline).zip(&propagated).enumerate()
    {
        assert!(
            (actual - baseline).abs() <= *bound,
            "metric solution error {index} {:.16e} exceeded propagated bound {:.16e}",
            (actual - baseline).abs(),
            bound
        );
    }
}

#[test]
fn density_fitted_coulomb_screened_zero_tau_matches_unscreened() {
    let main = main_basis();
    let aux = aux_basis();
    let nao = main.nao();
    let density = (0..nao * nao)
        .map(|idx| 0.004 * (idx as f64 + 1.0))
        .collect::<Vec<_>>();

    let unscreened = main
        .density_fitted_coulomb_matrix(&aux, &density)
        .expect("unscreened density-fitted Coulomb");
    let (screened, stats) = main
        .density_fitted_coulomb_matrix_screened(&aux, &density, 0.0)
        .expect("screened density-fitted Coulomb");

    assert_eq!(
        stats.shell_triples_total,
        main.eri_3c_builder(&aux).bra_pairs().len() * aux.shells().len()
    );
    assert_eq!(stats.shell_triples_skipped, 0);
    for (idx, (s, u)) in screened.iter().zip(&unscreened).enumerate() {
        assert!(
            (s - u).abs() <= 1.0e-12 * u.abs().max(1.0),
            "zero-tau screened Coulomb differs at {idx}: {s:e} vs {u:e}"
        );
    }
}

#[test]
fn eri_3c_builder_contract_density_matches_dense_tensor_contraction() {
    let main = main_basis();
    let aux = aux_basis();
    let builder = main.eri_3c_builder(&aux);
    let (nao, naux) = (main.nao(), aux.nao());
    let density = (0..nao * nao)
        .map(|idx| {
            let sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
            sign * 0.003 * (idx as f64 + 1.0)
        })
        .collect::<Vec<_>>();
    let dense_3c = builder.build();
    let mut want = vec![0.0; naux];
    for row in 0..nao * nao {
        for p in 0..naux {
            want[p] += density[row] * dense_3c[row * naux + p];
        }
    }

    let got = builder
        .contract_density(&density)
        .expect("streaming density contraction");

    assert_eq!(got.len(), naux);
    let peak = want.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 1.0e-12 * peak.max(1.0),
            "contracted aux RHS {idx}: streaming {g:e} dense {w:e}"
        );
    }
}

#[test]
fn eri_3c_builder_project_coefficients_matches_dense_tensor_projection() {
    let main = main_basis();
    let aux = aux_basis();
    let builder = main.eri_3c_builder(&aux);
    let (nao, naux) = (main.nao(), aux.nao());
    let coefficients = (0..naux)
        .map(|idx| {
            let sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
            sign * 0.02 * (idx as f64 + 1.0)
        })
        .collect::<Vec<_>>();
    let dense_3c = builder.build();
    let mut want = vec![0.0; nao * nao];
    for row in 0..nao * nao {
        for p in 0..naux {
            want[row] += dense_3c[row * naux + p] * coefficients[p];
        }
    }

    let got = builder
        .project_coefficients(&coefficients)
        .expect("streaming coefficient projection");

    assert_eq!(got.len(), nao * nao);
    let peak = want.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 1.0e-12 * peak.max(1.0),
            "projected AO row {idx}: streaming {g:e} dense {w:e}"
        );
    }
}

#[test]
fn eri_3c_builder_streaming_contractions_reject_wrong_shapes() {
    let main = main_basis();
    let aux = aux_basis();
    let builder = main.eri_3c_builder(&aux);

    let density_error = builder
        .contract_density(&vec![0.0; main.nao() * main.nao() + 1])
        .expect_err("wrong density shape should fail");
    assert_eq!(
        density_error,
        integral::IntegralError::GammaLengthMismatch {
            expected: main.nao() * main.nao(),
            got: main.nao() * main.nao() + 1,
        }
    );

    let coeff_error = builder
        .project_coefficients(&vec![0.0; aux.nao() + 1])
        .expect_err("wrong coefficient shape should fail");
    assert_eq!(
        coeff_error,
        integral::IntegralError::GammaLengthMismatch {
            expected: aux.nao(),
            got: aux.nao() + 1,
        }
    );
}

#[test]
fn eri_3c_builder_screened_density_contraction_matches_filtered_dense_tensor() {
    let main = main_basis();
    let aux = aux_basis();
    let builder = main.eri_3c_builder(&aux);
    let (q, qp, tau) = nontrivial_3c_screening_threshold(&main, &aux);
    let (nao, naux) = (main.nao(), aux.nao());
    let density = (0..nao * nao)
        .map(|idx| {
            let sign = if idx % 3 == 0 { -1.0 } else { 1.0 };
            sign * 0.002 * (idx as f64 + 1.0)
        })
        .collect::<Vec<_>>();

    let dense_3c = builder.build();
    let main_offsets = ao_offsets(&main);
    let aux_offsets = ao_offsets(&aux);
    let nsh = main.shells().len();
    let mut want = vec![0.0; naux];
    for row in 0..nao * nao {
        let mu = row / nao;
        let nu = row % nao;
        let ish = shell_of(mu, &main_offsets);
        let jsh = shell_of(nu, &main_offsets);
        let qij = q[ish.max(jsh) * nsh + ish.min(jsh)];
        for p in 0..naux {
            let psh = shell_of(p, &aux_offsets);
            if qij * qp[psh] >= tau {
                want[p] += density[row] * dense_3c[row * naux + p];
            }
        }
    }

    let (got, stats) = builder
        .contract_density_screened(&density, &q, &qp, tau)
        .expect("screened density contraction");

    assert_eq!(got.len(), naux);
    assert!(stats.shell_triples_skipped > 0);
    assert!(stats.shell_triples_skipped < stats.shell_triples_total);
    let peak = want.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 1.0e-12 * peak.max(1.0),
            "screened aux RHS {idx}: streaming {g:e} dense-filtered {w:e}"
        );
    }
}

#[test]
fn eri_3c_builder_screened_projection_matches_filtered_dense_tensor() {
    let main = main_basis();
    let aux = aux_basis();
    let builder = main.eri_3c_builder(&aux);
    let (q, qp, tau) = nontrivial_3c_screening_threshold(&main, &aux);
    let (nao, naux) = (main.nao(), aux.nao());
    let coefficients = (0..naux)
        .map(|idx| {
            let sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
            sign * 0.015 * (idx as f64 + 1.0)
        })
        .collect::<Vec<_>>();

    let dense_3c = builder.build();
    let main_offsets = ao_offsets(&main);
    let aux_offsets = ao_offsets(&aux);
    let nsh = main.shells().len();
    let mut want = vec![0.0; nao * nao];
    for row in 0..nao * nao {
        let mu = row / nao;
        let nu = row % nao;
        let ish = shell_of(mu, &main_offsets);
        let jsh = shell_of(nu, &main_offsets);
        let qij = q[ish.max(jsh) * nsh + ish.min(jsh)];
        for p in 0..naux {
            let psh = shell_of(p, &aux_offsets);
            if qij * qp[psh] >= tau {
                want[row] += dense_3c[row * naux + p] * coefficients[p];
            }
        }
    }

    let (got, stats) = builder
        .project_coefficients_screened(&coefficients, &q, &qp, tau)
        .expect("screened coefficient projection");

    assert_eq!(got.len(), nao * nao);
    assert!(stats.shell_triples_skipped > 0);
    assert!(stats.shell_triples_skipped < stats.shell_triples_total);
    let peak = want.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 1.0e-12 * peak.max(1.0),
            "screened projected AO row {idx}: streaming {g:e} dense-filtered {w:e}"
        );
    }
}

#[test]
fn eri_3c_builder_screened_density_ranges_reduce_to_full_result() {
    let main = main_basis();
    let aux = aux_basis();
    let builder = main.eri_3c_builder(&aux);
    let (q, qp, tau) = nontrivial_3c_screening_threshold(&main, &aux);
    let nao = main.nao();
    let density = (0..nao * nao)
        .map(|idx| 0.001 * (idx as f64 + 1.0))
        .collect::<Vec<_>>();
    let mid = builder.bra_pairs().len() / 2;

    let (full, full_stats) = builder
        .contract_density_screened(&density, &q, &qp, tau)
        .expect("full screened density contraction");
    let (left, left_stats) = builder
        .contract_density_screened_range(&density, &q, &qp, tau, 0..mid)
        .expect("left screened density contraction");
    let (right, right_stats) = builder
        .contract_density_screened_range(&density, &q, &qp, tau, mid..builder.bra_pairs().len())
        .expect("right screened density contraction");

    let reduced = left
        .iter()
        .zip(&right)
        .map(|(l, r)| l + r)
        .collect::<Vec<_>>();
    for (idx, (r, f)) in reduced.iter().zip(&full).enumerate() {
        assert!(
            (r - f).abs() <= 1.0e-12 * f.abs().max(1.0),
            "range-reduced screened RHS differs at {idx}: {r:e} vs {f:e}"
        );
    }
    assert_eq!(
        left_stats.shell_triples_total + right_stats.shell_triples_total,
        full_stats.shell_triples_total
    );
    assert_eq!(
        left_stats.shell_triples_skipped + right_stats.shell_triples_skipped,
        full_stats.shell_triples_skipped
    );
}

#[test]
fn eri_3c_builder_screened_projection_ranges_reduce_to_full_result() {
    let main = main_basis();
    let aux = aux_basis();
    let builder = main.eri_3c_builder(&aux);
    let (q, qp, tau) = nontrivial_3c_screening_threshold(&main, &aux);
    let coefficients = (0..aux.nao())
        .map(|idx| 0.01 * (idx as f64 + 1.0))
        .collect::<Vec<_>>();
    let mid = builder.bra_pairs().len() / 2;

    let (full, full_stats) = builder
        .project_coefficients_screened(&coefficients, &q, &qp, tau)
        .expect("full screened projection");
    let (left, left_stats) = builder
        .project_coefficients_screened_range(&coefficients, &q, &qp, tau, 0..mid)
        .expect("left screened projection");
    let (right, right_stats) = builder
        .project_coefficients_screened_range(
            &coefficients,
            &q,
            &qp,
            tau,
            mid..builder.bra_pairs().len(),
        )
        .expect("right screened projection");

    let reduced = left
        .iter()
        .zip(&right)
        .map(|(l, r)| l + r)
        .collect::<Vec<_>>();
    for (idx, (r, f)) in reduced.iter().zip(&full).enumerate() {
        assert!(
            (r - f).abs() <= 1.0e-12 * f.abs().max(1.0),
            "range-reduced screened projection differs at {idx}: {r:e} vs {f:e}"
        );
    }
    assert_eq!(
        left_stats.shell_triples_total + right_stats.shell_triples_total,
        full_stats.shell_triples_total
    );
    assert_eq!(
        left_stats.shell_triples_skipped + right_stats.shell_triples_skipped,
        full_stats.shell_triples_skipped
    );
}

#[test]
fn eri_3c_builder_screened_contractions_reject_wrong_bounds_shapes() {
    let main = main_basis();
    let aux = aux_basis();
    let builder = main.eri_3c_builder(&aux);
    let (q, qp, tau) = nontrivial_3c_screening_threshold(&main, &aux);
    let density = vec![0.0; main.nao() * main.nao()];
    let coefficients = vec![0.0; aux.nao()];

    let main_bounds_error = builder
        .contract_density_screened(&density, &vec![0.0; q.len() + 1], &qp, tau)
        .expect_err("wrong main Schwarz bounds shape should fail");
    assert_eq!(
        main_bounds_error,
        integral::IntegralError::GammaLengthMismatch {
            expected: q.len(),
            got: q.len() + 1,
        }
    );

    let aux_bounds_error = builder
        .project_coefficients_screened(&coefficients, &q, &vec![0.0; qp.len() + 1], tau)
        .expect_err("wrong aux Schwarz bounds shape should fail");
    assert_eq!(
        aux_bounds_error,
        integral::IntegralError::GammaLengthMismatch {
            expected: qp.len(),
            got: qp.len() + 1,
        }
    );
}

// ---------------------------------------- bounded/zero-cache packed RI-J get_j

fn rij_test_density(nao: usize, symmetric: bool) -> Vec<f64> {
    let mut density = vec![0.0; nao * nao];
    for row in 0..nao {
        for col in 0..nao {
            let value = 0.07 * (1 + row * nao + col) as f64;
            density[row * nao + col] = if symmetric {
                0.5 * (value + 0.07 * (1 + col * nao + row) as f64)
            } else if (row + col) % 2 == 0 {
                value
            } else {
                -0.3 * value
            };
        }
    }
    density
}

#[test]
fn rij_f32_store_is_built_directly_at_half_payload_width() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(3);
    let builder = main.eri_3c_builder(&aux);
    let f32_store = builder.build_packed_stored(RijStoragePrecision::F32);
    let f64_store = builder.build_packed_stored(RijStoragePrecision::F64);

    assert_eq!(f32_store.precision(), RijStoragePrecision::F32);
    assert_eq!(f64_store.precision(), RijStoragePrecision::F64);
    assert_eq!(f32_store.value_count(), f64_store.value_count());
    assert_eq!(f32_store.f32_value_count(), f32_store.value_count());
    assert_eq!(f32_store.f64_value_count(), 0);
    assert_eq!(f64_store.f32_value_count(), 0);
    assert_eq!(f64_store.f64_value_count(), f64_store.value_count());
    assert_eq!(
        f32_store.value_bytes() * 2,
        f64_store.value_bytes(),
        "f32 payload must be written directly without a resident f64 twin"
    );
    let npair = main.nao() * (main.nao() + 1) / 2;
    assert_eq!(
        f32_store.certificate_metadata_bytes(),
        (aux.nao() + npair) * std::mem::size_of::<f64>(),
        "the a-posteriori certificate retains r_P and s_pair, not shell-block maxima",
    );
    assert_eq!(
        f64_store.certificate_metadata_bytes(),
        builder.bra_pairs().len() * aux.shells().len() * std::mem::size_of::<f32>(),
        "f64 retained storage keeps one outward f32 maximum per shell triple",
    );
}

#[test]
fn rij_block_sparse_f32_store_retains_only_screened_shell_blocks_and_traverses_them_directly() {
    // PySCF source/test pair:
    // `pyscf/df/df_jk.py::get_j` and
    // `pyscf/df/test/test_df_jk.py::test_get_j`.
    //
    // The retained representation must preserve the two s2ij contractions
    // while omitting the same density-independent shell triples rejected by
    // PySCF's VHF Schwarz prescreen.
    let (main, aux) = hydrogen_chain_sto3g_weigend(8);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let tau = builder
        .bra_pairs()
        .iter()
        .flat_map(|&(i, j)| {
            let qij = q[i * main.shells().len() + j];
            qp.iter().map(move |&auxiliary| qij * auxiliary)
        })
        .filter(|product| product.is_finite() && *product > 0.0)
        .reduce(f64::min)
        .expect("H8/Weigend has positive Schwarz products");
    let npair = main.nao() * (main.nao() + 1) / 2;
    // A large density keeps PySCF's dynamic pass-one screen from removing any
    // shell triple that survived the static q-product screen. It therefore
    // isolates representation sparsity rather than direct-SCF approximation.
    let density = vec![1.0e6; npair];

    let sparse = builder
        .build_packed_block_sparse_f32(&q, &qp, tau)
        .expect("screened block-sparse f32 RI carrier");
    assert_eq!(
        sparse.resident_bytes(),
        builder
            .block_sparse_f32_resident_bytes(&q, &qp, tau)
            .expect("exact sparse carrier admission estimate"),
        "admission must account for the exact retained sparse representation"
    );
    assert_eq!(sparse.precision(), RijStoragePrecision::BlockSparseF32);
    assert!(
        sparse.f32_value_count() < sparse.value_count(),
        "statically screened values must consume no payload"
    );
    assert!(
        sparse.screened_shell_triple_count() > 0,
        "the published H8/Weigend fixture must exercise sparse topology"
    );
    assert_eq!(
        sparse.block_count() + sparse.screened_shell_triple_count(),
        builder.bra_pairs().len() * aux.shells().len(),
        "every shell triple must be represented once as resident or screened"
    );

    let retained = builder
        .density_fitted_coulomb_packed_stored_state(&sparse, &density, 1, &factor, &q, &qp)
        .expect("direct sparse retained RI-J");
    let streamed = builder
        .density_fitted_coulomb_packed_streaming_state(&density, 1, &factor, &q, &qp, tau, 0)
        .expect("PySCF-shaped exact screened RI-J");

    for (label, actual, reference, bounds) in [
        (
            "rhs",
            retained.rhs.as_slice(),
            streamed.rhs.as_slice(),
            retained.storage_certificate.rhs_error_bound.as_slice(),
        ),
        (
            "coefficients",
            retained.coefficients.as_slice(),
            streamed.coefficients.as_slice(),
            retained
                .storage_certificate
                .coefficient_error_bound
                .as_slice(),
        ),
        (
            "packed J",
            retained.packed_j.as_slice(),
            streamed.packed_j.as_slice(),
            retained.storage_certificate.packed_j_error_bound.as_slice(),
        ),
    ] {
        for (index, ((&actual, &reference), &bound)) in
            actual.iter().zip(reference).zip(bounds).enumerate()
        {
            assert!(
                (actual - reference).abs() <= bound + 2.0e-8,
                "{label} value {index} error {:.9e} exceeded sparse f32 bound {:.9e}",
                (actual - reference).abs(),
                bound
            );
        }
    }

    // The retained f32 certificate is defined against the full current
    // density. Until a separate delta certificate exists, the incremental
    // entry point must deliberately rebuild q/c/J from the retained payload,
    // not recursively add an f32-carrier delta to the previous state.
    let fallback = builder
        .density_fitted_coulomb_packed_stored_incremental_state(
            &sparse,
            &retained.rhs,
            &retained.storage_certificate.rhs_error_bound,
            &retained.coefficients,
            &retained.storage_certificate.coefficient_error_bound,
            &retained.packed_j,
            &retained.storage_certificate.packed_j_error_bound,
            &retained.storage_certificate.packed_j_recurrence_error_bound,
            &vec![0.0; density.len()],
            &density,
            &factor,
            &q,
            &qp,
            tau,
            f64::INFINITY,
            false,
        )
        .expect("block-sparse incremental safety fallback");
    assert!(
        !fallback.diagnostics.pass1.delta_density,
        "block-sparse f32 must advertise its full-current certificate path"
    );
    assert_eq!(fallback.rhs, retained.rhs);
    assert_eq!(fallback.coefficients, retained.coefficients);
    assert_eq!(fallback.packed_j, retained.packed_j);
    assert_eq!(
        fallback.storage_certificate, retained.storage_certificate,
        "same-density fallback must reproduce the full-current certificate"
    );
}

#[test]
fn rij_f32_predictor_snapshot_matches_the_pyscf_pair_major_tensor() {
    // PySCF source/test pair:
    // `pyscf/df/df_jk.py::get_j` consumes the pair-major `aosym='s2ij'`
    // tensor, and `pyscf/df/test/test_df_jk.py` exercises that contraction.
    // The published STO-3G/Weigend basis data above is the cached source-pair
    // fixture. The direct predictor builder must preserve every pair-major
    // value after the one allowed f64-to-f32 storage conversion.
    let (main, aux) = hydrogen_chain_sto3g_weigend(4);
    let builder = main.eri_3c_builder(&aux);
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let exact = builder.build_packed();

    let snapshot = builder
        .build_f32_predictor_snapshot(&q, &qp, 0.0)
        .expect("direct binary32 predictor snapshot");
    for workers in [1, 2, 4] {
        let parallel = builder
            .build_f32_predictor_snapshot_with_workers(&q, &qp, 0.0, workers)
            .expect("bounded parallel binary32 predictor snapshot");
        assert_eq!(
            parallel.payload_words(),
            snapshot.payload_words(),
            "{workers} workers must preserve the exact f32 carrier bytes",
        );
    }

    assert_eq!(snapshot.npair() * snapshot.naux(), exact.len());
    assert_eq!(snapshot.f32_tile_count(), snapshot.tile_count());
    for pair in 0..snapshot.npair() {
        for auxiliary in 0..snapshot.naux() {
            let index = pair * snapshot.naux() + auxiliary;
            assert_eq!(
                snapshot.value(pair, auxiliary),
                f64::from(exact[index] as f32),
                "pair={pair}, auxiliary={auxiliary}",
            );
        }
    }
}

#[test]
fn rij_block_i16_predictor_preserves_an_exact_anchored_pyscf_get_j_contraction() {
    // Same PySCF source/test pair and cached published basis fixture as the
    // direct-f32 test above. The compressed operator is applied only to the
    // post-anchor density change, while the complete current J remains the
    // exact anchor plus `B V^-1 B^T dD`.
    let (main, aux) = hydrogen_chain_sto3g_weigend(4);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let density = pack_density_s2ij(&rij_test_density(main.nao(), true), main.nao(), 1);
    let reference = builder
        .build_f32_predictor_snapshot(&q, &qp, 1.0e-12)
        .expect("binary32 predictor reference");
    let (compressed, fused_anchor_j) = builder
        .build_block_i16_predictor_snapshot_with_anchor(&density, &factor, &q, &qp, 1.0e-12)
        .expect("block-scaled i16 predictor and fused anchor");

    let contract = |snapshot: &integral::RijPredictorSnapshot, packed_density: &[f64]| {
        let mut rhs = vec![0.0; snapshot.naux()];
        for pair in 0..snapshot.npair() {
            for auxiliary in 0..snapshot.naux() {
                rhs[auxiliary] += snapshot.value(pair, auxiliary) * packed_density[pair];
            }
        }
        let coefficients = factor.solve(&rhs).expect("predictor metric solve");
        let mut packed_j = vec![0.0; snapshot.npair()];
        for (pair, value) in packed_j.iter_mut().enumerate() {
            for auxiliary in 0..snapshot.naux() {
                *value += snapshot.value(pair, auxiliary) * coefficients[auxiliary];
            }
        }
        packed_j
    };
    let anchor_j = contract(&reference, &density);
    let fused_anchor_maximum = fused_anchor_j
        .iter()
        .zip(&anchor_j)
        .map(|(&actual, &expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        fused_anchor_maximum <= 2.0e-6,
        "fused exact anchor differs from f32 reference by {fused_anchor_maximum:.3e}"
    );
    let density_delta = density
        .iter()
        .map(|value| value * 1.0e-3)
        .collect::<Vec<_>>();
    let reference_delta_j = contract(&reference, &density_delta);
    let compressed_delta_j = contract(&compressed, &density_delta);
    let reference_j = anchor_j
        .iter()
        .zip(&reference_delta_j)
        .map(|(&anchor, &delta)| anchor + delta)
        .collect::<Vec<_>>();
    let compressed_j = fused_anchor_j
        .iter()
        .zip(&compressed_delta_j)
        .map(|(&anchor, &delta)| anchor + delta)
        .collect::<Vec<_>>();
    let relative_numerator = compressed_j
        .iter()
        .zip(&reference_j)
        .map(|(&actual, &expected)| (actual - expected).powi(2))
        .sum::<f64>()
        .sqrt();
    let relative_denominator = reference_j
        .iter()
        .map(|value| value.powi(2))
        .sum::<f64>()
        .sqrt()
        .max(f64::MIN_POSITIVE);
    let relative = relative_numerator / relative_denominator;
    let maximum = compressed_j
        .iter()
        .zip(&reference_j)
        .map(|(&actual, &expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);

    assert!(
        relative <= 2.0e-7,
        "block-scaled predictor J relative error {relative:.3e}"
    );
    assert!(
        maximum <= 2.0e-6,
        "block-scaled predictor J max error {maximum:.3e}"
    );
    assert!(
        compressed.payload_words().len() * 2
            <= reference.payload_words().len() + compressed.tile_count(),
        "block-scaled i16 payload should contain two values per f32 word"
    );
}

#[test]
fn rij_whitened_block_i16_error_is_not_metric_amplified() {
    // PySCF source pair: `pyscf/df/df_jk.py::get_j`. Factoring
    // V = L L^T rewrites its two contractions as
    // C = B L^-T and J = C C^T D without changing the algorithm.
    let (main, aux) = hydrogen_chain_sto3g_weigend(8);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let npair = main.nao() * (main.nao() + 1) / 2;
    let naux = aux.nao();
    let exact = builder.build_packed();
    let mut auxiliary_major = vec![0.0; exact.len()];
    for pair in 0..npair {
        for auxiliary in 0..naux {
            auxiliary_major[auxiliary * npair + pair] = exact[pair * naux + auxiliary];
        }
    }
    factor
        .forward_solve_batch_in_place(&mut auxiliary_major, npair)
        .expect("whiten every pair row");
    let mut whitened = vec![0.0; exact.len()];
    for pair in 0..npair {
        for auxiliary in 0..naux {
            whitened[pair * naux + auxiliary] = auxiliary_major[auxiliary * npair + pair];
        }
    }
    let density = pack_density_s2ij(&rij_test_density(main.nao(), true), main.nao(), 1);
    let contract = |carrier: &[f64]| {
        let mut auxiliary = vec![0.0; naux];
        for pair in 0..npair {
            for column in 0..naux {
                auxiliary[column] += carrier[pair * naux + column] * density[pair];
            }
        }
        let mut packed_j = vec![0.0; npair];
        for pair in 0..npair {
            for column in 0..naux {
                packed_j[pair] += carrier[pair * naux + column] * auxiliary[column];
            }
        }
        packed_j
    };
    let reference = contract(&whitened);
    let measure = |carrier: &[f64]| {
        let actual = contract(carrier);
        let numerator = actual
            .iter()
            .zip(&reference)
            .map(|(&actual, &expected)| (actual - expected).powi(2))
            .sum::<f64>()
            .sqrt();
        let denominator = reference
            .iter()
            .map(|value| value.powi(2))
            .sum::<f64>()
            .sqrt();
        let maximum = actual
            .iter()
            .zip(&reference)
            .map(|(&actual, &expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        (numerator / denominator, maximum)
    };
    let quantize = |row_block: usize,
                    column_block: usize,
                    residual_row_block: usize,
                    residual_column_block: usize,
                    residual_limit: i32| {
        let mut quantized = whitened.clone();
        for pair_start in (0..npair).step_by(row_block) {
            for auxiliary_start in (0..naux).step_by(column_block) {
                let pair_end = (pair_start + row_block).min(npair);
                let auxiliary_end = (auxiliary_start + column_block).min(naux);
                let mut maximum = 0.0_f64;
                for pair in pair_start..pair_end {
                    for auxiliary in auxiliary_start..auxiliary_end {
                        maximum = maximum.max(whitened[pair * naux + auxiliary].abs());
                    }
                }
                let scale = maximum / 32_767.0;
                for pair in pair_start..pair_end {
                    for auxiliary in auxiliary_start..auxiliary_end {
                        let index = pair * naux + auxiliary;
                        quantized[index] = if scale == 0.0 {
                            0.0
                        } else {
                            (whitened[index] / scale).round().clamp(-32_767.0, 32_767.0) * scale
                        };
                    }
                }
            }
        }
        if residual_limit != 0 {
            for pair_start in (0..npair).step_by(residual_row_block) {
                for auxiliary_start in (0..naux).step_by(residual_column_block) {
                    let pair_end = (pair_start + residual_row_block).min(npair);
                    let auxiliary_end = (auxiliary_start + residual_column_block).min(naux);
                    let mut residual_maximum = 0.0_f64;
                    for pair in pair_start..pair_end {
                        for auxiliary in auxiliary_start..auxiliary_end {
                            let index = pair * naux + auxiliary;
                            residual_maximum =
                                residual_maximum.max((whitened[index] - quantized[index]).abs());
                        }
                    }
                    let residual_scale = residual_maximum / f64::from(residual_limit);
                    if residual_scale == 0.0 {
                        continue;
                    }
                    for pair in pair_start..pair_end {
                        for auxiliary in auxiliary_start..auxiliary_end {
                            let index = pair * naux + auxiliary;
                            let residual = ((whitened[index] - quantized[index]) / residual_scale)
                                .round()
                                .clamp(-f64::from(residual_limit), f64::from(residual_limit));
                            quantized[index] += residual * residual_scale;
                        }
                    }
                }
            }
        }
        quantized
    };

    let mut plain_relative = f64::INFINITY;
    for &(row_block, column_block, residual_row_block, residual_column_block) in &[
        (8, 8, 8, 8),
        (8, 4, 8, 4),
        (4, 8, 4, 8),
        (4, 4, 8, 8),
        (4, 4, 8, 4),
        (4, 4, 4, 8),
        (4, 4, 4, 4),
        (2, 4, 2, 4),
        (2, 2, 2, 2),
        (1, 16, 1, 16),
        (1, 4, 1, 4),
        (1, 2, 1, 2),
    ] {
        for &residual_limit in &[0, 7, 15, 31, 127] {
            let quantized = quantize(
                row_block,
                column_block,
                residual_row_block,
                residual_column_block,
                residual_limit,
            );
            let (relative, maximum) = measure(&quantized);
            eprintln!(
                "whitened {row_block}x{column_block} i16 + \
                 {residual_row_block}x{residual_column_block} limit{residual_limit} \
                 J relative={relative:.9e} max={maximum:.9e}"
            );
            if (row_block, column_block, residual_limit) == (4, 4, 0) {
                plain_relative = relative;
            }
        }
    }
    assert!(plain_relative <= 2.0e-5);
}

#[test]
fn rij_whitened_i16_residual8_snapshot_meets_the_full_pyscf_get_j_gate() {
    // PySCF source/test pair:
    // `pyscf/df/df_jk.py::get_j` and
    // `pyscf/df/test/test_df_jk.py`.  The cached published STO-3G/Weigend H8
    // basis exercises multiple 32x16 carrier tiles.  Whitening is exactly the
    // Cholesky rewrite C = B L^-T, so the device contracts C C^T D and does
    // not apply the metric a second time.
    let (main, aux) = hydrogen_chain_sto3g_weigend(8);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let density = pack_density_s2ij(&rij_test_density(main.nao(), true), main.nao(), 1);
    let (snapshot, fused_anchor_j) = builder
        .build_whitened_i16_residual8_predictor_snapshot_with_anchor(
            &density, &factor, &q, &qp, 0.0,
        )
        .expect("bounded whitened predictor and exact anchor");
    assert!(snapshot.metric_whitened());

    let contract = |carrier: &[f64]| {
        let mut auxiliary = vec![0.0; snapshot.naux()];
        for pair in 0..snapshot.npair() {
            for column in 0..snapshot.naux() {
                auxiliary[column] += carrier[pair * snapshot.naux() + column] * density[pair];
            }
        }
        let mut packed_j = vec![0.0; snapshot.npair()];
        for pair in 0..snapshot.npair() {
            for column in 0..snapshot.naux() {
                packed_j[pair] += carrier[pair * snapshot.naux() + column] * auxiliary[column];
            }
        }
        packed_j
    };
    let decoded = (0..snapshot.npair())
        .flat_map(|pair| {
            (0..snapshot.naux()).map({
                let snapshot = &snapshot;
                move |auxiliary| snapshot.value(pair, auxiliary)
            })
        })
        .collect::<Vec<_>>();
    let actual = contract(&decoded);
    let relative = actual
        .iter()
        .zip(&fused_anchor_j)
        .map(|(&actual, &expected)| (actual - expected).powi(2))
        .sum::<f64>()
        .sqrt()
        / fused_anchor_j
            .iter()
            .map(|value| value.powi(2))
            .sum::<f64>()
            .sqrt();
    let maximum = actual
        .iter()
        .zip(&fused_anchor_j)
        .map(|(&actual, &expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    assert!(relative <= 2.0e-7, "relative error {relative:.9e}");
    assert!(maximum <= 2.0e-6, "maximum error {maximum:.9e}");
    assert!(
        (snapshot.payload_words().len() + snapshot.residual_payload_words().len())
            * std::mem::size_of::<u32>()
            < snapshot.npair() * snapshot.naux() * std::mem::size_of::<f32>(),
        "i16+i8 values must be smaller than the dense f32 value payload"
    );
}

#[test]
fn rij_raw_i16_residual8_is_rejected_by_the_pyscf_metric_solve_max_error_gate() {
    // Same PySCF source pair and cached H8/Weigend fixture as the whitened
    // test. This isolates whether a one-pass raw-B i16+i8 carrier is accurate
    // enough after PySCF's unchanged Coulomb-metric solve.
    let (main, aux) = hydrogen_chain_sto3g_weigend(8);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let npair = main.nao() * (main.nao() + 1) / 2;
    let naux = aux.nao();
    let exact = builder.build_packed();
    let mut quantized = exact.clone();
    for pair in 0..npair {
        for auxiliary_start in (0..naux).step_by(16) {
            let auxiliary_end = (auxiliary_start + 16).min(naux);
            let maximum = exact[pair * naux + auxiliary_start..pair * naux + auxiliary_end]
                .iter()
                .fold(0.0_f64, |maximum, value| maximum.max(value.abs()));
            let scale = maximum / 32_767.0;
            let mut residual_maximum = 0.0_f64;
            for auxiliary in auxiliary_start..auxiliary_end {
                let index = pair * naux + auxiliary;
                quantized[index] = if scale == 0.0 {
                    0.0
                } else {
                    (exact[index] / scale).round().clamp(-32_767.0, 32_767.0) * scale
                };
                residual_maximum = residual_maximum.max((exact[index] - quantized[index]).abs());
            }
            let residual_scale = residual_maximum / 127.0;
            for auxiliary in auxiliary_start..auxiliary_end {
                let index = pair * naux + auxiliary;
                if residual_scale != 0.0 {
                    quantized[index] += ((exact[index] - quantized[index]) / residual_scale)
                        .round()
                        .clamp(-127.0, 127.0)
                        * residual_scale;
                }
            }
        }
    }
    let density = pack_density_s2ij(&rij_test_density(main.nao(), true), main.nao(), 1);
    let contract = |carrier: &[f64]| {
        let mut rhs = vec![0.0; naux];
        for pair in 0..npair {
            for auxiliary in 0..naux {
                rhs[auxiliary] += carrier[pair * naux + auxiliary] * density[pair];
            }
        }
        let coefficients = factor.solve(&rhs).expect("metric solve");
        let mut packed_j = vec![0.0; npair];
        for pair in 0..npair {
            for auxiliary in 0..naux {
                packed_j[pair] += carrier[pair * naux + auxiliary] * coefficients[auxiliary];
            }
        }
        packed_j
    };
    let reference = contract(&exact);
    let actual = contract(&quantized);
    let relative = actual
        .iter()
        .zip(&reference)
        .map(|(&actual, &expected)| (actual - expected).powi(2))
        .sum::<f64>()
        .sqrt()
        / reference
            .iter()
            .map(|value| value.powi(2))
            .sum::<f64>()
            .sqrt();
    let maximum = actual
        .iter()
        .zip(&reference)
        .map(|(&actual, &expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    eprintln!("raw i16+i8 J relative={relative:.9e} max={maximum:.9e}");
    assert!(relative <= 2.0e-7);
    assert!(
        maximum > 2.0e-6,
        "fixture should reject raw i16+i8 before production selection"
    );
}

#[test]
fn rij_f32_storage_certificate_bounds_real_basis_rhs_solve_j_and_energy() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(4);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let nao = main.nao();
    let nset = 2;
    let density = (0..nao * nao * nset)
        .map(|index| {
            let magnitude = 0.01 * (index as f64 + 1.0);
            if index % 3 == 0 {
                -magnitude
            } else {
                magnitude
            }
        })
        .collect::<Vec<_>>();
    let packed_density = pack_density_s2ij(&density, nao, nset);
    let f64_store = builder.build_packed_stored(RijStoragePrecision::F64);
    let f32_store = builder.build_packed_stored(RijStoragePrecision::F32);
    let exact = builder
        .density_fitted_coulomb_packed_stored_state(
            &f64_store,
            &packed_density,
            nset,
            &factor,
            &q,
            &qp,
        )
        .expect("f64 stored RI-J oracle");
    let stored = builder
        .density_fitted_coulomb_packed_stored_state(
            &f32_store,
            &packed_density,
            nset,
            &factor,
            &q,
            &qp,
        )
        .expect("f32 stored RI-J");

    let certificate = &stored.storage_certificate;
    for (label, actual, reference, bounds) in [
        (
            "rhs",
            stored.rhs.as_slice(),
            exact.rhs.as_slice(),
            certificate.rhs_error_bound.as_slice(),
        ),
        (
            "coefficients",
            stored.coefficients.as_slice(),
            exact.coefficients.as_slice(),
            certificate.coefficient_error_bound.as_slice(),
        ),
        (
            "packed J",
            stored.packed_j.as_slice(),
            exact.packed_j.as_slice(),
            certificate.packed_j_error_bound.as_slice(),
        ),
    ] {
        assert_eq!(actual.len(), bounds.len(), "{label} certificate shape");
        for (index, ((&actual, &reference), &bound)) in
            actual.iter().zip(reference).zip(bounds).enumerate()
        {
            assert!(
                (actual - reference).abs() <= bound,
                "{label} storage error {index} {:.16e} exceeded certificate {:.16e}",
                (actual - reference).abs(),
                bound
            );
        }
    }
    for set in 0..nset {
        let actual_error = (0..packed_density.len() / nset)
            .map(|pair| {
                0.5 * packed_density[pair * nset + set]
                    * (stored.packed_j[pair * nset + set] - exact.packed_j[pair * nset + set])
            })
            .sum::<f64>()
            .abs();
        assert!(
            actual_error <= certificate.coulomb_energy_error_bound[set],
            "set {set} Coulomb storage error {actual_error:.16e} exceeded certificate {:.16e}",
            certificate.coulomb_energy_error_bound[set]
        );
    }
}

#[test]
fn rij_f32_refined_compatibility_path_does_not_replay_exact_blocks() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(4);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let nao = main.nao();
    let density = pack_density_s2ij(&rij_test_density(nao, true), nao, 1);
    let f32_store = builder.build_packed_stored(RijStoragePrecision::F32);
    let f64_store = builder.build_packed_stored(RijStoragePrecision::F64);
    let exact = builder
        .density_fitted_coulomb_packed_stored_state(&f64_store, &density, 1, &factor, &q, &qp)
        .expect("f64 retained oracle");
    let retained = builder
        .density_fitted_coulomb_packed_stored_state(&f32_store, &density, 1, &factor, &q, &qp)
        .expect("direct f32 retained result");
    let refined = builder
        .density_fitted_coulomb_packed_stored_refined_state(
            &f32_store, &density, 1, &factor, &q, &qp, 1024,
        )
        .expect("f32 compatibility path");

    for (label, actual, expected) in [
        ("rhs", refined.rhs.as_slice(), retained.rhs.as_slice()),
        (
            "coefficients",
            refined.coefficients.as_slice(),
            retained.coefficients.as_slice(),
        ),
        (
            "packed J",
            refined.packed_j.as_slice(),
            retained.packed_j.as_slice(),
        ),
    ] {
        assert_eq!(actual, expected, "{label} compatibility result");
    }
    assert!(
        refined.storage_certificate.coulomb_energy_error_bound[0] > 0.0,
        "the compatibility result must retain its storage-only certificate"
    );
    assert_ne!(
        refined.packed_j, exact.packed_j,
        "an exact block replay must not replace the retained f32 result"
    );
}

#[test]
fn rij_f32_delta_pass_carries_certificate_and_full_pass2_matches_current_rebuild() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(4);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let store = builder.build_packed_stored(RijStoragePrecision::F32);
    let previous = pack_density_s2ij(&rij_test_density(main.nao(), true), main.nao(), 1);
    let mut delta = vec![0.0; previous.len()];
    delta[0] = -0.007;
    let current = previous
        .iter()
        .zip(&delta)
        .map(|(&value, &change)| value + change)
        .collect::<Vec<_>>();
    let previous_state = builder
        .density_fitted_coulomb_packed_stored_state(&store, &previous, 1, &factor, &q, &qp)
        .expect("previous f32 stored RI-J");
    let delta_state = builder
        .density_fitted_coulomb_packed_stored_delta_state(
            &store,
            &previous_state.rhs,
            &previous_state.storage_certificate.rhs_error_bound,
            &delta,
            &current,
            &factor,
            &q,
            &qp,
            1.0e-12,
        )
        .expect("delta-density pass 1");
    let full_state = builder
        .density_fitted_coulomb_packed_stored_state(&store, &current, 1, &factor, &q, &qp)
        .expect("full-current f32 stored RI-J");

    assert!(delta_state.diagnostics.pass1.delta_density);
    assert!(delta_state.diagnostics.pass1.blocks_skipped > 0);
    assert!(!delta_state.diagnostics.pass2.delta_density);
    assert_eq!(delta_state.diagnostics.pass2.blocks_skipped, 0);
    assert_eq!(
        delta_state.diagnostics.pass2.blocks_evaluated,
        delta_state.diagnostics.pass2.blocks_total()
    );
    assert_peak_close(
        &delta_state.packed_j,
        &full_state.packed_j,
        1.0e-13,
        "delta pass/full-current pass",
    );
    assert_eq!(
        delta_state.storage_certificate.rhs_error_bound,
        full_state.storage_certificate.rhs_error_bound
    );
}

#[test]
fn rij_packed_streaming_screened_matches_full_tensor_for_symmetric_and_nonsymmetric_density() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(3);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let row_bytes = aux.nao() * std::mem::size_of::<f64>();
    let budget = row_bytes * 2 + row_bytes / 2;

    for symmetric in [true, false] {
        // Generated with PySCF 2.13.1
        // `pyscf/df/df_jk.py::get_j(dfobj, dm, hermi=0,
        // direct_scf_tol=1e-15)` for this H3/STO-3G + Weigend fixture, then
        // packed in lower-triangular AO order.  `dm` is exactly
        // `rij_test_density(3, symmetric)`.
        let pyscf_j = if symmetric {
            [
                1.046_260_790_313_951_6,
                0.800_888_236_497_149_7,
                1.409_867_789_265_032_4,
                0.330_048_343_960_530_7,
                0.918_747_254_504_823_8,
                1.369_254_938_365_336_3,
            ]
        } else {
            [
                0.431_429_555_948_171_56,
                0.335_033_324_743_426_34,
                0.601_558_096_556_587_2,
                0.143_157_003_035_158,
                0.410_231_279_861_589_86,
                0.643_868_043_479_090_9,
            ]
        };
        let density = rij_test_density(main.nao(), symmetric);
        let packed_density = pack_density_s2ij(&density, main.nao(), 1);
        let want = full_tensor_packed_j(&builder, &factor, &packed_density, 1);
        let (got, diagnostics) = builder
            .density_fitted_coulomb_packed_streaming(
                &packed_density,
                1,
                &factor,
                &q,
                &qp,
                1.0e-15,
                budget,
            )
            .expect("bounded screened RI-J");

        assert_peak_close(
            &got,
            &want,
            1.0e-11,
            if symmetric {
                "symmetric packed density"
            } else {
                "nonsymmetric packed density"
            },
        );
        // The native 3c/2c kernels already differ from libcint at the low
        // 1e-8 level for this contracted auxiliary basis.  Keep that existing
        // cross-implementation envelope separate from the strict streamed-vs-
        // materialized parity assertion above.
        assert_peak_close(&got, &pyscf_j, 5.0e-8, "PySCF get_j fixture");
        assert_eq!(diagnostics.pass1.byte_budget, budget);
        assert_eq!(diagnostics.pass2.byte_budget, budget);
    }
}

#[test]
fn rij_packed_streaming_matches_full_tensor_across_mixed_shell_pair_batches() {
    let main = main_basis();
    let aux = aux_basis();
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("mixed auxiliary metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let density = rij_test_density(main.nao(), false);
    let packed_density = pack_density_s2ij(&density, main.nao(), 1);
    let want = full_tensor_packed_j(&builder, &factor, &packed_density, 1);
    let row_bytes = aux.nao() * std::mem::size_of::<f64>();

    let (got, diagnostics) = builder
        .density_fitted_coulomb_packed_streaming(
            &packed_density,
            1,
            &factor,
            &q,
            &qp,
            0.0,
            row_bytes * 3,
        )
        .expect("mixed-shell bounded RI-J");

    assert_peak_close(&got, &want, 1.0e-11, "mixed-shell bounded RI-J");
    assert_eq!(diagnostics.pass1.pair_batch_capacity, 3);
    assert_eq!(diagnostics.pass2.pair_batch_capacity, 3);
}

#[test]
fn rij_streamed_contractions_match_materialized_mixed_angular_g_system_at_1e_13() {
    let (main, aux) = mixed_g_streaming_bases();
    let builder = main.eri_3c_builder(&aux);
    let tensor = builder.build_packed();
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let (npair, naux) = (main.nao() * (main.nao() + 1) / 2, aux.nao());
    for nset in [1, 2] {
        let packed_density = (0..npair * nset)
            .map(|index| 0.025 * (index as f64 * 0.17 + 0.31).sin())
            .collect::<Vec<_>>();
        let coefficients = (0..naux * nset)
            .map(|index| 0.04 * (index as f64 * 0.11 + 0.29).cos())
            .collect::<Vec<_>>();

        let mut expected_rhs = vec![0.0; naux * nset];
        for pair in 0..npair {
            for auxiliary in 0..naux {
                let integral = tensor[pair * naux + auxiliary];
                for set in 0..nset {
                    expected_rhs[auxiliary * nset + set] +=
                        integral * packed_density[pair * nset + set];
                }
            }
        }
        let (streamed_rhs, pass1) = builder
            .contract_packed_density_streaming(&packed_density, nset, &q, &qp, 0.0, 0)
            .expect("recurrence-side streamed pass 1");
        assert_peak_close(
            &streamed_rhs,
            &expected_rhs,
            1.0e-13,
            "mixed-angular g pass 1",
        );
        assert_eq!(pass1.pair_batch_capacity, 0);

        let mut expected_j = vec![0.0; npair * nset];
        for pair in 0..npair {
            for auxiliary in 0..naux {
                let integral = tensor[pair * naux + auxiliary];
                for set in 0..nset {
                    expected_j[pair * nset + set] +=
                        integral * coefficients[auxiliary * nset + set];
                }
            }
        }
        let (streamed_j, pass2) = builder
            .project_coefficients_packed_streaming(&coefficients, nset, &q, &qp, 0.0, 0)
            .expect("recurrence-side streamed pass 2");
        assert_peak_close(&streamed_j, &expected_j, 1.0e-13, "mixed-angular g pass 2");
        assert_eq!(pass2.pair_batch_capacity, 0);
    }
}

#[test]
fn rij_packed_streaming_budget_bounds_every_materialized_batch_and_zero_cache_fallback() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(3);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let density = rij_test_density(main.nao(), false);
    let packed_density = pack_density_s2ij(&density, main.nao(), 1);
    let want = full_tensor_packed_j(&builder, &factor, &packed_density, 1);
    let row_bytes = aux.nao() * std::mem::size_of::<f64>();
    let budget = row_bytes * 2 + row_bytes / 2;

    let (bounded, bounded_diagnostics) = builder
        .density_fitted_coulomb_packed_streaming(&packed_density, 1, &factor, &q, &qp, 0.0, budget)
        .expect("two-row bounded RI-J");
    for pass in [bounded_diagnostics.pass1, bounded_diagnostics.pass2] {
        assert_eq!(pass.pair_batch_capacity, budget / row_bytes);
        assert!(pass.max_batch_pairs <= pass.pair_batch_capacity);
        assert_eq!(pass.max_batch_bytes, pass.max_batch_pairs * row_bytes);
        assert!(pass.max_batch_bytes <= budget);
        assert!(pass.batches > 1);
    }
    assert_peak_close(&bounded, &want, 1.0e-11, "bounded RI-J");

    let (zero_cache, zero_cache_diagnostics) = builder
        .density_fitted_coulomb_packed_streaming(
            &packed_density,
            1,
            &factor,
            &q,
            &qp,
            0.0,
            row_bytes - 1,
        )
        .expect("zero-cache RI-J");
    for pass in [zero_cache_diagnostics.pass1, zero_cache_diagnostics.pass2] {
        assert_eq!(pass.pair_batch_capacity, 0);
        assert_eq!(pass.max_batch_pairs, 0);
        assert_eq!(pass.max_batch_bytes, 0);
        assert_eq!(pass.batches, 0);
    }
    assert_peak_close(&zero_cache, &want, 1.0e-11, "zero-cache RI-J");
}

#[test]
fn rij_packed_streaming_screening_responds_to_density_and_coefficient_magnitudes() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(2);
    let builder = main.eri_3c_builder(&aux);
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let npair = main.nao() * (main.nao() + 1) / 2;
    let budget = aux.nao() * std::mem::size_of::<f64>() * 2;
    let tau = 1.0e-12;
    let logical_blocks = builder.bra_pairs().len() * aux.shells().len();

    let (zero_rhs, zero_density_stats) = builder
        .contract_packed_density_streaming(&vec![0.0; npair], 1, &q, &qp, tau, budget)
        .expect("zero-density pass 1");
    assert!(zero_rhs.iter().all(|&value| value == 0.0));
    assert_eq!(zero_density_stats.blocks_evaluated, 0);
    assert!(zero_density_stats.blocks_skipped > 0);
    assert_eq!(zero_density_stats.blocks_total(), logical_blocks);

    let (_, active_density_stats) = builder
        .contract_packed_density_streaming(&vec![1.0; npair], 1, &q, &qp, tau, budget)
        .expect("active-density pass 1");
    assert!(active_density_stats.blocks_evaluated > zero_density_stats.blocks_evaluated);
    assert!(active_density_stats.blocks_skipped < zero_density_stats.blocks_skipped);

    let (zero_j, zero_coefficient_stats) = builder
        .project_coefficients_packed_streaming(&vec![0.0; aux.nao()], 1, &q, &qp, tau, budget)
        .expect("zero-coefficient pass 2");
    assert!(zero_j.iter().all(|&value| value == 0.0));
    assert_eq!(zero_coefficient_stats.blocks_evaluated, 0);
    assert!(zero_coefficient_stats.blocks_skipped > 0);
    assert_eq!(zero_coefficient_stats.blocks_total(), logical_blocks);

    let (_, active_coefficient_stats) = builder
        .project_coefficients_packed_streaming(&vec![1.0; aux.nao()], 1, &q, &qp, tau, budget)
        .expect("active-coefficient pass 2");
    assert!(active_coefficient_stats.blocks_evaluated > zero_coefficient_stats.blocks_evaluated);
    assert!(active_coefficient_stats.blocks_skipped < zero_coefficient_stats.blocks_skipped);
}

#[test]
fn rij_zero_cache_streaming_partitions_shell_pairs_and_reduces_once_per_pass() {
    // PySCF source/test pair:
    // `pyscf/df/df_jk.py::get_j` and
    // `pyscf/df/test/test_df_jk.py::test_get_j`.
    let (main, aux) = hydrogen_chain_sto3g_weigend(8);
    let builder = main.eri_3c_builder(&aux);
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let tau = 1.0e-12;
    let npair = main.nao() * (main.nao() + 1) / 2;
    let density = (0..npair)
        .map(|pair| (pair as f64 + 1.0) / npair as f64)
        .collect::<Vec<_>>();
    let coefficients = (0..aux.nao())
        .map(|auxiliary| (auxiliary as f64 + 0.5) / aux.nao() as f64)
        .collect::<Vec<_>>();
    let topology = builder
        .streaming_topology(&q, &qp, tau)
        .expect("retained static shell-triple topology");

    let (serial_rhs, serial_pass1) = builder
        .contract_packed_density_streaming(&density, 1, &q, &qp, tau, 0)
        .expect("serial zero-cache pass 1");
    let (parallel_rhs, parallel_pass1) = builder
        .contract_packed_density_streaming_with_workers(&topology, &density, 1, &q, &qp, tau, 0, 4)
        .expect("partitioned zero-cache pass 1");
    assert_peak_close(&parallel_rhs, &serial_rhs, 2.0e-13, "parallel pass 1");
    assert!(parallel_pass1.worker_count > 1);
    assert_eq!(parallel_pass1.blocks_total(), serial_pass1.blocks_total());
    assert_eq!(
        parallel_pass1.blocks_total(),
        builder.bra_pairs().len() * aux.shells().len()
    );

    let (serial_j, serial_pass2) = builder
        .project_coefficients_packed_streaming(&coefficients, 1, &q, &qp, tau, 0)
        .expect("serial zero-cache pass 2");
    let (parallel_j, parallel_pass2) = builder
        .project_coefficients_packed_streaming_with_workers(
            &topology,
            &coefficients,
            1,
            &q,
            &qp,
            tau,
            0,
            4,
        )
        .expect("partitioned zero-cache pass 2");
    assert_peak_close(&parallel_j, &serial_j, 2.0e-13, "parallel pass 2");
    assert!(parallel_pass2.worker_count > 1);
    assert_eq!(parallel_pass2.blocks_total(), serial_pass2.blocks_total());
}

#[test]
fn rij_streaming_topology_preselects_shark_primitive_pairs() {
    // PySCF source/test pair:
    // `pyscf/df/df_jk.py::get_j` and
    // `pyscf/df/test/test_df_jk.py::test_get_j`.
    //
    // ORCA source:
    // Neese, J. Comput. Chem. 44, 381 (2023), section 3.2. SHARK retains
    // primitive E matrices at `Tcut <= 0.01 * Tint` before recurrence work.
    let (main, aux) = hydrogen_chain_sto3g_weigend(8);
    let builder = main.eri_3c_builder(&aux);
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let exact_topology = builder
        .streaming_topology(&q, &qp, 0.0)
        .expect("unscreened PySCF topology");
    let screened_topology = builder
        .streaming_topology(&q, &qp, 1.0e-12)
        .expect("SHARK-preselected PySCF topology");
    let tighter_topology = builder
        .streaming_topology(&q, &qp, 1.0e-13)
        .expect("tighter SHARK topology");
    let shared_topology = builder
        .streaming_topology_reusing_primitive_plan(&q, &qp, 1.0e-12, &tighter_topology)
        .expect("shared SHARK topology");
    let zero_q = vec![0.0; q.len()];
    let empty_source = builder
        .streaming_topology(&zero_q, &qp, 1.0e-13)
        .expect("empty tighter SHARK topology");
    let changed_bounds_topology = builder
        .streaming_topology_reusing_primitive_plan(&q, &qp, 1.0e-12, &empty_source)
        .expect("SHARK topology with changed Schwarz bounds");

    assert_eq!(screened_topology.primitive_pair_cutoff(), 1.0e-14);
    assert!(
        screened_topology.retained_orbital_primitive_pairs()
            < exact_topology.retained_orbital_primitive_pairs(),
        "the published H8 fixture must remove orbital primitive-pair work"
    );
    assert!(
        screened_topology.retained_auxiliary_primitive_pairs()
            <= exact_topology.retained_auxiliary_primitive_pairs()
    );
    assert!(shared_topology.shares_primitive_pair_plan_with(&tighter_topology));
    assert!(!changed_bounds_topology.shares_primitive_pair_plan_with(&empty_source));
    assert_eq!(shared_topology.primitive_pair_cutoff(), 1.0e-15);

    let npair = main.nao() * (main.nao() + 1) / 2;
    let density = (0..npair)
        .map(|pair| (pair as f64 + 1.0) / npair as f64)
        .collect::<Vec<_>>();
    let coefficients = (0..aux.nao())
        .map(|auxiliary| (auxiliary as f64 + 0.5) / aux.nao() as f64)
        .collect::<Vec<_>>();
    let (exact_rhs, _) = builder
        .contract_packed_density_streaming_with_workers(
            &exact_topology,
            &density,
            1,
            &q,
            &qp,
            0.0,
            0,
            4,
        )
        .expect("unselected pass one");
    let (screened_rhs, _) = builder
        .contract_packed_density_streaming_with_workers(
            &screened_topology,
            &density,
            1,
            &q,
            &qp,
            1.0e-12,
            0,
            4,
        )
        .expect("preselected pass one");
    let row_bytes = aux.nao() * std::mem::size_of::<f64>();
    let (shared_rhs, shared_pass1) = builder
        .contract_packed_density_streaming_with_workers(
            &shared_topology,
            &density,
            1,
            &q,
            &qp,
            1.0e-12,
            row_bytes * 3,
            4,
        )
        .expect("shared scratch pass one");
    assert_peak_close(
        &screened_rhs,
        &exact_rhs,
        1.0e-11,
        "SHARK-preselected pass one",
    );
    assert_peak_close(&shared_rhs, &exact_rhs, 1.0e-11, "shared scratch pass one");
    assert_eq!(shared_pass1.pair_batch_capacity, 3);

    let (exact_j, _) = builder
        .project_coefficients_packed_streaming_with_workers(
            &exact_topology,
            &coefficients,
            1,
            &q,
            &qp,
            0.0,
            0,
            4,
        )
        .expect("unselected pass two");
    let (screened_j, _) = builder
        .project_coefficients_packed_streaming_with_workers(
            &screened_topology,
            &coefficients,
            1,
            &q,
            &qp,
            1.0e-12,
            0,
            4,
        )
        .expect("preselected pass two");
    let (shared_j, shared_pass2) = builder
        .project_coefficients_packed_streaming_with_workers(
            &shared_topology,
            &coefficients,
            1,
            &q,
            &qp,
            1.0e-12,
            row_bytes * 3,
            4,
        )
        .expect("shared scratch pass two");
    assert_peak_close(&screened_j, &exact_j, 1.0e-11, "SHARK-preselected pass two");
    assert_peak_close(&shared_j, &exact_j, 1.0e-11, "shared scratch pass two");
    assert_eq!(shared_pass2.pair_batch_capacity, 3);

    let rys_builder = integral::Eri3cBuilder::with_engine(&main, &aux, Engine::Rys);
    let rys_topology = rys_builder
        .streaming_topology(&q, &qp, 1.0e-12)
        .expect("Rys SHARK topology");
    let (rys_zero_rhs, _) = rys_builder
        .contract_packed_density_streaming_with_workers(
            &rys_topology,
            &density,
            1,
            &q,
            &qp,
            1.0e-12,
            0,
            4,
        )
        .expect("Rys zero-cache pass one");
    let (rys_scratch_rhs, _) = rys_builder
        .contract_packed_density_streaming_with_workers(
            &rys_topology,
            &density,
            1,
            &q,
            &qp,
            1.0e-12,
            row_bytes * 3,
            4,
        )
        .expect("Rys bounded-scratch pass one");
    assert_peak_close(
        &rys_scratch_rhs,
        &rys_zero_rhs,
        1.0e-11,
        "Rys bounded-scratch SHARK pass one",
    );
    let (rys_zero_j, _) = rys_builder
        .project_coefficients_packed_streaming_with_workers(
            &rys_topology,
            &coefficients,
            1,
            &q,
            &qp,
            1.0e-12,
            0,
            4,
        )
        .expect("Rys zero-cache pass two");
    let (rys_scratch_j, _) = rys_builder
        .project_coefficients_packed_streaming_with_workers(
            &rys_topology,
            &coefficients,
            1,
            &q,
            &qp,
            1.0e-12,
            row_bytes * 3,
            4,
        )
        .expect("Rys bounded-scratch pass two");
    assert_peak_close(
        &rys_scratch_j,
        &rys_zero_j,
        1.0e-11,
        "Rys bounded-scratch SHARK pass two",
    );
}

#[test]
fn rij_replay_cache_respects_budget_and_admits_expensive_blocks_deterministically() {
    // PySCF source/test pair:
    // `pyscf/df/df_jk.py::get_j` and
    // `pyscf/df/test/test_df_jk.py::test_get_j`.
    let (main, aux) = mixed_g_streaming_bases();
    let builder = main.eri_3c_builder(&aux);
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let topology = builder
        .streaming_topology(&q, &qp, 1.0e-12)
        .expect("retained static shell-triple topology");
    let full = builder
        .build_replay_cache(&topology, usize::MAX)
        .expect("complete replay cache");
    assert!(full.selected_shell_triples() > 1);
    assert_eq!(full.ready_shell_triples(), 0);

    let budget = full.resident_bytes() / 2;
    let first = builder
        .build_replay_cache(&topology, budget)
        .expect("first partial replay cache");
    let second = builder
        .build_replay_cache(&topology, budget)
        .expect("second partial replay cache");

    assert!(first.resident_bytes() <= budget);
    assert!(first.selected_shell_triples() > 0);
    assert!(first.selected_shell_triples() < full.selected_shell_triples());
    assert_eq!(
        first.selected_shell_triples(),
        second.selected_shell_triples()
    );
    for pair_task in 0..builder.bra_pairs().len() {
        for auxiliary_shell in 0..aux.shells().len() {
            assert_eq!(
                first.contains(pair_task, auxiliary_shell),
                second.contains(pair_task, auxiliary_shell),
                "cache admission changed for shell triple ({pair_task}, {auxiliary_shell})"
            );
        }
    }
}

#[test]
fn rij_replay_cache_uses_pair_panel_metadata() {
    // PySCF source/test pair:
    // `pyscf/df/df_jk.py::get_j` and
    // `pyscf/df/test/test_df_jk.py::test_get_j`.
    let (main, aux) = mixed_g_streaming_bases();
    let builder = main.eri_3c_builder(&aux);
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let topology = builder
        .streaming_topology(&q, &qp, 0.0)
        .expect("retained static shell-triple topology");
    let pair_count = builder.bra_pairs().len();
    let mask_words = aux.shells().len().div_ceil(64);
    let metadata_bytes = (pair_count + 1)
        .saturating_mul(std::mem::size_of::<usize>())
        .saturating_add(
            pair_count
                .saturating_mul(mask_words)
                .saturating_mul(std::mem::size_of::<u64>()),
        )
        .saturating_add(
            pair_count
                .saturating_mul(mask_words)
                .saturating_mul(std::mem::size_of::<u64>()),
        );
    let value_bytes = builder
        .bra_pairs()
        .iter()
        .map(|&(i, j)| {
            let rows = if i == j {
                main.shells()[i].n_func() * (main.shells()[i].n_func() + 1) / 2
            } else {
                main.shells()[i].n_func() * main.shells()[j].n_func()
            };
            rows.saturating_mul(aux.nao())
        })
        .sum::<usize>()
        .saturating_mul(std::mem::size_of::<f64>());
    let cache = builder
        .build_replay_cache(&topology, metadata_bytes + value_bytes)
        .expect("pair-panel replay cache");

    assert_eq!(cache.resident_bytes(), metadata_bytes + value_bytes);
    assert_eq!(
        cache.selected_shell_triples(),
        pair_count * aux.shells().len()
    );
}

#[test]
fn rij_replay_cache_uses_stricter_execution_topology_without_replaying_zero_work() {
    // PySCF source/test pair:
    // `pyscf/df/df_jk.py::get_j` and
    // `pyscf/df/test/test_df_jk.py::test_get_j`.
    let (main, aux) = mixed_g_streaming_bases();
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("mixed-angular Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let cache_topology = builder
        .streaming_topology(&q, &qp, 0.0)
        .expect("broad replay topology");
    let execution_topology = builder
        .streaming_topology(&q, &qp, 1.0e-12)
        .expect("strict execution topology");
    let mut cache = builder
        .build_replay_cache(&cache_topology, usize::MAX)
        .expect("complete replay cache");
    let density = (0..main.nao() * (main.nao() + 1) / 2)
        .map(|pair| 0.02 * (pair as f64 + 1.0))
        .collect::<Vec<_>>();

    let cached = builder
        .density_fitted_coulomb_packed_streaming_cached_state_with_workers(
            &execution_topology,
            &mut cache,
            &density,
            1,
            &factor,
            &q,
            &qp,
            1.0e-12,
            0,
            8,
        )
        .expect("cached build with strict execution topology");
    let exact = builder
        .density_fitted_coulomb_packed_streaming_state_with_workers(
            &execution_topology,
            &density,
            1,
            &factor,
            &q,
            &qp,
            1.0e-12,
            0,
            8,
        )
        .expect("exact build with strict execution topology");
    assert_peak_close(&cached.rhs, &exact.rhs, 2.0e-6, "strict cached RHS");
    assert_peak_close(&cached.packed_j, &exact.packed_j, 2.0e-6, "strict cached J");
    let ready_before_zero = cache.ready_shell_triples();
    assert!(ready_before_zero > 0);

    let zero_density = vec![0.0; density.len()];
    let zero = builder
        .density_fitted_coulomb_packed_streaming_cached_state_with_workers(
            &execution_topology,
            &mut cache,
            &zero_density,
            1,
            &factor,
            &q,
            &qp,
            1.0e-12,
            0,
            8,
        )
        .expect("zero cached build with strict execution topology");

    assert_eq!(cache.ready_shell_triples(), ready_before_zero);
    for pass in [zero.diagnostics.pass1, zero.diagnostics.pass2] {
        assert_eq!(pass.cache_fills, 0);
        assert_eq!(pass.cache_hits, 0);
        assert_eq!(pass.blocks_evaluated, 0);
        assert!(pass.blocks_skipped > 0);
    }
}

#[test]
fn rij_replay_cache_rejects_a_different_builder_with_the_same_shape() {
    // PySCF source/test pair:
    // `pyscf/df/df_jk.py::get_j` and
    // `pyscf/df/test/test_df_jk.py::test_get_j`.
    let (main, aux) = mixed_g_streaming_bases();
    let builder = main.eri_3c_builder(&aux);
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let topology = builder
        .streaming_topology(&q, &qp, 0.0)
        .expect("source topology");
    let mut cache = builder
        .build_replay_cache(&topology, usize::MAX)
        .expect("source replay cache");

    let moved_shells = main
        .shells()
        .iter()
        .enumerate()
        .map(|(index, shell)| {
            let mut center = shell.center();
            if index == 0 {
                center[0] += 0.25;
            }
            Shell::with_kind(
                shell.l(),
                center,
                shell.exponents().to_vec(),
                shell.coefficients().to_vec(),
                shell.kind(),
            )
            .expect("translated shell")
        })
        .collect();
    let moved_main = Basis::new(moved_shells);
    let moved_builder = moved_main.eri_3c_builder(&aux);
    let moved_q = moved_main.schwarz_bounds();
    let moved_topology = moved_builder
        .streaming_topology(&moved_q, &qp, 0.0)
        .expect("moved topology");
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("auxiliary metric");
    let density = vec![0.1; moved_main.nao() * (moved_main.nao() + 1) / 2];
    let result = moved_builder.density_fitted_coulomb_packed_streaming_cached_state_with_workers(
        &moved_topology,
        &mut cache,
        &density,
        1,
        &factor,
        &moved_q,
        &qp,
        0.0,
        0,
        1,
    );

    assert!(matches!(
        result,
        Err(IntegralError::RijReplayIdentityMismatch { .. })
    ));
}

#[test]
fn rij_replay_cache_fills_once_and_reuses_both_pyscf_passes() {
    // PySCF source/test pair:
    // `pyscf/df/df_jk.py::get_j` and
    // `pyscf/df/test/test_df_jk.py::test_get_j`.
    let (main, aux) = mixed_g_streaming_bases();
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("mixed-angular Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let topology = builder
        .streaming_topology(&q, &qp, 0.0)
        .expect("retained static shell-triple topology");
    let mut cache = builder
        .build_replay_cache(&topology, usize::MAX)
        .expect("complete replay cache");
    let density = (0..main.nao() * (main.nao() + 1) / 2)
        .map(|pair| 0.02 * (pair as f64 + 1.0))
        .collect::<Vec<_>>();

    let first = builder
        .density_fitted_coulomb_packed_streaming_cached_state_with_workers(
            &topology, &mut cache, &density, 1, &factor, &q, &qp, 0.0, 0, 8,
        )
        .expect("first cached RI-J build");
    assert!(first.diagnostics.pass1.cache_fills > 0);
    assert!(first.diagnostics.pass2.cache_hits > 0);
    assert_eq!(cache.ready_shell_triples(), cache.selected_shell_triples());

    let second = builder
        .density_fitted_coulomb_packed_streaming_cached_state_with_workers(
            &topology, &mut cache, &density, 1, &factor, &q, &qp, 0.0, 0, 8,
        )
        .expect("second cached RI-J build");
    assert_eq!(second.diagnostics.pass1.cache_fills, 0);
    assert_eq!(second.diagnostics.pass2.cache_fills, 0);
    assert_eq!(second.diagnostics.pass1.blocks_evaluated, 0);
    assert_eq!(second.diagnostics.pass2.blocks_evaluated, 0);
    assert!(second.diagnostics.pass1.cache_hits > 0);
    assert!(second.diagnostics.pass2.cache_hits > 0);
    assert_eq!(first.rhs, second.rhs);
    assert_eq!(first.coefficients, second.coefficients);
    assert_eq!(first.packed_j, second.packed_j);

    let (boundary_rhs, boundary_pass) = builder
        .contract_packed_density_streaming_cached_with_workers(
            &topology, &mut cache, &density, 1, &q, &qp, 0.0, 0, 8,
        )
        .expect("cached RI-J boundary contraction");
    assert_eq!(boundary_rhs, first.rhs);
    assert_eq!(boundary_pass.cache_fills, 0);
    assert!(boundary_pass.cache_hits > 0);

    let exact = builder
        .density_fitted_coulomb_packed_streaming_state_with_workers(
            &topology, &density, 1, &factor, &q, &qp, 0.0, 0, 8,
        )
        .expect("exact streamed RI-J build");
    assert_peak_close(&first.rhs, &exact.rhs, 2.0e-6, "cached RHS");
    assert_peak_close(&first.packed_j, &exact.packed_j, 2.0e-6, "cached J");
}

#[test]
fn rij_replay_cache_preserves_output_owned_worker_determinism() {
    // PySCF source/test pair:
    // `pyscf/df/df_jk.py::get_j` and
    // `pyscf/df/test/test_df_jk.py::test_get_j`.
    let (main, aux) = mixed_g_streaming_bases();
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("mixed-angular Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let topology = builder
        .streaming_topology(&q, &qp, 0.0)
        .expect("retained static shell-triple topology");
    let density = (0..main.nao() * (main.nao() + 1) / 2)
        .map(|pair| 0.02 * (pair as f64 + 1.0))
        .collect::<Vec<_>>();
    let serial_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("one-thread Rayon pool");
    let parallel_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .expect("eight-thread Rayon pool");
    let mut serial_cache = builder
        .build_replay_cache(&topology, usize::MAX)
        .expect("serial replay cache");
    let mut parallel_cache = builder
        .build_replay_cache(&topology, usize::MAX)
        .expect("parallel replay cache");

    let serial = serial_pool
        .install(|| {
            builder.density_fitted_coulomb_packed_streaming_cached_state_with_workers(
                &topology,
                &mut serial_cache,
                &density,
                1,
                &factor,
                &q,
                &qp,
                0.0,
                0,
                1,
            )
        })
        .expect("serial cached RI-J build");
    let parallel = parallel_pool
        .install(|| {
            builder.density_fitted_coulomb_packed_streaming_cached_state_with_workers(
                &topology,
                &mut parallel_cache,
                &density,
                1,
                &factor,
                &q,
                &qp,
                0.0,
                0,
                8,
            )
        })
        .expect("parallel cached RI-J build");

    assert_eq!(parallel.rhs, serial.rhs);
    assert_eq!(parallel.coefficients, serial.coefficients);
    assert_eq!(parallel.packed_j, serial.packed_j);
    assert!(parallel.diagnostics.pass1.worker_count > 1);
    assert!(parallel.diagnostics.pass2.worker_count > 1);
    assert_eq!(
        parallel_cache.ready_shell_triples(),
        serial_cache.ready_shell_triples()
    );
}

#[test]
fn rij_partial_replay_cache_mixes_hits_with_exact_streaming_fallback() {
    // PySCF source/test pair:
    // `pyscf/df/df_jk.py::get_j` and
    // `pyscf/df/test/test_df_jk.py::test_get_j`.
    let (main, aux) = mixed_g_streaming_bases();
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("mixed-angular Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let topology = builder
        .streaming_topology(&q, &qp, 0.0)
        .expect("retained static shell-triple topology");
    let full_cache = builder
        .build_replay_cache(&topology, usize::MAX)
        .expect("complete replay cache");
    let mut cache = builder
        .build_replay_cache(&topology, full_cache.resident_bytes() / 2)
        .expect("partial replay cache");
    assert!(cache.selected_shell_triples() > 0);
    assert!(cache.selected_shell_triples() < full_cache.selected_shell_triples());
    let density = (0..main.nao() * (main.nao() + 1) / 2)
        .map(|pair| 0.02 * (pair as f64 + 1.0))
        .collect::<Vec<_>>();

    let first = builder
        .density_fitted_coulomb_packed_streaming_cached_state_with_workers(
            &topology, &mut cache, &density, 1, &factor, &q, &qp, 0.0, 0, 8,
        )
        .expect("first partial-cache RI-J build");
    let second = builder
        .density_fitted_coulomb_packed_streaming_cached_state_with_workers(
            &topology, &mut cache, &density, 1, &factor, &q, &qp, 0.0, 0, 8,
        )
        .expect("second partial-cache RI-J build");
    assert!(first.diagnostics.pass1.cache_fills > 0);
    assert_eq!(second.diagnostics.pass1.cache_fills, 0);
    assert!(second.diagnostics.pass1.cache_hits > 0);
    assert!(second.diagnostics.pass1.blocks_evaluated > 0);
    assert!(second.diagnostics.pass2.cache_hits > 0);
    assert!(second.diagnostics.pass2.blocks_evaluated > 0);
    assert_eq!(first.rhs, second.rhs);
    assert_eq!(first.coefficients, second.coefficients);
    assert_eq!(first.packed_j, second.packed_j);

    let exact = builder
        .density_fitted_coulomb_packed_streaming_state_with_workers(
            &topology, &density, 1, &factor, &q, &qp, 0.0, 0, 8,
        )
        .expect("exact streamed RI-J build");
    let mut zero_cache = builder
        .build_replay_cache(&topology, 0)
        .expect("zero-budget replay cache");
    let (zero_cache_rhs, zero_cache_pass) = builder
        .contract_packed_density_streaming_cached_with_workers(
            &topology,
            &mut zero_cache,
            &density,
            1,
            &q,
            &qp,
            0.0,
            0,
            8,
        )
        .expect("zero-budget boundary contraction");
    assert_eq!(zero_cache_rhs, exact.rhs);
    assert_eq!(zero_cache_pass.cache_hits, 0);
    assert_peak_close(&first.rhs, &exact.rhs, 2.0e-6, "partial-cache RHS");
    assert_peak_close(&first.packed_j, &exact.packed_j, 2.0e-6, "partial-cache J");
}

#[test]
fn rij_zero_cache_diagnostics_clamp_workers_to_the_rayon_pool() {
    // PySCF source/test pair:
    // `pyscf/df/df_jk.py::get_j` and
    // `pyscf/df/test/test_df_jk.py::test_get_j`.
    let (main, aux) = hydrogen_chain_sto3g_weigend(4);
    let builder = main.eri_3c_builder(&aux);
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let tau = 1.0e-12;
    let topology = builder
        .streaming_topology(&q, &qp, tau)
        .expect("retained static shell-triple topology");
    let density = vec![1.0; main.nao() * (main.nao() + 1) / 2];
    let coefficients = vec![1.0; aux.nao()];
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("one-thread Rayon pool");

    let (pass1, pass2) = pool.install(|| {
        let (_, pass1) = builder
            .contract_packed_density_streaming_with_workers(
                &topology, &density, 1, &q, &qp, tau, 0, 8,
            )
            .expect("one-thread pass one");
        let (_, pass2) = builder
            .project_coefficients_packed_streaming_with_workers(
                &topology,
                &coefficients,
                1,
                &q,
                &qp,
                tau,
                0,
                8,
            )
            .expect("one-thread pass two");
        (pass1, pass2)
    });

    assert_eq!(pass1.worker_count, 1);
    assert_eq!(pass2.worker_count, 1);
}

#[test]
fn rij_zero_cache_output_owned_pass_two_preserves_mixed_angular_density_sets() {
    // PySCF source/test pair:
    // `pyscf/df/df_jk.py::get_j` and
    // `pyscf/df/test/test_df_jk.py::test_get_j`.
    let main = main_basis();
    let aux = aux_basis();
    assert!(main.shells().iter().any(|shell| shell.n_func() > 1));
    let builder = main.eri_3c_builder(&aux);
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let tau = 1.0e-12;
    let nset = 2;
    let npair = main.nao() * (main.nao() + 1) / 2;
    let density = (0..npair)
        .flat_map(|pair| {
            let value = (pair as f64 + 1.0) / npair as f64;
            [value, -0.5 * value]
        })
        .collect::<Vec<_>>();
    let coefficients = (0..aux.nao())
        .flat_map(|auxiliary| {
            let value = (auxiliary as f64 + 0.5) / aux.nao() as f64;
            [value, -0.25 * value]
        })
        .collect::<Vec<_>>();
    let topology = builder
        .streaming_topology(&q, &qp, tau)
        .expect("retained static shell-triple topology");

    let (serial_rhs, _) = builder
        .contract_packed_density_streaming(&density, nset, &q, &qp, tau, 0)
        .expect("serial two-set pass 1");
    let (parallel_rhs, _) = builder
        .contract_packed_density_streaming_with_workers(
            &topology, &density, nset, &q, &qp, tau, 0, 4,
        )
        .expect("parallel two-set pass 1");
    assert_peak_close(&parallel_rhs, &serial_rhs, 2.0e-13, "two-set pass 1");

    let (serial_j, _) = builder
        .project_coefficients_packed_streaming(&coefficients, nset, &q, &qp, tau, 0)
        .expect("serial two-set pass 2");
    let (parallel_j, _) = builder
        .project_coefficients_packed_streaming_with_workers(
            &topology,
            &coefficients,
            nset,
            &q,
            &qp,
            tau,
            0,
            4,
        )
        .expect("parallel two-set pass 2");
    assert_peak_close(&parallel_j, &serial_j, 2.0e-13, "two-set pass 2");
}

#[test]
fn rij_packed_streaming_delta_keeps_pyscf_pass2_prescreen_enabled() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(2);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let npair = main.nao() * (main.nao() + 1) / 2;
    let budget = aux.nao() * std::mem::size_of::<f64>() * 2;
    let tau = 1.0e-12;
    let state = builder
        .density_fitted_coulomb_packed_streaming_delta_state(
            &vec![0.0; aux.nao()],
            &vec![0.0; npair],
            &vec![0.0; npair],
            &factor,
            &q,
            &qp,
            tau,
            budget,
        )
        .expect("zero incremental streamed RI-J");

    assert!(state.packed_j.iter().all(|&value| value == 0.0));
    assert_eq!(state.diagnostics.pass2.blocks_evaluated, 0);
    assert!(state.diagnostics.pass2.blocks_skipped > 0);
    assert_eq!(state.diagnostics.pass2.tau, tau);
}

#[test]
fn rij_packed_streaming_incremental_zero_delta_reuses_atomic_state() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(2);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let density = pack_density_s2ij(&rij_test_density(main.nao(), true), main.nao(), 1);
    let budget = aux.nao() * std::mem::size_of::<f64>() * 2;
    let tau = 1.0e-12;
    let previous = builder
        .density_fitted_coulomb_packed_streaming_state(&density, 1, &factor, &q, &qp, tau, budget)
        .expect("previous streamed RI-J");
    let incremental = builder
        .density_fitted_coulomb_packed_streaming_incremental_state(
            &previous.rhs,
            &previous.coefficients,
            &previous.packed_j,
            &vec![0.0; density.len()],
            &density,
            &factor,
            &q,
            &qp,
            tau,
            budget,
        )
        .expect("zero-delta streamed RI-J");

    assert_eq!(incremental.rhs, previous.rhs);
    assert_eq!(incremental.coefficients, previous.coefficients);
    assert_eq!(incremental.packed_j, previous.packed_j);
    for pass in [incremental.diagnostics.pass1, incremental.diagnostics.pass2] {
        assert!(pass.delta_density);
        assert_eq!(pass.blocks_evaluated, 0);
        assert!(pass.blocks_skipped > 0);
    }
}

#[test]
fn rij_replay_cache_reuses_blocks_for_recursive_delta_updates() {
    // PySCF source/test pair:
    // `pyscf/dft/rks.py::get_veff` and
    // `pyscf/df/test/test_df_jk.py::test_get_j`.
    let (main, aux) = mixed_g_streaming_bases();
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("mixed-angular Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let topology = builder
        .streaming_topology(&q, &qp, 0.0)
        .expect("retained static shell-triple topology");
    let mut cache = builder
        .build_replay_cache(&topology, usize::MAX)
        .expect("complete replay cache");
    let previous_density = (0..main.nao() * (main.nao() + 1) / 2)
        .map(|pair| 0.02 * (pair as f64 + 1.0))
        .collect::<Vec<_>>();
    let delta_density = previous_density
        .iter()
        .enumerate()
        .map(|(pair, &value)| value * (0.01 + 0.001 * pair as f64))
        .collect::<Vec<_>>();
    let current_density = previous_density
        .iter()
        .zip(&delta_density)
        .map(|(&previous, &delta)| previous + delta)
        .collect::<Vec<_>>();
    let previous = builder
        .density_fitted_coulomb_packed_streaming_cached_state_with_workers(
            &topology,
            &mut cache,
            &previous_density,
            1,
            &factor,
            &q,
            &qp,
            0.0,
            0,
            8,
        )
        .expect("previous cached RI-J build");

    let incremental = builder
        .density_fitted_coulomb_packed_streaming_cached_incremental_state_with_workers(
            &topology,
            &mut cache,
            &previous.rhs,
            &previous.coefficients,
            &previous.packed_j,
            &delta_density,
            &current_density,
            &factor,
            &q,
            &qp,
            0.0,
            0,
            8,
        )
        .expect("cached recursive delta RI-J build");
    assert!(incremental.diagnostics.pass1.delta_density);
    assert!(incremental.diagnostics.pass2.delta_density);
    assert_eq!(incremental.diagnostics.pass1.cache_fills, 0);
    assert_eq!(incremental.diagnostics.pass2.cache_fills, 0);
    assert_eq!(incremental.diagnostics.pass1.blocks_evaluated, 0);
    assert_eq!(incremental.diagnostics.pass2.blocks_evaluated, 0);
    assert!(incremental.diagnostics.pass1.cache_hits > 0);
    assert!(incremental.diagnostics.pass2.cache_hits > 0);

    let rebuilt = builder
        .density_fitted_coulomb_packed_streaming_cached_state_with_workers(
            &topology,
            &mut cache,
            &current_density,
            1,
            &factor,
            &q,
            &qp,
            0.0,
            0,
            8,
        )
        .expect("rebuilt cached RI-J state");
    assert_peak_close(&incremental.rhs, &rebuilt.rhs, 2.0e-12, "cached delta RHS");
    assert_peak_close(
        &incremental.packed_j,
        &rebuilt.packed_j,
        2.0e-12,
        "cached delta J",
    );
}

fn assert_incremental_state_inside_certificate(
    incremental: &integral::DensityFittingStoredState,
    exact: &integral::DensityFittingStoredState,
    packed_density: &[f64],
    label: &str,
) {
    for (quantity, actual, reference, bounds) in [
        (
            "rhs",
            incremental.rhs.as_slice(),
            exact.rhs.as_slice(),
            incremental.storage_certificate.rhs_error_bound.as_slice(),
        ),
        (
            "coefficients",
            incremental.coefficients.as_slice(),
            exact.coefficients.as_slice(),
            incremental
                .storage_certificate
                .coefficient_error_bound
                .as_slice(),
        ),
        (
            "packed J",
            incremental.packed_j.as_slice(),
            exact.packed_j.as_slice(),
            incremental
                .storage_certificate
                .packed_j_error_bound
                .as_slice(),
        ),
    ] {
        assert_eq!(actual.len(), bounds.len(), "{label} {quantity} bound shape");
        for (index, ((&actual, &reference), &bound)) in
            actual.iter().zip(reference).zip(bounds).enumerate()
        {
            assert!(
                (actual - reference).abs() <= bound,
                "{label} {quantity}[{index}] error {:.16e} exceeded outward bound {:.16e}",
                (actual - reference).abs(),
                bound,
            );
        }
    }

    let energy_error = packed_density
        .iter()
        .zip(incremental.packed_j.iter().zip(&exact.packed_j))
        .map(|(&density, (&actual, &reference))| 0.5 * density * (actual - reference))
        .sum::<f64>()
        .abs();
    assert!(
        energy_error <= incremental.storage_certificate.coulomb_energy_error_bound[0],
        "{label} Coulomb-energy error {energy_error:.16e} exceeded outward bound {:.16e}",
        incremental.storage_certificate.coulomb_energy_error_bound[0],
    );
}

#[test]
fn rij_retained_true_delta_tracks_full_rebuild_inside_accumulated_certificate() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(4);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let store = builder.build_packed_stored(RijStoragePrecision::F64);
    let tau = 1.0e-8;

    for symmetric in [true, false] {
        let mut density =
            pack_density_s2ij(&rij_test_density(main.nao(), symmetric), main.nao(), 1);
        let mut accumulated = builder
            .density_fitted_coulomb_packed_stored_state(&store, &density, 1, &factor, &q, &qp)
            .expect("initial full-density retained RI-J");
        let mut saw_pass2_skip = false;

        for cycle in 1..=6 {
            let scale = 0.03_f64 * 0.08_f64.powi(cycle);
            let delta = density
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    let sign = if (index + cycle as usize) % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    sign * scale * value.abs().max(0.01)
                })
                .collect::<Vec<_>>();
            for (current, change) in density.iter_mut().zip(&delta) {
                *current += change;
            }

            accumulated = builder
                .density_fitted_coulomb_packed_stored_incremental_state(
                    &store,
                    &accumulated.rhs,
                    &accumulated.storage_certificate.rhs_error_bound,
                    &accumulated.coefficients,
                    &accumulated.storage_certificate.coefficient_error_bound,
                    &accumulated.packed_j,
                    &accumulated.storage_certificate.packed_j_error_bound,
                    &accumulated
                        .storage_certificate
                        .packed_j_recurrence_error_bound,
                    &delta,
                    &density,
                    &factor,
                    &q,
                    &qp,
                    tau,
                    f64::INFINITY,
                    false,
                )
                .expect("certified retained true-delta RI-J");
            let exact = builder
                .density_fitted_coulomb_packed_stored_state(&store, &density, 1, &factor, &q, &qp)
                .expect("full-density retained RI-J reference");
            assert_incremental_state_inside_certificate(
                &accumulated,
                &exact,
                &density,
                &format!(
                    "{} cycle {cycle}",
                    if symmetric {
                        "symmetric"
                    } else {
                        "nonsymmetric"
                    }
                ),
            );
            assert!(accumulated.diagnostics.pass1.delta_density);
            assert!(accumulated.diagnostics.pass2.delta_density);
            saw_pass2_skip |= accumulated.diagnostics.pass2.blocks_skipped > 0;
        }

        assert!(
            saw_pass2_skip,
            "{} density never exercised coefficient-shell delta screening",
            if symmetric {
                "symmetric"
            } else {
                "nonsymmetric"
            },
        );
    }
}

#[test]
fn rij_retained_true_delta_refreshes_when_certificate_crosses_tolerance_target() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(4);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let store = builder.build_packed_stored(RijStoragePrecision::F64);
    let previous_density = pack_density_s2ij(&rij_test_density(main.nao(), true), main.nao(), 1);
    let previous = builder
        .density_fitted_coulomb_packed_stored_state(&store, &previous_density, 1, &factor, &q, &qp)
        .expect("previous full-density retained RI-J");
    let delta = previous_density
        .iter()
        .enumerate()
        .map(|(index, value)| {
            if index % 2 == 0 {
                value * 1.0e-5
            } else {
                -value * 1.0e-5
            }
        })
        .collect::<Vec<_>>();
    let current_density = previous_density
        .iter()
        .zip(&delta)
        .map(|(&value, &change)| value + change)
        .collect::<Vec<_>>();

    let refreshed = builder
        .density_fitted_coulomb_packed_stored_incremental_state(
            &store,
            &previous.rhs,
            &previous.storage_certificate.rhs_error_bound,
            &previous.coefficients,
            &previous.storage_certificate.coefficient_error_bound,
            &previous.packed_j,
            &previous.storage_certificate.packed_j_error_bound,
            &previous.storage_certificate.packed_j_recurrence_error_bound,
            &delta,
            &current_density,
            &factor,
            &q,
            &qp,
            1.0e-8,
            0.0,
            false,
        )
        .expect("tolerance-driven exact refresh");
    let exact = builder
        .density_fitted_coulomb_packed_stored_state(&store, &current_density, 1, &factor, &q, &qp)
        .expect("full-density retained RI-J reference");

    assert_eq!(refreshed.rhs, exact.rhs);
    assert_eq!(refreshed.coefficients, exact.coefficients);
    assert_eq!(refreshed.packed_j, exact.packed_j);
    assert!(!refreshed.diagnostics.pass1.delta_density);
    assert!(!refreshed.diagnostics.pass2.delta_density);
    assert!(
        refreshed
            .storage_certificate
            .rhs_error_bound
            .iter()
            .chain(&refreshed.storage_certificate.coefficient_error_bound)
            .chain(&refreshed.storage_certificate.packed_j_error_bound)
            .all(|&bound| bound == 0.0),
        "periodic full-density refresh must reset accumulated bounds",
    );
}

#[test]
fn rij_retained_true_delta_force_final_refresh_is_exact() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(4);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let store = builder.build_packed_stored(RijStoragePrecision::F64);
    let previous_density = pack_density_s2ij(&rij_test_density(main.nao(), false), main.nao(), 1);
    let previous = builder
        .density_fitted_coulomb_packed_stored_state(&store, &previous_density, 1, &factor, &q, &qp)
        .expect("previous full-density retained RI-J");
    let delta = previous_density
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let sign = if index % 2 == 0 { 1.0 } else { -1.0 };
            sign * value.abs().max(0.01) * 1.0e-7
        })
        .collect::<Vec<_>>();
    let current_density = previous_density
        .iter()
        .zip(&delta)
        .map(|(&value, &change)| value + change)
        .collect::<Vec<_>>();

    let final_state = builder
        .density_fitted_coulomb_packed_stored_incremental_state(
            &store,
            &previous.rhs,
            &previous.storage_certificate.rhs_error_bound,
            &previous.coefficients,
            &previous.storage_certificate.coefficient_error_bound,
            &previous.packed_j,
            &previous.storage_certificate.packed_j_error_bound,
            &previous.storage_certificate.packed_j_recurrence_error_bound,
            &delta,
            &current_density,
            &factor,
            &q,
            &qp,
            1.0e-8,
            f64::INFINITY,
            true,
        )
        .expect("forced final full-density refresh");
    let exact = builder
        .density_fitted_coulomb_packed_stored_state(&store, &current_density, 1, &factor, &q, &qp)
        .expect("full-density retained RI-J reference");

    assert_eq!(final_state, exact);
}

#[test]
fn rij_packed_streaming_tight_screening_matches_screening_off() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(3);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let density = rij_test_density(main.nao(), false);
    let packed_density = pack_density_s2ij(&density, main.nao(), 1);
    let budget = aux.nao() * std::mem::size_of::<f64>() * 2;

    let (off, _) = builder
        .density_fitted_coulomb_packed_streaming(&packed_density, 1, &factor, &q, &qp, 0.0, budget)
        .expect("screening-off RI-J");
    let (tight, _) = builder
        .density_fitted_coulomb_packed_streaming(
            &packed_density,
            1,
            &factor,
            &q,
            &qp,
            f64::MIN_POSITIVE,
            budget,
        )
        .expect("tight-screened RI-J");

    for (index, (&off, &tight)) in off.iter().zip(&tight).enumerate() {
        assert_eq!(
            off.to_bits(),
            tight.to_bits(),
            "tight screening changed packed J element {index}"
        );
    }
}

#[test]
fn rij_packed_streaming_is_bitwise_deterministic() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(3);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let density = rij_test_density(main.nao(), false);
    let packed_density = pack_density_s2ij(&density, main.nao(), 1);
    let budget = 0;
    let topology = builder
        .streaming_topology(&q, &qp, 1.0e-12)
        .expect("retained static shell-triple topology");

    let first = builder
        .density_fitted_coulomb_packed_streaming_state_with_workers(
            &topology,
            &packed_density,
            1,
            &factor,
            &q,
            &qp,
            1.0e-12,
            budget,
            4,
        )
        .expect("first RI-J run");
    let second = builder
        .density_fitted_coulomb_packed_streaming_state_with_workers(
            &topology,
            &packed_density,
            1,
            &factor,
            &q,
            &qp,
            1.0e-12,
            budget,
            4,
        )
        .expect("second RI-J run");

    assert_eq!(first.diagnostics, second.diagnostics);
    for (name, first, second) in [
        ("RHS", first.rhs.as_slice(), second.rhs.as_slice()),
        (
            "coefficients",
            first.coefficients.as_slice(),
            second.coefficients.as_slice(),
        ),
        (
            "packed J",
            first.packed_j.as_slice(),
            second.packed_j.as_slice(),
        ),
    ] {
        for (index, (&first, &second)) in first.iter().zip(second).enumerate() {
            assert_eq!(
                first.to_bits(),
                second.to_bits(),
                "nondeterministic {name} element {index}"
            );
        }
    }
}

#[test]
fn rij_pass_one_rhs_agrees_across_worker_counts() {
    // PySCF source/test pair:
    // `pyscf/df/df_jk.py::get_j` and
    // `pyscf/df/test/test_df_jk.py::test_get_j`.
    let (main, aux) = hydrogen_chain_sto3g_weigend(8);
    let builder = main.eri_3c_builder(&aux);
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let density = rij_test_density(main.nao(), false);
    let packed_density = pack_density_s2ij(&density, main.nao(), 1);
    let topology = builder
        .streaming_topology(&q, &qp, 1.0e-12)
        .expect("retained static shell-triple topology");
    let mut reference = None;

    for workers in [1, 2, 4, 8] {
        let (rhs, _) = builder
            .contract_packed_density_streaming_with_workers(
                &topology,
                &packed_density,
                1,
                &q,
                &qp,
                1.0e-12,
                0,
                workers,
            )
            .expect("worker-count RI-J pass one");
        match &reference {
            None => reference = Some(rhs),
            Some(reference) => {
                let scale = reference
                    .iter()
                    .fold(1.0_f64, |maximum, value| maximum.max(value.abs()));
                let maximum_error = rhs
                    .iter()
                    .zip(reference)
                    .map(|(&actual, &expected)| (actual - expected).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    maximum_error <= 1.0e-13 * scale,
                    "pass-one RHS mismatch with {workers} workers: {maximum_error:.3e}"
                );
            }
        }
    }
}

#[test]
#[ignore = "single-cycle RI-J timing probe; run explicitly with --ignored --nocapture"]
fn benchmark_rij_full_tensor_vs_packed_streaming_single_cycle() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(8);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let density = rij_test_density(main.nao(), false);
    let packed_density = pack_density_s2ij(&density, main.nao(), 1);
    let budget = aux.nao() * std::mem::size_of::<f64>() * 8;

    let full_start = std::time::Instant::now();
    let full = full_tensor_packed_j(&builder, &factor, &packed_density, 1);
    let full_elapsed = full_start.elapsed();

    let streaming_start = std::time::Instant::now();
    let (streaming, diagnostics) = builder
        .density_fitted_coulomb_packed_streaming(
            &packed_density,
            1,
            &factor,
            &q,
            &qp,
            1.0e-12,
            budget,
        )
        .expect("streaming RI-J timing");
    let streaming_elapsed = streaming_start.elapsed();

    assert_peak_close(&streaming, &full, 1.0e-11, "timed streaming RI-J");
    eprintln!(
        "RIJ_SINGLE_CYCLE main_nao={} naux={} npair={} full_tensor_s={:.9} \
         streaming_s={:.9} budget_bytes={} pass1={:?} pass2={:?}",
        main.nao(),
        aux.nao(),
        main.nao() * (main.nao() + 1) / 2,
        full_elapsed.as_secs_f64(),
        streaming_elapsed.as_secs_f64(),
        budget,
        diagnostics.pass1,
        diagnostics.pass2,
    );
}

// ------------------------------------------------------------------ screening

#[test]
fn schwarz_aux_bound_holds_for_all_3c_blocks() {
    let main = main_basis();
    let aux = aux_basis();
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let nsh = main.shells().len();
    assert_eq!(qp.len(), aux.shells().len());
    for ish in 0..nsh {
        for jsh in 0..nsh {
            for (psh, &qpp) in qp.iter().enumerate() {
                let bound = q[ish * nsh + jsh] * qpp;
                let block = main.eri_3c_block(&aux, ish, jsh, psh);
                for &v in &block {
                    assert!(
                        v.abs() <= bound * (1.0 + 1e-10) + 1e-14,
                        "|(i{ish} j{jsh}|P{psh})| = {:e} exceeds bound {bound:e}",
                        v.abs()
                    );
                }
            }
        }
    }
}

// -------------------------------------------------------------------- builder

#[test]
fn eri_3c_builder_matches_blockwise_assembly() {
    let main = main_basis();
    let aux = aux_basis();
    let builder = main.eri_3c_builder(&aux);
    let tensor = builder.build();
    let (nao, naux) = (main.nao(), aux.nao());
    assert_eq!(tensor.len(), nao * nao * naux);

    // Reference: place every (ij|P) block independently (no symmetry reuse).
    let offs = |b: &Basis| {
        let mut o = vec![0usize];
        for s in b.shells() {
            o.push(o.last().unwrap() + s.n_func());
        }
        o
    };
    let (mo, ao) = (offs(&main), offs(&aux));
    let mut want = vec![0.0; nao * nao * naux];
    for (ish, si) in main.shells().iter().enumerate() {
        for (jsh, sj) in main.shells().iter().enumerate() {
            for (psh, sp) in aux.shells().iter().enumerate() {
                let block = main.eri_3c_block(&aux, ish, jsh, psh);
                let (nj, np) = (sj.n_func(), sp.n_func());
                for a in 0..si.n_func() {
                    for b in 0..nj {
                        for c in 0..np {
                            want[((mo[ish] + a) * nao + mo[jsh] + b) * naux + ao[psh] + c] =
                                block[(a * nj + b) * np + c];
                        }
                    }
                }
            }
        }
    }
    let peak = want.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    for (idx, (g, w)) in tensor.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-11 * peak.max(1.0),
            "builder differs from blockwise at {idx}: {g:e} vs {w:e}"
        );
    }
}

#[test]
fn eri_3c_builder_packed_triangle_matches_dense_tensor() {
    let main = main_basis();
    let aux = aux_basis();
    let builder = main.eri_3c_builder(&aux);
    let dense = builder.build();
    let packed = builder.build_packed();
    let (nao, naux) = (main.nao(), aux.nao());

    assert_eq!(packed.len(), nao * (nao + 1) / 2 * naux);
    for row in 0..nao {
        for col in 0..=row {
            let pair = row * (row + 1) / 2 + col;
            let dense_start = (row * nao + col) * naux;
            let packed_start = pair * naux;
            assert_eq!(
                &packed[packed_start..packed_start + naux],
                &dense[dense_start..dense_start + naux],
                "packed AO pair ({row}, {col})",
            );
        }
    }
}

#[test]
fn eri_3c_builder_partition_covers_all_rows_once() {
    let main = main_basis();
    let aux = aux_basis();
    let builder = main.eri_3c_builder(&aux);
    let mut out = vec![0.0; builder.output_len()];
    let tasks = builder.partition(&mut out);
    assert_eq!(tasks.len(), builder.bra_pairs().len());
    let total_rows: usize = tasks
        .iter()
        .zip(builder.bra_pairs())
        .map(|(t, &(i, j))| {
            assert_eq!(t.bra(), (i, j));
            let (ni, nj) = (main.shells()[i].n_func(), main.shells()[j].n_func());
            if i == j {
                ni * nj
            } else {
                2 * ni * nj
            }
        })
        .sum();
    assert_eq!(total_rows, main.nao() * main.nao());
}

#[test]
fn fill_filtered_keep_all_is_bitwise_identical_to_fill() {
    let main = main_basis();
    let aux = aux_basis();
    let builder = main.eri_3c_builder(&aux);

    let mut plain = vec![0.0; builder.output_len()];
    for task in &mut builder.partition(&mut plain) {
        builder.fill(task);
    }
    let mut filtered = vec![0.0; builder.output_len()];
    for task in &mut builder.partition(&mut filtered) {
        builder.fill_filtered(task, |_| true);
    }
    for (idx, (a, b)) in plain.iter().zip(&filtered).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "fill_filtered(keep-all) differs from fill at {idx}: {a:e} vs {b:e}"
        );
    }
}

/// A per-task Schwarz predicate `Q[ij]·QP[p] ≥ τ` must leave kept aux shells
/// bitwise equal to the unfiltered fill and zero exactly the dropped ones —
/// and every dropped value must indeed lie below the bound τ.
#[test]
fn fill_filtered_schwarz_predicate_drops_only_below_bound() {
    let main = main_basis();
    let aux = aux_basis();
    let builder = main.eri_3c_builder(&aux);
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let nsh = main.shells().len();
    let naux = aux.nao();
    // Pick τ strictly between the smallest and largest Schwarz product so the
    // predicate provably both keeps and drops shells on this basis.
    let mut lo = f64::INFINITY;
    let mut hi = 0.0_f64;
    for i in 0..nsh {
        for j in 0..=i {
            for &qpp in &qp {
                let b = q[i * nsh + j] * qpp;
                lo = lo.min(b);
                hi = hi.max(b);
            }
        }
    }
    assert!(lo < hi, "degenerate bounds, cannot screen");
    let tau = (lo * hi).sqrt();

    let mut full = vec![0.0; builder.output_len()];
    for task in &mut builder.partition(&mut full) {
        builder.fill(task);
    }

    let mut screened = vec![0.0; builder.output_len()];
    let mut tasks = builder.partition(&mut screened);
    let mut dropped_any = false;
    for task in &mut tasks {
        let (i, j) = task.bra();
        let qij = q[i * nsh + j];
        let mut kept = vec![false; aux.shells().len()];
        for (p, k) in kept.iter_mut().enumerate() {
            *k = qij * qp[p] >= tau;
            dropped_any |= !*k;
        }
        builder.fill_filtered(task, |p| kept[p]);
    }
    assert!(
        dropped_any,
        "τ = {tau:e} screened nothing — test is vacuous"
    );

    // Map each output element back to its (bra-pair, aux-shell) keep decision.
    let aux_offs = {
        let mut o = vec![0usize];
        for s in aux.shells() {
            o.push(o.last().unwrap() + s.n_func());
        }
        o
    };
    let main_offs = {
        let mut o = vec![0usize];
        for s in main.shells() {
            o.push(o.last().unwrap() + s.n_func());
        }
        o
    };
    let shell_of = |ao: usize, offs: &[usize]| offs.iter().rposition(|&o| o <= ao).unwrap();
    for (idx, (&s, &f)) in screened.iter().zip(&full).enumerate() {
        let p_ao = idx % naux;
        let nu = (idx / naux) % main.nao();
        let mu = idx / (naux * main.nao());
        let (ish, jsh) = (shell_of(mu, &main_offs), shell_of(nu, &main_offs));
        let psh = shell_of(p_ao, &aux_offs);
        // The canonical task is (max, min); the bound is symmetric in (i, j).
        let qij = q[ish.max(jsh) * nsh + ish.min(jsh)];
        if qij * qp[psh] >= tau {
            assert_eq!(s.to_bits(), f.to_bits(), "kept slot {idx} altered");
        } else {
            assert_eq!(s, 0.0, "dropped slot {idx} not zeroed");
            assert!(
                f.abs() <= tau * (1.0 + 1e-10),
                "dropped slot {idx} had |value| {:e} above τ = {tau:e}",
                f.abs()
            );
        }
    }
}

#[test]
fn eri_3c_builder_forced_engines_agree() {
    let main = main_basis();
    let aux = aux_basis();
    let os = integral::Eri3cBuilder::with_engine(&main, &aux, Engine::OsHgp).build();
    let rys = integral::Eri3cBuilder::with_engine(&main, &aux, Engine::Rys).build();
    let peak = os.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    for (a, b) in os.iter().zip(&rys) {
        assert!((a - b).abs() <= 1e-11 * peak.max(1.0));
    }
}

/// The retained binary64 pass-1 contraction must not depend on the worker pool.
///
/// `rhs = B^T * density` is contracted in parallel over 256-row blocks of the
/// dense `packed_pair x naux` store. `f64` addition is not associative, so
/// combining the per-block partials with a work-stealing reduction would make
/// the result depend on thread count and scheduling, and callers that compare
/// two independent invocations bitwise (see
/// `retained_ri_tolerance_refresh_matches_the_full_density_state`) would flake.
/// The partials are folded in block order instead.
///
/// Coverage limit, measured: this fixture spans three row blocks, and at that
/// size rayon's split is already deterministic, so the test still passes
/// against a `ParallelIterator::reduce` implementation. Reproducing the
/// reordering needs on the order of a hundred blocks (`packed_pair_count`
/// ~30000), which is far too large a store to build here. So this pins
/// thread-independence and catches gross breakage only; the actual guarantee
/// is structural, from the indexed collect plus in-order fold, not from this
/// test.
#[test]
fn retained_f64_rhs_is_bitwise_independent_of_the_worker_pool() {
    let (main, aux) = hydrogen_chain_sto3g_weigend(32);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("Weigend Coulomb metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    let density = pack_density_s2ij(&rij_test_density(main.nao(), true), main.nao(), 1);
    let store = builder.build_packed_stored(RijStoragePrecision::F64);
    assert!(
        main.nao() * (main.nao() + 1) / 2 > 256,
        "fixture must span more than one parallel row block"
    );

    let mut reference: Option<(Vec<f64>, Vec<f64>, Vec<f64>)> = None;
    for threads in [1_usize, 3, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("worker pool");
        let state = pool.install(|| {
            builder
                .density_fitted_coulomb_packed_stored_state(&store, &density, 1, &factor, &q, &qp)
                .expect("retained binary64 RI-J")
        });
        match &reference {
            None => reference = Some((state.rhs, state.coefficients, state.packed_j)),
            Some((rhs, coefficients, packed_j)) => {
                assert_eq!(&state.rhs, rhs, "rhs changed at {threads} workers");
                assert_eq!(
                    &state.coefficients, coefficients,
                    "coefficients changed at {threads} workers"
                );
                assert_eq!(
                    &state.packed_j, packed_j,
                    "packed_j changed at {threads} workers"
                );
            }
        }
    }
}

/// Source pair:
/// `ref/gpu4pyscf/gpu4pyscf/lib/gvhf-md/contract_Et.cu::dm_to_Rt`.
#[test]
fn neutral_md_primitive_p_s_et_matches_source_recurrence() {
    let et = integral::engine::md_eri::PrimitiveEt::new(
        1,
        0,
        0.7,
        0.4,
        [0.2, -0.3, 0.5],
        [1.1, 0.7, -0.2],
        1.3,
        -0.8,
    );
    let density = [0.25, -0.5, 0.75];
    let actual = et.forward(&density);

    let aij = 1.1;
    let delta = [0.9_f64, 1.0, -0.7];
    let theta = 0.28 / aij;
    let kab = (-theta * delta.iter().map(|value| value * value).sum::<f64>()).exp();
    let coefficient = kab * 1.3 * -0.8;
    let pa = delta.map(|value| value * 0.4 / aij);
    let scale = 0.5 / aij;
    let expected = [
        coefficient * (pa[0] * density[0] + pa[1] * density[1] + pa[2] * density[2]),
        coefficient * scale * density[2],
        coefficient * scale * density[1],
        coefficient * scale * density[0],
    ];
    for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 2.0e-15,
            "Hermite component {index}: {actual:e} != {expected:e}"
        );
    }
}

/// Source pair:
/// `ref/gpu4pyscf/gpu4pyscf/lib/gvhf-md/contract_Et.cu::{dm_to_Rt,Rt_to_dm}`.
#[test]
fn neutral_md_pair_et_forward_and_adjoint_agree() {
    let et = integral::engine::md_eri::PrimitiveEt::new(
        2,
        1,
        1.2,
        0.35,
        [-0.7, 0.4, 0.9],
        [0.3, -1.1, 0.2],
        0.8,
        -1.4,
    );
    let density = (0..18)
        .map(|index| ((index + 1) as f64 * 0.17).sin())
        .collect::<Vec<_>>();
    let hermite = (0..20)
        .map(|index| ((index + 2) as f64 * 0.11).cos())
        .collect::<Vec<_>>();
    let forward = et.forward(&density);
    let reverse = et.adjoint(&hermite);
    let lhs = forward
        .iter()
        .zip(&hermite)
        .map(|(&left, &right)| left * right)
        .sum::<f64>();
    let rhs = density
        .iter()
        .zip(&reverse)
        .map(|(&left, &right)| left * right)
        .sum::<f64>();
    assert!((lhs - rhs).abs() <= 2.0e-14, "{lhs:e} != {rhs:e}");
}

/// Source pair:
/// `ref/gpu4pyscf/gpu4pyscf/lib/gvhf-md/contract_int3c2e.cu::{_dot_Et,_dot_aux}`.
#[test]
fn neutral_md_auxiliary_et_keeps_source_phase_and_adjoint() {
    let et = integral::engine::md_eri::AuxiliaryEt::new(1, 0.5, 1.0);
    let forward = et.cartesian_to_hermite(&[1.0, 0.0, 0.0]);
    let tx = integral::engine::md_eri::hermite_components(1)
        .iter()
        .position(|power| *power == [1, 0, 0])
        .expect("x Hermite component");
    assert_eq!(forward[tx], -1.0);
    assert_eq!(et.hermite_to_cartesian(&forward)[0], 1.0);
}

/// Source pair:
/// `ref/gpu4pyscf/gpu4pyscf/lib/gvhf-md/contract_int3c2e.cu::iter_Rt_n`.
#[test]
fn neutral_md_coulomb_order_two_matches_source_recurrence() {
    let theta = 0.71;
    let pq = [0.3, -0.4, 0.2];
    let prefactor = -1.17;
    let graph = integral::engine::md_eri::HermiteCoulomb::new(2);
    let actual = graph.evaluate(theta, pq, prefactor);
    let mut boys = vec![0.0; 3];
    integral::math::boys::boys_array(
        2,
        theta * pq.iter().map(|value| value * value).sum::<f64>(),
        &mut boys,
    );
    let gamma0 = prefactor * boys[0];
    let gamma1 = prefactor * (-2.0 * theta) * boys[1];
    let gamma2 = prefactor * (-2.0 * theta).powi(2) * boys[2];
    let [x, y, z] = pq;
    let expected = [
        gamma0,
        z * gamma1,
        z * z * gamma2 + gamma1,
        y * gamma1,
        y * z * gamma2,
        y * y * gamma2 + gamma1,
        x * gamma1,
        x * z * gamma2,
        x * y * gamma2,
        x * x * gamma2 + gamma1,
    ];
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 2.0e-15,
            "R[{index}] {actual:e} != {expected:e}"
        );
    }
}

/// Source pair:
/// `ref/gpu4pyscf/gpu4pyscf/lib/gvhf-md/contract_int3c2e.cu::iter_Rt_n`.
#[test]
fn neutral_md_coulomb_batch4_matches_four_source_recurrences() {
    let theta = [0.71, 0.19, 1.37, 0.43];
    let pq = [
        [0.3, -0.4, 0.2],
        [-0.8, 0.1, 0.6],
        [0.05, 0.9, -0.7],
        [1.2, -0.2, 0.4],
    ];
    let prefactor = [-1.17, 0.51, 2.03, -0.22];
    let graph = integral::engine::md_eri::HermiteCoulomb::new(5);
    let mut actual = Vec::new();
    let mut workspace = Vec::new();
    let mut gamma = Vec::new();
    graph.evaluate4_into(
        theta,
        pq,
        prefactor,
        &mut actual,
        &mut workspace,
        &mut gamma,
    );

    for lane in 0..4 {
        let expected = graph.evaluate(theta[lane], pq[lane], prefactor[lane]);
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                actual[lane], expected,
                "lane {lane} R[{index}] {} != {expected}",
                actual[lane]
            );
        }
    }
}

/// Source pair:
/// `ref/gpu4pyscf/gpu4pyscf/df/tests/test_df_int3c2e.py::test_int3c2e_1`.
#[test]
fn neutral_md_primitive_three_center_block_matches_os_hgp() {
    let orbital = Shell::new(2, [0.2, -0.3, 0.5], vec![0.7], vec![1.3]).expect("source d shell");
    let auxiliary =
        Shell::new(2, [-0.4, 0.8, -0.1], vec![0.9], vec![-0.6]).expect("source auxiliary d shell");
    let main = Basis::new(vec![orbital.clone()]);
    let fitting = Basis::new(vec![auxiliary.clone()]);
    let expected = Eri3cBuilder::with_engine(&main, &fitting, Engine::OsHgp).build();
    let actual = integral::engine::md_eri::primitive_three_center_cartesian(
        2,
        2,
        2,
        orbital.exponents()[0],
        orbital.exponents()[0],
        auxiliary.exponents()[0],
        orbital.center(),
        orbital.center(),
        auxiliary.center(),
        orbital.primitive_coeff(0),
        orbital.primitive_coeff(0),
        auxiliary.primitive_coeff(0),
    );
    assert_eq!(actual.len(), expected.len());
    let peak = expected
        .iter()
        .fold(0.0_f64, |value, &next| value.max(next.abs()));
    for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 2.0e-12 * peak.max(1.0),
            "three-center value {index}: {actual:e} != {expected:e}"
        );
    }
}

/// A MOLOPT-shaped basis on the streamed zero-cache route: several
/// contraction columns per angular momentum sharing one exponent list on one
/// center - exactly the expanded general-contraction structure the
/// run-sharing path collapses into one VRR sweep per column group. Both
/// passes must match the materialized full-tensor reference, which never
/// uses runs, so this exercises the run detection, the envelope pair lists,
/// the pass-1 combined-weight extraction, and the pass-2 per-column
/// extraction end to end (including a reversed-orientation run, since the
/// p columns pair against the s row with l(j) > l(i)).
#[test]
fn rij_streaming_general_contraction_runs_match_full_tensor() {
    let shared = vec![2.3, 0.9, 0.35, 0.13];
    let center_a = [0.0, 0.0, 0.0];
    let center_b = [0.8, -0.4, 0.5];
    let main = Basis::new(vec![
        // Center A: one 4-primitive block expanded into 2 s + 2 p + 1 d
        // columns, the DZVP-MOLOPT shape.
        Shell::new(0, center_a, shared.clone(), vec![0.7, -0.35, 0.9, 0.2]).unwrap(),
        Shell::new(0, center_a, shared.clone(), vec![-0.1, 0.8, -0.4, 1.1]).unwrap(),
        Shell::new(1, center_a, shared.clone(), vec![0.5, 0.6, -0.2, 0.3]).unwrap(),
        Shell::new(1, center_a, shared.clone(), vec![0.9, -0.3, 0.7, -0.6]).unwrap(),
        Shell::new_spherical(2, center_a, shared.clone(), vec![0.4, 0.8, 0.15, -0.25]).unwrap(),
        // Center B: a segmented s so non-run pairs interleave with runs.
        Shell::new(0, center_b, vec![1.1, 0.4], vec![0.6, 0.5]).unwrap(),
    ]);
    let aux = Basis::new(vec![
        Shell::new(0, center_a, vec![2.1], vec![1.0]).unwrap(),
        Shell::new(1, center_a, vec![1.3], vec![1.0]).unwrap(),
        Shell::new_spherical(2, center_b, vec![0.8], vec![1.0]).unwrap(),
        Shell::new(0, center_b, vec![1.9, 0.7], vec![0.4, 0.8]).unwrap(),
        Shell::new(1, center_b, vec![0.6], vec![1.0]).unwrap(),
    ]);
    let builder = main.eri_3c_builder(&aux);
    let factor = aux
        .factor_coulomb_metric_with_regularization(MetricRegularization::default())
        .expect("general-contraction auxiliary metric factor");
    let q = main.schwarz_bounds();
    let qp = aux.schwarz_aux_bounds();
    for symmetric in [true, false] {
        let density = rij_test_density(main.nao(), symmetric);
        let packed_density = pack_density_s2ij(&density, main.nao(), 1);
        let want = full_tensor_packed_j(&builder, &factor, &packed_density, 1);
        let (got, _) = builder
            .density_fitted_coulomb_packed_streaming(&packed_density, 1, &factor, &q, &qp, 0.0, 0)
            .expect("general-contraction streamed RI-J");
        assert_peak_close(
            &got,
            &want,
            1.0e-11,
            if symmetric {
                "general-contraction runs, symmetric density"
            } else {
                "general-contraction runs, nonsymmetric density"
            },
        );
    }
}

#[test]
fn erfc_kernel_parity() {
    let main = Basis::new(vec![
        Shell::new_spherical(0, [0.0, 0.0, 0.0], vec![2.4, 0.55], vec![0.6, 0.5]).unwrap(),
        Shell::new_spherical(2, [0.0, 0.0, 0.0], vec![0.9, 0.3], vec![0.7, 0.4]).unwrap(),
        Shell::new_spherical(1, [1.3, -0.4, 0.2], vec![1.2, 0.25], vec![0.65, 0.45]).unwrap(),
        Shell::new_spherical(3, [1.3, -0.4, 0.2], vec![0.75], vec![1.0]).unwrap(),
    ]);
    let aux = Basis::new(vec![
        Shell::new_spherical(2, [0.0, 0.0, 0.0], vec![1.1, 0.35], vec![0.6, 0.5]).unwrap(),
        Shell::new_spherical(4, [0.5, 0.3, -0.6], vec![0.85, 0.28], vec![0.55, 0.6]).unwrap(),
    ]);
    let omega = 0.3;
    let k_coul = integral::EriKernel::Coulomb;
    let k_erf = integral::EriKernel::Erf { omega };
    let k_erfc = integral::EriKernel::Erfc { omega };

    for ish in 0..main.shells().len() {
        for jsh in 0..main.shells().len() {
            for psh in 0..aux.shells().len() {
                let full = main.eri_3c_block_kernel(&aux, ish, jsh, psh, k_coul);
                let lr = main.eri_3c_block_kernel(&aux, ish, jsh, psh, k_erf);
                let sr = main.eri_3c_block_kernel(&aux, ish, jsh, psh, k_erfc);
                let want: Vec<f64> = full.iter().zip(&lr).map(|(a, b)| a - b).collect();
                assert_peak_close(&sr, &want, 1.0e-12, "3c erfc value");

                let f1 = main.ri_3c_shell_first(&aux, [ish, jsh, psh], k_coul).unwrap();
                let l1 = main.ri_3c_shell_first(&aux, [ish, jsh, psh], k_erf).unwrap();
                let s1 = main.ri_3c_shell_first(&aux, [ish, jsh, psh], k_erfc).unwrap();
                for side in 0..3 {
                    for axis in 0..3 {
                        let w1: Vec<f64> = f1[side][axis]
                            .iter()
                            .zip(&l1[side][axis])
                            .map(|(a, b)| a - b)
                            .collect();
                        assert_peak_close(&s1[side][axis], &w1, 1.0e-12, "3c erfc first");
                    }
                }

                let weights: Vec<f64> = (0..full.len())
                    .map(|k| 0.13 * ((k as f64 * 0.7).sin()))
                    .collect();
                let f2 = main
                    .ri_3c_shell_second(&aux, [ish, jsh, psh], &weights, k_coul)
                    .unwrap();
                let l2 = main
                    .ri_3c_shell_second(&aux, [ish, jsh, psh], &weights, k_erf)
                    .unwrap();
                let s2 = main
                    .ri_3c_shell_second(&aux, [ish, jsh, psh], &weights, k_erfc)
                    .unwrap();
                let w2: Vec<f64> = f2.iter().zip(&l2).map(|(a, b)| a - b).collect();
                assert_peak_close(&s2, &w2, 1.0e-11, "3c erfc second");
            }
        }
    }

    let m_full = aux.eri_2c_kernel(k_coul);
    let m_lr = aux.eri_2c_kernel(k_erf);
    let m_sr = aux.eri_2c_kernel(k_erfc);
    let m_want: Vec<f64> = m_full.iter().zip(&m_lr).map(|(a, b)| a - b).collect();
    assert_peak_close(&m_sr, &m_want, 1.0e-12, "2c erfc metric");

    let mf1 = aux.ri_2c_shell_first(&aux, [0, 1], k_coul).unwrap();
    let ml1 = aux.ri_2c_shell_first(&aux, [0, 1], k_erf).unwrap();
    let ms1 = aux.ri_2c_shell_first(&aux, [0, 1], k_erfc).unwrap();
    for side in 0..2 {
        for axis in 0..3 {
            let mw1: Vec<f64> = mf1[side][axis]
                .iter()
                .zip(&ml1[side][axis])
                .map(|(a, b)| a - b)
                .collect();
            assert_peak_close(&ms1[side][axis], &mw1, 1.0e-12, "2c erfc first");
        }
    }
    let mw: Vec<f64> = (0..aux.shells()[0].n_func() * aux.shells()[1].n_func())
        .map(|k| -0.2 + 0.05 * k as f64)
        .collect();
    let mf2 = aux.ri_2c_shell_second(&aux, [0, 1], &mw, k_coul).unwrap();
    let ml2 = aux.ri_2c_shell_second(&aux, [0, 1], &mw, k_erf).unwrap();
    let ms2 = aux.ri_2c_shell_second(&aux, [0, 1], &mw, k_erfc).unwrap();
    let mw2: Vec<f64> = mf2.iter().zip(&ml2).map(|(a, b)| a - b).collect();
    assert_peak_close(&ms2, &mw2, 1.0e-11, "2c erfc second");
}
