use nalgebra::DMatrix;
use tb::xtb::revgxtb::{RevGxtbResponse, StableResponseCompression};
fn vec(a: &DMatrix<f64>) -> Vec<f64> {
    (0..a.nrows())
        .flat_map(|i| (0..a.ncols()).map(move |j| a[(i, j)]))
        .collect()
}
fn full(k: &[f64], b: &[f64], a: &[f64], n: usize) -> (f64, Vec<f64>, Vec<f64>) {
    let d = a.len();
    let g: Vec<_> = b
        .chunks_exact(d)
        .map(|r| r.iter().zip(a).map(|(b, a)| b * a).sum())
        .collect();
    let min = RevGxtbResponse::new(0., g, k.to_vec())
        .unwrap()
        .minimum()
        .unwrap();
    assert_eq!(min.coordinates.len(), n);
    let derivative = (0..d)
        .map(|j| (0..n).map(|i| b[i * d + j] * min.coordinates[i]).sum())
        .collect();
    (min.relaxation_hartree, min.coordinates, derivative)
}
#[test]
fn physical_tail_bounds_and_exact_amplitude_derivatives() {
    let k = [1., 0., 0., 0., 4., 0., 0., 0., 9.];
    let b = [3., 0., 0., 0., 0.2, 0., 0., 0., 0.003];
    let c = StableResponseCompression::new(3, 3, &k, &b, 0.010002).unwrap();
    assert_eq!(c.rank(), 1);
    assert!((c.discarded_norm_squared() - 0.010001).abs() < 1e-14);
    for a in [[1., 0.2, -0.4], [0., 2., 3.], [-0.3, 0.1, 0.7]] {
        let mut w = vec![0.; c.rank()];
        let mut g = [0.; 3];
        let e = c.evaluate_into(&a, &mut w, &mut g).unwrap();
        let (exact, _, eg) = full(&k, &b, &a, 3);
        let delta = e.relaxation_hartree - exact;
        assert!(delta >= -1e-13 && delta <= e.quadratic_energy_tail_bound + 1e-13);
        let dg = g
            .iter()
            .zip(&eg)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(dg <= e.amplitude_gradient_tail_bound + 1e-13);
        let mut q = [0.; 3];
        c.reconstruct_into(&w, &mut q).unwrap();
        let forcing: Vec<_> = b
            .chunks_exact(3)
            .map(|r| r.iter().zip(a).map(|(x, y)| x * y).sum::<f64>())
            .collect();
        let scalar = RevGxtbResponse::new(0., forcing, k.to_vec())
            .unwrap()
            .energy_gradient(&q, &mut [0.; 3])
            .unwrap();
        assert!((scalar - e.relaxation_hartree).abs() < 1e-13);
        for j in 0..3 {
            let mut ap = a;
            let mut am = a;
            ap[j] += 1e-5;
            am[j] -= 1e-5;
            let ep = c
                .evaluate_into(&ap, &mut w, &mut [0.; 3])
                .unwrap()
                .relaxation_hartree;
            let em = c
                .evaluate_into(&am, &mut w, &mut [0.; 3])
                .unwrap()
                .relaxation_hartree;
            assert!(((ep - em) / 2e-5 - g[j]).abs() < 1e-9);
        }
    }
}
#[test]
fn physical_response_is_invariant_under_external_coordinate_rotation() {
    let k = DMatrix::from_row_slice(3, 3, &[4., 0.3, 0.1, 0.3, 2., 0.2, 0.1, 0.2, 3.]);
    let b = DMatrix::from_row_slice(3, 2, &[1., -0.2, 0.3, 0.7, -0.5, 0.1]);
    let t = 0.73_f64;
    let r = DMatrix::from_row_slice(
        3,
        3,
        &[t.cos(), -t.sin(), 0., t.sin(), t.cos(), 0., 0., 0., 1.],
    );
    let kr = r.transpose() * &k * &r;
    let br = r.transpose() * &b;
    let ca = StableResponseCompression::new(3, 2, &vec(&k), &vec(&b), 1e-14).unwrap();
    let cb = StableResponseCompression::new(3, 2, &vec(&kr), &vec(&br), 1e-14).unwrap();
    assert_eq!(ca.rank(), 2);
    assert_eq!(cb.rank(), 2);
    let a = [0.2, -0.7];
    let mut wa = vec![0.; 2];
    let mut wb = vec![0.; 2];
    let mut ga = [0.; 2];
    let mut gb = [0.; 2];
    let ea = ca.evaluate_into(&a, &mut wa, &mut ga).unwrap();
    let eb = cb.evaluate_into(&a, &mut wb, &mut gb).unwrap();
    assert!((ea.relaxation_hartree - eb.relaxation_hartree).abs() < 2e-14);
    assert!(ga.iter().zip(gb).all(|(a, b)| (a - b).abs() < 2e-14));
    let mut qa = [0.; 3];
    let mut qb = [0.; 3];
    ca.reconstruct_into(&wa, &mut qa).unwrap();
    cb.reconstruct_into(&wb, &mut qb).unwrap();
    for i in 0..3 {
        assert!((qa[i] - (0..3).map(|j| r[(i, j)] * qb[j]).sum::<f64>()).abs() < 2e-14);
    }
}
#[test]
fn strict_domains_inactive_forcing_and_zero_budget() {
    for value in [-1., 0., 1e-20, f64::NAN] {
        assert!(StableResponseCompression::new(1, 1, &[value], &[1.], 0.).is_err());
    }
    assert!(StableResponseCompression::new(2, 1, &[1., 0.1, 0.2, 2.], &[1., 1.], 0.).is_err());
    assert!(StableResponseCompression::new(2, 1, &[1., 0., 0., 2.], &[1.], 0.).is_err());
    let zero = StableResponseCompression::new(2, 1, &[1., 0., 0., 2.], &[0., 0.], 0.).unwrap();
    assert_eq!(zero.rank(), 0);
    let mut g = [1.];
    let e = zero.evaluate_into(&[3.], &mut [], &mut g).unwrap();
    assert_eq!(e.relaxation_hartree, 0.);
    assert_eq!(g, [0.]);
    let mut q = [1., 1.];
    zero.reconstruct_into(&[], &mut q).unwrap();
    assert_eq!(q, [0., 0.]);
    assert!(zero
        .evaluate_into(&[f64::INFINITY], &mut [], &mut g)
        .is_err());
    let c =
        StableResponseCompression::new(2, 2, &[2., 0., 0., 3.], &[1., 0.2, -0.3, 0.7], 0.).unwrap();
    let mut w = vec![0.; c.rank()];
    let mut g = [0.; 2];
    let a = [0.5, -0.7];
    let e = c.evaluate_into(&a, &mut w, &mut g).unwrap();
    let (ef, qf, gf) = full(&[2., 0., 0., 3.], &[1., 0.2, -0.3, 0.7], &a, 2);
    assert!((e.relaxation_hartree - ef).abs() < 2e-14);
    c.reconstruct_into(&w, &mut q).unwrap();
    assert!(q.iter().zip(qf).all(|(a, b)| (a - b).abs() < 2e-14));
    assert!(g.iter().zip(gf).all(|(a, b)| (a - b).abs() < 2e-14));
}

#[test]
fn effective_curvature_requires_inverse_schur_matching() {
    let effective = RevGxtbResponse::new(-1., vec![0.3], vec![2.]).unwrap();
    // Treating an effective A=2 as a bare H_PP produces A-C^T K^-1 C=1.75.
    let naive = RevGxtbResponse::new(-1., vec![0.3, 0.5], vec![2., 1., 1., 4.]).unwrap();
    let naive = naive.downfold_stable(&[0]).unwrap();
    // Complete the square: add g_Q^T K^-1 g_Q/2, C^T K^-1 g_Q
    // and C^T K^-1 C to the anchor, retained gradient and curvature.
    // This is an algebraic test; no molecular parameter is fitted or changed.
    let lifted = RevGxtbResponse::new(
        -1. + 0.5 * 0.5 * 0.5 / 4.,
        vec![0.3 + 0.5 / 4., 0.5],
        vec![2. + 1. / 4., 1., 1., 4.],
    )
    .unwrap();
    let lifted = lifted.downfold_stable(&[0]).unwrap();
    for p in [-0.3, 0., 0.7] {
        let mut g = [0.];
        let mut gl = [0.];
        let e = effective.energy_gradient(&[p], &mut g).unwrap();
        let el = lifted.reduced().energy_gradient(&[p], &mut gl).unwrap();
        assert!((e - el).abs() < 1e-14);
        assert!((g[0] - gl[0]).abs() < 1e-14);
    }
    let mut a = [0.];
    let mut b = [0.];
    naive.reduced().energy_gradient(&[0.], &mut a).unwrap();
    naive.reduced().energy_gradient(&[1.], &mut b).unwrap();
    assert!((b[0] - a[0] - 1.75).abs() < 1e-14);
}
