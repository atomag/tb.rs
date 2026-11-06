use super::*;

// Independent ordered scalar equations from Vydrov/Van Voorhis,
// JCP 133, 244103 (2010), Eqs. (2), (13), (18)-(21).
fn scalar_reference(coords: &[[f64; 3]], weights: &[f64], rho: &[f64], sigma: &[f64]) -> Vv10Output {
    let params = Vv10Parameters::WB97M_V;
    let beta = (3.0 / params.b.powi(2)).powf(0.75) / 32.0;
    let kfactor = params.b * 1.5 * PI * (9.0 * PI).powf(-1.0 / 6.0);
    let n = coords.len();
    let mut out = Vv10Output { energy: 0.0, exc: vec![0.0; n], vrho: vec![0.0; n], vsigma: vec![0.0; n] };
    for i in 0..n {
        if rho[i] < params.density_threshold || weights[i] == 0.0 { continue; }
        let gap_i = params.c * sigma[i].powi(2) / rho[i].powi(4);
        let omega_i = (gap_i + 4.0 * PI * rho[i] / 3.0).sqrt();
        let kappa_i = kfactor * rho[i].powf(1.0 / 6.0);
        let mut phi = 0.0;
        let mut du = 0.0;
        let mut dw = 0.0;
        for j in 0..n {
            if rho[j] < params.density_threshold || weights[j] == 0.0 { continue; }
            let gap_j = params.c * sigma[j].powi(2) / rho[j].powi(4);
            let omega_j = (gap_j + 4.0 * PI * rho[j] / 3.0).sqrt();
            let kappa_j = kfactor * rho[j].powf(1.0 / 6.0);
            let r2: f64 = (0..3).map(|k| (coords[i][k] - coords[j][k]).powi(2)).sum();
            let g = omega_i * r2 + kappa_i;
            let gp = omega_j * r2 + kappa_j;
            let term = -1.5 * weights[j] * rho[j] / (g * gp * (g + gp));
            phi += term;
            du -= term * (1.0 / g + 1.0 / (g + gp));
            dw -= term * (1.0 / g + 1.0 / (g + gp)) * r2;
        }
        let rho_domega = (2.0 * PI * rho[i] / 3.0 - 2.0 * gap_i) / omega_i;
        let rho_dsigma = params.c * sigma[i] / (rho[i].powi(3) * omega_i);
        out.exc[i] = beta + 0.5 * phi;
        out.vrho[i] = beta + phi + du * kappa_i / 6.0 + dw * rho_domega;
        out.vsigma[i] = dw * rho_dsigma;
        out.energy += weights[i] * rho[i] * out.exc[i];
    }
    out
}

fn fixture(n: usize, signed: bool) -> (Vec<[f64; 3]>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let coords = (0..n).map(|i| {
        let t = i as f64;
        [3.0 * (t * 0.73).sin(), 2.0 * (t * 0.37).cos(), 1.5 * (t * 0.19).sin()]
    }).collect();
    let weights = (0..n).map(|i| {
        let w = 0.02 + 0.005 * ((i as f64) * 0.17).sin();
        if signed && i % 7 == 0 { -w } else { w }
    }).collect();
    let rho: Vec<_> = (0..n).map(|i| 0.04 + 0.08 * (((i as f64) * 0.29).sin() + 1.0)).collect();
    let sigma = (0..n).map(|i| rho[i] * rho[i] * (0.2 + 0.15 * ((i as f64) * 0.41).cos())).collect();
    (coords, weights, rho, sigma)
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
        "actual={actual:.17e}, expected={expected:.17e}, error={:.3e}", (actual - expected).abs());
}

#[test]
fn vv10_symmetric_pairs_match_independent_scalar_equations() {
    for n in [0, 1, 3, 31, 33, 65, 129, 513] {
        let (coords, weights, rho, sigma) = fixture(n, true);
        let (actual, stats) = Vv10Plan::new(&coords).unwrap()
            .evaluate(Vv10Parameters::WB97M_V, 0.0, &weights, &rho, &sigma).unwrap();
        let reference = scalar_reference(&coords, &weights, &rho, &sigma);
        close(actual.energy, reference.energy, 2.0e-14);
        assert_eq!(stats.evaluated_pairs, (n * n) as u64);
        for i in 0..n {
            close(actual.exc[i], reference.exc[i], 2.0e-14);
            close(actual.vrho[i], reference.vrho[i], 2.0e-14);
            close(actual.vsigma[i], reference.vsigma[i], 2.0e-14);
        }
    }
}

#[test]
fn vv10_diagonal_has_single_self_pair_with_signed_weight() {
    let params = Vv10Parameters::WB97M_V;
    let beta = (3.0 / params.b.powi(2)).powf(0.75) / 32.0;
    let rho = 0.18_f64;
    let kappa = params.b * 1.5 * PI * (9.0 * PI).powf(-1.0 / 6.0) * rho.powf(1.0 / 6.0);
    for weight in [-0.7, 0.7] {
        let (out, stats) = Vv10Plan::new(&[[0.0; 3]]).unwrap()
            .evaluate(params, 0.0, &[weight], &[rho], &[0.025]).unwrap();
        let m = weight * rho;
        close(out.energy, beta * m - 3.0 * m * m / (8.0 * kappa.powi(3)), 1.0e-16);
        close(out.vrho[0], beta - 9.0 * m / (16.0 * kappa.powi(3)), 1.0e-16);
        assert_eq!(out.vsigma[0], 0.0);
        assert_eq!(stats.evaluated_pairs, 1);
    }
}

#[test]
fn vv10_symmetric_potentials_differentiate_the_discrete_scalar() {
    let (coords, weights, rho, sigma) = fixture(65, true);
    let plan = Vv10Plan::new(&coords).unwrap();
    let energy = |r: &[f64], s: &[f64]| plan.evaluate(Vv10Parameters::WB97M_V, 0.0, &weights, r, s).unwrap().0.energy;
    let (out, _) = plan.evaluate(Vv10Parameters::WB97M_V, 0.0, &weights, &rho, &sigma).unwrap();
    for i in [0, 1, 32, 63, 64] {
        let h = 1.0e-4 * rho[i];
        let mut plus = rho.clone();
        let mut minus = rho.clone();
        plus[i] += h; minus[i] -= h;
        close((energy(&plus, &sigma) - energy(&minus, &sigma)) / (2.0 * h),
            weights[i] * out.vrho[i], 2.0e-10);
        let h = 1.0e-4 * sigma[i];
        let mut plus = sigma.clone();
        let mut minus = sigma.clone();
        plus[i] += h; minus[i] -= h;
        close((energy(&rho, &plus) - energy(&rho, &minus)) / (2.0 * h),
            weights[i] * out.vsigma[i], 2.0e-10);
    }
}

#[test]
fn vv10_parallel_reduction_is_repeatable_and_permutation_invariant() {
    let (mut coords, mut weights, mut rho, mut sigma) = fixture(513, true);
    let plan = Vv10Plan::new(&coords).unwrap();
    let a = plan.evaluate(Vv10Parameters::WB97M_V, 0.0, &weights, &rho, &sigma).unwrap().0;
    let repeat = plan.evaluate(Vv10Parameters::WB97M_V, 0.0, &weights, &rho, &sigma).unwrap().0;
    assert_eq!(a.energy.to_bits(), repeat.energy.to_bits());
    assert_eq!(a.vrho, repeat.vrho);
    assert_eq!(a.vsigma, repeat.vsigma);
    coords.reverse(); weights.reverse(); rho.reverse(); sigma.reverse();
    let b = Vv10Plan::new(&coords).unwrap()
        .evaluate(Vv10Parameters::WB97M_V, 0.0, &weights, &rho, &sigma).unwrap().0;
    close(a.energy, b.energy, 2.0e-14);
    for i in 0..coords.len() {
        close(a.vrho[i], b.vrho[coords.len() - 1 - i], 2.0e-14);
        close(a.vsigma[i], b.vsigma[coords.len() - 1 - i], 2.0e-14);
    }
}

#[test]
fn vv10_screening_bounds_cover_both_directions() {
    let (mut coords, weights, rho, sigma) = fixture(64, true);
    for (i, r) in coords.iter_mut().enumerate() {
        r[0] *= 0.01; r[1] *= 0.01; r[2] *= 0.01;
        if i >= 32 { r[0] += 1000.0; }
    }
    let plan = Vv10Plan::new(&coords).unwrap();
    let reference = scalar_reference(&coords, &weights, &rho, &sigma);
    let (screened, stats) = plan.evaluate(Vv10Parameters::WB97M_V, 1.0e-10, &weights, &rho, &sigma).unwrap();
    assert!(stats.omitted_pairs > 0);
    assert_eq!(stats.evaluated_pairs + stats.omitted_pairs, 64 * 64);
    assert!((screened.energy - reference.energy).abs() <= stats.energy_error_bound + 2.0e-17);
    for i in 0..coords.len() {
        assert!((screened.vrho[i] - reference.vrho[i]).abs() <= stats.vrho_error_bound + 2.0e-17);
        assert!((screened.vsigma[i] - reference.vsigma[i]).abs() <= stats.vsigma_error_bound + 2.0e-17);
    }
}

#[test]
fn vv10_zero_weight_is_omitted_and_negative_weight_is_retained() {
    let (coords, mut weights, rho, sigma) = fixture(33, true);
    weights[2] = 0.0;
    let (out, stats) = Vv10Plan::new(&coords).unwrap()
        .evaluate(Vv10Parameters::WB97M_V, 0.0, &weights, &rho, &sigma).unwrap();
    let reference = scalar_reference(&coords, &weights, &rho, &sigma);
    close(out.energy, reference.energy, 2.0e-14);
    assert_eq!(stats.active_points, 32);
    assert_eq!(stats.evaluated_pairs, 32 * 32);
    assert_eq!(out.exc[2], 0.0);
    assert_eq!(out.vrho[2], 0.0);
    assert_eq!(out.vsigma[2], 0.0);
}

#[test]
fn vv10_four_lane_reciprocals_keep_large_separations_finite() {
    let p = Point { position: [0.0; 3], rho: 0.2, sigma: 0.0, weighted_rho: 0.2,
        omega: 1.0, omega_gap_squared: 0.0, kappa: 0.5 };
    let others: Vec<_> = (1..=4).map(|i| Point {
        position: [1.0e20 * i as f64, 0.0, 0.0], omega: 0.5 * i as f64, ..p
    }).collect();
    let q = Lanes4::new(&others);
    let actual = pair4(&p, &q);
    for lane in 0..4 {
        let g = p.omega * actual.r2[lane] + p.kappa;
        let gp = q.omega[lane] * actual.r2[lane] + q.kappa[lane];
        let d = (1.0 / g) / gp / (g + gp);
        assert!(actual.kernel[lane] > 0.0 && actual.left[lane] > 0.0 && actual.right[lane] > 0.0);
        close(actual.kernel[lane] / d, 1.0, 2.0e-14);
        close(actual.left[lane] / (d * (1.0 / g + 1.0 / (g + gp))), 1.0, 2.0e-14);
        close(actual.right[lane] / (d * (1.0 / gp + 1.0 / (g + gp))), 1.0, 2.0e-14);
    }
}

#[test]
#[ignore = "opt-in isolated CPU kernel timing; run serially"]
fn benchmark_vv10_pair_kernel() {
    use std::hint::black_box;
    use std::time::Instant;
    let n: usize = std::env::var("CTB_VV10_BENCH_POINTS").unwrap_or_else(|_| "11140".into()).parse().unwrap();
    let repeats: usize = std::env::var("CTB_VV10_BENCH_REPEATS").unwrap_or_else(|_| "5".into()).parse().unwrap();
    let (coords, weights, rho, sigma) = fixture(n, false);
    let plan = Vv10Plan::new(&coords).unwrap();
    for _ in 0..2 { black_box(plan.evaluate(Vv10Parameters::WB97M_V, 1.0e-10, &weights, &rho, &sigma).unwrap()); }
    let start = Instant::now();
    let mut energy = 0.0;
    let mut stats = Vv10Diagnostics::default();
    for _ in 0..repeats {
        let (out, s) = black_box(plan.evaluate(Vv10Parameters::WB97M_V, 1.0e-10, &weights, &rho, &sigma).unwrap());
        energy = out.energy; stats = s;
    }
    println!("VV10_BENCH {{\"points\":{},\"repeats\":{},\"ms_per_evaluation\":{:.9},\"energy\":{:.17},\"active_points\":{},\"evaluated_pairs\":{},\"omitted_pairs\":{}}}",
        n, repeats, start.elapsed().as_secs_f64() * 1000.0 / repeats as f64, energy,
        stats.active_points, stats.evaluated_pairs, stats.omitted_pairs);
}
