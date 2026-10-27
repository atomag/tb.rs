// Independent Ewald splitting invariant at deliberately overconverged support.
// B_alpha=erfc(alpha*r)/r, K_alpha=(4*pi/V) sum_G exp(-G²/(4alpha²))*cos(G.r)/G².
// The direct kernels implement SD=-grad B, DD=-Hess B, SQ=Hess B/3.
// Reciprocal complements must implement the same differential operators.
fn alpha_probe_translations(lattice: &Matrix3<f64>, extent: isize) -> Array2<f64> {
    let mut points = Vec::new();
    for i in -extent..=extent {
        for j in -extent..=extent {
            for k in -extent..=extent {
                let v = lattice * nalgebra::Vector3::new(i as f64, j as f64, k as f64);
                points.push(v);
            }
        }
    }
    Array2::from_shape_fn((3, points.len()), |(r, c)| points[c][r])
}
fn alpha_probe_components(alpha: f64, rij: [f64; 3], extent: isize) -> Vec<f64> {
    let lattice = Matrix3::new(11.0, 0.7, -0.2, 0.0, 12.0, 0.4, 0.0, 0.0, 13.0);
    let volume = lattice.determinant();
    let direct = alpha_probe_translations(&lattice, extent);
    let reciprocal_lattice = TWO_PI * lattice.try_inverse().unwrap().transpose();
    let reciprocal = alpha_probe_translations(&reciprocal_lattice, 2 * extent);
    let (ds, dd, dq) =
        amat_sdq_dir_3d_with_pair_damping(rij, 1.0, alpha, &direct, 1.0, 1.0, &mut |_, _| {
            (1.0, 1.0)
        });
    let (rs, rd, rq) = gxtb_amat_sdq_rec_3d(
        rij,
        volume,
        alpha,
        &reciprocal,
        GxtbPeriodicMultipoleDerivativeConvention::Variational,
    );
    let mut out = Vec::new();
    out.extend((0..3).map(|k| ds[k] + rs[k]));
    for k in 0..3 {
        for l in 0..3 {
            out.push(dd[k][l] + rd[k][l]);
        }
    }
    out.extend((0..6).map(|k| dq[k] + rq[k]));
    if rij.iter().all(|x| *x == 0.0) {
        for k in 0..3 {
            out[3 + 3 * k + k] -= 4.0 * alpha.powi(3) / (3.0 * SQRT_PI);
        }
        for k in [0, 2, 5] {
            out[12 + k] += 4.0 * alpha.powi(3) / (9.0 * SQRT_PI);
        }
    }
    out
}
#[test]
fn periodic_multipole_ewald_alpha_invariance() {
    for rij in [[1.1, -0.7, 2.3], [0.0, 0.0, 0.0]] {
        let a = alpha_probe_components(0.21875, rij, 4);
        let b = alpha_probe_components(0.3125, rij, 4);
        let a_wide = alpha_probe_components(0.21875, rij, 5);
        let b_wide = alpha_probe_components(0.3125, rij, 5);
        let support = a
            .iter()
            .zip(&a_wide)
            .chain(b.iter().zip(&b_wide))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        let delta = (0..18).map(|k| (a[k] - b[k]).abs()).collect::<Vec<_>>();
        println!("alpha oracle rij={rij:?} support_delta={support:e} rank_deltas={delta:?}");
        assert!(support < 1e-12, "support not converged: {support:e}");
        assert!(
            delta.iter().all(|x| *x < 1e-10),
            "splitting-dependent operator: {delta:?}"
        );
    }
}

#[test]
fn periodic_multipole_reciprocal_matches_scalar_derivatives() {
    let lattice = Matrix3::new(11.0, 0.7, -0.2, 0.0, 12.0, 0.4, 0.0, 0.0, 13.0);
    let volume = lattice.determinant();
    let reciprocal =
        alpha_probe_translations(&(TWO_PI * lattice.try_inverse().unwrap().transpose()), 8);
    let alpha: f64 = 0.3125;
    let x = [1.1, -0.7, 2.3];
    let scalar = |r: [f64; 3]| {
        let mut value = 0.0;
        for i in 0..reciprocal.ncols() {
            let g = [reciprocal[[0, i]], reciprocal[[1, i]], reciprocal[[2, i]]];
            let g2 = dot3(g, g);
            if g2 < EPS {
                continue;
            }
            value +=
                (4.0 * PI / volume) * (-g2 / (4.0 * alpha * alpha)).exp() * dot3(g, r).cos() / g2;
        }
        value
    };
    let (sd, dd, sq) = gxtb_amat_sdq_rec_3d(
        x,
        volume,
        alpha,
        &reciprocal,
        GxtbPeriodicMultipoleDerivativeConvention::Variational,
    );
    let h = 1e-3;
    let center = scalar(x);
    let qidx = [[0, 1, 3], [1, 2, 4], [3, 4, 5]];
    for a in 0..3 {
        let mut plus = x;
        plus[a] += h;
        let mut minus = x;
        minus[a] -= h;
        let grad = (scalar(plus) - scalar(minus)) / (2.0 * h);
        assert!(
            (sd[a] + grad).abs() < 2e-8,
            "SD axis{a} native={} scalar={}",
            sd[a],
            -grad
        );
        for b in 0..3 {
            let second = if a == b {
                (scalar(plus) - 2.0 * center + scalar(minus)) / (h * h)
            } else {
                let mut pp = x;
                pp[a] += h;
                pp[b] += h;
                let mut pm = x;
                pm[a] += h;
                pm[b] -= h;
                let mut mp = x;
                mp[a] -= h;
                mp[b] += h;
                let mut mm = x;
                mm[a] -= h;
                mm[b] -= h;
                (scalar(pp) - scalar(pm) - scalar(mp) + scalar(mm)) / (4.0 * h * h)
            };
            // Historical alpha-independent zero-mode constants are separate
            // from the nonzero-G Fourier operator tested here.
            let dd_shift = if a == b { 4.0 * PI / volume / 6.0 } else { 0.0 };
            let sq_shift = if a == b {
                -4.0 * PI / volume / 9.0
            } else {
                0.0
            };
            let multiplicity = if a == b { 1.0 } else { 2.0 };
            assert!((dd[a][b] - dd_shift + second).abs() < 2e-8);
            assert!((sq[qidx[a][b]] - sq_shift - multiplicity * second / 3.0).abs() < 2e-8);
        }
    }
}

#[test]
fn physical_gxtb_ewald_support_converges_across_alpha_switch() {
    let lattice = Matrix3::from_columns(&[
        nalgebra::Vector3::new(
            13.265694713538023,
            0.6575494100546735,
            -0.0029832619365796524,
        ),
        nalgebra::Vector3::new(
            -6.063608318356282,
            9.957759731350542,
            -0.0002729779893953705,
        ),
        nalgebra::Vector3::new(
            -0.0029656072079313196,
            -0.0019027067478368657,
            9.357065840205166,
        ),
    ]);
    let mut alphas = Vec::new();
    let mut old_error = 0.0_f64;
    for strain in [-6.25e-6, 6.25e-6] {
        let cell = lattice * (1.0 + strain);
        let structure = Structure::new(
            vec![mctc::io::Element::Lithium],
            vec![nalgebra::Point3::origin()],
        )
        .unwrap()
        .with_lattice(
            mctc::io::Lattice::new(cell),
            mctc::io::PeriodicBoundary::Bulk,
        );
        let physical = Multipole::build_gxtb_periodic_geometry(
            &structure,
            GxtbPeriodicMultipoleDerivativeConvention::Variational,
        )
        .unwrap()
        .unwrap();
        let historical = Multipole::build_periodic_geometry(&structure)
            .unwrap()
            .unwrap();
        let reference = Multipole::build_periodic_geometry_with_convergence(&structure, 1e-15)
            .unwrap()
            .unwrap();
        alphas.push(physical.alpha);
        assert_eq!(
            physical.alpha, historical.alpha,
            "do not freeze or retune alpha"
        );
        let vec = [
            1.1 * (1.0 + strain),
            -0.7 * (1.0 + strain),
            2.3 * (1.0 + strain),
        ];
        let operator = |geometry: &MultipolePeriodicGeometry| {
            let (ds, dd, dq) = amat_sdq_dir_3d_with_pair_damping(
                vec,
                1.0,
                geometry.alpha,
                &geometry.dtrans,
                1.0,
                1.0,
                &mut |_, _| (1.0, 1.0),
            );
            let (rs, rd, rq) = gxtb_amat_sdq_rec_3d(
                vec,
                cell.determinant(),
                geometry.alpha,
                &geometry.rtrans,
                GxtbPeriodicMultipoleDerivativeConvention::Variational,
            );
            let mut out = Vec::new();
            out.extend((0..3).map(|k| ds[k] + rs[k]));
            for k in 0..3 {
                for l in 0..3 {
                    out.push(dd[k][l] + rd[k][l]);
                }
            }
            out.extend((0..6).map(|k| dq[k] + rq[k]));
            out
        };
        let truth = operator(&reference);
        let corrected = operator(&physical);
        let legacy = operator(&historical);
        let error = corrected
            .iter()
            .zip(&truth)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        old_error = old_error.max(
            legacy
                .iter()
                .zip(&truth)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max),
        );
        assert!(error < 1e-11, "physical domain truncation {error:e}");
    }
    assert_ne!(
        alphas[0], alphas[1],
        "fixture must cross the actual alpha boundary"
    );
    assert!(
        old_error > 1e-10,
        "test must detect the historical loose support: {old_error:e}"
    );
}
