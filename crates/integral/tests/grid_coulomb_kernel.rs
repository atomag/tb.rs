//! Kernel-selectable batched grid-point Coulomb matrices
//! (`Basis::grid_coulomb_kernel[_into]`): bitwise Coulomb routing, an exact
//! independent cross-check of the erf kernel through the Gaussian-charge
//! identity, the ω → ∞ / ω → 0⁺ limits, symmetry, and the parallel-partition
//! contract.

use integral::math::norm::cart_norm;
use integral::{Basis, EriKernel, Shell};

#[test]
fn grid_response_libcint() {
    let basis = Basis::new(vec![
        Shell::new(0, [0.; 3], vec![0.8], vec![1.]).unwrap(),
        Shell::new(1, [0.1, 0.2, 1.4], vec![1.4], vec![1.]).unwrap(),
    ]);
    // PySCF int1e_rinv, -int1e_iprinv[y], and int1e_ipiprinv[y,z]
    // on the p_y bra. Gaussian charge exponent 0.09 gives the erf kernel.
    for (weights, expected) in [
        (
            [1., 0.],
            [-0.2241925807636205, -0.4558923053512719, 0.7223796848046944],
        ),
        (
            [0., 1.],
            [
                -0.020708565265729426,
                -0.09381540881041439,
                0.13439158475053742,
            ],
        ),
    ] {
        for (axes, value) in [&[][..], &[4][..], &[4, 5][..]].into_iter().zip(expected) {
            let omega = if weights[1] == 0. { f64::NAN } else { 0.3 };
            let matrix =
                basis.grid_matrix_response(&[[0.2, -0.3, 0.7]], &[None], axes, weights, omega);
            assert!((matrix[2 * basis.nao()] - value).abs() < 2e-12);
        }
    }
}

#[test]
fn shared_grid_range() {
    use ndarray::{Array2, ShapeBuilder};
    let points = lattice_points();
    let basis = mixed_basis();
    let plan = integral::GridExchangePlan::new(&basis, usize::MAX);
    let (columns, mut scratch) = (plan.all_columns(), integral::BlockScratch::default());
    let range = 2..7;
    let args = [0.167, 0.833];
    let field = vec![1.; range.len() * basis.nao()];
    let mut expected = vec![0.; field.len()];
    basis.grid_exchange_action(&points[range.clone()], &field, &mut expected, args, 0.3);
    for coords in [
        Array2::from_shape_fn((points.len(), 3), |(g, k)| points[g][k]),
        Array2::from_shape_fn((points.len(), 3).f(), |(g, k)| points[g][k]),
    ] {
        let contiguous = coords.is_standard_layout();
        let block = plan.shared_block(std::sync::Arc::new(coords), range.clone());
        assert_eq!(block.bytes() == 0, contiguous);
        let mut actual = vec![0.; field.len()];
        plan.contract_block(
            &block,
            &columns,
            &field,
            1,
            &mut actual,
            args,
            0.3,
            &mut scratch,
        );
        assert_eq!(actual, expected);
    }
}

#[test]
fn grid_action_matches_dense() {
    let basis = mixed_basis();
    let points = &lattice_points()[..7];
    let n = basis.nao();
    let omega = 0.3;
    let input: Vec<_> = (0..points.len() * n)
        .map(|i| ((i + 1) as f64).sin())
        .collect();
    let plan = integral::GridExchangePlan::new(&basis, usize::MAX);
    let (columns, mut scratch) = (plan.all_columns(), integral::BlockScratch::default());
    let block = plan.block(points, usize::MAX);
    let full = basis.grid_coulomb(points);
    let lr = basis.grid_coulomb_kernel(points, EriKernel::Erf { omega });
    for weights in [[1.0, 0.0], [0.0, 1.0], [0.167, 0.833], [0.0, 0.0]] {
        let mut actual = vec![f64::NAN; input.len()];
        plan.contract_block(
            &block,
            &columns,
            &input,
            1,
            &mut actual,
            weights,
            omega,
            &mut scratch,
        );
        let mut streamed = vec![0.; input.len()];
        basis.grid_exchange_action(points, &input, &mut streamed, weights, omega);
        assert!(actual
            .iter()
            .zip(&streamed)
            .all(|(x, y)| (x - y).abs() < 2e-12));
        for g in 0..points.len() {
            for i in 0..n {
                let expected: f64 = (0..n)
                    .map(|j| {
                        let at = (g * n + i) * n + j;
                        (weights[0] * full[at] + weights[1] * lr[at]) * input[g * n + j]
                    })
                    .sum();
                assert!((actual[g * n + i] - expected).abs() < 2e-12);
            }
        }
    }
}

/// The 16-lane packets, 4-lane groups and scalar remainder agree with the dense
/// matrices to 1e-13 of the absolute term sum, with points near the shells and
/// far enough away for the closed-form Boys lanes and mixed lane groups.
#[test]
fn packet_matches_dense() {
    let basis = mixed_basis();
    let near = lattice_points();
    let points: Vec<[f64; 3]> = [[0.0, 0.0, 0.0], [7.0, 0.0, 0.0], [0.0, 2.5, -11.0]]
        .iter()
        .flat_map(|shift| {
            near.iter()
                .map(move |p| std::array::from_fn(|k| p[k] + shift[k]))
        })
        .collect();
    let n = basis.nao();
    let omega = 0.3;
    let input: Vec<_> = (0..points.len() * n)
        .map(|i| ((i + 1) as f64).sin())
        .collect();
    let plan = integral::GridExchangePlan::new(&basis, usize::MAX);
    let (columns, mut scratch) = (plan.all_columns(), integral::BlockScratch::default());
    let block = plan.block(&points, usize::MAX);
    let full = basis.grid_coulomb(&points);
    let lr = basis.grid_coulomb_kernel(&points, EriKernel::Erf { omega });
    for weights in [[1.0, 0.0], [0.167, 0.833]] {
        let mut actual = vec![f64::NAN; input.len()];
        plan.contract_block(
            &block,
            &columns,
            &input,
            1,
            &mut actual,
            weights,
            omega,
            &mut scratch,
        );
        for g in 0..points.len() {
            for i in 0..n {
                let (mut expected, mut scale) = (0.0, 0.0);
                for j in 0..n {
                    let at = (g * n + i) * n + j;
                    let term = (weights[0] * full[at] + weights[1] * lr[at]) * input[g * n + j];
                    expected += term;
                    scale += term.abs();
                }
                let error = (actual[g * n + i] - expected).abs();
                assert!(
                    error <= 1e-13 * scale,
                    "g={g} i={i}: {error:e} of {scale:e}"
                );
            }
        }
    }
}

#[test]
fn force_matches_response() {
    let basis = mixed_basis();
    let plan = integral::GridExchangePlan::new(&basis, usize::MAX);
    let (columns, mut scratch) = (plan.all_columns(), integral::BlockScratch::default());
    let points = &lattice_points()[..7];
    let hosts = [None, Some(0), Some(1), Some(2), None, Some(3), Some(4)];
    let n = basis.nao();
    let fields: Vec<_> = (0..points.len() * 2 * n)
        .map(|i| ((i + 1) as f64).sin())
        .collect();
    let weights = [0.167, 0.833];
    let quadrature = [0.1, 0.5, -0.2, 0.3, 0.9, 0.1, 0.2];
    let block = plan.block(points, usize::MAX);
    let mut expected_action = vec![0.; fields.len()];
    for spin in 0..2 {
        let input: Vec<_> = fields
            .chunks_exact(2 * n)
            .flat_map(|row| row[spin * n..(spin + 1) * n].iter().copied())
            .collect();
        let mut action = vec![0.; input.len()];
        plan.contract_block(
            &block,
            &columns,
            &input,
            1,
            &mut action,
            weights,
            0.3,
            &mut scratch,
        );
        for g in 0..points.len() {
            expected_action[(2 * g + spin) * n..(2 * g + spin + 1) * n]
                .copy_from_slice(&action[g * n..(g + 1) * n]);
        }
    }
    let mut expected = vec![[0.; 3]; 5];
    for (atom, row) in expected.iter_mut().enumerate() {
        for (axis, v) in row.iter_mut().enumerate() {
            plan.visit_response(
                points,
                &hosts,
                &[3 * atom + axis],
                weights,
                0.3,
                |g, p, q, value| {
                    for spin in 0..2 {
                        let first = (2 * g + spin) * n;
                        *v -= 0.5 * quadrature[g] * fields[first + p] * fields[first + q] * value;
                    }
                },
            );
        }
    }
    for budget in [usize::MAX, 0] {
        let mut gradient = vec![[0.; 3]; 5];
        let mut actions = vec![0.; fields.len()];
        plan.force_plan(&[0, 1, 2, 3, 4], budget).contract(
            &block,
            &hosts,
            &quadrature,
            weights,
            0.3,
            -1.,
            2,
            &fields,
            &mut actions,
            &mut gradient,
        );
        assert!(actions
            .iter()
            .zip(&expected_action)
            .all(|(a, b)| (a - b).abs() < 2e-11));
        assert!(gradient
            .iter()
            .flatten()
            .zip(expected.iter().flatten())
            .all(|(a, b)| (a - b).abs() < 2e-11));
    }
}

/// Sampled pair profiles on spherical s-s pairs: each block estimate covers the
/// combined-kernel potential at the block points, and it is below the former
/// peak-or-charge-over-distance envelope, recomputed here from the overlap.
#[test]
fn profile_estimate_tightens() {
    use std::f64::consts::PI;
    let exponents = [1.2, 0.8, 0.5];
    let centers = [[0.; 3], [1.1, 0., 0.], [0., 0., 7.]];
    let basis = Basis::new(
        (0..3)
            .map(|s| Shell::new(0, centers[s], vec![exponents[s]], vec![1.]).unwrap())
            .collect(),
    );
    let (weights, omega) = ([0.167, 0.833], 0.3);
    let mut plan = integral::GridExchangePlan::new(&basis, usize::MAX);
    plan.sample_profiles(weights, omega);
    let n = basis.nao();
    let overlap = basis.overlap();
    for (corner, tighter) in [
        ([0.2, -0.1, -0.2], true),
        ([2.8, 0.8, -0.2], true),
        ([0., 30., 0.], false),
    ] {
        let points: Vec<[f64; 3]> = (0..27)
            .map(|t| {
                let step = [t % 3, (t / 3) % 3, t / 9];
                std::array::from_fn(|k| corner[k] + 0.2 * step[k] as f64)
            })
            .collect();
        let block = plan.block(&points, 0);
        let full = basis.grid_coulomb(&points);
        let long = basis.grid_coulomb_kernel(&points, EriKernel::Erf { omega });
        let mut seen = 0;
        plan.pair_estimates(&block, |p| {
            seen += 1;
            let (i, j) = (p.i, p.j);
            let actual = (0..points.len())
                .map(|g| {
                    let at = (g * n + i) * n + j;
                    (weights[0] * full[at] + weights[1] * long[at]).abs()
                })
                .fold(0., f64::max);
            assert!(
                actual <= p.profile * (1. + 1e-10),
                "pair ({i},{j}) at {corner:?}"
            );
            let (a, b) = (exponents[i], exponents[j]);
            let (sum, mu) = (a + b, a * b / (a + b));
            let r2: f64 = (0..3)
                .map(|k| (centers[i][k] - centers[j][k]).powi(2))
                .sum();
            let scale = overlap[i * n + j] * (0.5 * mu * r2).exp();
            let peak = scale * 4. * PI / sum * (sum / PI).powf(1.5);
            let charge = scale * 2f64.powf(1.5);
            let d = (0..3)
                .map(|k| {
                    let (x, y) = (centers[i][k], centers[j][k]);
                    let lo = points.iter().map(|q| q[k]).fold(f64::INFINITY, f64::min);
                    let hi = points
                        .iter()
                        .map(|q| q[k])
                        .fold(f64::NEG_INFINITY, f64::max);
                    (lo - x.max(y)).max(x.min(y) - hi).max(0.).powi(2)
                })
                .sum::<f64>()
                .sqrt();
            let envelope =
                (weights[0] + weights[1]) * if d > 0. { peak.min(charge / d) } else { peak };
            if tighter {
                assert!(p.profile < envelope, "pair ({i},{j}) at {corner:?}");
            } else {
                assert!(
                    p.profile <= envelope * (1. + 1e-12),
                    "pair ({i},{j}) at {corner:?}"
                );
            }
        });
        assert_eq!(seen, 6);
    }
}

/// Mixed s/p/d/f/g basis with contraction, repeated centers, and both
/// Cartesian and spherical shells (same fixture family as `grid_coulomb.rs`).
fn mixed_basis() -> Basis {
    Basis::new(vec![
        Shell::new(0, [0.0, 0.0, 0.0], vec![1.4, 0.5], vec![0.6, 0.5]).unwrap(),
        Shell::new(1, [0.6, -0.3, 0.2], vec![0.9, 0.3], vec![0.7, 0.4]).unwrap(),
        Shell::new_spherical(2, [-0.4, 0.7, -0.1], vec![1.1], vec![1.0]).unwrap(),
        Shell::new(3, [0.2, 0.5, -0.6], vec![0.8], vec![1.0]).unwrap(),
        Shell::new_spherical(4, [-0.3, -0.2, 0.4], vec![0.7], vec![1.0]).unwrap(),
    ])
}

/// ≥ 200 deterministic points (a 6×6×6 lattice around the molecule), including
/// one point on a shell center (the T → 0 Boys corner).
fn lattice_points() -> Vec<[f64; 3]> {
    let mut pts = vec![[0.0, 0.0, 0.0]];
    for i in 0..6 {
        for j in 0..6 {
            for k in 0..6 {
                pts.push([
                    -1.5 + 0.6 * i as f64,
                    -1.4 + 0.55 * j as f64,
                    -1.6 + 0.62 * k as f64,
                ]);
            }
        }
    }
    pts
}

/// Acceptance criterion: `grid_coulomb_kernel(.., Coulomb)` is **bitwise**
/// equal to `grid_coulomb(..)` over a ≥ 200-point batch.
#[test]
fn coulomb_kernel_is_bitwise_identical() {
    let basis = mixed_basis();
    let points = lattice_points();
    assert!(points.len() >= 200);
    let plain = basis.grid_coulomb(&points);
    let kernel = basis.grid_coulomb_kernel(&points, EriKernel::Coulomb);
    assert_eq!(plain.len(), kernel.len());
    for (i, (a, b)) in plain.iter().zip(&kernel).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "bitwise mismatch at element {i}");
    }
}

/// `grid_coulomb_kernel` vs `grid_coulomb_kernel_into` (fresh buffer) are
/// identical, and disjoint point sub-ranges reassemble the same tensor —
/// the parallel-partition contract, for the erf kernel.
#[test]
fn erf_into_matches_alloc_and_subranges() {
    let basis = mixed_basis();
    let points: Vec<[f64; 3]> = lattice_points().into_iter().take(24).collect();
    let k = EriKernel::Erf { omega: 0.8 };
    let nao = basis.nao();
    let whole = basis.grid_coulomb_kernel(&points, k);
    assert!(whole.iter().all(|v| v.is_finite()));
    let mut buf = vec![f64::NAN; points.len() * nao * nao];
    basis.grid_coulomb_kernel_into(&points, k, &mut buf);
    assert_eq!(whole, buf);
    let mut parts = vec![0.0; points.len() * nao * nao];
    let split = points.len() / 2;
    let (lo, hi) = parts.split_at_mut(split * nao * nao);
    basis.grid_coulomb_kernel_into(&points[..split], k, lo);
    basis.grid_coulomb_kernel_into(&points[split..], k, hi);
    assert_eq!(whole, parts);
}

/// **Exact independent cross-check** (no limits taken): the potential of a
/// normalized Gaussian charge `(ω²/π)^{3/2} e^{−ω²|r−r_g|²}` is exactly
/// `erf(ω|r−r_g|)/|r−r_g|`, so the erf grid matrices must equal the
/// plain-Coulomb 3-center integrals `(μν|g_ω)` with a single s-type auxiliary
/// of exponent `ω²` at `r_g`, scaled to unit charge — evaluated by the
/// independent ERI machinery (`Basis::eri_3c_block`). Agreement ≤ 1e-10.
#[test]
fn erf_matches_gaussian_charge_3c_coulomb() {
    let basis = mixed_basis();
    let points = [
        [0.3, -0.2, 0.5],
        [0.0, 0.0, 0.0], // on a shell center
        [-1.1, 0.8, -0.4],
        [2.0, 1.5, -1.2],
    ];
    let nao = basis.nao();
    let offs: Vec<usize> = {
        let mut o = vec![0];
        for s in basis.shells() {
            o.push(o.last().unwrap() + s.n_func());
        }
        o
    };
    for &omega in &[0.6_f64, 2.5] {
        let om2 = omega * omega;
        // Raw coefficient that makes the effective primitive coefficient equal
        // the unit-charge Gaussian normalization (ω²/π)^{3/2}.
        let coef = (om2 / std::f64::consts::PI).powf(1.5) / cart_norm(om2, 0, 0, 0);
        let aux = Basis::new(
            points
                .iter()
                .map(|&p| Shell::new(0, p, vec![om2], vec![coef]).unwrap())
                .collect(),
        );
        let a = basis.grid_coulomb_kernel(&points, EriKernel::Erf { omega });
        for g in 0..points.len() {
            let mat = &a[g * nao * nao..(g + 1) * nao * nao];
            for (si, sa) in basis.shells().iter().enumerate() {
                for (sj, sb) in basis.shells().iter().enumerate() {
                    let blk = basis.eri_3c_block(&aux, si, sj, g);
                    let (na, nb) = (sa.n_func(), sb.n_func());
                    for ia in 0..na {
                        for ib in 0..nb {
                            let got = mat[(offs[si] + ia) * nao + offs[sj] + ib];
                            let want = blk[ia * nb + ib]; // n_p = 1, P fastest
                            assert!(
                                (got - want).abs() <= 1e-10,
                                "ω={omega} point {g} shells ({si},{sj}) elem ({ia},{ib}): \
                                 {got} vs {want}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// ω → ∞ limit: `F_m^ω = s^{m+1/2} F_m(sT)` with `s = ω²/(ρ+ω²)` deviates from
/// Coulomb by a relative `O((m+½)·ρ/ω²)`. With ρ ≲ 3 (the largest pair
/// exponent here) and ω = 10⁶ that is ≲ 2e-11 of the element scale, so the
/// documented tolerance 1e-9 (absolute, elements are O(1)) is comfortable.
#[test]
fn large_omega_approaches_coulomb() {
    let basis = mixed_basis();
    let points: Vec<[f64; 3]> = lattice_points().into_iter().take(20).collect();
    let coulomb = basis.grid_coulomb(&points);
    let erf = basis.grid_coulomb_kernel(&points, EriKernel::Erf { omega: 1e6 });
    for (i, (c, e)) in coulomb.iter().zip(&erf).enumerate() {
        assert!(e.is_finite());
        assert!(
            (c - e).abs() <= 1e-9,
            "element {i}: coulomb {c} vs erf(ω=1e6) {e}"
        );
    }
}

/// ω → 0⁺ limit: `erf(ωr)/r ≤ 2ω/√π` pointwise, so
/// `|A^g_{μν}| ≤ (2ω/√π)·∫|φ_μ φ_ν| ≤ (2ω/√π)·√(S_μμ S_νν)` (Cauchy–Schwarz)
/// — every element is bounded by the overlap diagonal and vanishes linearly.
#[test]
fn small_omega_vanishes_with_exact_bound() {
    let basis = mixed_basis();
    let points: Vec<[f64; 3]> = lattice_points().into_iter().take(10).collect();
    let nao = basis.nao();
    let s = basis.overlap();
    for &omega in &[1e-2_f64, 1e-4, 1e-6] {
        let a = basis.grid_coulomb_kernel(&points, EriKernel::Erf { omega });
        let cap = 2.0 * omega / std::f64::consts::PI.sqrt();
        for g in 0..points.len() {
            let mat = &a[g * nao * nao..(g + 1) * nao * nao];
            for i in 0..nao {
                for j in 0..nao {
                    let bound = cap * (s[i * nao + i] * s[j * nao + j]).sqrt();
                    let v = mat[i * nao + j];
                    assert!(v.is_finite());
                    assert!(
                        v.abs() <= bound * (1.0 + 1e-12),
                        "ω={omega} point {g} ({i},{j}): |{v}| > bound {bound}"
                    );
                }
            }
        }
    }
}

/// Every erf `A^g` is symmetric, exactly like the Coulomb matrices
/// (off-diagonal shell blocks mirrored; diagonal blocks to round-off).
#[test]
fn erf_matrices_are_symmetric() {
    let basis = mixed_basis();
    let points: Vec<[f64; 3]> = lattice_points().into_iter().take(8).collect();
    let nao = basis.nao();
    let a = basis.grid_coulomb_kernel(&points, EriKernel::Erf { omega: 1.1 });
    for g in 0..points.len() {
        let mat = &a[g * nao * nao..(g + 1) * nao * nao];
        let peak = mat.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
        for i in 0..nao {
            for j in 0..i {
                let (f, r) = (mat[i * nao + j], mat[j * nao + i]);
                assert!(
                    (f - r).abs() <= 1e-12 * f.abs().max(peak * 1e-3),
                    "point {g} ({i},{j}): {f} vs {r}"
                );
            }
        }
    }
}

/// The buffer-length contract matches `grid_coulomb_into`.
#[test]
#[should_panic(expected = "grid_coulomb output buffer")]
fn wrong_buffer_length_panics() {
    let basis = mixed_basis();
    let mut buf = vec![0.0; 7];
    basis.grid_coulomb_kernel_into(&[[0.0; 3]], EriKernel::Erf { omega: 0.5 }, &mut buf);
}

/// Invalid ω is rejected up front (same contract as the other kernel APIs).
#[test]
#[should_panic(expected = "EriKernel::Erf requires a finite omega > 0")]
fn invalid_omega_panics() {
    let basis = mixed_basis();
    let _ = basis.grid_coulomb_kernel(&[[0.0; 3]], EriKernel::Erf { omega: -1.0 });
}
