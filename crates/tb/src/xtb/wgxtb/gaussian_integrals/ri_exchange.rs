//! Exact tiled RI exchange contraction with packed matrix products.
//!
//! For the supplied whitened factors, X_{mu,Q,i} = sum_nu B_{mu,nu,Q} C_{nu,i}
//! and K_{mu,nu} = sum_{Q,i} X_{mu,Q,i} X_{nu,Q,i}. Packing changes the
//! contraction order only; AO-pair screening, factors, occupations, and scale
//! remain supplied by the caller. The RI-K occupied-orbital transformation is
//! given by Urban, Laqua, Ochsenfeld, JCTC 18, 4218-4228 (2022),
//! DOI 10.1021/acs.jctc.2c00215, SI section 4, p. 10, Eqs. (9)-(11).
//! Rendered source: Laqua dissertation DOI 10.5282/edoc.30648, PDF p. 128.
//!
//! Each auxiliary tile uses O(n*n*tile + n*nocc*tile + n*n) scratch. No full
//! dense n*n*naux factor tensor is retained.

use super::RiAoPair;
use nalgebra::DMatrix;
use ndarray::{linalg::general_mat_mul, Array2, ArrayView2, ArrayViewMut2, ShapeBuilder};

const AUX_TILE: usize = 32;

/// Add the caller-scaled RI exchange matrix while preserving any initial Fock.
pub(super) fn accumulate_ri_k_packed(
    n: usize,
    sig_pairs: &[RiAoPair],
    b_mat: &[f32],
    naux: usize,
    c_occ: &DMatrix<f64>,
    scale: f64,
    fock: &mut Array2<f64>,
) {
    let nocc = c_occ.ncols();
    if n == 0 || nocc == 0 || naux == 0 || sig_pairs.is_empty() || scale == 0.0 {
        return;
    }
    debug_assert_eq!(c_occ.nrows(), n);
    debug_assert_eq!(fock.dim(), (n, n));
    debug_assert_eq!(b_mat.len(), sig_pairs.len() * naux);

    let tile = AUX_TILE.min(naux);
    let mut b_pack = vec![0.0_f64; n * tile * n];
    let mut y_pack = vec![0.0_f64; n * tile * nocc];
    let mut k = Array2::<f64>::zeros((n, n));
    // nalgebra owns C in column-major order; this view needs no coefficient copy.
    let c_view = ArrayView2::from_shape((n, nocc).f(), c_occ.as_slice())
        .expect("valid occupied coefficient shape");

    for a0 in (0..naux).step_by(AUX_TILE) {
        let alen = (naux - a0).min(AUX_TILE);
        let rows = n * alen;
        let b_slice = &mut b_pack[..rows * n];
        b_slice.fill(0.0);
        for (s, pair) in sig_pairs.iter().enumerate() {
            let mu = usize::from(pair.mu);
            let nu = usize::from(pair.nu);
            let b_row = &b_mat[s * naux + a0..s * naux + a0 + alen];
            let mu_start = mu * alen * n;
            let nu_start = nu * alen * n;
            if mu == nu {
                for (q, &value) in b_row.iter().enumerate() {
                    b_slice[mu_start + q * n + nu] += f64::from(value);
                }
            } else {
                for (q, &value) in b_row.iter().enumerate() {
                    let value = f64::from(value);
                    b_slice[mu_start + q * n + nu] += value;
                    b_slice[nu_start + q * n + mu] += value;
                }
            }
        }
        {
            // Bpack[(mu*alen+q),nu] C[nu,i] -> Y[(mu*alen+q),i].
            let b_view =
                ArrayView2::from_shape((rows, n), &*b_slice).expect("valid packed RI shape");
            let mut y_view = ArrayViewMut2::from_shape((rows, nocc), &mut y_pack[..rows * nocc])
                .expect("valid occupied RI product shape");
            general_mat_mul(1.0, &b_view, &c_view, 0.0, &mut y_view);
        }
        // Row-major Y reinterprets directly as X[mu,(q*nocc+i)].
        let x_view = ArrayView2::from_shape((n, alen * nocc), &y_pack[..rows * nocc])
            .expect("valid exchange Gram shape");
        let beta = if a0 == 0 { 0.0 } else { 1.0 };
        general_mat_mul(1.0, &x_view, &x_view.t(), beta, &mut k);
    }

    // Match the existing lower-triangle ownership and mirrored increment.
    for mu in 0..n {
        for nu in 0..=mu {
            let value = scale * k[[mu, nu]];
            fock[[mu, nu]] += value;
            if mu != nu {
                fock[[nu, mu]] += value;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::RiOperator;
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    fn fixture(
        n: usize,
        nocc: usize,
        naux: usize,
        keep_percent: usize,
    ) -> (Vec<RiAoPair>, Vec<f32>, DMatrix<f64>) {
        let mut pairs = Vec::new();
        for mu in 0..n {
            for nu in 0..=mu {
                if mu == nu || (mu * 131 + nu * 17) % 100 < keep_percent {
                    pairs.push(RiAoPair {
                        mu: mu as u16,
                        nu: nu as u16,
                        packed_idx: (mu * (mu + 1) / 2 + nu) as u32,
                        sym: if mu == nu { 1.0 } else { 2.0 },
                    });
                }
            }
        }
        let mut factors = Vec::with_capacity(pairs.len() * naux);
        for pair in &pairs {
            for q in 0..naux {
                let code = (usize::from(pair.mu) * 17 + usize::from(pair.nu) * 11 + q * 7) % 43;
                factors.push((code as f32 - 21.0) * 0.003);
            }
        }
        let coefficients = DMatrix::from_fn(n, nocc, |mu, i| {
            (((mu * 19 + i * 7 + 3) % 31) as f64 - 15.0) * 0.021
        });
        (pairs, factors, coefficients)
    }

    fn dense_factors(n: usize, pairs: &[RiAoPair], factors: &[f32], naux: usize) -> Vec<f64> {
        let mut dense = vec![0.0; n * n * naux];
        for (s, pair) in pairs.iter().enumerate() {
            let mu = usize::from(pair.mu);
            let nu = usize::from(pair.nu);
            for q in 0..naux {
                let value = f64::from(factors[s * naux + q]);
                dense[(mu * n + nu) * naux + q] += value;
                if mu != nu {
                    dense[(nu * n + mu) * naux + q] += value;
                }
            }
        }
        dense
    }

    // Independent four-index oracle: first form each (mu lambda|nu sigma),
    // then contract the explicit occupied density over lambda and sigma.
    fn four_index_reference(
        n: usize,
        pairs: &[RiAoPair],
        factors: &[f32],
        naux: usize,
        coefficients: &DMatrix<f64>,
        scale: f64,
        initial: &Array2<f64>,
    ) -> Array2<f64> {
        let dense = dense_factors(n, pairs, factors, naux);
        let density = Array2::from_shape_fn((n, n), |(lambda, sigma)| {
            (0..coefficients.ncols())
                .map(|i| coefficients[(lambda, i)] * coefficients[(sigma, i)])
                .sum::<f64>()
        });
        let mut result = initial.clone();
        for mu in 0..n {
            for nu in 0..n {
                let mut exchange = 0.0;
                for lambda in 0..n {
                    for sigma in 0..n {
                        let mut eri = 0.0;
                        for q in 0..naux {
                            eri += dense[(mu * n + lambda) * naux + q]
                                * dense[(nu * n + sigma) * naux + q];
                        }
                        exchange += eri * density[[lambda, sigma]];
                    }
                }
                result[[mu, nu]] += scale * exchange;
            }
        }
        result
    }

    fn assert_close(actual: &Array2<f64>, expected: &Array2<f64>, tolerance: f64) -> f64 {
        assert_eq!(actual.dim(), expected.dim());
        let mut error = 0.0_f64;
        let mut scale = 1.0_f64;
        for (&actual, &expected) in actual.iter().zip(expected.iter()) {
            assert!(actual.is_finite() && expected.is_finite());
            error = error.max((actual - expected).abs());
            scale = scale.max(expected.abs());
        }
        assert!(
            error <= tolerance * scale,
            "max error {error:e}, scale {scale:e}"
        );
        error
    }

    #[test]
    fn packed_exchange_matches_four_index_dense_and_sparse() {
        let (n, nocc, naux) = (5, 3, AUX_TILE + 5);
        let initial =
            Array2::from_shape_fn((n, n), |(i, j)| 1.25 + 0.1 * i as f64 - 0.2 * j as f64);
        for keep in [100, 55] {
            let (pairs, factors, coefficients) = fixture(n, nocc, naux, keep);
            for scale in [0.7, -0.43] {
                let expected =
                    four_index_reference(n, &pairs, &factors, naux, &coefficients, scale, &initial);
                let mut actual = initial.clone();
                accumulate_ri_k_packed(
                    n,
                    &pairs,
                    &factors,
                    naux,
                    &coefficients,
                    scale,
                    &mut actual,
                );
                assert_close(&actual, &expected, 2e-12);
                assert!((actual[[0, 0]] - initial[[0, 0]]).abs() > 1e-5);
            }
        }
    }

    #[test]
    fn packed_exchange_zero_cases_preserve_initial_fock() {
        let (n, nocc, naux) = (3, 2, 7);
        let (pairs, factors, coefficients) = fixture(n, nocc, naux, 100);
        let initial = Array2::from_elem((n, n), 0.73);
        let mut actual = initial.clone();
        accumulate_ri_k_packed(n, &pairs, &factors, naux, &coefficients, 0.0, &mut actual);
        accumulate_ri_k_packed(n, &[], &[], naux, &coefficients, -0.5, &mut actual);
        accumulate_ri_k_packed(n, &pairs, &[], 0, &coefficients, -0.5, &mut actual);
        accumulate_ri_k_packed(
            n,
            &pairs,
            &factors,
            naux,
            &DMatrix::zeros(n, 0),
            -0.5,
            &mut actual,
        );
        assert_eq!(actual, initial);
        let mut empty = Array2::zeros((0, 0));
        accumulate_ri_k_packed(0, &[], &[], 0, &DMatrix::zeros(0, 0), 1.0, &mut empty);
        assert!(empty.is_empty());
    }

    #[test]
    fn packed_exchange_is_invariant_under_occupied_rotation() {
        let (n, nocc, naux) = (5, 3, AUX_TILE + 3);
        let (pairs, factors, coefficients) = fixture(n, nocc, naux, 60);
        let mut rotation = DMatrix::<f64>::identity(nocc, nocc);
        let (sine, cosine) = 0.37_f64.sin_cos();
        rotation[(0, 0)] = cosine;
        rotation[(0, 2)] = -sine;
        rotation[(2, 0)] = sine;
        rotation[(2, 2)] = cosine;
        let rotated = &coefficients * rotation;
        let mut original_fock = Array2::zeros((n, n));
        let mut rotated_fock = Array2::zeros((n, n));
        accumulate_ri_k_packed(
            n,
            &pairs,
            &factors,
            naux,
            &coefficients,
            -0.5,
            &mut original_fock,
        );
        accumulate_ri_k_packed(n, &pairs, &factors, naux, &rotated, -0.5, &mut rotated_fock);
        assert_close(&rotated_fock, &original_fock, 2e-12);
    }

    #[test]
    fn packed_exchange_covaries_under_signed_ao_permutation() {
        let (n, nocc, naux) = (5, 3, AUX_TILE + 1);
        let (pairs, factors, coefficients) = fixture(n, nocc, naux, 55);
        let dense = dense_factors(n, &pairs, &factors, naux);
        let permutation = [2, 0, 4, 1, 3];
        let signs = [1.0, -1.0, 1.0, -1.0, 1.0];
        let (permuted_pairs, mut permuted_factors, _) = fixture(n, nocc, naux, 100);
        for (s, pair) in permuted_pairs.iter().enumerate() {
            let mu = usize::from(pair.mu);
            let nu = usize::from(pair.nu);
            for q in 0..naux {
                permuted_factors[s * naux + q] = (signs[mu]
                    * signs[nu]
                    * dense[(permutation[mu] * n + permutation[nu]) * naux + q])
                    as f32;
            }
        }
        let permuted_coefficients = DMatrix::from_fn(n, nocc, |mu, i| {
            signs[mu] * coefficients[(permutation[mu], i)]
        });
        let mut original = Array2::zeros((n, n));
        let mut permuted = Array2::zeros((n, n));
        accumulate_ri_k_packed(
            n,
            &pairs,
            &factors,
            naux,
            &coefficients,
            -0.3,
            &mut original,
        );
        accumulate_ri_k_packed(
            n,
            &permuted_pairs,
            &permuted_factors,
            naux,
            &permuted_coefficients,
            -0.3,
            &mut permuted,
        );
        let expected = Array2::from_shape_fn((n, n), |(mu, nu)| {
            signs[mu] * signs[nu] * original[[permutation[mu], permutation[nu]]]
        });
        assert_close(&permuted, &expected, 2e-12);
    }

    #[test]
    fn packed_exchange_fd_matches_existing_coefficient_tangent() {
        let (n, nocc, naux) = (5, 3, AUX_TILE + 5);
        let (pairs, factors, coefficients) = fixture(n, nocc, naux, 55);
        let derivative =
            DMatrix::from_fn(n, nocc, |mu, i| ((mu * 3 + i * 7 + 1) as f64).sin() * 0.07);
        let operator = RiOperator {
            n,
            naux_full: naux,
            sig_pairs: pairs.clone(),
            b_full: factors.clone(),
            ..Default::default()
        };
        let mut tangent = Array2::zeros((n, n));
        operator.accumulate_ri_k_tangent(
            &factors,
            naux,
            &coefficients,
            &derivative,
            -0.43,
            &mut tangent,
        );
        let step = 1e-5;
        let mut plus = Array2::zeros((n, n));
        let mut minus = Array2::zeros((n, n));
        accumulate_ri_k_packed(
            n,
            &pairs,
            &factors,
            naux,
            &(&coefficients + step * &derivative),
            -0.43,
            &mut plus,
        );
        accumulate_ri_k_packed(
            n,
            &pairs,
            &factors,
            naux,
            &(&coefficients - step * &derivative),
            -0.43,
            &mut minus,
        );
        let finite_difference = (&plus - &minus) / (2.0 * step);
        assert_close(&finite_difference, &tangent, 3e-9);
        assert!(tangent.iter().any(|value| value.abs() > 1e-5));
    }

    // Copy of the pre-GEMM occupied-contraction loop for isolated kernel timing.
    // Keep the original auxiliary tile size and coefficient row conversion.
    fn legacy_pair_loop(
        n: usize,
        pairs: &[RiAoPair],
        b_mat: &[f32],
        naux: usize,
        c_occ: &DMatrix<f64>,
        scale: f64,
        fock: &mut Array2<f64>,
    ) {
        let nocc = c_occ.ncols();
        if n == 0 || nocc == 0 || naux == 0 || pairs.is_empty() || scale == 0.0 {
            return;
        }
        let mut c_row = vec![0.0_f64; n * nocc];
        let c_slice = c_occ.as_slice();
        for i in 0..nocc {
            for mu in 0..n {
                c_row[mu * nocc + i] = c_slice[i * n + mu];
            }
        }
        const LEGACY_AUX_TILE: usize = 64;
        let max_cols = nocc * LEGACY_AUX_TILE.min(naux);
        let mut x_tile = vec![0.0_f64; n * max_cols];
        let mut k_tile = Array2::<f64>::zeros((n, n));
        let mut b_f64 = [0.0_f64; LEGACY_AUX_TILE];
        for a0 in (0..naux).step_by(LEGACY_AUX_TILE) {
            let alen = (a0 + LEGACY_AUX_TILE).min(naux) - a0;
            let ncols = nocc * alen;
            let x_slice = &mut x_tile[..n * ncols];
            x_slice.fill(0.0);
            for (s, pair) in pairs.iter().enumerate() {
                let mu = usize::from(pair.mu);
                let nu = usize::from(pair.nu);
                let b_row = &b_mat[s * naux + a0..s * naux + a0 + alen];
                for q in 0..alen {
                    b_f64[q] = f64::from(b_row[q]);
                }
                let b_slice = &b_f64[..alen];
                let c_nu = &c_row[nu * nocc..(nu + 1) * nocc];
                let x_mu = &mut x_slice[mu * ncols..(mu + 1) * ncols];
                for i in 0..nocc {
                    let ci = c_nu[i];
                    if ci != 0.0 {
                        let dst = &mut x_mu[i * alen..(i + 1) * alen];
                        for q in 0..alen {
                            dst[q] += ci * b_slice[q];
                        }
                    }
                }
                if mu != nu {
                    let c_mu = &c_row[mu * nocc..(mu + 1) * nocc];
                    let x_nu = &mut x_slice[nu * ncols..(nu + 1) * ncols];
                    for i in 0..nocc {
                        let ci = c_mu[i];
                        if ci != 0.0 {
                            let dst = &mut x_nu[i * alen..(i + 1) * alen];
                            for q in 0..alen {
                                dst[q] += ci * b_slice[q];
                            }
                        }
                    }
                }
            }
            let x_view = ArrayView2::from_shape((n, ncols), x_slice).unwrap();
            let beta = if a0 == 0 { 0.0 } else { 1.0 };
            general_mat_mul(1.0, &x_view, &x_view.t(), beta, &mut k_tile);
        }
        for mu in 0..n {
            for nu in 0..=mu {
                let value = scale * k_tile[[mu, nu]];
                fock[[mu, nu]] += value;
                if mu != nu {
                    fock[[nu, mu]] += value;
                }
            }
        }
    }

    #[test]
    fn exchange_dispatch_preserves_dense_and_sparse_results() {
        let (n, nocc, naux) = (64, 64, AUX_TILE + 3);
        for keep in [100, 10] {
            let (pairs, factors, coefficients) = fixture(n, nocc, naux, keep);
            let operator = RiOperator {
                n,
                naux_full: naux,
                sig_pairs: pairs.clone(),
                b_full: factors.clone(),
                ..Default::default()
            };
            let initial =
                Array2::from_shape_fn((n, n), |(i, j)| 0.1 + 0.001 * i as f64 - 0.002 * j as f64);
            let mut actual = initial.clone();
            let mut expected = initial;
            operator.accumulate_ri_k(&factors, naux, &coefficients, -0.43, &mut actual);
            legacy_pair_loop(
                n,
                &pairs,
                &factors,
                naux,
                &coefficients,
                -0.43,
                &mut expected,
            );
            assert_close(&actual, &expected, 2e-12);
        }
    }

    #[test]
    #[ignore = "opt-in synthetic RI exchange kernel timing; no molecular accuracy claim"]
    fn packed_exchange_microbenchmark() {
        let (n, nocc, naux) = (192, 64, 603);
        for (name, keep) in [("dense", 100), ("moderate_sparse", 60), ("very_sparse", 10)] {
            let (pairs, factors, coefficients) = fixture(n, nocc, naux, keep);
            let mut legacy = Array2::zeros((n, n));
            let mut packed = Array2::zeros((n, n));
            legacy_pair_loop(n, &pairs, &factors, naux, &coefficients, -0.5, &mut legacy);
            accumulate_ri_k_packed(n, &pairs, &factors, naux, &coefficients, -0.5, &mut packed);
            let error = assert_close(&packed, &legacy, 2e-11);
            let ordered_density = (2 * pairs.len() - n) as f64 / (n * n) as f64;
            for (round, reverse) in [false, true].into_iter().enumerate() {
                for use_packed in if reverse {
                    [true, false]
                } else {
                    [false, true]
                } {
                    let mut output = Array2::zeros((n, n));
                    let start = Instant::now();
                    if use_packed {
                        accumulate_ri_k_packed(
                            n,
                            black_box(&pairs),
                            black_box(&factors),
                            naux,
                            black_box(&coefficients),
                            -0.5,
                            &mut output,
                        );
                    } else {
                        legacy_pair_loop(
                            n,
                            black_box(&pairs),
                            black_box(&factors),
                            naux,
                            black_box(&coefficients),
                            -0.5,
                            &mut output,
                        );
                    }
                    let seconds = start.elapsed().as_secs_f64();
                    black_box(&output);
                    println!(
                        "RI_EXCHANGE_BENCH {{\"case\":\"{}\",\"method\":\"{}\",\"round\":{},\"n\":{},\"nocc\":{},\"naux\":{},\"significant_pairs\":{},\"ordered_pair_density\":{},\"seconds\":{},\"max_error\":{}}}",
                        name, if use_packed { "packed_gemm" } else { "legacy_loop" },
                        round, n, nocc, naux, pairs.len(), ordered_density, seconds, error,
                    );
                }
            }
        }
    }
}
