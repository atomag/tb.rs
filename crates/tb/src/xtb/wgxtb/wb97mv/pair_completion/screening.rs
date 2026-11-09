//! Static screening by retained native particle-hole transitions.
//!
//! Aryasetiawan et al., Phys. Rev. B 70, 195104 (2004),
//! DOI 10.1103/PhysRevB.70.195104; arXiv:cond-mat/0401620v1, p. 4,
//! Eqs. (2), (4): P_r(0) has -2/Delta per explicit spin transition,
//! and W_r = [1-v P_r]^{-1} v. The rendered equation page is recorded in
//! target/source-verification/crpa-2004/.
//!
//! In a Coulomb-whitened auxiliary basis, Pi = 2 sum L_ia L_ia^T/Delta
//! over both spins and retained virtuals. We return L (I+Pi)^(-1/2).
//! Identical spin channels are counted twice, giving the closed-shell factor 4.
//! Selecting this polarization and using W at both second-order vertices are
//! this project's static screened-pair approximation. This is an interaction
//! construction, with no RPA total-energy or native-correlation cancellation claim.
//!
//! The eigensystem uses min(naux, retained_transitions) dimensions. Dense
//! transition factors and matrix products remain; this is a reference kernel
//! for small molecular experiments, without a low-scaling production claim.

use super::kernel::SpinSpace;
use nalgebra::{DMatrix, SymmetricEigen};
use ndarray::{linalg::general_mat_mul, Array2, ArrayView2, ArrayViewMut2};

#[derive(Debug)]
pub(crate) struct ScreenedFactors {
    pub alpha: Vec<f64>,
    pub beta: Vec<f64>,
    pub largest_polarization_eigenvalue: f64,
    pub retained_transitions: usize,
}

fn validate(s: &SpinSpace<'_>, naux: usize) -> Result<usize, String> {
    let rows = s
        .nocc
        .checked_mul(s.nvir)
        .ok_or("screening row count overflow")?;
    let len = rows
        .checked_mul(naux)
        .ok_or("screening RI shape overflow")?;
    if s.nvir_p > s.nvir
        || s.occupied_energies.len() != s.nocc
        || s.virtual_energies.len() != s.nvir
        || s.ri_ov.len() != len
    {
        return Err("invalid screening orbital or RI factor shape".into());
    }
    if s.occupied_energies
        .iter()
        .chain(s.virtual_energies)
        .chain(s.ri_ov)
        .any(|x| !x.is_finite())
    {
        return Err("nonfinite screening orbital energy or RI factor".into());
    }
    s.nocc
        .checked_mul(s.nvir_p)
        .ok_or_else(|| "screening transition count overflow".into())
}

fn transform(
    s: &SpinSpace<'_>,
    naux: usize,
    matrix: &Array2<f64>,
    low_rank: bool,
) -> Result<Vec<f64>, String> {
    if s.ri_ov.is_empty() {
        return Ok(Vec::new());
    }
    let shape = (s.nocc * s.nvir, naux);
    let input = ArrayView2::from_shape(shape, s.ri_ov).map_err(|e| e.to_string())?;
    let mut output = if low_rank {
        s.ri_ov.to_vec()
    } else {
        vec![0.0; s.ri_ov.len()]
    };
    let mut out = ArrayViewMut2::from_shape(shape, &mut output).map_err(|e| e.to_string())?;
    if low_rank {
        // T = I - Z Z^T; apply the correction without an auxiliary square matrix.
        let intermediate = input.dot(matrix);
        general_mat_mul(-1.0, &intermediate, &matrix.t(), 1.0, &mut out);
    } else {
        general_mat_mul(1.0, &input, matrix, 0.0, &mut out);
    }
    if output.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite screened RI factor".into());
    }
    Ok(output)
}

/// Immutable spin factors with a common static screened interaction.
/// Individual retained gaps must be strictly positive; no gap floor or shift.
pub(crate) fn screen_retained(
    alpha: &SpinSpace<'_>,
    beta: &SpinSpace<'_>,
    naux: usize,
) -> Result<ScreenedFactors, String> {
    if naux == 0 {
        return Err("screening requires a nonempty auxiliary basis".into());
    }
    let na = validate(alpha, naux).map_err(|e| format!("alpha: {e}"))?;
    let nb = validate(beta, naux).map_err(|e| format!("beta: {e}"))?;
    let nt = na
        .checked_add(nb)
        .ok_or("screening transition count overflow")?;
    if nt == 0 {
        return Ok(ScreenedFactors {
            alpha: alpha.ri_ov.to_vec(),
            beta: beta.ri_ov.to_vec(),
            largest_polarization_eigenvalue: 0.0,
            retained_transitions: 0,
        });
    }
    naux.checked_mul(nt)
        .ok_or("screening transition matrix shape overflow")?;
    let mut u = Array2::<f64>::zeros((naux, nt));
    let mut t = 0;
    for s in [alpha, beta] {
        for (i, &ei) in s.occupied_energies.iter().enumerate() {
            for (a, &ea) in s.virtual_energies[..s.nvir_p].iter().enumerate() {
                let gap = ea - ei;
                if !gap.is_finite() || gap <= 0.0 {
                    return Err(format!(
                        "screening retained gap must be finite and positive, got {gap}"
                    ));
                }
                let weight = std::f64::consts::SQRT_2 / gap.sqrt();
                let offset = (i * s.nvir + a) * naux;
                for (q, &factor) in s.ri_ov[offset..offset + naux].iter().enumerate() {
                    u[(q, t)] = weight * factor;
                }
                t += 1;
            }
        }
    }
    if u.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite weighted screening transition".into());
    }
    let low_rank = nt < naux;
    let gram = if low_rank {
        u.t().dot(&u)
    } else {
        u.dot(&u.t())
    };
    if gram.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite screening Gram matrix".into());
    }
    let n = gram.nrows();
    let scale = gram.iter().fold(1.0_f64, |m, &x| m.max(x.abs()));
    let roundoff = 128.0 * f64::EPSILON * n as f64 * scale;
    let eig = SymmetricEigen::new(DMatrix::from_fn(n, n, |i, j| gram[(i, j)]));
    if eig
        .eigenvalues
        .iter()
        .any(|&x| !x.is_finite() || x < -roundoff)
    {
        return Err("screening polarization eigensystem is nonfinite or indefinite".into());
    }
    let largest = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    let vectors = Array2::from_shape_fn((n, n), |(i, j)| eig.eigenvectors[(i, j)]);
    let matrix = if low_rank {
        // For Pi=UU^T and U^TU=V lambda V^T,
        // (I+Pi)^(-1/2)=I-U V d(lambda) V^T U^T.
        // d=1/[sqrt(1+lambda)(1+sqrt(1+lambda))], including d(0)=1/2.
        let mut z = u.dot(&vectors);
        for k in 0..n {
            // The exact Gram matrix is PSD; only eigensolver roundoff is clipped.
            let root = (1.0 + eig.eigenvalues[k].max(0.0)).sqrt();
            let factor = (1.0 / root / (1.0 + root)).sqrt();
            for q in 0..naux {
                z[(q, k)] *= factor;
            }
        }
        z
    } else {
        let mut weighted = vectors.clone();
        for k in 0..n {
            let factor = 1.0 / (1.0 + eig.eigenvalues[k].max(0.0)).sqrt();
            for q in 0..n {
                weighted[(q, k)] *= factor;
            }
        }
        weighted.dot(&vectors.t())
    };
    Ok(ScreenedFactors {
        alpha: transform(alpha, naux, &matrix, low_rank)?,
        beta: transform(beta, naux, &matrix, low_rank)?,
        largest_polarization_eigenvalue: largest,
        retained_transitions: nt,
    })
}

#[cfg(test)]
mod tests {
    use super::super::kernel::external_mp2;
    use super::*;

    fn space<'a>(eo: &'a [f64], ev: &'a [f64], np: usize, l: &'a [f64]) -> SpinSpace<'a> {
        SpinSpace {
            nocc: eo.len(),
            nvir: ev.len(),
            nvir_p: np,
            occupied_energies: eo,
            virtual_energies: ev,
            ri_ov: l,
        }
    }
    fn close(a: f64, b: f64) {
        assert!(
            (a - b).abs() < 2e-11 * (1.0 + a.abs() + b.abs()),
            "{a} != {b}"
        );
    }
    fn dot(x: &[f64], y: &[f64]) -> f64 {
        x.iter().zip(y).map(|(a, b)| a * b).sum()
    }

    #[test]
    fn screened_couplings_match_independent_inverse_and_spin_factor() {
        // Exercise both eigensystem routes, including an unscreened null direction.
        for naux in [3, 4] {
            let la = if naux == 3 {
                vec![1.0, 0.0, 0.0, 0.4, -0.2, 0.3]
            } else {
                vec![1.0, 0.0, 0.0, 0.0, 0.4, -0.2, 0.3, 0.7]
            };
            let lb = if naux == 3 {
                vec![0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.1, 0.5, -0.4]
            } else {
                vec![0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.1, 0.5, -0.4, -0.6]
            };
            let a = space(&[-0.5], &[0.5, 0.9], 1, &la);
            let b = space(&[-0.25], &[0.75, 0.75, 1.0], 2, &lb);
            let out = screen_retained(&a, &b, naux).unwrap();
            // Pi has a [[4,2],[2,4]] block and zero in the other directions.
            // Inverse(I+Pi) has [[5,-2],[-2,5]]/21 and an identity complement.
            let original: Vec<_> = a
                .ri_ov
                .chunks_exact(naux)
                .chain(b.ri_ov.chunks_exact(naux))
                .collect();
            let screened: Vec<_> = out
                .alpha
                .chunks_exact(naux)
                .chain(out.beta.chunks_exact(naux))
                .collect();
            for (i, x) in original.iter().enumerate() {
                for (j, y) in original.iter().enumerate() {
                    let expected = (5.0 * x[0] * y[0] - 2.0 * x[0] * y[1] - 2.0 * x[1] * y[0]
                        + 5.0 * x[1] * y[1])
                        / 21.0
                        + dot(&x[2..], &y[2..]);
                    close(dot(screened[i], screened[j]), expected);
                }
            }
            close(out.largest_polarization_eigenvalue, 6.0);
            assert_eq!(out.retained_transitions, 3);
            assert!((dot(screened[0], screened[0]) - 1.0).abs() > 0.5);
        }
    }

    #[test]
    fn zero_retained_response_is_identity() {
        let a = space(&[-0.4], &[0.3, 0.8], 1, &[0.0, 0.0, 0.2, -0.3]);
        let out = screen_retained(&a, &a, 2).unwrap();
        for (&x, &y) in out.alpha.iter().zip(a.ri_ov) {
            close(x, y);
        }
        assert_eq!(out.alpha, out.beta);
        close(out.largest_polarization_eigenvalue, 0.0);
        assert_eq!(out.retained_transitions, 2);
        let empty = SpinSpace { nvir_p: 0, ..a };
        let bypass = screen_retained(&empty, &empty, 2).unwrap();
        assert_eq!(bypass.alpha, a.ri_ov);
        assert_eq!(bypass.retained_transitions, 0);
    }

    #[test]
    fn low_rank_screening_preserves_spin_swap_and_degenerate_rotations() {
        let la = [
            0.3, 0.1, -0.2, 0.4, -0.1, 0.5, 0.2, 0.3, 0.2, -0.3, 0.1, 0.6,
        ];
        let lb = [0.2, 0.4, -0.3, 0.1, -0.2, 0.1, 0.5, 0.3];
        let a = space(&[-0.6], &[0.4, 0.4, 0.9], 2, &la);
        let b = space(&[-0.3], &[0.5, 1.1], 1, &lb);
        let base = screen_retained(&a, &b, 4).unwrap();
        let swapped = screen_retained(&b, &a, 4).unwrap();
        for (&x, &y) in base.alpha.iter().zip(&swapped.beta) {
            close(x, y);
        }
        for (&x, &y) in base.beta.iter().zip(&swapped.alpha) {
            close(x, y);
        }
        let mut rotated = la;
        for q in 0..4 {
            rotated[q] = 0.6 * la[q] + 0.8 * la[4 + q];
            rotated[4 + q] = -0.8 * la[q] + 0.6 * la[4 + q];
        }
        let ar = SpinSpace {
            ri_ov: &rotated,
            ..a
        };
        let changed = screen_retained(&ar, &b, 4).unwrap();
        for q in 0..4 {
            close(
                changed.alpha[q],
                0.6 * base.alpha[q] + 0.8 * base.alpha[4 + q],
            );
            close(
                changed.alpha[4 + q],
                -0.8 * base.alpha[q] + 0.6 * base.alpha[4 + q],
            );
            close(changed.alpha[8 + q], base.alpha[8 + q]);
        }
        for (&x, &y) in changed.beta.iter().zip(&base.beta) {
            close(x, y);
        }
        close(
            changed.largest_polarization_eigenvalue,
            base.largest_polarization_eigenvalue,
        );
        let ea = external_mp2(
            &SpinSpace {
                ri_ov: &base.alpha,
                ..a
            },
            &SpinSpace {
                ri_ov: &base.beta,
                ..b
            },
            4,
        )
        .unwrap();
        let er = external_mp2(
            &SpinSpace {
                ri_ov: &changed.alpha,
                ..ar
            },
            &SpinSpace {
                ri_ov: &changed.beta,
                ..b
            },
            4,
        )
        .unwrap();
        close(ea.full, er.full);
        close(ea.external, er.external);
    }

    #[test]
    fn disconnected_auxiliary_blocks_preserve_nonzero_fragment_energies() {
        let a = space(&[-0.6], &[0.4, 0.8], 1, &[0.6, 0.2, 0.1, 0.3]);
        let b = space(&[-0.3], &[0.7, 1.1], 1, &[0.2, -0.5, 0.4, 0.1]);
        let sa = screen_retained(&a, &a, 2).unwrap();
        let sb = screen_retained(&b, &b, 2).unwrap();
        let mut lab = vec![0.0; 32];
        for q in 0..2 {
            lab[q] = a.ri_ov[q];
            lab[8 + q] = a.ri_ov[2 + q];
            lab[22 + q] = b.ri_ov[q];
            lab[30 + q] = b.ri_ov[2 + q];
        }
        let ab = space(&[-0.6, -0.3], &[0.4, 0.7, 0.8, 1.1], 2, &lab);
        let sab = screen_retained(&ab, &ab, 4).unwrap();
        let mut expected = vec![0.0; 32];
        for q in 0..2 {
            expected[q] = sa.alpha[q];
            expected[8 + q] = sa.alpha[2 + q];
            expected[22 + q] = sb.alpha[q];
            expected[30 + q] = sb.alpha[2 + q];
        }
        for (&x, &y) in sab.alpha.iter().zip(&expected) {
            close(x, y);
        }
        for (&x, &y) in sab.beta.iter().zip(&expected) {
            close(x, y);
        }
        close(
            sab.largest_polarization_eigenvalue,
            sa.largest_polarization_eigenvalue
                .max(sb.largest_polarization_eigenvalue),
        );
        let aa = SpinSpace {
            ri_ov: &sa.alpha,
            ..a
        };
        let bb = SpinSpace {
            ri_ov: &sb.alpha,
            ..b
        };
        let both = SpinSpace {
            ri_ov: &sab.alpha,
            ..ab
        };
        let ea = external_mp2(&aa, &aa, 2).unwrap();
        let eb = external_mp2(&bb, &bb, 2).unwrap();
        let eab = external_mp2(&both, &both, 4).unwrap();
        assert!(ea.external.abs() > 1e-5 && eb.external.abs() > 1e-5);
        close(eab.full, ea.full + eb.full);
        close(eab.retained, ea.retained + eb.retained);
        close(eab.external, ea.external + eb.external);
    }

    #[test]
    fn rejects_invalid_shapes_nonfinite_values_and_nonpositive_retained_gaps() {
        let a = space(&[-0.4], &[0.3, 0.8], 1, &[0.0, 0.0, 0.2, -0.3]);
        for ev in [[-0.4, 0.8], [-0.5, 0.8], [f64::NAN, 0.8]] {
            let bad = SpinSpace {
                virtual_energies: &ev,
                ..a
            };
            assert!(screen_retained(&bad, &a, 2).is_err());
        }
        let bad = SpinSpace {
            ri_ov: &[0.0, 0.0, f64::NAN, 0.1],
            ..a
        };
        assert!(screen_retained(&bad, &a, 2).is_err());
        let bad = SpinSpace { ri_ov: &[0.0], ..a };
        assert!(screen_retained(&bad, &a, 2).is_err());
        let bad = SpinSpace { nvir_p: 3, ..a };
        assert!(screen_retained(&bad, &a, 2).is_err());
        assert!(screen_retained(&a, &a, 0).is_err());
    }
}
