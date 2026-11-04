//! Exact one-index transformations with packed pair symmetry between half-transforms.
//! The direct four-index sum in the test is the independent numerical oracle.
use super::*;

pub(super) fn staged_pairs(eri: &[Real], n: usize, mo: &Array2<Real>) -> Result<Array2<Real>> {
    let m = mo.ncols();
    if n == 0 || m == 0 || mo.nrows() != n {
        return Err(invalid("invalid staged AO/MO dimensions"));
    }
    let np = n * (n + 1) / 2;
    let mp = m * (m + 1) / 2;
    if eri.len() != np * (np + 1) / 2 {
        return Err(invalid("invalid packed AO integral length"));
    }
    // At most 2 MiB of quarter-transform scratch, or one pair when that is larger.
    // No n^4 unpacked tensor and no AO-pair/MO-pair product matrix are allocated.
    let per_pair = n * n + n * m + m * m;
    let batch = ((2 * 1024 * 1024 / 8) / per_pair).clamp(1, 64);
    let mut input = vec![0.0; batch * n * n];
    let mut first = vec![0.0; batch * n * m];
    let mut second = vec![0.0; batch * m * m];
    let mut half = vec![0.0; np * mp];
    let mut result = Array2::<Real>::zeros((mp, mp));
    let output = result.as_slice_mut().expect("contiguous MO pairs");
    let contract = |input: &[Real], first: &mut [Real], second: &mut [Real], width: usize| {
        // Interleave the pair index between AO rows and MO columns. The first
        // product can then be reinterpreted for the second GEMM without a transpose.
        let a = ArrayView2::from_shape((n * width, n), &input[..width * n * n]).unwrap();
        let mut b = ArrayViewMut2::from_shape((n * width, m), &mut first[..width * n * m]).unwrap();
        ndarray::linalg::general_mat_mul(1.0, &a, &mo.view(), 0.0, &mut b);
        let b = ArrayView2::from_shape((n, width * m), &first[..width * n * m]).unwrap();
        let mut c =
            ArrayViewMut2::from_shape((m, width * m), &mut second[..width * m * m]).unwrap();
        ndarray::linalg::general_mat_mul(1.0, &mo.t(), &b, 0.0, &mut c);
    };
    for start in (0..np).step_by(batch) {
        let width = (np - start).min(batch);
        for mu in 0..n {
            for t in 0..width {
                let row = &mut input[(mu * width + t) * n..(mu * width + t + 1) * n];
                for (nu, dst) in row.iter_mut().enumerate() {
                    *dst = eri[sym_pair_idx(start + t, sym_pair_idx(mu, nu))];
                }
            }
        }
        contract(&input, &mut first, &mut second, width);
        for t in 0..width {
            let dst = &mut half[(start + t) * mp..(start + t + 1) * mp];
            for a in 0..m {
                for b in 0..=a {
                    dst[sym_pair_idx(a, b)] = second[a * width * m + t * m + b];
                }
            }
        }
    }
    for start in (0..mp).step_by(batch) {
        let width = (mp - start).min(batch);
        for mu in 0..n {
            for t in 0..width {
                let row = &mut input[(mu * width + t) * n..(mu * width + t + 1) * n];
                for (nu, dst) in row.iter_mut().enumerate() {
                    *dst = half[sym_pair_idx(mu, nu) * mp + start + t];
                }
            }
        }
        contract(&input, &mut first, &mut second, width);
        for a in 0..m {
            for b in 0..=a {
                let row = &mut output[sym_pair_idx(a, b) * mp..(sym_pair_idx(a, b) + 1) * mp];
                for t in 0..width {
                    row[start + t] = second[a * width * m + t * m + b];
                }
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn revgxtb_staged_integrals() {
        // n=12 crosses the 64-pair slab boundary; signs and all pair diagonals vary.
        for (n, m) in [(3, 2), (7, 4), (12, 5)] {
            let np = n * (n + 1) / 2;
            let eri: Vec<_> = (0..np * (np + 1) / 2)
                .map(|i| ((i * 17 % 71) as f64 - 35.0) / 73.0)
                .collect();
            let mo =
                Array2::from_shape_fn((n, m), |(i, j)| ((i * 7 + j * 11 + 3) as f64).sin() / 3.0);
            let actual = staged_pairs(&eri, n, &mo).unwrap();
            for a in 0..m {
                for b in 0..=a {
                    for c in 0..m {
                        for d in 0..=c {
                            let mut expected = 0.0;
                            for i in 0..n {
                                for j in 0..n {
                                    for k in 0..n {
                                        for l in 0..n {
                                            expected += eri[sym_pair_idx(
                                                sym_pair_idx(i, j),
                                                sym_pair_idx(k, l),
                                            )] * mo[[i, a]]
                                                * mo[[j, b]]
                                                * mo[[k, c]]
                                                * mo[[l, d]];
                                        }
                                    }
                                }
                            }
                            let value = actual[[sym_pair_idx(a, b), sym_pair_idx(c, d)]];
                            assert!(
                                (value - expected).abs() < 2e-12 * (1.0 + expected.abs()),
                                "{n}/{m} {a}{b}{c}{d}: {value} != {expected}"
                            );
                        }
                    }
                }
            }
            let column_major = mo.t().to_owned().reversed_axes();
            let strided = staged_pairs(&eri, n, &column_major).unwrap();
            for (a, b) in actual.iter().zip(strided.iter()) {
                assert!((a - b).abs() < 2e-12);
            }
        }
        assert!(staged_pairs(&[], 0, &Array2::zeros((0, 0))).is_err());
        assert!(staged_pairs(&[1.0], 2, &Array2::zeros((2, 1))).is_err());
    }
}
