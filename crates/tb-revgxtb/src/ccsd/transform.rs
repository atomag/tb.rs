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

/// Transform packed AO ERIs into the three spin-conserving MO pair matrices
/// `(eri_aa, eri_ab, eri_bb)` of shapes `(mp_a, mp_a)`, `(mp_a, mp_b)`, `(mp_b, mp_b)`
/// for α spatial orbitals `mo_a` `(n, m_a)` and β spatial orbitals `mo_b` `(n, m_b)`.
///
/// Exploits collinear spin orthogonality (`<α|β> = 0`) and `(pq|rs) = (rs|pq)` symmetry
/// to skip all `m_a * m_b` cross-spin charge clouds and the redundant `ba` half-transform.
pub(super) fn staged_spin_pairs(
    eri: &[Real],
    n: usize,
    mo_a: &Array2<Real>,
    mo_b: &Array2<Real>,
) -> Result<(Array2<Real>, Array2<Real>, Array2<Real>)> {
    let ma = mo_a.ncols();
    let mb = mo_b.ncols();
    if n == 0 || ma == 0 || mo_a.nrows() != n || (mb > 0 && mo_b.nrows() != n) {
        return Err(invalid("invalid staged spin AO/MO dimensions"));
    }
    if mb == 0 {
        let aa = staged_pairs(eri, n, mo_a)?;
        let mp_a = ma * (ma + 1) / 2;
        return Ok((aa, Array2::zeros((mp_a, 0)), Array2::zeros((0, 0))));
    }
    let np = n * (n + 1) / 2;
    let mp_a = ma * (ma + 1) / 2;
    let mp_b = mb * (mb + 1) / 2;
    if eri.len() != np * (np + 1) / 2 {
        return Err(invalid("invalid packed AO integral length"));
    }
    let m_tot = ma + mb;
    let m_max = ma.max(mb);
    let per_pair = n * n + n * m_tot + m_max * m_tot;
    let batch = ((2 * 1024 * 1024 / 8) / per_pair).clamp(1, 64);
    let mut input = vec![0.0; batch * n * n];
    let mut first_ab = vec![0.0; batch * n * m_tot];
    let mut second = vec![0.0; batch * m_max * m_tot];
    let mut half_a = vec![0.0; np * mp_a];
    let mut half_b = vec![0.0; np * mp_b];

    let mut uv_idx = vec![0usize; n * n];
    for mu in 0..n {
        for nu in 0..n {
            uv_idx[mu * n + nu] = sym_pair_idx(mu, nu);
        }
    }

    // Combined [mo_a | mo_b] (n, ma + mb) so the first quarter-transform streams `input` once:
    let mut mo_ab = Array2::<Real>::zeros((n, m_tot));
    for r in 0..n {
        for c in 0..ma {
            mo_ab[[r, c]] = mo_a[[r, c]];
        }
        for c in 0..mb {
            mo_ab[[r, ma + c]] = mo_b[[r, c]];
        }
    }
    let mo_a_t = mo_a.t().to_owned();
    let mo_b_t = mo_b.t().to_owned();

    for start in (0..np).step_by(batch) {
        let width = (np - start).min(batch);
        for mu in 0..n {
            let uv_row = &uv_idx[mu * n..(mu + 1) * n];
            for t in 0..width {
                let p_idx = start + t;
                let row = &mut input[(mu * width + t) * n..(mu * width + t + 1) * n];
                for (nu, dst) in row.iter_mut().enumerate() {
                    *dst = eri[sym_pair_idx(p_idx, uv_row[nu])];
                }
            }
        }
        let a = ArrayView2::from_shape((n * width, n), &input[..width * n * n]).unwrap();
        let mut b_ab =
            ArrayViewMut2::from_shape((n * width, m_tot), &mut first_ab[..width * n * m_tot])
                .unwrap();
        ndarray::linalg::general_mat_mul(1.0, &a, &mo_ab.view(), 0.0, &mut b_ab);

        let b_view =
            ArrayView2::from_shape((n, width * m_tot), &first_ab[..width * n * m_tot]).unwrap();
        {
            let mut c_a =
                ArrayViewMut2::from_shape((ma, width * m_tot), &mut second[..ma * width * m_tot])
                    .unwrap();
            ndarray::linalg::general_mat_mul(1.0, &mo_a_t.view(), &b_view, 0.0, &mut c_a);
            for t in 0..width {
                let dst = &mut half_a[(start + t) * mp_a..(start + t + 1) * mp_a];
                let t_off = t * m_tot;
                for a_i in 0..ma {
                    let row_off = a_i * width * m_tot + t_off;
                    let a_base = a_i * (a_i + 1) / 2;
                    for b_i in 0..=a_i {
                        dst[a_base + b_i] = second[row_off + b_i];
                    }
                }
            }
        }
        {
            let mut c_b =
                ArrayViewMut2::from_shape((mb, width * m_tot), &mut second[..mb * width * m_tot])
                    .unwrap();
            ndarray::linalg::general_mat_mul(1.0, &mo_b_t.view(), &b_view, 0.0, &mut c_b);
            for t in 0..width {
                let dst = &mut half_b[(start + t) * mp_b..(start + t + 1) * mp_b];
                let t_off = t * m_tot + ma;
                for a_i in 0..mb {
                    let row_off = a_i * width * m_tot + t_off;
                    let a_base = a_i * (a_i + 1) / 2;
                    for b_i in 0..=a_i {
                        dst[a_base + b_i] = second[row_off + b_i];
                    }
                }
            }
        }
    }

    let mut res_aa = Array2::<Real>::zeros((mp_a, mp_a));
    let mut res_ab = Array2::<Real>::zeros((mp_a, mp_b));
    let mut res_bb = Array2::<Real>::zeros((mp_b, mp_b));
    let out_aa = res_aa.as_slice_mut().expect("contiguous res_aa");
    let out_ab = res_ab.as_slice_mut().expect("contiguous res_ab");
    let out_bb = res_bb.as_slice_mut().expect("contiguous res_bb");

    for start in (0..mp_a).step_by(batch) {
        let width = (mp_a - start).min(batch);
        for mu in 0..n {
            let uv_row = &uv_idx[mu * n..(mu + 1) * n];
            for (nu, &uv) in uv_row.iter().enumerate() {
                let src = &half_a[uv * mp_a + start..uv * mp_a + start + width];
                for t in 0..width {
                    input[(mu * width + t) * n + nu] = src[t];
                }
            }
        }
        let a = ArrayView2::from_shape((n * width, n), &input[..width * n * n]).unwrap();
        let mut b_ab =
            ArrayViewMut2::from_shape((n * width, m_tot), &mut first_ab[..width * n * m_tot])
                .unwrap();
        ndarray::linalg::general_mat_mul(1.0, &a, &mo_ab.view(), 0.0, &mut b_ab);

        let b_view =
            ArrayView2::from_shape((n, width * m_tot), &first_ab[..width * n * m_tot]).unwrap();
        {
            let mut c_a =
                ArrayViewMut2::from_shape((ma, width * m_tot), &mut second[..ma * width * m_tot])
                    .unwrap();
            ndarray::linalg::general_mat_mul(1.0, &mo_a_t.view(), &b_view, 0.0, &mut c_a);
            for a_i in 0..ma {
                let a_base = a_i * (a_i + 1) / 2;
                for b_i in 0..=a_i {
                    let ab = a_base + b_i;
                    let row = &mut out_aa[ab * mp_a + start..ab * mp_a + start + width];
                    for t in 0..width {
                        row[t] = second[a_i * width * m_tot + t * m_tot + b_i];
                    }
                }
            }
        }
        {
            let mut c_b =
                ArrayViewMut2::from_shape((mb, width * m_tot), &mut second[..mb * width * m_tot])
                    .unwrap();
            ndarray::linalg::general_mat_mul(1.0, &mo_b_t.view(), &b_view, 0.0, &mut c_b);
            for c_i in 0..mb {
                let c_base = c_i * (c_i + 1) / 2;
                for d_i in 0..=c_i {
                    let cd = c_base + d_i;
                    for t in 0..width {
                        out_ab[(start + t) * mp_b + cd] =
                            second[c_i * width * m_tot + t * m_tot + ma + d_i];
                    }
                }
            }
        }
    }

    for start in (0..mp_b).step_by(batch) {
        let width = (mp_b - start).min(batch);
        for mu in 0..n {
            let uv_row = &uv_idx[mu * n..(mu + 1) * n];
            for (nu, &uv) in uv_row.iter().enumerate() {
                let src = &half_b[uv * mp_b + start..uv * mp_b + start + width];
                for t in 0..width {
                    input[(mu * width + t) * n + nu] = src[t];
                }
            }
        }
        let a = ArrayView2::from_shape((n * width, n), &input[..width * n * n]).unwrap();
        let mut b =
            ArrayViewMut2::from_shape((n * width, mb), &mut first_ab[..width * n * mb]).unwrap();
        ndarray::linalg::general_mat_mul(1.0, &a, &mo_b.view(), 0.0, &mut b);
        let b = ArrayView2::from_shape((n, width * mb), &first_ab[..width * n * mb]).unwrap();
        let mut c =
            ArrayViewMut2::from_shape((mb, width * mb), &mut second[..width * mb * mb]).unwrap();
        ndarray::linalg::general_mat_mul(1.0, &mo_b_t.view(), &b, 0.0, &mut c);
        for c_i in 0..mb {
            let c_base = c_i * (c_i + 1) / 2;
            for d_i in 0..=c_i {
                let cd = c_base + d_i;
                let row = &mut out_bb[cd * mp_b + start..cd * mp_b + start + width];
                for t in 0..width {
                    row[t] = second[c_i * width * mb + t * mb + d_i];
                }
            }
        }
    }

    Ok((res_aa, res_ab, res_bb))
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
