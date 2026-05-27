//! DSTEDC: eigenvalues/eigenvectors of a symmetric tridiagonal matrix.
//!
//! Translated from LAPACK's dstedc.f.

use crate::{Error, Real, Result};
use ndarray::{s, Array2};

use super::dlaed0::dlaed0;
use super::dlamch::dlamch_eps;
use super::dlanst::{dlanst, NormType};
use super::dsteqr::dsteqr;
use super::dsterf::dsterf;
use super::ilaenv::ilaenv;
use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

#[allow(dead_code)]
pub(crate) fn dstedc(
    compz: char,
    d: &mut [Real],
    e: &mut [Real],
    z: &mut Array2<Real>,
) -> Result<()> {
    let n = d.len();
    let e = if e.len() == n.saturating_sub(1) {
        e
    } else if e.len() == n {
        &mut e[..n.saturating_sub(1)]
    } else {
        return Err(Error::InvalidInput(
            "DSTEDC: E length must be N or N-1".to_string(),
        ));
    };

    let (ldz, z_cols) = z.dim();
    let icompz = if lsame(compz, 'N') {
        0
    } else if lsame(compz, 'V') {
        1
    } else if lsame(compz, 'I') {
        2
    } else {
        -1
    };

    let mut info = 0;
    if icompz < 0 {
        info = -1;
    } else if ldz < 1 || (icompz > 0 && ldz < n.max(1)) {
        info = -6;
    } else if icompz > 0 && z_cols < n {
        return Err(Error::InvalidInput(format!(
            "DSTEDC: Z has {z_cols} columns but needs at least {n}"
        )));
    }
    if info != 0 {
        return Err(xerbla("DSTEDC", info));
    }

    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        if icompz != 0 {
            z[[0, 0]] = ONE;
        }
        return Ok(());
    }

    if icompz == 0 {
        return dsterf(d, e);
    }

    let smlsiz = ilaenv(9, "DSTEDC", " ", 0, 0, 0, 0) as usize;
    if n <= smlsiz {
        return dsteqr(compz, d, e, z);
    }

    if icompz == 2 {
        set_identity_prefix(z, n);
    }

    let orgnrm = dlanst(NormType::Max, d, e);
    if orgnrm == ZERO {
        return Ok(());
    }

    let eps = dlamch_eps();
    let mut start = 0usize;

    while start < n {
        let mut finish = start;
        while finish < n - 1 {
            let tiny = eps * d[finish].abs().sqrt() * d[finish + 1].abs().sqrt();
            if e[finish].abs() > tiny {
                finish += 1;
            } else {
                break;
            }
        }

        let m = finish - start + 1;
        if m == 1 {
            start = finish + 1;
            continue;
        }

        let mut d_sub = d[start..=finish].to_vec();
        let mut e_sub = e[start..finish].to_vec();
        let sub_norm = if m > smlsiz {
            let norm = dlanst(NormType::Max, &d_sub, &e_sub);
            if norm != ZERO {
                for value in &mut d_sub {
                    *value /= norm;
                }
                for value in &mut e_sub {
                    *value /= norm;
                }
            }
            norm
        } else {
            ONE
        };

        if icompz == 1 {
            let mut q = Array2::<Real>::zeros((m, m));
            if m > smlsiz {
                let mut qstore = Array2::<Real>::zeros((m, m));
                dlaed0(2, m, m, &mut d_sub, &mut e_sub, &mut q, &mut qstore)?;
            } else {
                dsteqr('I', &mut d_sub, &mut e_sub, &mut q)?;
            }

            multiply_z_block_by_q_in_place(z, n, start, m, &q);
        } else {
            let mut q = Array2::<Real>::zeros((m, m));
            if m > smlsiz {
                let mut qstore = Array2::<Real>::zeros((m, m));
                dlaed0(2, m, m, &mut d_sub, &mut e_sub, &mut q, &mut qstore)?;
            } else {
                dsteqr('I', &mut d_sub, &mut e_sub, &mut q)?;
            }
            z.slice_mut(s![start..=finish, start..=finish]).assign(&q);
        }

        if m > smlsiz && sub_norm != ZERO {
            for value in &mut d_sub {
                *value *= sub_norm;
            }
        }
        d[start..=finish].copy_from_slice(&d_sub);
        start = finish + 1;
    }

    // Selection sort minimizes eigenvector swaps, matching DSTEDC.
    for ii in 1..n {
        let i = ii - 1;
        let mut k = i;
        let mut p = d[i];
        for j in ii..n {
            if d[j] < p {
                k = j;
                p = d[j];
            }
        }
        if k != i {
            d[k] = d[i];
            d[i] = p;
            swap_columns(z, n, i, k);
        }
    }

    Ok(())
}

fn set_identity_prefix(z: &mut Array2<Real>, n: usize) {
    for i in 0..n {
        for j in 0..n {
            z[[i, j]] = if i == j { ONE } else { ZERO };
        }
    }
}

fn multiply_z_block_by_q_in_place(
    z: &mut Array2<Real>,
    n: usize,
    start_col: usize,
    m: usize,
    q: &Array2<Real>,
) {
    let mut source_row = vec![ZERO; m];
    let mut output_row = vec![ZERO; m];
    for row in 0..n {
        for col in 0..m {
            source_row[col] = z[[row, start_col + col]];
            output_row[col] = ZERO;
        }
        for left in 0..m {
            let scale = source_row[left];
            if scale != ZERO {
                for col in 0..m {
                    output_row[col] += scale * q[[left, col]];
                }
            }
        }
        for col in 0..m {
            z[[row, start_col + col]] = output_row[col];
        }
    }
}

fn swap_columns(z: &mut Array2<Real>, n: usize, i: usize, k: usize) {
    for row in 0..n {
        z.swap((row, i), (row, k));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn dstedc_compz_n_uses_dsterf_without_referencing_z() {
        let mut d = vec![2.0, 2.0];
        let mut e = vec![1.0];
        let mut z = Array2::<Real>::zeros((1, 1));

        dstedc('N', &mut d, &mut e, &mut z).unwrap();

        assert!((d[0] - 1.0).abs() < 1e-14);
        assert!((d[1] - 3.0).abs() < 1e-14);
    }

    #[test]
    fn dstedc_compz_i_small_solves_tridiagonal_vectors() {
        let mut d = vec![2.0, 2.0];
        let mut e = vec![1.0];
        let mut z = Array2::<Real>::zeros((2, 2));

        dstedc('I', &mut d, &mut e, &mut z).unwrap();

        assert!((d[0] - 1.0).abs() < 1e-14);
        assert!((d[1] - 3.0).abs() < 1e-14);

        let t = array![[2.0, 1.0], [1.0, 2.0]];
        let lhs = t.dot(&z);
        let mut rhs = z.clone();
        for j in 0..2 {
            for i in 0..2 {
                rhs[[i, j]] *= d[j];
            }
        }
        let residual = lhs - rhs;
        let residual_max = residual.iter().map(|v| v.abs()).fold(0.0_f64, Real::max);
        assert!(residual_max < 1e-12);

        let ortho = z.t().dot(&z) - Array2::<Real>::eye(2);
        let ortho_max = ortho.iter().map(|v| v.abs()).fold(0.0_f64, Real::max);
        assert!(ortho_max < 1e-12);
    }

    #[test]
    fn dstedc_compz_i_large_split_into_singletons_sorts_vectors() {
        let n = 30;
        let mut d: Vec<Real> = (0..n).rev().map(|value| value as Real).collect();
        let mut e = vec![0.0; n - 1];
        let mut z = Array2::<Real>::zeros((n, n));

        dstedc('I', &mut d, &mut e, &mut z).unwrap();

        for i in 0..n {
            assert_eq!(d[i], i as Real);
            assert_eq!(z[[n - 1 - i, i]], 1.0);
        }
    }

    #[test]
    fn dstedc_large_coupled_subproblem_uses_dlaed0_translation() {
        let n = 26;
        let mut d = vec![2.0; n];
        let mut e = vec![0.1; n - 1];
        let d_original = d.clone();
        let e_original = e.clone();
        let mut z = Array2::<Real>::zeros((n, n));

        dstedc('I', &mut d, &mut e, &mut z).unwrap();

        for pair in d.windows(2) {
            assert!(pair[0] <= pair[1]);
        }
        let ortho = z.t().dot(&z) - Array2::<Real>::eye(n);
        let ortho_max = ortho.iter().map(|v| v.abs()).fold(0.0_f64, Real::max);
        assert!(ortho_max < 1e-10);

        let t = Array2::<Real>::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                d_original[i]
            } else if i + 1 == j {
                e_original[i]
            } else if j + 1 == i {
                e_original[j]
            } else {
                0.0
            }
        });
        let lhs = t.dot(&z);
        let mut rhs = z.clone();
        for j in 0..n {
            for i in 0..n {
                rhs[[i, j]] *= d[j];
            }
        }
        let residual_max = (lhs - rhs).iter().map(|v| v.abs()).fold(0.0_f64, Real::max);
        assert!(residual_max < 1e-9);
    }
}
