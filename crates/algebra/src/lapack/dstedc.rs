//! DSTEDC: eigenvalues/eigenvectors of a symmetric tridiagonal matrix.
//!
//! Translated from LAPACK's dstedc.f.

use crate::{Error, Real, Result};
use ndarray::{s, Array2};

use super::dlaed0::{dlaed0_with_scratch_vector_limit, Dlaed0Scratch};
use super::dlamch::dlamch_eps;
use super::dlanst::{dlanst, NormType};
use super::dsteqr::dsteqr;
use super::dsterf::dsterf;
use super::ilaenv::ilaenv;
use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

pub(crate) struct DstedcScratch {
    d_sub: Vec<Real>,
    e_sub: Vec<Real>,
    q: Array2<Real>,
    qstore: Array2<Real>,
    z_source_row: Vec<Real>,
    z_output_row: Vec<Real>,
    dlaed0: Dlaed0Scratch,
}

impl DstedcScratch {
    pub(crate) fn new() -> Self {
        Self {
            d_sub: Vec::new(),
            e_sub: Vec::new(),
            q: Array2::zeros((0, 0)),
            qstore: Array2::zeros((0, 0)),
            z_source_row: Vec::new(),
            z_output_row: Vec::new(),
            dlaed0: Dlaed0Scratch::new(),
        }
    }
}

#[allow(dead_code)]
pub(crate) fn dstedc(
    compz: char,
    d: &mut [Real],
    e: &mut [Real],
    z: &mut Array2<Real>,
) -> Result<()> {
    let mut scratch = DstedcScratch::new();
    dstedc_with_scratch(compz, d, e, z, &mut scratch)
}

#[allow(dead_code)]
pub(crate) fn dstedc_with_scratch(
    compz: char,
    d: &mut [Real],
    e: &mut [Real],
    z: &mut Array2<Real>,
    scratch: &mut DstedcScratch,
) -> Result<()> {
    let vector_limit = d.len();
    dstedc_with_scratch_vector_limit(compz, d, e, z, vector_limit, scratch)
}

#[allow(dead_code)]
pub(crate) fn dstedc_with_scratch_vector_limit(
    compz: char,
    d: &mut [Real],
    e: &mut [Real],
    z: &mut Array2<Real>,
    vector_limit: usize,
    scratch: &mut DstedcScratch,
) -> Result<()> {
    let n = d.len();
    let vector_limit = vector_limit.min(n);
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
    } else if icompz == 1 && z_cols < n {
        return Err(Error::InvalidInput(format!(
            "DSTEDC: Z has {z_cols} columns but COMPZ='V' needs at least {n}"
        )));
    } else if icompz == 2 && z_cols < vector_limit {
        return Err(Error::InvalidInput(format!(
            "DSTEDC: Z has {z_cols} columns but the requested prefix needs at least {vector_limit}"
        )));
    }
    if info != 0 {
        return Err(xerbla("DSTEDC", info));
    }

    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        if icompz != 0 && vector_limit > 0 {
            z[[0, 0]] = ONE;
        }
        return Ok(());
    }

    if icompz == 0 {
        return dsterf(d, e);
    }

    let smlsiz = ilaenv(9, "DSTEDC", " ", 0, 0, 0, 0) as usize;
    if n <= smlsiz {
        if icompz == 2 && z.ncols() < n {
            *z = Array2::zeros((n, n));
        }
        return dsteqr(compz, d, e, z);
    }

    let eps = dlamch_eps();
    let use_root_limit = icompz == 2
        && vector_limit < n
        && e.iter().enumerate().all(|(i, value)| {
            let tiny = eps * d[i].abs().sqrt() * d[i + 1].abs().sqrt();
            value.abs() > tiny
        });

    if icompz == 2 {
        if use_root_limit {
            if z.dim() != (n, vector_limit) {
                *z = Array2::zeros((n, vector_limit));
            } else {
                z.fill(ZERO);
            }
            for i in 0..vector_limit {
                z[[i, i]] = ONE;
            }
        } else {
            if z.dim() != (n, n) {
                *z = Array2::zeros((n, n));
            }
            set_identity_prefix(z, n);
        }
    }

    let orgnrm = dlanst(NormType::Max, d, e);
    if orgnrm == ZERO {
        return Ok(());
    }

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

        scratch.d_sub.resize(m, ZERO);
        scratch.d_sub.copy_from_slice(&d[start..=finish]);
        scratch.e_sub.resize(m.saturating_sub(1), ZERO);
        scratch.e_sub.copy_from_slice(&e[start..finish]);
        let sub_norm = if m > smlsiz {
            let norm = dlanst(NormType::Max, &scratch.d_sub, &scratch.e_sub);
            if norm != ZERO {
                for value in &mut scratch.d_sub {
                    *value /= norm;
                }
                for value in &mut scratch.e_sub {
                    *value /= norm;
                }
            }
            norm
        } else {
            ONE
        };

        ensure_square(&mut scratch.q, m);
        scratch.q.fill(ZERO);
        if icompz == 1 {
            if m > smlsiz {
                ensure_square(&mut scratch.qstore, m);
                scratch.qstore.fill(ZERO);
                dlaed0_with_scratch_vector_limit(
                    2,
                    m,
                    m,
                    &mut scratch.d_sub,
                    &mut scratch.e_sub,
                    &mut scratch.q,
                    &mut scratch.qstore,
                    m,
                    &mut scratch.dlaed0,
                )?;
            } else {
                dsteqr('I', &mut scratch.d_sub, &mut scratch.e_sub, &mut scratch.q)?;
            }

            multiply_z_block_by_q_in_place(
                z,
                n,
                start,
                m,
                &scratch.q,
                &mut scratch.z_source_row,
                &mut scratch.z_output_row,
            );
        } else {
            if m > smlsiz {
                ensure_square(&mut scratch.qstore, m);
                scratch.qstore.fill(ZERO);
                let block_limit = if use_root_limit { vector_limit } else { m };
                dlaed0_with_scratch_vector_limit(
                    2,
                    m,
                    m,
                    &mut scratch.d_sub,
                    &mut scratch.e_sub,
                    &mut scratch.q,
                    &mut scratch.qstore,
                    block_limit,
                    &mut scratch.dlaed0,
                )?;
            } else {
                dsteqr('I', &mut scratch.d_sub, &mut scratch.e_sub, &mut scratch.q)?;
            }
            if use_root_limit {
                z.slice_mut(s![start..=finish, ..vector_limit])
                    .assign(&scratch.q.slice(s![..m, ..vector_limit]));
            } else {
                z.slice_mut(s![start..=finish, start..=finish])
                    .assign(&scratch.q);
            }
        }

        if m > smlsiz && sub_norm != ZERO {
            for value in &mut scratch.d_sub {
                *value *= sub_norm;
            }
        }
        d[start..=finish].copy_from_slice(&scratch.d_sub);
        start = finish + 1;
    }

    if use_root_limit {
        // A single unreduced block is sorted by DLAED0 itself, and its final
        // permutation already materialized exactly the requested prefix.
        return Ok(());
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

fn ensure_square(matrix: &mut Array2<Real>, n: usize) {
    if matrix.dim() != (n, n) {
        *matrix = Array2::zeros((n, n));
    }
}

fn multiply_z_block_by_q_in_place(
    z: &mut Array2<Real>,
    n: usize,
    start_col: usize,
    m: usize,
    q: &Array2<Real>,
    source_row: &mut Vec<Real>,
    output_row: &mut Vec<Real>,
) {
    source_row.resize(m, ZERO);
    output_row.resize(m, ZERO);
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
    fn dstedc_root_limit_matches_full_prefix_bitwise() {
        let n = 76;
        let limit = 50;
        let d_original = (0..n)
            .map(|i| 1.8 + 0.011 * i as Real + 0.001 * (i % 9) as Real)
            .collect::<Vec<_>>();
        let e_original = (0..n - 1)
            .map(|i| 0.06 + 0.002 * (i % 6) as Real)
            .collect::<Vec<_>>();

        let mut d_full = d_original.clone();
        let mut e_full = e_original.clone();
        let mut z_full = Array2::<Real>::zeros((n, n));
        dstedc('I', &mut d_full, &mut e_full, &mut z_full).unwrap();

        let mut d_limited = d_original.clone();
        let mut e_limited = e_original.clone();
        let mut z_limited = Array2::<Real>::zeros((n, limit));
        let mut scratch = DstedcScratch::new();
        dstedc_with_scratch_vector_limit(
            'I',
            &mut d_limited,
            &mut e_limited,
            &mut z_limited,
            limit,
            &mut scratch,
        )
        .unwrap();

        assert_eq!(z_limited.dim(), (n, limit));
        assert!(d_limited
            .iter()
            .zip(&d_full)
            .all(|(actual, expected)| actual.to_bits() == expected.to_bits()));
        for row in 0..n {
            for col in 0..limit {
                assert_eq!(
                    z_limited[[row, col]].to_bits(),
                    z_full[[row, col]].to_bits()
                );
            }
        }

        let ortho = z_limited.t().dot(&z_limited) - Array2::<Real>::eye(limit);
        let ortho_max = ortho.iter().map(|v| v.abs()).fold(0.0_f64, Real::max);
        assert!(ortho_max < 1.0e-9);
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
        let mut rhs = z_limited.clone();
        for col in 0..limit {
            rhs.column_mut(col)
                .mapv_inplace(|value| value * d_limited[col]);
        }
        let residual = t.dot(&z_limited) - rhs;
        let residual_max = residual.iter().map(|v| v.abs()).fold(0.0_f64, Real::max);
        assert!(residual_max < 1.0e-8);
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
