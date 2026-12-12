//! DSTEDC: eigenvalues/eigenvectors of a symmetric tridiagonal matrix.
//!
//! Translated from LAPACK's dstedc.f.

use crate::{Error, Real, Result};
use ndarray::{s, Array2, ArrayRef2, ArrayViewMut2};

use super::dlaed0::dlaed0_with_scratch_vector_limit;
use super::dlamch::dlamch_eps;
use super::dlanst::{dlanst, NormType};
use super::dsteqr::dsteqr;
use super::dsterf::dsterf;
use super::ilaenv::ilaenv;
use super::scratch::{ScratchFrame, ScratchPool};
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
    let mut scratch = ScratchPool::new();
    dstedc_with_scratch(compz, d, e, z, &mut scratch)
}

#[allow(dead_code)]
pub(crate) fn dstedc_with_scratch(
    compz: char,
    d: &mut [Real],
    e: &mut [Real],
    z: &mut Array2<Real>,
    scratch: &mut ScratchPool,
) -> Result<()> {
    dstedc_with_scratch_vector_limit(compz, d, e, z, d.len(), scratch)
}

pub(crate) fn dstedc_with_scratch_vector_limit(
    compz: char,
    d: &mut [Real],
    e: &mut [Real],
    z: &mut Array2<Real>,
    vector_limit: usize,
    scratch: &mut ScratchPool,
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
    if icompz == 2 && z.dim() != (n, n) {
        *z = Array2::zeros((n, n));
    }
    let orgnrm = dlanst(NormType::Max, d, e);
    if orgnrm == ZERO {
        if icompz == 2 {
            z.fill(ZERO);
            z.diag_mut().fill(ONE);
        }
        return Ok(());
    }

    let frame = scratch.frame();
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
        // DLAED0 initializes its own square. Only split problems need
        // zeros between blocks and unit columns for isolated eigenvalues.
        if icompz == 2 && start == 0 && m < n {
            z.fill(ZERO);
            z.diag_mut().fill(ONE);
        }
        if m == 1 {
            start = finish + 1;
            continue;
        }

        let mut d_sub = frame.zeros::<Real>(m);
        d_sub.copy_from_slice(&d[start..=finish]);
        let mut e_sub = frame.zeros::<Real>(m - 1);
        e_sub.copy_from_slice(&e[start..finish]);
        let sub_norm = if m > smlsiz {
            let norm = if m == n {
                orgnrm
            } else {
                dlanst(NormType::Max, &d_sub, &e_sub)
            };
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

        // A split problem needs all block columns until the global sort.
        let block_limit = if icompz == 2 && m == n { vector_limit } else { m };
        let mut solve_block = |q: &mut ArrayRef2<Real>| -> Result<()> {
            if m <= smlsiz {
                return dsteqr('I', &mut d_sub, &mut e_sub, q);
            }
            let mut unused = ArrayViewMut2::from_shape((0, 0), &mut []).unwrap();
            dlaed0_with_scratch_vector_limit(
                2,
                m,
                m,
                &mut d_sub,
                &mut e_sub,
                q,
                &mut unused,
                block_limit,
                &frame,
            )
        };
        if icompz == 1 {
            // COMPZ='V' still needs the incoming basis for the product.
            let mut vectors = frame.zeros::<Real>(m * m);
            let mut q = ArrayViewMut2::from_shape((m, m), &mut vectors[..])
                .expect("DSTEDC: exact subproblem storage");
            solve_block(&mut q)?;
            multiply_z_block_by_q_in_place(z, n, start, m, &q, &frame);
        } else {
            solve_block(&mut z.slice_mut(s![start..=finish, start..=finish]))?;
        }
        if m > smlsiz && sub_norm != ZERO {
            for value in &mut d_sub {
                *value *= sub_norm;
            }
        }
        d[start..=finish].copy_from_slice(&d_sub);
        if block_limit < m {
            // The single unreduced block is already sorted by DLAED0.
            return Ok(());
        }
        start = finish + 1;
    }
    // A sorted spectrum needs no column swaps. Preserve the selection
    // order for overlapping blocks, including ties between blocks.
    if d.windows(2).all(|pair| pair[0] <= pair[1]) {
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
            for row in 0..n {
                z.swap((row, i), (row, k));
            }
        }
    }
    Ok(())
}

fn multiply_z_block_by_q_in_place(
    z: &mut ArrayRef2<Real>,
    n: usize,
    start_col: usize,
    m: usize,
    q: &ArrayRef2<Real>,
    frame: &ScratchFrame<'_>,
) {
    let mut source_row = frame.zeros::<Real>(m);
    let mut output_row = frame.zeros::<Real>(m);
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
