//! DLAED3: update eigenvalues/eigenvectors for the rank-one modified
//! tridiagonal divide-and-conquer step.
//!
//! Translated from LAPACK's `dlaed3.f`.

use crate::{Error, Real, Result};
use ndarray::{s, Array2, ArrayView2, ShapeBuilder};

use super::dcopy::dcopy;
use super::dgemm::dgemm_view;
use super::dlaed4::dlaed4;
use super::dnrm2::dnrm2;
use super::support::xerbla;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

pub(crate) struct Dlaed3Scratch {
    delta: Vec<Real>,
}

impl Dlaed3Scratch {
    pub(crate) fn new() -> Self {
        Self { delta: Vec::new() }
    }
}

#[allow(dead_code)]
pub(crate) fn dlaed3(
    k: usize,
    n: usize,
    n1: usize,
    d: &mut [Real],
    q: &mut Array2<Real>,
    rho: Real,
    d_lambda: &[Real],
    q2: &[Real],
    indx: &[usize],
    ctot: &[usize],
    w: &mut [Real],
    s: &mut [Real],
) -> Result<()> {
    let mut scratch = Dlaed3Scratch::new();
    dlaed3_with_scratch(
        k,
        n,
        n1,
        d,
        q,
        rho,
        d_lambda,
        q2,
        indx,
        ctot,
        w,
        s,
        &mut scratch,
    )
}

#[allow(dead_code)]
pub(crate) fn dlaed3_with_scratch(
    k: usize,
    n: usize,
    n1: usize,
    d: &mut [Real],
    q: &mut Array2<Real>,
    rho: Real,
    d_lambda: &[Real],
    q2: &[Real],
    indx: &[usize],
    ctot: &[usize],
    w: &mut [Real],
    s: &mut [Real],
    scratch: &mut Dlaed3Scratch,
) -> Result<()> {
    let n2 = n
        .checked_sub(n1)
        .ok_or_else(|| Error::InvalidInput("DLAED3: N1 must not exceed N".to_string()))?;

    let mut info = 0i32;
    if n < k {
        info = -2;
    } else if n < n1 {
        info = -3;
    } else if q.nrows() < n.max(1) {
        info = -6;
    } else if q.ncols() < k {
        info = -6;
    }
    if info != 0 {
        return Err(xerbla("DLAED3", info));
    }

    if k == 0 {
        return Ok(());
    }

    if d.len() < k {
        return Err(Error::InvalidInput(
            "DLAED3: D must have length at least K".to_string(),
        ));
    }
    if d_lambda.len() < k {
        return Err(Error::InvalidInput(
            "DLAED3: DLAMBDA must have length at least K".to_string(),
        ));
    }
    if w.len() < k {
        return Err(Error::InvalidInput(
            "DLAED3: W must have length at least K".to_string(),
        ));
    }
    if s.len() < k {
        return Err(Error::InvalidInput(
            "DLAED3: S must have length at least K".to_string(),
        ));
    }
    if indx.len() < k {
        return Err(Error::InvalidInput(
            "DLAED3: INDX must have length at least K".to_string(),
        ));
    }
    if ctot.len() < 4 {
        return Err(Error::InvalidInput(
            "DLAED3: CTOT must have length at least 4".to_string(),
        ));
    }

    if ctot[..4].iter().sum::<usize>() > n {
        return Err(Error::InvalidInput(
            "DLAED3: CTOT entries exceed N".to_string(),
        ));
    }

    let n12 = ctot[0] + ctot[1];
    let n23 = ctot[1] + ctot[2];
    if n12 > n || n23 > n {
        return Err(Error::InvalidInput(
            "DLAED3: CTOT-derived block sizes exceed N".to_string(),
        ));
    }

    let workspace_rows = (n1 + 1).max(n12).max(n23);
    if s.len() < workspace_rows.saturating_mul(k) {
        return Err(Error::InvalidInput(format!(
            "DLAED3: S must have length at least {}",
            workspace_rows.saturating_mul(k)
        )));
    }

    let q2_size = n1
        .saturating_mul(n12)
        .saturating_add(n2.saturating_mul(n23));
    if q2.len() < q2_size {
        return Err(Error::InvalidInput(format!(
            "DLAED3: Q2 must have length at least {}",
            q2_size
        )));
    }

    for &index in &indx[..k] {
        if index >= k {
            return Err(Error::InvalidInput(
                "DLAED3: INDX contains an entry outside 0..K-1".to_string(),
            ));
        }
    }

    //  10: Find eigenvalues by inverse iteration and corresponding eigenvectors.
    scratch.delta.resize(k, ZERO);
    for j in 0..k {
        let delta = &mut scratch.delta[..k];
        let dlam = dlaed4(k, j, d_lambda, &w[..k], delta, rho)?;
        d[j] = dlam;
        for i in 0..k {
            q[[i, j]] = delta[i];
        }
    }

    //  K == 1: skip eigenvector reconstruction in this branch
    //  K == 2: copy rows according to permutation and then skip updates
    if k > 2 {
        //  Compute updated W.
        dcopy(k, w, 1, s, 1);

        for j in 0..k {
            w[j] = q[[j, j]];
        }

        for j in 0..k {
            for i in 0..j {
                w[i] = w[i] * (q[[i, j]] / (d_lambda[i] - d_lambda[j]));
            }
            for i in (j + 1)..k {
                w[i] = w[i] * (q[[i, j]] / (d_lambda[i] - d_lambda[j]));
            }
        }

        for i in 0..k {
            w[i] = (-w[i]).sqrt().copysign(s[i]);
        }

        //  Compute eigenvectors of the modified rank-1 modification.
        for j in 0..k {
            for i in 0..k {
                s[i] = w[i] / q[[i, j]];
            }
            let temp = dnrm2(k, s, 1);
            if temp == ZERO {
                return Err(Error::Numerical(
                    "DLAED3: zero-norm eigenvector encountered while reconstructing vectors"
                        .to_string(),
                ));
            }
            for i in 0..k {
                let ii = indx[i];
                q[[i, j]] = s[ii] / temp;
            }
        }
    } else if k == 2 {
        //  K == 2: Apply INDX permutation to the first two rows only.
        for j in 0..k {
            let w0 = q[[0, j]];
            let w1 = q[[1, j]];
            w[0] = w0;
            w[1] = w1;
            let i0 = indx[0];
            let i1 = indx[1];
            q[[0, j]] = w[i0];
            q[[1, j]] = w[i1];
        }
    }

    //  Compute the updated eigenvectors.
    let n12 = ctot[0] + ctot[1];
    let n23 = ctot[1] + ctot[2];
    let iq2 = n1 * n12;

    if n23 != 0 {
        copy_rows_to_fortran_workspace(q, ctot[0], n23, k, s, n23);
        let a = fortran_matrix_view(q2, n2, n23, n2, iq2)?;
        let b = fortran_matrix_view(s, n23, k, n23, 0)?;
        dgemm_view(
            'N',
            'N',
            n2,
            k,
            n23,
            ONE,
            a,
            b,
            ZERO,
            q.slice_mut(s![n1..n1 + n2, 0..k]),
        )?;
    } else {
        for i in 0..n2 {
            for j in 0..k {
                q[[n1 + i, j]] = ZERO;
            }
        }
    }

    copy_rows_to_fortran_workspace(q, 0, n12, k, s, n12);
    if n12 != 0 {
        let a = fortran_matrix_view(q2, n1, n12, n1, 0)?;
        let b = fortran_matrix_view(s, n12, k, n12, 0)?;
        dgemm_view(
            'N',
            'N',
            n1,
            k,
            n12,
            ONE,
            a,
            b,
            ZERO,
            q.slice_mut(s![0..n1, 0..k]),
        )?;
    } else {
        for i in 0..n1 {
            for j in 0..k {
                q[[i, j]] = ZERO;
            }
        }
    }

    Ok(())
}

fn copy_rows_to_fortran_workspace(
    q: &Array2<Real>,
    q_row_start: usize,
    nrows: usize,
    ncols: usize,
    workspace: &mut [Real],
    ldw: usize,
) {
    for j in 0..ncols {
        for i in 0..nrows {
            workspace[i + j * ldw] = q[[q_row_start + i, j]];
        }
    }
}

fn fortran_matrix_view(
    source: &[Real],
    rows: usize,
    cols: usize,
    ld: usize,
    offset: usize,
) -> Result<ArrayView2<'_, Real>> {
    if rows == 0 || cols == 0 {
        return ArrayView2::from_shape((rows, cols).strides((1, ld.max(1))), &[])
            .map_err(|err| Error::InvalidInput(format!("DLAED3: invalid empty view: {err}")));
    }
    let needed = offset + (cols - 1) * ld + rows;
    if source.len() < needed {
        return Err(Error::InvalidInput(format!(
            "DLAED3: Fortran workspace view needs {needed} values, got {}",
            source.len()
        )));
    }
    ArrayView2::from_shape((rows, cols).strides((1, ld)), &source[offset..])
        .map_err(|err| Error::InvalidInput(format!("DLAED3: invalid workspace view: {err}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlaed3_quick_return_if_k_is_zero() {
        let n = 3usize;
        let mut d = vec![1.0, 2.0, 3.0];
        let d_orig = d.clone();
        let mut q = ndarray::Array2::<Real>::eye(3);
        let mut w: [Real; 0] = [];
        let mut s = [0.0; 0];
        assert!(dlaed3(
            0,
            n,
            1,
            &mut d,
            &mut q,
            1.0,
            &[],
            &[],
            &[],
            &[0, 0, 0, 0],
            &mut w,
            &mut s
        )
        .is_ok());
        assert_eq!(d, d_orig);
        assert_eq!(q, ndarray::Array2::<Real>::eye(3));
    }

    #[test]
    fn dlaed3_rejects_k_greater_than_n() {
        let mut d = [1.0, 2.0];
        let mut q = ndarray::Array2::<Real>::zeros((2, 2));
        let mut w = [1.0, 1.0];
        let mut s = [0.0; 2];

        let err = dlaed3(
            3,
            2,
            1,
            &mut d,
            &mut q,
            1.0,
            &[1.0, 2.0],
            &[],
            &[0, 1, 0, 0],
            &[0, 0, 0, 0],
            &mut w,
            &mut s,
        )
        .unwrap_err();

        assert!(err.to_string().contains("DLAED3"));
    }

    #[test]
    fn dlaed3_k_two_updates_roots_and_zeroes_deflated_workspace() {
        let n = 2usize;
        let k = 2usize;
        let n1 = 1usize;
        let mut d = vec![2.5, 3.5];
        let mut q = ndarray::Array2::<Real>::zeros((n, k));
        let mut w = vec![-0.4, -0.7];
        let mut s = vec![0.0; (n1 + 1) * k];

        let mut expected = vec![0.0; k];
        for j in 0..k {
            let mut delta = vec![0.0; k];
            expected[j] = dlaed4(k, j, &d[..k], &w, &mut delta, 1.0).unwrap();
        }
        let d_lambda = d[..k].to_vec();

        dlaed3(
            k,
            n,
            n1,
            &mut d,
            &mut q,
            1.0,
            &d_lambda,
            &[],
            &[0, 1],
            &[0, 0, 0, 2],
            &mut w,
            &mut s,
        )
        .unwrap();

        assert_eq!(d[0], expected[0]);
        assert_eq!(d[1], expected[1]);
        assert_eq!(q.iter().copied().sum::<Real>(), 0.0);
    }

    #[test]
    fn dlaed3_k_three_reconstructs_roots_with_no_active_blocks() {
        let n = 3usize;
        let k = 3usize;
        let n1 = 1usize;
        let mut d = vec![1.2, 2.3, 3.4];
        let mut q = ndarray::Array2::<Real>::zeros((n, k));
        let mut w = vec![-0.3, -0.6, -0.9];
        let mut expected = vec![0.0; k];
        let mut s = vec![0.0; (n1 + 1) * k];

        for j in 0..k {
            let mut delta = vec![0.0; k];
            expected[j] = dlaed4(k, j, &d[..k], &w, &mut delta, 0.75).unwrap();
        }
        let d_lambda = d[..k].to_vec();

        dlaed3(
            k,
            n,
            n1,
            &mut d,
            &mut q,
            0.75,
            &d_lambda,
            &[],
            &[0, 1, 2],
            &[0, 0, 0, 3],
            &mut w,
            &mut s,
        )
        .unwrap();

        assert_eq!(d, expected);
        assert!(q.iter().all(|value| value.is_finite()));
        assert_eq!(q.iter().copied().sum::<Real>(), 0.0);
    }
}
