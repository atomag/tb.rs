//! DLAED2: merge two eigensystems for a symmetric tridiagonal matrix split.
//!
//! This is a Rust/ndarray translation of LAPACK's `dlaed2.f`, keeping the
//! original variable names and control flow while switching storage to
//! Rust indexing (0-based).

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::dlamch::dlamch_eps;
use super::dlamrg::dlamrg;
use super::dlapy2::dlapy2;
use super::drot::drot;
use super::dscal::dscal;
use super::idamax::idamax;
use super::support::xerbla;

const MONE: Real = -1.0;
const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const TWO: Real = 2.0;
const EIGHT: Real = 8.0;

#[allow(dead_code)]
#[allow(clippy::many_single_char_names)]
pub(crate) fn dlaed2(
    k: &mut usize,
    n: usize,
    n1: usize,
    d: &mut [Real],
    q: &mut Array2<Real>,
    indxq: &mut [usize],
    rho: &mut Real,
    z: &mut [Real],
    dlamda: &mut [Real],
    w: &mut [Real],
    q2: &mut [Real],
    indx: &mut [usize],
    indxc: &mut [usize],
    indxp: &mut [usize],
    coltyp: &mut [usize],
) -> Result<()> {
    // 1) Argument checks (matching LAPACK-style parameter numbering).
    let mut info = 0i32;
    if d.len() < n {
        info = -4;
    } else if q.nrows() < n.max(1) {
        info = -6;
    } else if q.ncols() < n {
        info = -6;
    } else if n1 > n {
        info = -3;
    } else {
        let min_split = if n / 2 == 0 { 0 } else { 1 };
        if n1 < min_split || n / 2 < n1 {
            info = -3;
        }
    }
    if info != 0 {
        return Err(xerbla("DLAED2", info));
    }
    if indxq.len() < n
        || dlamda.len() < n
        || w.len() < n
        || z.len() < n
        || indx.len() < n
        || indxc.len() < n
        || indxp.len() < n
        || coltyp.len() < n.max(4)
    {
        return Err(Error::InvalidInput(
            "DLAED2: integer or output arrays do not have required length".to_string(),
        ));
    }

    let n2 = n
        .checked_sub(n1)
        .ok_or_else(|| Error::InvalidInput("DLAED2: N1 must not exceed N".to_string()))?;
    let q2_needed = n1
        .checked_mul(n1)
        .and_then(|lhs| lhs.checked_add(n2.saturating_mul(n2)))
        .ok_or_else(|| Error::InvalidInput("DLAED2: Q2 size check overflow".to_string()))?;
    if q2.len() < q2_needed {
        return Err(Error::InvalidInput(format!(
            "DLAED2: Q2 must have at least N1*N1 + N2*N2 elements, need {q2_needed}"
        )));
    }

    // 2) Quick return.
    *k = 0;
    if n == 0 {
        return Ok(());
    }

    // 3) RHO adjustment and normalization of the update vector.
    let n1p1 = n1;
    if *rho < ZERO {
        dscal(n2, MONE, &mut z[n1p1..], 1);
    }
    dscal(n, ONE / TWO.sqrt(), z, 1);
    *rho = (TWO * *rho).abs();

    // 4) Merge the eigenvalues into a permutation from the two subproblems.
    for i in n1..n {
        let idx = indxq[i];
        if idx >= n2 {
            return Err(Error::InvalidInput(
                "DLAED2: INDXQ entry for lower block is outside 0..N2-1".to_string(),
            ));
        }
        indxq[i] = idx + n1;
    }
    for i in 0..n {
        let idx = indxq[i];
        if idx >= n {
            return Err(Error::InvalidInput(
                "DLAED2: INDXQ has an index outside [0, N) after split adjustment".to_string(),
            ));
        }
        dlamda[i] = d[idx];
    }
    dlamrg(n1, n2, dlamda, 1, 1, indxc);
    for i in 0..n {
        let idx = indxc[i];
        if idx == 0 || idx > n {
            return Err(Error::InvalidInput(
                "DLAED2: DLAMRG returned an out-of-range permutation index".to_string(),
            ));
        }
        indxc[i] = idx - 1;
        indx[i] = indxq[indxc[i]];
    }

    // 5) Tolerance.
    let imax = idamax(n, z, 1).unwrap_or(0);
    let jmax = idamax(n, d, 1).unwrap_or(0);
    let eps = dlamch_eps();
    let tol = EIGHT * eps * d[jmax].abs().max(z[imax].abs());

    // 6) If the rank-1 update is small enough, do a pure permutation copy.
    if *rho * z[imax].abs() <= tol {
        let mut iq2 = 0usize;
        for j in 0..n {
            let i = indx[j];
            if i >= n {
                return Err(Error::InvalidInput(
                    "DLAED2: INDX entry is outside [0, N) in quick-return branch".to_string(),
                ));
            }
            copy_column_to_workspace(q, i, 0, n, q2, iq2);
            dlamda[j] = d[i];
            iq2 += n;
        }
        copy_q2_to_matrix(q2, 0, q, n, n);
        d.copy_from_slice(&dlamda[..n]);
        return Ok(());
    }

    // 7) Deflation scan.
    for i in 0..n1 {
        coltyp[i] = 1;
    }
    for i in n1..n {
        coltyp[i] = 3;
    }

    let mut k_local = 0usize;
    let mut k2 = n;
    let mut pj = 0usize;
    let mut j = 0usize;

    // Scan until first non-deflatable z component is found.
    loop {
        if j >= n {
            break;
        }
        let nj = indx[j];
        if *rho * z[nj].abs() <= tol {
            if k2 == 0 {
                return Err(Error::Numerical(
                    "DLAED2: internal K2 underflow while deflating".to_string(),
                ));
            }
            k2 -= 1;
            coltyp[nj] = 4;
            indxp[k2] = nj;
            j += 1;
        } else {
            pj = nj;
            break;
        }
    }
    if j >= n {
        return Err(Error::Numerical(
            "DLAED2: all entries were deflated after small-z scan".to_string(),
        ));
    }

    // Continue scan with previous non-deflated index in PJ.
    while j + 1 < n {
        j += 1;
        let nj = indx[j];
        if *rho * z[nj].abs() <= tol {
            if k2 == 0 {
                return Err(Error::Numerical(
                    "DLAED2: internal K2 underflow while deflating".to_string(),
                ));
            }
            k2 -= 1;
            coltyp[nj] = 4;
            indxp[k2] = nj;
            continue;
        }

        let mut s = z[pj];
        let mut c = z[nj];
        let tau = dlapy2(c, s);
        let t = d[nj] - d[pj];
        c /= tau;
        s = -s / tau;

        if (t * c * s).abs() <= tol {
            z[nj] = tau;
            z[pj] = ZERO;
            if coltyp[nj] != coltyp[pj] {
                coltyp[nj] = 2;
            }
            coltyp[pj] = 4;

            rotate_columns_in_place(q, pj, nj, c, s);

            let t = d[pj] * c * c + d[nj] * s * s;
            d[nj] = d[pj] * s * s + d[nj] * c * c;
            d[pj] = t;

            if k2 == 0 {
                return Err(Error::Numerical(
                    "DLAED2: internal deflation index underflow".to_string(),
                ));
            }
            k2 -= 1;
            let mut i = 1usize;
            loop {
                let source = k2 + i;
                let target = k2 + i - 1;
                if source < n && d[pj] < d[indxp[source]] {
                    indxp[target] = indxp[source];
                    i += 1;
                } else {
                    indxp[target] = pj;
                    break;
                }
            }
            pj = nj;
        } else {
            k_local += 1;
            dlamda[k_local - 1] = d[pj];
            w[k_local - 1] = z[pj];
            indxp[k_local - 1] = pj;
            pj = nj;
        }
    }

    // Record last active eigenpair.
    k_local += 1;
    dlamda[k_local - 1] = d[pj];
    w[k_local - 1] = z[pj];
    indxp[k_local - 1] = pj;
    *k = k_local;

    // 8) Count types and form permutation positions.
    let mut ctot = [0usize; 4];
    for i in 0..n {
        let ct = coltyp[i];
        match ct {
            1 => ctot[0] += 1,
            2 => ctot[1] += 1,
            3 => ctot[2] += 1,
            4 => ctot[3] += 1,
            _ => {
                return Err(Error::InvalidInput(
                    "DLAED2: COLTYP contains an invalid type marker".to_string(),
                ))
            }
        }
    }

    let mut psm = [0usize; 4];
    psm[0] = 0;
    psm[1] = ctot[0];
    psm[2] = psm[1] + ctot[1];
    psm[3] = psm[2] + ctot[2];
    *k = n - ctot[3];

    for j in 0..n {
        let js = indxp[j];
        if js >= n {
            return Err(Error::InvalidInput(
                "DLAED2: INDXP entry is outside [0, N)".to_string(),
            ));
        }
        let ct = coltyp[js];
        let dest = psm[ct - 1];
        indx[dest] = js;
        indxc[dest] = j;
        psm[ct - 1] = dest + 1;
    }

    // 9) Pack Q2 by column type.
    let mut i = 0usize;
    let mut iq2 = (ctot[0] + ctot[1]) * n1;
    let mut iq1_next = 0usize;
    for _ in 0..ctot[0] {
        let js = indx[i];
        copy_column_to_workspace(q, js, 0, n1, q2, iq1_next);
        z[i] = d[js];
        i += 1;
        iq1_next += n1;
    }

    for _ in 0..ctot[1] {
        let js = indx[i];
        copy_column_to_workspace(q, js, 0, n1, q2, iq1_next);
        copy_column_to_workspace(q, js, n1, n2, q2, iq2);
        z[i] = d[js];
        i += 1;
        iq1_next += n1;
        iq2 += n2;
    }

    for _ in 0..ctot[2] {
        let js = indx[i];
        copy_column_to_workspace(q, js, n1, n2, q2, iq2);
        z[i] = d[js];
        i += 1;
        iq2 += n2;
    }

    let iq2_deflated = iq2;
    for _ in 0..ctot[3] {
        let js = indx[i];
        copy_column_to_workspace(q, js, 0, n, q2, iq2);
        iq2 += n;
        z[i] = d[js];
        i += 1;
    }

    // 10) Copy deflated eigenvectors/values back into trailing slots.
    if *k < n {
        let mut iq = iq2_deflated;
        for j in 0..(n - *k) {
            copy_q2_to_column(q2, iq, q, *k + j, n);
            iq += n;
        }
        d[*k..n].copy_from_slice(&z[*k..n]);
    }

    // 11) Return CTOT for DLAED3.
    coltyp[0] = ctot[0];
    coltyp[1] = ctot[1];
    coltyp[2] = ctot[2];
    coltyp[3] = ctot[3];
    for value in coltyp.iter_mut().skip(4) {
        *value = 0;
    }

    Ok(())
}

#[inline]
fn copy_column_to_workspace(
    q: &Array2<Real>,
    column: usize,
    row_start: usize,
    len: usize,
    workspace: &mut [Real],
    workspace_start: usize,
) {
    for i in 0..len {
        workspace[workspace_start + i] = q[[row_start + i, column]];
    }
}

#[inline]
fn copy_q2_to_column(
    workspace: &[Real],
    workspace_start: usize,
    q: &mut Array2<Real>,
    column: usize,
    len: usize,
) {
    for i in 0..len {
        q[[i, column]] = workspace[workspace_start + i];
    }
}

fn copy_q2_to_matrix(
    workspace: &[Real],
    workspace_start: usize,
    q: &mut Array2<Real>,
    m: usize,
    n_cols: usize,
) {
    let mut src = workspace_start;
    for j in 0..n_cols {
        for i in 0..m {
            q[[i, j]] = workspace[src + i];
        }
        src += m;
    }
}

fn rotate_columns_in_place(q: &mut Array2<Real>, j: usize, k: usize, c: Real, s: Real) {
    let mut left = vec![0.0; q.nrows()];
    let mut right = vec![0.0; q.nrows()];

    for row in 0..q.nrows() {
        left[row] = q[[row, j]];
        right[row] = q[[row, k]];
    }
    drot(q.nrows(), &mut left, 1, &mut right, 1, c, s);

    for row in 0..q.nrows() {
        q[[row, j]] = left[row];
        q[[row, k]] = right[row];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn dlaed2_rejects_invalid_n1_split() {
        let mut d = vec![1.0, 2.0, 3.0, 4.0];
        let mut q = Array2::zeros((4, 4));
        let mut indxq = vec![0usize, 0, 1, 2];
        let mut rho = 0.5;
        let mut z = vec![0.0; 4];
        let mut dlamda = vec![0.0; 4];
        let mut w = vec![0.0; 4];
        let mut q2 = vec![0.0; 16];
        let mut indx = vec![0usize; 4];
        let mut indxc = vec![0usize; 4];
        let mut indxp = vec![0usize; 4];
        let mut coltyp = vec![0usize; 4];
        let mut k = 0usize;

        let err = dlaed2(
            &mut k,
            4,
            3,
            &mut d,
            &mut q,
            &mut indxq,
            &mut rho,
            &mut z,
            &mut dlamda,
            &mut w,
            &mut q2,
            &mut indx,
            &mut indxc,
            &mut indxp,
            &mut coltyp,
        )
        .unwrap_err();

        assert!(err.to_string().contains("illegal value"));
    }

    #[test]
    fn dlaed2_quick_return_reorders_columns_and_updates_d() {
        let mut k = 0usize;
        let n = 3usize;
        let n1 = 1usize;

        let d_input = [1.0, 2.0, 3.0];
        let mut d = d_input.to_vec();
        let mut q = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],];
        // First block picks column 0, lower block indices must be in 0..N2-1.
        let mut indxq = vec![0usize, 0, 1];
        let mut rho = 1.0;
        let mut z = vec![1e-30, 1e-30, 1e-30];
        let mut dlamda = vec![0.0; 3];
        let mut w = vec![0.0; 3];
        let mut q2 = vec![0.0; n * n];
        let mut indx = vec![0usize; 3];
        let mut indxc = vec![0usize; 3];
        let mut indxp = vec![0usize; 3];
        let mut coltyp = vec![0usize; 4];

        dlaed2(
            &mut k,
            n,
            n1,
            &mut d,
            &mut q,
            &mut indxq,
            &mut rho,
            &mut z,
            &mut dlamda,
            &mut w,
            &mut q2,
            &mut indx,
            &mut indxc,
            &mut indxp,
            &mut coltyp,
        )
        .unwrap();

        assert_eq!(k, 0);
        assert_eq!(d, d_input);
        assert_eq!(dlamda[..3], d_input);
        assert_eq!(
            q,
            ndarray::array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],]
        );
        assert_eq!(indxc[..3], [0, 1, 2]);
    }

    #[test]
    fn dlaed2_deflates_one_pair_when_eigenvalues_close() {
        let mut k = 0usize;
        let n = 2usize;
        let n1 = 1usize;

        let mut d = vec![1.0, 1.0 + 1e-15];
        let mut q = ndarray::Array2::eye(2);
        // INDXQ second half entry is in 0..N2-1.
        let mut indxq = vec![0usize, 0];
        let mut rho = 1.0;
        let mut z = vec![1.0, 1.0];
        let mut dlamda = vec![0.0; 2];
        let mut w = vec![0.0; 2];
        let mut q2 = vec![0.0; 4];
        let mut indx = vec![0usize; 2];
        let mut indxc = vec![0usize; 2];
        let mut indxp = vec![0usize; 2];
        let mut coltyp = vec![0usize; 4];

        dlaed2(
            &mut k,
            n,
            n1,
            &mut d,
            &mut q,
            &mut indxq,
            &mut rho,
            &mut z,
            &mut dlamda,
            &mut w,
            &mut q2,
            &mut indx,
            &mut indxc,
            &mut indxp,
            &mut coltyp,
        )
        .unwrap();

        assert_eq!(k, 1);
        assert_eq!(coltyp[..4], [0, 1, 0, 1]);
        assert!((dlamda[0] - (1.0 + 0.5e-15)).abs() < 1e-18);
        assert!((w[0] - 1.0).abs() < 1e-15);
        assert!((d[1] - 1.0).abs() < 1e-15);
    }
}
