//! DLAED8: merge eigenvalues and deflate secular equation for the dense
//! divide-and-conquer eigensolver.
//!
//! Translated from LAPACK's `dlaed8.f`.  Used when the original matrix is
//! dense (ICOMPQ = 0 or 1 in DSTEDC).
//!
//! Q2 is stored column-major (Fortran layout) in a flat `&mut [Real]` slice
//! with leading dimension LDQ2.

use crate::{Real, Result};
use ndarray::Array2;

use super::dcopy::dcopy;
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
pub(crate) fn dlaed8(
    icompq: i32,
    k: &mut usize,
    n: usize,
    qsiz: usize,
    d: &mut [Real],
    q: &mut Array2<Real>,
    ldq: usize,
    indxq: &mut [usize],
    rho: &mut Real,
    cutpnt: usize,
    z: &mut [Real],
    dlambda: &mut [Real],
    q2: &mut [Real],
    ldq2: usize,
    w: &mut [Real],
    perm: &mut [usize],
    givptr: &mut usize,
    givcol: &mut [[usize; 2]],
    givnum: &mut [[Real; 2]],
    indxp: &mut [usize],
    indx: &mut [usize],
) -> Result<()> {
    // Test the input parameters.
    let mut info = 0i32;
    if !(0..=1).contains(&icompq) {
        info = -1;
    } else if icompq == 1 && qsiz < n {
        info = -4;
    } else if icompq == 1 && ldq < n.max(1) {
        info = -7;
    } else if cutpnt < n.min(1) || cutpnt > n {
        info = -10;
    } else if ldq2 < n.max(1) {
        info = -14;
    }
    if info != 0 {
        return Err(xerbla("DLAED8", info));
    }

    // Need to initialize GIVPTR to 0 here in case of quick exit.
    *givptr = 0;

    // Quick return if possible.
    if n == 0 {
        return Ok(());
    }

    let n1 = cutpnt;
    let n2 = n - n1;
    let n1p1 = n1;

    if *rho < ZERO {
        dscal(n2, MONE, &mut z[n1p1..], 1);
    }

    // Normalize z so that norm(z) = 1
    let t = ONE / TWO.sqrt();
    for j in 0..n {
        indx[j] = j + 1;
    }
    dscal(n, t, z, 1);
    *rho = (TWO * *rho).abs();

    // Sort the eigenvalues into increasing order.
    for i in n1..n {
        indxq[i] += n1;
    }
    for i in 0..n {
        dlambda[i] = d[indxq[i]];
        w[i] = z[indxq[i]];
    }
    dlamrg(n1, n2, dlambda, 1, 1, indx);
    for i in 0..n {
        d[i] = dlambda[indx[i] - 1];
        z[i] = w[indx[i] - 1];
    }

    // Calculate the allowable deflation tolerance.
    let imax = idamax(n, z, 1).unwrap_or(0);
    let jmax = idamax(n, d, 1).unwrap_or(0);
    let eps = dlamch_eps();
    let tol = EIGHT * eps * d[jmax].abs();

    // If the rank-1 modifier is small enough, no more needs to be done.
    if *rho * z[imax].abs() <= tol {
        *k = 0;
        if icompq == 0 {
            for j in 0..n {
                perm[j] = indxq[indx[j] - 1];
            }
        } else {
            for j in 0..n {
                perm[j] = indxq[indx[j] - 1];
                copy_q_column_to_q2(q, perm[j], qsiz, q2, j, ldq2);
            }
            copy_q2_all_columns_to_q(q2, ldq2, q, qsiz, n);
        }
        return Ok(());
    }

    // If there are multiple eigenvalues then the problem deflates.  Here
    // the number of equal eigenvalues are found.  As each equal
    // eigenvalue is found, an elementary reflector is computed to rotate
    // the corresponding eigensubspace so that the corresponding
    // components of Z are zero in this new basis.
    //
    // Fortran flow: DO 70 J = 1,N -> 80 -> GO TO 80 -> 100 -> 110.
    let mut k_local = 0usize;
    let mut k2 = n + 1;
    let mut jlam = 0usize;
    let mut j = 0usize;

    // DO 70 J = 1, N -- scan for first non-deflatable z.
    while j < n {
        if *rho * z[j].abs() <= tol {
            // Deflate due to small z component.
            k2 -= 1;
            indxp[k2 - 1] = j;
            if j == n - 1 {
                // jump to 110
                // no active eigenvalues were recorded; in this branch the
                // RHO * |z(IMAX)| > TOL check above guarantees jlam gets set
                // before we ever reach this path, so this is unreachable.
                // Still: record nothing and let INDXP contain only deflated
                // entries.  The Fortran would read uninitialized JLAM at 110.
                break;
            }
        } else {
            jlam = j;
            // jump to 80 (skip the rest of DO 70)
            j += 1;
            break;
        }
        j += 1;
    }

    // 80 CONTINUE: J has already been incremented once (J = J + 1).
    // The loop below jumps back here via "continue 'outer".
    while j < n {
        if *rho * z[j].abs() <= tol {
            // Deflate due to small z component.
            k2 -= 1;
            indxp[k2 - 1] = j;
        } else {
            // Check if eigenvalues are close enough to allow deflation.
            let s = z[jlam];
            let c = z[j];

            // Find sqrt(a**2+b**2) without overflow or destructive underflow.
            let tau = dlapy2(c, s);
            let t_val = d[j] - d[jlam];
            let c_norm = c / tau;
            let s_norm = -s / tau;
            if (t_val * c_norm * s_norm).abs() <= tol {
                // Deflation is possible.
                z[j] = tau;
                z[jlam] = ZERO;

                // Record the appropriate Givens rotation.
                *givptr += 1;
                let gi = *givptr - 1; // 0-based
                givcol[gi][0] = indxq[indx[jlam] - 1];
                givcol[gi][1] = indxq[indx[j] - 1];
                givnum[gi][0] = c_norm;
                givnum[gi][1] = s_norm;
                if icompq == 1 {
                    rotate_q_columns(q, qsiz, givcol[gi][0], givcol[gi][1], c_norm, s_norm);
                }
                let t_rot = d[jlam] * c_norm * c_norm + d[j] * s_norm * s_norm;
                d[j] = d[jlam] * s_norm * s_norm + d[j] * c_norm * c_norm;
                d[jlam] = t_rot;
                k2 -= 1;
                let mut ii = 1usize;
                // 90 CONTINUE: insert jlam into sorted INDXP.
                loop {
                    if k2 + ii <= n {
                        if d[jlam] < d[indxp[k2 + ii - 1]] {
                            indxp[k2 + ii - 2] = indxp[k2 + ii - 1];
                            indxp[k2 + ii - 1] = jlam;
                            ii += 1;
                            continue;
                        }
                    }
                    indxp[k2 + ii - 2] = jlam;
                    break;
                }
                jlam = j;
            } else {
                k_local += 1;
                w[k_local - 1] = z[jlam];
                dlambda[k_local - 1] = d[jlam];
                indxp[k_local - 1] = jlam;
                jlam = j;
            }
        }
        j += 1;
    }

    // 100 CONTINUE: record the last eigenvalue.
    k_local += 1;
    w[k_local - 1] = z[jlam];
    dlambda[k_local - 1] = d[jlam];
    indxp[k_local - 1] = jlam;

    // 110 CONTINUE: fall-through for the all-deflated case as well.

    // Sort the eigenvalues and corresponding eigenvectors into DLAMBDA
    // and Q2 respectively.
    if icompq == 0 {
        for jj in 0..n {
            let jp = indxp[jj];
            dlambda[jj] = d[jp];
            perm[jj] = indxq[indx[jp] - 1];
        }
    } else {
        for jj in 0..n {
            let jp = indxp[jj];
            dlambda[jj] = d[jp];
            perm[jj] = indxq[indx[jp] - 1];
            copy_q_column_to_q2(q, perm[jj], qsiz, q2, jj, ldq2);
        }
    }

    // The deflated eigenvalues and their corresponding vectors go back
    // into the last N - K slots of D and Q respectively.
    *k = k_local;
    if k_local < n {
        let nk = n - k_local;
        if icompq == 0 {
            dcopy(nk, &dlambda[k_local..], 1, &mut d[k_local..], 1);
        } else {
            dcopy(nk, &dlambda[k_local..], 1, &mut d[k_local..], 1);
            copy_q2_block_to_q(q2, ldq2, k_local, q, k_local, qsiz, nk);
        }
    }

    Ok(())
}

fn copy_q_column_to_q2(
    q: &Array2<Real>,
    q_col: usize,
    qsiz: usize,
    q2: &mut [Real],
    q2_col: usize,
    ldq2: usize,
) {
    for i in 0..qsiz {
        q2[i + q2_col * ldq2] = q[[i, q_col]];
    }
}

fn copy_q2_all_columns_to_q(q2: &[Real], ldq2: usize, q: &mut Array2<Real>, qsiz: usize, n: usize) {
    for j in 0..n {
        for i in 0..qsiz {
            q[[i, j]] = q2[i + j * ldq2];
        }
    }
}

fn copy_q2_block_to_q(
    q2: &[Real],
    ldq2: usize,
    q2_start_col: usize,
    q: &mut Array2<Real>,
    q_start_col: usize,
    qsiz: usize,
    ncols: usize,
) {
    for j in 0..ncols {
        for i in 0..qsiz {
            q[[i, q_start_col + j]] = q2[i + (q2_start_col + j) * ldq2];
        }
    }
}

fn rotate_q_columns(
    q: &mut Array2<Real>,
    qsiz: usize,
    col_a: usize,
    col_b: usize,
    c: Real,
    s: Real,
) {
    let mut left = vec![0.0; qsiz];
    let mut right = vec![0.0; qsiz];
    for row in 0..qsiz {
        left[row] = q[[row, col_a]];
        right[row] = q[[row, col_b]];
    }
    drot(qsiz, &mut left, 1, &mut right, 1, c, s);
    for row in 0..qsiz {
        q[[row, col_a]] = left[row];
        q[[row, col_b]] = right[row];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlaed8_quick_return_when_rho_tiny() {
        let n = 3;
        let qsiz = 3;
        let mut k = 0;
        let mut d = vec![1.0, 2.0, 3.0];
        let mut q = Array2::<Real>::eye(qsiz);
        // cutpnt=2 (n1=2, n2=1): first block local indices 0,1; second block local index 0
        let mut indxq = vec![0usize, 1, 0];
        let mut rho = 1.0;
        let cutpnt = 2;
        let mut z = vec![1e-30, 1e-30, 1e-30];
        let mut dlambda = vec![0.0; n];
        let mut q2 = vec![0.0; qsiz * n];
        let mut w = vec![0.0; n];
        let mut perm = vec![0usize; n];
        let mut givptr = 0;
        let mut givcol = vec![[0, 0]; n];
        let mut givnum = vec![[0.0, 0.0]; n];
        let mut indxp = vec![0usize; n];
        let mut indx = vec![0usize; n];

        dlaed8(
            1,
            &mut k,
            n,
            qsiz,
            &mut d,
            &mut q,
            qsiz,
            &mut indxq,
            &mut rho,
            cutpnt,
            &mut z,
            &mut dlambda,
            &mut q2,
            qsiz,
            &mut w,
            &mut perm,
            &mut givptr,
            &mut givcol,
            &mut givnum,
            &mut indxp,
            &mut indx,
        )
        .unwrap();

        assert_eq!(k, 0);
        assert_eq!(givptr, 0);
    }

    #[test]
    fn dlaed8_deflates_close_pair() {
        let n = 2;
        let qsiz = 2;
        let mut k = 0;
        // Make eigenvalues very close so deflation triggers.
        let mut d = vec![1.0, 1.0 + 1e-15];
        let d_orig = d.clone();
        let mut q = Array2::<Real>::eye(qsiz);
        // cutpnt=1 (n1=1, n2=1): first block local index 0; second block local index 0
        let mut indxq = vec![0usize, 0];
        let mut rho = 1.0;
        let cutpnt = 1;
        let mut z = vec![1.0, 1.0];
        let mut dlambda = vec![0.0; n];
        let mut q2 = vec![0.0; qsiz * n];
        let mut w = vec![0.0; n];
        let mut perm = vec![0usize; n];
        let mut givptr = 0;
        let mut givcol = vec![[0, 0]; n];
        let mut givnum = vec![[0.0, 0.0]; n];
        let mut indxp = vec![0usize; n];
        let mut indx = vec![0usize; n];

        dlaed8(
            1,
            &mut k,
            n,
            qsiz,
            &mut d,
            &mut q,
            qsiz,
            &mut indxq,
            &mut rho,
            cutpnt,
            &mut z,
            &mut dlambda,
            &mut q2,
            qsiz,
            &mut w,
            &mut perm,
            &mut givptr,
            &mut givcol,
            &mut givnum,
            &mut indxp,
            &mut indx,
        )
        .unwrap();

        // Should deflate one, leaving k=1.
        assert_eq!(k, 1);
        assert_eq!(givptr, 1);
        // One eigenvalue goes into the first K slots (dlambda[0]), the other
        // is deflated to the end.
        assert!((dlambda[0] - (d_orig[0] + 0.5e-15)).abs() < 1e-14);
        assert!((d[1] - d_orig[0]).abs() < 1e-14);
    }

    #[test]
    fn dlaed8_preserves_all_eigenvalues_when_no_deflation() {
        let n = 4;
        let qsiz = 4;
        let mut k = 0;
        // Well-separated eigenvalues with moderate rho and z: no deflation expected.
        let mut d = vec![1.0, 3.0, 5.0, 7.0];
        let mut q = Array2::<Real>::eye(qsiz);
        // cutpnt=2 (n1=2, n2=2): first block local indices 0,1; second block local indices 0,1
        let mut indxq = vec![0usize, 1, 0, 1];
        let mut rho = 0.25;
        let cutpnt = 2;
        let mut z = vec![0.5, 0.5, 0.5, 0.5]; // norm ~= 1.0 after normalization
        let mut dlambda = vec![0.0; n];
        let mut q2 = vec![0.0; qsiz * n];
        let mut w = vec![0.0; n];
        let mut perm = vec![0usize; n];
        let mut givptr = 0;
        let mut givcol = vec![[0, 0]; n];
        let mut givnum = vec![[0.0, 0.0]; n];
        let mut indxp = vec![0usize; n];
        let mut indx = vec![0usize; n];

        dlaed8(
            1,
            &mut k,
            n,
            qsiz,
            &mut d,
            &mut q,
            qsiz,
            &mut indxq,
            &mut rho,
            cutpnt,
            &mut z,
            &mut dlambda,
            &mut q2,
            qsiz,
            &mut w,
            &mut perm,
            &mut givptr,
            &mut givcol,
            &mut givnum,
            &mut indxp,
            &mut indx,
        )
        .unwrap();

        // No deflation: k should equal n (all eigenvalues active).
        assert_eq!(k, n);
        assert_eq!(givptr, 0);

        // The eigenvalues in d should now be sorted in increasing order.
        for pair in d.windows(2) {
            assert!(pair[0] <= pair[1]);
        }

        // dlambda should match the sorted d.
        for i in 0..n {
            assert!((dlambda[i] - d[i]).abs() < 1e-14);
        }
    }
}
