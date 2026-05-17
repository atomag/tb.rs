//! DLAED1: merge two eigensystems for a symmetric tridiagonal split.
//!
//! Translated from LAPACK's `dlaed1.f`.  The `cutpnt` argument is the Rust
//! split size, so LAPACK's `CUTPNT` has the same numeric value while arrays are
//! indexed from zero.

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::dlaed2::dlaed2;
use super::dlaed3::dlaed3;
use super::dlamrg::dlamrg;
use super::support::xerbla;

#[allow(dead_code)]
pub(crate) fn dlaed1(
    n: usize,
    d: &mut [Real],
    q: &mut Array2<Real>,
    indxq: &mut [usize],
    rho: Real,
    cutpnt: usize,
) -> Result<()> {
    let mut info = 0;
    if d.len() < n || indxq.len() < n {
        return Err(Error::InvalidInput(
            "DLAED1: D and INDXQ must have length at least N".to_string(),
        ));
    } else if q.nrows() < n.max(1) || q.ncols() < n {
        info = -4;
    } else {
        let min_split = if n / 2 == 0 { 0 } else { 1 };
        if cutpnt < min_split || n / 2 < cutpnt {
            info = -7;
        }
    }
    if info != 0 {
        return Err(xerbla("DLAED1", info));
    }

    if n == 0 {
        return Ok(());
    }

    // Form the z-vector which consists of the last row of Q_1 and the first
    // row of Q_2.
    let mut z = vec![0.0; n];
    for j in 0..cutpnt {
        z[j] = q[[cutpnt - 1, j]];
    }
    for j in cutpnt..n {
        z[j] = q[[cutpnt, j]];
    }

    let mut dlamda = vec![0.0; n];
    let mut w = vec![0.0; n];
    let mut q2 = vec![0.0; n * n];
    let mut indx = vec![0usize; n];
    let mut indxc = vec![0usize; n];
    let mut indxp = vec![0usize; n];
    let mut coltyp = vec![0usize; n.max(4)];

    let mut k = 0usize;
    let mut rho = rho;
    dlaed2(
        &mut k,
        n,
        cutpnt,
        d,
        q,
        indxq,
        &mut rho,
        &mut z,
        &mut dlamda,
        &mut w,
        &mut q2,
        &mut indx,
        &mut indxc,
        &mut indxp,
        &mut coltyp,
    )?;

    if k != 0 {
        let n12 = coltyp[0] + coltyp[1];
        let n23 = coltyp[1] + coltyp[2];
        let s_rows = (cutpnt + 1).max(n12).max(n23).max(1);
        let mut s = vec![0.0; s_rows * k];

        dlaed3(
            k, n, cutpnt, d, q, rho, &dlamda, &q2, &indxc, &coltyp, &mut w, &mut s,
        )?;

        let mut merged = vec![0usize; n];
        dlamrg(k, n - k, d, 1, -1, &mut merged);
        for i in 0..n {
            indxq[i] = merged[i].checked_sub(1).ok_or_else(|| {
                Error::Numerical("DLAED1: DLAMRG returned a zero index".to_string())
            })?;
        }
    } else {
        for (i, value) in indxq.iter_mut().take(n).enumerate() {
            *value = i;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::dlaed1;
    use crate::Real;
    use ndarray::Array2;

    fn max_abs(values: &Array2<Real>) -> Real {
        values.iter().map(|value| value.abs()).fold(0.0, Real::max)
    }

    #[test]
    fn dlaed1_merges_identity_split() {
        let n = 4;
        let cutpnt = 2;
        let mut d = vec![1.0, 3.0, 2.0, 4.0];
        let mut q = Array2::<Real>::eye(n);
        let mut indxq = vec![0usize, 1, 0, 1];
        let rho = 0.25;

        dlaed1(n, &mut d, &mut q, &mut indxq, rho, cutpnt).unwrap();

        let sorted = indxq.iter().map(|&i| d[i]).collect::<Vec<_>>();
        for pair in sorted.windows(2) {
            assert!(pair[0] <= pair[1]);
        }
        let ortho = q.t().dot(&q) - Array2::<Real>::eye(n);
        assert!(max_abs(&ortho) < 1e-12);
    }
}
