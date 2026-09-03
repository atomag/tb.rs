//! DLAED1: merge two eigensystems for a symmetric tridiagonal split.
//!
//! Translated from LAPACK's `dlaed1.f`.  The `cutpnt` argument is the Rust
//! split size, so LAPACK's `CUTPNT` has the same numeric value while arrays are
//! indexed from zero.

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::dlaed2::dlaed2;
use super::dlaed3::{dlaed3_with_scratch_vector_limit, Dlaed3Scratch};
use super::dlamrg::dlamrg;
use super::support::xerbla;

pub(crate) struct Dlaed1Scratch {
    z: Vec<Real>,
    dlamda: Vec<Real>,
    w: Vec<Real>,
    q2: Vec<Real>,
    indx: Vec<usize>,
    indxc: Vec<usize>,
    indxp: Vec<usize>,
    coltyp: Vec<usize>,
    s: Vec<Real>,
    merged: Vec<usize>,
    dlaed3: Dlaed3Scratch,
}

impl Dlaed1Scratch {
    pub(crate) fn new() -> Self {
        Self {
            z: Vec::new(),
            dlamda: Vec::new(),
            w: Vec::new(),
            q2: Vec::new(),
            indx: Vec::new(),
            indxc: Vec::new(),
            indxp: Vec::new(),
            coltyp: Vec::new(),
            s: Vec::new(),
            merged: Vec::new(),
            dlaed3: Dlaed3Scratch::new(),
        }
    }
}

#[allow(dead_code)]
pub(crate) fn dlaed1(
    n: usize,
    d: &mut [Real],
    q: &mut Array2<Real>,
    indxq: &mut [usize],
    rho: Real,
    cutpnt: usize,
) -> Result<()> {
    let mut scratch = Dlaed1Scratch::new();
    dlaed1_with_scratch(n, d, q, indxq, rho, cutpnt, &mut scratch)
}

#[allow(dead_code)]
pub(crate) fn dlaed1_with_scratch(
    n: usize,
    d: &mut [Real],
    q: &mut Array2<Real>,
    indxq: &mut [usize],
    rho: Real,
    cutpnt: usize,
    scratch: &mut Dlaed1Scratch,
) -> Result<()> {
    dlaed1_with_scratch_vector_limit(n, d, q, indxq, rho, cutpnt, n, scratch)
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dlaed1_with_scratch_vector_limit(
    n: usize,
    d: &mut [Real],
    q: &mut Array2<Real>,
    indxq: &mut [usize],
    rho: Real,
    cutpnt: usize,
    vector_limit: usize,
    scratch: &mut Dlaed1Scratch,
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
    let Dlaed1Scratch {
        z,
        dlamda,
        w,
        q2,
        indx,
        indxc,
        indxp,
        coltyp,
        s,
        merged,
        dlaed3,
    } = scratch;

    z.resize(n, 0.0);
    for j in 0..cutpnt {
        z[j] = q[[cutpnt - 1, j]];
    }
    for j in cutpnt..n {
        z[j] = q[[cutpnt, j]];
    }

    dlamda.resize(n, 0.0);
    w.resize(n, 0.0);
    q2.resize(n * n, 0.0);
    indx.resize(n, 0);
    indxc.resize(n, 0);
    indxp.resize(n, 0);
    coltyp.resize(n.max(4), 0);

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
        &mut z[..n],
        &mut dlamda[..n],
        &mut w[..n],
        &mut q2[..n * n],
        &mut indx[..n],
        &mut indxc[..n],
        &mut indxp[..n],
        &mut coltyp[..n.max(4)],
    )?;

    if k != 0 {
        let requested = vector_limit.min(n);
        let updated_limit = requested.min(k);
        let s_len = k.max(k.saturating_mul(updated_limit));
        s.resize(s_len, 0.0);

        dlaed3_with_scratch_vector_limit(
            k,
            d,
            q,
            rho,
            &dlamda[..n],
            &q2[..n * n],
            &indxc[..n],
            &coltyp[..n.max(4)],
            &mut w[..n],
            &mut s[..s_len],
            updated_limit,
            n,
            cutpnt,
            dlaed3,
        )?;

        merged.resize(n, 0);
        dlamrg(k, n - k, d, 1, -1, &mut merged[..n]);
        for i in 0..n {
            indxq[i] = merged[i].checked_sub(1).ok_or_else(|| {
                Error::Numerical("DLAED1: DLAMRG returned a zero index".to_string())
            })?;
        }

        // D(0:K) is sorted increasingly, while the deflated tail is merged as
        // a second sorted sequence.  Therefore every updated eigenpair present
        // in the requested merged prefix belongs to the updated prefix already
        // reconstructed above.  Keep this invariant executable at the boundary
        // where omitted columns would otherwise become observable.
        if indxq[..requested]
            .iter()
            .any(|&source| source < k && source >= updated_limit)
        {
            return Err(Error::Numerical(
                "DLAED1: requested prefix references an omitted secular vector".to_string(),
            ));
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
