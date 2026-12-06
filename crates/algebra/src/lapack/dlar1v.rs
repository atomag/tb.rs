//! DLAR1V: compute an eigenvector from a relatively robust representation.
//!
//! This is a Rust translation of the core LAPACK `dlar1v.f` twisted
//! factorization kernel.  The public wrapper uses zero-based inclusive block
//! indices.

use crate::{Error, Real, Result};

use super::dlamch::dlamch_eps;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Dlar1vResult {
    pub negcnt: isize,
    pub ztz: Real,
    pub mingma: Real,
    pub r: usize,
    pub isuppz: [usize; 2],
    pub nrminv: Real,
    pub resid: Real,
    pub rqcorr: Real,
}

#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn dlar1v(
    n: usize,
    b1: usize,
    bn: usize,
    lambda: Real,
    d: &[Real],
    l: &[Real],
    ld: &[Real],
    lld: &[Real],
    pivmin: Real,
    gaptol: Real,
    z: &mut [Real],
    wantnc: bool,
    r: Option<usize>,
) -> Result<Dlar1vResult> {
    let mut work = vec![ZERO; 4 * n];
    dlar1v_with_work(
        n, b1, bn, lambda, d, l, ld, lld, pivmin, gaptol, z, wantnc, r, &mut work,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dlar1v_with_work(
    n: usize,
    b1: usize,
    bn: usize,
    lambda: Real,
    d: &[Real],
    l: &[Real],
    ld: &[Real],
    lld: &[Real],
    pivmin: Real,
    gaptol: Real,
    z: &mut [Real],
    wantnc: bool,
    r: Option<usize>,
    work: &mut [Real],
) -> Result<Dlar1vResult> {
    if n == 0 {
        return Err(Error::InvalidInput(
            "DLAR1V: N must be positive".to_string(),
        ));
    }
    if b1 > bn || bn >= n {
        return Err(Error::InvalidInput(
            "DLAR1V: invalid block bounds".to_string(),
        ));
    }
    if d.len() < n || z.len() < n {
        return Err(Error::InvalidInput(
            "DLAR1V: D/Z length is smaller than N".to_string(),
        ));
    }
    if n > 1 && (l.len() < n - 1 || ld.len() < n - 1 || lld.len() < n - 1) {
        return Err(Error::InvalidInput(
            "DLAR1V: L/LD/LLD length is smaller than N-1".to_string(),
        ));
    }
    if work.len() < 4 * n {
        return Err(Error::InvalidInput(
            "DLAR1V: WORK length is smaller than 4*N".to_string(),
        ));
    }
    z.fill(ZERO);
    let work = &mut work[..4 * n];
    work.fill(ZERO);

    let eps = dlamch_eps();
    let (r1, r2) = match r {
        Some(r) => {
            if r < b1 || r > bn {
                return Err(Error::InvalidInput(
                    "DLAR1V: twist index outside block".to_string(),
                ));
            }
            (r, r)
        }
        None => (b1, bn),
    };

    let indlpl = 0usize;
    let indumn = n;
    let inds = 2 * n;
    let indp = 3 * n;

    if b1 == 0 {
        work[inds + b1] = ZERO;
    } else {
        work[inds + b1] = lld[b1 - 1];
    }

    let mut sawnan1 = false;
    let mut neg1 = 0isize;
    let mut s = work[inds + b1] - lambda;
    for i in b1..r1 {
        let dplus = d[i] + s;
        work[indlpl + i] = ld[i] / dplus;
        if dplus < ZERO {
            neg1 += 1;
        }
        work[inds + i + 1] = s * work[indlpl + i] * l[i];
        s = work[inds + i + 1] - lambda;
    }
    sawnan1 |= s.is_nan();

    if !sawnan1 {
        for i in r1..r2 {
            let dplus = d[i] + s;
            work[indlpl + i] = ld[i] / dplus;
            work[inds + i + 1] = s * work[indlpl + i] * l[i];
            s = work[inds + i + 1] - lambda;
        }
        sawnan1 |= s.is_nan();
    }

    if sawnan1 {
        neg1 = 0;
        s = work[inds + b1] - lambda;
        for i in b1..r1 {
            let mut dplus = d[i] + s;
            if dplus.abs() < pivmin {
                dplus = -pivmin;
            }
            work[indlpl + i] = ld[i] / dplus;
            if dplus < ZERO {
                neg1 += 1;
            }
            work[inds + i + 1] = s * work[indlpl + i] * l[i];
            if work[indlpl + i] == ZERO {
                work[inds + i + 1] = lld[i];
            }
            s = work[inds + i + 1] - lambda;
        }
        for i in r1..r2 {
            let mut dplus = d[i] + s;
            if dplus.abs() < pivmin {
                dplus = -pivmin;
            }
            work[indlpl + i] = ld[i] / dplus;
            work[inds + i + 1] = s * work[indlpl + i] * l[i];
            if work[indlpl + i] == ZERO {
                work[inds + i + 1] = lld[i];
            }
            s = work[inds + i + 1] - lambda;
        }
    }

    let mut sawnan2 = false;
    let mut neg2 = 0isize;
    work[indp + bn] = d[bn] - lambda;
    if bn > r1 {
        for i in (r1..bn).rev() {
            let dminus = lld[i] + work[indp + i + 1];
            let tmp = d[i] / dminus;
            if dminus < ZERO {
                neg2 += 1;
            }
            work[indumn + i] = l[i] * tmp;
            work[indp + i] = work[indp + i + 1] * tmp - lambda;
        }
    }
    sawnan2 |= work[indp + r1].is_nan();

    if sawnan2 && bn > r1 {
        neg2 = 0;
        for i in (r1..bn).rev() {
            let mut dminus = lld[i] + work[indp + i + 1];
            if dminus.abs() < pivmin {
                dminus = -pivmin;
            }
            let tmp = d[i] / dminus;
            if dminus < ZERO {
                neg2 += 1;
            }
            work[indumn + i] = l[i] * tmp;
            work[indp + i] = work[indp + i + 1] * tmp - lambda;
            if tmp == ZERO {
                work[indp + i] = d[i] - lambda;
            }
        }
    }

    let mut mingma = work[inds + r1] + work[indp + r1];
    if mingma < ZERO {
        neg1 += 1;
    }
    let negcnt = if wantnc { neg1 + neg2 } else { -1 };
    if mingma.abs() == ZERO {
        mingma = eps * work[inds + r1];
    }
    let mut twist = r1;
    for i in r1..r2 {
        let mut tmp = work[inds + i + 1] + work[indp + i + 1];
        if tmp == ZERO {
            tmp = eps * work[inds + i + 1];
        }
        if tmp.abs() <= mingma.abs() {
            mingma = tmp;
            twist = i + 1;
        }
    }

    let mut isuppz = [b1, bn];
    z[twist] = ONE;
    let mut ztz = ONE;

    if !sawnan1 && !sawnan2 {
        for i in (b1..twist).rev() {
            z[i] = -(work[indlpl + i] * z[i + 1]);
            if (z[i].abs() + z[i + 1].abs()) * ld[i].abs() < gaptol {
                z[i] = ZERO;
                isuppz[0] = i + 1;
                break;
            }
            ztz += z[i] * z[i];
        }
    } else if twist > b1 {
        for i in (b1..twist).rev() {
            if z[i + 1] == ZERO && i + 2 < n && ld[i] != ZERO {
                z[i] = -(ld[i + 1] / ld[i]) * z[i + 2];
            } else {
                z[i] = -(work[indlpl + i] * z[i + 1]);
            }
            if (z[i].abs() + z[i + 1].abs()) * ld[i].abs() < gaptol {
                z[i] = ZERO;
                isuppz[0] = i + 1;
                break;
            }
            ztz += z[i] * z[i];
        }
    }

    if !sawnan1 && !sawnan2 {
        for i in twist..bn {
            z[i + 1] = -(work[indumn + i] * z[i]);
            if (z[i].abs() + z[i + 1].abs()) * ld[i].abs() < gaptol {
                z[i + 1] = ZERO;
                isuppz[1] = i;
                break;
            }
            ztz += z[i + 1] * z[i + 1];
        }
    } else {
        for i in twist..bn {
            if z[i] == ZERO && i > 0 && ld[i] != ZERO {
                z[i + 1] = -(ld[i - 1] / ld[i]) * z[i - 1];
            } else {
                z[i + 1] = -(work[indumn + i] * z[i]);
            }
            if (z[i].abs() + z[i + 1].abs()) * ld[i].abs() < gaptol {
                z[i + 1] = ZERO;
                isuppz[1] = i;
                break;
            }
            ztz += z[i + 1] * z[i + 1];
        }
    }

    let tmp = ONE / ztz;
    let nrminv = tmp.sqrt();
    let resid = mingma.abs() * nrminv;
    let rqcorr = mingma * tmp;

    Ok(Dlar1vResult {
        negcnt,
        ztz,
        mingma,
        r: twist,
        isuppz,
        nrminv,
        resid,
        rqcorr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlar1v_returns_vector_for_two_by_two_tridiagonal() {
        let d = [2.0, 2.0];
        let e = [1.0];
        let mut ldl_d = vec![0.0; 2];
        let mut l = vec![0.0; 1];
        let mut ld = vec![0.0; 1];
        let mut lld = vec![0.0; 1];
        ldl_d[0] = d[0];
        l[0] = e[0] / ldl_d[0];
        ld[0] = e[0];
        lld[0] = l[0] * ld[0];
        ldl_d[1] = d[1] - lld[0];

        let mut z = vec![0.0; 2];
        let result = dlar1v(
            2,
            0,
            1,
            1.0,
            &ldl_d,
            &l,
            &ld,
            &lld,
            Real::MIN_POSITIVE,
            0.0,
            &mut z,
            false,
            None,
        )
        .unwrap();

        for value in &mut z {
            *value *= result.nrminv;
        }
        assert!((z[0].abs() - 2.0_f64.sqrt().recip()).abs() < 1.0e-12);
        assert!((z[1].abs() - 2.0_f64.sqrt().recip()).abs() < 1.0e-12);
    }
}
