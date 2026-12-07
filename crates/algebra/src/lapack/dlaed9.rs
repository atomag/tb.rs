//! DLAED9: find roots of secular equation and update eigenvectors.
//!
//! Translated from LAPACK's `dlaed9.f`.  Used when the original matrix
//! is dense (ICOMPQ = 0 or 1 in DSTEDC).
//!
//! S is stored column-major (Fortran layout) in a flat `&mut [Real]` slice
//! with leading dimension LDS, matching the QSTORE convention used by DLAED7.

use crate::{Error, Real, Result};
use ndarray::{Array2, ArrayViewMut2};

use super::dcopy::dcopy;
use super::dlaed4::dlaed4;
use super::scratch::{ScratchFrame, ScratchPool};
use super::support::xerbla;

#[allow(dead_code)]
pub(crate) fn dlaed9(
    k: usize,
    kstart: usize,
    kstop: usize,
    n: usize,
    d: &mut [Real],
    q: &mut Array2<Real>,
    ldq: usize,
    rho: Real,
    dlambda: &[Real],
    w: &mut [Real],
    s: &mut [Real],
    lds: usize,
) -> Result<()> {
    let mut pool = ScratchPool::new();
    let frame = pool.frame();
    dlaed9_with_scratch(
        k,
        kstart,
        kstop,
        n,
        d,
        q.view_mut(),
        ldq,
        rho,
        dlambda,
        w,
        s,
        lds,
        &frame,
    )
}

#[allow(dead_code)]
pub(crate) fn dlaed9_with_scratch(
    k: usize,
    kstart: usize,
    kstop: usize,
    n: usize,
    d: &mut [Real],
    mut q: ArrayViewMut2<'_, Real>,
    ldq: usize,
    rho: Real,
    dlambda: &[Real],
    w: &mut [Real],
    s: &mut [Real],
    lds: usize,
    scratch: &ScratchFrame<'_>,
) -> Result<()> {
    // Test the input parameters.
    let mut info = 0i32;
    if kstart < 1 || kstart > k.max(1) {
        info = -2;
    } else if kstop.max(1) < kstart || kstop > k.max(1) {
        info = -3;
    } else if n < k {
        info = -4;
    } else if ldq < k.max(1) {
        info = -7;
    } else if lds < k.max(1) {
        info = -12;
    }
    if info != 0 {
        return Err(xerbla("DLAED9", info));
    }

    // Quick return if possible.
    if k == 0 {
        return Ok(());
    }

    // Find roots of the secular equation.
    let ks = kstart - 1; // 0-based
    let ke = kstop - 1;
    let mut storage = scratch.zeros::<Real>(k);
    for j in ks..=ke {
        let delta = &mut storage[..];
        let dlam = dlaed4(k, j, dlambda, w, delta, rho)?;
        if j < d.len() {
            d[j] = dlam;
        }
        for i in 0..k {
            q[[i, j]] = delta[i];
        }
    }

    if k == 1 || k == 2 {
        // Copy Q into S (column-major).
        for i in 0..k {
            for j in 0..k {
                s[i + j * lds] = q[[i, j]];
            }
        }
        return Ok(());
    }

    // Compute updated W.
    dcopy(k, w, 1, s, 1);

    // Initialize W(I) = Q(I,I)
    for i in 0..k {
        w[i] = q[[i, i]];
    }

    for j in 0..k {
        for i in 0..j {
            w[i] *= q[[i, j]] / (dlambda[i] - dlambda[j]);
        }
        for i in (j + 1)..k {
            w[i] *= q[[i, j]] / (dlambda[i] - dlambda[j]);
        }
    }
    for i in 0..k {
        w[i] = (-w[i]).sqrt().copysign(s[i]);
    }

    // Compute eigenvectors of the modified rank-1 modification.
    for j in 0..k {
        for i in 0..k {
            q[[i, j]] = w[i] / q[[i, j]];
        }
        let mut temp = 0.0;
        for i in 0..k {
            temp += q[[i, j]] * q[[i, j]];
        }
        temp = temp.sqrt();
        if temp == 0.0 {
            return Err(Error::Numerical(
                "DLAED9: zero-norm eigenvector encountered".to_string(),
            ));
        }
        for i in 0..k {
            s[i + j * lds] = q[[i, j]] / temp;
        }
    }

    Ok(())
}
