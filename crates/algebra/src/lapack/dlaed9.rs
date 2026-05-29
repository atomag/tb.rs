//! DLAED9: find roots of secular equation and update eigenvectors.
//!
//! Translated from LAPACK's `dlaed9.f`.  Used when the original matrix
//! is dense (ICOMPQ = 0 or 1 in DSTEDC).
//!
//! S is stored column-major (Fortran layout) in a flat `&mut [Real]` slice
//! with leading dimension LDS, matching the QSTORE convention used by DLAED7.

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::dcopy::dcopy;
use super::dlaed4::dlaed4;
use super::support::xerbla;

pub(crate) struct Dlaed9Scratch {
    delta: Vec<Real>,
}

impl Dlaed9Scratch {
    pub(crate) fn new() -> Self {
        Self { delta: Vec::new() }
    }
}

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
    let mut scratch = Dlaed9Scratch::new();
    dlaed9_with_scratch(
        k,
        kstart,
        kstop,
        n,
        d,
        q,
        ldq,
        rho,
        dlambda,
        w,
        s,
        lds,
        &mut scratch,
    )
}

#[allow(dead_code)]
pub(crate) fn dlaed9_with_scratch(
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
    scratch: &mut Dlaed9Scratch,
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
    scratch.delta.resize(k, 0.0);
    for j in ks..=ke {
        let delta = &mut scratch.delta[..k];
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
            w[i] = w[i] * (q[[i, j]] / (dlambda[i] - dlambda[j]));
        }
        for i in (j + 1)..k {
            w[i] = w[i] * (q[[i, j]] / (dlambda[i] - dlambda[j]));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlaed9_k1_stores_single_root_and_vector() {
        let k = 1;
        let n = 3;
        let mut d = vec![0.0; n];
        let mut q = Array2::<Real>::zeros((k, k));
        let dlambda = [2.5];
        let mut w = [0.8];
        let rho = 1.5;
        let mut s = vec![0.0; k * k];

        dlaed9(
            k, 1, k, n, &mut d, &mut q, k, rho, &dlambda, &mut w, &mut s, k,
        )
        .unwrap();

        let expected = dlambda[0] + rho * w[0] * w[0];
        assert!((d[0] - expected).abs() < 1e-14);
        assert!((s[0] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn dlaed9_k2_returns_both_roots() {
        let k = 2;
        let n = 2;
        let mut d = vec![0.0; n];
        let mut q = Array2::<Real>::zeros((k, k));
        let dlambda = [1.0, 3.2];
        let mut w = [0.6, 0.8];
        let rho = 1.25;
        let mut s = vec![0.0; k * k];

        dlaed9(
            k, 1, k, n, &mut d, &mut q, k, rho, &dlambda, &mut w, &mut s, k,
        )
        .unwrap();

        assert!(d[0] < d[1]);
        // Check that eigenvectors in S are orthonormal.
        let s00 = s[0];
        let s10 = s[1];
        let s01 = s[2];
        let s11 = s[3];
        let dot = s00 * s01 + s10 * s11;
        assert!(dot.abs() < 1e-14);
        let norm0 = (s00 * s00 + s10 * s10 - 1.0).abs();
        let norm1 = (s01 * s01 + s11 * s11 - 1.0).abs();
        assert!(norm0 < 1e-14);
        assert!(norm1 < 1e-14);
    }

    #[test]
    fn dlaed9_k3_secular_residual_small() {
        let k = 3;
        let n = 3;
        let mut d = vec![0.0; n];
        let mut q = Array2::<Real>::zeros((k, k));
        let dlambda = [-2.0, 1.0, 4.0];
        let w_orig = [0.3, -0.7, 0.5];
        let mut w = w_orig;
        let rho = 2.0;
        let mut s = vec![0.0; k * k];

        dlaed9(
            k, 1, k, n, &mut d, &mut q, k, rho, &dlambda, &mut w, &mut s, k,
        )
        .unwrap();

        // Check secular equation residual for each root.
        for j in 0..k {
            let sum: Real = dlambda
                .iter()
                .zip(w_orig.iter())
                .map(|(lam, wz)| (wz * wz) / (lam - d[j]))
                .sum();
            let residual = rho.recip() + sum;
            assert!(
                residual.abs() < 1e-10,
                "secular residual for root {j}: {residual:e}"
            );
        }

        // Check S columns are orthonormal.
        for ja in 0..k {
            for jb in 0..k {
                let dot: Real = (0..k).map(|i| s[i + ja * k] * s[i + jb * k]).sum();
                let expected = if ja == jb { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-14,
                    "S orthogonality: dot({ja},{jb}) = {dot:e}"
                );
            }
        }
    }
}
