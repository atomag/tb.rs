//! Residual-checked spectra for physical root qualification.
//!
//! The LiC12 warm/cold regression exposed a certificate-side eigensystem with
//! ||A V - V Lambda||_F = 1.118e-2 for ||A||_F = 31.33, while the actual SCF
//! state had a 3.3e-12 physical commutator and a 3.78-Ha frontier gap.
//! An unverified eigensystem cannot serve as an independent physical oracle.
//! Use the existing pure-Rust LAPACK adapter, then check its defining equations.
//! Source: Netlib DSYEVD's symmetric eigensystem and orthonormal-column contract.
use crate::error::{Error, Result};
use nalgebra::{DMatrix, DVector};
use ndarray::Array2;

pub(super) struct CheckedSpectrum {
    pub eigenvalues: DVector<f64>,
    pub eigenvectors: DMatrix<f64>,
    /// Absolute Frobenius residual already measured during spectral validation.
    pub residual_norm: f64,
}

fn validate_eigenpairs(
    matrix: &DMatrix<f64>,
    values: &DVector<f64>,
    vectors: &DMatrix<f64>,
) -> Result<f64> {
    let n = matrix.nrows();
    if values.len() != n
        || vectors.shape() != (n, n)
        || values.iter().any(|v| !v.is_finite())
        || vectors.iter().any(|v| !v.is_finite())
    {
        return Err(Error::Numerical(
            "invalid certificate eigensystem layout or values".into(),
        ));
    }
    let scale = matrix.norm().max(f64::MIN_POSITIVE);
    let absolute_residual = (matrix * vectors - vectors * DMatrix::from_diagonal(values)).norm();
    let residual = absolute_residual / scale;
    let orthogonality = (vectors.transpose() * vectors - DMatrix::identity(n, n)).norm();
    if !residual.is_finite()
        || !orthogonality.is_finite()
        || residual > 1e-12
        || orthogonality > 1e-10
    {
        return Err(Error::Numerical(format!("certificate eigensystem failed its defining equations: relative_residual={residual:e}, orthogonality={orthogonality:e}")));
    }
    Ok(absolute_residual)
}

pub(super) fn checked_spectrum(matrix: &DMatrix<f64>) -> Result<CheckedSpectrum> {
    let n = matrix.nrows();
    if n == 0 || matrix.ncols() != n || matrix.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidInput(
            "certificate spectrum needs a finite nonempty square matrix".into(),
        ));
    }
    let scale = matrix.norm();
    let asymmetry = (matrix - matrix.transpose()).norm();
    if !scale.is_finite()
        || !asymmetry.is_finite()
        || asymmetry > 1e-12 * scale.max(f64::MIN_POSITIVE)
    {
        return Err(Error::Numerical(
            "certificate matrix is not symmetric within roundoff".into(),
        ));
    }
    // Only roundoff-level asymmetry is averaged. A material antisymmetric
    // contribution is rejected above, never hidden by a triangle selection.
    let symmetric =
        Array2::from_shape_fn((n, n), |(i, j)| 0.5 * matrix[(i, j)] + 0.5 * matrix[(j, i)]);
    let (values, vectors) = crate::lapack::eigenvalues_eigenvectors(&symmetric)?;
    let values = DVector::from_iterator(n, values.iter().copied());
    let vectors = DMatrix::from_fn(n, n, |i, j| vectors[[i, j]]);
    let residual_norm = validate_eigenpairs(matrix, &values, &vectors)?;
    Ok(CheckedSpectrum {
        eigenvalues: values,
        eigenvectors: vectors,
        residual_norm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clustered_certificate_spectra_satisfy_their_defining_equations() {
        for n in [2, 8, 53] {
            let mut q = DMatrix::<f64>::identity(n, n);
            for seed in 1..=3 {
                let v = DVector::from_iterator(n, (0..n).map(|i| ((i + seed) as f64).sin()))
                    .normalize();
                q = &q * (DMatrix::<f64>::identity(n, n) - 2.0 * &v * v.transpose());
            }
            let values = DVector::from_iterator(
                n,
                (0..n).map(|i| {
                    let band = (i / 4) as f64;
                    band + if i % 4 == 0 { 1e-12 } else { 0.0 }
                }),
            );
            let a = &q * DMatrix::from_diagonal(&values) * q.transpose();
            let got = checked_spectrum(&a).unwrap();
            let mut expected = values.as_slice().to_vec();
            expected.sort_by(f64::total_cmp);
            let mut actual = got.eigenvalues.as_slice().to_vec();
            actual.sort_by(f64::total_cmp);
            for (a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() < 1e-11);
            }
            let mut corrupted = got.eigenvalues.clone();
            corrupted[0] += 0.01;
            assert!(validate_eigenpairs(&a, &corrupted, &got.eigenvectors).is_err());
        }
    }
    #[test]
    fn certificate_spectrum_rejects_asymmetry_and_nonfinite_inputs() {
        assert!(checked_spectrum(&DMatrix::zeros(0, 0)).is_err());
        assert!(checked_spectrum(&DMatrix::zeros(2, 3)).is_err());
        let mut a = DMatrix::identity(3, 3);
        a[(0, 1)] = 0.01;
        assert!(checked_spectrum(&a).is_err());
        a[(1, 0)] = 0.01;
        a[(0, 0)] = f64::NAN;
        assert!(checked_spectrum(&a).is_err());
        a[(0, 0)] = f64::INFINITY;
        assert!(checked_spectrum(&a).is_err());
    }
}
