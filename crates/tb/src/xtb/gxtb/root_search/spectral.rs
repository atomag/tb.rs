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
