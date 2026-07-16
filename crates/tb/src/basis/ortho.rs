//! Basis orthonormalization routines
//!
//! Reference: tblite/src/tblite/basis/ortho.f90

use crate::basis::r#type::Cgto;
use mctc::env::Real;

/// Orthogonalize a contracted Gaussian basis function to an existing basis function
///
/// This implements Gram-Schmidt orthogonalization for contracted Gaussian type orbitals.
/// Only same angular momentum functions are orthogonalized.
///
/// # Arguments
/// * `cgtoi` - Existing basis function (the reference)
/// * `cgtoj` - Basis function to orthogonalize (modified in-place)
///
/// Reference: tblite/src/tblite/basis/ortho.f90::orthogonalize
pub fn orthogonalize(cgtoi: &Cgto, cgtoj: &mut Cgto) {
    // 1. Check if angular momenta match - if not, return early
    if cgtoi.angular != cgtoj.angular {
        return;
    }

    // 2. Compute overlap integral between cgtoi and cgtoj (same center, r2=0)
    let overlap = overlap_cgto(cgtoi, cgtoj);

    // 3. Extend cgtoj to include orthogonalization: cgtoj = cgtoj - overlap * cgtoi
    //    We do this by appending the primitives of cgtoi with negated coefficients scaled by overlap
    let mut new_exponents = cgtoj.exponents.clone();
    let mut new_coefficients = cgtoj.coefficients.clone();

    for (alpha, coeff) in cgtoi.exponents.iter().zip(cgtoi.coefficients.iter()) {
        new_exponents.push(*alpha);
        new_coefficients.push(-overlap * coeff);
    }

    cgtoj.exponents = new_exponents;
    cgtoj.coefficients = new_coefficients;
    cgtoj.nprim = cgtoj.exponents.len();

    // 4. Renormalize cgtoj
    let self_overlap = overlap_cgto(cgtoj, cgtoj);
    let norm = self_overlap.sqrt();
    for coeff in &mut cgtoj.coefficients {
        *coeff /= norm;
    }
}

/// Compute overlap integral between two contracted GTOs (same center, r2=0)
fn overlap_cgto(cgto1: &Cgto, cgto2: &Cgto) -> Real {
    let mut overlap = 0.0;

    // Sum over all primitive pairs: c1_i * c2_j * overlap_primitive
    for i in 0..cgto1.nprim {
        for j in 0..cgto2.nprim {
            let c1 = cgto1.coefficients[i];
            let c2 = cgto2.coefficients[j];
            let alpha1 = cgto1.exponents[i];
            let alpha2 = cgto2.exponents[j];

            // Same center, so r2=0
            let prim_overlap = overlap_primitive(alpha1, alpha2, 0.0, cgto1.angular);
            overlap += c1 * c2 * prim_overlap;
        }
    }

    overlap
}

/// Compute overlap between two primitive Gaussians (same center)
///
/// Reference: tblite/src/tblite/basis/ortho.f90
fn overlap_primitive(alpha1: Real, alpha2: Real, r2: Real, l: usize) -> Real {
    let pi = std::f64::consts::PI;
    let eab = alpha1 + alpha2;
    let oab = 1.0 / eab;
    let kab = (pi * oab).sqrt().powi(3);
    let est = alpha1 * alpha2 * r2 * oab;

    kab * (-est).exp() * (2.0 * (alpha1 * alpha2).sqrt() / eab).powf(l as Real + 1.5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::r#type::Cgto;

    fn normalize(cgto: &mut Cgto) {
        let norm = overlap_cgto(cgto, cgto).sqrt();
        for coeff in &mut cgto.coefficients {
            *coeff /= norm;
        }
    }

    #[test]
    fn test_orthogonalize_same_ang_mom() {
        let mut cgtoi = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![1.0],
            coefficients: vec![1.0],
            gamma: 0.0,
        };
        normalize(&mut cgtoi);

        let mut cgtoj = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![0.5],
            coefficients: vec![1.0],
            gamma: 0.0,
        };
        normalize(&mut cgtoj);

        orthogonalize(&cgtoi, &mut cgtoj);

        // After orthogonalization, overlap should be ~0
        let overlap = overlap_cgto(&cgtoi, &cgtoj);
        assert!(
            overlap.abs() < 1e-10,
            "Orthogonalized function should have zero overlap"
        );

        // And should be normalized
        let self_overlap = overlap_cgto(&cgtoj, &cgtoj);
        assert!(
            (self_overlap - 1.0).abs() < 1e-10,
            "Orthogonalized function should be normalized"
        );
    }

    #[test]
    fn test_orthogonalize_different_ang_mom() {
        // s-orbital and p-orbital should not be modified
        let cgtoi = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![1.0],
            coefficients: vec![1.0],
            gamma: 0.0,
        };

        let mut cgtoj = Cgto {
            angular: 1,
            nprim: 1,
            exponents: vec![1.0],
            coefficients: vec![1.0],
            gamma: 0.0,
        };

        let original = cgtoj.clone();
        orthogonalize(&cgtoi, &mut cgtoj);

        assert_eq!(cgtoj.angular, original.angular);
        assert_eq!(cgtoj.nprim, original.nprim);
        assert_eq!(cgtoj.exponents, original.exponents);
        assert_eq!(cgtoj.coefficients, original.coefficients);
    }

    #[test]
    fn test_overlap_calculation() {
        // Raw primitive overlap follows the analytical Gaussian formula.
        let cgto = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![1.0],
            coefficients: vec![1.0],
            gamma: 0.0,
        };

        let overlap = overlap_cgto(&cgto, &cgto);
        let expected = overlap_primitive(1.0, 1.0, 0.0, 0);
        assert!((overlap - expected).abs() < 1e-10);
    }

    #[test]
    fn test_orthonormality_after_orthogonalize() {
        // Create two different s-orbitals
        let mut cgtoi = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![1.0],
            coefficients: vec![1.0],
            gamma: 0.0,
        };
        normalize(&mut cgtoi);

        let mut cgtoj = Cgto {
            angular: 0,
            nprim: 1,
            exponents: vec![0.5],
            coefficients: vec![1.0],
            gamma: 0.0,
        };

        normalize(&mut cgtoj);

        orthogonalize(&cgtoi, &mut cgtoj);

        // Check orthonormality
        let s_ii = overlap_cgto(&cgtoi, &cgtoi);
        let s_jj = overlap_cgto(&cgtoj, &cgtoj);
        let s_ij = overlap_cgto(&cgtoi, &cgtoj);

        assert!((s_ii - 1.0).abs() < 1e-10, "cgtoi should be normalized");
        assert!((s_jj - 1.0).abs() < 1e-10, "cgtoj should be normalized");
        assert!(s_ij.abs() < 1e-10, "cgtoi and cgtoj should be orthogonal");
    }

    #[test]
    fn test_orthogonalize_with_multiple_primitives() {
        // Test with contracted basis (2 primitives)
        let mut cgtoi = Cgto {
            angular: 0,
            nprim: 2,
            exponents: vec![1.0, 0.5],
            coefficients: vec![0.6, 0.4],
            gamma: 0.0,
        };
        normalize(&mut cgtoi);

        let mut cgtoj = Cgto {
            angular: 0,
            nprim: 2,
            exponents: vec![1.2, 0.4],
            coefficients: vec![0.55, 0.45],
            gamma: 0.0,
        };
        normalize(&mut cgtoj);

        orthogonalize(&cgtoi, &mut cgtoj);

        let overlap = overlap_cgto(&cgtoi, &cgtoj);
        assert!(overlap.abs() < 1e-10);

        let self_overlap = overlap_cgto(&cgtoj, &cgtoj);
        assert!((self_overlap - 1.0).abs() < 1e-10);
    }
}
