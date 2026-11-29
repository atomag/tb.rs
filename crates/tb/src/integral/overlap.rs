//! Overlap integral calculation
//!
//! Reference: tblite/src/tblite/integral/overlap.f90

use crate::basis::r#type::Cgto;
pub use ::integral::tblite::overlap::{
    form_product, horizontal_shift, integral_screening, is_supported_trafo_moment, overlap_1d,
    overlap_3d, overlap_cgto, overlap_cgto_cartesian, overlap_grad_3d, overlap_grad_cgto,
    overlap_grad_cgto_gxtb_ordered, transform0, transform0_back_row_major_pair_into,
    transform0_ceh_layout, transform0_row_major_into, OverlapIntegrals, LMAP, LX, MAXL, MAXL2,
    MLAO, MSAO, SDIM, SMAP, SQRT_PI, SQRT_PI3, TRAFO_MOMENT_LIMIT, TRAFO_UNSUPPORTED_MSG,
};
use mctc::env::{Error, Real, Result};
use mctc::io::{Lattice, Structure};
use mctc::lattice::lattice_translations_for_cutoff as get_lattice_translations;
use ndarray::Array2;

#[inline]
pub fn spherical_coefficients_to_cartesian(
    angular: usize,
    spherical: &[Real],
    cartesian: &mut [Real],
) -> Result<()> {
    ::integral::tblite::overlap::spherical_coefficients_to_cartesian(angular, spherical, cartesian)
        .map_err(Error::InvalidInput)
}

#[inline]
pub fn solid_harmonic_values(
    angular: usize,
    delta: [Real; 3],
    radial: Real,
    output: &mut [Real],
) -> Result<()> {
    ::integral::tblite::overlap::solid_harmonic_values(angular, delta, radial, output)
        .map_err(Error::InvalidInput)
}

#[inline]
pub fn solid_harmonic_transform(angular: usize) -> Result<(Vec<[u32; 3]>, Vec<Real>)> {
    ::integral::tblite::overlap::solid_harmonic_transform(angular).map_err(Error::InvalidInput)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn solid_harmonic_values_and_gradients(
    angular: usize,
    delta: [Real; 3],
    radial: Real,
    d_radial: Real,
    output: &mut [Real],
    gx_out: &mut [Real],
    gy_out: &mut [Real],
    gz_out: &mut [Real],
) -> Result<()> {
    ::integral::tblite::overlap::solid_harmonic_values_and_gradients(
        angular, delta, radial, d_radial, output, gx_out, gy_out, gz_out,
    )
    .map_err(Error::InvalidInput)
}

#[inline]
pub fn overlap_grad_and_right_coefficient_derivative_cgto(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    derivative_cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> Result<(Array2<Real>, [Array2<Real>; 3], Array2<Real>)> {
    ::integral::tblite::overlap::overlap_grad_and_right_coefficient_derivative_cgto(
        cgto_j,
        cgto_i,
        derivative_cgto_i,
        r2,
        vec,
        intcut,
    )
    .map_err(Error::InvalidInput)
}

#[inline]
pub fn overlap_grad_and_right_coefficient_derivative_weighted_contract_cgto(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    derivative_cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
    spherical_weights: &[Real],
) -> Result<([Real; 3], Real)> {
    ::integral::tblite::overlap::overlap_grad_and_right_coefficient_derivative_weighted_contract_cgto(
        cgto_j,
        cgto_i,
        derivative_cgto_i,
        r2,
        vec,
        intcut,
        spherical_weights,
    )
    .map_err(Error::InvalidInput)
}

#[inline]
pub fn overlap_left_and_right_coefficient_derivatives_cgto(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    derivative_cgto_j: &Cgto,
    derivative_cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> Result<(Array2<Real>, Array2<Real>)> {
    ::integral::tblite::overlap::overlap_left_and_right_coefficient_derivatives_cgto(
        cgto_j,
        cgto_i,
        derivative_cgto_j,
        derivative_cgto_i,
        r2,
        vec,
        intcut,
    )
    .map_err(Error::InvalidInput)
}

#[inline]
pub fn overlap_grad_and_both_coefficient_derivatives_cgto_gxtb_ordered(
    cgto_j: &Cgto,
    cgto_i: &Cgto,
    derivative_cgto_j: &Cgto,
    derivative_cgto_i: &Cgto,
    r2: Real,
    vec: &[Real; 3],
    intcut: Real,
) -> Result<(Array2<Real>, [Array2<Real>; 3], Array2<Real>, Array2<Real>)> {
    ::integral::tblite::overlap::overlap_grad_and_both_coefficient_derivatives_cgto_gxtb_ordered(
        cgto_j,
        cgto_i,
        derivative_cgto_j,
        derivative_cgto_i,
        r2,
        vec,
        intcut,
    )
    .map_err(Error::InvalidInput)
}

/// Overlap curvature for two fixed g-xTB contractions. The axes are
/// separation xyz, separation xyz, and the bra and ket spherical AOs.
pub(crate) fn overlap_curvature_cgto(
    bra: &Cgto,
    ket: &Cgto,
    separation: [Real; 3],
    cutoff: Real,
) -> Result<[[Array2<Real>; 3]; 3]> {
    use crate::integral::recurrence::form_product_gxtb_ordered;

    if bra.angular > 3 || ket.angular > 3 {
        return Err(Error::InvalidInput("overlap curvature requires s through f shells".into()));
    }
    let r2 = separation.iter().map(|r| r * r).sum::<Real>();
    let powers = |angular, ao| std::array::from_fn::<_, 3, _>(|a| LX[a][LMAP[angular] + ao]);
    let shape = (MLAO[bra.angular], MLAO[ket.angular]);
    let mut cart: [[Array2<Real>; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Array2::zeros(shape)));
    for (ip, &ai) in ket.exponents.iter().take(ket.nprim).enumerate() {
        for (jp, &aj) in bra.exponents.iter().take(bra.nprim).enumerate() {
            let sum = ai + aj;
            let est = ai * aj * r2 / sum;
            if est > cutoff {
                continue;
            }
            let v = std::f64::consts::PI / sum;
            let weight = ket.coefficients[ip] * bra.coefficients[jp] * (-est).exp() * v * v.sqrt();
            let moments: [Real; 9] = std::array::from_fn(|m| overlap_1d(m, sum));
            // Raise one power on each center for the mixed derivative.
            // The shared recurrence preserves the released f-shell convention.
            let axes: [[[Real; 5]; 5]; 3] = separation.map(|r| {
                let mut table = [[0.0; 5]; 5];
                for (i, row) in table.iter_mut().enumerate().take(ket.angular + 2) {
                    let mut left = [0.0; 5];
                    left[i] = 1.0;
                    horizontal_shift(-r * aj / sum, i, &mut left);
                    for (j, value) in row.iter_mut().enumerate().take(bra.angular + 2) {
                        let mut right = [0.0; 5];
                        right[j] = 1.0;
                        horizontal_shift(r * ai / sum, j, &mut right);
                        let mut product = [0.0; 9];
                        form_product_gxtb_ordered(&left, &right, i, j, &mut product);
                        *value = product.iter().zip(&moments).map(|(p, m)| p * m).sum();
                    }
                }
                table
            });
            for j in 0..shape.0 {
                let lj = powers(bra.angular, j);
                for i in 0..shape.1 {
                    let li = powers(ket.angular, i);
                    let [base, first, second] = std::array::from_fn(|kind| {
                        std::array::from_fn::<_, 3, _>(|a| {
                            let (u, v) = (li[a], lj[a]);
                            let s = &axes[a];
                            let derivative_i = |b| {
                                2.0 * ai * s[u + 1][b] - u as Real * s[u.saturating_sub(1)][b]
                            };
                            match kind {
                                0 => s[u][v],
                                1 => derivative_i(v),
                                _ => v as Real * derivative_i(v.saturating_sub(1))
                                    - 2.0 * aj * derivative_i(v + 1),
                            }
                        })
                    });
                    for a in 0..3 {
                        for b in 0..=a {
                            let value = if a == b {
                                second[a] * base[(a + 1) % 3] * base[(a + 2) % 3]
                            } else {
                                first[a] * first[b] * base[3 - a - b]
                            };
                            cart[a][b][[j, i]] += weight * value;
                        }
                    }
                }
            }
        }
    }
    Ok(std::array::from_fn(|a| std::array::from_fn(|b| {
        let mut out = Array2::zeros((MSAO[bra.angular], MSAO[ket.angular]));
        transform0_row_major_into(
            bra.angular, ket.angular, &cart[a.max(b)][a.min(b)],
            out.as_slice_mut().expect("owned overlap block"),
        );
        out
    })))
}

/// True when every primitive pair lies beyond the real-space integral cutoff.
pub(crate) fn cgto_pair_screened(bra: &Cgto, ket: &Cgto, r2: Real, cutoff: Real) -> bool {
    let minimum = |shell: &Cgto| {
        shell.exponents.iter().take(shell.nprim).copied().fold(Real::INFINITY, Real::min)
    };
    let (a, b) = (minimum(bra), minimum(ket));
    let numerator = a * b * r2;
    numerator / (a + b) > cutoff && numerator * (a + b).recip() > cutoff
}

/// Compute overlap matrix for a molecular structure
///
/// This is the high-level API for computing the full overlap matrix
/// for a given basis set and molecular structure.
///
/// # Arguments
/// * `basis` - The basis set
/// * `structure` - The molecular structure
/// * `lattice` - Optional periodic lattice for PBC
///
/// # Returns
/// The overlap matrix as a 2D array
pub fn compute_overlap(
    basis: &dyn Basis,
    structure: &Structure,
    lattice: Option<&Lattice>,
) -> Result<OverlapIntegrals> {
    let nao = basis.nao();
    let mut overlap = Array2::zeros((nao, nao));

    // Get periodic images if lattice is provided
    let translations = if lattice.is_some() {
        get_lattice_translations(structure, basis.cutoff())?
    } else {
        vec![[0.0, 0.0, 0.0]]
    };

    let cutoff2 = basis.cutoff() * basis.cutoff();

    // Loop over atom pairs
    for iat in 0..structure.natoms {
        let is = basis.ish_at(iat);
        let nsh_i = basis.nsh_at(iat);
        let pos_i = &structure.positions[iat];

        for jat in 0..structure.natoms {
            let js = basis.ish_at(jat);
            let nsh_j = basis.nsh_at(jat);
            let pos_j = &structure.positions[jat];

            for trans in &translations {
                let vec = [
                    pos_i[0] - pos_j[0] - trans[0],
                    pos_i[1] - pos_j[1] - trans[1],
                    pos_i[2] - pos_j[2] - trans[2],
                ];
                let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

                if r2 > cutoff2 {
                    continue;
                }

                // Loop over shells
                for local_ish in 0..nsh_i {
                    let ish = is + local_ish;
                    let ish_type = basis.sh2type(ish);
                    let ii = basis.iao_sh(ish);
                    let cgto_i = basis.cgto(local_ish, ish_type);
                    if !is_supported_trafo_moment(cgto_i.angular) {
                        return Err(Error::InvalidInput(format!(
                            "{} (li={}, only up to g/l=4 is available)",
                            TRAFO_UNSUPPORTED_MSG, cgto_i.angular
                        )));
                    }

                    for local_jsh in 0..nsh_j {
                        let jsh = js + local_jsh;
                        let jsh_type = basis.sh2type(jsh);
                        let jj = basis.iao_sh(jsh);
                        let cgto_j = basis.cgto(local_jsh, jsh_type);
                        if !is_supported_trafo_moment(cgto_j.angular) {
                            return Err(Error::InvalidInput(format!(
                                "{} (lj={}, only up to g/l=4 is available)",
                                TRAFO_UNSUPPORTED_MSG, cgto_j.angular
                            )));
                        }

                        // Compute overlap for this CGTO pair
                        let s = overlap_cgto(cgto_j, cgto_i, r2, &vec, basis.intcut());

                        let nao_i = MSAO[cgto_i.angular];
                        let nao_j = MSAO[cgto_j.angular];

                        // Copy into overlap matrix
                        for iao in 0..nao_i {
                            for jao in 0..nao_j {
                                overlap[[jj + jao, ii + iao]] += s[[jao, iao]];
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(overlap)
}

/// Trait for basis set access
///
/// This trait abstracts the interface needed by the overlap calculation
/// from the specific basis set implementation.
pub trait Basis {
    /// Total number of atomic orbitals
    fn nao(&self) -> usize;
    /// Number of shells on a given atom
    fn nsh_at(&self, iat: usize) -> usize;
    /// Number of shells for a given element type
    fn nsh_id(&self, izp: usize) -> usize;
    /// Shell offset for an atom
    fn ish_at(&self, iat: usize) -> usize;
    /// Shell type index for a global shell index
    fn sh2type(&self, ish: usize) -> usize;
    /// AO offset for a shell
    fn iao_sh(&self, ish: usize) -> usize;
    /// Get CGTO for a shell and element type
    fn cgto(&self, ish: usize, izp: usize) -> &Cgto;
    /// Integral cutoff
    fn intcut(&self) -> Real;
    /// Real-space cutoff for lattice sums
    fn cutoff(&self) -> Real;
}

#[cfg(test)]
mod tests {
    use super::overlap_curvature_cgto;

    #[test]
    fn overlap_curvature_matches_the_full_moment_recurrence() {
        use crate::basis::r#type::Cgto;
        use crate::integral::multipole_grad::multipole_curvature;
        use ndarray::s;

        let shell = |angular, exponents: Vec<f64>| Cgto {
            angular,
            nprim: exponents.len(),
            exponents,
            coefficients: vec![1.3, -0.6],
            gamma: 0.0,
        };
        for l in 0..=3 {
            for k in 0..=3 {
                let bra = shell(l, vec![1.3, 0.44]);
                let ket = shell(k, vec![0.36, 0.91]);
                let delta = [0.23, -0.96, 1.77];
                let overlap = overlap_curvature_cgto(&bra, &ket, delta, 25.0).unwrap();
                let moments = multipole_curvature(&bra, &ket, delta, 25.0).unwrap();
                for (a, row) in overlap.iter().enumerate() {
                    for (b, block) in row.iter().enumerate() {
                        for (&v, &reference) in block.iter().zip(moments.slice(s![a, b, 0, .., ..])) {
                            assert!((v - reference).abs() < 1.0e-11);
                        }
                    }
                }
            }
        }
    }
    use super::*;
    use crate::basis::r#type::Cgto;
    use crate::integral::multipole_grad::{multipole_grad_cgto, multipole_grad_cgto_gxtb_ordered};
    use mctc::io::Element;
    use nalgebra::Point3;

    struct UnsupportedMomentBasis {
        cgto_h: Cgto,
    }

    impl Basis for UnsupportedMomentBasis {
        fn nao(&self) -> usize {
            MSAO[self.cgto_h.angular]
        }

        fn nsh_at(&self, _iat: usize) -> usize {
            1
        }

        fn nsh_id(&self, _izp: usize) -> usize {
            1
        }

        fn ish_at(&self, _iat: usize) -> usize {
            0
        }

        fn sh2type(&self, _ish: usize) -> usize {
            0
        }

        fn iao_sh(&self, _ish: usize) -> usize {
            0
        }

        fn cgto(&self, _ish: usize, _izp: usize) -> &Cgto {
            &self.cgto_h
        }

        fn intcut(&self) -> Real {
            1.0e12
        }

        fn cutoff(&self) -> Real {
            10.0
        }
    }

    #[test]
    fn test_overlap_1d() {
        // Test 1D overlap integrals
        let alpha: Real = 1.0;

        // Even moments should be non-zero
        assert!((overlap_1d(0, alpha) - 1.0).abs() < 1e-10);
        assert!(overlap_1d(2, alpha) > 0.0);
        assert!(overlap_1d(4, alpha) > 0.0);

        // Odd moments should be zero
        assert_eq!(overlap_1d(1, alpha), 0.0);
        assert_eq!(overlap_1d(3, alpha), 0.0);
    }

    #[test]
    fn test_horizontal_shift() {
        // Test horizontal shift for various angular momenta
        let mut cfs_s = [1.0, 0.0, 0.0, 0.0, 0.0];
        horizontal_shift(0.5, 0, &mut cfs_s);
        assert_eq!(cfs_s[0], 1.0); // s orbital unchanged

        let mut cfs_p = [0.0, 1.0, 0.0, 0.0, 0.0];
        horizontal_shift(0.5, 1, &mut cfs_p);
        assert!((cfs_p[0] - 0.5).abs() < 1e-10);

        let mut cfs_d = [0.0, 0.0, 1.0, 0.0, 0.0];
        horizontal_shift(0.5, 2, &mut cfs_d);
        assert!((cfs_d[0] - 0.25).abs() < 1e-10);
        assert!((cfs_d[1] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn generic_overlap_gradient_matches_full_tblite_kernel_through_f() {
        let cgto = |angular| Cgto {
            angular,
            nprim: 2,
            exponents: vec![0.83 + 0.11 * angular as Real, 1.37 + 0.07 * angular as Real],
            coefficients: vec![
                0.72 - 0.03 * angular as Real,
                -0.21 + 0.02 * angular as Real,
            ],
            gamma: 0.0,
        };
        let vector: [Real; 3] = [0.73, -0.41, 0.29];
        let r2 = vector.iter().map(|value| value * value).sum();

        for angular_j in 0..=3 {
            for angular_i in 0..=3 {
                let cgto_j = cgto(angular_j);
                let cgto_i = cgto(angular_i);
                let (expected_overlap, _, _, expected_gradient, _, _, _, _) =
                    multipole_grad_cgto(&cgto_j, &cgto_i, r2, &vector, 40.0);
                let (actual_overlap, actual_gradient) =
                    overlap_grad_cgto(&cgto_j, &cgto_i, r2, &vector, 40.0);
                let overlap_error = actual_overlap
                    .iter()
                    .zip(expected_overlap.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                let gradient_error = actual_gradient
                    .iter()
                    .flat_map(|matrix| matrix.iter())
                    .zip(expected_gradient.iter().flat_map(|matrix| matrix.iter()))
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                assert!(
                    overlap_error <= 2.0e-14 && gradient_error <= 2.0e-14,
                    "generic overlap-gradient mismatch l_j={angular_j} l_i={angular_i}: overlap={overlap_error:.16e} gradient={gradient_error:.16e}"
                );
            }
        }
    }

    #[test]
    fn fused_gradient_and_coefficient_derivative_match_independent_kernels() {
        let vector: [Real; 3] = [0.73, -0.41, 0.29];
        let r2 = vector.iter().map(|value| value * value).sum();
        for angular_j in 0..=3 {
            for angular_i in 0..=3 {
                let cgto_j = Cgto {
                    angular: angular_j,
                    nprim: 2,
                    exponents: vec![0.83 + 0.11 * angular_j as Real, 1.37],
                    coefficients: vec![0.72, -0.21],
                    gamma: 0.0,
                };
                let cgto_i = Cgto {
                    angular: angular_i,
                    nprim: 2,
                    exponents: vec![0.91 + 0.07 * angular_i as Real, 1.51],
                    coefficients: vec![0.63, -0.17],
                    gamma: 0.0,
                };
                let derivative_cgto_i = Cgto {
                    coefficients: vec![-0.13, 0.47],
                    ..cgto_i.clone()
                };
                let (_, expected_gradient) = overlap_grad_cgto(&cgto_j, &cgto_i, r2, &vector, 40.0);
                let expected_coefficient_derivative =
                    overlap_cgto(&cgto_j, &derivative_cgto_i, r2, &vector, 40.0);
                let (actual_overlap, actual_gradient, actual_coefficient_derivative) =
                    overlap_grad_and_right_coefficient_derivative_cgto(
                        &cgto_j,
                        &cgto_i,
                        &derivative_cgto_i,
                        r2,
                        &vector,
                        40.0,
                    )
                    .unwrap();
                let expected_overlap = overlap_cgto(&cgto_j, &cgto_i, r2, &vector, 40.0);
                let overlap_error = actual_overlap
                    .iter()
                    .zip(expected_overlap.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                let gradient_error = actual_gradient
                    .iter()
                    .flat_map(|matrix| matrix.iter())
                    .zip(expected_gradient.iter().flat_map(|matrix| matrix.iter()))
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                let coefficient_error = actual_coefficient_derivative
                    .iter()
                    .zip(expected_coefficient_derivative.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                assert!(
                    overlap_error <= 2.0e-14
                        && gradient_error <= 2.0e-14
                        && coefficient_error <= 2.0e-14,
                    "fused overlap mismatch l_j={angular_j} l_i={angular_i}: overlap={overlap_error:.16e} gradient={gradient_error:.16e} coefficient={coefficient_error:.16e}"
                );
            }
        }
    }

    #[test]
    fn direct_weighted_gradient_and_coefficient_derivative_matches_materialized_kernel_through_f() {
        let vector: [Real; 3] = [0.73, -0.41, 0.29];
        let r2 = vector.iter().map(|value| value * value).sum();
        for angular_j in 0..=3 {
            for angular_i in 0..=3 {
                let cgto_j = Cgto {
                    angular: angular_j,
                    nprim: 2,
                    exponents: vec![0.83 + 0.11 * angular_j as Real, 1.37],
                    coefficients: vec![0.72, -0.21],
                    gamma: 0.0,
                };
                let cgto_i = Cgto {
                    angular: angular_i,
                    nprim: 2,
                    exponents: vec![0.91 + 0.07 * angular_i as Real, 1.51],
                    coefficients: vec![0.63, -0.17],
                    gamma: 0.0,
                };
                let derivative_cgto_i = Cgto {
                    coefficients: vec![-0.13, 0.47],
                    ..cgto_i.clone()
                };
                let rows = MSAO[angular_j];
                let cols = MSAO[angular_i];
                let weights: Vec<Real> = (0..rows * cols)
                    .map(|index| 0.17 + 0.031 * index as Real - 0.007 * (index % 4) as Real)
                    .collect();

                let (_, gradient, coefficient_derivative) =
                    overlap_grad_and_right_coefficient_derivative_cgto(
                        &cgto_j,
                        &cgto_i,
                        &derivative_cgto_i,
                        r2,
                        &vector,
                        40.0,
                    )
                    .unwrap();
                let expected_gradient: [Real; 3] = std::array::from_fn(|direction| {
                    gradient[direction]
                        .iter()
                        .zip(weights.iter())
                        .map(|(value, weight)| value * weight)
                        .sum()
                });
                let expected_coefficient_derivative: Real = coefficient_derivative
                    .iter()
                    .zip(weights.iter())
                    .map(|(value, weight)| value * weight)
                    .sum();

                let (actual_gradient, actual_coefficient_derivative) =
                    overlap_grad_and_right_coefficient_derivative_weighted_contract_cgto(
                        &cgto_j,
                        &cgto_i,
                        &derivative_cgto_i,
                        r2,
                        &vector,
                        40.0,
                        &weights,
                    )
                    .unwrap();
                let gradient_error = actual_gradient
                    .iter()
                    .zip(expected_gradient.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                let coefficient_error =
                    (actual_coefficient_derivative - expected_coefficient_derivative).abs();
                assert!(
                    gradient_error <= 3.0e-13 && coefficient_error <= 3.0e-13,
                    "direct weighted overlap mismatch l_j={angular_j} l_i={angular_i}: gradient={gradient_error:.16e} coefficient={coefficient_error:.16e}"
                );
            }
        }
    }

    #[test]
    fn paired_coefficient_derivatives_match_independent_overlap_kernels() {
        let vector: [Real; 3] = [0.73, -0.41, 0.29];
        let r2 = vector.iter().map(|value| value * value).sum();
        for angular_j in 0..=3 {
            for angular_i in 0..=3 {
                let cgto_j = Cgto {
                    angular: angular_j,
                    nprim: 2,
                    exponents: vec![0.83 + 0.11 * angular_j as Real, 1.37],
                    coefficients: vec![0.72, -0.21],
                    gamma: 0.0,
                };
                let cgto_i = Cgto {
                    angular: angular_i,
                    nprim: 2,
                    exponents: vec![0.91 + 0.07 * angular_i as Real, 1.51],
                    coefficients: vec![0.63, -0.17],
                    gamma: 0.0,
                };
                let derivative_cgto_j = Cgto {
                    coefficients: vec![0.29, -0.41],
                    ..cgto_j.clone()
                };
                let derivative_cgto_i = Cgto {
                    coefficients: vec![-0.13, 0.47],
                    ..cgto_i.clone()
                };
                let expected_left = overlap_cgto(&derivative_cgto_j, &cgto_i, r2, &vector, 40.0);
                let expected_right = overlap_cgto(&cgto_j, &derivative_cgto_i, r2, &vector, 40.0);
                let (actual_left, actual_right) =
                    overlap_left_and_right_coefficient_derivatives_cgto(
                        &cgto_j,
                        &cgto_i,
                        &derivative_cgto_j,
                        &derivative_cgto_i,
                        r2,
                        &vector,
                        40.0,
                    )
                    .unwrap();
                let left_error = actual_left
                    .iter()
                    .zip(expected_left.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                let right_error = actual_right
                    .iter()
                    .zip(expected_right.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                assert!(
                    left_error <= 2.0e-14 && right_error <= 2.0e-14,
                    "paired coefficient derivative mismatch l_j={angular_j} l_i={angular_i}: left={left_error:.16e} right={right_error:.16e}"
                );
            }
        }
    }

    #[test]
    fn released_gradient_and_paired_coefficient_derivatives_share_overlap_through_f() {
        let vector: [Real; 3] = [0.73, -0.41, 0.29];
        let r2 = vector.iter().map(|value| value * value).sum();
        for angular_j in 0..=3 {
            for angular_i in 0..=3 {
                let cgto_j = Cgto {
                    angular: angular_j,
                    nprim: 2,
                    exponents: vec![0.83 + 0.11 * angular_j as Real, 1.37],
                    coefficients: vec![0.72, -0.21],
                    gamma: 0.0,
                };
                let cgto_i = Cgto {
                    angular: angular_i,
                    nprim: 2,
                    exponents: vec![0.91 + 0.07 * angular_i as Real, 1.51],
                    coefficients: vec![0.63, -0.17],
                    gamma: 0.0,
                };
                let derivative_cgto_j = Cgto {
                    coefficients: vec![0.29, -0.41],
                    ..cgto_j.clone()
                };
                let derivative_cgto_i = Cgto {
                    coefficients: vec![-0.13, 0.47],
                    ..cgto_i.clone()
                };
                let (expected_overlap, expected_gradient) =
                    overlap_grad_cgto_gxtb_ordered(&cgto_j, &cgto_i, r2, &vector, 40.0);
                let (expected_left, expected_right) =
                    overlap_left_and_right_coefficient_derivatives_cgto(
                        &cgto_j,
                        &cgto_i,
                        &derivative_cgto_j,
                        &derivative_cgto_i,
                        r2,
                        &vector,
                        40.0,
                    )
                    .unwrap();
                let (overlap, gradient, left, right) =
                    overlap_grad_and_both_coefficient_derivatives_cgto_gxtb_ordered(
                        &cgto_j,
                        &cgto_i,
                        &derivative_cgto_j,
                        &derivative_cgto_i,
                        r2,
                        &vector,
                        40.0,
                    )
                    .unwrap();
                let max_error = overlap
                    .iter()
                    .zip(expected_overlap.iter())
                    .chain(
                        gradient
                            .iter()
                            .flat_map(|matrix| matrix.iter())
                            .zip(expected_gradient.iter().flat_map(|matrix| matrix.iter())),
                    )
                    .chain(left.iter().zip(expected_left.iter()))
                    .chain(right.iter().zip(expected_right.iter()))
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                assert!(
                    max_error <= 2.0e-14,
                    "released fused overlap derivative mismatch l_j={angular_j} l_i={angular_i}: max={max_error:.16e}"
                );
            }
        }
    }

    #[test]
    fn released_gxtb_overlap_gradient_matches_pinned_full_kernel_through_f() {
        let cgto = |angular| Cgto {
            angular,
            nprim: 2,
            exponents: vec![0.83 + 0.11 * angular as Real, 1.37 + 0.07 * angular as Real],
            coefficients: vec![
                0.72 - 0.03 * angular as Real,
                -0.21 + 0.02 * angular as Real,
            ],
            gamma: 0.0,
        };
        let vector: [Real; 3] = [0.73, -0.41, 0.29];
        let r2 = vector.iter().map(|value| value * value).sum();

        for angular_j in 0..=3 {
            for angular_i in 0..=3 {
                let cgto_j = cgto(angular_j);
                let cgto_i = cgto(angular_i);
                let (expected_overlap, _, _, expected_gradient, _, _, _, _) =
                    multipole_grad_cgto_gxtb_ordered(&cgto_j, &cgto_i, r2, &vector, 40.0);
                let (actual_overlap, actual_gradient) =
                    overlap_grad_cgto_gxtb_ordered(&cgto_j, &cgto_i, r2, &vector, 40.0);

                let overlap_error = actual_overlap
                    .iter()
                    .zip(expected_overlap.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                let gradient_error = actual_gradient
                    .iter()
                    .flat_map(|matrix| matrix.iter())
                    .zip(expected_gradient.iter().flat_map(|matrix| matrix.iter()))
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, Real::max);
                assert!(
                    overlap_error <= 2.0e-14 && gradient_error <= 2.0e-14,
                    "released overlap-gradient mismatch l_j={angular_j} l_i={angular_i}: overlap={overlap_error:.16e} gradient={gradient_error:.16e}"
                );
            }
        }
    }

    #[test]
    fn test_form_product_f_branch_matches_tblite_recurrence() {
        let a = [0.7, -1.2, 2.3, -0.4, 0.0];
        let b = [-0.5, 1.1, 0.9, -1.7, 0.0];
        let mut d = [0.0; 9];
        form_product(&a, &b, 3, 3, &mut d);

        let expected_d4 = a[1] * b[3] + a[3] * b[1] + a[2] * b[2];
        let expected_d5 = a[2] * b[3] + a[3] * b[2];
        let expected_d6 = a[3] * b[3];

        assert!((d[4] - expected_d4).abs() < 1.0e-12);
        assert!((d[5] - expected_d5).abs() < 1.0e-12);
        assert!((d[6] - expected_d6).abs() < 1.0e-12);
    }

    #[test]
    fn test_form_product_g_branch_matches_tblite_recurrence() {
        // Current upstream xTB parametrizations do not instantiate g shells in production.
        // Keep this as a direct source-conformance test for the translated recurrence.
        let a = [1.0, 2.0, 3.0, 4.0, 5.0];
        let b = [10.0, 20.0, 30.0, 40.0, 50.0];
        let mut d = [0.0; 9];
        form_product(&a, &b, 4, 4, &mut d);

        let expected = [10.0, 40.0, 100.0, 200.0, 350.0, 590.0, 460.0, 400.0, 250.0];
        for idx in 0..expected.len() {
            assert!(
                (d[idx] - expected[idx]).abs() < 1.0e-12,
                "Mismatch at d[{idx}]: got {}, expected {}",
                d[idx],
                expected[idx]
            );
        }
    }

    #[test]
    fn test_transform_f_g_no_panic() {
        let mut cart_ff = Array2::zeros((10, 10));
        for i in 0..10 {
            cart_ff[[i, i]] = 1.0;
        }
        let mut sphr_ff = Array2::zeros((7, 7));
        transform0(3, 3, &cart_ff, &mut sphr_ff);
        let norm_ff: Real = sphr_ff.iter().map(|x| x * x).sum::<Real>().sqrt();
        assert!(
            norm_ff.is_finite() && norm_ff > 0.0,
            "f-f transformation should be finite and non-zero"
        );

        let mut cart_gg = Array2::zeros((15, 15));
        for i in 0..15 {
            cart_gg[[i, i]] = 0.5 + i as Real * 0.1;
        }
        let mut sphr_gg = Array2::zeros((13, 13));
        transform0(4, 4, &cart_gg, &mut sphr_gg);
        let norm_gg: Real = sphr_gg.iter().map(|x| x * x).sum::<Real>().sqrt();
        assert!(
            norm_gg.is_finite() && norm_gg > 0.0,
            "g-g transformation should be finite and non-zero"
        );
    }

    #[test]
    fn spherical_coefficients_to_cartesian_uses_source_exact_d_transform() {
        let spherical = [0.0, 0.0, 1.0, 0.0, 0.0];
        let mut cartesian = [0.0; 6];
        spherical_coefficients_to_cartesian(2, &spherical, &mut cartesian).unwrap();
        assert_eq!(cartesian, [-0.5, -0.5, 1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn spherical_coefficients_to_cartesian_uses_every_source_exact_f_row() {
        let (_, f_trafo) = solid_harmonic_transform(3).unwrap();
        for row in 0..MSAO[3] {
            let mut spherical = [0.0; 7];
            spherical[row] = 1.0;
            let mut cartesian = [0.0; 10];
            spherical_coefficients_to_cartesian(3, &spherical, &mut cartesian).unwrap();
            assert_eq!(cartesian.as_slice(), &f_trafo[row * 10..(row + 1) * 10]);
        }
    }

    #[test]
    fn test_transform0_mixed_df_preserves_negative_m_d_yz_channel() {
        let mut cart_df = Array2::zeros((MLAO[2], MLAO[3]));
        // d(yz), f(zzz).  tblite trafo.f90 maps d(yz) -> m=-1 with sqrt(3)
        // and f(zzz) -> m=0 with unit weight.
        cart_df[[5, 2]] = 1.0;
        let mut sphr_df = Array2::zeros((MSAO[2], MSAO[3]));
        transform0(2, 3, &cart_df, &mut sphr_df);
        assert!((sphr_df[[1, 3]] - 3.0_f64.sqrt()).abs() < 1.0e-15);
        assert!(sphr_df[[3, 3]].abs() < 1.0e-15);

        let mut cart_fd = Array2::zeros((MLAO[3], MLAO[2]));
        cart_fd[[2, 5]] = 1.0;
        let mut sphr_fd = Array2::zeros((MSAO[3], MSAO[2]));
        transform0(3, 2, &cart_fd, &mut sphr_fd);
        assert!((sphr_fd[[3, 1]] - 3.0_f64.sqrt()).abs() < 1.0e-15);
        assert!(sphr_fd[[3, 3]].abs() < 1.0e-15);
    }

    #[test]
    fn test_transform0_back_row_major_pair_is_adjoint_for_spd() {
        for lj in 0..=2 {
            for li in 0..=2 {
                let cart_rows = MLAO[lj];
                let cart_cols = MLAO[li];
                let rows = MSAO[lj];
                let cols = MSAO[li];
                let n_sphr = rows * cols;
                let n_cart = cart_rows * cart_cols;
                let cart = Array2::from_shape_fn((cart_rows, cart_cols), |(row, col)| {
                    0.27 + 0.31 * row as Real - 0.19 * col as Real + 0.07 * (row * col) as Real
                });
                let mut sphr = vec![0.0; n_sphr];
                transform0_row_major_into(lj, li, &cart, &mut sphr);

                let weight_a: Vec<Real> = (0..n_sphr)
                    .map(|idx| 0.11 + 0.03 * idx as Real - 0.005 * (idx % 3) as Real)
                    .collect();
                let weight_b: Vec<Real> = (0..n_sphr)
                    .map(|idx| -0.17 + 0.02 * idx as Real + 0.007 * (idx % 2) as Real)
                    .collect();
                let mut cart_a = vec![9.0; n_cart];
                let mut cart_b = vec![-9.0; n_cart];
                transform0_back_row_major_pair_into(
                    lj,
                    li,
                    &weight_a,
                    &weight_b,
                    &mut cart_a,
                    &mut cart_b,
                );

                let lhs_a: Real = weight_a
                    .iter()
                    .zip(sphr.iter())
                    .map(|(weight, value)| weight * value)
                    .sum();
                let lhs_b: Real = weight_b
                    .iter()
                    .zip(sphr.iter())
                    .map(|(weight, value)| weight * value)
                    .sum();
                let rhs_a: Real = cart_a
                    .iter()
                    .enumerate()
                    .map(|(idx, weight)| weight * cart[[idx / cart_cols, idx % cart_cols]])
                    .sum();
                let rhs_b: Real = cart_b
                    .iter()
                    .enumerate()
                    .map(|(idx, weight)| weight * cart[[idx / cart_cols, idx % cart_cols]])
                    .sum();

                assert!(
                    (lhs_a - rhs_a).abs() < 1.0e-12,
                    "lj={lj} li={li} block=a lhs={lhs_a} rhs={rhs_a}"
                );
                assert!(
                    (lhs_b - rhs_b).abs() < 1.0e-12,
                    "lj={lj} li={li} block=b lhs={lhs_b} rhs={rhs_b}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "[Fatal] Moments higher than g are not supported")]
    fn test_transform_h_moment_panics_with_fortran_message() {
        let cart = Array2::zeros((MLAO[4], MLAO[5]));
        let mut sphr = Array2::zeros((MSAO[4], MSAO[5]));
        transform0(4, 5, &cart, &mut sphr);
    }

    #[test]
    fn test_compute_overlap_returns_error_for_h_moment() {
        let structure = Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)])
            .expect("single atom structure");
        let basis = UnsupportedMomentBasis {
            cgto_h: Cgto {
                angular: 5,
                nprim: 1,
                exponents: vec![1.0],
                coefficients: vec![1.0],
                gamma: 0.0,
            },
        };

        let err = compute_overlap(&basis, &structure, None).expect_err("h moments should fail");
        match err {
            Error::InvalidInput(msg) => {
                assert!(msg.contains("[Fatal] Moments higher than g are not supported"));
                assert!(msg.contains("only up to g/l=4 is available"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn test_integral_screening() {
        // Test that integrals are correctly screened
        let alpha1: Real = 1.0;
        let alpha2: Real = 1.0;
        let cutoff: Real = 1e-10;

        // Close atoms should not be screened
        assert!(integral_screening(1.0, alpha1, alpha2, cutoff));

        // Distant atoms should be screened
        assert!(!integral_screening(1000.0, alpha1, alpha2, cutoff));
    }
}
