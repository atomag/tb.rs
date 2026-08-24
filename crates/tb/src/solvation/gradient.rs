//! Gradients for solvation models
//!
//! This module implements gradients of Born radii and surface areas
//! for use in geometry optimizations and molecular dynamics.
//!
//! Reference: tblite/src/tblite/solvation/gradient.f90

use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3};

use super::born::{BornParameters, RadiusSource};
use super::data::{get_vdw_rad_bondi, get_vdw_rad_cosmo, get_vdw_rad_d3};

/// Derivatives of Born radii
///
/// Contains derivatives of Born radii with respect to atomic positions:
/// `dR_i/dr_j[k]` for all atoms i, j and components k = (x, y, z).
#[derive(Debug, Clone)]
pub struct BornRadiiDerivatives {
    /// `dR_i/dr_j[k]` for all i, j, k.
    /// Shape: (natoms, natoms, 3)
    pub d_r_dr: Array3<Real>,
}

impl BornRadiiDerivatives {
    /// Create new Born radii derivatives with uninitialized values
    pub fn new(natoms: usize) -> Self {
        Self {
            d_r_dr: Array3::zeros((natoms, natoms, 3)),
        }
    }

    /// Create Born radii derivatives filled with zeros
    pub fn zeros(natoms: usize) -> Self {
        Self::new(natoms)
    }

    /// Get the number of atoms
    pub fn natoms(&self) -> usize {
        self.d_r_dr.shape()[0]
    }

    /// Get derivative of R_i with respect to atom j's position
    pub fn get_derivative(&self, i: usize, j: usize) -> [Real; 3] {
        [
            self.d_r_dr[[i, j, 0]],
            self.d_r_dr[[i, j, 1]],
            self.d_r_dr[[i, j, 2]],
        ]
    }

    /// Set derivative of R_i with respect to atom j's position
    pub fn set_derivative(&mut self, i: usize, j: usize, deriv: [Real; 3]) {
        self.d_r_dr[[i, j, 0]] = deriv[0];
        self.d_r_dr[[i, j, 1]] = deriv[1];
        self.d_r_dr[[i, j, 2]] = deriv[2];
    }

    /// Add to derivative of R_i with respect to atom j's position
    pub fn add_derivative(&mut self, i: usize, j: usize, deriv: [Real; 3]) {
        self.d_r_dr[[i, j, 0]] += deriv[0];
        self.d_r_dr[[i, j, 1]] += deriv[1];
        self.d_r_dr[[i, j, 2]] += deriv[2];
    }

    /// Get derivative value (for compatibility with CDS model)
    pub fn get(&self, i: usize, j: usize, d: usize) -> Real {
        self.d_r_dr[[i, j, d]]
    }
}

/// Derivatives of surface area
///
/// Contains derivatives of solvent-accessible surface areas with respect
/// to atomic positions: `dA_i/dr_j[k]` for all atoms i, j and components k = (x, y, z).
#[derive(Debug, Clone)]
pub struct SurfaceDerivatives {
    /// `dA_i/dr_j[k]` for all i, j, k.
    /// Shape: (natoms, natoms, 3)
    pub d_a_dr: Array3<Real>,
    /// Simplified area gradients for CDS (natoms, 3)
    pub area_grad: Array2<Real>,
    /// Volume gradients for CDS (natoms, 3)
    pub volume_grad: Array2<Real>,
}

impl SurfaceDerivatives {
    /// Create new surface derivatives with uninitialized values
    pub fn new(natoms: usize) -> Self {
        Self {
            d_a_dr: Array3::zeros((natoms, natoms, 3)),
            area_grad: Array2::zeros((natoms, 3)),
            volume_grad: Array2::zeros((natoms, 3)),
        }
    }

    /// Create surface derivatives filled with zeros
    pub fn zeros(natoms: usize) -> Self {
        Self::new(natoms)
    }

    /// Get the number of atoms
    pub fn natoms(&self) -> usize {
        self.d_a_dr.shape()[0]
    }

    /// Get derivative of A_i with respect to atom j's position
    pub fn get_derivative(&self, i: usize, j: usize) -> [Real; 3] {
        [
            self.d_a_dr[[i, j, 0]],
            self.d_a_dr[[i, j, 1]],
            self.d_a_dr[[i, j, 2]],
        ]
    }

    /// Set derivative of A_i with respect to atom j's position
    pub fn set_derivative(&mut self, i: usize, j: usize, deriv: [Real; 3]) {
        self.d_a_dr[[i, j, 0]] = deriv[0];
        self.d_a_dr[[i, j, 1]] = deriv[1];
        self.d_a_dr[[i, j, 2]] = deriv[2];
    }

    /// Add to derivative of A_i with respect to atom j's position
    pub fn add_derivative(&mut self, i: usize, j: usize, deriv: [Real; 3]) {
        self.d_a_dr[[i, j, 0]] += deriv[0];
        self.d_a_dr[[i, j, 1]] += deriv[1];
        self.d_a_dr[[i, j, 2]] += deriv[2];
    }

    /// Get derivative value (for compatibility with CDS model)
    pub fn get(&self, i: usize, j: usize, d: usize) -> Real {
        self.d_a_dr[[i, j, d]]
    }
}

/// Derivative of OBC (Onufriev-Bashford-Case) descreening function
///
/// The OBC descreening function is:
/// S_ij = (r_ij/R_i)^6 / (1 + (r_ij/R_i)^6) * (1 - r_ij/(2*R_i))^2
///
/// This function computes the analytical derivatives:
/// - dS/d(r_ij): derivative with respect to distance
/// - dS/dR_i: derivative with respect to Born radius
///
/// # Arguments
/// * `r_ij` - Distance between atoms i and j (Å)
/// * `R_i` - Born radius of atom i (Å)
///
/// # Returns
/// Tuple of (dS/d(r_ij), dS/dR_i)
///
/// # Mathematical Details
///
/// Let x = r_ij / R_i, then:
///
/// S(x) = x^6 / (1 + x^6) * (1 - x/2)^2
///
/// The derivative is computed using the chain rule:
/// dS/d(r_ij) = dS/dx * dx/d(r_ij) = dS/dx / R_i
/// dS/dR_i = dS/dx * dx/dR_i = -dS/dx * r_ij / R_i^2
///
/// Where:
/// dS/dx = [6*x^5/(1+x^6)^2] * (1 - x/2)^2
///       + [x^6/(1+x^6)] * [-1/2 * 2*(1 - x/2)]
///       = 6*x^5*(1-x/2)^2/(1+x^6)^2 - x^6*(1-x/2)/(1+x^6)
fn obc_descreening_derivative(r_ij: Real, r_i: Real) -> (Real, Real) {
    if r_ij >= r_i {
        // Outside the descreening region, S = 1 (constant)
        return (0.0, 0.0);
    }

    if r_i <= 0.0 {
        return (0.0, 0.0);
    }

    let x = r_ij / r_i;
    let x2 = x * x;
    let x3 = x2 * x;
    let x4 = x3 * x;
    let x5 = x4 * x;
    let x6 = x5 * x;

    let denom = 1.0 + x6;
    let denom2 = denom * denom;

    // First term: x^6 / (1 + x^6)
    let term1 = x6 / denom;

    // Second term: (1 - x/2)^2
    let term2_val = 1.0 - x / 2.0;
    let term2 = term2_val * term2_val;

    // Derivative of term1 with respect to x
    // d/dx[x^6/(1+x^6)] = (6*x^5*(1+x^6) - x^6*6*x^5) / (1+x^6)^2
    //                    = 6*x^5 / (1+x^6)^2
    let dterm1_dx = 6.0 * x5 / denom2;

    // Derivative of term2 with respect to x
    // d/dx[(1-x/2)^2] = 2*(1-x/2)*(-1/2) = -(1-x/2)
    let dterm2_dx = -term2_val;

    // Chain rule: dS/dx = d(term1*term2)/dx = dterm1_dx * term2 + term1 * dterm2_dx
    let ds_dx = dterm1_dx * term2 + term1 * dterm2_dx;

    // Convert to derivatives w.r.t. r_ij and R_i
    let ds_dr = ds_dx / r_i;
    let ds_d_r = -ds_dx * r_ij / (r_i * r_i);

    (ds_dr, ds_d_r)
}

/// Distance vector and its derivative
///
/// For distance r_ij = |r_i - r_j|:
/// `d(r_ij)/d(r_j[k]) = (r_j[k] - r_i[k]) / r_ij`
///
/// # Arguments
/// * `position_i` - Position of atom i
/// * `position_j` - Position of atom j
/// * `r_ij` - Distance between atoms
///
/// # Returns
/// Array of [dx/dr_j, dy/dr_j, dz/dr_j]
fn distance_vector_derivative(
    position_i: &[Real; 3],
    position_j: &[Real; 3],
    r_ij: Real,
) -> [Real; 3] {
    if r_ij < 1e-12 {
        return [0.0, 0.0, 0.0];
    }

    let inv_r = 1.0 / r_ij;
    [
        (position_j[0] - position_i[0]) * inv_r,
        (position_j[1] - position_i[1]) * inv_r,
        (position_j[2] - position_i[2]) * inv_r,
    ]
}

/// Calculate Born radii derivatives
///
/// Born radii are calculated as:
/// 1/R_i = sum_j (1/r_ij) * S_ij
///
/// The derivatives are computed using chain rule:
/// d(1/R_i)/dr_k = sum_j [d(1/r_ij)/dr_k * S_ij + (1/r_ij) * dS_ij/dr_k]
///
/// Then:
/// dR_i/dr_k = -R_i^2 * d(1/R_i)/dr_k
///
/// This function computes `dR_i/dr_j[k]` for all atoms i, j and components k.
///
/// # Arguments
/// * `structure` - Molecular structure
/// * `born_params` - Born parameters including atomic radii and descreening settings
///
/// # Returns
/// BornRadiiDerivatives containing `dR_i/dr_j[k]`.
///
/// # Errors
/// Returns error if structure is invalid
pub fn calculate_born_radii_derivatives(
    structure: &Structure,
    born_params: &BornParameters,
) -> Result<BornRadiiDerivatives> {
    let natoms = structure.natoms;
    let positions = &structure.positions;

    // Get atomic radii (van der Waals radii)
    let atomic_radii: Vec<Real> = structure
        .elements
        .iter()
        .map(|element| match born_params.radius_source {
            RadiusSource::Cosmo => get_vdw_rad_cosmo(element.atomic_number() as usize),
            RadiusSource::D3 => get_vdw_rad_d3(element.atomic_number() as usize),
            RadiusSource::Bondi => get_vdw_rad_bondi(element.atomic_number() as usize),
        })
        .collect();

    // Initialize derivatives
    let mut derivs = BornRadiiDerivatives::zeros(natoms);

    // First pass: compute the Born radii themselves
    let mut born_radii = Array1::zeros(natoms);
    for i in 0..natoms {
        let mut inv_radius = 0.0;

        for j in 0..natoms {
            if i == j {
                continue;
            }

            let r_ij = distance(positions, i, j);

            if r_ij > born_params.rcutoff {
                continue;
            }

            // Descreening function
            let s_ij = if born_params.obc != [0.0, 0.0, 0.0] {
                obc_descreening_value(r_ij, atomic_radii[i])
            } else {
                // Simple descreening
                1.0
            };

            inv_radius += s_ij / r_ij;
        }

        born_radii[i] = 1.0 / (inv_radius * born_params.born_scale + born_params.born_offset);
    }

    // Second pass: compute derivatives
    for i in 0..natoms {
        let r_i = born_radii[i];
        let r_i_sq = r_i * r_i;
        let scale = born_params.born_scale;

        for j in 0..natoms {
            if i == j {
                continue;
            }

            let r_ij = distance(positions, i, j);

            if r_ij > born_params.rcutoff {
                continue;
            }

            // Distance vector derivative: dr_ij/dr_j[k]
            let pos_i = [positions[i].x, positions[i].y, positions[i].z];
            let pos_j = [positions[j].x, positions[j].y, positions[j].z];
            let dr_drj = distance_vector_derivative(&pos_i, &pos_j, r_ij);

            // Descreening function and its derivatives
            let (s_ij, ds_dr, _ds_d_r) = if born_params.obc != [0.0, 0.0, 0.0] {
                let (ds_dr, ds_d_r) = obc_descreening_derivative(r_ij, atomic_radii[i]);
                let s_ij = obc_descreening_value(r_ij, atomic_radii[i]);
                (s_ij, ds_dr, ds_d_r)
            } else {
                (1.0, 0.0, 0.0)
            };

            let inv_r_ij = 1.0 / r_ij;
            let inv_r_ij_sq = inv_r_ij * inv_r_ij;

            // Contribution to d(1/R_i)/dr_j
            // d(1/r_ij)/dr_j[k] = -(1/r_ij^2) * dr_ij/dr_j[k]
            // dS_ij/dr_j[k] = (dS/dr) * dr_ij/dr_j[k]
            let dinv_drj_scaled = [
                (-inv_r_ij_sq * dr_drj[0] * s_ij + inv_r_ij * ds_dr * dr_drj[0]) * scale,
                (-inv_r_ij_sq * dr_drj[1] * s_ij + inv_r_ij * ds_dr * dr_drj[1]) * scale,
                (-inv_r_ij_sq * dr_drj[2] * s_ij + inv_r_ij * ds_dr * dr_drj[2]) * scale,
            ];

            // dR_i/dr_j = -R_i^2 * d(1/R_i)/dr_j
            let dr_drj = [
                -r_i_sq * dinv_drj_scaled[0],
                -r_i_sq * dinv_drj_scaled[1],
                -r_i_sq * dinv_drj_scaled[2],
            ];

            // Store the derivative
            derivs.set_derivative(i, j, dr_drj);

            // Add to derivative with respect to atom i (action-reaction)
            derivs.add_derivative(i, i, dr_drj);
        }
    }

    Ok(derivs)
}

/// Calculate surface area derivatives from Born radii derivatives
///
/// For a simple spherical atom model:
/// A_i = 4 * pi * R_i^2
/// V_i = (4/3) * pi * R_i^3
///
/// The derivatives are:
/// dA_i/dr_k = 8 * pi * R_i * dR_i/dr_k
/// dV_i/dr_k = 4 * pi * R_i^2 * dR_i/dr_k
///
/// # Arguments
/// * `born_radii` - Born radii for each atom
/// * `born_derivs` - Born radii derivatives
///
/// # Returns
/// SurfaceDerivatives containing `dA_i/dr_j[k]`.
///
/// # Errors
/// Returns error if dimensions don't match
pub fn calculate_surface_derivatives(
    born_radii: &Array1<Real>,
    born_derivs: &BornRadiiDerivatives,
) -> Result<SurfaceDerivatives> {
    let natoms = born_radii.len();
    let mut sas_derivs = SurfaceDerivatives::new(natoms);

    for i in 0..natoms {
        let r_i = born_radii[i];
        let d_a_d_r = 8.0 * std::f64::consts::PI * r_i; // d(4*pi*R^2)/dR = 8*pi*R
        let d_v_d_r = 4.0 * std::f64::consts::PI * r_i * r_i; // d(4/3*pi*R^3)/dR = 4*pi*R^2

        for j in 0..natoms {
            for d in 0..3 {
                let d_r_dr = born_derivs.get(i, j, d);
                sas_derivs.d_a_dr[[i, j, d]] = d_a_d_r * d_r_dr;
                sas_derivs.area_grad[[j, d]] += d_a_d_r * d_r_dr;
                sas_derivs.volume_grad[[j, d]] += d_v_d_r * d_r_dr;
            }
        }
    }

    Ok(sas_derivs)
}

/// Calculate surface area derivatives
///
/// For a simple spherical atom model:
/// A_i = 4 * pi * R_i^2
///
/// The derivatives are:
/// dA_i/dr_k = 8 * pi * R_i * dR_i/dr_k
///
/// # Arguments
/// * `structure` - Molecular structure
/// * `born_radii` - Born radii for each atom
///
/// # Returns
/// SurfaceDerivatives containing `dA_i/dr_j[k]`.
///
/// # Errors
/// Returns error if dimensions don't match
pub fn calculate_sasa_derivatives_with_parameters(
    structure: &Structure,
    born_radii: &Array1<Real>,
    born_params: &BornParameters,
) -> Result<SurfaceDerivatives> {
    let natoms = structure.natoms;

    if born_radii.len() != natoms {
        return Err(Error::InvalidInput(
            "Born radii must match number of atoms".to_string(),
        ));
    }

    let born_derivs = calculate_born_radii_derivatives(structure, born_params)?;

    let mut sas_derivs = SurfaceDerivatives::zeros(natoms);

    for i in 0..natoms {
        let r_i = born_radii[i];
        let d_a_d_r = 8.0 * std::f64::consts::PI * r_i; // d(4*pi*R^2)/dR = 8*pi*R

        for j in 0..natoms {
            let d_r_dr = born_derivs.get_derivative(i, j);
            let d_a_dr = [
                d_a_d_r * d_r_dr[0],
                d_a_d_r * d_r_dr[1],
                d_a_d_r * d_r_dr[2],
            ];

            sas_derivs.set_derivative(i, j, d_a_dr);
        }
    }

    Ok(sas_derivs)
}

/// Calculate surface area derivatives using the default Born model.
///
/// This helper keeps the historical API but the parameter choice is explicit in
/// `calculate_sasa_derivatives_with_parameters`.
pub fn calculate_sasa_derivatives(
    structure: &Structure,
    born_radii: &Array1<Real>,
) -> Result<SurfaceDerivatives> {
    calculate_sasa_derivatives_with_parameters(structure, born_radii, &BornParameters::default())
}

/// OBC descreening function value
///
/// S_ij = (r_ij/R_i)^6 / (1 + (r_ij/R_i)^6) * (1 - r_ij/(2*R_i))^2
fn obc_descreening_value(r_ij: Real, r_i: Real) -> Real {
    if r_ij >= r_i || r_i <= 0.0 {
        return 1.0;
    }

    let x = r_ij / r_i;
    let x6 = x.powi(6);

    let term1 = x6 / (1.0 + x6);
    let term2 = (1.0 - x / 2.0).powi(2);

    term1 * term2
}

/// Distance between two atoms
fn distance(positions: &[nalgebra::Point3<Real>], i: usize, j: usize) -> Real {
    let dx = positions[i].x - positions[j].x;
    let dy = positions[i].y - positions[j].y;
    let dz = positions[i].z - positions[j].z;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Test if gradient is finite (no NaN or Inf values)
///
/// # Arguments
/// * `gradient` - Gradient array to check
///
/// # Returns
/// true if all values are finite, false otherwise
pub fn is_gradient_finite(gradient: &Array2<Real>) -> bool {
    for &val in gradient.iter() {
        if !val.is_finite() {
            return false;
        }
    }
    true
}

/// Check translational invariance of gradient
///
/// For a neutral molecule, gradient should sum to zero
///
/// # Arguments
/// * `gradient` - Gradient array
/// * `charges` - Atomic charges
/// * `tolerance` - Tolerance for considering gradient zero
///
/// # Returns
/// true if gradient sums to approximately zero, false otherwise
pub fn check_translational_invariance(
    gradient: &Array2<Real>,
    _charges: &Array1<Real>,
    tolerance: Real,
) -> bool {
    let mut sum_grad = [0.0, 0.0, 0.0];

    for i in 0..gradient.nrows() {
        sum_grad[0] += gradient[[i, 0]];
        sum_grad[1] += gradient[[i, 1]];
        sum_grad[2] += gradient[[i, 2]];
    }

    let norm =
        (sum_grad[0] * sum_grad[0] + sum_grad[1] * sum_grad[1] + sum_grad[2] * sum_grad[2]).sqrt();
    norm < tolerance
}

/// Derivative of Coulomb interaction 1/r with respect to position
///
/// `d(1/r_ij)/dR_i[k] = -(x_k) / r^3`, where `x_k` is k-th component of `r_ij`.
///
/// # Arguments
/// * `dx` - x component of r_ij
/// * `dy` - y component of r_ij
/// * `dz` - z component of r_ij
/// * `r` - distance
///
/// # Returns
/// (d(1/r)/dx, d(1/r)/dy, d(1/r)/dz)
pub fn coulomb_derivative(dx: Real, dy: Real, dz: Real, r: Real) -> (Real, Real, Real) {
    if r < 1e-10 {
        return (0.0, 0.0, 0.0);
    }

    let r3 = r * r * r;
    let inv_r3 = 1.0 / r3;

    (-dx * inv_r3, -dy * inv_r3, -dz * inv_r3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, PeriodicBoundary};
    use nalgebra::Point3;

    fn create_test_structure(natoms: usize) -> Structure {
        let elements: Vec<Element> = (0..natoms)
            .map(|i| match i {
                0 => Element::Oxygen,
                1 | 2 => Element::Hydrogen,
                _ => Element::Carbon,
            })
            .collect();

        let positions: Vec<Point3<Real>> = (0..natoms)
            .map(|i| match i {
                0 => Point3::new(0.0, 0.0, 0.0),
                1 => Point3::new(1.0, 0.0, 0.0),
                2 => Point3::new(0.0, 1.0, 0.0),
                _ => Point3::new(i as Real, 0.0, 0.0),
            })
            .collect();

        Structure {
            natoms,
            elements,
            positions,
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        }
    }

    #[test]
    fn test_born_radii_derivatives_dimensions() {
        let structure = create_test_structure(3);
        let params = BornParameters::default();
        let derivs = calculate_born_radii_derivatives(&structure, &params).unwrap();

        assert_eq!(derivs.natoms(), 3);
        assert_eq!(derivs.d_r_dr.shape()[0], 3);
        assert_eq!(derivs.d_r_dr.shape()[1], 3);
        assert_eq!(derivs.d_r_dr.shape()[2], 3);
    }

    #[test]
    fn test_born_radii_derivatives_zeros() {
        let derivs = BornRadiiDerivatives::zeros(5);
        assert_eq!(derivs.natoms(), 5);

        for i in 0..5 {
            for j in 0..5 {
                let deriv = derivs.get_derivative(i, j);
                assert!((deriv[0] - 0.0).abs() < 1e-12);
                assert!((deriv[1] - 0.0).abs() < 1e-12);
                assert!((deriv[2] - 0.0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_surface_derivatives_dimensions() {
        let sas_derivs = SurfaceDerivatives::zeros(4);
        assert_eq!(sas_derivs.natoms(), 4);
        assert_eq!(sas_derivs.d_a_dr.shape()[0], 4);
        assert_eq!(sas_derivs.d_a_dr.shape()[1], 4);
        assert_eq!(sas_derivs.d_a_dr.shape()[2], 3);
    }

    #[test]
    fn test_obc_descreening_derivative_sign() {
        // Test that derivatives have correct signs
        let r_ij = 0.5;
        let r_i = 2.0;

        let (ds_dr, ds_d_r) = obc_descreening_derivative(r_ij, r_i);

        // ds/dr should be positive (function increases with distance)
        assert!(ds_dr > 0.0);

        // ds/dR should be negative (function decreases as radius increases)
        assert!(ds_d_r < 0.0);
    }

    #[test]
    fn test_obc_descreening_derivative_outside() {
        // Test derivative outside descreening region
        let r_ij = 3.0;
        let r_i = 2.0;

        let (ds_dr, ds_d_r) = obc_descreening_derivative(r_ij, r_i);

        // Derivatives should be zero outside the region
        assert!((ds_dr - 0.0).abs() < 1e-12);
        assert!((ds_d_r - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_obc_descreening_derivative_at_boundary() {
        // Test derivative at the boundary r_ij = R_i
        let r_ij = 2.0;
        let r_i = 2.0;

        let (ds_dr, ds_d_r) = obc_descreening_derivative(r_ij, r_i);

        // At the boundary, derivatives should be zero
        assert!((ds_dr - 0.0).abs() < 1e-12);
        assert!((ds_d_r - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_distance_vector_derivative() {
        let pos_i = [0.0, 0.0, 0.0];
        let pos_j = [1.0, 2.0, 2.0];
        let r_ij = 3.0;

        let deriv = distance_vector_derivative(&pos_i, &pos_j, r_ij);

        // dr/dx_j = (x_j - x_i) / r_ij = 1/3
        assert!((deriv[0] - 1.0 / 3.0).abs() < 1e-12);
        // dr/dy_j = (y_j - y_i) / r_ij = 2/3
        assert!((deriv[1] - 2.0 / 3.0).abs() < 1e-12);
        // dr/dz_j = (z_j - z_i) / r_ij = 2/3
        assert!((deriv[2] - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_distance_vector_derivative_zero_distance() {
        let pos_i = [0.0, 0.0, 0.0];
        let pos_j = [0.0, 0.0, 0.0];
        let r_ij = 0.0;

        let deriv = distance_vector_derivative(&pos_i, &pos_j, r_ij);

        // Should return zeros for zero distance
        assert!((deriv[0] - 0.0).abs() < 1e-12);
        assert!((deriv[1] - 0.0).abs() < 1e-12);
        assert!((deriv[2] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_obc_descreening_value() {
        // Test that descreening function is monotonic
        let r_i = 2.0;

        let s1 = obc_descreening_value(0.5, r_i);
        let s2 = obc_descreening_value(1.0, r_i);
        let s3 = obc_descreening_value(1.5, r_i);

        // Should increase with distance
        assert!(s1 < s2 && s2 < s3);

        // Should be bounded between 0 and 1
        assert!(s1 > 0.0 && s1 < 1.0);
        assert!(s2 > 0.0 && s2 < 1.0);
        assert!(s3 > 0.0 && s3 < 1.0);
    }

    #[test]
    fn test_obc_descreening_at_boundary() {
        let r_i = 2.0;

        let s_inside = obc_descreening_value(1.9, r_i);
        let s_at = obc_descreening_value(2.0, r_i);
        let s_outside = obc_descreening_value(2.1, r_i);

        // At and beyond boundary, should be 1.0
        assert!((s_at - 1.0).abs() < 1e-12);
        assert!((s_outside - 1.0).abs() < 1e-12);
        // Just inside should be < 1
        assert!(s_inside < 1.0);
    }

    #[test]
    fn test_surface_area_derivatives() {
        // Create a simple structure
        let structure = create_test_structure(2);
        let born_radii = Array1::from_vec(vec![1.0, 2.0]);

        let result = calculate_sasa_derivatives(&structure, &born_radii);

        assert!(result.is_ok());

        let sas_derivs = result.unwrap();
        assert_eq!(sas_derivs.natoms(), 2);
        assert_eq!(sas_derivs.d_a_dr.shape()[0], 2);
        assert_eq!(sas_derivs.d_a_dr.shape()[1], 2);
        assert_eq!(sas_derivs.d_a_dr.shape()[2], 3);
    }

    #[test]
    fn test_surface_area_derivatives_with_parameters() {
        let structure = create_test_structure(2);
        let born_radii = Array1::from_vec(vec![1.0, 2.0]);
        let params = BornParameters::default();

        let result = calculate_sasa_derivatives_with_parameters(&structure, &born_radii, &params);

        assert!(result.is_ok());
        let sas_derivs = result.unwrap();
        assert_eq!(sas_derivs.natoms(), 2);
    }

    #[test]
    fn test_born_derivatives_water_molecule() {
        // Create a H2O-like structure
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];

        let structure = Structure {
            natoms: 3,
            elements,
            positions,
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let params = BornParameters::default();
        let derivs = calculate_born_radii_derivatives(&structure, &params).unwrap();

        // Check that derivatives were computed
        assert_eq!(derivs.natoms(), 3);

        // Check that derivative of R_0 w.r.t. H1 position is non-zero
        let deriv = derivs.get_derivative(0, 1);
        assert!(deriv[0].abs() > 0.0 || deriv[1].abs() > 0.0 || deriv[2].abs() > 0.0);
    }

    #[test]
    fn test_born_derivatives_single_atom() {
        // Single atom should have zero derivatives (no neighbors)
        let elements = vec![Element::Oxygen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0)];

        let structure = Structure {
            natoms: 1,
            elements,
            positions,
            lattice: None,
            periodic: PeriodicBoundary::None,
            charges: None,
            total_charge: 0.0,
            num_unpaired: 0,
        };

        let params = BornParameters::default();
        let derivs = calculate_born_radii_derivatives(&structure, &params).unwrap();

        // All derivatives should be zero for single atom
        let deriv = derivs.get_derivative(0, 0);
        assert!((deriv[0] - 0.0).abs() < 1e-12);
        assert!((deriv[1] - 0.0).abs() < 1e-12);
        assert!((deriv[2] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_born_derivatives_without_obc() {
        let structure = create_test_structure(3);
        let params = BornParameters {
            obc: [0.0, 0.0, 0.0],
            ..BornParameters::default()
        };

        let result = calculate_born_radii_derivatives(&structure, &params);

        // Should still compute derivatives (just simpler)
        assert!(result.is_ok());
        let derivs = result.unwrap();
        assert_eq!(derivs.natoms(), 3);
    }

    #[test]
    fn test_surface_derivatives_mismatch() {
        // Create structure with 2 atoms
        let structure = create_test_structure(2);
        // But provide 3 Born radii
        let born_radii = Array1::from_vec(vec![1.0, 2.0, 3.0]);

        let result = calculate_sasa_derivatives(&structure, &born_radii);
        assert!(result.is_err());
    }
}
