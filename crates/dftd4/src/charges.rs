//! EEQ charge model implementation
//!
//! Reference: Fortran implementation in dftd4/src/dftd4
//!
//! Calculates atomic charges based on Extended Electronegativity Equalization
//! for use in D4 dispersion correction

use ndarray::{Array1, Array2};
use ndarray_linalg::Solve;
use mctc::io::{Structure, Element};
use mctc::data::en::pauling_en;
use crate::param::elements::get_hardness;

/// EEQ charge model parameters
struct EeqParameters {
    /// Electronegativity (χ) in eV
    chi: f64,
    /// Chemical hardness (η) in eV
    eta: f64,
    /// Coordination number factor (γ)
    gamma: f64,
}

impl EeqParameters {
    fn new(atomic_number: usize) -> Self {
        let chi = pauling_en(atomic_number);
        let eta = get_hardness(atomic_number);
        let gamma = 0.0; // TODO: Find actual value from reference
        Self { chi, eta, gamma }
    }
}

/// Calculate atomic charges using EEQ model
pub fn eeq_charges(
    structure: &Structure,
    coordination_numbers: &[f64],
) -> Vec<f64> {
    let natoms = structure.natoms;
    let params: Vec<_> = structure
        .elements
        .iter()
        .map(|elem| EeqParameters::new(elem.atomic_number() as usize))
        .collect();

    let a = build_eeq_matrix(natoms, coordination_numbers, &params, structure);
    let b = build_eeq_rhs(natoms, structure, coordination_numbers, &params);

    // Solve linear system A * q = b
    let q = a.solve(&b).expect("Failed to solve EEQ linear system");

    // Convert to Vec<f64>
    q.to_vec()
}

/// Build EEQ matrix (hardness interactions)
pub fn build_eeq_matrix(
    natoms: usize,
    coordination_numbers: &[f64],
    params: &[EeqParameters],
    structure: &Structure,
) -> Array2<f64> {
    let mut a = Array2::zeros((natoms, natoms));

    let dist_matrix = structure.distance_matrix();

    for i in 0..natoms {
        for j in 0..natoms {
            if i == j {
                // Diagonal: η_i + γ * CN_i
                a[(i, j)] = params[i].eta + params[i].gamma * coordination_numbers[i];
            } else {
                // Off-diagonal: 1/R_ij (Coulomb-like)
                let r = dist_matrix[(i, j)];
                a[(i, j)] = 1.0 / r;
            }
        }
    }

    a
}

/// Build EEQ RHS vector (electronegativity differences)
fn build_eeq_rhs(
    natoms: usize,
    structure: &Structure,
    coordination_numbers: &[f64],
    params: &[EeqParameters],
) -> Array1<f64> {
    let mut b = Array1::zeros(natoms);

    let dist_matrix = structure.distance_matrix();

    for i in 0..natoms {
        let mut sum = 0.0;
        for j in 0..natoms {
            if i != j {
                let r = dist_matrix[(i, j)];
                sum += 1.0 / r;
            }
        }

        b[i] = -params[i].chi - sum;
    }

    b
}

/// Get EEQ parameters for element
pub fn get_eeq_parameters(atomic_number: usize) -> (f64, f64, f64) {
    let params = EeqParameters::new(atomic_number);
    (params.chi, params.eta, params.gamma)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Structure;
    use nalgebra::Point3;

    #[test]
    fn test_eeq_charges() {
        // Test on H2 molecule
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.74, 0.0, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let coordination_numbers = vec![1.0, 1.0];
        let charges = eeq_charges(&structure, &coordination_numbers);

        // Charges should sum to zero
        let sum = charges.iter().sum::<f64>();
        assert!(sum.abs() < 1e-8);
    }

    #[test]
    fn test_get_eeq_parameters() {
        let (chi, eta, gamma) = get_eeq_parameters(6); // Carbon
        assert!((chi - 2.55).abs() < 0.01);
        assert!((eta - 0.42195412).abs() < 0.01);
        assert!((gamma - 0.0).abs() < 0.01);
    }
}
