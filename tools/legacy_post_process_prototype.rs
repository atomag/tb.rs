//! Archived post-SCF analysis prototype.
//!
//! This file is intentionally outside all crate source trees and is not compiled.
//! Active population and molecular-moment implementations live under
//! `crates/tb/src/wavefunction` and `crates/tb/src/post_processing`.

use ndarray::prelude::*;

/// Population analysis results
#[derive(Debug, Clone)]
pub struct PopulationAnalysis {
    /// Atomic charges
    pub charges: Vec<f64>,
    /// Orbital populations
    pub orbital_populations: Vec<Vec<f64>>,
}

impl PopulationAnalysis {
    /// Create new population analysis results
    pub fn new(natoms: usize, norbitals: usize) -> Self {
        Self {
            charges: vec![0.0; natoms],
            orbital_populations: vec![vec![0.0; norbitals]; natoms],
        }
    }
}

impl Default for PopulationAnalysis {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

/// Dipole moment components
#[derive(Debug, Clone, Copy)]
pub struct DipoleMoment {
    /// x-component
    pub x: f64,
    /// y-component
    pub y: f64,
    /// z-component
    pub z: f64,
}

impl DipoleMoment {
    /// Create new dipole moment
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// Calculate magnitude of dipole moment
    pub fn magnitude(&self) -> f64 {
        (self.x.powi(2) + self.y.powi(2) + self.z.powi(2)).sqrt()
    }
}

impl Default for DipoleMoment {
    fn default() -> Self {
        Self::new(0.0, 0.0, 0.0)
    }
}

/// Post-SCF analysis results
#[derive(Debug, Clone)]
pub struct PostScfResults {
    /// Population analysis
    pub population: PopulationAnalysis,
    /// Dipole moment
    pub dipole: DipoleMoment,
}

impl Default for PostScfResults {
    fn default() -> Self {
        Self {
            population: PopulationAnalysis::default(),
            dipole: DipoleMoment::default(),
        }
    }
}

/// Calculate dipole moment from charges and coordinates
pub fn calculate_dipole_moment(charges: &[f64], coordinates: &ArrayView2<f64>) -> DipoleMoment {
    let mut dipole = DipoleMoment::default();

    for (i, &charge) in charges.iter().enumerate() {
        // Use the chemistry sign convention for molecular dipoles.
        dipole.x -= charge * coordinates[(i, 0)];
        dipole.y -= charge * coordinates[(i, 1)];
        dipole.z -= charge * coordinates[(i, 2)];
    }

    dipole
}

/// Perform Mulliken population analysis
pub fn mulliken_analysis(
    density_matrix: &ArrayView2<f64>,
    overlap_matrix: &ArrayView2<f64>,
) -> PopulationAnalysis {
    let dim = density_matrix.shape()[0];
    let mut pop = PopulationAnalysis::new(dim, dim);

    for i in 0..dim {
        for j in 0..dim {
            if let Some(pop_ij) = overlap_matrix
                .get((i, j))
                .and_then(|&s| density_matrix.get((i, j)).map(|&p| s * p))
            {
                pop.orbital_populations[i][j] = pop_ij;
                pop.charges[i] += pop_ij;
            }
        }
    }

    pop
}

/// Perform Lowdin population analysis
pub fn lowdin_analysis(
    density_matrix: &ArrayView2<f64>,
    overlap_matrix: &ArrayView2<f64>,
) -> PopulationAnalysis {
    let sqrt_s = calculate_overlap_sqrt(overlap_matrix);
    let density = sqrt_s.dot(density_matrix).dot(&sqrt_s);

    let dim = density.shape()[0];
    let mut pop = PopulationAnalysis::new(dim, dim);

    for i in 0..dim {
        for j in 0..dim {
            pop.orbital_populations[i][j] = density[(i, j)];
            pop.charges[i] += density[(i, j)];
        }
    }

    pop
}

impl PostScfResults {
    /// Perform full post-SCF analysis
    pub fn analyze(
        density_matrix: &ArrayView2<f64>,
        overlap_matrix: &ArrayView2<f64>,
        coordinates: &ArrayView2<f64>,
    ) -> Self {
        let population = mulliken_analysis(density_matrix, overlap_matrix);
        let dipole = calculate_dipole_moment(&population.charges, coordinates);

        Self { population, dipole }
    }
}

impl PostScfResults {
    /// Print analysis results
    pub fn print(&self) {
        println!("=================================");
        println!("         POST-SCF ANALYSIS       ");
        println!("=================================");
        println!();
        println!("Atomic Charges:");
        for (i, &charge) in self.population.charges.iter().enumerate() {
            println!("Atom {}: {:.6} e", i + 1, charge);
        }
        println!();
        println!("Dipole Moment:");
        println!("x: {:.6} Debye", self.dipole.x);
        println!("y: {:.6} Debye", self.dipole.y);
        println!("z: {:.6} Debye", self.dipole.z);
        println!("Total: {:.6} Debye", self.dipole.magnitude());
    }
}

/// Calculate overlap matrix square root for Lowdin analysis
fn calculate_overlap_sqrt(overlap: &ArrayView2<f64>) -> Array2<f64> {
    let n = overlap.shape()[0];
    let mut sqrt_s = Array2::eye(n);

    for i in 0..n {
        for j in 0..n {
            if i == j {
                sqrt_s[(i, j)] = overlap[(i, j)].sqrt();
            } else {
                sqrt_s[(i, j)] =
                    overlap[(i, j)] / (overlap[(i, i)].sqrt() * overlap[(j, j)].sqrt());
            }
        }
    }

    sqrt_s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dipole_moment() {
        let charges = vec![1.0, -1.0];
        let coordinates = arr2(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);

        let dipole = calculate_dipole_moment(&charges, &coordinates.view());

        assert!((dipole.x - 1.0).abs() < 1e-12);
        assert!((dipole.y).abs() < 1e-12);
        assert!((dipole.z).abs() < 1e-12);
        assert!((dipole.magnitude() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_mulliken_analysis() {
        let density = arr2(&[[2.0, 0.1], [0.1, 1.0]]);
        let overlap = arr2(&[[1.0, 0.2], [0.2, 1.0]]);

        let pop = mulliken_analysis(&density.view(), &overlap.view());

        assert!((pop.charges[0] - (2.0 * 1.0 + 0.1 * 0.2)).abs() < 1e-12);
        assert!((pop.charges[1] - (0.1 * 0.2 + 1.0 * 1.0)).abs() < 1e-12);
    }

    #[test]
    fn test_lowdin_analysis() {
        let density = arr2(&[[2.0, 0.1], [0.1, 1.0]]);
        let overlap = arr2(&[[1.0, 0.2], [0.2, 1.0]]);

        let pop = lowdin_analysis(&density.view(), &overlap.view());

        assert!(!pop.charges.is_empty());
        assert!(!pop.orbital_populations.is_empty());
    }

    #[test]
    fn test_post_scf_results() {
        let density = arr2(&[[2.0, 0.1], [0.1, 1.0]]);
        let overlap = arr2(&[[1.0, 0.2], [0.2, 1.0]]);
        let coordinates = arr2(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);

        let results =
            PostScfResults::analyze(&density.view(), &overlap.view(), &coordinates.view());

        assert!(!results.population.charges.is_empty());
        assert!((results.dipole.x).abs() > 1e-12);
    }
}
