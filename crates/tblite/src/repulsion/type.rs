use mctc_structure::Structure;
use ndarray::{Array1, Array2};
use mctc_io::element::Element;

/// Trait for repulsion energy calculations
pub trait RepulsionType {
    /// Compute repulsion energy
    fn get_energy(&self, structure: &Structure) -> f64;

    /// Compute repulsion energy and gradient
    fn get_engrad(&self, structure: &Structure) -> (f64, Array2<f64>);

    /// Get potential contribution for SCF
    fn get_potential(&self, structure: &Structure) -> Array1<f64>;
}
