use ndarray::Array3;
use tblite::structure::Structure;

pub trait NCoordType {
    /// Get coordination numbers for all atoms in the structure
    fn get_cn(&self, structure: &Structure) -> Vec<f64>;
    /// Get coordination number derivatives with respect to atomic positions
    fn get_cn_derivative(&self, structure: &Structure) -> Array3<f64>;
}
