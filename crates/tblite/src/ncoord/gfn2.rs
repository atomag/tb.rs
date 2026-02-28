use super::r#type::NCoordType;
use mctc::data::covalent_radius;
use mctc::env::Real;
use mctc::io::Structure;
use mctc::ncoord::erf;
use ndarray::Array3;

/// GFN2 coordination number evaluator
#[derive(Debug, Clone)]
pub struct Gfn2NCoord {
    rcov: Vec<Real>,
    kcn: Real,
    cutoff: Real,
}

impl Gfn2NCoord {
    /// Create a new GFN2 coordination number evaluator
    pub fn new(structure: &Structure) -> Self {
        let mut rcov = Vec::with_capacity(structure.natoms);
        for e in &structure.elements {
            rcov.push(covalent_radius(e.atomic_number() as usize));
        }

        Self {
            rcov,
            kcn: 3.15, // GFN2 uses k=3.15
            cutoff: 25.0,
        }
    }
}

impl NCoordType for Gfn2NCoord {
    /// Get coordination numbers for all atoms in the structure
    fn get_cn(&self, structure: &Structure) -> Vec<Real> {
        let n = structure.natoms;
        let mut cn = vec![0.0; n];
        let distances = structure.distance_matrix();

        for i in 0..n {
            for j in 0..n {
                if i != j {
                    let r = distances[[i, j]];
                    let rc = self.rcov[i] + self.rcov[j];
                    cn[i] += erf::cn_erf(r, rc, self.kcn);
                }
            }
        }

        cn
    }

    /// Get coordination number derivatives with respect to atomic positions
    fn get_cn_derivative(&self, structure: &Structure) -> Array3<Real> {
        let n = structure.natoms;
        let mut dcn = Array3::zeros((n, n, 3));
        let distances = structure.distance_matrix();

        for i in 0..n {
            for j in 0..n {
                if i != j {
                    let r = distances[[i, j]];
                    let rc = self.rcov[i] + self.rcov[j];
                    let dcn_dr = erf::cn_erf_derivative(r, rc, self.kcn);

                    // Calculate distance vector derivative
                    let dx = structure.positions[i].x - structure.positions[j].x;
                    let dy = structure.positions[i].y - structure.positions[j].y;
                    let dz = structure.positions[i].z - structure.positions[j].z;

                    if r > 1e-10 {
                        dcn[[i, j, 0]] = dcn_dr * dx / r;
                        dcn[[i, j, 1]] = dcn_dr * dy / r;
                        dcn[[i, j, 2]] = dcn_dr * dz / r;
                    }
                }
            }
        }

        dcn
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_gfn2_cn_r_eq_rc() {
        // Test that CN is ~0.5 when r = rc
        let elements = vec![Element::Carbon, Element::Carbon];
        let rc = 2.0 * covalent_radius(Element::Carbon.atomic_number() as usize);
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(rc, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let ncoord = Gfn2NCoord::new(&structure);
        let cn = ncoord.get_cn(&structure);

        assert!((cn[0] - 0.5).abs() < 0.1);
        assert!((cn[1] - 0.5).abs() < 0.1);
    }

    #[test]
    fn test_gfn2_cn_h2o() {
        // Create H2O molecule
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),    // O
            Point3::new(0.96, 0.0, 0.0),   // H1
            Point3::new(-0.48, 0.83, 0.0), // H2
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let ncoord = Gfn2NCoord::new(&structure);
        let cn = ncoord.get_cn(&structure);

        // Oxygen coordination number should be ~2
        assert!((cn[0] - 2.0).abs() < 0.1);
        // Hydrogen coordination numbers should be ~1
        assert!((cn[1] - 1.0).abs() < 0.1);
        assert!((cn[2] - 1.0).abs() < 0.1);
    }
}
