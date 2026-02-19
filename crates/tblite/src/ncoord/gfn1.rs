use super::r#type::NCoordType;
use mctc::io::Structure;
use mctc::data::covalent_radius;
use mctc::ncoord::exp;
use ndarray::Array3;
use mctc::env::Real;

/// GFN1 coordination number evaluator
#[derive(Debug, Clone)]
pub struct Gfn1NCoord {
    rcov: Vec<Real>,
    kcn: Real,
    cutoff: Real,
}

impl Gfn1NCoord {
    /// Create a new GFN1 coordination number evaluator
    pub fn new(structure: &Structure) -> Self {
        let mut rcov = Vec::with_capacity(structure.natoms);
        for e in &structure.elements {
            rcov.push(covalent_radius(e.atomic_number() as usize));
        }

        Self {
            rcov,
            kcn: 12.0, // GFN1 uses k=12.0 according to user requirements
            cutoff: 25.0,
        }
    }
}

impl NCoordType for Gfn1NCoord {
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
                    cn[i] += exp::cn_exp(r, rc, self.kcn);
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
                    let dcn_dr = exp::cn_exp_derivative(r, rc, self.kcn);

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
    fn test_gfn1_cn_h2o() {
        // Create H2O molecule
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),    // O
            Point3::new(0.96, 0.0, 0.0),   // H1
            Point3::new(-0.48, 0.83, 0.0), // H2
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let ncoord = Gfn1NCoord::new(&structure);
        let cn = ncoord.get_cn(&structure);

        // Oxygen coordination number should be ~2
        assert!((cn[0] - 2.0).abs() < 0.1);
        // Hydrogen coordination numbers should be ~1
        assert!((cn[1] - 1.0).abs() < 0.1);
        assert!((cn[2] - 1.0).abs() < 0.1);
    }
}
