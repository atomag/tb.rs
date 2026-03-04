use super::r#type::NCoordType;
use crate::cutoff::get_lattice_points_cutoff;
use mctc::data::covalent_radius;
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use mctc::ncoord::erf;
use ndarray::{Array2, Array3};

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
        if n == 0 {
            return cn;
        }

        let cutoff2 = self.cutoff * self.cutoff;
        let trans = lattice_points_for_cutoff(structure, self.cutoff);

        // Follow the Fortran ncoord loop structure:
        // i over atoms, j in [0, i], and all lattice translations.
        for i in 0..n {
            for j in 0..=i {
                let rc = self.rcov[i] + self.rcov[j];
                for itr in 0..trans.ncols() {
                    let dx =
                        structure.positions[i].x - (structure.positions[j].x + trans[[0, itr]]);
                    let dy =
                        structure.positions[i].y - (structure.positions[j].y + trans[[1, itr]]);
                    let dz =
                        structure.positions[i].z - (structure.positions[j].z + trans[[2, itr]]);
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 > cutoff2 || r2 < 1.0e-12 {
                        continue;
                    }
                    let r = r2.sqrt();
                    let countf = erf::cn_erf(r, rc, self.kcn);
                    cn[i] += countf;
                    if i != j {
                        cn[j] += countf;
                    }
                }
            }
        }

        cn
    }

    /// Get coordination number derivatives with respect to atomic positions
    fn get_cn_derivative(&self, structure: &Structure) -> Array3<Real> {
        let n = structure.natoms;
        let mut dcn = Array3::zeros((n, n, 3));
        if n == 0 {
            return dcn;
        }

        let cutoff2 = self.cutoff * self.cutoff;
        let trans = lattice_points_for_cutoff(structure, self.cutoff);

        for i in 0..n {
            for j in 0..=i {
                let rc = self.rcov[i] + self.rcov[j];
                for itr in 0..trans.ncols() {
                    let dx =
                        structure.positions[i].x - (structure.positions[j].x + trans[[0, itr]]);
                    let dy =
                        structure.positions[i].y - (structure.positions[j].y + trans[[1, itr]]);
                    let dz =
                        structure.positions[i].z - (structure.positions[j].z + trans[[2, itr]]);
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 > cutoff2 || r2 < 1.0e-12 {
                        continue;
                    }
                    let r = r2.sqrt();
                    let dcn_dr = erf::cn_erf_derivative(r, rc, self.kcn);

                    if r > 1e-10 {
                        let gx = dcn_dr * dx / r;
                        let gy = dcn_dr * dy / r;
                        let gz = dcn_dr * dz / r;
                        dcn[[i, j, 0]] += gx;
                        dcn[[i, j, 1]] += gy;
                        dcn[[i, j, 2]] += gz;
                        if i != j {
                            dcn[[j, i, 0]] -= gx;
                            dcn[[j, i, 1]] -= gy;
                            dcn[[j, i, 2]] -= gz;
                        }
                    }
                }
            }
        }

        dcn
    }
}

fn periodic_flags(periodic: PeriodicBoundary) -> [bool; 3] {
    match periodic {
        PeriodicBoundary::None => [false, false, false],
        PeriodicBoundary::Chain => [true, false, false],
        PeriodicBoundary::Slab => [true, true, false],
        PeriodicBoundary::Bulk => [true, true, true],
    }
}

fn lattice_points_for_cutoff(structure: &Structure, cutoff: Real) -> Array2<Real> {
    let periodic = periodic_flags(structure.periodic);
    let lattice = if let Some(lat) = structure.lattice.as_ref() {
        Array2::from_shape_vec(
            (3, 3),
            vec![
                lat.vectors[(0, 0)],
                lat.vectors[(0, 1)],
                lat.vectors[(0, 2)],
                lat.vectors[(1, 0)],
                lat.vectors[(1, 1)],
                lat.vectors[(1, 2)],
                lat.vectors[(2, 0)],
                lat.vectors[(2, 1)],
                lat.vectors[(2, 2)],
            ],
        )
        .unwrap_or_else(|_| Array2::zeros((3, 3)))
    } else {
        Array2::zeros((3, 3))
    };

    get_lattice_points_cutoff(&periodic, lattice.view(), cutoff).unwrap_or_else(|_| {
        let mut trans = Array2::zeros((3, 1));
        trans[[0, 0]] = 0.0;
        trans[[1, 0]] = 0.0;
        trans[[2, 0]] = 0.0;
        trans
    })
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
