//! GFN1 coordination number evaluator.
//!
//! # ARCHIVED — UNMAINTAINED
//!
//! Part of the archived GFN1-xTB surface; see [`crate::xtb::gfn1`]. Only
//! GFN2-xTB and g-xTB are maintained in this project. Retained for reference;
//! not covered by the validation suite.

use super::r#type::NCoordType;
use crate::cutoff::get_lattice_points_cutoff;
use mctc::data::covalent_radius_full;
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use mctc::ncoord::exp;
use ndarray::{Array2, Array3};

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
        // tblite uses covalent_rad_d3 = (4/3) * covalent_rad_2009.
        // For tblite parity use the full table (metals reduced by 10%).
        let d3_scale = 4.0 / 3.0;
        let mut rcov = Vec::with_capacity(structure.natoms);
        for e in &structure.elements {
            rcov.push(d3_scale * covalent_radius_full(e.atomic_number() as usize));
        }

        Self {
            rcov,
            kcn: 12.0, // GFN1 uses k=12.0 according to user requirements
            cutoff: 25.0,
        }
    }

    /// Get coordination numbers plus position and strain derivatives in tblite layout.
    pub fn get_cn_with_derivatives(
        &self,
        structure: &Structure,
    ) -> (Vec<Real>, Array3<Real>, Array3<Real>) {
        let n = structure.natoms;
        let mut cn = vec![0.0; n];
        let mut dcndr = Array3::zeros((3, n, n));
        let mut dcnd_l = Array3::zeros((3, 3, n));
        if n == 0 {
            return (cn, dcndr, dcnd_l);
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
                    let countf = exp::cn_exp(r, rc, self.kcn);
                    let dcn_dr = exp::cn_exp_derivative(r, rc, self.kcn);
                    let countd = if r > 1.0e-10 {
                        [dcn_dr * dx / r, dcn_dr * dy / r, dcn_dr * dz / r]
                    } else {
                        [0.0; 3]
                    };

                    cn[i] += countf;
                    if i != j {
                        cn[j] += countf;
                    }

                    for cart in 0..3 {
                        dcndr[[cart, i, i]] += countd[cart];
                        dcndr[[cart, j, j]] -= countd[cart];
                        dcndr[[cart, i, j]] += countd[cart];
                        dcndr[[cart, j, i]] -= countd[cart];
                    }

                    let rij = [dx, dy, dz];
                    for row in 0..3 {
                        for col in 0..3 {
                            let sigma = countd[row] * rij[col];
                            dcnd_l[[row, col, i]] += sigma;
                            if i != j {
                                dcnd_l[[row, col, j]] += sigma;
                            }
                        }
                    }
                }
            }
        }

        (cn, dcndr, dcnd_l)
    }
}

impl NCoordType for Gfn1NCoord {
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
                    let countf = exp::cn_exp(r, rc, self.kcn);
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
                    let dcn_dr = exp::cn_exp_derivative(r, rc, self.kcn);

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
        let mut lattice = Array2::zeros((3, 3));
        for row in 0..3 {
            for col in 0..3 {
                lattice[[row, col]] = lat.vectors[(row, col)];
            }
        }
        lattice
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

    const BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;

    #[test]
    fn test_gfn1_cn_h2o() {
        // Create H2O molecule
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),                                            // O
            Point3::new(0.96 * BOHR_PER_ANGSTROM, 0.0, 0.0),                       // H1
            Point3::new(-0.48 * BOHR_PER_ANGSTROM, 0.83 * BOHR_PER_ANGSTROM, 0.0), // H2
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
