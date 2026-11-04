use tb_core::ncoord::NCoordType;
use mctc::data::covalent_radius_full;
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use mctc::lattice::get_lattice_points_cutoff;
use ndarray::{Array2, Array3};

const KA: Real = 10.0;
const KB: Real = 20.0;
const R_SHIFT: Real = 2.0;

#[inline]
fn gfn_count(k: Real, r: Real, r0: Real) -> Real {
    1.0 / (1.0 + (-k * (r0 / r - 1.0)).exp())
}

#[inline]
fn gfn_dcount(k: Real, r: Real, r0: Real) -> Real {
    let expterm = (-k * (r0 / r - 1.0)).exp();
    (-k * r0 * expterm) / (r * r * (expterm + 1.0).powi(2))
}

#[inline]
fn gfn_double_count(r: Real, rc: Real) -> Real {
    gfn_count(KA, r, rc) * gfn_count(KB, r, rc + R_SHIFT)
}

#[inline]
fn gfn_double_count_derivative(r: Real, rc: Real) -> Real {
    gfn_dcount(KA, r, rc) * gfn_count(KB, r, rc + R_SHIFT)
        + gfn_count(KA, r, rc) * gfn_dcount(KB, r, rc + R_SHIFT)
}

/// GFN2 coordination number evaluator
#[derive(Debug, Clone)]
pub struct Gfn2NCoord {
    rcov: Vec<Real>,
    cutoff: Real,
}

impl Gfn2NCoord {
    /// Create a new GFN2 coordination number evaluator
    pub fn new(structure: &Structure) -> Self {
        // tblite uses covalent_rad_d3 = (4/3) * covalent_rad_2009.
        // For tblite parity use the full table (metals reduced by 10%).
        let d3_scale = 4.0 / 3.0;
        let mut rcov = Vec::with_capacity(structure.natoms);
        for e in &structure.elements {
            rcov.push(d3_scale * covalent_radius_full(e.atomic_number() as usize));
        }

        Self { rcov, cutoff: 25.0 }
    }

    /// Get coordination numbers plus position and strain derivatives in tblite layout.
    ///
    /// Returns:
    /// - `cn[nat]`
    /// - `dcndr[3, nat, nat]`
    /// - `dcndL[3, 3, nat]`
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
                    let countf = gfn_double_count(r, rc);
                    let dcn_dr = gfn_double_count_derivative(r, rc);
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
        #[cfg(feature = "runtime-diagnostics")]
        if tb_core::diagnostics::var("TB_DEBUG_CNSE").is_ok() {
            tb_core::diagnostics::emit(format_args!("DBG_CN_NTRANS {}", trans.ncols()));
        }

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
                    let countf = gfn_double_count(r, rc);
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
                    let dcn_dr = gfn_double_count_derivative(r, rc);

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

    #[test]
    fn test_gfn2_cn_r_eq_rc() {
        // Test that CN is ~0.5 when r = rc
        let elements = vec![Element::Carbon, Element::Carbon];
        let d3_scale = 4.0 / 3.0;
        let rc = 2.0 * d3_scale * covalent_radius_full(Element::Carbon.atomic_number() as usize);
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

        // Qualitative sanity checks for the GFN double-exponential count:
        // oxygen is most coordinated and hydrogens are equivalent.
        assert!(cn[0] > cn[1]);
        assert!((cn[1] - cn[2]).abs() < 1.0e-6);
        assert!(cn[0] > 1.5);
        assert!(cn[1] > 0.5);
    }

    #[test]
    fn test_lattice_points_for_cutoff_preserves_column_vectors() {
        use mctc::io::{Lattice, PeriodicBoundary};
        use nalgebra::Matrix3;

        let structure = Structure::with_lattice(
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap(),
            Lattice::new(Matrix3::new(2.0, 0.5, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0)),
            PeriodicBoundary::Bulk,
        );

        let trans = lattice_points_for_cutoff(&structure, 2.2);
        let mut has_pos_a = false;
        let mut has_neg_a = false;
        let mut has_wrong_a = false;
        for itr in 0..trans.ncols() {
            let tx = trans[[0, itr]];
            let ty = trans[[1, itr]];
            let tz = trans[[2, itr]];
            has_pos_a |= (tx - 2.0).abs() < 1.0e-12 && ty.abs() < 1.0e-12 && tz.abs() < 1.0e-12;
            has_neg_a |= (tx + 2.0).abs() < 1.0e-12 && ty.abs() < 1.0e-12 && tz.abs() < 1.0e-12;
            has_wrong_a |=
                (tx - 2.0).abs() < 1.0e-12 && (ty - 0.5).abs() < 1.0e-12 && tz.abs() < 1.0e-12;
        }
        assert!(has_pos_a);
        assert!(has_neg_a);
        assert!(!has_wrong_a);
    }
}
