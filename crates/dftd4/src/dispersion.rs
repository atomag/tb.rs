//! Main D4 dispersion energy calculation module
//!
//! Reference: dftd4/src/dftd4/disp.f90
//!
//! This module implements the high-level wrapper to obtain the dispersion energy
//! for a DFT-D4 calculation, including two-body (C6/C8) and three-body (ATM) terms.

use mctc::io::{Lattice, PeriodicBoundary, Structure};
use nalgebra::{Point3, Vector3};

use crate::charges::solve_eeq_charges;
use crate::damping::{bj_damping_factor, RationalDampingParameters};
use crate::model::{D4Model, DispersionModel};
use crate::ncoord::get_coordination_number_d4;

/// Dispersion energy components
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DispersionEnergy {
    /// Total dispersion energy (two-body + three-body)
    pub total: f64,
    /// Two-body dispersion energy (C6 + C8)
    pub two_body: f64,
    /// Three-body dispersion energy (ATM term)
    pub three_body: f64,
}

impl DispersionEnergy {
    /// Create a new DispersionEnergy with all components set to zero
    pub fn zero() -> Self {
        Self {
            total: 0.0,
            two_body: 0.0,
            three_body: 0.0,
        }
    }

    /// Get the total dispersion energy
    pub fn energy(&self) -> f64 {
        self.total
    }

    /// Get two-body contribution
    pub fn two_body_energy(&self) -> f64 {
        self.two_body
    }

    /// Get three-body contribution
    pub fn three_body_energy(&self) -> f64 {
        self.three_body
    }
}

/// Realspace cutoffs for D4 dispersion calculation
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RealspaceCutoff {
    /// Cutoff for coordination number calculation (Bohr)
    pub cn: f64,
    /// Cutoff for two-body dispersion (Bohr)
    pub disp2: f64,
    /// Cutoff for three-body dispersion (Bohr)
    pub disp3: f64,
}

impl Default for RealspaceCutoff {
    fn default() -> Self {
        Self {
            cn: 30.0,    // 30 Bohr for CN
            disp2: 60.0, // 60 Bohr for 2-body
            disp3: 15.0, // 15 Bohr for 3-body (ATM falls off faster)
        }
    }
}

impl RealspaceCutoff {
    /// Create new cutoffs with custom values
    pub fn new(cn: f64, disp2: f64, disp3: f64) -> Self {
        Self { cn, disp2, disp3 }
    }
}

/// Get lattice points for periodic systems
///
/// Returns a vector of translation vectors for periodic images within cutoff.
pub fn get_lattice_points(
    periodic: &PeriodicBoundary,
    lattice: &Option<Lattice>,
    cutoff: f64,
) -> Vec<Vector3<f64>> {
    let mut translations = vec![Vector3::new(0.0, 0.0, 0.0)]; // Always include self

    let Some(lat) = lattice else {
        return translations;
    };

    let a_len = lat.vectors.column(0).norm();
    let b_len = lat.vectors.column(1).norm();
    let c_len = lat.vectors.column(2).norm();

    let na = ((cutoff / a_len).ceil() as isize).max(0);
    let nb = ((cutoff / b_len).ceil() as isize).max(0);
    let nc = ((cutoff / c_len).ceil() as isize).max(0);

    let (ia_range, ib_range, ic_range) = match periodic {
        PeriodicBoundary::None => (0..=0, 0..=0, 0..=0),
        PeriodicBoundary::Chain => (-na..=na, 0..=0, 0..=0),
        PeriodicBoundary::Slab => (-na..=na, -nb..=nb, 0..=0),
        PeriodicBoundary::Bulk => (-na..=na, -nb..=nb, -nc..=nc),
    };

    for ia in ia_range.clone() {
        for ib in ib_range.clone() {
            for ic in ic_range.clone() {
                if ia == 0 && ib == 0 && ic == 0 {
                    continue;
                }

                let t = ia as f64 * lat.vectors.column(0)
                    + ib as f64 * lat.vectors.column(1)
                    + ic as f64 * lat.vectors.column(2);

                if t.norm() <= cutoff {
                    translations.push(Vector3::new(t[0], t[1], t[2]));
                }
            }
        }
    }

    translations
}

/// Main dispersion energy calculation function
///
/// Computes both two-body (C6/C8) and three-body (ATM) dispersion energies.
pub fn compute_dispersion_energy(
    structure: &Structure,
    model: &D4Model,
    params: &RationalDampingParameters,
    cutoff: &RealspaceCutoff,
) -> DispersionEnergy {
    let nat = structure.natoms;
    if nat < 2 {
        return DispersionEnergy::zero();
    }

    let cn = get_coordination_number_d4(structure, model, cutoff.cn);
    let charges = solve_eeq_charges(structure, &cn, structure.total_charge)
        .map(|q| q.charges)
        .expect("D4 EEQ solve failed for a non-empty structure");

    compute_dispersion_energy_with_cn_charges(structure, model, params, cutoff, &cn, &charges)
}

/// Dispersion energy from caller-provided atomic charges.
///
/// This is used by tblite parity paths that need explicit charge control
/// (e.g. non-selfconsistent D4 with `q=0`).
pub fn compute_dispersion_energy_with_charges(
    structure: &Structure,
    model: &D4Model,
    params: &RationalDampingParameters,
    cutoff: &RealspaceCutoff,
    charges: &[f64],
) -> DispersionEnergy {
    let nat = structure.natoms;
    assert_eq!(
        charges.len(),
        nat,
        "D4 dispersion needs one charge per atom"
    );
    if nat < 2 {
        return DispersionEnergy::zero();
    }

    let cn = get_coordination_number_d4(structure, model, cutoff.cn);
    compute_dispersion_energy_with_cn_charges(structure, model, params, cutoff, &cn, charges)
}

fn compute_dispersion_energy_with_cn_charges(
    structure: &Structure,
    model: &D4Model,
    params: &RationalDampingParameters,
    cutoff: &RealspaceCutoff,
    cn: &[f64],
    charges: &[f64],
) -> DispersionEnergy {
    let nat = structure.natoms;
    if nat < 2 {
        return DispersionEnergy::zero();
    }

    let c6_matrix = model.c6_coefficients(structure, cn, charges);
    let c8_matrix = crate::model::r#type::extrapolate_c8(model, structure, &c6_matrix);

    let two_body = compute_two_body_energy(structure, &c6_matrix, &c8_matrix, params, cutoff.disp2);

    let three_body = if params.s9 != 0.0 {
        compute_three_body_energy(structure, &c6_matrix, &c8_matrix, params, cutoff.disp3)
    } else {
        0.0
    };

    let total = two_body + three_body;

    DispersionEnergy {
        total,
        two_body,
        three_body,
    }
}

/// Compute two-body dispersion energy (C6 + C8 terms)
fn compute_two_body_energy(
    structure: &Structure,
    c6_matrix: &[Vec<f64>],
    c8_matrix: &[Vec<f64>],
    params: &RationalDampingParameters,
    cutoff: f64,
) -> f64 {
    let nat = structure.natoms;
    if nat < 2 {
        return 0.0;
    }

    let mut energy = 0.0;
    let translations = get_lattice_points(&structure.periodic, &structure.lattice, cutoff);

    for iat in 0..nat {
        for jat in (iat + 1)..nat {
            let pos_i = structure.positions[iat];
            let pos_j = structure.positions[jat];

            let c6 = c6_matrix[iat][jat];
            let c8 = c8_matrix[iat][jat];
            let r4r2_ij = get_r4r2_approx(c6, c8);
            let r0 = params.a1 * r4r2_ij + params.a2;

            for trans in &translations {
                let pos_j_trans =
                    Point3::new(pos_j.x + trans[0], pos_j.y + trans[1], pos_j.z + trans[2]);
                let r = distance(pos_i, pos_j_trans);

                if r > cutoff || r < 1e-12 {
                    continue;
                }

                let f6 = bj_damping_factor(r, r0, params.a1, params.a2, 6);
                let f8 = bj_damping_factor(r, r0, params.a1, params.a2, 8);

                let r6 = r.powi(6);
                let r8 = r.powi(8);

                energy += -params.s6 * c6 * f6 / r6;
                energy += -params.s8 * c8 * f8 / r8;
            }
        }
    }

    energy
}

/// Compute three-body dispersion energy (ATM term)
fn compute_three_body_energy(
    structure: &Structure,
    c6_matrix: &[Vec<f64>],
    c8_matrix: &[Vec<f64>],
    params: &RationalDampingParameters,
    cutoff: f64,
) -> f64 {
    let nat = structure.natoms;
    if nat < 3 {
        return 0.0;
    }

    let mut energy = 0.0;

    for iat in 0..nat {
        let pos_i = structure.positions[iat];
        for jat in (iat + 1)..nat {
            let pos_j = structure.positions[jat];
            for kat in (jat + 1)..nat {
                let pos_k = structure.positions[kat];

                let c6_ij = c6_matrix[iat][jat];
                let c6_jk = c6_matrix[jat][kat];
                let c6_ki = c6_matrix[kat][iat];
                let c8_ij = c8_matrix[iat][jat];
                let c8_jk = c8_matrix[jat][kat];
                let c8_ki = c8_matrix[kat][iat];

                if c6_ij <= 0.0 || c6_jk <= 0.0 || c6_ki <= 0.0 {
                    continue;
                }

                let rij = distance(pos_i, pos_j);
                let rjk = distance(pos_j, pos_k);
                let rki = distance(pos_k, pos_i);
                if rij > cutoff || rjk > cutoff || rki > cutoff {
                    continue;
                }

                let c9 = -(c6_ij * c6_jk * c6_ki).sqrt();
                let cos_a = (rij * rij + rki * rki - rjk * rjk) / (2.0 * rij * rki);
                let cos_b = (rij * rij + rjk * rjk - rki * rki) / (2.0 * rij * rjk);
                let cos_c = (rjk * rjk + rki * rki - rij * rij) / (2.0 * rjk * rki);
                let geom_factor = 1.0 + 3.0 * cos_a * cos_b * cos_c;

                let r0_ij = if c6_ij > 0.0 && c8_ij > 0.0 {
                    params.a1 * (c8_ij / (3.0 * c6_ij)).abs().sqrt() + params.a2
                } else {
                    params.a2
                };
                let r0_jk = if c6_jk > 0.0 && c8_jk > 0.0 {
                    params.a1 * (c8_jk / (3.0 * c6_jk)).abs().sqrt() + params.a2
                } else {
                    params.a2
                };
                let r0_ki = if c6_ki > 0.0 && c8_ki > 0.0 {
                    params.a1 * (c8_ki / (3.0 * c6_ki)).abs().sqrt() + params.a2
                } else {
                    params.a2
                };

                let r_prod = rij * rjk * rki;
                if r_prod <= 0.0 {
                    continue;
                }

                let r0 = (r0_ij + r0_jk + r0_ki) / 3.0;
                let r = (rij + rjk + rki) / 3.0;
                let damp = bj_damping_factor(r, r0, params.a1, params.a2, params.alp as u8);

                energy += params.s9 * c9 * geom_factor * damp / (r_prod * r_prod * r_prod);
            }
        }
    }
    energy
}

/// Get intermediate properties (CN, charges, C6, polarizabilities)
///
/// Useful for debugging and analysis.
pub fn get_properties(
    structure: &Structure,
    model: &D4Model,
    cutoff: &RealspaceCutoff,
) -> Properties {
    let cn = get_coordination_number_d4(structure, model, cutoff.cn);
    let charges = solve_eeq_charges(structure, &cn, structure.total_charge)
        .map(|q| q.charges)
        .expect("D4 EEQ solve failed while computing properties");
    let c6_coefficients = model.c6_coefficients(structure, &cn, &charges);
    let polarizabilities = model.polarizabilities(structure, &cn, &charges);

    Properties {
        coordination_numbers: cn,
        charges,
        c6_coefficients,
        polarizabilities,
    }
}

/// Properties struct for intermediate values
#[derive(Debug, Clone)]
pub struct Properties {
    /// Coordination numbers
    pub coordination_numbers: Vec<f64>,
    /// Partial charges
    pub charges: Vec<f64>,
    /// C6 coefficients (nat x nat matrix)
    pub c6_coefficients: Vec<Vec<f64>>,
    /// Static polarizabilities
    pub polarizabilities: Vec<f64>,
}

/// Get pairwise dispersion energies
///
/// Returns matrices of two-body and three-body energies per atom pair.
pub fn get_pairwise_dispersion(
    structure: &Structure,
    model: &D4Model,
    params: &RationalDampingParameters,
    cutoff: &RealspaceCutoff,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let nat = structure.natoms;
    if nat < 2 {
        return (Vec::new(), Vec::new());
    }

    let mut energy2 = vec![vec![0.0; nat]; nat];
    let mut energy3 = vec![vec![0.0; nat]; nat];

    let cn = get_coordination_number_d4(structure, model, cutoff.cn);
    let charges = solve_eeq_charges(structure, &cn, structure.total_charge)
        .map(|q| q.charges)
        .expect("D4 EEQ solve failed while computing pairwise dispersion");

    let c6_matrix = model.c6_coefficients(structure, &cn, &charges);
    let c8_matrix = crate::model::r#type::extrapolate_c8(model, structure, &c6_matrix);

    let translations = get_lattice_points(&structure.periodic, &structure.lattice, cutoff.disp2);

    for iat in 0..nat {
        for jat in (iat + 1)..nat {
            let c6 = c6_matrix[iat][jat];
            let c8 = c8_matrix[iat][jat];
            let r4r2_ij = get_r4r2_approx(c6, c8);
            let r0 = params.a1 * r4r2_ij + params.a2;

            let pos_i = structure.positions[iat];
            let pos_j = structure.positions[jat];

            for trans in &translations {
                let pos_j_trans =
                    Point3::new(pos_j.x + trans[0], pos_j.y + trans[1], pos_j.z + trans[2]);
                let r = distance(pos_i, pos_j_trans);
                if r > cutoff.disp2 || r < 1e-12 {
                    continue;
                }

                let f6 = bj_damping_factor(r, r0, params.a1, params.a2, 6);
                let f8 = bj_damping_factor(r, r0, params.a1, params.a2, 8);

                let e6 = -params.s6 * c6 * f6 / r.powi(6);
                let e8 = -params.s8 * c8 * f8 / r.powi(8);

                let e = e6 + e8;
                energy2[iat][jat] += e;
                energy2[jat][iat] += e;
            }
        }
    }

    if params.s9 != 0.0 {
        for iat in 0..nat {
            for jat in (iat + 1)..nat {
                for kat in (jat + 1)..nat {
                    let c6_ij = c6_matrix[iat][jat];
                    let c6_jk = c6_matrix[jat][kat];
                    let c6_ki = c6_matrix[kat][iat];
                    let c8_ij = c8_matrix[iat][jat];
                    let c8_jk = c8_matrix[jat][kat];
                    let c8_ki = c8_matrix[kat][iat];

                    if c6_ij <= 0.0 || c6_jk <= 0.0 || c6_ki <= 0.0 {
                        continue;
                    }

                    let rij = distance(structure.positions[iat], structure.positions[jat]);
                    let rjk = distance(structure.positions[jat], structure.positions[kat]);
                    let rki = distance(structure.positions[kat], structure.positions[iat]);
                    if rij > cutoff.disp3 || rjk > cutoff.disp3 || rki > cutoff.disp3 {
                        continue;
                    }

                    let r0_ij = if c6_ij > 0.0 && c8_ij > 0.0 {
                        params.a1 * (c8_ij / (3.0 * c6_ij)).abs().sqrt() + params.a2
                    } else {
                        params.a2
                    };
                    let r0_jk = if c6_jk > 0.0 && c8_jk > 0.0 {
                        params.a1 * (c8_jk / (3.0 * c6_jk)).abs().sqrt() + params.a2
                    } else {
                        params.a2
                    };
                    let r0_ki = if c6_ki > 0.0 && c8_ki > 0.0 {
                        params.a1 * (c8_ki / (3.0 * c6_ki)).abs().sqrt() + params.a2
                    } else {
                        params.a2
                    };

                    let cos_a = (rij * rij + rki * rki - rjk * rjk) / (2.0 * rij * rki);
                    let cos_b = (rij * rij + rjk * rjk - rki * rki) / (2.0 * rij * rjk);
                    let cos_c = (rjk * rjk + rki * rki - rij * rij) / (2.0 * rjk * rki);
                    let geom_factor = 1.0 + 3.0 * cos_a * cos_b * cos_c;

                    let r0 = (r0_ij + r0_jk + r0_ki) / 3.0;
                    let r = (rij + rjk + rki) / 3.0;
                    let c9 = -(c6_ij * c6_jk * c6_ki).abs().sqrt();
                    let damp = bj_damping_factor(r, r0, params.a1, params.a2, params.alp as u8);
                    let r_prod = rij * rjk * rki;
                    if r_prod <= 0.0 {
                        continue;
                    }

                    let e_atm = params.s9 * c9 * geom_factor * damp / (r_prod * r_prod * r_prod);

                    let share = e_atm / 3.0;
                    energy3[iat][jat] += share;
                    energy3[jat][iat] += share;
                    energy3[jat][kat] += share;
                    energy3[kat][jat] += share;
                    energy3[iat][kat] += share;
                    energy3[kat][iat] += share;
                }
            }
        }
    }

    (energy2, energy3)
}

/// Recover the pairwise D4 damping radius ratio from C6 and C8.
pub fn get_r4r2_approx(c6: f64, c8: f64) -> f64 {
    if c6.abs() < 1e-12 {
        1.0
    } else {
        (c8 / (3.0 * c6)).abs().sqrt().max(1.0e-8)
    }
}

/// Helper function to calculate distance between two points
pub fn distance(p1: Point3<f64>, p2: Point3<f64>) -> f64 {
    ((p1.x - p2.x).powi(2) + (p1.y - p2.y).powi(2) + (p1.z - p2.z).powi(2)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::D4QMod;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_dispersion_energy_zero() {
        let de = DispersionEnergy::zero();
        assert_eq!(de.total, 0.0);
        assert_eq!(de.two_body, 0.0);
        assert_eq!(de.three_body, 0.0);
        assert_eq!(de.energy(), 0.0);
    }

    #[test]
    fn test_realspace_cutoff_default() {
        let cutoff = RealspaceCutoff::default();
        assert_eq!(cutoff.cn, 30.0);
        assert_eq!(cutoff.disp2, 60.0);
        assert_eq!(cutoff.disp3, 15.0);
    }

    #[test]
    fn test_realspace_cutoff_new() {
        let cutoff = RealspaceCutoff::new(40.0, 80.0, 20.0);
        assert_eq!(cutoff.cn, 40.0);
        assert_eq!(cutoff.disp2, 80.0);
        assert_eq!(cutoff.disp3, 20.0);
    }

    #[test]
    fn test_distance() {
        let p1 = Point3::new(0.0, 0.0, 0.0);
        let p2 = Point3::new(1.0, 0.0, 0.0);
        assert!((distance(p1, p2) - 1.0).abs() < 1e-10);

        let p3 = Point3::new(1.0, 1.0, 1.0);
        let expected = (3.0_f64).sqrt();
        assert!((distance(p1, p3) - expected).abs() < 1e-10);
    }

    #[test]
    fn test_get_lattice_points_non_periodic() {
        let periodic = PeriodicBoundary::None;
        let lattice: Option<Lattice> = None;
        let translations = get_lattice_points(&periodic, &lattice, 60.0);
        assert_eq!(translations.len(), 1); // Only self
        assert_eq!(translations[0], Vector3::new(0.0, 0.0, 0.0));
    }

    #[test]
    fn test_h2_dispersion() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.74, 0.0, 0.0), // H-H bond length in Angstrom
        ];

        let structure = Structure::new(elements, positions).unwrap();
        let model = D4Model::new(&structure, D4QMod::Eeq);
        let params = RationalDampingParameters::GFN2_XTB;
        let cutoff = RealspaceCutoff::default();

        let energy = compute_dispersion_energy(&structure, &model, &params, &cutoff);

        assert!(energy.total < 0.0);
        assert!(energy.two_body < 0.0);
    }

    #[test]
    fn test_h2o_dispersion() {
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];

        let structure = Structure::new(elements, positions).unwrap();
        let model = D4Model::new(&structure, D4QMod::Eeq);
        let params = RationalDampingParameters::GFN2_XTB;
        let cutoff = RealspaceCutoff::default();

        let energy = compute_dispersion_energy(&structure, &model, &params, &cutoff);

        assert!(energy.total < 0.0);
    }

    #[test]
    fn test_s9_disables_three_body() {
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];

        let structure = Structure::new(elements, positions).unwrap();
        let model = D4Model::new(&structure, D4QMod::Eeq);

        let mut params = RationalDampingParameters::GFN2_XTB;
        params.s9 = 0.0;

        let cutoff = RealspaceCutoff::default();
        let energy = compute_dispersion_energy(&structure, &model, &params, &cutoff);

        assert_eq!(energy.three_body, 0.0);
    }

    #[test]
    fn test_total_equals_sum() {
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];

        let structure = Structure::new(elements, positions).unwrap();
        let model = D4Model::new(&structure, D4QMod::Eeq);
        let params = RationalDampingParameters::GFN2_XTB;
        let cutoff = RealspaceCutoff::default();

        let energy = compute_dispersion_energy(&structure, &model, &params, &cutoff);

        let expected_total = energy.two_body + energy.three_body;
        assert!((energy.total - expected_total).abs() < 1e-10);
    }
}
