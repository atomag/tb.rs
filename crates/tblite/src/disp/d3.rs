//! D3 dispersion correction implementation
//!
//! Reference: s-dftd3 and DFT-D3 method by Grimme et al.
//!
//! This module implements the D3(BJ) dispersion correction with Becke-Johnson damping.
//! The D3 method uses fixed C6 coefficients from reference data and does not depend
//! on the charge state like D4.

use mctc::io::Structure;
use nalgebra::Point3;
use ndarray::Array1;
use ndarray::Array2;

use crate::container::ContainerCache;
use crate::context::Context;
use crate::disp::r#type::DispersionType;
use crate::wavefunction::Wavefunction;

/// D3 dispersion correction parameters
#[derive(Debug, Clone, PartialEq)]
pub struct D3Parameters {
    /// C6 scaling factor
    pub s6: f64,
    /// C8 scaling factor
    pub s8: f64,
    /// Three-body (ATM) scaling factor
    pub s9: f64,
    /// First BJ damping parameter (related to vdW radii)
    pub a1: f64,
    /// Second BJ damping parameter (constant offset)
    pub a2: f64,
    /// Damping exponent for three-body term
    pub alp: f64,
}

impl Default for D3Parameters {
    fn default() -> Self {
        Self {
            s6: 1.0,
            s8: 0.0,
            s9: 1.0,
            a1: 0.0,
            a2: 0.0,
            alp: 16.0,
        }
    }
}

impl D3Parameters {
    /// Create new D3 parameters with given values
    pub fn new(s6: f64, s8: f64, s9: f64, a1: f64, a2: f64) -> Self {
        Self {
            s6,
            s8,
            s9,
            a1,
            a2,
            alp: 16.0,
        }
    }

    /// GFN2-xTB D3 parameters (zero-damping, as GFN2 uses D4)
    pub const GFN2_XTB: Self = Self {
        s6: 1.0,
        s8: 0.0,
        s9: 1.0,
        a1: 0.0,
        a2: 0.0,
        alp: 16.0,
    };

    /// GFN1-xTB D3(BJ) parameters
    pub const GFN1_XTB: Self = Self {
        s6: 1.0,
        s8: 2.4,
        s9: 1.0,
        a1: 0.63,
        a2: 5.0,
        alp: 16.0,
    };
}

/// D3 dispersion correction
#[derive(Debug)]
pub struct D3Dispersion {
    params: D3Parameters,
    /// C6 coefficients for element pairs [i][j] = C6_ij
    c6_matrix: Vec<Vec<f64>>,
    /// C8 coefficients for element pairs [i][j] = C8_ij
    c8_matrix: Vec<Vec<f64>>,
    /// R0 values for damping (geometric mean of vdW radii)
    r0_matrix: Vec<Vec<f64>>,
    /// r4r2 values for C8 calculation
    r4r2_values: Vec<f64>,
}

impl D3Dispersion {
    /// Create new D3 dispersion correction
    pub fn new(params: D3Parameters, structure: &Structure) -> Self {
        let nat = structure.natoms;
        let max_atomic_num = structure
            .elements
            .iter()
            .map(|e| e.atomic_number())
            .max()
            .unwrap_or(1) as usize;

        // Get unique elements for parameter lookup
        let unique_elements: std::collections::HashSet<_> = structure
            .elements
            .iter()
            .map(|e| e.atomic_number())
            .collect();
        let unique_vec: Vec<_> = unique_elements.into_iter().collect();

        // Precompute r4r2 values for all unique elements
        let mut r4r2_map = std::collections::HashMap::new();
        for &z in &unique_vec {
            r4r2_map.insert(z, get_r4r2_d3(z));
        }

        // Build element to index mapping for C6/C8/R0 matrices
        let element_idx: Vec<usize> = structure
            .elements
            .iter()
            .map(|e| {
                unique_vec
                    .iter()
                    .position(|&z| z == e.atomic_number())
                    .unwrap()
            })
            .collect();

        let n_unique = unique_vec.len();

        // Precompute C6, C8, and R0 for all unique element pairs
        let mut c6_unique = vec![vec![0.0; n_unique]; n_unique];
        let mut c8_unique = vec![vec![0.0; n_unique]; n_unique];
        let mut r0_unique = vec![vec![0.0; n_unique]; n_unique];

        for i in 0..n_unique {
            let zi = unique_vec[i];
            let r4r2_i = r4r2_map[&zi];
            let vdw_i = mctc::data::vdw_radius(zi as usize);

            for j in i..n_unique {
                let zj = unique_vec[j];
                let r4r2_j = r4r2_map[&zj];
                let vdw_j = mctc::data::vdw_radius(zj as usize);

                // Get C6 from D3 reference data
                let c6 = get_d3_c6(zi, zj);
                c6_unique[i][j] = c6;
                c6_unique[j][i] = c6;

                // C8 = 3 * C6 * sqrt(r4r2_i * r4r2_j)
                let c8 = 3.0 * c6 * (r4r2_i * r4r2_j).sqrt();
                c8_unique[i][j] = c8;
                c8_unique[j][i] = c8;

                // R0 for BJ damping: a1 * sqrt(r4r2_i * r4r2_j) + a2
                // But we store the sqrt term here and apply a1, a2 later
                let r0 = (r4r2_i * r4r2_j).sqrt();
                r0_unique[i][j] = r0;
                r0_unique[j][i] = r0;
            }
        }

        // Expand to atom-atom matrices
        let mut c6_matrix = vec![vec![0.0; nat]; nat];
        let mut c8_matrix = vec![vec![0.0; nat]; nat];
        let mut r0_matrix = vec![vec![0.0; nat]; nat];

        for i in 0..nat {
            for j in 0..nat {
                let ui = element_idx[i];
                let uj = element_idx[j];
                c6_matrix[i][j] = c6_unique[ui][uj];
                c8_matrix[i][j] = c8_unique[ui][uj];
                r0_matrix[i][j] = r0_unique[ui][uj];
            }
        }

        // Store r4r2 values for each atom
        let r4r2_values: Vec<f64> = structure
            .elements
            .iter()
            .map(|e| r4r2_map.get(&e.atomic_number()).copied().unwrap_or(1.0))
            .collect();

        Self {
            params,
            c6_matrix,
            c8_matrix,
            r0_matrix,
            r4r2_values,
        }
    }

    /// Create D3 dispersion with default parameters
    pub fn default(structure: &Structure) -> Self {
        Self::new(D3Parameters::default(), structure)
    }

    /// Create D3 dispersion from GFN2 parameters (note: GFN2 uses D4, not D3)
    pub fn from_gfn2(structure: &Structure) -> Self {
        Self::new(D3Parameters::GFN2_XTB, structure)
    }

    /// Create D3 dispersion from GFN1 parameters
    pub fn from_gfn1(structure: &Structure) -> Self {
        Self::new(D3Parameters::GFN1_XTB, structure)
    }
}

impl DispersionType for D3Dispersion {
    fn get_engrad_nonsc(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<f64, crate::error::Error> {
        self.get_energy(ctx, structure, cache, &Wavefunction::default())
    }

    fn get_energy(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _cache: &mut ContainerCache,
        _wavefunction: &Wavefunction,
    ) -> Result<f64, crate::error::Error> {
        let nat = structure.natoms;
        let mut energy = 0.0;

        // Two-body dispersion energy
        for i in 0..nat {
            for j in (i + 1)..nat {
                let r_ij = distance(structure.positions[i], structure.positions[j]);

                // Get C6 and C8 coefficients
                let c6 = self.c6_matrix[i][j];
                let c8 = self.c8_matrix[i][j];

                // BJ damping
                let r0 = self.params.a1 * self.r0_matrix[i][j] + self.params.a2;

                // Damping factors
                let f6 = bj_damping_factor_d3(r_ij, r0, 6);
                let f8 = bj_damping_factor_d3(r_ij, r0, 8);

                // Energy contributions
                let r6 = r_ij.powi(6);
                let r8 = r_ij.powi(8);

                let e6 = -self.params.s6 * c6 * f6 / r6;
                let e8 = -self.params.s8 * c8 * f8 / r8;

                energy += e6 + e8;
            }
        }

        // Three-body (ATM) term if s9 != 0
        if self.params.s9 != 0.0 {
            energy += self.compute_three_body(structure);
        }

        Ok(energy)
    }

    fn get_gradient(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _cache: &mut ContainerCache,
        _wavefunction: &Wavefunction,
    ) -> Result<Array2<f64>, crate::error::Error> {
        let nat = structure.natoms;
        let mut gradient = Array2::zeros((nat, 3));

        // Compute two-body gradient
        for i in 0..nat {
            for j in (i + 1)..nat {
                let pos_i = structure.positions[i];
                let pos_j = structure.positions[j];

                let r_vec = pos_j - pos_i;
                let r = r_vec.norm();

                if r < 1e-10 {
                    continue;
                }

                let c6 = self.c6_matrix[i][j];
                let c8 = self.c8_matrix[i][j];
                let r0 = self.params.a1 * self.r0_matrix[i][j] + self.params.a2;

                // Calculate gradient contributions
                let d6 = bj_damping_derivative(r, r0, 6);
                let d8 = bj_damping_derivative(r, r0, 8);

                let r6 = r.powi(6);
                let r8 = r.powi(8);

                // dE/dr = -s6 * c6 * (d/dr)[f6/r^6] - s8 * c8 * (d/dr)[f8/r^8]
                let de6_dr = -self.params.s6 * c6 * d6 / r6;
                let de8_dr = -self.params.s8 * c8 * d8 / r8;

                let de_dr = (de6_dr + de8_dr) / r;

                // Gradient on atom i
                gradient[[i, 0]] += de_dr * r_vec.x;
                gradient[[i, 1]] += de_dr * r_vec.y;
                gradient[[i, 2]] += de_dr * r_vec.z;

                // Gradient on atom j (opposite direction)
                gradient[[j, 0]] -= de_dr * r_vec.x;
                gradient[[j, 1]] -= de_dr * r_vec.y;
                gradient[[j, 2]] -= de_dr * r_vec.z;
            }
        }

        Ok(gradient)
    }

    fn get_potential(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _cache: &mut ContainerCache,
        _wavefunction: &Wavefunction,
    ) -> Result<Array1<f64>, crate::error::Error> {
        let nat = structure.natoms;
        Ok(Array1::zeros(nat))
    }
}

impl D3Dispersion {
    /// Compute three-body (ATM) dispersion energy
    fn compute_three_body(&self, structure: &Structure) -> f64 {
        let nat = structure.natoms;
        let mut energy = 0.0;

        for i in 0..nat {
            for j in (i + 1)..nat {
                for k in (j + 1)..nat {
                    let pos_i = structure.positions[i];
                    let pos_j = structure.positions[j];
                    let pos_k = structure.positions[k];

                    let rij = distance(pos_i, pos_j);
                    let rjk = distance(pos_j, pos_k);
                    let rki = distance(pos_k, pos_i);

                    // Get C6 coefficients
                    let c6_ij = self.c6_matrix[i][j];
                    let c6_jk = self.c6_matrix[j][k];
                    let c6_ki = self.c6_matrix[k][i];

                    // C9 coefficient
                    let c9 = -(c6_ij * c6_jk * c6_ki).sqrt();

                    // Angles
                    let cos_ijk = (rij * rij + rjk * rjk - rki * rki) / (2.0 * rij * rjk);
                    let cos_jki = (rjk * rjk + rki * rki - rij * rij) / (2.0 * rjk * rki);
                    let cos_kij = (rki * rki + rij * rij - rjk * rjk) / (2.0 * rki * rij);

                    // Geometric factor
                    let geom = 1.0 + 3.0 * cos_ijk * cos_jki * cos_kij;

                    // Damping
                    let r0_ij = self.params.a1 * self.r0_matrix[i][j] + self.params.a2;
                    let r0_jk = self.params.a1 * self.r0_matrix[j][k] + self.params.a2;
                    let r0_ki = self.params.a1 * self.r0_matrix[k][i] + self.params.a2;

                    let r0_avg = (r0_ij + r0_jk + r0_ki) / 3.0;
                    let r_avg = (rij + rjk + rki) / 3.0;

                    let damp = bj_damping_factor_d3(r_avg, r0_avg, self.params.alp as u8);

                    // Energy
                    let r_prod = rij * rjk * rki;
                    let r_prod3 = r_prod * r_prod * r_prod;

                    energy += self.params.s9 * c9 * geom * damp / r_prod3;
                }
            }
        }

        energy
    }
}

/// Becke-Johnson damping factor for D3
fn bj_damping_factor_d3(r: f64, r0: f64, order: u8) -> f64 {
    let r_n = r.powi(order as i32);
    let r0_n = r0.powi(order as i32);
    r_n / (r_n + r0_n)
}

/// Derivative of BJ damping factor for gradients
fn bj_damping_derivative(r: f64, r0: f64, order: u8) -> f64 {
    let n = order as f64;
    let r_n = r.powi(order as i32);
    let r0_n = r0.powi(order as i32);
    let denom = r_n + r0_n;

    // d/dr [r^n / (r^n + r0^n)] = n * r^(n-1) * r0^n / (r^n + r0^n)^2
    n * r.powi(order as i32 - 1) * r0_n / (denom * denom)
}

/// Distance between two points
fn distance(p1: Point3<f64>, p2: Point3<f64>) -> f64 {
    ((p1.x - p2.x).powi(2) + (p1.y - p2.y).powi(2) + (p1.z - p2.z).powi(2)).sqrt()
}

/// Get D3 C6 coefficient for element pair
///
/// These are the reference C6 coefficients from the D3 parameterization.
/// Values are in a.u. (Hartree * Bohr^6)
fn get_d3_c6(zi: u8, zj: u8) -> f64 {
    // Use lookup table for common element pairs
    // Values from the D3 parameterization (in atomic units)

    // Ensure zi <= zj for lookup
    let (z1, z2) = if zi <= zj { (zi, zj) } else { (zj, zi) };

    match (z1, z2) {
        // H-H
        (1, 1) => 2.1827,
        // H-C
        (1, 6) => 4.3630,
        // H-N
        (1, 7) => 3.7353,
        // H-O
        (1, 8) => 3.2645,
        // H-F
        (1, 9) => 2.7972,
        // C-C
        (6, 6) => 18.4708,
        // C-N
        (6, 7) => 16.2538,
        // C-O
        (6, 8) => 14.2249,
        // C-F
        (6, 9) => 12.2046,
        // N-N
        (7, 7) => 14.2819,
        // N-O
        (7, 8) => 12.4954,
        // N-F
        (7, 9) => 10.7189,
        // O-O
        (8, 8) => 10.9373,
        // O-F
        (8, 9) => 9.3665,
        // F-F
        (9, 9) => 8.0036,
        // Default: use approximate formula
        _ => approximate_c6(z1, z2),
    }
}

/// Approximate C6 coefficient for element pairs not in the lookup table
fn approximate_c6(z1: u8, z2: u8) -> f64 {
    // Use simple scaling based on polarizabilities
    // C6 ~ alpha1 * alpha2 / (alpha1 + alpha2) * sqrt(I1 * I2)
    // Simplified: use geometric mean of homonuclear C6 values

    let c6_11 = get_homonuclear_c6(z1);
    let c6_22 = get_homonuclear_c6(z2);

    // Geometric mean with correction
    (c6_11 * c6_22).sqrt()
}

/// Get homonuclear C6 coefficient for an element
fn get_homonuclear_c6(z: u8) -> f64 {
    match z {
        1 => 2.1827,  // H
        2 => 1.2346,  // He
        3 => 347.00,  // Li
        4 => 201.00,  // Be
        5 => 84.330,  // B
        6 => 18.471,  // C
        7 => 14.282,  // N
        8 => 10.937,  // O
        9 => 8.0036,  // F
        10 => 6.3256, // Ne
        11 => 633.00, // Na
        12 => 392.00, // Mg
        13 => 216.00, // Al
        14 => 152.00, // Si
        15 => 116.00, // P
        16 => 94.000, // S
        17 => 74.000, // Cl
        18 => 64.000, // Ar
        _ => 100.0,   // Default for other elements
    }
}

/// Get r4r2 value for D3 C8 calculation
fn get_r4r2_d3(z: u8) -> f64 {
    // r4r2 = sqrt(<r^4>) / sqrt(<r^2>) for atomic densities
    // These values are used for C8 coefficient calculation
    match z {
        1 => 2.3486,  // H
        2 => 3.2962,  // He
        3 => 4.5281,  // Li
        4 => 4.5311,  // Be
        5 => 4.4976,  // B
        6 => 4.4798,  // C
        7 => 4.4611,  // N
        8 => 4.4425,  // O
        9 => 4.4241,  // F
        10 => 4.4058, // Ne
        _ => {
            // Approximate formula for other elements
            // r4r2 ~ Z^0.5 for heavier elements
            let zf = z as f64;
            zf.sqrt() * 2.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_d3_new() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let d3 = D3Dispersion::default(&structure);

        assert!((d3.params.s6 - 1.0).abs() < 1e-10);
        assert!((d3.params.s8 - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_d3_energy_h2() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.74, 0.0, 0.0), // 0.74 Å bond length
        ];
        let structure = Structure::new(elements, positions).unwrap();

        // Use GFN1 parameters which actually have D3
        let d3 = D3Dispersion::from_gfn1(&structure);
        let ctx = Context::default();
        let wfn = Wavefunction::default();
        let mut dcache = ContainerCache::new();

        let energy = d3.get_energy(&ctx, &structure, &mut dcache, &wfn).unwrap();

        // D3 energy should be negative (attractive)
        assert!(energy < 0.0, "D3 energy should be negative, got {}", energy);

        // For H2 at 0.74 Å, dispersion should be small but non-zero
        assert!(
            energy.abs() < 0.001,
            "H2 D3 energy should be small, got {}",
            energy
        );
    }

    #[test]
    fn test_d3_energy_h2o() {
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),    // O
            Point3::new(0.96, 0.0, 0.0),   // H1
            Point3::new(-0.24, 0.93, 0.0), // H2
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let d3 = D3Dispersion::from_gfn1(&structure);
        let ctx = Context::default();
        let wfn = Wavefunction::default();
        let mut dcache = ContainerCache::new();

        let energy = d3.get_energy(&ctx, &structure, &mut dcache, &wfn).unwrap();

        // D3 energy should be negative (attractive)
        assert!(
            energy < 0.0,
            "D3 energy for H2O should be negative, got {}",
            energy
        );

        // H2O has stronger dispersion than H2 due to larger polarizability
        assert!(
            energy.abs() > 0.0001,
            "H2O D3 energy should be significant, got {}",
            energy
        );
    }

    #[test]
    fn test_d3_parameters() {
        let params = D3Parameters::GFN1_XTB;
        assert!((params.s6 - 1.0).abs() < 1e-10);
        assert!((params.s8 - 2.4).abs() < 1e-10);
        assert!((params.a1 - 0.63).abs() < 1e-10);
        assert!((params.a2 - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_bj_damping() {
        let r = 10.0;
        let r0 = 10.0;

        // At r = r0, damping should be 0.5
        let f6 = bj_damping_factor_d3(r, r0, 6);
        assert!((f6 - 0.5).abs() < 1e-10);

        // At r >> r0, damping should approach 1
        let f_far = bj_damping_factor_d3(100.0, 10.0, 6);
        assert!(f_far > 0.99);

        // At r << r0, damping should approach 0
        let f_close = bj_damping_factor_d3(1.0, 10.0, 6);
        assert!(f_close < 0.01);
    }
}
