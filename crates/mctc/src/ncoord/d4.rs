//! D4-specific coordination number with electronegativity weighting
//!
//! Reference: mctc-lib/src/mctc/ncoord/erf/dftd4.f90
//! Also: dftd4/src/dftd4/ncoord.f90

use crate::env::Real;

/// Default steepness parameter for D4 CN
pub const DEFAULT_KCN: Real = 7.5;
/// Electronegativity scaling parameters for D4
pub const K4: Real = 4.10451;
pub const K5: Real = 19.08857;
pub const K6: Real = 2.0 * 11.28174 * 11.28174;

/// Pairwise electronegativity factor for D4
pub fn get_en_factor(en_i: Real, en_j: Real) -> Real {
    K4 * (-((en_i - en_j).abs() + K5).powi(2) / K6).exp()
}

/// D4 coordination number with electronegativity weighting
///
/// # Arguments
/// * `r` - Distance
/// * `rc` - Cutoff radius (sum of covalent radii)
/// * `en_i` - Electronegativity of atom i
/// * `en_j` - Electronegativity of atom j
/// * `kcn` - Steepness parameter (default: 7.5 for D4)
pub fn cn_d4(r: Real, rc: Real, en_i: Real, en_j: Real, kcn: Real) -> Real {
    let k = if kcn == 0.0 { DEFAULT_KCN } else { kcn };
    let x = k * (r - rc) / rc;
    let en_factor = get_en_factor(en_i, en_j);

    // D4 uses erf counting function with electronegativity weighting
    en_factor * 0.5 * (1.0 + libm::erf(-x))
}

/// Derivative of D4 CN
pub fn cn_d4_derivative(r: Real, rc: Real, en_i: Real, en_j: Real, kcn: Real) -> Real {
    let k = if kcn == 0.0 { DEFAULT_KCN } else { kcn };
    let x = k * (r - rc) / rc;
    let en_factor = get_en_factor(en_i, en_j);
    let sqrt_pi = libm::sqrt(std::f64::consts::PI);

    -en_factor * k / rc / sqrt_pi * (-x * x).exp()
}

/// D4 coordination number calculation for all atoms in a molecule
///
/// # Arguments
/// * `nat` - Number of atoms
/// * `at` - Atomic species index for each atom
/// * `xyz` - Cartesian coordinates for each atom
/// * `rcov` - Covalent radii per atomic species
/// * `en` - Electronegativity per atomic species
pub fn cn_d4_count(
    nat: usize,
    at: &[usize],
    xyz: &[[Real; 3]],
    rcov: &[Real],
    en: &[Real],
) -> Vec<Real> {
    let mut cn = vec![0.0; nat];

    for i in 0..nat {
        for j in (i + 1)..nat {
            let dx = xyz[i][0] - xyz[j][0];
            let dy = xyz[i][1] - xyz[j][1];
            let dz = xyz[i][2] - xyz[j][2];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();

            let rc = rcov[at[i]] + rcov[at[j]];
            let cnij = cn_d4(r, rc, en[at[i]], en[at[j]], 0.0);

            cn[i] += cnij;
            cn[j] += cnij;
        }
    }

    cn
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cn_d4() {
        // At r = rc, CN should be 0.5 * en_factor
        let en_i = 2.20; // H electronegativity (Pauling)
        let en_j = 2.20; // H-H pair
        let cn = cn_d4(2.0, 2.0, en_i, en_j, 0.0);
        let expected_en_factor = get_en_factor(en_i, en_j);
        assert!((cn - 0.5 * expected_en_factor).abs() < 1e-10);
    }

    #[test]
    fn test_cn_d4_derivative() {
        // Derivative at r = rc should be negative
        let en_i = 2.20;
        let en_j = 2.20;
        let dcn = cn_d4_derivative(2.0, 2.0, en_i, en_j, 0.0);
        assert!(dcn < 0.0);
    }

    #[test]
    fn test_cn_d4_count() {
        // Test H2 molecule
        let nat = 2;
        let at = vec![0, 0]; // H atoms
        let xyz = vec![
            [0.0, 0.0, 0.0],
            [0.74, 0.0, 0.0], // H-H distance in Angstrom
        ];

        // Covalent radius of H in Bohr (~0.68 Bohr)
        let rcov_h = 0.68;
        let rcov = vec![rcov_h];

        // Pauling electronegativity of H
        let en_h = 2.20;
        let en = vec![en_h];

        let cn = cn_d4_count(nat, &at, &xyz, &rcov, &en);

        // Each H should have CN > 0
        assert!(cn[0] > 0.0);
        assert!(cn[1] > 0.0);
    }
}
