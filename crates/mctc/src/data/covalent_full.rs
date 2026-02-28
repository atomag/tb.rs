//! Covalent radii table (full version)
//!
//! Reference: mctc-lib/src/mctc/data/covrad.f90
//!
//! Covalent radii in Angstrom, converted to Bohr (1 A = 1.889726 Bohr)
//! Source: Pyykko & Atsumi, Chem. Eur. J. 15, 2009, 188-197, values for metals decreased by 10 %

use crate::env::Real;

/// Covalent radii for elements 1-118 (in Bohr)
/// Source: Pyykko & Atsumi, Chem. Eur. J. 15, 2009, 188-197, values for metals decreased by 10 %
pub const COVALENT_RADII: &[Real] = &[
    // 1-10: H, He, Li, Be, B, C, N, O, F, Ne
    0.32 * 1.889726,
    0.46 * 1.889726,
    1.20 * 1.889726,
    0.94 * 1.889726,
    0.77 * 1.889726,
    0.75 * 1.889726,
    0.71 * 1.889726,
    0.63 * 1.889726,
    0.64 * 1.889726,
    0.67 * 1.889726,
    // 11-20: Na, Mg, Al, Si, P, S, Cl, Ar, K, Ca
    1.40 * 1.889726,
    1.25 * 1.889726,
    1.13 * 1.889726,
    1.04 * 1.889726,
    1.10 * 1.889726,
    1.02 * 1.889726,
    0.99 * 1.889726,
    0.96 * 1.889726,
    1.76 * 1.889726,
    1.54 * 1.889726,
    // 21-30: Sc, Ti, V, Cr, Mn, Fe, Co, Ni, Cu, Zn
    1.33 * 1.889726,
    1.22 * 1.889726,
    1.21 * 1.889726,
    1.10 * 1.889726,
    1.07 * 1.889726,
    1.04 * 1.889726,
    1.00 * 1.889726,
    0.99 * 1.889726,
    1.01 * 1.889726,
    1.09 * 1.889726,
    // 31-40: Ga, Ge, As, Se, Br, Kr, Rb, Sr, Y, Zr
    1.12 * 1.889726,
    1.09 * 1.889726,
    1.15 * 1.889726,
    1.10 * 1.889726,
    1.14 * 1.889726,
    1.17 * 1.889726,
    1.89 * 1.889726,
    1.67 * 1.889726,
    1.47 * 1.889726,
    1.39 * 1.889726,
    // 41-50: Nb, Mo, Tc, Ru, Rh, Pd, Ag, Cd, In, Sn
    1.32 * 1.889726,
    1.24 * 1.889726,
    1.15 * 1.889726,
    1.13 * 1.889726,
    1.13 * 1.889726,
    1.08 * 1.889726,
    1.15 * 1.889726,
    1.23 * 1.889726,
    1.28 * 1.889726,
    1.26 * 1.889726,
    // 51-60: Sb, Te, I, Xe, Cs, Ba, La, Ce, Pr, Nd
    1.26 * 1.889726,
    1.23 * 1.889726,
    1.32 * 1.889726,
    1.31 * 1.889726,
    2.09 * 1.889726,
    1.76 * 1.889726,
    1.62 * 1.889726,
    1.47 * 1.889726,
    1.58 * 1.889726,
    1.57 * 1.889726,
    // 61-70: Pm, Sm, Eu, Gd, Tb, Dy, Ho, Er, Tm, Yb
    1.56 * 1.889726,
    1.55 * 1.889726,
    1.51 * 1.889726,
    1.52 * 1.889726,
    1.51 * 1.889726,
    1.50 * 1.889726,
    1.49 * 1.889726,
    1.49 * 1.889726,
    1.48 * 1.5889726,
    1.53 * 1.889726,
    // 71-80: Lu, Hf, Ta, W, Re, Os, Ir, Pt, Au, Hg
    1.46 * 1.889726,
    1.37 * 1.889726,
    1.31 * 1.889726,
    1.23 * 1.889726,
    1.18 * 1.889726,
    1.16 * 1.889726,
    1.11 * 1.889726,
    1.12 * 1.889726,
    1.13 * 1.889726,
    1.32 * 1.889726,
    // 81-90: Tl, Pb, Bi, Po, At, Rn, Fr, Ra, Ac, Th
    1.30 * 1.889726,
    1.30 * 1.889726,
    1.36 * 1.889726,
    1.31 * 1.889726,
    1.38 * 1.889726,
    1.42 * 1.889726,
    2.01 * 1.889726,
    1.81 * 1.889726,
    1.67 * 1.889726,
    1.58 * 1.889726,
    // 91-100: Pa, U, Np, Pu, Am, Cm, Bk, Cf, Es, Fm
    1.52 * 1.889726,
    1.53 * 1.889726,
    1.54 * 1.889726,
    1.55 * 1.889726,
    1.49 * 1.889726,
    1.49 * 1.889726,
    1.51 * 1.889726,
    1.51 * 1.889726,
    1.48 * 1.889726,
    1.50 * 1.889726,
    // 101-110: Md, No, Lr, Rf, Db, Sg, Bh, Hs, Mt, Ds
    1.56 * 1.889726,
    1.58 * 1.889726,
    1.45 * 1.889726,
    1.41 * 1.889726,
    1.34 * 1.889726,
    1.29 * 1.889726,
    1.27 * 1.889726,
    1.21 * 1.889726,
    1.16 * 1.889726,
    1.15 * 1.889726,
    // 111-118: Rg, Cn, Nh, Fl, Mc, Lv, Ts, Og
    1.09 * 1.889726,
    1.22 * 1.889726,
    1.36 * 1.889726,
    1.43 * 1.889726,
    1.46 * 1.889726,
    1.58 * 1.889726,
    1.48 * 1.889726,
    1.57 * 1.889726,
];

/// Get covalent radius for element (in Bohr)
pub fn covalent_radius(atomic_number: usize) -> f64 {
    if atomic_number == 0 {
        return 2.0;
    }

    COVALENT_RADII
        .get(atomic_number - 1)
        .copied()
        .unwrap_or(2.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_covalent_radii_count() {
        assert_eq!(COVALENT_RADII.len(), 118);
    }

    #[test]
    fn test_covalent_radius() {
        // Check H covalent radius (should be ~0.32 Å = ~0.6 Bohr)
        let h_radius = covalent_radius(1);
        assert!((h_radius - 0.32 * 1.889726).abs() < 0.01);

        // Check C covalent radius (~0.75 Å = ~1.417 Bohr)
        let c_radius = covalent_radius(6);
        assert!((c_radius - 0.75 * 1.889726).abs() < 0.01);
    }

    #[test]
    fn test_covalent_radius_edge_case() {
        // Test atomic number 0 (invalid)
        assert_eq!(covalent_radius(0), 2.0);

        // Test atomic number 119 (beyond periodic table)
        assert_eq!(covalent_radius(119), 2.0);
    }
}
