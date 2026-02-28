//! Pauling electronegativity table (full version)
//!
//! Reference: mctc-lib/src/mctc/data/paulingen.f90
//!
//! Pauling electronegativities for EEQ charge model and coordination numbers

use crate::env::Real;

/// Pauling electronegativities for elements 1-118
pub const PAULING_EN: &[Real] = &[
    // 1-10
    2.20, 3.00, // H, He
    0.98, 1.57, 2.04, 2.55, 3.04, 3.44, 3.98, 4.50, // Li, Be, B, C, N, O, F, Ne
    // 11-20
    0.93, 1.31, 1.61, 1.90, 2.19, 2.58, 3.16, 3.50, // Na, Mg, Al, Si, P, S, Cl, Ar
    0.82, 1.00, // K, Ca
    // 21-30
    1.36, 1.54, 1.63, 1.66, 1.55, // Sc, Ti, V, Cr, Mn
    1.83, 1.88, 1.91, 1.90, 1.65, // Fe, Co, Ni, Cu, Zn
    // 31-40
    1.81, 2.01, 2.18, 2.55, 2.96, 3.00, // Ga, Ge, As, Se, Br, Kr
    0.82, 0.95, // Rb, Sr
    // 41-50
    1.22, 1.33, 1.60, 2.16, 1.90, // Y, Zr, Nb, Mo, Tc
    2.20, 2.28, 2.20, 1.93, 1.69, // Ru, Rh, Pd, Ag, Cd
    // 51-60
    1.78, 1.96, 2.05, 2.10, 2.66, 2.60, // In, Sn, Sb, Te, I, Xe
    0.79, 0.89, // Cs, Ba
    // 61-70
    1.10, 1.12, 1.13, 1.14, 1.15, 1.17, 1.18, // La, Ce, Pr, Nd, Pm, Sm, Eu
    1.20, 1.21, 1.22, 1.23, 1.24, 1.25, 1.26, // Gd, Tb, Dy, Ho, Er, Tm, Yb
    // 71-80
    1.27, 1.30, 1.50, 2.36, 1.90, // Lu, Hf, Ta, W, Re
    2.20, 2.20, 2.28, 2.54, 2.00, // Os, Ir, Pt, Au, Hg
    // 81-90
    1.62, 2.33, 2.02, 2.00, 2.20, 2.20, // Tl, Pb, Bi, Po, At, Rn
    0.79, 0.90, // Fr, Ra
    // 91-100
    1.10, 1.30, 1.50, 1.38, 1.36, 1.28, 1.30, // Ac, Th, Pa, U, Np, Pu, Am
    1.30, 1.30, 1.30, 1.30, 1.30, 1.30, 1.30, // Cm, Bk, Cf, Es, Fm, Md, No
    // 101-110
    1.30, // Lr
    1.50, 1.50, 1.50, 1.50, // Rf, Db, Sg, Bh
    1.50, 1.50, 1.50, 1.50, 1.50, // Hs, Mt, Ds, Rg, Cn
    // 111-118
    1.50, 1.50, 1.50, 1.50, 1.50, 1.50, // Nh, Fl, Mc, Lv, Ts, Og
];

/// Get Pauling electronegativity for element
pub fn electronegativity(atomic_number: usize) -> f64 {
    if atomic_number == 0 {
        return 2.0;
    }

    PAULING_EN.get(atomic_number - 1).copied().unwrap_or(2.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pauling_en_count() {
        assert_eq!(PAULING_EN.len(), 118);
    }

    #[test]
    fn test_electronegativity() {
        // Check some known electronegativities
        assert!((electronegativity(1) - 2.20).abs() < 0.01); // H
        assert!((electronegativity(6) - 2.55).abs() < 0.01); // C
        assert!((electronegativity(8) - 3.44).abs() < 0.01); // O
        assert!((electronegativity(9) - 3.98).abs() < 0.01); // F
    }

    #[test]
    fn test_electronegativity_edge_case() {
        // Test atomic number 0 (invalid)
        assert_eq!(electronegativity(0), 2.0);

        // Test atomic number 119 (beyond periodic table)
        assert_eq!(electronegativity(119), 2.0);
    }
}
