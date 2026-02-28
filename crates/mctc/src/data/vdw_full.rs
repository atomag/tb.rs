//! Van der Waals radii table (full version)
//!
//! Reference: mctc-lib/src/mctc/data/vdwrad.f90
//!
//! Van der Waals radii from various sources in Bohr
//! Source: Grimme et al., J. Chem. Phys. 132, 154104 (2010); Trombach et al., PCCP, 2019; Wittmann et al., PCCP, 2024
//!
//! Pairwise van der Waals radii stored in triangular matrix format, single atom radii are half of the pairwise radius for the same element

use crate::env::Real;

/// Van der Waals radii for elements 1-118 (in Bohr)
/// For elements 1-103: From Grimme's D3 dispersion correction
/// For elements 104-118: Estimated using covalent to VDW radius ratio (1.45)
pub const VDW_RADII: &[Real] = &[
    // 1-10
    1.09115,
    0.92735,
    0.86735,
    1.4543,
    1.2866, // H, He, Li, Be, B
    1.7478,
    1.1775,
    1.25475,
    1.4901,
    1.5491, // C, N, O, F, Ne
    // 11-20
    1.25705,
    1.19585,
    1.49885,
    1.4742,
    1.608, // Na, Mg, Al, Si, P
    1.2246,
    1.12635,
    1.59665,
    1.5107,
    1.47655, // S, Cl, Ar, K, Ca
    // 21-30
    1.45515,
    1.18335,
    1.0664,
    1.4392,
    1.383, // Sc, Ti, V, Cr, Mn
    1.3888,
    1.35315,
    1.31125,
    1.0884,
    1.03125, // Fe, Co, Ni, Cu, Zn
    // 31-40
    1.31975,
    1.3324,
    1.3241,
    1.28485,
    1.2423, // Ga, Ge, As, Se, Br
    1.24085,
    1.0323,
    0.99455,
    1.2543,
    1.3454, // Kr, Rb, Sr, Y, Zr
    // 41-50
    1.31165,
    1.2385,
    1.19425,
    1.17555,
    1.1498, // Nb, Mo, Tc, Ru, Rh
    1.12555,
    0.9946,
    0.96255,
    1.2095,
    1.27365, // Pd, Ag, Cd, In, Sn
    // 51-60
    1.2497,
    1.20455,
    1.1588,
    1.10855,
    1.0988, // Sb, Te, I, Xe, Cs
    1.3449,
    1.3256,
    1.50135,
    1.31985,
    1.33025, // Ba, La, Ce, Pr, Nd
    // 61-70
    1.1152,
    1.4064,
    1.61715,
    1.48105,
    1.33025, // Pm, Sm, Eu, Gd, Tb
    1.38525,
    1.33735,
    1.3699,
    1.44035,
    1.43775, // Dy, Ho, Er, Tm, Yb
    // 71-80
    1.6054,
    1.46435,
    1.25985,
    1.3125,
    1.7874, // Lu, Hf, Ta, W, Re
    1.88335,
    1.8317,
    1.85855,
    1.7909,
    1.69585, // Os, Ir, Pt, Au, Hg
    // 81-90
    1.45915,
    1.66135,
    1.7326,
    1.6887,
    1.4152, // Tl, Pb, Bi, Po, At
    1.2999,
    1.62745,
    1.8083,
    1.5876,
    1.5183, // Rn, Fr, Ra, Ac, Th
    // 91-100
    1.4303,
    1.3615,
    1.366,
    1.5532,
    1.2512, // Pa, U, Np, Pu, Am
    1.1894,
    1.4575,
    1.24335,
    1.34285,
    1.42775, // Cm, Bk, Cf, Es, Fm
    // 101-110
    1.285,
    1.41655,
    1.4661,
    1.3547,
    1.46035, // Md, No, Lr, Rf, Db
    1.73865,
    1.8958,
    1.7756,
    1.734,
    1.6528, // Sg, Bh, Hs, Mt, Ds
    // 111-118 (estimated using covalent to VDW ratio of 1.45)
    1.575 * 1.45,
    1.764 * 1.45,
    1.977 * 1.45,
    2.0845 * 1.45, // Rg, Cn, Nh, Fl
    2.217 * 1.45,
    2.3775 * 1.45,
    2.196 * 1.45,
    2.3165 * 1.45, // Mc, Lv, Ts, Og
];

/// Get van der Waals radius for element
pub fn vdw_radius(atomic_number: usize) -> f64 {
    if atomic_number == 0 {
        return 3.0 * 1.889726;
    }

    VDW_RADII
        .get(atomic_number - 1)
        .copied()
        .unwrap_or(3.0 * 1.889726)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vdw_radii_count() {
        assert_eq!(VDW_RADII.len(), 118);
    }

    #[test]
    fn test_vdw_radius() {
        // Check H VDW radius (~2.18 A in original, ~1.09 Bohr here)
        let h_radius = vdw_radius(1);
        assert!((h_radius - 1.09115).abs() < 0.01);

        // Check C VDW radius (~3.49 A in original, ~1.7478 Bohr here)
        let c_radius = vdw_radius(6);
        assert!((c_radius - 1.7478).abs() < 0.01);
    }

    #[test]
    fn test_vdw_radius_edge_case() {
        // Test atomic number 0 (invalid)
        assert_eq!(vdw_radius(0), 3.0 * 1.889726);

        // Test atomic number 119 (beyond periodic table)
        assert_eq!(vdw_radius(119), 3.0 * 1.889726);
    }
}
