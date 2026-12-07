//! Covalent radii table (full version)
//!
//! Reference: mctc-lib/src/mctc/data/covrad.f90
//!
//! Covalent radii in Angstrom, converted to Bohr with tblite-compatible `aatoau`
//! Source: Pyykko & Atsumi, Chem. Eur. J. 15, 2009, 188-197, values for metals decreased by 10 %

use crate::env::Real;

/// Conversion factor from Angstrom to Bohr (tblite/mctc `aatoau`)
const AATOAU: Real = 1.889_726_124_620_440_4;

/// Covalent radii for elements 1-118 (in Bohr)
/// Source: Pyykko & Atsumi, Chem. Eur. J. 15, 2009, 188-197, values for metals decreased by 10 %
pub const COVALENT_RADII: &[Real] = &[
    // 1-10: H, He, Li, Be, B, C, N, O, F, Ne
    0.32 * AATOAU,
    0.46 * AATOAU,
    1.20 * AATOAU,
    0.94 * AATOAU,
    0.77 * AATOAU,
    0.75 * AATOAU,
    0.71 * AATOAU,
    0.63 * AATOAU,
    0.64 * AATOAU,
    0.67 * AATOAU,
    // 11-20: Na, Mg, Al, Si, P, S, Cl, Ar, K, Ca
    1.40 * AATOAU,
    1.25 * AATOAU,
    1.13 * AATOAU,
    1.04 * AATOAU,
    1.10 * AATOAU,
    1.02 * AATOAU,
    0.99 * AATOAU,
    0.96 * AATOAU,
    1.76 * AATOAU,
    1.54 * AATOAU,
    // 21-30: Sc, Ti, V, Cr, Mn, Fe, Co, Ni, Cu, Zn
    1.33 * AATOAU,
    1.22 * AATOAU,
    1.21 * AATOAU,
    1.10 * AATOAU,
    1.07 * AATOAU,
    1.04 * AATOAU,
    1.00 * AATOAU,
    0.99 * AATOAU,
    1.01 * AATOAU,
    1.09 * AATOAU,
    // 31-40: Ga, Ge, As, Se, Br, Kr, Rb, Sr, Y, Zr
    1.12 * AATOAU,
    1.09 * AATOAU,
    1.15 * AATOAU,
    1.10 * AATOAU,
    1.14 * AATOAU,
    1.17 * AATOAU,
    1.89 * AATOAU,
    1.67 * AATOAU,
    1.47 * AATOAU,
    1.39 * AATOAU,
    // 41-50: Nb, Mo, Tc, Ru, Rh, Pd, Ag, Cd, In, Sn
    1.32 * AATOAU,
    1.24 * AATOAU,
    1.15 * AATOAU,
    1.13 * AATOAU,
    1.13 * AATOAU,
    1.08 * AATOAU,
    1.15 * AATOAU,
    1.23 * AATOAU,
    1.28 * AATOAU,
    1.26 * AATOAU,
    // 51-60: Sb, Te, I, Xe, Cs, Ba, La, Ce, Pr, Nd
    1.26 * AATOAU,
    1.23 * AATOAU,
    1.32 * AATOAU,
    1.31 * AATOAU,
    2.09 * AATOAU,
    1.76 * AATOAU,
    1.62 * AATOAU,
    1.47 * AATOAU,
    1.58 * AATOAU,
    1.57 * AATOAU,
    // 61-70: Pm, Sm, Eu, Gd, Tb, Dy, Ho, Er, Tm, Yb
    1.56 * AATOAU,
    1.55 * AATOAU,
    1.51 * AATOAU,
    1.52 * AATOAU,
    1.51 * AATOAU,
    1.50 * AATOAU,
    1.49 * AATOAU,
    1.49 * AATOAU,
    1.48 * AATOAU,
    1.53 * AATOAU,
    // 71-80: Lu, Hf, Ta, W, Re, Os, Ir, Pt, Au, Hg
    1.46 * AATOAU,
    1.37 * AATOAU,
    1.31 * AATOAU,
    1.23 * AATOAU,
    1.18 * AATOAU,
    1.16 * AATOAU,
    1.11 * AATOAU,
    1.12 * AATOAU,
    1.13 * AATOAU,
    1.32 * AATOAU,
    // 81-90: Tl, Pb, Bi, Po, At, Rn, Fr, Ra, Ac, Th
    1.30 * AATOAU,
    1.30 * AATOAU,
    1.36 * AATOAU,
    1.31 * AATOAU,
    1.38 * AATOAU,
    1.42 * AATOAU,
    2.01 * AATOAU,
    1.81 * AATOAU,
    1.67 * AATOAU,
    1.58 * AATOAU,
    // 91-100: Pa, U, Np, Pu, Am, Cm, Bk, Cf, Es, Fm
    1.52 * AATOAU,
    1.53 * AATOAU,
    1.54 * AATOAU,
    1.55 * AATOAU,
    1.49 * AATOAU,
    1.49 * AATOAU,
    1.51 * AATOAU,
    1.51 * AATOAU,
    1.48 * AATOAU,
    1.50 * AATOAU,
    // 101-110: Md, No, Lr, Rf, Db, Sg, Bh, Hs, Mt, Ds
    1.56 * AATOAU,
    1.58 * AATOAU,
    1.45 * AATOAU,
    1.41 * AATOAU,
    1.34 * AATOAU,
    1.29 * AATOAU,
    1.27 * AATOAU,
    1.21 * AATOAU,
    1.16 * AATOAU,
    1.15 * AATOAU,
    // 111-118: Rg, Cn, Nh, Fl, Mc, Lv, Ts, Og
    1.09 * AATOAU,
    1.22 * AATOAU,
    1.36 * AATOAU,
    1.43 * AATOAU,
    1.46 * AATOAU,
    1.58 * AATOAU,
    1.48 * AATOAU,
    1.57 * AATOAU,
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
