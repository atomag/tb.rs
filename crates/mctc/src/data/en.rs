//! Pauling electronegativity table
//!
//! Reference: mctc-lib/src/mctc/data/en.f90
//!
//! Pauling electronegativities for EEQ charge model and coordination numbers

use crate::env::Real;

/// Pauling electronegativities for elements 1-118
pub const PAULING_EN: &[Real] = &[
    // 1-10
    2.20, // H
    0.00, // He
    0.98, // Li
    1.57, // Be
    2.04, // B
    2.55, // C
    3.04, // N
    3.44, // O
    3.98, // F
    0.00, // Ne
    // 11-20
    0.93, // Na
    1.31, // Mg
    1.61, // Al
    1.90, // Si
    2.19, // P
    2.58, // S
    3.16, // Cl
    0.00, // Ar
    0.82, // K
    1.00, // Ca
    // 21-30
    1.36, // Sc
    1.54, // Ti
    1.63, // V
    1.66, // Cr
    1.55, // Mn
    1.83, // Fe
    1.88, // Co
    1.91, // Ni
    1.90, // Cu
    1.65, // Zn
    // 31-40
    1.81, // Ga
    2.01, // Ge
    2.18, // As
    2.55, // Se
    2.96, // Br
    0.00, // Kr
    0.82, // Rb
    0.95, // Sr
    1.22, // Y
    1.33, // Zr
    // 41-50
    1.60, // Nb
    2.16, // Mo
    1.90, // Tc
    2.20, // Ru
    2.28, // Rh
    2.20, // Pd
    1.93, // Ag
    1.69, // Cd
    1.78, // In
    1.96, // Sn
    // 51-60
    2.05, // Sb
    2.10, // Te
    2.66, // I
    2.60, // Xe
    0.79, // Cs
    0.89, // Ba
    1.10, // La
    1.12, // Ce
    1.13, // Pr
    1.14, // Nd
    // 61-70
    0.00, // Pm
    1.17, // Sm
    1.20, // Eu
    1.20, // Gd
    1.20, // Tb
    1.22, // Dy
    1.23, // Ho
    1.24, // Er
    1.25, // Tm
    1.10, // Yb
    // 71-80
    1.27, // Lu
    1.30, // Hf
    1.50, // Ta
    2.36, // W
    1.90, // Re
    2.20, // Os
    2.20, // Ir
    2.28, // Pt
    2.54, // Au
    2.00, // Hg
    // 81-90
    2.04, // Tl
    2.33, // Pb
    2.02, // Bi
    2.00, // Po
    2.20, // At
    0.00, // Rn
    0.00, // Fr
    0.00, // Ra
    1.10, // Ac
    1.30, // Th
    // 91-100
    1.50, // Pa
    1.38, // U
    1.36, // Np
    1.28, // Pu
    1.30, // Am
    1.30, // Cm
    1.30, // Bk
    1.30, // Cf
    1.30, // Es
    1.30, // Fm
    // 101-110
    1.30, // Md
    1.30, // No
    1.30, // Lr
    0.00, // Rf
    0.00, // Db
    0.00, // Sg
    0.00, // Bh
    0.00, // Hs
    0.00, // Mt
    0.00, // Ds
    // 111-118
    0.00, // Rg
    0.00, // Cn
    0.00, // Nh
    0.00, // Fl
    0.00, // Mc
    0.00, // Lv
    0.00, // Ts
    0.00, // Og
];

/// Get Pauling electronegativity for element
pub fn pauling_en(atomic_number: usize) -> f64 {
    PAULING_EN.get(atomic_number - 1).copied().unwrap_or(2.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pauling_en() {
        // Check some known electronegativities
        assert!((pauling_en(1) - 2.20).abs() < 0.01); // H
        assert!((pauling_en(6) - 2.55).abs() < 0.01); // C
        assert!((pauling_en(8) - 3.44).abs() < 0.01); // O
        assert!((pauling_en(9) - 3.98).abs() < 0.01); // F
    }
}
