//! DFT-D4 element parameters
//!
//! Reference: dftd4/src/dftd4/data/*.f90
//!
//! This module contains all element-specific parameters needed for the D4 dispersion model,
//! including chemical hardness, effective nuclear charges, and r4/r2 expectation values.

use mctc::env::Real;

/// Chemical hardness parameters for EEQ charge model (eV)
pub const CHEMICAL_HARDNESS: &[Real] = &[
    0.47259288, 0.92203391, 0.17452888, 0.25700733, 0.33949086, 0.42195412, 0.50438193, 0.58691863,
    0.66931351, 0.75191607, 0.17964105, 0.22157276, 0.26348578, 0.30539645, 0.34734014, 0.38924725,
    0.43115670, 0.47308269, 0.17105469, 0.20276244, 0.21007322, 0.21739647, 0.22471039, 0.23201501,
    0.23933969, 0.24665638, 0.25398255, 0.26128863, 0.26859476, 0.27592565, 0.30762999, 0.33931580,
    0.37235985, 0.40273549, 0.43445776, 0.46611708, 0.15585079, 0.18649324, 0.19356210, 0.20063311,
    0.20770522, 0.21477254, 0.22184614, 0.22891872, 0.23598621, 0.24305612, 0.25013018, 0.25719937,
    0.28784780, 0.31848673, 0.34912431, 0.37976593, 0.41040808, 0.44105777, 0.05019332, 0.06762570,
    0.08504445, 0.10247736, 0.11991105, 0.13732772, 0.15476297, 0.17218265, 0.18961288, 0.20704760,
    0.22446752, 0.24189645, 0.25932503, 0.27676094, 0.29418231, 0.31159587, 0.32902274, 0.34592298,
    0.36388048, 0.38130586, 0.39877476, 0.41614298, 0.43364510, 0.45104014, 0.46848986, 0.48584550,
    0.12526730, 0.14268677, 0.16011615, 0.17755889, 0.19497557, // Tl-At
    0.21240778, 0.07263525, 0.09422158, 0.09920295, 0.10418621, // Rn-Th
    0.14235633, 0.16394294, 0.18551941, 0.22370139, 0.25110000, // Pa-Am
    0.25030000, 0.28840000, 0.31000000, 0.33160000, 0.35320000, // Cm-Fm
    0.36820000, 0.39630000, 0.40140000, 0.00000000, 0.00000000, // Md-Db
    0.00000000, 0.00000000, 0.00000000, 0.00000000, 0.00000000, // Sg-Ds
    0.00000000, 0.00000000, 0.00000000, 0.00000000, 0.00000000, // Rg-Mc
    0.00000000, 0.00000000, 0.00000000, // Lv,Ts,Og
];

/// Effective nuclear charges from def2-ECPs (for reference polarizabilities)
pub const EFFECTIVE_NUCLEAR_CHARGE: &[Real] = &[
    1.0, 2.0, // H-He
    3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, // Li-Ne
    11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, // Na-Ar
    19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0, 33.0, 34.0,
    35.0, 36.0, // K-Kr
    9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0,
    25.0, 26.0, // Rb-Xe
    9.0, 10.0, 11.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0, 41.0, 42.0,
    43.0, // Cs-Lu
    12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0,
    26.0, // Hf-Rn
    9.0, 10.0, 11.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0, 41.0, 42.0,
    43.0, // Fr-Lr
    12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0,
    26.0, // Rf-Og
];

/// r4/r2 expectation values for C8 extrapolation (a.u.)
///
/// Reference: PBE0/def2-QZVP atomic values calculated by S. Grimme (2010)
/// Updated by J. Mewes (2018) and Dirac 2022 for rare gases and super heavies
pub const R4_R2: &[Real] = &[
    8.0589, 3.4698, // H, He
    29.0974, 14.8517, 11.8799, 7.8715, 5.5588, 4.7566, 3.8025, 3.1036, // Li-Ne
    26.1552, 17.2304, 17.7210, 12.7442, 9.5361, 8.1652, 6.7463, 5.6004, // Na-Ar
    29.2012, 22.3934, // K, Ca
    19.0598, 16.8590, 15.4023, 12.5589, 13.4788, // Sc-
    12.2309, 11.2809, 10.5569, 10.1428, 9.4907, // -Zn
    13.4606, 10.8544, 8.9386, 8.1350, 7.1251, 6.1971, // Ga-Kr
    30.0162, 24.4103, // Rb, Sr
    20.3537, 17.4780, 13.5528, 11.8451, 11.0355, // Y-
    10.1997, 9.5414, 9.0061, 8.6417, 8.9975, // -Cd
    14.0834, 11.8333, 10.0179, 9.3844, 8.4110, 7.5152, // In-Xe
    32.7622, 27.5708, // Cs, Ba
    23.1671, 21.6003, 20.9615, 20.4562, 20.1010, 19.7475, 19.4828, // La-Eu
    15.6013, 19.2362, 17.4717, 17.8321, 17.4237, 17.1954, 17.1631, // Gd-Yb
    14.5716, 15.8758, 13.8989, 12.4834, 11.4421, // Lu-
    10.2671, 8.3549, 7.8496, 7.3278, 7.4820, // -Hg
    13.5124, 11.6554, 10.0959, 9.7340, 8.8584, 8.0125, // Tl-Rn
    29.8135, 26.3157, // Fr, Ra
    19.1885, 15.8542, 16.1305, 15.6161, 15.1226, 16.1576, 14.6510, // Ac-Am
    14.7178, 13.9108, 13.5623, 13.2326, 12.9189, 12.6133, 12.3142, // Cm-No
    14.8326, 12.3771, 10.6378, 9.3638, 8.2297, // Lr-
    7.5667, 6.9456, 6.3946, 5.9159, 5.4929, // -Cn
    6.7286, 6.5144, 10.9169, 10.3600, 9.4723, 8.6641, // Nh-Og
];

/// Get chemical hardness for element (eV)
pub fn get_hardness(atomic_number: usize) -> f64 {
    element_parameter(CHEMICAL_HARDNESS, atomic_number, "chemical hardness")
}

/// Get effective nuclear charge for element (a.u.)
pub fn get_effective_charge(atomic_number: usize) -> f64 {
    element_parameter(
        EFFECTIVE_NUCLEAR_CHARGE,
        atomic_number,
        "effective nuclear charge",
    )
}

/// Get r4/r2 expectation value for element (a.u.)
pub fn get_r4r2_val(atomic_number: usize) -> f64 {
    let raw = element_parameter(R4_R2, atomic_number, "r4/r2 expectation value");
    // Fortran parity: dftd4_data_r4r2 returns sqrt(0.5 * r4_over_r2 * sqrt(Z)).
    (0.5 * raw * (atomic_number as f64).sqrt()).sqrt()
}

fn element_parameter(table: &[Real], atomic_number: usize, name: &str) -> Real {
    let index = atomic_number
        .checked_sub(1)
        .unwrap_or_else(|| panic!("D4 {name} requires a positive atomic number"));
    *table.get(index).unwrap_or_else(|| {
        panic!(
            "D4 {name} has no parameter for atomic number {atomic_number} (maximum {})",
            table.len()
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_element_tables_match_reference_values() {
        {
            // Check some known hardness values
            assert!((get_hardness(1) - 0.47259288).abs() < 0.01); // H
            assert!((get_hardness(6) - 0.42195412).abs() < 0.01); // C
            assert!((get_hardness(8) - 0.58691863).abs() < 0.01); // O
        }
        {
            // Check some known effective nuclear charges
            assert!((get_effective_charge(1) - 1.0).abs() < 0.01); // H
            assert!((get_effective_charge(6) - 6.0).abs() < 0.01); // C
            assert!((get_effective_charge(10) - 10.0).abs() < 0.01); // Ne
            assert!((get_effective_charge(37) - 9.0).abs() < 0.01); // Rb
        }
        {
            // Check transformed d4 values from dftd4_data_r4r2 (sqrt_z_r4_over_r2)
            assert!((get_r4r2_val(1) - 2.0073).abs() < 0.01); // H
            assert!((get_r4r2_val(6) - 3.1054).abs() < 0.01); // C
            assert!((get_r4r2_val(8) - 2.5934).abs() < 0.01); // O
            let expected_xe = (0.5 * 7.5152 * (54.0_f64).sqrt()).sqrt();
            let expected_la = (0.5 * 23.1671 * (57.0_f64).sqrt()).sqrt();
            let expected_lu = (0.5 * 14.5716 * (71.0_f64).sqrt()).sqrt();
            assert!((get_r4r2_val(54) - expected_xe).abs() < 1e-12); // Xe
            assert!((get_r4r2_val(57) - expected_la).abs() < 1e-12); // La
            assert!((get_r4r2_val(71) - expected_lu).abs() < 1e-12); // Lu
        }
    }
}
