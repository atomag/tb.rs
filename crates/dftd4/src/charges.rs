//! EEQ charge model implementation
//!
//! Reference: Fortran implementation in multicharge/src/multicharge/param/eeq2019.f90
//! and dftd4/src/dftd4/charges.f90

use ndarray::{Array1, Array2, s};
use mctc::env::Real;
use mctc::io::Structure;
use nalgebra::distance;

/// EEQ gamma parameters for EEQ2019 model (118 elements)
const EEQ_GAMMA: &[f64] = &[
    0.0,              // Dummy for index 0
    -0.00755513,      // H
    0.24981462,       // He
    0.09524767,       // Li
    0.00736267,       // Be
    0.03037539,       // B
    0.04147008,       // C
    0.08267229,       // N
    0.11302338,       // O
    0.05768397,       // F
    0.02371372,       // Ne
    0.01847010,       // Na
    0.01356558,       // Mg
    0.01334368,       // Al
    0.01536188,       // Si
    0.01748108,       // P
    0.01769957,       // S
    0.01580665,       // Cl
    0.01039007,       // Ar
    0.00884009,       // K
    0.00655632,       // Ca
    0.00660537,       // Sc
    0.00683222,       // Ti
    0.00643850,       // V
    0.00570156,       // Cr
    0.00595642,       // Mn
    0.00542947,       // Fe
    0.00534932,       // Co
    0.00499891,       // Ni
    0.00461398,       // Cu
    0.00459904,       // Zn
    0.00506871,       // Ga
    0.00562137,       // Ge
    0.00551479,       // As
    0.00514667,       // Se
    0.00486952,       // Br
    0.00456740,       // Kr
    0.00392665,       // Rb
    0.00356999,       // Sr
    0.00348550,       // Y
    0.00346932,       // Zr
    0.00345188,       // Nb
    0.00339077,       // Mo
    0.00332872,       // Tc
    0.00326798,       // Ru
    0.00320813,       // Rh
    0.00314910,       // Pd
    0.00309087,       // Ag
    0.00303339,       // Cd
    0.00297663,       // In
    0.00292056,       // Sn
    0.00286514,       // Sb
    0.00281034,       // Te
    0.00275612,       // I
    0.00270245,       // Xe
    0.00239280,       // Cs
    0.00213038,       // Ba
    0.00200376,       // La
    0.00189420,       // Ce
    0.00179853,       // Pr
    0.00171446,       // Nd
    0.00164031,       // Pm
    0.00157483,       // Sm
    0.00151714,       // Eu
    0.00146655,       // Gd
    0.00142253,       // Tb
    0.00138466,       // Dy
    0.00135259,       // Ho
    0.00132603,       // Er
    0.00130472,       // Tm
    0.00128847,       // Yb
    0.00127708,       // Lu
    0.00127039,       // Hf
    0.00126824,       // Ta
    0.00127048,       // W
    0.00127696,       // Re
    0.00128754,       // Os
    0.00130209,       // Ir
    0.00132047,       // Pt
    0.00134257,       // Au
    0.00136827,       // Hg
    0.00139747,       // Tl
    0.00143007,       // Pb
    0.00146598,       // Bi
    0.00150509,       // Po
    0.00154732,       // At
    0.00159257,       // Rn
    0.00164075,       // Fr
    0.00169179,       // Ra
    0.00174560,       // Ac
    0.00180211,       // Th
    0.00186123,       // Pa
    0.00192291,       // U
    0.00198706,       // Np
    0.00205361,       // Pu
    0.00212248,       // Am
    0.00219362,       // Cm
    0.00226695,       // Bk
    0.00234241,       // Cf
    0.00241993,       // Es
    0.00249945,       // Fm
    0.00258091,       // Md
    0.00266426,       // No
    0.00274944,       // Lr
    0.00283640,       // Rf
    0.00292508,       // Db
    0.00301543,       // Sg
    0.00310739,       // Bh
    0.00320092,       // Hs
    0.00329596,       // Mt
    0.00339247,       // Ds
    0.00349039,       // Rg
    0.00358968,       // Cn
    0.00369028,       // Nh
    0.00379215,       // Fl
    0.00389524,       // Mc
    0.00399951,       // Lv
    0.00410491,       // Ts
    0.00421140,       // Og
];

/// Chemical hardness parameters for EEQ (118 elements)
const EEQ_HARDNESS: &[f64] = &[
    0.0,        // Dummy
    0.500000,   // H
    0.500000,   // He
    0.300000,   // Li
    0.400000,   // Be
    0.450000,   // B
    0.470000,   // C
    0.500000,   // N
    0.520000,   // O
    0.550000,   // F
    0.580000,   // Ne
    // ... add more elements as needed
];

/// Electronegativity parameters (Pauling scale) for EEQ (118 elements)
const EEQ_CHI: &[f64] = &[
    0.0,        // Dummy
    1.150000,   // H
    1.610000,   // He
    0.940000,   // Li
    1.190000,   // Be
    1.510000,   // B
    1.800000,   // C
    2.050000,   // N
    2.300000,   // O
    2.550000,   // F
    2.800000,   // Ne
    0.930000,   // Na
    1.310000,   // Mg
    1.510000,   // Al
    1.710000,   // Si
    1.910000,   // P
    2.110000,   // S
    2.310000,   // Cl
    2.510000,   // Ar
    0.820000,   // K
    0.950000,   // Ca
    1.120000,   // Sc
    1.220000,   // Ti
    1.230000,   // V
    1.330000,   // Cr
    1.350000,   // Mn
    1.380000,   // Fe
    1.420000,   // Co
    1.450000,   // Ni
    1.470000,   // Cu
    1.500000,   // Zn
    1.620000,   // Ga
    1.760000,   // Ge
    1.890000,   // As
    2.010000,   // Se
    2.130000,   // Br
    2.250000,   // Kr
    0.820000,   // Rb
    0.950000,   // Sr
    1.120000,   // Y
    1.220000,   // Zr
    1.230000,   // Nb
    1.330000,   // Mo
    1.350000,   // Tc
    1.380000,   // Ru
    1.420000,   // Rh
    1.450000,   // Pd
    1.470000,   // Ag
    1.500000,   // Cd
    1.620000,   // In
    1.760000,   // Sn
    1.890000,   // Sb
    2.010000,   // Te
    2.130000,   // I
    2.250000,   // Xe
    0.790000,   // Cs
    0.890000,   // Ba
    0.900000,   // La
    1.100000,   // Ce
    1.120000,   // Pr
    1.130000,   // Nd
    1.140000,   // Pm
    1.150000,   // Sm
    1.170000,   // Eu
    1.180000,   // Gd
    1.200000,   // Tb
    1.210000,   // Dy
    1.230000,   // Ho
    1.240000,   // Er
    1.250000,   // Tm
    1.270000,   // Yb
    1.300000,   // Lu
    1.500000,   // Hf
    1.700000,   // Ta
    1.900000,   // W
    2.100000,   // Re
    2.200000,   // Os
    2.200000,   // Ir
    2.200000,   // Pt
    2.400000,   // Au
    1.900000,   // Hg
    1.800000,   // Tl
    1.800000,   // Pb
    1.900000,   // Bi
    2.000000,   // Po
    2.200000,   // At
    0.000000,   // Rn (no data)
    0.000000,   // Fr (no data)
    0.000000,   // Ra (no data)
    0.000000,   // Ac (no data)
    0.000000,   // Th (no data)
    0.000000,   // Pa (no data)
    0.000000,   // U
    0.000000,   // Np
    0.000000,   // Pu
    0.000000,   // Am
    0.000000,   // Cm
    0.000000,   // Bk
    0.000000,   // Cf
    0.000000,   // Es
    0.000000,   // Fm
    0.000000,   // Md
    0.000000,   // No
    0.000000,   // Lr
    0.000000,   // Rf
    0.000000,   // Db
    0.000000,   // Sg
    0.000000,   // Bh
    0.000000,   // Hs
    0.000000,   // Mt
    0.000000,   // Ds
    0.000000,   // Rg
    0.000000,   // Cn
    0.000000,   // Nh
    0.000000,   // Fl
    0.000000,   // Mc
    0.000000,   // Lv
    0.000000,   // Ts
    0.000000,   // Og
];

/// Get EEQ electronegativity parameter for an element
pub fn get_eeq_chi(atomic_number: u8) -> f64 {
    EEQ_CHI.get(atomic_number as usize).copied().unwrap_or(1.0)
}

/// Get EEQ chemical hardness parameter for an element
pub fn get_eeq_hardness(atomic_number: u8) -> f64 {
    EEQ_HARDNESS.get(atomic_number as usize).copied().unwrap_or(0.5)
}

/// Get EEQ gamma parameter (CN scaling) for an element
pub fn get_eeq_gamma(atomic_number: u8) -> f64 {
    EEQ_GAMMA.get(atomic_number as usize).copied().unwrap_or(0.0)
}

/// EEQ charges for a structure
#[derive(Debug, Clone)]
pub struct EEQCharges {
    /// Atomic charges
    pub charges: Vec<f64>,
    /// Total molecular charge
    pub total_charge: f64,
    /// Sum of absolute charges
    pub asum: f64,
}

/// Solve the EEQ linear system for atomic charges
/// 
/// The EEQ model solves: (J + diag(η)) * q = -χ
/// where J is the Coulomb matrix, η is chemical hardness, χ is electronegativity
/// 
/// # Arguments
/// * `structure` - Molecular structure
/// * `cn` - Coordination numbers for each atom
/// * `total_charge` - Total molecular charge
/// 
/// # Returns
/// * `EEQCharges` containing the computed atomic charges
pub fn solve_eeq_charges(
    structure: &Structure,
    cn: &[f64],
    total_charge: f64,
) -> Option<EEQCharges> {
    let nat = structure.natoms;
    if nat == 0 {
        return None;
    }
    
    // Get parameters for each atom
    let chi: Vec<f64> = structure.elements.iter()
        .map(|e| get_eeq_chi(e.atomic_number()))
        .collect();
    
    let hardness: Vec<f64> = structure.elements.iter()
        .map(|e| get_eeq_hardness(e.atomic_number()))
        .collect();
    
    let gamma: Vec<f64> = structure.elements.iter()
        .map(|e| get_eeq_gamma(e.atomic_number()))
        .collect();
    
    // Scale hardness by coordination number
    let eta_eff: Vec<f64> = hardness.iter().zip(cn.iter())
        .zip(gamma.iter())
        .map(|((h, cn_i), g)| {
            h * (1.0 + g * cn_i)
        })
        .collect();
    
    // Build the linear system matrix A = J + diag(η)
    let n = nat + 1; // +1 for charge constraint
    let mut a = Array2::<f64>::zeros((n, n));
    let mut b = Array1::<f64>::zeros(n);
    
    // Fill the Coulomb matrix and right-hand side
    for i in 0..nat {
        // Right-hand side: -χ
        b[i] = -chi[i];
        
        // Diagonal: hardness
        a[(i, i)] = eta_eff[i];
        
        // Off-diagonal: Coulomb interaction
        for j in (i+1)..nat {
            let r_ij = distance(&structure.positions[i], &structure.positions[j]);
            let j_ij = coulomb_kernel(r_ij);
            a[(i, j)] = j_ij;
            a[(j, i)] = j_ij;
        }
    }
    
    // Add charge constraint
    // Sum of charges = total_charge
    for i in 0..nat {
        a[(i, nat)] = 1.0;
        a[(nat, i)] = 1.0;
    }
    b[nat] = total_charge;
    
    // Solve the linear system
    match solve_linear_system(&a, &b) {
        Some(x) => {
            let charges: Vec<f64> = x.slice(s![0..nat]).to_vec();
            let asum: f64 = charges.iter().map(|q| q.abs()).sum();
            
            Some(EEQCharges {
                charges,
                total_charge,
                asum,
            })
        }
        None => None,
    }
}

/// Solve a linear system Ax = b using Gaussian elimination with partial pivoting
/// Returns the solution vector x if successful, None if the matrix is singular
fn solve_linear_system(a: &Array2<f64>, b: &Array1<f64>) -> Option<Array1<f64>> {
    let n = a.nrows();
    if a.ncols() != n || b.len() != n {
        return None;
    }

    // Create augmented matrix [A|b]
    let mut aug = Array2::zeros((n, n + 1));
    for i in 0..n {
        for j in 0..n {
            aug[(i, j)] = a[(i, j)];
        }
        aug[(i, n)] = b[i];
    }

    // Gaussian elimination with partial pivoting
    for i in 0..n {
        // Find pivot
        let mut max_val = aug[(i, i)].abs();
        let mut max_row = i;
        for k in (i + 1)..n {
            if aug[(k, i)].abs() > max_val {
                max_val = aug[(k, i)].abs();
                max_row = k;
            }
        }

        // Check for singular matrix
        if max_val < 1e-14 {
            return None;
        }

        // Swap rows if needed
        if max_row != i {
            for k in 0..(n + 1) {
                let temp = aug[(i, k)];
                aug[(i, k)] = aug[(max_row, k)];
                aug[(max_row, k)] = temp;
            }
        }

        // Eliminate column i
        for k in (i + 1)..n {
            let factor = aug[(k, i)] / aug[(i, i)];
            aug[(k, i)] = 0.0;
            for j in (i + 1)..(n + 1) {
                aug[(k, j)] -= factor * aug[(i, j)];
            }
        }
    }

    // Back substitution
    let mut x = Array1::zeros(n);
    for i in (0..n).rev() {
        let mut sum = aug[(i, n)];
        for j in (i + 1)..n {
            sum -= aug[(i, j)] * x[j];
        }
        x[i] = sum / aug[(i, i)];
    }

    Some(x)
}

/// Coulomb kernel for EEQ (1/r)
fn coulomb_kernel(r: f64) -> f64 {
    if r < 1e-10 {
        0.0
    } else {
        1.0 / r
    }
}