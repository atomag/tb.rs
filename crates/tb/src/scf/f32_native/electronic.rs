use super::{matmul_f32, trace_product_f32, CompensatedSumF32};
use crate::error::{Error, Result};

/// Atom-resolved cumulative multipoles in the component order
/// `(xx, yy, zz, xy, xz, yz)` for the traceless quadrupole.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AtomicMultipolesF32 {
    pub charge: Vec<f32>,
    pub dipole: Vec<[f32; 3]>,
    pub quadrupole: Vec<[f32; 6]>,
}

fn require_len(values: &[f32], expected: usize, label: &str) -> Result<()> {
    if values.len() != expected {
        return Err(Error::InvalidInput(format!(
            "native-f32 {label} needs {expected} values, got {}",
            values.len()
        )));
    }
    if !values.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "native-f32 {label} contains a non-finite value"
        )));
    }
    Ok(())
}

/// Project a density matrix into atom-centered Mulliken charge and multipoles.
///
/// Dipole and quadrupole integral components are component-major. Each matrix
/// component uses row-major `(lambda, kappa)` indexing, matching the CAMM sums
/// `P[kappa,lambda] I[lambda,kappa,A]`.
pub(crate) fn mulliken_atomic_multipoles_f32(
    density: &[f32],
    overlap: &[f32],
    dipole_integrals: &[f32],
    quadrupole_integrals: &[f32],
    ao_to_atom: &[u32],
    reference_charge: &[f32],
    n: usize,
) -> Result<AtomicMultipolesF32> {
    let square = n.checked_mul(n).ok_or_else(|| {
        Error::InvalidInput("native-f32 Mulliken AO dimension overflows usize".to_string())
    })?;
    require_len(density, square, "Mulliken density")?;
    require_len(overlap, square, "Mulliken overlap")?;
    require_len(dipole_integrals, 3 * square, "Mulliken dipole integrals")?;
    require_len(
        quadrupole_integrals,
        6 * square,
        "Mulliken quadrupole integrals",
    )?;
    if ao_to_atom.len() != n {
        return Err(Error::InvalidInput(format!(
            "native-f32 AO-to-atom map needs {n} entries, got {}",
            ao_to_atom.len()
        )));
    }
    if !reference_charge.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "native-f32 reference charges contain a non-finite value".to_string(),
        ));
    }

    let nat = reference_charge.len();
    let mut population = vec![CompensatedSumF32::default(); nat];
    let mut dipole = vec![[CompensatedSumF32::default(); 3]; nat];
    let mut theta = vec![[CompensatedSumF32::default(); 6]; nat];

    for kappa in 0..n {
        let atom = usize::try_from(ao_to_atom[kappa]).map_err(|_| {
            Error::InvalidInput(format!(
                "native-f32 AO {kappa} atom index does not fit usize"
            ))
        })?;
        if atom >= nat {
            return Err(Error::InvalidInput(format!(
                "native-f32 AO {kappa} maps to atom {atom}, but only {nat} reference charges exist"
            )));
        }
        for lambda in 0..n {
            let density_value = density[kappa * n + lambda];
            let transposed_index = lambda * n + kappa;
            population[atom].add(density_value * overlap[transposed_index]);
            for component in 0..3 {
                dipole[atom][component]
                    .add(-density_value * dipole_integrals[component * square + transposed_index]);
            }
            for component in 0..6 {
                theta[atom][component].add(
                    -density_value * quadrupole_integrals[component * square + transposed_index],
                );
            }
        }
    }

    let mut charge = reference_charge.to_vec();
    let mut dipole_output = vec![[0.0; 3]; nat];
    let mut quadrupole_output = vec![[0.0; 6]; nat];
    for atom in 0..nat {
        charge[atom] -= population[atom].total();
        for component in 0..3 {
            dipole_output[atom][component] = dipole[atom][component].total();
        }
        let raw = theta[atom].map(CompensatedSumF32::total);
        let trace = raw[0] + raw[1] + raw[2];
        quadrupole_output[atom] = [
            1.5 * raw[0] - 0.5 * trace,
            1.5 * raw[1] - 0.5 * trace,
            1.5 * raw[2] - 0.5 * trace,
            1.5 * raw[3],
            1.5 * raw[4],
            1.5 * raw[5],
        ];
    }

    Ok(AtomicMultipolesF32 {
        charge,
        dipole: dipole_output,
        quadrupole: quadrupole_output,
    })
}

/// Generic shell/atom SCC potential contraction in native `f32`.
///
/// Model-specific builders supply the dense response kernel and local
/// first/second/third-order coefficients. Setting any local coefficient to zero
/// removes that order without changing this contraction.
pub(crate) fn scc_potential_f32(
    response: &[f32],
    charge: &[f32],
    linear: &[f32],
    quadratic: &[f32],
    cubic: &[f32],
) -> Result<Vec<f32>> {
    let count = charge.len();
    require_len(response, count * count, "SCC response")?;
    for (label, values) in [
        ("SCC charge", charge),
        ("SCC linear", linear),
        ("SCC quadratic", quadratic),
        ("SCC cubic", cubic),
    ] {
        require_len(values, count, label)?;
    }

    let mut potential = vec![0.0; count];
    for row in 0..count {
        let q = charge[row];
        let mut value = linear[row] + quadratic[row] * q * q + cubic[row] * q * q * q;
        for col in 0..count {
            value = response[row * count + col].mul_add(charge[col], value);
        }
        potential[row] = value;
    }
    Ok(potential)
}

/// Lower overlap, dipole, and quadrupole potentials into an AO Fock matrix.
///
/// This is the native-f32 form of the CAMM Fock decomposition
/// `0.5 * [S(VS_A+VS_B) + D·(VD_A+VD_B) + Q:(VQ_A+VQ_B)]`.
pub(crate) fn multipole_fock_f32(
    h0: &[f32],
    overlap: &[f32],
    dipole_integrals: &[f32],
    quadrupole_integrals: &[f32],
    ao_to_atom: &[u32],
    scalar_potential: &[f32],
    dipole_potential: &[[f32; 3]],
    quadrupole_potential: &[[f32; 6]],
    n: usize,
) -> Result<Vec<f32>> {
    let square = n.checked_mul(n).ok_or_else(|| {
        Error::InvalidInput("native-f32 multipole Fock dimension overflows usize".to_string())
    })?;
    require_len(h0, square, "multipole Fock H0")?;
    require_len(overlap, square, "multipole Fock overlap")?;
    require_len(
        dipole_integrals,
        3 * square,
        "multipole Fock dipole integrals",
    )?;
    require_len(
        quadrupole_integrals,
        6 * square,
        "multipole Fock quadrupole integrals",
    )?;
    if ao_to_atom.len() != n {
        return Err(Error::InvalidInput(format!(
            "native-f32 multipole Fock AO map needs {n} entries, got {}",
            ao_to_atom.len()
        )));
    }
    let nat = scalar_potential.len();
    if dipole_potential.len() != nat || quadrupole_potential.len() != nat {
        return Err(Error::InvalidInput(format!(
            "native-f32 multipole potential atom counts differ: scalar={nat}, dipole={}, quadrupole={}",
            dipole_potential.len(),
            quadrupole_potential.len()
        )));
    }
    if !scalar_potential.iter().all(|value| value.is_finite())
        || !dipole_potential
            .iter()
            .flatten()
            .chain(quadrupole_potential.iter().flatten())
            .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(
            "native-f32 multipole potential contains a non-finite value".to_string(),
        ));
    }

    let mut fock = h0.to_vec();
    for row in 0..n {
        let atom_row = usize::try_from(ao_to_atom[row]).map_err(|_| {
            Error::InvalidInput(format!(
                "native-f32 multipole Fock AO {row} atom index does not fit usize"
            ))
        })?;
        if atom_row >= nat {
            return Err(Error::InvalidInput(format!(
                "native-f32 multipole Fock AO {row} maps to atom {atom_row}, atom count is {nat}"
            )));
        }
        for col in 0..n {
            let atom_col = usize::try_from(ao_to_atom[col]).map_err(|_| {
                Error::InvalidInput(format!(
                    "native-f32 multipole Fock AO {col} atom index does not fit usize"
                ))
            })?;
            if atom_col >= nat {
                return Err(Error::InvalidInput(format!(
                    "native-f32 multipole Fock AO {col} maps to atom {atom_col}, atom count is {nat}"
                )));
            }
            let index = row * n + col;
            let mut contribution =
                overlap[index] * (scalar_potential[atom_row] + scalar_potential[atom_col]);
            for component in 0..3 {
                contribution += dipole_integrals[component * square + index]
                    * (dipole_potential[atom_row][component]
                        + dipole_potential[atom_col][component]);
            }
            for component in 0..6 {
                contribution += quadrupole_integrals[component * square + index]
                    * (quadrupole_potential[atom_row][component]
                        + quadrupole_potential[atom_col][component]);
            }
            fock[index] += 0.5 * contribution;
        }
    }
    Ok(fock)
}

pub(crate) fn hadamard_f32(lhs: &[f32], rhs: &[f32]) -> Result<Vec<f32>> {
    if lhs.len() != rhs.len() {
        return Err(Error::InvalidInput(format!(
            "native-f32 Hadamard length mismatch: lhs={}, rhs={}",
            lhs.len(),
            rhs.len()
        )));
    }
    if !lhs.iter().chain(rhs.iter()).all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(
            "native-f32 Hadamard input contains a non-finite value".to_string(),
        ));
    }
    Ok(lhs.iter().zip(rhs).map(|(&a, &b)| a * b).collect())
}

/// Evaluate the exact paper-defined dense g-xTB MFX Eq. 153 contraction.
pub(crate) fn mfx_fock_eq153_f32(
    overlap: &[f32],
    density: &[f32],
    gamma: &[f32],
    n: usize,
) -> Result<Vec<f32>> {
    let square = n.checked_mul(n).ok_or_else(|| {
        Error::InvalidInput("native-f32 MFX dimension overflows usize".to_string())
    })?;
    require_len(overlap, square, "MFX overlap")?;
    require_len(density, square, "MFX density")?;
    require_len(gamma, square, "MFX gamma")?;

    let sp = matmul_f32(overlap, n, n, density, n)?;
    let ps = matmul_f32(density, n, n, overlap, n)?;
    let sps = matmul_f32(&sp, n, n, overlap, n)?;

    let term_a_source = hadamard_f32(gamma, &sp)?;
    let term_a = matmul_f32(&term_a_source, n, n, overlap, n)?;
    let term_b = hadamard_f32(gamma, &sps)?;

    let term_c_source = hadamard_f32(gamma, density)?;
    let term_c_left = matmul_f32(overlap, n, n, &term_c_source, n)?;
    let term_c = matmul_f32(&term_c_left, n, n, overlap, n)?;

    let term_d_source = hadamard_f32(&ps, gamma)?;
    let term_d = matmul_f32(overlap, n, n, &term_d_source, n)?;

    Ok((0..square)
        .map(|index| -0.125 * (term_a[index] + term_b[index] + term_c[index] + term_d[index]))
        .collect())
}

pub(crate) fn mfx_energy_from_fock_f32(fock: &[f32], density: &[f32], n: usize) -> Result<f32> {
    Ok(0.5 * trace_product_f32(fock, density, n)?)
}
