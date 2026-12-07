use super::CompensatedSumF32;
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
