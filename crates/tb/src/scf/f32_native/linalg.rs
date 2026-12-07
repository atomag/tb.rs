#[cfg(test)]
use crate::error::{Error, Result};

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ScfSpectralOutputF32 {
    /// One ascending eigenvalue vector per logical spin channel.
    pub eigenvalues: Vec<Vec<f32>>,
    /// One row-major AO coefficient matrix per logical spin channel.
    pub coefficients: Vec<Vec<f32>>,
    /// Physical alpha and beta Aufbau occupations.
    pub occupations: [Vec<f32>; 2],
    /// One row-major AO density matrix per logical spin channel.
    pub densities: Vec<Vec<f32>>,
    /// One row-major AO energy-weighted density per logical spin channel.
    pub weighted_densities: Vec<Vec<f32>>,
    /// Optional compact shell/atom state produced in the same GPU submission.
    pub mulliken: Option<super::GxtbMullikenStateF32>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GeneralizedEigenOutputF32 {
    /// Ascending generalized eigenvalues.
    pub eigenvalues: Vec<f32>,
    /// Row-major AO coefficients satisfying `F C = S C ε`.
    pub coefficients: Vec<f32>,
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GxtbResidentDensityFockOutputF32 {
    pub(crate) fock: super::GxtbScfFockOutputF32,
    pub(crate) mulliken: super::GxtbMullikenStateF32,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct CompensatedSumF32 {
    sum: f32,
    correction: f32,
}

impl CompensatedSumF32 {
    #[inline]
    pub(super) fn add(&mut self, value: f32) {
        let updated = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.correction += (self.sum - updated) + value;
        } else {
            self.correction += (value - updated) + self.sum;
        }
        self.sum = updated;
    }

    #[inline]
    pub(super) fn total(self) -> f32 {
        self.sum + self.correction
    }
}

#[inline]
#[cfg(test)]
fn checked_len(rows: usize, cols: usize, label: &str) -> Result<usize> {
    rows.checked_mul(cols).ok_or_else(|| {
        Error::InvalidInput(format!(
            "native-f32 {label} shape ({rows},{cols}) overflows usize"
        ))
    })
}

#[inline]
#[cfg(test)]
fn validate_len(values: &[f32], rows: usize, cols: usize, label: &str) -> Result<()> {
    let expected = checked_len(rows, cols, label)?;
    if values.len() != expected {
        return Err(Error::InvalidInput(format!(
            "native-f32 {label} needs {expected} values for ({rows},{cols}), got {}",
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

/// Construct `P = Q diag(f) Qᵀ` using an occupied/frontier subspace.
#[cfg(test)]
pub(crate) fn density_from_subspace_f32(
    q: &[f32],
    occupations: &[f32],
    n: usize,
    m: usize,
) -> Result<Vec<f32>> {
    validate_len(q, n, m, "subspace Q")?;
    if occupations.len() != m || !occupations.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "native-f32 occupations need {m} finite values, got {}",
            occupations.len()
        )));
    }
    let mut density = vec![0.0; n * n];
    for row in 0..n {
        for col in row..n {
            let mut sum = 0.0;
            for orbital in 0..m {
                let weighted = q[row * m + orbital] * occupations[orbital];
                sum = weighted.mul_add(q[col * m + orbital], sum);
            }
            density[row * n + col] = sum;
            density[col * n + row] = sum;
        }
    }
    Ok(density)
}

/// Construct the analytical-gradient energy-weighted density
/// `W = Q diag(f_i * epsilon_i) Qᵀ`.
#[cfg(test)]
pub(crate) fn energy_weighted_density_from_subspace_f32(
    q: &[f32],
    occupations: &[f32],
    orbital_energies: &[f32],
    n: usize,
    m: usize,
) -> Result<Vec<f32>> {
    validate_len(q, n, m, "energy-weighted subspace Q")?;
    if occupations.len() != m
        || orbital_energies.len() != m
        || !occupations
            .iter()
            .chain(orbital_energies)
            .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "native-f32 energy-weighted density needs {m} finite occupations and orbital energies, got {} and {}",
            occupations.len(),
            orbital_energies.len()
        )));
    }
    let mut weighted_density = vec![0.0; n * n];
    for row in 0..n {
        for col in row..n {
            let mut sum = 0.0_f32;
            for orbital in 0..m {
                let weight = occupations[orbital] * orbital_energies[orbital];
                let weighted = q[row * m + orbital] * weight;
                sum = weighted.mul_add(q[col * m + orbital], sum);
            }
            weighted_density[row * n + col] = sum;
            weighted_density[col * n + row] = sum;
        }
    }
    Ok(weighted_density)
}
