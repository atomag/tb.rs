//! Charge-conserving independent-particle response for metallic revgxtb models.
//!
//! For `D = multiplicity * f((F-mu)/kT)`, off-diagonal response uses the
//! divided difference of the Fermi function. The diagonal uses its derivative.
//! A common chemical-potential response enforces the weighted electron count.
//! Hartree/XC/exchange screening must be supplied separately; this is chi_0.
use crate::error::{Error, Result};

/// Prepared Fermi susceptibility in the orthonormal eigenbasis of each k block.
#[derive(Debug, Clone)]
pub struct FermiResponse {
    blocks: Vec<(usize, usize, f64)>,
    kernel: Vec<f64>,
    chemical_potential: f64,
    electron_count: f64,
    trace_derivative: f64,
}

/// Conserved trace and chemical-potential response to one perturbation.
#[derive(Debug, Clone, Copy)]
pub struct FermiResponseResult {
    /// Change in the common chemical potential, in Hartree.
    pub chemical_potential_shift_hartree: f64,
    /// Weighted change in electron count; zero up to roundoff.
    pub electron_number_response: f64,
    /// One half of the weighted contraction Tr(delta_F delta_D), in Hartree.
    pub quadratic_free_energy_hartree: f64,
}

fn fermi(x: f64) -> (f64, f64) {
    if x >= 0.0 {
        let a = (-x).exp();
        (a / (1.0 + a), 1.0 / (1.0 + a))
    } else {
        let a = x.exp();
        (1.0 / (1.0 + a), a / (1.0 + a))
    }
}

fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut correction = 0.0;
    for value in values {
        let adjusted = value - correction;
        let next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
    }
    sum
}

impl FermiResponse {
    /// Prepare susceptibility at a specified positive kT and fixed electron count.
    ///
    /// Energies are Hartree. `weights` describe k integration, with explicit spin
    /// multiplicity 1 or 2. Separate spin blocks can use multiplicity 1.
    /// The common Fermi level is solved from all blocks. Zero-temperature and
    /// numerically unresolved thermal trace response return explicit errors.
    pub fn new(
        energies: &[Vec<f64>],
        weights: &[f64],
        electrons: f64,
        kt: f64,
        multiplicity: usize,
    ) -> Result<Self> {
        if energies.is_empty()
            || energies.len() != weights.len()
            || !kt.is_finite()
            || kt <= 0.0
            || !matches!(multiplicity, 1 | 2)
            || weights.iter().any(|w| !w.is_finite() || *w <= 0.0)
            || energies
                .iter()
                .any(|e| e.is_empty() || e.iter().any(|v| !v.is_finite()))
        {
            return Err(Error::InvalidInput(
                "revgxtb: invalid Fermi response inputs".into(),
            ));
        }
        let mult = multiplicity as f64;
        let capacity: f64 = energies
            .iter()
            .zip(weights)
            .map(|(e, w)| e.len() as f64 * w * mult)
            .sum();
        if !capacity.is_finite()
            || !electrons.is_finite()
            || electrons <= 0.0
            || electrons >= capacity
        {
            return Err(Error::InvalidInput(
                "revgxtb: electron count outside thermal band space".into(),
            ));
        }
        let minimum = energies
            .iter()
            .flatten()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let maximum = energies
            .iter()
            .flatten()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mut lo = minimum - 64.0 * kt;
        let mut hi = maximum + 64.0 * kt;
        if !lo.is_finite() || !hi.is_finite() {
            return Err(Error::Numerical(
                "revgxtb: thermal energy range overflow".into(),
            ));
        }
        let number = |mu: f64| -> f64 {
            energies
                .iter()
                .zip(weights)
                .map(|(e, w)| w * mult * e.iter().map(|v| fermi((*v - mu) / kt).0).sum::<f64>())
                .sum()
        };
        if number(lo) > electrons || number(hi) < electrons {
            return Err(Error::Numerical(
                "revgxtb: unresolved Fermi-level bracket".into(),
            ));
        }
        for _ in 0..100 {
            let mu = 0.5 * lo + 0.5 * hi;
            if number(mu) < electrons {
                lo = mu;
            } else {
                hi = mu;
            }
        }
        // Once the occupied reference set is known, avoid subtracting an
        // almost integer electron count. Small holes must retain their digits.
        let reference_mu = 0.5 * lo + 0.5 * hi;
        let baseline = compensated_sum(
            energies
                .iter()
                .zip(weights)
                .map(|(e, w)| e.iter().filter(|v| **v < reference_mu).count() as f64 * w * mult),
        );
        let balance = |mu: f64| -> f64 {
            baseline - electrons
                + compensated_sum(energies.iter().zip(weights).map(|(e, w)| {
                    w * mult
                        * compensated_sum(e.iter().map(|v| {
                            let (f, hole) = fermi((*v - mu) / kt);
                            if *v < reference_mu { -hole } else { f }
                        }))
                }))
        };
        lo = minimum - 64.0 * kt;
        hi = maximum + 64.0 * kt;
        for _ in 0..100 {
            let trial = 0.5 * lo + 0.5 * hi;
            if balance(trial) < 0.0 {
                lo = trial;
            } else {
                hi = trial;
            }
        }
        let mu = 0.5 * lo + 0.5 * hi;
        let actual = electrons + balance(mu);
        if (actual - electrons).abs() > 1e-11 * electrons.max(1.0) {
            return Err(Error::Numerical(
                "revgxtb: Fermi-level electron-count mismatch".into(),
            ));
        }
        let mut kernel = Vec::new();
        let mut blocks = Vec::new();
        let mut trace_derivative = 0.0;
        for (e, &weight) in energies.iter().zip(weights) {
            let n = e.len();
            let offset = kernel.len();
            let size = n
                .checked_mul(n)
                .and_then(|v| v.checked_add(offset))
                .ok_or_else(|| {
                    Error::InvalidInput("revgxtb: response dimension overflow".into())
                })?;
            kernel.resize(size, 0.0);
            blocks.push((offset, n, weight));
            let occ: Vec<_> = e.iter().map(|v| fermi((*v - mu) / kt)).collect();
            for i in 0..n {
                for j in 0..=i {
                    let (low, high) = if e[i] <= e[j] { (i, j) } else { (j, i) };
                    let difference = e[high] - e[low];
                    // exp_m1 retains the small-gap limit without cancellation.
                    let value = if difference == 0.0 {
                        -mult * occ[i].0 * occ[i].1 / kt
                    } else {
                        -mult * occ[low].0 * occ[high].1 * (-(-difference / kt).exp_m1())
                            / difference
                    };
                    if !value.is_finite() {
                        return Err(Error::Numerical(
                            "revgxtb: nonfinite Fermi divided difference".into(),
                        ));
                    }
                    kernel[offset + i * n + j] = value;
                    kernel[offset + j * n + i] = value;
                }
                trace_derivative += weight * kernel[offset + i * n + i];
            }
        }
        if !trace_derivative.is_finite() || trace_derivative >= 0.0 {
            return Err(Error::Numerical(
                "revgxtb: no resolved thermal occupation response".into(),
            ));
        }
        Ok(Self {
            blocks,
            kernel,
            chemical_potential: mu,
            electron_count: actual,
            trace_derivative,
        })
    }

    /// Common Fermi level in Hartree.
    pub fn chemical_potential(&self) -> f64 {
        self.chemical_potential
    }
    /// Electron count reproduced by the prepared Fermi level.
    pub fn electron_count(&self) -> f64 {
        self.electron_count
    }
    /// Length of each flattened real/imaginary matrix buffer.
    pub fn matrix_len(&self) -> usize {
        self.kernel.len()
    }

    /// Apply chi_0 at fixed total electron number, with no internal allocation.
    ///
    /// Matrices are row-major k blocks concatenated in construction order.
    /// Input perturbations must be Hermitian; roundoff-sized asymmetry is
    /// symmetrized. Outputs are spin-multiplicity-weighted density responses.
    pub fn apply(
        &self,
        real: &[f64],
        imag: &[f64],
        out_real: &mut [f64],
        out_imag: &mut [f64],
    ) -> Result<FermiResponseResult> {
        let size = self.matrix_len();
        if [real.len(), imag.len(), out_real.len(), out_imag.len()]
            .iter()
            .any(|n| *n != size)
            || real.iter().chain(imag).any(|v| !v.is_finite())
        {
            return Err(Error::InvalidInput(
                "revgxtb: invalid Fermi perturbation dimensions/data".into(),
            ));
        }
        let scale = real
            .iter()
            .chain(imag)
            .map(|v| v.abs())
            .fold(1.0_f64, f64::max);
        let mut trace_drive = 0.0;
        for &(offset, n, weight) in &self.blocks {
            for i in 0..n {
                if imag[offset + i * n + i].abs() > 1e-12 * scale {
                    return Err(Error::InvalidInput(
                        "revgxtb: imaginary Hermitian diagonal".into(),
                    ));
                }
                trace_drive += weight * self.kernel[offset + i * n + i] * real[offset + i * n + i];
                for j in 0..i {
                    let ij = offset + i * n + j;
                    let ji = offset + j * n + i;
                    if (real[ij] - real[ji]).abs() > 1e-12 * scale
                        || (imag[ij] + imag[ji]).abs() > 1e-12 * scale
                    {
                        return Err(Error::InvalidInput(
                            "revgxtb: non-Hermitian Fermi perturbation".into(),
                        ));
                    }
                }
            }
        }
        let delta_mu = trace_drive / self.trace_derivative;
        let mut number = 0.0;
        let mut quadratic = 0.0;
        for &(offset, n, weight) in &self.blocks {
            for i in 0..n {
                for j in 0..n {
                    let ij = offset + i * n + j;
                    let ji = offset + j * n + i;
                    let hreal = 0.5 * real[ij] + 0.5 * real[ji];
                    let himag = 0.5 * imag[ij] - 0.5 * imag[ji];
                    out_real[ij] = self.kernel[ij] * (hreal - if i == j { delta_mu } else { 0.0 });
                    out_imag[ij] = self.kernel[ij] * himag;
                    quadratic += 0.5 * weight * (hreal * out_real[ij] + himag * out_imag[ij]);
                }
                number += weight * out_real[offset + i * n + i];
            }
        }
        if !delta_mu.is_finite()
            || !quadratic.is_finite()
            || !number.is_finite()
            || out_real
                .iter()
                .chain(out_imag.iter())
                .any(|v| !v.is_finite())
        {
            return Err(Error::Numerical(
                "revgxtb: nonfinite thermal response".into(),
            ));
        }
        Ok(FermiResponseResult {
            chemical_potential_shift_hartree: delta_mu,
            electron_number_response: number,
            quadratic_free_energy_hartree: quadratic,
        })
    }
}
