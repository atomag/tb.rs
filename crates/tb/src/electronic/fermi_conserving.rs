//! Particle-conserving Fermi-Dirac occupations for physical CPU calculations.
//!
//! Solve sum_i f[(epsilon_i-mu)/kT] = N for the actual requested real N.
//! This is the canonical finite-temperature occupation condition used by
//! PySCF's scf.smearing and pbc.scf.smearing implementations. The historical
//! tblite-compatible helper in `fermi` remains a separately named contract.
//! No integer frontier substitution or post-solve rescaling is performed.
use super::ElectronicState;
use crate::error::{Error, Result};
use ndarray::{Array1, ArrayView1};

/// Residual evidence for a finite-temperature occupation solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FermiPopulationReport {
    /// Actual requested particle count for one raw spin channel.
    pub target: f64,
    /// Computed occupation sum minus the target.
    pub population_error: f64,
    /// Number of bracketed chemical-potential iterations.
    pub iterations: usize,
    /// Energy origin used to avoid a large absolute-energy cancellation.
    pub energy_reference: f64,
    /// Chemical potential relative to the origin. `None` denotes an exactly
    /// empty or full channel, whose limiting chemical potential is infinite.
    pub relative_chemical_potential: Option<f64>,
}

fn compensated(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut correction) = (0.0_f64, 0.0_f64);
    for value in values {
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + correction
}

#[inline]
fn occupation(z: f64) -> f64 {
    if z >= 0.0 {
        let e = (-z).exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + z.exp())
    }
}

/// Fill one raw spin channel, conserving a real target population.
///
/// Energies may be unsorted. The spectrum and output must have equal length.
/// The output is unchanged after invalid input or an unresolved chemical
/// potential. The returned occupations are direct Fermi-Dirac evaluations.
pub fn conserving_fermi_filling(
    target: f64,
    kt: f64,
    energies: ArrayView1<'_, f64>,
    output: &mut Array1<f64>,
) -> Result<FermiPopulationReport> {
    let n = energies.len();
    if output.len() != n
        || !target.is_finite()
        || target < 0.0
        || target > n as f64
        || !kt.is_finite()
        || kt <= 0.0
        || !energies.iter().all(|v| v.is_finite())
    {
        return Err(Error::InvalidInput(
            "invalid particle-conserving Fermi spectrum, target, temperature or output extent"
                .into(),
        ));
    }
    if n == 0 || target == 0.0 || target == n as f64 {
        output.fill(if target == 0.0 { 0.0 } else { 1.0 });
        return Ok(FermiPopulationReport {
            target,
            population_error: 0.0,
            iterations: 0,
            energy_reference: energies.first().copied().unwrap_or(0.0),
            relative_chemical_potential: None,
        });
    }
    // Pick an actual spectrum value as the origin. No sorting or AO-sized
    // auxiliary allocation is needed; the bracket is independent of ordering.
    let reference = energies[(target.floor() as usize).min(n - 1)];
    let minimum = energies.iter().copied().fold(f64::INFINITY, f64::min) - reference;
    let maximum = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max) - reference;
    let vacancy = n as f64 - target;
    let offset = kt * (target.ln() - vacancy.ln());
    let mut lower = minimum + offset;
    let mut upper = maximum + offset;
    if !lower.is_finite() || !upper.is_finite() {
        return Err(Error::Numerical(
            "Fermi chemical-potential bracket is not representable".into(),
        ));
    }
    // At the lower endpoint every occupation is <= N/n; at the upper
    // endpoint every occupation is >= N/n. Thus the exact root is bracketed.
    // The residual is an electron-count difference; its representable spacing
    // scales with N, including near-full spectra. Small N retains relative
    // accuracy rather than accepting an empty channel at an absolute floor.
    let tolerance = 8.0 * f64::EPSILON * target;
    let mut mu = 0.5 * lower + 0.5 * upper;
    let mut previous = None;
    for iteration in 1..=256 {
        let count = compensated(
            energies
                .iter()
                .map(|&e| occupation(((e - reference) - mu) / kt)),
        );
        let error = count - target;
        if !error.is_finite() {
            return Err(Error::Numerical(
                "nonfinite Fermi population residual".into(),
            ));
        }
        if error.abs() <= tolerance {
            for (value, &energy) in output.iter_mut().zip(energies.iter()) {
                *value = occupation(((energy - reference) - mu) / kt);
            }
            return Ok(FermiPopulationReport {
                target,
                population_error: error,
                iterations: iteration,
                energy_reference: reference,
                relative_chemical_potential: Some(mu),
            });
        }
        if error < 0.0 {
            lower = mu;
        } else {
            upper = mu;
        }
        let response = compensated(energies.iter().map(|&e| {
            let f = occupation(((e - reference) - mu) / kt);
            f * (1.0 - f)
        }));
        let newton = mu - error * kt / response;
        let midpoint = 0.5 * lower + 0.5 * upper;
        let next = if response > 0.0 && newton.is_finite() && newton > lower && newton < upper {
            newton
        } else {
            midpoint
        };
        if previous == Some(next.to_bits()) || next.to_bits() == mu.to_bits() {
            return Err(Error::Numerical(format!("Fermi population solve reached floating-point resolution: residual={error:e}, bound={tolerance:e}")));
        }
        previous = Some(mu.to_bits());
        mu = next;
    }
    Err(Error::Numerical(
        "Fermi chemical-potential solve exhausted its 256-step bound".into(),
    ))
}

/// Update both raw spin channels only after all requested populations solve.
/// Restricted states use the same spectrum for alpha and beta, while retaining
/// their actual individual targets and the existing raw occupation convention.
pub(crate) fn apply_conserving_fermi_occupation(
    state: &mut ElectronicState,
    kt: f64,
) -> Result<Vec<FermiPopulationReport>> {
    if !matches!(state.nspin, 1 | 2)
        || state.nel.len() != 2
        || state.focc.len() != 2
        || state.emo.len() != state.nspin
    {
        return Err(Error::InvalidInput(
            "invalid spin layout for conserving Fermi occupations".into(),
        ));
    }
    let mut outputs = state.focc.clone();
    let mut reports = Vec::with_capacity(2);
    for (spin, output) in outputs.iter_mut().enumerate() {
        let spectrum = &state.emo[if state.nspin == 1 { 0 } else { spin }];
        reports.push(conserving_fermi_filling(
            state.nel[spin],
            kt,
            spectrum.view(),
            output,
        )?);
    }
    state.focc = outputs;
    Ok(reports)
}

/// Fill the sorted ordinary-SCF spectrum with the actual zero-temperature
/// target populations. A warm restart must recompute these occupations;
/// changing kT metadata while retaining fractional thermal weights is invalid.
/// The integer part is filled and the actual fractional remainder is retained.
pub(crate) fn apply_target_aufbau_occupation(state: &mut ElectronicState) -> Result<()> {
    if !matches!(state.nspin, 1 | 2)
        || state.nel.len() != 2
        || state.focc.len() != 2
        || state.emo.len() != state.nspin
    {
        return Err(Error::InvalidInput(
            "invalid spin layout for target Aufbau occupations".into(),
        ));
    }
    for spin in 0..2 {
        let n = state.emo[if state.nspin == 1 { 0 } else { spin }].len();
        let target = state.nel[spin];
        if state.focc[spin].len() != n || !target.is_finite() || target < 0.0 || target > n as f64 {
            return Err(Error::InvalidInput(
                "invalid target or spectrum extent for Aufbau occupations".into(),
            ));
        }
    }
    for spin in 0..2 {
        let target = state.nel[spin];
        let full = target.floor() as usize;
        for (index, value) in state.focc[spin].iter_mut().enumerate() {
            *value = if index < full {
                1.0
            } else if index == full {
                target - full as f64
            } else {
                0.0
            };
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn fractional_populations_are_conserved_without_frontier_rounding() {
        let energies = array![-2.0, -0.7, -0.1, 0.1, 0.8, 2.0];
        for target in [0.125, 0.5, 1.25, 2.5, 3.75, 5.5, 6.0 - 1e-10] {
            for kt in [1e-4, 0.01, 0.1, 1.0] {
                let mut output = Array1::zeros(energies.len());
                let report =
                    conserving_fermi_filling(target, kt, energies.view(), &mut output).unwrap();
                assert!(
                    (output.sum() - target).abs() < 2e-13,
                    "{report:?} {output:?}"
                );
                assert!(output.iter().all(|v| *v >= 0.0 && *v <= 1.0));
                assert!(output.windows(2).into_iter().all(|v| v[0] >= v[1]));
                assert!(report.iterations <= 256);
            }
        }
        let (_, legacy, _) = super::super::fermi::get_fermi_filling(2.5, 0.01, &energies);
        assert!(
            (legacy.sum() - 2.5).abs() > 0.49,
            "fixture must expose the compatibility helper's rounded target"
        );
    }

    #[test]
    fn degenerate_spectrum_and_energy_origin_are_covariant() {
        let energies = array![-1.0, 0.0, 0.0, 0.0, 1.0];
        let mut original = Array1::zeros(5);
        let report = conserving_fermi_filling(2.5, 0.1, energies.view(), &mut original).unwrap();
        assert!((original[1] - 0.5).abs() < 1e-14);
        assert_eq!(original[1], original[2]);
        assert_eq!(original[2], original[3]);
        let permuted = array![1.0, 0.0, -1.0, 0.0, 0.0] + 1024.0;
        let mut shifted = Array1::zeros(5);
        let translated = conserving_fermi_filling(2.5, 0.1, permuted.view(), &mut shifted).unwrap();
        for (i, j) in [4, 1, 0, 2, 3].into_iter().enumerate() {
            assert!((shifted[i] - original[j]).abs() < 1e-14);
        }
        let mu = report.energy_reference + report.relative_chemical_potential.unwrap();
        let shifted_mu =
            translated.energy_reference + translated.relative_chemical_potential.unwrap();
        assert!((shifted_mu - mu - 1024.0).abs() < 1e-12);
    }

    #[test]
    fn cooling_rebuilds_aufbau_and_invalid_spin_target_is_transactional() {
        use crate::basis::BasisSet;
        use mctc::io::{Element, Structure};
        use nalgebra::Point3;
        let structure = Structure::new(
            vec![Element::Hydrogen; 2],
            vec![Point3::origin(), Point3::new(2.0, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut state = ElectronicState::new(&basis, &structure).unwrap();
        state.initialize_occupation(2, 1);
        state.emo[0] = array![-0.1, 0.1];
        state.focc = vec![Array1::zeros(2); 2];
        state.nel = vec![0.75, 0.75];
        apply_conserving_fermi_occupation(&mut state, 0.1).unwrap();
        assert!(state.focc[0][1] > 0.05);
        apply_target_aufbau_occupation(&mut state).unwrap();
        assert_eq!(state.focc, vec![array![0.75, 0.0], array![0.75, 0.0]]);
        let before = state.focc.clone();
        state.nel[1] = 3.0;
        assert!(apply_target_aufbau_occupation(&mut state).is_err());
        assert_eq!(state.focc, before);
        assert!(apply_conserving_fermi_occupation(&mut state, 0.1).is_err());
        assert_eq!(state.focc, before);
    }

    #[test]
    fn empty_full_and_invalid_targets_preserve_explicit_semantics() {
        let energies = array![-1.0, 0.0, 1.0];
        let mut output = array![0.2, 0.3, 0.4];
        for target in [-1.0, 3.1, f64::NAN, f64::INFINITY] {
            assert!(conserving_fermi_filling(target, 0.1, energies.view(), &mut output).is_err());
            assert_eq!(output, array![0.2, 0.3, 0.4]);
        }
        for kt in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            assert!(conserving_fermi_filling(1.0, kt, energies.view(), &mut output).is_err());
            assert_eq!(output, array![0.2, 0.3, 0.4]);
        }
        for target in [0.0, 3.0] {
            let report =
                conserving_fermi_filling(target, 0.1, energies.view(), &mut output).unwrap();
            assert_eq!(output.sum(), target);
            assert!(report.relative_chemical_potential.is_none());
        }
    }
}
