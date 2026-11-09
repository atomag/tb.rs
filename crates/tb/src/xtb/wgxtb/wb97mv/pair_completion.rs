//! Experimental frozen-reference external-pair correlation completion.
//!
//! The scalar is E_g + E_MP2(P+Q) - E_MP2(P), evaluated at one native determinant.
//! The native determinant stays fixed. Occupied, retained virtual, and external
//! virtual blocks are semicanonical in the same full-exchange Gaussian Fock matrix.
//! Both correlation terms use the same occupied orbitals, energies, and integrals.
//! The block-diagonal zeroth-order Hamiltonian has no global energy-edge shift.
//! Its occupied-virtual one-body residual is removed by reference matching.
//! There is no external SCF, numerical XC grid, empirical CC weight, or Q penalty.
//! The Gaussian core and RI approximations remain part of this trial Hamiltonian.
//! Accuracy against external reference data is an open acceptance gate.
//!
//! Periodic input is rejected: the existing minimum-image Gaussian RI operator
//! does not supply a lattice-summed/Bloch Coulomb Hamiltonian.
//! MP2 and the composite subtraction: Callahan, Lange, Berkelbach,
//! J. Chem. Phys. 154, 211105 (2021), DOI 10.1063/5.0049890, Eqs. (1)-(3).

mod kernel;
mod screening;

use super::{invalid, matrix};
use crate::error::{Error, Result};
use crate::xtb::wgxtb::gaussian_integrals::EnlargedGaussianBasis;
use crate::xtb::{Gxtb, ScfOptions};
use kernel::{external_mp2, SpinSpace};
use mctc::Structure;
use nalgebra::{DMatrix, SymmetricEigen};

/// Energy and numerical diagnostics for the frozen external-pair model.
#[derive(Clone, Debug)]
pub struct PairCompletionEnergy {
    /// Native energy plus the external pair increment, in Hartree.
    pub energy_hartree: f64,
    /// Native g-xTB scalar, in Hartree.
    pub native_energy_hartree: f64,
    /// Native revD4 two-body plus ATM contribution at the frozen density.
    pub native_dispersion_hartree: f64,
    /// MP2(P+Q)-MP2(P), accumulated directly over external excitations.
    pub external_correlation_hartree: f64,
    /// Complete MP2 correlation in the selected Gaussian space.
    pub full_correlation_hartree: f64,
    /// Retained-virtual MP2 correlation using the same occupied reference.
    pub retained_correlation_hartree: f64,
    /// Lowest physical Q-to-occupied gap; zero if no occupied-Q pair exists.
    pub minimum_external_gap_hartree: f64,
    /// Maximum coefficient-space S-orthonormality error.
    pub metric_error: f64,
    /// Measured convergence flag of the native SCF.
    pub native_converged: bool,
    /// Actual iteration count reported by the native SCF.
    pub native_iterations: usize,
    /// Gaussian AO count.
    pub gaussian_dimension: usize,
    /// RI auxiliary count.
    pub auxiliary_dimension: usize,
    /// Alpha and beta occupied counts.
    pub occupied_counts: [usize; 2],
    /// Number of unique spin-orbital external double excitations.
    pub external_pairs: usize,
    /// Whether the pair interaction uses static retained-space RPA screening.
    pub retained_screening: bool,
    /// Largest eigenvalue of the positive retained polarization matrix.
    pub largest_polarization_eigenvalue: f64,
    /// Spin-resolved retained occupied-to-virtual transitions used for screening.
    pub retained_screening_transitions: usize,
}

/// Explicit one-shot pair-completion experiment, separate from default wgxtb.
pub struct PairCompletedWgxtb;

fn largest_metric_error(c: &DMatrix<f64>, s: &DMatrix<f64>) -> f64 {
    let gram = c.transpose() * s * c;
    let mut error = 0.0_f64;
    for j in 0..gram.ncols() {
        for i in 0..gram.nrows() {
            error = error.max((gram[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs());
        }
    }
    error
}

impl PairCompletedWgxtb {
    /// Evaluate an isolated, integer-occupation, zero-field native reference.
    ///
    /// The model adds an external second-order correlation increment to g-xTB.
    /// It does not claim an all-electron CCSD(T) or omegaB97M-V energy.
    /// Nonfinite or nonpositive Q-to-occupied and permitted double-excitation
    /// gaps return an explicit error. Individual retained particle-hole gaps
    /// are additionally checked by `screened_energy`.
    pub fn energy(structure: Structure, options: &ScfOptions) -> Result<PairCompletionEnergy> {
        Self::evaluate(structure, options, false)
    }

    /// Evaluate the static retained-response screened external-pair experiment.
    ///
    /// The auxiliary interaction is (I+Pi_P)^(-1), where Pi_P contains retained
    /// particle-hole transitions of both spins. No empirical damping is fitted.
    /// This static screened-interaction approximation is distinct from the full
    /// frequency-dependent RPA correlation energy; its accuracy must be measured.
    /// Every retained particle-hole gap must also be finite and positive.
    pub fn screened_energy(
        structure: Structure,
        options: &ScfOptions,
    ) -> Result<PairCompletionEnergy> {
        Self::evaluate(structure, options, true)
    }

    fn evaluate(
        structure: Structure,
        options: &ScfOptions,
        retained_screening: bool,
    ) -> Result<PairCompletionEnergy> {
        if structure.periodic != dftd4::PeriodicBoundary::None {
            return Err(Error::UnsupportedProperty(
                "pair completion requires a molecular Coulomb Hamiltonian; periodic RI is unqualified".into(),
            ));
        }
        if options
            .external_electric_field
            .is_some_and(|f| f.iter().any(|&x| x != 0.0))
        {
            return Err(invalid("pair completion requires zero external field"));
        }
        let mut model = Gxtb::default();
        if structure.num_unpaired > 0 {
            model = model.with_spin_polarization();
        }
        let mut native = model.prepare(structure)?;
        let native_result = native.energy(options)?;
        if !native_result.convergence.converged || !native_result.total.is_finite() {
            return Err(Error::Convergence(
                "pair-completion native SCF failed".into(),
            ));
        }
        let state = native
            .state()?
            .ok_or_else(|| invalid("missing native pair reference"))?
            .clone();
        if state.kt != 0.0 || !matches!(state.nspin, 1 | 2) {
            return Err(invalid(
                "pair completion requires zero-temperature integer occupations",
            ));
        }
        let native_dispersion_hartree = native.d4_summary_source(&state)?.total_energy;
        let basis = EnlargedGaussianBasis::from_native_ri_consistent(&native, &[1.0], 86)?;
        let n = basis.overlap.nrows();
        let n0 = basis.embedding.ncols();
        let nq = basis.external.ncols();
        let overlap = matrix(&basis.overlap);
        let embedding = matrix(&basis.embedding);
        let q = matrix(&basis.external);
        let mut occupied_counts = [0; 2];
        let mut native_mos = [DMatrix::zeros(n, n0), DMatrix::zeros(n, n0)];
        for spin in 0..2 {
            let source = if state.nspin == 1 { 0 } else { spin };
            let occupations = state
                .logical_occupation(source)
                .ok_or_else(|| invalid("missing pair-reference occupations"))?;
            let filled = if state.nspin == 1 { 2.0 } else { 1.0 };
            let count = occupations
                .iter()
                .filter(|&&value| (value - filled).abs() < 1e-7)
                .count();
            if occupations.len() != n0
                || occupations
                    .iter()
                    .enumerate()
                    .any(|(i, &value)| (value - if i < count { filled } else { 0.0 }).abs() > 1e-7)
                || state.coeff[source].dim() != (n0, n0)
                || state.emo[source].len() != n0
                || state.emo[source].iter().any(|v| !v.is_finite())
            {
                return Err(invalid(
                    "noninteger or noncontiguous pair-reference occupations",
                ));
            }
            occupied_counts[spin] = count;
            native_mos[spin] = &embedding * matrix(&state.coeff[source]);
        }
        let mut occupied: [DMatrix<f64>; 2] =
            std::array::from_fn(|s| native_mos[s].columns(0, occupied_counts[s]).into_owned());
        let fock = basis
            .ri
            .full_exchange_fock_from_spin_occ(&basis.hcore, &occupied);
        let mut virtuals = [DMatrix::zeros(n, 0), DMatrix::zeros(n, 0)];
        let mut occupied_energies = [Vec::new(), Vec::new()];
        let mut virtual_energies = [Vec::new(), Vec::new()];
        let mut minimum_gap = f64::INFINITY;
        let mut metric_error = 0.0_f64;
        for spin in 0..2 {
            let no = occupied_counts[spin];
            let np = n0 - no;
            let f = matrix(&fock[spin]);
            if no > 0 {
                let block = occupied[spin].transpose() * &f * &occupied[spin];
                let eigen = SymmetricEigen::new(0.5 * (&block + block.transpose()));
                occupied_energies[spin] = eigen.eigenvalues.iter().copied().collect();
                occupied[spin] = &occupied[spin] * eigen.eigenvectors;
            }
            let p_virtual = native_mos[spin].columns(no, np).into_owned();
            let rotated_p = if np > 0 {
                let block = p_virtual.transpose() * &f * &p_virtual;
                let eigen = SymmetricEigen::new(0.5 * (&block + block.transpose()));
                virtual_energies[spin] = eigen.eigenvalues.iter().copied().collect();
                p_virtual * eigen.eigenvectors
            } else {
                DMatrix::zeros(n, 0)
            };
            let q_eigen = if nq > 0 {
                let block = q.transpose() * &f * &q;
                Some(SymmetricEigen::new(0.5 * (&block + block.transpose())))
            } else {
                None
            };
            let rotated_q = q_eigen
                .as_ref()
                .map(|e| &q * &e.eigenvectors)
                .unwrap_or_else(|| DMatrix::zeros(n, 0));
            if let Some(eigen) = &q_eigen {
                virtual_energies[spin].extend(eigen.eigenvalues.iter().copied());
            }
            virtuals[spin] = DMatrix::from_fn(n, np + nq, |row, col| {
                if col < np {
                    rotated_p[(row, col)]
                } else {
                    rotated_q[(row, col - np)]
                }
            });
            let all = DMatrix::from_fn(n, n0 + nq, |row, col| {
                if col < no {
                    occupied[spin][(row, col)]
                } else {
                    virtuals[spin][(row, col - no)]
                }
            });
            metric_error = metric_error.max(largest_metric_error(&all, &overlap));
            if no > 0 && nq > 0 {
                let edge = occupied_energies[spin]
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                for &energy in &virtual_energies[spin][np..] {
                    minimum_gap = minimum_gap.min(energy - edge);
                }
            }
        }
        if !metric_error.is_finite() || metric_error > 2e-8 {
            return Err(invalid(&format!(
                "pair-completion orbital metric error {metric_error:e}"
            )));
        }
        if nq > 0
            && occupied_counts.iter().any(|&count| count > 0)
            && (!minimum_gap.is_finite() || minimum_gap <= 0.0)
        {
            return Err(invalid(&format!(
                "nonpositive physical external gap {minimum_gap:e}"
            )));
        }
        let factors = [
            basis
                .ri
                .project_occupied_virtual_pairs(&occupied[0], &virtuals[0])?,
            basis
                .ri
                .project_occupied_virtual_pairs(&occupied[1], &virtuals[1])?,
        ];
        let spins: [SpinSpace<'_>; 2] = std::array::from_fn(|s| SpinSpace {
            nocc: occupied_counts[s],
            nvir: virtuals[s].ncols(),
            nvir_p: n0 - occupied_counts[s],
            occupied_energies: &occupied_energies[s],
            virtual_energies: &virtual_energies[s],
            ri_ov: factors[s].as_slice().expect("contiguous OV factors"),
        });
        let screened = if retained_screening {
            Some(
                screening::screen_retained(&spins[0], &spins[1], basis.ri.naux_full)
                    .map_err(|message| invalid(&message))?,
            )
        } else {
            None
        };
        let selected: [SpinSpace<'_>; 2] = std::array::from_fn(|s| SpinSpace {
            ri_ov: match &screened {
                Some(value) if s == 0 => &value.alpha,
                Some(value) => &value.beta,
                None => spins[s].ri_ov,
            },
            ..spins[s]
        });
        let correction = external_mp2(&selected[0], &selected[1], basis.ri.naux_full)
            .map_err(|message| invalid(&message))?;
        Ok(PairCompletionEnergy {
            energy_hartree: native_result.total + correction.external,
            native_energy_hartree: native_result.total,
            native_dispersion_hartree,
            external_correlation_hartree: correction.external,
            full_correlation_hartree: correction.full,
            retained_correlation_hartree: correction.retained,
            minimum_external_gap_hartree: if minimum_gap.is_finite() {
                minimum_gap
            } else {
                0.0
            },
            metric_error,
            native_converged: native_result.convergence.converged,
            native_iterations: native_result.convergence.iterations,
            gaussian_dimension: n,
            auxiliary_dimension: basis.ri.naux_full,
            occupied_counts,
            external_pairs: correction.external_pairs,
            retained_screening,
            largest_polarization_eigenvalue: screened
                .as_ref()
                .map_or(0.0, |s| s.largest_polarization_eigenvalue),
            retained_screening_transitions: screened.as_ref().map_or(0, |s| s.retained_transitions),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtb::wgxtb::gaussian_integrals::{RiAoPair, RiOperator};
    use crate::xtb::ElectronicTemperature;
    use mctc::Element;
    use nalgebra::Point3;

    #[test]
    fn occupied_virtual_projection_matches_explicit_ao_sum() {
        let pairs = vec![
            RiAoPair {
                mu: 0,
                nu: 0,
                ..Default::default()
            },
            RiAoPair {
                mu: 1,
                nu: 0,
                ..Default::default()
            },
            RiAoPair {
                mu: 1,
                nu: 1,
                ..Default::default()
            },
            RiAoPair {
                mu: 2,
                nu: 0,
                ..Default::default()
            },
            RiAoPair {
                mu: 2,
                nu: 1,
                ..Default::default()
            },
            RiAoPair {
                mu: 2,
                nu: 2,
                ..Default::default()
            },
        ];
        let b = vec![
            0.5, -0.25, 0.125, 0.75, -0.5, 0.25, 0.375, 0.5, -0.125, 0.25, 0.75, -0.5,
        ];
        let ri = RiOperator {
            n: 3,
            naux_full: 2,
            sig_pairs: pairs.clone(),
            b_full: b,
            ..Default::default()
        };
        let occupied = DMatrix::from_row_slice(3, 2, &[0.2, 0.5, -0.3, 0.4, 0.7, -0.2]);
        let virtuals = DMatrix::from_row_slice(3, 2, &[0.8, -0.1, 0.6, 0.2, -0.4, 0.9]);
        let result = ri
            .project_occupied_virtual_pairs(&occupied, &virtuals)
            .unwrap();
        for i in 0..2 {
            for a in 0..2 {
                for aux in 0..2 {
                    let mut expected = 0.0;
                    for mu in 0..3 {
                        for nu in 0..3 {
                            let index = pairs
                                .iter()
                                .position(|p| {
                                    p.mu as usize == mu.max(nu) && p.nu as usize == mu.min(nu)
                                })
                                .unwrap();
                            expected += occupied[(mu, i)]
                                * virtuals[(nu, a)]
                                * f64::from(ri.b_full[index * 2 + aux]);
                        }
                    }
                    assert!((result[[i * 2 + a, aux]] - expected).abs() < 1e-14);
                }
            }
        }
    }

    #[test]
    fn screened_one_electron_has_response_without_pair_self_correlation() {
        let mut structure = Structure::new(
            vec![Element::H, Element::H],
            vec![Point3::new(0.0, 0.0, -0.7), Point3::new(0.0, 0.0, 0.7)],
        )
        .unwrap();
        structure.total_charge = 1.0;
        structure.num_unpaired = 1;
        let options = ScfOptions {
            electronic_temperature: ElectronicTemperature::Explicit(0.0),
            energy_threshold: 1e-12,
            density_threshold: 1e-10,
            ..Default::default()
        };
        let result = PairCompletedWgxtb::screened_energy(structure, &options).unwrap();
        assert!(result.retained_screening && result.retained_screening_transitions > 0);
        assert!(result.largest_polarization_eigenvalue > 1e-6);
        assert_eq!(result.external_pairs, 0);
        assert_eq!(result.external_correlation_hartree, 0.0);
        assert_eq!(result.energy_hartree, result.native_energy_hartree);
    }

    #[test]
    fn hydrogen_has_no_pair_self_correlation() {
        let mut structure = Structure::new(vec![Element::H], vec![Point3::origin()]).unwrap();
        structure.num_unpaired = 1;
        let options = ScfOptions {
            electronic_temperature: ElectronicTemperature::Explicit(0.0),
            energy_threshold: 1e-12,
            density_threshold: 1e-10,
            ..Default::default()
        };
        let result = PairCompletedWgxtb::energy(structure, &options).unwrap();
        assert_eq!(result.external_pairs, 0);
        assert_eq!(result.external_correlation_hartree, 0.0);
        assert_eq!(result.energy_hartree, result.native_energy_hartree);
        assert!(result.native_converged && result.metric_error < 2e-8);
    }
}
