//! Explicit uniform Gamma-centered sampling through a Born-von Karman cell.
//!
//! This route solves one joint supercell electronic problem. It never averages
//! independent nonlinear SCF solutions at separate k points. The corresponding
//! primitive grid contains k_i=m_i/n_i. Translation invariance of the accepted
//! density is checked before reporting primitive-cell quantities. This is the
//! full-supercell reference route, rather than a small complex Bloch-block solver.
//! See pyscf.org/user/pbc.html and pyscf.pbc.tools.k2gamma for the unitary
//! supercell/Bloch relation. A qualified sampled root gives no mesh-convergence
//! or global-ground-state certificate.
#![deny(missing_docs)]

mod phase;
pub use phase::GxtbPhaseTranslationCheck;

use super::{CpuRootCertificate, Gxtb, GxtbCpuRootSearch};
use crate::error::{Error, Result};
use crate::scf::guess::reference_electron_occupation;
use crate::xtb::{GradientResult, ScfOptions};
use mctc::io::{Lattice, PeriodicBoundary, Structure};
use ndarray::{Array2, ArrayView2, Axis};

/// Immutable mapping between a physical input cell and its explicit sampling cell.
#[derive(Debug, Clone)]
pub struct GxtbPeriodicSampling {
    input: Structure,
    supercell: Structure,
    mesh: [usize; 3],
    copies: usize,
}

/// Observables of one qualified, translation-invariant sampled electronic root.
/// All units remain native Hartree and Bohr. Every energy normalization is explicit.
#[derive(Debug)]
pub struct GxtbSampledResult {
    /// Uniform grid dimensions, including Gamma.
    pub mesh: [usize; 3],
    /// Actual number of input cells in the jointly solved electronic system.
    pub cell_count: usize,
    /// Extensive supercell energy and derivatives, unchanged from the native owner.
    pub supercell: GradientResult,
    /// Electronic energy divided by the number of input cells, in Hartree.
    pub energy_per_input_cell: f64,
    /// Derivative of the per-cell energy under a displacement repeated in every cell.
    pub gradient_per_input_cell: Array2<f64>,
    /// Extensive deformation derivative divided by cell count, in Hartree.
    pub deformation_derivative_per_input_cell: Option<Array2<f64>>,
    /// Actual alpha and beta electron populations per input cell, without rounding.
    pub electrons_per_input_cell: [f64; 2],
    /// Largest raw AO-density difference under input-cell translation generators.
    pub density_translation_error: f64,
    /// Largest overlap difference under the same generators.
    pub overlap_translation_error: f64,
    /// Independent local electronic-root certificate for the supercell.
    pub certificate: CpuRootCertificate,
}

impl GxtbPeriodicSampling {
    /// Expand a bulk cell with an explicitly declared TOTAL supercell spin excess.
    ///
    /// `total_unpaired` means N_alpha-N_beta in the entire Born-von Karman cell.
    /// Choosing zero for an odd-electron cell is rejected during preparation;
    /// the backend's automatic odd-electron spin is never silently substituted.
    /// The caller supplies an atom limit before any large allocation occurs.
    pub fn new(
        input: &Structure,
        mesh: [usize; 3],
        total_unpaired: usize,
        atom_limit: usize,
    ) -> Result<Self> {
        if input.periodic != PeriodicBoundary::Bulk
            || input.natoms == 0
            || input.natoms != input.elements.len()
            || input.natoms != input.positions.len()
            || !input.total_charge.is_finite()
        {
            return Err(Error::InvalidInput(
                "g-xTB sampling requires a finite nonempty bulk cell".into(),
            ));
        }
        let copies = mesh
            .iter()
            .try_fold(1usize, |n, &m| if m == 0 { None } else { n.checked_mul(m) })
            .ok_or_else(|| {
                Error::InvalidInput("sampling mesh must be positive and fit usize".into())
            })?;
        let natoms = input
            .natoms
            .checked_mul(copies)
            .ok_or_else(|| Error::InvalidInput("sampling atom count overflow".into()))?;
        if natoms > atom_limit {
            return Err(Error::InvalidInput(format!(
                "sampling requires {natoms} atoms, above the explicit limit {atom_limit}"
            )));
        }
        let input = input.central_cell_canonicalized()?;
        let lattice = input
            .lattice
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("sampling cell lacks a lattice".into()))?;
        if !lattice.vectors.iter().all(|x| x.is_finite()) {
            return Err(Error::InvalidInput(
                "sampling lattice must be finite".into(),
            ));
        }
        let mut supercell = input.clone();
        supercell.elements = Vec::with_capacity(natoms);
        supercell.positions = Vec::with_capacity(natoms);
        for x in 0..mesh[0] {
            for y in 0..mesh[1] {
                for z in 0..mesh[2] {
                    let shift = lattice.vectors.column(0) * (x as f64)
                        + lattice.vectors.column(1) * (y as f64)
                        + lattice.vectors.column(2) * (z as f64);
                    supercell.elements.extend_from_slice(&input.elements);
                    supercell
                        .positions
                        .extend(input.positions.iter().map(|p| p + shift));
                }
            }
        }
        let mut vectors = lattice.vectors;
        for (axis, &count) in mesh.iter().enumerate() {
            vectors.set_column(axis, &(vectors.column(axis) * (count as f64)));
        }
        supercell.lattice = Some(Lattice::new(vectors));
        supercell.natoms = natoms;
        supercell.total_charge = input.total_charge * (copies as f64);
        supercell.num_unpaired = total_unpaired;
        if !supercell.total_charge.is_finite() {
            return Err(Error::InvalidInput("sampling total charge overflow".into()));
        }
        Ok(Self {
            input,
            supercell,
            mesh,
            copies,
        })
    }

    /// Physical input cell, with positions in its central cell.
    pub fn input_cell(&self) -> &Structure {
        &self.input
    }
    /// Actual jointly solved supercell; its spin excess is explicit.
    pub fn supercell(&self) -> &Structure {
        &self.supercell
    }
    /// Gamma-centered uniform grid dimensions.
    pub fn mesh(&self) -> [usize; 3] {
        self.mesh
    }
    /// Number of physical input cells in the supercell.
    pub fn cell_count(&self) -> usize {
        self.copies
    }

    /// Repeat a declared per-input-atom initial magnetic hypothesis without scaling it.
    pub fn repeat_initial_moments(&self, moments: &[f64]) -> Result<Vec<f64>> {
        if moments.len() != self.input.natoms || !moments.iter().all(|x| x.is_finite()) {
            return Err(Error::InvalidInput(
                "sampling moments must contain one finite value per input atom".into(),
            ));
        }
        Ok(moments.repeat(self.copies))
    }

    /// Prepare a strict zero-temperature CPU root search with explicit populations.
    ///
    /// Initial magnetic moments in `options`, when supplied, describe the expanded
    /// cell. No root exploration or extra SCF work starts in this method.
    pub fn prepare(&self, method: Gxtb, options: ScfOptions) -> Result<GxtbCpuRootSearch> {
        let search = GxtbCpuRootSearch::new_coherent(method, self.supercell.clone(), options)?;
        let calc = search.calculation();
        let electrons = reference_electron_occupation(calc.h0(), calc.basis(), calc.structure());
        let rounded = electrons.round();
        if !electrons.is_finite()
            || electrons < 0.0
            || (electrons - rounded).abs() > 1e-6
            || rounded > (usize::MAX as f64)
        {
            return Err(Error::InvalidInput("zero-temperature sampled root requires an integer electron sector; raw populations are retained".into()));
        }
        let electrons = rounded as usize;
        let spin = self.supercell.num_unpaired;
        if spin > electrons || (electrons - spin) % 2 != 0 {
            return Err(Error::InvalidInput(format!("explicit sampling spin {spin} is incompatible with {electrons} electrons; choose the physical supercell population sector")));
        }
        Ok(search)
    }

    /// Validate the SAME sampled root and reduce its derivatives to input-cell units.
    ///
    /// `translation_tolerance` bounds raw AO matrix differences. It is independent
    /// of the electronic certificate and does not estimate a voltage error.
    /// Broken-translation states must be treated as a distinct physical phase.
    pub fn finish(
        &self,
        search: &mut GxtbCpuRootSearch,
        polishing_cycles: usize,
        translation_tolerance: f64,
    ) -> Result<GxtbSampledResult> {
        if !translation_tolerance.is_finite() || translation_tolerance <= 0.0 {
            return Err(Error::InvalidInput(
                "sampling translation tolerance must be finite and positive".into(),
            ));
        }
        let actual = search.calculation().structure();
        if actual.natoms != self.supercell.natoms
            || actual.elements != self.supercell.elements
            || actual.positions != self.supercell.positions
            || actual.periodic != PeriodicBoundary::Bulk
            || actual.total_charge.to_bits() != self.supercell.total_charge.to_bits()
            || actual.num_unpaired != self.supercell.num_unpaired
            || actual.lattice.as_ref().map(|l| l.vectors)
                != self.supercell.lattice.as_ref().map(|l| l.vectors)
        {
            return Err(Error::InvalidInput(
                "sampled root belongs to another geometry or population context".into(),
            ));
        }
        let result = search.qualified_gradient_with_polish(polishing_cycles)?;
        let calc = search.calculation();
        let state = calc
            .state()?
            .ok_or_else(|| Error::InvalidInput("sampled state is absent".into()))?;
        if state.nel.len() != 2
            || (state.nel[0] - state.nel[1] - self.supercell.num_unpaired as f64).abs() > 1e-8
        {
            return Err(Error::Numerical(
                "sampled root changed the declared alpha/beta population sector".into(),
            ));
        }
        let overlap_error = self.translation_error(calc.overlap()?.view())?;
        let mut density_error = 0.0_f64;
        for density in state.density.iter().take(state.nspin) {
            density_error = density_error.max(self.translation_error(density.view())?);
        }
        if overlap_error > translation_tolerance || density_error > translation_tolerance {
            return Err(Error::Numerical(format!("sampled root breaks input-cell translation symmetry: overlap={overlap_error:e}, density={density_error:e}; treat it as a separate supercell state")));
        }
        if result.gradient.dim() != (self.supercell.natoms, 3) {
            return Err(Error::Numerical(
                "sampled gradient has an invalid extent".into(),
            ));
        }
        let normalization = 1.0 / (self.copies as f64);
        let mut gradient = Array2::<f64>::zeros((self.input.natoms, 3));
        for image in result.gradient.axis_chunks_iter(Axis(0), self.input.natoms) {
            gradient += &image;
        }
        gradient.mapv_inplace(|v| v * normalization);
        let deformation = result
            .deformation_derivative
            .as_ref()
            .map(|a| a * normalization);
        Ok(GxtbSampledResult {
            mesh: self.mesh,
            cell_count: self.copies,
            energy_per_input_cell: result.energy.total * normalization,
            gradient_per_input_cell: gradient,
            deformation_derivative_per_input_cell: deformation,
            electrons_per_input_cell: [state.nel[0] * normalization, state.nel[1] * normalization],
            density_translation_error: density_error,
            overlap_translation_error: overlap_error,
            certificate: search
                .certificate()
                .cloned()
                .ok_or_else(|| Error::Numerical("sampled certificate is absent".into()))?,
            supercell: result,
        })
    }

    /// Maximum change under the input-cell translation generators.
    ///
    /// The matrix must follow the replica-contiguous AO order of this sampler.
    /// This read-only audit performs no SCF or derivative work. A small error
    /// establishes matrix translation symmetry, without certifying electronic
    /// stability, geometric equilibrium or a valid phase energy.
    pub fn translation_error(&self, matrix: ArrayView2<'_, f64>) -> Result<f64> {
        let n = matrix.nrows();
        if n == 0
            || matrix.ncols() != n
            || n % self.copies != 0
            || !matrix.iter().all(|v| v.is_finite())
        {
            return Err(Error::Numerical(
                "sampling matrix has invalid dimensions or values".into(),
            ));
        }
        let per_cell = n / self.copies;
        let mut worst = 0.0_f64;
        let mut permutation = vec![0usize; n];
        for axis in 0..3 {
            if self.mesh[axis] == 1 {
                continue;
            }
            for x in 0..self.mesh[0] {
                for y in 0..self.mesh[1] {
                    for z in 0..self.mesh[2] {
                        let cell = (x * self.mesh[1] + y) * self.mesh[2] + z;
                        let mut shifted = [x, y, z];
                        shifted[axis] = (shifted[axis] + 1) % self.mesh[axis];
                        let mapped =
                            (shifted[0] * self.mesh[1] + shifted[1]) * self.mesh[2] + shifted[2];
                        for local in 0..per_cell {
                            permutation[cell * per_cell + local] = mapped * per_cell + local;
                        }
                    }
                }
            }
            for (i, &pi) in permutation.iter().enumerate() {
                let row = matrix.row(i);
                let mapped = matrix.row(pi);
                for (j, &pj) in permutation.iter().enumerate() {
                    worst = worst.max((row[j] - mapped[pj]).abs());
                }
            }
        }
        Ok(worst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::{Matrix3, Point3};
    fn input() -> Structure {
        Structure::new(vec![Element::Lithium], vec![Point3::new(0.3, 0.4, 0.5)])
            .unwrap()
            .with_lattice(
                Lattice::new(Matrix3::identity() * 7.0),
                PeriodicBoundary::Bulk,
            )
    }
    #[test]
    fn sampling_mapping_populations_and_bounds_are_explicit() {
        let s = input();
        let sampled = GxtbPeriodicSampling::new(&s, [2, 3, 1], 0, 6).unwrap();
        assert_eq!(sampled.cell_count(), 6);
        assert_eq!(sampled.supercell().natoms, 6);
        assert_eq!(sampled.supercell().num_unpaired, 0);
        assert_eq!(
            sampled.repeat_initial_moments(&[0.2]).unwrap(),
            vec![0.2; 6]
        );
        assert!(sampled.repeat_initial_moments(&[f64::NAN]).is_err());
        assert!(GxtbPeriodicSampling::new(&s, [0, 1, 1], 0, 6).is_err());
        assert!(GxtbPeriodicSampling::new(&s, [usize::MAX, 2, 1], 0, 6).is_err());
        assert!(GxtbPeriodicSampling::new(&s, [2, 3, 1], 0, 5).is_err());
    }
    #[test]
    fn translation_gate_detects_a_broken_density() {
        let sampled = GxtbPeriodicSampling::new(&input(), [2, 3, 1], 0, 6).unwrap();
        let mut matrix = Array2::eye(12);
        assert_eq!(sampled.translation_error(matrix.view()).unwrap(), 0.0);
        matrix[[4, 4]] += 0.01;
        assert!((sampled.translation_error(matrix.view()).unwrap() - 0.01).abs() < 1e-15);
    }
    #[test]
    fn sampled_energy_force_and_strain_have_consistent_normalization() {
        let cell = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(2.0, 2.0, 2.0),
                Point3::new(3.81, 2.0, 2.0),
                Point3::new(1.55, 3.75, 2.0),
            ],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * 18.0),
            PeriodicBoundary::Bulk,
        );
        let evaluate = |s: &Structure| {
            let grid = GxtbPeriodicSampling::new(s, [2, 1, 1], 0, 6).unwrap();
            let options = ScfOptions {
                energy_threshold: 1e-11,
                density_threshold: 1e-12,
                max_iterations: 250,
                ..ScfOptions::default()
            };
            let method = Gxtb::default()
                .with_dispersion_cutoff(
                    crate::disp::d4::RealspaceCutoff {
                        cn: 30.0,
                        disp2: 50.0,
                        disp3: 25.0,
                    },
                    [5.0, 5.0],
                )
                .unwrap();
            let mut search = grid.prepare(method, options).unwrap();
            search.solve_primary().unwrap();
            search.qualify_with_polish(250).unwrap();
            grid.finish(&mut search, 250, 1e-8).unwrap()
        };
        let center = evaluate(&cell);
        assert_eq!(center.cell_count, 2);
        assert!((center.energy_per_input_cell * 2.0 - center.supercell.energy.total).abs() < 1e-12);
        let h = 1e-4;
        let mut plus = cell.clone();
        let mut minus = cell.clone();
        plus.positions[1].x += h;
        minus.positions[1].x -= h;
        let force_fd = (evaluate(&plus).energy_per_input_cell
            - evaluate(&minus).energy_per_input_cell)
            / (2.0 * h);
        let force_error = (force_fd - center.gradient_per_input_cell[[1, 0]]).abs();
        let h = 1e-5;
        let strained = |sign: f64| {
            let mut s = cell.clone();
            let scale = 1.0 + sign * h;
            s.lattice = Some(Lattice::new(cell.lattice.as_ref().unwrap().vectors * scale));
            for p in &mut s.positions {
                p.coords *= scale;
            }
            s
        };
        let strain_fd = (evaluate(&strained(1.0)).energy_per_input_cell
            - evaluate(&strained(-1.0)).energy_per_input_cell)
            / (2.0 * h);
        let sigma = center
            .deformation_derivative_per_input_cell
            .as_ref()
            .unwrap();
        let strain_error = (strain_fd - (0..3).map(|i| sigma[[i, i]]).sum::<f64>()).abs();
        println!("SAMPLED_DERIVATIVES force_error={force_error:e} strain_error={strain_error:e}");
        assert!(force_error < 2e-6 && strain_error < 2e-6);
        let stress = center.supercell.stress.as_ref().unwrap();
        let volume = cell.lattice.as_ref().unwrap().vectors.determinant().abs();
        assert!(stress
            .iter()
            .zip(sigma.iter())
            .all(|(p, s)| (p * volume - s).abs() < 1e-10));
    }
    #[test]
    fn odd_electron_sampling_never_silently_changes_spin() {
        let sampled = GxtbPeriodicSampling::new(&input(), [1, 1, 1], 0, 1).unwrap();
        let error = sampled
            .prepare(Gxtb::default(), ScfOptions::default())
            .err()
            .unwrap();
        assert!(error.to_string().contains("explicit sampling spin"));
        assert!(GxtbPeriodicSampling::new(&input(), [2, 1, 1], 0, 2)
            .unwrap()
            .prepare(Gxtb::default(), ScfOptions::default())
            .is_ok());
    }
}
